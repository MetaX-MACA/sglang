"""GLM5.3 DSpark PD config and decode-side seeding, without accelerator kernels."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from sglang.srt.arg_groups import speculative_hook as hook
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components.dspark_pd import (
    DraftKVRing,
    RandomDraftKVSeeder,
    build_hidden_bank,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDSparkPDArgs(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.model = NS(
            hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]),
            hf_text_config=NS(
                hidden_size=4096, num_hidden_layers=45, vocab_size=154880
            ),
        )
        stack.enter_context(
            patch.object(hook, "model_config_of", return_value=self.model)
        )
        stack.enter_context(envs.SGLANG_GLM53_DSPARK_PD.override(""))
        stack.enter_context(envs.SGLANG_RAGGED_VERIFY_MODE.override("static"))
        stack.enter_context(envs.SGLANG_DECODE_STATE_FREE_RADIX.override(True))
        self.cfg = NS(
            speculative_dspark_pd_draft_kv_source="random",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
            enable_pd_role_switch=False,
            pp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            enable_unified_memory=False,
            speculative_algorithm="DSPARK",
            speculative_draft_model_path="draft",
            speculative_draft_attention_backend="flashinfer",
            disaggregation_decode_enable_radix_cache=True,
            disable_radix_cache=False,
            speculative_adaptive=False,
            speculative_draft_window_size=8192,
            speculative_draft_sink_size=0,
        )

    def test_roles_and_disabled(self):
        hook._validate_glm_dspark_pd(self.cfg)
        self.cfg.disaggregation_mode = "prefill"
        with self.assertRaisesRegex(ValueError, "target only"):
            hook._validate_glm_dspark_pd(self.cfg)
        self.cfg.speculative_algorithm = self.cfg.speculative_draft_model_path = None
        self.cfg.attn_cp_size = 8
        hook._validate_glm_dspark_pd(self.cfg)
        with (
            envs.SGLANG_GLM53_DSPARK_PD.override("decode"),
            self.assertRaisesRegex(ValueError, "role"),
        ):
            hook._validate_glm_dspark_pd(self.cfg)
        hook._validate_glm_dspark_pd(NS(speculative_algorithm="EAGLE"))

    def test_reject_incompatible_config(self):
        for key, value in [
            ("enable_pd_role_switch", True),
            ("disaggregation_transfer_backend", "fake"),
            ("disaggregation_decode_enable_radix_cache", False),
            ("speculative_draft_window_size", None),
            ("speculative_draft_sink_size", 1),
            ("speculative_draft_attention_backend", "fa3"),
            ("speculative_algorithm", "EAGLE"),
            ("attn_cp_size", 2),
            ("dcp_size", 2),
            ("enable_unified_memory", True),
            ("speculative_adaptive", True),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                hook._validate_glm_dspark_pd(NS(**{**vars(self.cfg), key: value}))
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaises(ValueError),
        ):
            hook._validate_glm_dspark_pd(self.cfg)
        with (
            envs.SGLANG_DECODE_STATE_FREE_RADIX.override(False),
            self.assertRaises(ValueError),
        ):
            hook._validate_glm_dspark_pd(self.cfg)

    def test_target_must_match(self):
        draft = NS(
            architectures=["Qwen3DSparkModel"],
            target_num_hidden_layers=45,
            target_hidden_size=4096,
            target_layer_ids=[2, 22, 34, 42, 43],
        )
        with patch.object(hook, "_load_draft_hf_config", return_value=draft):
            hook._validate_glm_dspark_draft(self.cfg)
            draft.target_hidden_size = 6144
            with self.assertRaisesRegex(ValueError, "target_hidden_size"):
                hook._validate_glm_dspark_draft(self.cfg)
            draft.target_hidden_size = 4096
            draft.hidden_size = 2048
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                hook._validate_glm_dspark_draft(self.cfg)
            draft.hidden_size = 4096
            for ids in ([75], [44], [-1]):
                draft.dspark_target_layer_ids = ids
                with (
                    self.subTest(ids=ids),
                    self.assertRaisesRegex(ValueError, "outside"),
                ):
                    hook._validate_glm_dspark_draft(self.cfg)
            del draft.dspark_target_layer_ids
            for ids in ([2, 2], [43, 2]):
                draft.dflash_config = {"target_layer_ids": ids}
                with (
                    self.subTest(ids=ids),
                    self.assertRaisesRegex(ValueError, "increasing"),
                ):
                    hook._validate_glm_dspark_draft(self.cfg)
            draft.dflash_config = {"num_target_layers": 78}
            with self.assertRaisesRegex(ValueError, "num_target_layers"):
                hook._validate_glm_dspark_draft(self.cfg)


class TestDSparkPDSeed(unittest.TestCase):
    def test_seed_full_prefix_and_reuse(self):
        ring = DraftKVRing(8192, 8448, 3, "cpu", 256)
        writes = []
        project = Mock(side_effect=lambda x: x[:, :2].contiguous())
        injector = NS(
            model_runner=NS(device="cpu", prefill_attention_backend_str="torch_native"),
            draft_model=NS(project_target_hidden=project),
            inject_target_hidden=lambda **kw: writes.append(kw),
        )
        opts = {"feature_size": 4, "seed": 7, "dtype": torch.float32, "device": "cpu"}
        seeder = RandomDraftKVSeeder(
            kv_injector=injector, draft_context=nullcontext, ring=ring, **opts
        )
        bank = build_hidden_bank(**opts)[:, :2]
        batch = NS(
            seq_lens_cpu=torch.tensor([131072, 4]),
            req_pool_indices=torch.tensor([2, 1]),
            extend_lens=[0, 0],
        )
        with patch(
            "sglang.srt.model_executor.forward_batch_info.support_triton",
            return_value=False,
        ):
            seeder.seed(batch)
            self.assertEqual([len(w["positions"]) for w in writes], [4096, 4096, 3])
            positions = torch.cat(
                [torch.arange(131072 - 8191, 131072), torch.arange(4)]
            )
            expected = torch.cat([8448 + positions[:-4] % 8448, positions[-4:]]) + 256
            self.assertTrue(
                torch.equal(torch.cat([w["positions"] for w in writes]), positions)
            )
            self.assertTrue(
                torch.equal(torch.cat([w["cache_loc"] for w in writes]), expected)
            )
            self.assertTrue(
                torch.equal(
                    torch.cat([w["target_hidden"] for w in writes]),
                    bank[positions % len(bank)],
                )
            )
            self.assertTrue(all(w["target_hidden_is_projected"] for w in writes))
            writes.clear()
            batch.seq_lens_cpu = torch.tensor([2, 0])
            seeder.seed(batch)
            self.assertEqual(writes[0]["cache_loc"].tolist(), [8704, 8705])
            project.assert_called_once()
            self.assertEqual(seeder.num_seed_tokens, 8197)


if __name__ == "__main__":
    unittest.main()
