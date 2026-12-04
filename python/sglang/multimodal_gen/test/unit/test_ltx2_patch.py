import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.multimodal_gen.configs.sample.ltx_2 import LTX23SamplingParams
from sglang.multimodal_gen.runtime.distributed import parallel_state
from sglang.multimodal_gen.runtime.models.vaes import ltx_2_vae
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2 import (
    denoising_av,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2DenoisingStage,
)


class TestLTX2GuidanceBranches(unittest.TestCase):
    def _run_step(
        self,
        *,
        do_cfg=True,
        env=None,
        cfg_scale=None,
        cfg_world_size=1,
        share_stg=False,
    ):
        with patch.dict(os.environ, env or {}, clear=True):
            params = LTX23SamplingParams(
                video_rescale_scale=0.0, audio_rescale_scale=0.0
            )
            if cfg_scale is not None:
                params.video_cfg_scale = params.audio_cfg_scale = cfg_scale
            extra = params.build_request_extra()
            original_guider = dict(extra["ltx2_stage1_guider_params"])
            latents = torch.ones(1, 2, 3)
            batch = SimpleNamespace(
                extra=extra,
                do_classifier_free_guidance=do_cfg,
                prompt_embeds=[latents],
                audio_prompt_embeds=[latents],
                negative_prompt_embeds=[latents] if do_cfg else [],
                negative_audio_prompt_embeds=[latents] if do_cfg else [],
                ltx2_num_image_tokens=1,
            )
            if (
                not do_cfg
                or cfg_scale == 1.0
                or (env or {}).get("LTX2_DISABLE_NEG") == "1"
            ):
                # Even the prompt repeat helper must skip disabled negative inputs.
                batch.negative_prompt_embeds = [torch.empty(2, 2, 3)]
                batch.negative_audio_prompt_embeds = []
            ctx = SimpleNamespace(
                stage="stage1",
                latents=latents,
                audio_latents=latents.clone(),
                audio_scheduler=object(),
                sigmas_device=torch.tensor([1.0, 0.5]),
                sigmas_host=[1.0, 0.5],
                is_ltx23_variant=True,
                use_ltx23_legacy_one_stage=False,
                use_ltx23_hq_timestep_semantics=False,
                denoise_mask=None,
                clean_latent=None,
                last_denoised_video=None,
                last_denoised_audio=None,
                reserved_frames_mask=None,
                z=None,
            )
            stage = object.__new__(LTX2DenoisingStage)
            args = SimpleNamespace(
                attention_backend="sdpa",
                enable_cfg_parallel=cfg_world_size > 1,
                pipeline_class_name="LTX2TwoStagePipeline",
            )
            stage.server_args = args
            stage.sampler_name = "euler"
            stage._prepare_ltx2_model_inputs = lambda *a: SimpleNamespace(
                latent_model_input=ctx.latents
            )
            stage._build_ltx2_base_model_kwargs = lambda *a: {
                "compact_frame_embeddings": share_stg,
                "hidden_states": ctx.latents,
                "audio_hidden_states": ctx.audio_latents,
            }
            stage._get_ltx_prompt_attention_mask = lambda *a, **kw: None
            stage._ltx2_model_forward_context = lambda *a: contextlib.nullcontext()
            stage._ltx2_call_current_model = lambda c, s, kw: s.current_model(**kw)
            stage.post_forward_for_ti2v_task = lambda b, s, m, x, z: x
            model = Mock(
                side_effect=lambda **kw: (
                    torch.full_like(kw["hidden_states"], 0.25),
                    torch.full_like(kw["audio_hidden_states"], 0.5),
                )
            )
            step = SimpleNamespace(step_index=0, current_model=model)
            if share_stg:
                from sglang.multimodal_gen.runtime.layers.attention.backends.ab_attn import (
                    AbAttentionMetadata,
                )
                from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
                    LTX2VideoTransformer3DModel,
                )

                model.__class__ = LTX2VideoTransformer3DModel
                model.training = False
                model.layerwise_offload_managers = []
                model.transformer_blocks = [None] * 30
                step.attn_metadata = AbAttentionMetadata(
                    step_index=0, current_timestep=0, num_frame=1, frame_h=1, frame_w=2
                )
            with (
                patch(
                    LTX2DenoisingStage.__module__
                    + ".get_classifier_free_guidance_rank",
                    return_value=0,
                ),
                patch(
                    LTX2DenoisingStage.__module__
                    + ".get_classifier_free_guidance_world_size",
                    return_value=cfg_world_size,
                ),
            ):
                stage._run_denoising_step(ctx, step, batch, args)
            self.assertEqual(extra["ltx2_stage1_guider_params"], original_guider)
            self.assertTrue(torch.isfinite(ctx.latents).all())
            self.assertTrue(torch.isfinite(ctx.audio_latents).all())
            if share_stg:
                calls = [call.kwargs for call in model.call_args_list]
                prefix = calls[0]["stg_prefix"]
                self.assertEqual(prefix.block_index, 28)
                self.assertIs(calls[2]["stg_prefix"], prefix)
                for index in (1, 3):
                    self.assertNotIn("stg_prefix", calls[index])
                self.assertTrue(all(call["guidance_step"] is prefix for call in calls))
            return model.call_count

    def test_default_keeps_four_guidance_forwards(self):
        self.assertEqual(self._run_step(), 4)

    def test_dense_stg_prefix_is_only_passed_to_cond_and_perturbed(self):
        self.assertEqual(self._run_step(share_stg=True), 4)

    def test_negative_prompt_encoding_follows_av_guidance(self):
        with patch.dict(os.environ, {"LTX2_DISABLE_NEG": "1"}):
            self.assertFalse(
                LTX23SamplingParams().should_use_classifier_free_guidance()
            )
        with patch.dict(os.environ, {"LTX2_DISABLE_NEG": "0"}):
            params = LTX23SamplingParams(video_cfg_scale=1.0, audio_cfg_scale=1.0)
            self.assertFalse(params.should_use_classifier_free_guidance())
            params.audio_cfg_scale = 2.0
            self.assertTrue(params.should_use_classifier_free_guidance())

    def test_no_cfg_does_not_read_missing_negative_embeddings(self):
        self.assertEqual(self._run_step(do_cfg=False), 3)

    def test_positive_only_runs_one_forward(self):
        self.assertEqual(
            self._run_step(
                do_cfg=False,
                env={
                    "LTX2_DISABLE_NEG": "1",
                    "LTX2_DISABLE_STG": "true",
                    "LTX2_DISABLE_MODALITY": "ON",
                },
            ),
            1,
        )

    def test_unit_cfg_scale_skips_negative_forward(self):
        self.assertEqual(self._run_step(cfg_scale=1.0), 3)

    def test_negative_env_switch_skips_forward_with_cfg_enabled(self):
        self.assertEqual(self._run_step(env={"LTX2_DISABLE_NEG": "1"}), 3)

    def test_positive_only_rejects_excess_cfg_ranks(self):
        with self.assertRaisesRegex(ValueError, "exceeds guidance pass count"):
            self._run_step(
                cfg_world_size=2,
                env={
                    "LTX2_DISABLE_NEG": "1",
                    "LTX2_DISABLE_STG": "1",
                    "LTX2_DISABLE_MODALITY": "1",
                },
            )


class TestLTX2RefinementGroups(unittest.TestCase):
    def setUp(self):
        self.sp = SimpleNamespace(ranks=[3], world_size=1, ring_group=object())
        self.cfg = SimpleNamespace(
            ranks=[2, 3],
            world_size=2,
            rank_in_group=1,
            device_group=object(),
            cpu_group=object(),
            shm_handle=None,
        )
        self.stage = object.__new__(denoising_av.LTX2RefinementStage)
        self.stage.server_args = SimpleNamespace(enable_cfg_parallel=True)
        self.stage.vae = None
        self.batch = SimpleNamespace(latents=torch.empty(1, 4608, 1))
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(parallel_state, "_SP", self.sp))
        stack.enter_context(patch.object(parallel_state, "_CFG", self.cfg))
        stack.enter_context(
            patch.object(denoising_av, "current_platform", is_hopper=lambda: True)
        )
        stack.enter_context(
            patch.object(
                denoising_av, "model_parallel_is_initialized", return_value=False
            )
        )

    def _cfg_sp(self):
        with (
            patch.object(torch.distributed, "get_world_size", side_effect=[2, 1]),
            patch.object(torch.distributed, "get_rank", side_effect=[1, 0]),
        ):
            return parallel_state.SequenceParallelGroupCoordinator.over_group(
                self.cfg, self.sp.ring_group
            )

    def test_group_state_is_restored_after_exception(self):
        sp_saved, cfg_saved = dict(vars(self.sp)), dict(vars(self.cfg))
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with parallel_state.use_sequence_parallel_group(self._cfg_sp()):
                active = parallel_state.get_sp_group()
                self.assertEqual(active.ranks, [2, 3])
                self.assertEqual(active.ulysses_world_size, 2)
                self.assertEqual(active.ulysses_rank, 1)
                self.assertIs(active.ulysses_group, self.cfg.device_group)
                self.assertEqual(vars(self.cfg), cfg_saved)
                raise RuntimeError("inference failed")
        self.assertIs(parallel_state.get_sp_group(), self.sp)
        self.assertEqual(vars(self.sp), sp_saved)
        self.assertEqual(vars(self.cfg), cfg_saved)
        self.assertTrue(self.stage.server_args.enable_cfg_parallel)

    def test_existing_sp_topology_is_preserved(self):
        self.sp.world_size = 2
        # The runtime builds the CFG view only for a singleton SP group.
        with patch.object(parallel_state, "_CFG_SP", None):
            self.assertEqual(
                self.stage.parallelism_type_for(self.batch),
                denoising_av.StageParallelismType.MAIN_RANK_ONLY,
            )
        self.assertIs(parallel_state.get_sp_group(), self.sp)
        self.assertEqual(self.cfg.world_size, 2)

    def test_cfg_rank_order_is_independent_of_decode_group(self):
        # The native group wraps CFG directly, so even a reversed decode
        # group cannot be used for the Ulysses collective.
        decode = SimpleNamespace(ranks=[3, 2], device_group=object())
        with (
            patch.object(parallel_state, "_VAE_DECODE", decode),
            patch.object(parallel_state, "_CFG_SP", self._cfg_sp()),
        ):
            self.assertEqual(
                self.stage.parallelism_type_for(self.batch),
                denoising_av.StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS,
            )
            active = parallel_state.get_cfg_sequence_parallel_group()
            self.assertEqual(active.ranks, [2, 3])
            self.assertIs(active.device_group, self.cfg.device_group)
            self.assertIsNot(active.device_group, decode.device_group)


class TestLTX2TileParallelDecode(unittest.TestCase):
    def _vae(self):
        vae = object.__new__(ltx_2_vae.AutoencoderKLLTX2Video)
        torch.nn.Module.__init__(vae)
        vae._spatial_parallel_decode_enabled = False
        vae._tile_parallel = False
        vae.config = SimpleNamespace(spatial_compression_ratio=1)
        vae.tile_sample_min_height = vae.tile_sample_min_width = 4
        vae.tile_sample_stride_height = vae.tile_sample_stride_width = 3
        vae.decoder = lambda x, temb, causal: x.clone() + x.mean()
        return vae

    def test_uneven_tiles_match_serial_blending_on_both_ranks(self):
        z = torch.arange(112, dtype=torch.float32).reshape(1, 1, 2, 7, 8)
        vae = self._vae()
        expected = vae.tiled_decode(z, None, return_dict=False)[0]
        packed = torch.zeros(2, 5, 1, 1, 2, 4, 4)
        for index, (i, j) in enumerate(
            (i, j) for i in range(0, 7, 3) for j in range(0, 8, 3)
        ):
            tile = vae.decoder(z[:, :, :, i : i + 4, j : j + 4], None, causal=None)
            packed[index % 2, index // 2, ..., : tile.size(-2), : tile.size(-1)] = tile

        vae._spatial_parallel_decode_enabled = True
        with (
            patch.object(ltx_2_vae, "get_decode_parallel_world_size", return_value=2),
            patch.object(
                ltx_2_vae, "get_decode_parallel_group_coordinator"
            ) as coordinator,
        ):
            for rank in range(2):
                gather = coordinator.return_value.all_gather
                gather.reset_mock()
                gather.return_value = packed.flatten(0, 1).clone()
                with patch.object(
                    ltx_2_vae, "get_decode_parallel_rank", return_value=rank
                ):
                    actual = vae.tiled_decode(z, None, return_dict=False)[0]
                gather.assert_called_once()
                self.assertEqual(gather.call_args.kwargs, {"dim": 0})
                self.assertTrue(torch.equal(gather.call_args.args[0], packed[rank]))
                self.assertTrue(torch.equal(actual, expected))

    def test_single_rank_uses_serial_fallback_without_collectives(self):
        vae = self._vae()
        z = torch.ones(1, 1, 2, 7, 8)
        expected = vae.tiled_decode(z, None, return_dict=False)[0]
        vae._spatial_parallel_decode_enabled = True
        with (
            patch.object(ltx_2_vae, "get_decode_parallel_world_size", return_value=1),
            patch.object(ltx_2_vae, "get_decode_parallel_rank", return_value=0),
            patch.object(
                ltx_2_vae, "get_decode_parallel_group_coordinator"
            ) as coordinator,
        ):
            actual = vae.tiled_decode(z, None, return_dict=False)[0]
            self.assertTrue(torch.equal(actual, expected))
            coordinator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
