"""Check GLM DSpark PD allocation against the worker's actual request layout."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from sglang.srt.speculative.dspark_components.dspark_pd_layout import (
    SEED_BANK_ROWS,
    ring_capacity,
    ring_storage_bytes,
    ring_stride,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDSparkPDLayout(unittest.TestCase):
    def test_page_alignment_and_padding(self):
        for page, stride in ((64, 8256), (256, 8448)):
            with self.subTest(page=page):
                self.assertEqual(ring_stride(8192, 8, page), stride)
                self.assertEqual(ring_capacity(9, stride), 8 * stride)
                self.assertEqual(ring_stride(8192 - 8, 8, page), 8192)
        with self.assertRaises(ValueError):
            ring_capacity(1, 8448)

    def test_storage_includes_indices_padding_and_projected_bank(self):
        for extra in (0, 16):
            rows = 8 + extra + 1
            stride = ring_stride(8192, 8, 256)
            size = ring_storage_bytes(
                req_rows=rows,
                stride=stride,
                page_size=256,
                cell_bytes=7 * 8 * (128 + 128) * 2,
                hidden_size=4096,
                dtype_bytes=2,
            )
            # Seven dense layers of BF16 K and V, eight local KV heads.
            kv = ((8 + extra) * 8448 + 256) * 7 * 8 * 256 * 2
            tables = (rows + 1) * 8448 * 4
            self.assertEqual(size, kv + tables + SEED_BANK_ROWS * 4096 * 2)


class TestDSparkPDBudget(unittest.TestCase):
    def test_charge_only_on_decode_target(self):
        from sglang.srt.mem_cache import kv_cache_configurator as kv
        from sglang.srt.model_executor import pool_configurator as pc

        spec = NS(
            speculative_dspark_pd_draft_kv_source="random",
            speculative_dflash_draft_kv_ring=False,
            speculative_draft_window_size=8192,
            speculative_num_draft_tokens=8,
        )
        disagg = NS(disaggregation_mode="prefill")
        runner = NS(
            is_draft_worker=False,
            pp_size=1,
            spec_algorithm=NS(is_dflash_family=lambda: True),
            dflash_draft_cell_size_per_token=28672,
            dflash_draft_loc_space_scale=1,
            hybrid_kda_config=NS(),
            spec_aux_config=NS(
                draft_model_config=NS(hidden_size=4096, dtype=torch.bfloat16)
            ),
            pool_page_size=256,
            _dspark_pd_slots=lambda: 8,
        )
        runner._dspark_pd_kv_ring_bytes = lambda: (
            kv.KVCacheConfigurator._dspark_pd_kv_ring_bytes(runner)
        )
        with (
            patch.object(kv, "get_spec", return_value=spec),
            patch.object(kv, "get_disagg", return_value=disagg),
            patch.object(pc, "get_spec", return_value=spec),
        ):
            fixed = kv.KVCacheConfigurator._dflash_draft_kv_ring_bytes
            self.assertEqual(fixed(runner), 0)
            disagg.disaggregation_mode = "decode"
            expected = (8 * 8448 + 256) * 28672 + 10 * 8448 * 4 + 1024 * 4096 * 2
            self.assertEqual(fixed(runner), expected)
            self.assertFalse(pc._charges_dflash_draft_kv_per_token(runner))
            runner.is_draft_worker = True
            self.assertEqual(fixed(runner), 0)
            runner.is_draft_worker = False
            spec.speculative_dspark_pd_draft_kv_source = None
            self.assertTrue(pc._charges_dflash_draft_kv_per_token(runner))
            self.assertEqual(fixed(runner), 0)

    def test_kda_live_and_rollback_slots(self):
        from sglang.srt.mem_cache import kv_cache_configurator as kv

        params = NS(
            layers=[0, 1],
            mamba_cache_per_req=256,
            shape=NS(conv=[(5, 3), (7, 3)]),
            dtype=NS(conv=torch.bfloat16),
            replayssm_ring_bytes_per_req=lambda record_len: 32,
        )
        model = NS(mamba2_cache_params=params)
        runner = NS(
            mambaish_config=model,
            hybrid_kda_config=model,
            hybrid_gdn_config=None,
            pp_size=1,
            attn_dp_size=16,
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            allocate_intermediate_ssm=True,
            fused_entry_bytes=lambda _: None,
            spec_algorithm=NS(is_none=lambda: False),
            _req_pool_rows=lambda active: active,
            _req_pool_pre_alloc_size=lambda: 2,
        )
        runner._dspark_pd_slots = lambda: kv.KVCacheConfigurator._dspark_pd_slots(
            runner
        )
        spec = NS(
            speculative_dspark_pd_draft_kv_source="random",
            speculative_num_draft_tokens=8,
        )
        schedule = NS(max_mamba_cache_size=None, max_running_requests=128)
        context = NS(override=lambda _, **kwargs: vars(schedule).update(kwargs))
        mamba = NS(decode_state_free_radix=True, linear_replayssm_cache_len=16)
        disagg = NS(disaggregation_mode="decode", enable_pd_role_switch=False)
        with patch.multiple(
            kv,
            get_spec=lambda: spec,
            get_disagg=lambda: disagg,
            get_context=lambda: context,
            get_schedule=lambda: schedule,
            get_memory=lambda: NS(disable_radix_cache=False),
            get_exec=lambda: NS(mamba=mamba),
            host_only_mamba_checkpoint=lambda: False,
            max_speculative_num_draft_tokens=lambda: 8,
        ):
            rows = 8 + 2 + 1
            for replay in (False, True):
                mamba.enable_linear_replayssm_spec = replay
                schedule.max_mamba_cache_size = None
                rest = kv.KVCacheConfigurator._handle_max_mamba_cache(runner, 1.0)
                conv = (5 + 7) * 3 * 2 * 2
                scratch = (32 + 8 * conv) if replay else (8 * 256)
                self.assertEqual((1.0 - rest) * (1 << 30), rows * (256 + scratch))
