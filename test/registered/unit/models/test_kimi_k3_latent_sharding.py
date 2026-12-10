# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Regression coverage for the K3 latent weight replication memory regression."""

import tempfile
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.models.kimi_k3 import (
    _AttnTpShardedLatentProj,
    _use_attn_tp_sharded_latent_proj,
)
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class _GlooGroup:
    """Exercise the projection's communication boundary with real collectives."""

    def __init__(self, rank, size):
        self.rank_in_group = rank
        self.world_size = size

    def all_gather_into_tensor(self, output, value):
        dist.all_gather_into_tensor(output, value)

    def reduce_scatter_tensor(self, output, value):
        dist.reduce_scatter_tensor(output, value)


def _check_distributed_projection(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    previous_dtype = torch.get_default_dtype()
    try:
        with (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_parallel().override(
                tp_size=2,
                tp_rank=rank,
                attn_tp_size=2,
                attn_tp_rank=rank,
                moe_tp_size=2,
                attn_tp_group=_GlooGroup(rank, 2),
            ),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                torch.set_default_dtype(dtype)
                for input_size, output_size in ((32, 16), (16, 32)):
                    layer = _AttnTpShardedLatentProj(input_size, output_size)
                    for offset in (0, 1):
                        # Reload a full checkpoint tensor into the same shard.
                        torch.manual_seed(123)
                        weight = torch.randn(output_size, input_size) / 8 + offset / 8
                        layer.weight.weight_loader(layer.weight, weight)
                        torch.testing.assert_close(
                            layer.weight, weight.chunk(2, dim=1)[rank]
                        )
                        for rows in (3, 0):
                            # Deliberately pass a non-contiguous token shard.
                            x = torch.randn(rows * 2, input_size * 2)[:, ::2]
                            local_x = x.chunk(2, dim=0)[rank]
                            output, bias = layer(local_x)
                            assert bias is None
                            tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
                            torch.testing.assert_close(
                                output,
                                F.linear(local_x, weight),
                                rtol=tolerance,
                                atol=tolerance,
                            )
    finally:
        torch.set_default_dtype(previous_dtype)
        dist.destroy_process_group()


class TestKimiK3LatentSharding(CustomTestCase):
    def test_weight_storage_is_partitioned_over_attention_tp(self):
        """TP32/DP2 must store 1/16 of each BF16 latent matrix per rank."""
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(
                tp_size=32,
                attn_tp_size=16,
                attn_dp_size=2,
                moe_ep_size=32,
                tp_rank=0,
                attn_tp_rank=0,
                attn_dp_rank=0,
            ),
            torch.device("meta"),
        ):
            for input_size, output_size in ((7168, 3584), (3584, 7168)):
                layer = _AttnTpShardedLatentProj(
                    input_size, output_size, params_dtype=torch.bfloat16
                )
                self.assertEqual(
                    tuple(layer.weight.shape), (output_size, input_size // 16)
                )
                self.assertEqual(
                    layer.weight.numel() * layer.weight.element_size(), 3211264
                )

    def test_eligibility_keeps_other_backends_and_quantized_weights_unchanged(self):
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
            override_platform(is_maca=True),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.DEEPEP),
            envs.SGLANG_K3_ATTN_TP_SHARDED_LATENT_PROJ.override(True),
        ):
            self.assertTrue(_use_attn_tp_sharded_latent_proj(None))
            self.assertFalse(_use_attn_tp_sharded_latent_proj(object()))
            with envs.SGLANG_K3_ATTN_TP_SHARDED_LATENT_PROJ.override(False):
                self.assertFalse(_use_attn_tp_sharded_latent_proj(None))
            with override_platform(is_maca=False):
                self.assertFalse(_use_attn_tp_sharded_latent_proj(None))
            with get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE):
                self.assertFalse(_use_attn_tp_sharded_latent_proj(None))

    def test_two_rank_loading_reload_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _check_distributed_projection,
                args=(f"{directory}/rendezvous",),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
