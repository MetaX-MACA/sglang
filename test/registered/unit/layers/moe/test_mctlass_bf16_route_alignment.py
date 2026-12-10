# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""BF16 vendor GEMMs must consume routing metadata for their own M tile.

Execute the real orchestration with CPU-only tensor/vendor stand-ins. Different
up/down tiles otherwise select wrong experts or silently skip valid routes.
No accelerator imports or numerical GEMM are needed for this layout regression.
"""

import ast
import inspect
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SOURCE = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py"
)


class Tensor:
    def __init__(self, shape, dtype="bf16", device="cpu"):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.values = None

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim, 1)
        return Tensor(shape)

    def view(self, *shape):
        size = 1
        for dim in self.shape:
            size *= dim
        known = 1
        for dim in shape:
            if dim != -1:
                known *= dim
        return Tensor(tuple(size // known if d == -1 else d for d in shape))


class TestMctlassBf16RouteAlignment(CustomTestCase):
    def run_sequence(
        self,
        *,
        up_m=64,
        down_m=32,
        fused=False,
        enabled=True,
        no_combine=False,
        keep_weight=False,
        apply_on_input=False,
    ):
        # Enough routes for both 32- and 64-row tiles, with alternating experts.
        ids = Tensor((64, 2))
        ids.values = [0, 1] * 64
        alignments, queries, launches = [], [], []

        def align(topk_ids, tile, experts):
            alignments.append(tile)
            routes, expert_ids = [], []
            for expert in range(experts):
                selected = [i for i, e in enumerate(topk_ids.values) if e == expert]
                padded = (len(selected) + tile - 1) // tile * tile
                routes.extend(
                    selected + [len(topk_ids.values)] * (padded - len(selected))
                )
                expert_ids.extend([expert] * (padded // tile))
            return routes, expert_ids, len(routes)

        def query(a, b, c, experts, rows, n, k, topk, **kwargs):
            queries.append((b, rows, n, k, topk, kwargs.get("mul_weight", False)))
            return up_m if b is w1 else down_m

        def invoke(
            a,
            b,
            bias,
            c,
            sa,
            sb,
            zp,
            weights,
            topk_ids,
            routes,
            experts,
            padded,
            mul_weight,
            topk,
            config,
            **kwargs,
        ):
            launches.append((config["BLOCK_SIZE_M"], mul_weight))
            if b is not w2:
                return
            # Model the vendor's expert_ids[block] / route offset contract.
            tile = down_m if enabled else config["BLOCK_SIZE_M"]
            c.values = [0] * len(topk_ids.values)
            for offset in range(0, padded, tile):
                block = offset // tile
                expert = experts[block] if block < len(experts) else -1
                if expert < 0:
                    continue
                for route in routes[offset : offset + tile]:
                    if route < len(c.values):
                        c.values[route] = expert + 1
            self.output = c

        w1 = Tensor((2, 2560 if fused else 1280, 256))
        w2 = Tensor((2, 256, 1280))
        routes, experts, padded = align(ids, 64, 2)
        alignments.clear()
        ns = dict(
            torch=NS(bfloat16="bf16", float16="fp16", empty=Tensor),
            tl=NS(bfloat16="bf16", float16="fp16"),
            F=NS(silu=lambda x: x),
            gemm=NS(get_kernel_m=query),
            envs=NS(ENABLE_MACA_SGLANG_FUSED_MOE_MCTLASS_W4A16=NS(get=lambda: False)),
            enable_mctlass_fused_moe_python_api=enabled,
            _is_cuda=False,
            _is_hip=False,
            _is_xpu=False,
            _is_musa=False,
            _has_vllm_ops=False,
            get_exec=lambda: NS(moe=NS(enable_fused_moe_sum_all_reduce=False)),
            is_batch_invariant_mode_enabled=lambda: False,
            _validate_fused_swiglu_interleaved=lambda **kwargs: None,
            _activation_row_filter=lambda **kwargs: {},
            invoke_fused_moe_kernel=invoke,
            moe_align_block_size=align,
            moe_combine_topk=lambda **kwargs: self.output,
        )
        tree = ast.parse(_SOURCE.read_text())
        node = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_fused_moe_kernel_sequence"
        )
        code = "from __future__ import annotations\n" + ast.unparse(node)
        exec(compile(code, str(_SOURCE), "exec"), ns)
        fn = ns[node.name]
        kwargs = {
            name: None
            for name, param in inspect.signature(fn).parameters.items()
            if param.default is inspect.Parameter.empty
        }
        kwargs.update(
            hidden_states=Tensor((64, 256)),
            w1=w1,
            w2=w2,
            topk_weights=Tensor((64, 2)),
            topk_ids=ids,
            sorted_token_ids=routes,
            expert_ids=experts,
            num_tokens_post_padded=padded,
            config={"BLOCK_SIZE_M": 64},
            down_config={"BLOCK_SIZE_M": 64},
            down_moe_use_tma=False,
            up_moe_use_tma=False,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            activation="silu",
            is_gated=fused,
            no_combine=no_combine,
            inplace=False,
            apply_router_weight_on_input=apply_on_input,
            filter_expert=True,
            fuse_swiglu_interleaved=fused,
            defer_sum=not (no_combine or apply_on_input),
            no_combine_keep_router_weight=keep_weight,
        )
        if no_combine or apply_on_input:
            # Avoid unrelated symmetric-memory allocation in this CPU fixture.
            ns.update(
                use_symmetric_memory=lambda *a, **k: nullcontext(),
                get_parallel=lambda: NS(tp_group=None),
                is_allocation_symmetric=lambda: False,
            )
            ns["torch"].empty_like = lambda x: Tensor(x.shape)
        result = fn(**kwargs)
        self.assertEqual(result.values, [e + 1 for e in ids.values])
        return queries, launches, alignments

    def test_each_stage_uses_its_tile(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                queries, launches, alignments = self.run_sequence(fused=fused)
                self.assertEqual(alignments, [32])
                self.assertEqual(launches, [(64, False), (32, True)])
                self.assertEqual(len(queries), 1 if fused else 2)
                self.assertEqual(queries[-1][1:], (128, 256, 1280, 1, True))

    def test_up_tile_override_reaches_launch_and_alignment(self):
        _, launches, alignments = self.run_sequence(up_m=16)
        self.assertEqual(launches, [(16, False), (32, True)])
        self.assertEqual(alignments, [16, 32])

    def test_equal_tiles_and_disabled_vendor_do_not_realign(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                queries, launches, alignments = self.run_sequence(
                    up_m=64, down_m=64, enabled=enabled
                )
                self.assertEqual(alignments, [])
                self.assertEqual(launches, [(64, False), (64, True)])
                self.assertEqual(len(queries), 2 if enabled else 0)

    def test_query_weighting_matches_launch(self):
        for no_combine, keep, on_input in (
            (True, False, False),
            (True, True, False),
            (False, False, True),
        ):
            with self.subTest(no_combine=no_combine, keep=keep, on_input=on_input):
                queries, launches, _ = self.run_sequence(
                    no_combine=no_combine, keep_weight=keep, apply_on_input=on_input
                )
                self.assertEqual([q[-1] for q in queries], [w for _, w in launches])

    def test_invalid_down_tile_fails_before_launch(self):
        with self.assertRaisesRegex(AssertionError, "positive down tile"):
            self.run_sequence(down_m=0)


if __name__ == "__main__":
    unittest.main()
