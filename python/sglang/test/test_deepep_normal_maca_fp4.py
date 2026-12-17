"""GPU regression for DeepEP normal token layout and MetaX FP4 experts.

Run through the DS41F MACA environment with SGLANG_ENABLE_JIT_DEEPGEMM=1.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.utils import is_maca

if not is_maca():
    pytest.skip("MetaX FP4 regression requires MACA", allow_module_level=True)

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    DeepGemmMoeQuantInfo,
    DeepGemmRunnerCore,
    DeepGemmRunnerOutput,
    post_permute_deep_gemm_to_deepep_normal,
    pre_permute_deepep_normal_to_deep_gemm,
)
from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalDispatchOutput


@pytest.mark.parametrize("rows", [0, 3])
def test_dispatcher_preserves_token_major(rows):
    from sglang.srt.layers.moe.token_dispatcher import deepep

    dispatcher = object.__new__(deepep._DeepEPDispatcherImplNormal)
    dispatcher.async_finish = False
    x = torch.randn(rows, 128, dtype=torch.bfloat16)
    ids = torch.zeros(rows, 2, dtype=torch.int64)
    weights = torch.ones(rows, 2)
    dispatcher._dispatch_core = Mock(
        return_value=(x, ids, weights, [rows, 0, 0, 0], None)
    )
    dispatcher._deepep_permute = Mock(
        side_effect=AssertionError("duplicate permutation")
    )
    backend = SimpleNamespace(is_deep_gemm=lambda: True)
    with (
        patch.object(deepep, "get_moe_runner_backend", return_value=backend),
        patch.object(deepep, "SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT", True),
    ):
        out = dispatcher.dispatch_b(x, ids, weights, None)
    assert out.hidden_states is x
    assert out.topk_ids is ids
    assert out.reorder_topk_ids is None
    assert out.seg_indptr is None
    dispatcher._deepep_permute.assert_not_called()


def test_empty_fp8_linear_does_not_launch_gemm():
    from sglang.kernels.ops.gemm import fp8_kernel

    a = torch.empty((0, 128), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    a_scale = torch.empty((0, 1), device="cuda", dtype=torch.float32)
    b_scale = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    with patch.object(
        fp8_kernel,
        "deep_gemm_fp8_fp8_bf16_nt",
        side_effect=AssertionError("empty GEMM launched"),
    ):
        out = fp8_kernel.w8a8_block_fp8_matmul_deepgemm(
            a, b, a_scale, b_scale, [128, 128], torch.bfloat16
        )
    assert out.shape == (0, 128)
    assert out.dtype == torch.bfloat16


def config(experts=4, hidden=128, intermediate=128):
    return MoeRunnerConfig(
        num_experts=experts,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        top_k=2,
        activation="silu",
    )


def inputs(rows, hidden=128, experts=4, top_k=2):
    torch.manual_seed(7)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    ids = (
        (
            torch.arange(rows, device="cuda")[:, None] * 13
            + torch.arange(top_k, device="cuda")[None, :]
        )
        % experts
    ).long()
    if rows:
        ids[0, 1] = -1
    weights = torch.rand(rows, top_k, device="cuda", dtype=torch.float32)
    return x, ids, weights


def dispatch(x, ids, weights, experts=4):
    counts = [int((ids == e).sum().item()) for e in range(experts)]
    return DeepEPNormalDispatchOutput(x, None, ids, weights, counts, None, None)


@pytest.mark.parametrize("rows", [0, 1, 17, 257])
@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_layout(rows, skewed, strided):
    x, ids, weights = inputs(rows)
    if skewed:
        ids[:, 0] = 0
        ids[:, 1] = -1
    if strided:

        def padded_view(tensor):
            storage = torch.empty(
                (tensor.shape[0], tensor.shape[1] + 8),
                device=tensor.device,
                dtype=tensor.dtype,
            )
            storage[:, : tensor.shape[1]].copy_(tensor)
            return storage[:, : tensor.shape[1]]

        x, ids, weights = map(padded_view, (x, ids, weights))
    state = {}
    q = SimpleNamespace(is_fp4_experts=True, block_shape=[0, 32])
    packed = pre_permute_deepep_normal_to_deep_gemm(
        dispatch(x, ids, weights), q, config(), state
    )
    if rows:
        factors = torch.arange(1, 5, device="cuda", dtype=torch.bfloat16)
        result = packed.hidden_states * factors[:, None, None]
        # Match BF16 expert-output rounding before the FP32 weighted reduction.
        expected = torch.zeros_like(x, dtype=torch.float32)
        for e in range(4):
            expert = (x * factors[e]).float()
            expected += expert * torch.where(ids == e, weights, 0).sum(dim=1)[:, None]
    else:
        result = DeepGemmRunnerCore(config()).run(packed, q, state).hidden_states
        expected = x.float()
    out = post_permute_deep_gemm_to_deepep_normal(
        DeepGemmRunnerOutput(result), q, config(), state
    )
    torch.testing.assert_close(out.hidden_states, expected.bfloat16(), rtol=0, atol=0)
    print("PASS layout", rows, flush=True)


def fp4_weight(experts, n, k):
    codes = torch.randint(0, 16, (experts, n, k), device="cuda", dtype=torch.uint8)
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    reference = table[codes.long()] / 16
    packed = (
        (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).view(torch.int8).contiguous()
    )
    scales = torch.full((experts, k // 32, n), 123, device="cuda", dtype=torch.uint8)
    return packed, scales, reference


@pytest.mark.parametrize("rows", [1, 17])
@pytest.mark.parametrize("dimensions", [(4, 128, 128), (48, 5120, 2304)])
@pytest.mark.parametrize("custom_stream", [False, True])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_fp4(rows, dimensions, custom_stream, swiglu_limit):
    if custom_stream:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            check_fp4(rows, dimensions, swiglu_limit)
        stream.synchronize()
    else:
        check_fp4(rows, dimensions, swiglu_limit)


def check_fp4(rows, dimensions, swiglu_limit):
    experts, hidden, intermediate = dimensions
    cfg = config(experts, hidden, intermediate)
    cfg.top_k = 6 if experts == 48 else 2
    cfg.swiglu_limit = swiglu_limit
    x, ids, weights = inputs(rows, hidden, experts, cfg.top_k)
    w13, s13, r13 = fp4_weight(experts, intermediate * 2, hidden)
    w2, s2, r2 = fp4_weight(experts, hidden, intermediate)
    quant = DeepGemmMoeQuantInfo(
        w13_weight=w13,
        w2_weight=w2,
        use_fp8=True,
        w13_scale=s13,
        w2_scale=s2,
        block_shape=[0, 32],
        is_fp4_experts=True,
    )
    state = {}
    packed = pre_permute_deepep_normal_to_deep_gemm(
        dispatch(x, ids, weights, experts), quant, cfg, state
    )
    result = DeepGemmRunnerCore(cfg).run(packed, quant, state)
    out = post_permute_deep_gemm_to_deepep_normal(
        result, quant, cfg, state
    ).hidden_states
    reference = torch.zeros_like(x, dtype=torch.float32)
    for e in range(experts):
        gateup = (x.float() @ r13[e].T).bfloat16()
        gate, up = gateup.chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        act = (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()
        y = (act.float() @ r2[e].T).bfloat16()
        reference += y.float() * torch.where(ids == e, weights, 0).sum(dim=1)[:, None]
    error = (out.float() - reference).abs()
    if hidden == 128:
        torch.testing.assert_close(out.float(), reference, rtol=0.03, atol=0.002)
    else:
        relative = error.norm() / reference.norm().clamp_min(1e-6)
        assert relative.item() < 0.01, relative.item()
    print("PASS FP4 reference max_abs", error.max().item(), flush=True)


if __name__ == "__main__":
    for n in [0, 1, 17, 257]:
        test_layout(n, False, False)
    test_fp4(17, (4, 128, 128), False, None)
    torch.cuda.synchronize()
