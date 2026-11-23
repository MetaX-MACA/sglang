import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.models import hunyuan_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def test_attention_gate_uses_attention_tp(monkeypatch):
    attn_tp_size = 2
    parallel = SimpleNamespace(
        attn_tp_rank=min(1, attn_tp_size - 1), attn_tp_size=attn_tp_size
    )
    captured = {}

    def fake_attention_init(module, **kwargs):
        nn.Module.__init__(module)
        module.hidden_size = kwargs["hidden_size"]
        module.num_local_heads = kwargs["num_heads"] // parallel.attn_tp_size

    class FakeColumnParallelLinear(nn.Module):
        def __init__(self, input_size, output_size, **kwargs):
            super().__init__()
            captured.update(kwargs)
            self.output_size_per_partition = output_size // parallel.attn_tp_size

    monkeypatch.setattr(
        hunyuan_v4.DeepseekV2AttentionMLA, "__init__", fake_attention_init
    )
    monkeypatch.setattr(hunyuan_v4, "ColumnParallelLinear", FakeColumnParallelLinear)
    monkeypatch.setattr(hunyuan_v4, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        hunyuan_v4.HYV4Attention,
        "_hpc_gated_mla_supported",
        staticmethod(lambda *args: False),
    )

    config = SimpleNamespace(
        rope_parameters={"rope_theta": 10_000, "rope_type": "default"},
        hidden_size=6144,
        num_attention_heads=64,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=256,
        q_lora_rank=32,
        kv_lora_rank=16,
        max_position_embeddings=1024,
        gating_type="elementwise",
    )

    attention = hunyuan_v4.HYV4Attention(config, layer_id=0)

    assert captured["parallel_group"] == "attn_tp"
    assert attention.local_gate_width == (64 // attn_tp_size) * 256
    assert attention.linear_gate.output_size_per_partition == attention.local_gate_width


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def test_hpc_attention_gate_is_bf16_only(monkeypatch):
    fake_hpc = SimpleNamespace(
        gemm=SimpleNamespace(gated_mla_gemm=object()), __version__="test"
    )
    monkeypatch.setitem(sys.modules, "hpc", fake_hpc)
    monkeypatch.setattr(hunyuan_v4, "get_device_capability", lambda: (10, 0))
    supported = hunyuan_v4.HYV4Attention._hpc_gated_mla_supported
    supported.cache_clear()
    try:
        assert supported("elementwise", torch.bfloat16, (256, 6144), 256, 6144)
        assert not supported("elementwise", torch.float32, (256, 6144), 256, 6144)
    finally:
        supported.cache_clear()


@pytest.mark.parametrize("draft", [False, True], ids=["main", "nextn"])
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float8_e4m3fn, torch.int8],
    ids=["bf16", "fp8", "int8"],
)
@pytest.mark.parametrize(
    "legacy_env_value", [None, "", "1"], ids=["unset", "empty", "legacy-env-set"]
)
def test_mla_post_load_ignores_legacy_dequant_env(
    monkeypatch, draft, dtype, legacy_env_value
):
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.models import hunyuan_v4_nextn

    # Exercise the real FP8 post-load math on CPU instead of a device kernel.
    monkeypatch.setattr(fp8_utils, "_is_cuda", False)
    if legacy_env_value is None:
        monkeypatch.delenv("MX_ENABLE_DEQUANT_BF16", raising=False)
    else:
        monkeypatch.setenv("MX_ENABLE_DEQUANT_BF16", legacy_env_value)

    weight = torch.arange(1, 41, dtype=torch.float32).reshape(10, 4)
    scales = torch.arange(1, 11, dtype=torch.float32).reshape(10, 1) / 8
    if dtype == torch.float8_e4m3fn:
        # An exactly representable tensor scale isolates flag behavior from
        # additional FP8 requantization error.
        weight[-1, -1] = 448
        scales.fill_(2)
    weight = weight.to(dtype)
    projection = SimpleNamespace(weight=weight)
    if dtype in (torch.int8, torch.float8_e4m3fn):
        projection.weight_scale = scales
    attention = SimpleNamespace(
        kv_b_proj=projection,
        qk_nope_head_dim=2,
        v_head_dim=3,
        w_kc=None,
        w_vc=None,
        w_kc_scale=None,
        w_vc_scale=None,
        w_scale=None,
    )

    class TinyModel(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.start_layer, self.end_layer = 0, 1
            self.layers = [
                SimpleNamespace(
                    self_attn=attention,
                    mlp=SimpleNamespace(num_fused_shared_experts=0),
                )
            ]
            self.decoder = self.layers[0]

    module = hunyuan_v4_nextn if draft else hunyuan_v4
    model_class = module.HYV4ForCausalLMNextN if draft else module.HYV4ForCausalLM
    monkeypatch.setattr(module, "HYV4ModelNextN" if draft else "HYV4Model", TinyModel)
    monkeypatch.setattr(module, "ParallelLMHead", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(module, "LogitsProcessor", lambda *args: nn.Identity())
    monkeypatch.setattr(
        module,
        "get_parallel",
        lambda: SimpleNamespace(pp_group=None, enable_dp_lm_head=False),
    )
    config = SimpleNamespace(
        hidden_size=4,
        vocab_size=8,
        num_hidden_layers=1,
        architectures=["HYV4ForCausalLM"],
    )

    model = model_class(config)
    assert model.enable_dequant_bf16 is False
    model.post_load_weights()

    # Independent MLA contract: each head has two K rows followed by three V
    # rows. INT8 scales apply per output row, regardless of the storage path.
    reference = weight.float()
    if dtype in (torch.int8, torch.float8_e4m3fn):
        reference = reference * scales
    reference = reference.reshape(2, 5, 4)
    expected_k = reference[:, :2]
    expected_v = reference[:, 2:].transpose(1, 2)
    actual_k = attention.w_kc.float()
    actual_v = attention.w_vc.float()
    if dtype == torch.float8_e4m3fn:
        assert attention.w_kc.dtype == attention.w_vc.dtype == dtype
        assert attention.w_vc_scale is None
        actual_k = actual_k * attention.w_scale
        actual_v = actual_v * attention.w_scale
    elif dtype == torch.int8:
        expected_k = expected_k.to(torch.bfloat16).float()
        assert attention.w_vc.dtype == torch.int8
        assert attention.w_vc_scale is not None
        actual_v = actual_v * attention.w_vc_scale
    else:
        assert attention.w_vc.dtype == torch.bfloat16
        assert attention.w_vc_scale is None
        expected_k = expected_k.to(torch.bfloat16).float()
        expected_v = expected_v.to(torch.bfloat16).float()
    torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
