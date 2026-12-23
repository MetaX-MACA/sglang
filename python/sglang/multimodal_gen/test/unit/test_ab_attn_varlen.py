# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified AB-Attention packed-varlen integration & Wan2.2 isolation."""

import math
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends import ab_attn as ab_mod
from sglang.multimodal_gen.runtime.layers.attention.backends.ab_attn import (
    AbAttentionImpl,
    AbAttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


def test_build_packed_varlen_metadata():
    sparse = torch.tensor([1, 2, 4, 5, 6])
    dense = torch.tensor([0, 3])
    meta = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=7,
        sparse_idx=sparse,
        dense_idx=dense,
        ab_cfg={"ab_dense_steps": 2, "ab_dense_layers": 3, "ab_sample_pages": 32},
    )
    assert meta.dense_steps == 2
    assert meta.dense_layers == 3
    assert meta.refresh_interval == 4
    assert meta.sample_pages == 32
    assert meta.used_local == 7
    assert meta.sparse_idx.tolist() == [1, 2, 4, 5, 6]
    assert meta.dense_idx.tolist() == [0, 3]

    # Pure-sparse case without dense tokens yields empty dense_idx tensor.
    pure = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=8, sparse_idx=torch.arange(8)
    )
    assert pure.dense_idx.numel() == 0

    # Too few or missing sparse tokens disable packed-varlen sparse routing cleanly.
    bad = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=5, sparse_idx=torch.tensor([0, 1, 2])
    )
    assert bad.sparse_idx is None

    # Non-positive ab_sample_pages is clamped to 1 rather than crashing build_plan.
    clamped = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=8,
        sparse_idx=torch.arange(8),
        ab_cfg={"ab_sample_pages": 0},
    )
    assert clamped.sample_pages == 1


def test_wan22_invariants_preserved(monkeypatch):
    monkeypatch.setattr(ab_mod, "ab_available", True)

    with pytest.raises(ValueError, match="causal"):
        AbAttentionImpl(7, 128, 128**-0.5, causal=True, prefix="blocks.0.attn1.impl")
    with pytest.raises(ValueError, match="head_dim=128"):
        AbAttentionImpl(7, 64, 64**-0.5, causal=False, prefix="blocks.0.attn1.impl")
    with pytest.raises(ValueError, match="Invalid prefix"):
        AbAttentionImpl(7, 128, 128**-0.5, causal=False, prefix="invalid.prefix")

    wan_impl = AbAttentionImpl(7, 128, 128**-0.5, prefix="blocks.3.attn1.impl")
    h3_impl = AbAttentionImpl(7, 128, 128**-0.5, prefix="blocks.3.attn")
    assert wan_impl.layer_idx == 3
    assert h3_impl.layer_idx == 3

    calls = []
    monkeypatch.setattr(
        h3_impl,
        "_dense_varlen_fallback",
        lambda q, k, v, c, m, ch: calls.append(m) or v,
    )
    cu = torch.tensor([0, 16], dtype=torch.int32)
    t = torch.randn(16, 7, 128, dtype=torch.bfloat16)
    with set_forward_context(current_timestep=0, attn_metadata=None):
        h3_impl.forward_varlen(t, t, t, cu_seqlens=cu, max_seqlen=16)
    assert calls == [16]


def test_is_varlen_sparse_step_respects_dense_steps_and_layers(monkeypatch):
    monkeypatch.setattr(ab_mod, "ab_available", True)
    monkeypatch.setattr(ab_mod, "_FORCE_DENSE", False)
    meta = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=100,
        sparse_idx=torch.arange(100),
        ab_cfg={"ab_dense_steps": 2, "ab_dense_layers": 2},
    )
    impl_l0 = AbAttentionImpl(7, 128, 128**-0.5, prefix="blocks.0.attn")
    impl_l2 = AbAttentionImpl(7, 128, 128**-0.5, prefix="blocks.2.attn")
    # step 1 & 2 inside window: layers 0..1 stay dense, layer 2+ runs sparse
    assert not impl_l0._is_varlen_sparse_step(meta, 1)
    assert not impl_l0._is_varlen_sparse_step(meta, 2)
    assert impl_l2._is_varlen_sparse_step(meta, 1)
    # outside window: every layer (layer 0 included) runs sparse
    assert impl_l0._is_varlen_sparse_step(meta, 3)


def test_forward_varlen_edge_cases_tail_zero_dense_and_truncation(monkeypatch):
    monkeypatch.setattr(ab_mod, "ab_available", True)
    monkeypatch.setattr(ab_mod, "_FORCE_DENSE", False)

    seen = {}

    class _FakeAB:
        @staticmethod
        def build_plan(q, k, *, sample_pages, seed):
            seen["plan_tokens"] = q.shape[2]
            return ("plan",)

        @staticmethod
        def apply_plan(q, k, v, plan, *, return_lse=False):
            seen["apply_tokens"] = q.shape[2]
            out = torch.ones_like(q) * 2.0
            if return_lse:
                lse = torch.zeros(q.shape[:3], dtype=torch.float32)
                return out, lse
            return out

    def _fake_fa(q, k, v, dropout_p=0.0, softmax_scale=1.0, causal=False, return_attn_probs=False):
        if return_attn_probs:
            seen["merge_k_tokens"] = k.shape[1]
            out = torch.ones_like(q) * 3.0
            lse = torch.zeros(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32)
            return out, lse, None
        seen["dense_q_tokens"] = q.shape[1]
        return torch.ones_like(q) * 5.0

    def _fake_merge(v_out, v_lse, d_out, d_lse):
        seen["merged"] = True
        return v_out + d_out, v_lse

    monkeypatch.setattr(ab_mod, "_ab", _FakeAB, raising=False)
    monkeypatch.setattr(ab_mod, "flash_attn_func", _fake_fa, raising=False)
    monkeypatch.setattr(ab_mod, "_merge_lse_state", _fake_merge)
    monkeypatch.setattr(
        ab_mod,
        "_PLAN_STREAMER",
        SimpleNamespace(acquire=lambda *args: None, publish=lambda *args: None),
    )

    impl = AbAttentionImpl(2, 128, 128**-0.5, prefix="blocks.0.attn")
    cu = torch.tensor([0, 140], dtype=torch.int32)

    # 1) dense_idx empty and n_sparse % 4 != 0: tail rows must be densely filled, padding zeroed.
    meta1 = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=135,
        sparse_idx=torch.arange(135),
        dense_idx=None,
        ab_cfg={"ab_dense_steps": 0, "ab_sample_pages": 1},
    )
    q = torch.randn(144, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with set_forward_context(current_timestep=0, attn_metadata=meta1):
        out1 = impl.forward_varlen(q, k, v, cu_seqlens=cu, max_seqlen=144)
    assert seen["apply_tokens"] == 132
    assert seen["merge_k_tokens"] == 3
    assert seen["dense_q_tokens"] == 3
    assert torch.all(out1[:132] == 5.0)
    assert torch.all(out1[132:135] == 5.0)
    assert torch.all(out1[135:] == 0.0)

    # 2) Non-4-aligned dense tokens (8) & sparse tail (1): zero tokens dropped in merge_k & dense_q.
    seen.clear()
    meta2 = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=141,
        sparse_idx=torch.arange(133),
        dense_idx=torch.arange(133, 141),
        ab_cfg={"ab_dense_steps": 0, "ab_sample_pages": 1},
    )
    with set_forward_context(current_timestep=0, attn_metadata=meta2):
        out2 = impl.forward_varlen(q, k, v, cu_seqlens=cu, max_seqlen=144)
    assert seen["merge_k_tokens"] == 9
    assert seen["dense_q_tokens"] == 9
    assert torch.all(out2[141:] == 0.0)

    # 3) Short sequence (n_sparse4 <= sample_pages * 128) cleanly uses dense fallback.
    dense_calls = []
    monkeypatch.setattr(
        impl,
        "_dense_varlen_fallback",
        lambda _q, _k, _v, _c, m, _ch: dense_calls.append(m) or _v,
    )
    meta_short = AbAttentionMetadataBuilder().build_packed_varlen(
        used_local=128,
        sparse_idx=torch.arange(128),
        ab_cfg={"ab_dense_steps": 0, "ab_sample_pages": 1},
    )
    with set_forward_context(current_timestep=0, attn_metadata=meta_short):
        impl.forward_varlen(q[:128], k[:128], v[:128], cu_seqlens=cu, max_seqlen=128)
    assert dense_calls == [128]

    # 4) Truncated query (< meta.used_local) and multi-sequence cu_seqlens fall back to dense without OOB.
    dense_calls.clear()
    with set_forward_context(current_timestep=0, attn_metadata=meta2):
        impl.forward_varlen(
            q[:136], k[:136], v[:136], cu_seqlens=torch.tensor([0, 136], dtype=torch.int32), max_seqlen=136
        )
        impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=torch.tensor([0, 70, 141], dtype=torch.int32),
            max_seqlen=71,
        )
    assert dense_calls == [136, 71]

    # 5) Trailing-padding 3-element cu_seqlens [0, used, total] runs sparse when enabled, while 4-element falls back.
    impl_pad = AbAttentionImpl(
        2, 128, 128**-0.5, prefix="blocks.0.attn", packed_trailing_padding=True
    )
    pad_dense_calls = []
    monkeypatch.setattr(
        impl_pad,
        "_dense_varlen_fallback",
        lambda q_, k_, v_, cu_, max_seqlen, cu_host=None: pad_dense_calls.append(
            max_seqlen
        )
        or q_,
    )
    seen.clear()
    with set_forward_context(current_timestep=0, attn_metadata=meta2):
        impl_pad.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=torch.tensor([0, 141, 144], dtype=torch.int32),
            max_seqlen=141,
            cu_seqlens_host=(0, 141, 144),
        )
        impl_pad.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=torch.tensor([0, 70, 141, 144], dtype=torch.int32),
            max_seqlen=71,
            cu_seqlens_host=(0, 70, 141, 144),
        )
    assert seen["apply_tokens"] == 132
    assert pad_dense_calls == [71]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires MACA/CUDA GPU")
def test_gpu_lse_partition_merge_matches_full_dense():
    from flash_attn import flash_attn_func
    from flashinfer import merge_state

    torch.manual_seed(0)
    n_v, n_o, h, d = 512, 37, 4, 128
    q = torch.randn(1, n_v, h, d, device="cuda", dtype=torch.bfloat16)
    k_v = torch.randn(1, n_v, h, d, device="cuda", dtype=torch.bfloat16)
    v_v = torch.randn(1, n_v, h, d, device="cuda", dtype=torch.bfloat16)
    k_o = torch.randn(1, n_o, h, d, device="cuda", dtype=torch.bfloat16)
    v_o = torch.randn(1, n_o, h, d, device="cuda", dtype=torch.bfloat16)

    scale = d**-0.5
    inv_ln2 = 1.0 / math.log(2.0)
    full = flash_attn_func(
        q,
        torch.cat([k_v, k_o], dim=1),
        torch.cat([v_v, v_o], dim=1),
        softmax_scale=scale,
        causal=False,
    )[0]
    o1, lse1, _ = flash_attn_func(
        q, k_v, v_v, softmax_scale=scale, causal=False, return_attn_probs=True
    )
    o2, lse2, _ = flash_attn_func(
        q, k_o, v_o, softmax_scale=scale, causal=False, return_attn_probs=True
    )
    merged, _ = merge_state(
        o1[0].contiguous(),
        (lse1[0].transpose(0, 1) * inv_ln2).float().contiguous(),
        o2[0].contiguous(),
        (lse2[0].transpose(0, 1) * inv_ln2).float().contiguous(),
    )
    max_diff = (merged - full).abs().max().item()
    assert max_diff < 2e-2, f"LSE partition merge drift too high: {max_diff}"


def test_auxiliary_component_skips_global_sparse_ab_attn(monkeypatch):
    import sglang.multimodal_gen.runtime.layers.attention.selector as selector_mod
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    class _Args(ServerArgs):
        def __init__(self) -> None:
            self.attention_backend = "ab_attn"
            self._explicit_arg_names = {"attention_backend"}

    class _FakeAB:
        @classmethod
        def get_enum(cls):
            return AttentionBackendEnum.AB_ATTN

        @classmethod
        def unsupported_requirements(cls, _req):
            return ()

    class _FakeFA:
        @classmethod
        def get_enum(cls):
            return AttentionBackendEnum.FA

        @classmethod
        def unsupported_requirements(cls, _req):
            return ()

    monkeypatch.setattr(selector_mod, "get_global_forced_attn_backend", lambda: None)
    monkeypatch.setattr(selector_mod, "get_component_forced_attn_backend", lambda: None)
    monkeypatch.setattr(selector_mod, "get_global_server_args", lambda: _Args())
    monkeypatch.setattr(
        selector_mod,
        "_cached_get_attn_backend",
        lambda _hs, _dt, _sup, sb: _FakeAB if sb == AttentionBackendEnum.AB_ATTN else _FakeFA,
    )

    with selector_mod.component_attn_backend_context_manager(
        None,
        component_name="text_encoder",
        allow_global_backend_fallback=True,
    ):
        aux_be = selector_mod.get_attn_backend(72, torch.bfloat16)
    assert aux_be is _FakeFA

    with selector_mod.component_attn_backend_context_manager(
        None,
        component_name="transformer",
        allow_global_backend_fallback=False,
    ):
        dit_be = selector_mod.get_attn_backend(128, torch.bfloat16)
    assert dit_be is _FakeAB
