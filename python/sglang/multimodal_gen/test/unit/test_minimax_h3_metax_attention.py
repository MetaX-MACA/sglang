# SPDX-License-Identifier: Apache-2.0
"""MetaX H3 attention contracts without vendor extensions or accelerators."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends import (
    block_sparse_attn,
    metax_sol_attn,
)
from sglang.multimodal_gen.runtime.layers.attention.metax_sol import (
    REQUIRED_EXTENSIONS,
    service,
    settings,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.cuda import (
    _AbAttentionBackendResolver,
    _BlockSparseAttentionBackendResolver,
)


def test_sol_metadata_and_schedule():
    backend = metax_sol_attn.MetaxSolAttentionBackend
    assert backend.get_enum().is_sparse
    assert backend.get_supported_head_sizes() == [128]
    builder = backend.get_builder_cls()()
    default = builder.build()
    assert (default.current_timestep, default.dense_steps, default.tau) == (0, 5, -0.37)
    config = {"dense_steps": 3, "tau": -0.25}
    metadata = builder.build(current_timestep=2, attention_backend_config=config)
    assert metadata == backend.get_metadata_cls()(2, 3, -0.25)
    args = SimpleNamespace(attention_backend_config=config)
    assert settings.warmup_route_steps(args, 4) == (0, 3)
    assert settings.warmup_route_steps(args, 2) == (0, 1)


@pytest.mark.parametrize(
    "bad", [{"dense_steps": -1}, {"tau": float("nan")}, {"tau": float("inf")}]
)
def test_sol_rejects_invalid_config(bad):
    with pytest.raises(ValueError):
        metax_sol_attn.MetaxSolAttentionMetadataBuilder().build(**bad)
    with pytest.raises(ValueError):
        settings.route_config(SimpleNamespace(attention_backend_config=bad))


@pytest.mark.parametrize(
    "prefix,step,sparse",
    [("blocks.0", 1, False), ("blocks.0", 2, True), ("token_refiner.0", 2, False)],
)
def test_sol_keeps_batch_boundaries_and_routes(monkeypatch, prefix, step, sparse):
    monkeypatch.setattr(service, "extension_available", lambda: True)
    monkeypatch.setattr(metax_sol_attn, "_resolve_config", lambda: (5, -0.37))
    kernel = Mock(side_effect=lambda q, k, v, **kwargs: v)
    monkeypatch.setattr(service, "varlen", kernel)
    impl = metax_sol_attn.MetaxSolAttentionImpl(2, 128, False, 128**-0.5, prefix=prefix)
    x = torch.zeros(2, 4, 2, 128, dtype=torch.bfloat16)
    metadata = metax_sol_attn.MetaxSolAttentionMetadataBuilder().build(
        current_timestep=step, dense_steps=2, tau=0.125
    )
    assert impl.forward(x, x, x, metadata).shape == x.shape
    kwargs = kernel.call_args.kwargs
    assert kwargs["cu_seqlens_host"] == (0, 4, 8)
    assert kwargs["cu_seqlens"].tolist() == [0, 4, 8]
    assert kwargs["max_seqlen"] == 4
    assert kwargs["sparse"] is sparse
    assert kwargs["tau"] == 0.125


def test_sol_build_and_runtime_require_quantization(tmp_path, monkeypatch):
    runtime = Path(service.__file__).parent
    hook = Path(__file__).resolve().parents[3] / "kernels/metax_sol_attn/build_hook.py"
    complete = runpy.run_path(str(hook))["_extensions_complete"]
    monkeypatch.setitem(complete.__globals__, "_RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(service, "__file__", str(tmp_path / "service.py"))
    (tmp_path / "__init__.py").write_text((runtime / "__init__.py").read_text())
    for name in REQUIRED_EXTENSIONS:
        if "/" not in name:
            (tmp_path / name).touch()
    assert not complete()
    assert not service.extension_available.__wrapped__()
    (tmp_path / "quantization").mkdir()
    (tmp_path / "quantization/sol_attn_fp8.so").touch()
    assert complete()
    assert service.extension_available.__wrapped__()


def test_block_sparse_checks_vendor_kernel_before_selection(monkeypatch):
    resolve = _BlockSparseAttentionBackendResolver.resolve
    monkeypatch.setitem(sys.modules, "block_sparse_attn", None)
    assert resolve(None) is AttentionBackendEnum.TORCH_SDPA
    package = SimpleNamespace(block_sparse_attn_func=None)
    monkeypatch.setitem(sys.modules, "block_sparse_attn", package)
    assert resolve(None) is AttentionBackendEnum.TORCH_SDPA
    package.block_sparse_attn_func = Mock()
    assert resolve(None).endswith(".BlockSparseAttentionBackend")


def test_block_sparse_short_document_does_not_include_padding(monkeypatch):
    monkeypatch.setattr(block_sparse_attn.current_platform, "is_npu", lambda: False)
    kernel = Mock()
    monkeypatch.setattr(
        block_sparse_attn, "load_maca_block_sparse_kernel", lambda: kernel
    )
    impl = block_sparse_attn.BlockSparseAttentionImpl(1, 64, False, 0.125)
    x = torch.ones(1, 5, 1, 64)
    actual = impl._maca_block_sparse_attention(x, x, x, 0.5)
    torch.testing.assert_close(actual, x)
    kernel.assert_not_called()


def test_ab_resolver_uses_backend_availability(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.attention.backends import ab_attn

    monkeypatch.setattr(ab_attn, "ab_available", False)
    with pytest.raises(ImportError, match="ab_attention"):
        _AbAttentionBackendResolver.resolve(None)
    monkeypatch.setattr(ab_attn, "ab_available", True)
    assert _AbAttentionBackendResolver.resolve(None).endswith(".AbAttentionBackend")
