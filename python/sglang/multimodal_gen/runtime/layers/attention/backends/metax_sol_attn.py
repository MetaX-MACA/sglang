# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""MetaX SOL attention backend for MiniMax H3 (MACA).

Wraps the metax_sol orchestration package (pilot-based K8/response16/
local16 sparse routing with MACA extensions) as a standard selectable
attention backend. Configuration follows the shared
``--attention-backend-config`` surface: ``dense_steps`` (initial dense
FA2 steps, default 5) and ``tau`` (video selection threshold, default
-0.37).
"""
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Route announcement fires once per process, not per attention layer.
_route_logged = False

_DEFAULT_DENSE_STEPS = 5
_DEFAULT_TAU = -0.37


def _resolve_config() -> tuple[int, float] | None:
    try:
        from sglang.multimodal_gen.runtime.server_args import (
            get_global_server_args,
        )

        cfg = getattr(
            get_global_server_args(), "attention_backend_config", None
        ) or {}
        dense_steps = int(cfg.get("dense_steps", _DEFAULT_DENSE_STEPS))
        tau = float(cfg.get("tau", _DEFAULT_TAU))
        if dense_steps < 0:
            raise ValueError(f"dense_steps must be >= 0, got {dense_steps}")
        return dense_steps, tau
    except Exception:
        return None


class MetaxSolAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 96, 128]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.METAX_SOL_ATTN

    @staticmethod
    def get_impl_cls() -> type["MetaxSolAttentionImpl"]:
        return MetaxSolAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["MetaxSolAttentionMetadata"]:
        return MetaxSolAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["MetaxSolAttentionMetadataBuilder"]:
        return MetaxSolAttentionMetadataBuilder


class MetaxSolAttentionMetadata(AttentionMetadata):
    dense_steps: int = _DEFAULT_DENSE_STEPS
    tau: float = _DEFAULT_TAU


class MetaxSolAttentionMetadataBuilder:
    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(self, **kwargs: dict[str, Any]) -> MetaxSolAttentionMetadata:
        return MetaxSolAttentionMetadata(
            dense_steps=int(kwargs.get("dense_steps", _DEFAULT_DENSE_STEPS)),
            tau=float(kwargs.get("tau", _DEFAULT_TAU)),
        )


class MetaxSolAttentionImpl(AttentionImpl):
    """Packed-varlen attention routed through the metax_sol kernels.

    Steps before ``dense_steps`` run dense flash; later steps run the
    pilot-based sparse path on the video segment while every other
    segment stays dense flash.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        from sglang.multimodal_gen.runtime.layers.attention.metax_sol.service import (
            extension_available,
        )

        self.causal = causal
        self.softmax_scale = softmax_scale
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        # SOL targets the DiT trunk blocks; the token refiner keeps the
        # dense flash path at every step.
        self.is_trunk = prefix.startswith("blocks.")
        if not extension_available():
            raise ImportError(
                "metax_sol_attn backend requires the compiled MACA "
                "extensions (run python/sglang/kernels/metax_sol_attn/"
                "build.sh)"
            )
        self.config = _resolve_config()

    def _current_step(self) -> int:
        try:
            from sglang.multimodal_gen.runtime.managers.forward_context import (
                get_forward_context,
            )

            return int(get_forward_context().current_timestep or 0)
        except Exception:
            return 0

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.layers.attention.metax_sol.service import (
            varlen as metax_sol_varlen,
        )

        if attn_metadata is not None:
            dense_steps, tau = attn_metadata.dense_steps, attn_metadata.tau
        elif self.config is not None:
            dense_steps, tau = self.config
        else:
            dense_steps, tau = _DEFAULT_DENSE_STEPS, _DEFAULT_TAU
        sparse = self.is_trunk and self._current_step() >= dense_steps
        global _route_logged
        if sparse and not _route_logged:
            _route_logged = True
            logger.info(
                "MiniMax-H3 attention route=metax_sol_k8_response16_local16 "
                "step=%s dense_steps=%s tau=%s",
                self._current_step(),
                dense_steps,
                tau,
            )
        return metax_sol_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            scale=self.softmax_scale,
            sparse=sparse,
            tau=tau,
            dense_flash=True,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        out = self.forward_varlen(
            query.reshape(-1, query.shape[-2], query.shape[-1]),
            key.reshape(-1, key.shape[-2], key.shape[-1]),
            value.reshape(-1, value.shape[-2], value.shape[-1]),
            cu_seqlens=torch.tensor(
                [0, query.shape[0] * query.shape[1]],
                device=query.device,
                dtype=torch.int32,
            ),
            max_seqlen=query.shape[1],
            cu_seqlens_host=(0, query.shape[0] * query.shape[1]),
            attn_metadata=attn_metadata,
        )
        return out.reshape(query.shape)
