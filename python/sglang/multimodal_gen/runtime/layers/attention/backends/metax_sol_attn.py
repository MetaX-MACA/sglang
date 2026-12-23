"""MetaX SOL attention backend for MiniMax H3 (MACA).

Wraps the metax_sol orchestration package (pilot-based K8/response16/
local16 sparse routing with MACA extensions) as a standard selectable
attention backend. Configuration follows the shared
``--attention-backend-config`` surface: ``dense_steps`` (initial dense
FA2 steps, default 5) and ``tau`` (video selection threshold, default
-0.37).
"""

from dataclasses import dataclass
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.layers.attention.metax_sol.settings import (
    DEFAULT_DENSE_STEPS,
    DEFAULT_TAU,
    parse_route_config,
    route_config,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _resolve_config() -> tuple[int, float]:
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    try:
        args = get_global_server_args()
    except ValueError:
        # Direct model callers may not have initialized a serving context.
        args = None
    return route_config(args)


class MetaxSolAttentionBackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [128]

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


@dataclass
class MetaxSolAttentionMetadata(AttentionMetadata):
    dense_steps: int = DEFAULT_DENSE_STEPS
    tau: float = DEFAULT_TAU


class MetaxSolAttentionMetadataBuilder(AttentionMetadataBuilder):
    def build(
        self, current_timestep: int = 0, **kwargs: Any
    ) -> MetaxSolAttentionMetadata:
        config = kwargs.get("attention_backend_config") or {}
        dense_steps, tau = parse_route_config({**config, **kwargs})
        return MetaxSolAttentionMetadata(
            current_timestep=current_timestep, dense_steps=dense_steps, tau=tau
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

        if causal:
            raise ValueError("metax_sol_attn requires non-causal self-attention")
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

        if isinstance(attn_metadata, MetaxSolAttentionMetadata):
            dense_steps, tau = attn_metadata.dense_steps, attn_metadata.tau
            step = attn_metadata.current_timestep
        else:
            dense_steps, tau = self.config
            context = get_forward_context_or_none()
            step = (context.current_timestep or 0) if context is not None else 0
        sparse = (
            self.is_trunk
            and step >= dense_steps
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape == key.shape == value.shape
            and query.shape[-1] == 128
            and self.softmax_scale == 128**-0.5
        )
        if sparse:
            logger.info_once(
                "MiniMax-H3 metax_sol_attn dense_steps=%s tau=%s", dense_steps, tau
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
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        batch, length = query.shape[:2]
        bounds = tuple(i * length for i in range(batch + 1))
        out = self.forward_varlen(
            query.reshape(-1, query.shape[-2], query.shape[-1]),
            key.reshape(-1, key.shape[-2], key.shape[-1]),
            value.reshape(-1, value.shape[-2], value.shape[-1]),
            cu_seqlens=torch.tensor(
                bounds,
                device=query.device,
                dtype=torch.int32,
            ),
            max_seqlen=length,
            cu_seqlens_host=bounds,
            attn_metadata=attn_metadata,
        )
        return out.reshape(query.shape)
