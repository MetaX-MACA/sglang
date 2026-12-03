# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from dataclasses import dataclass
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
BSA_BLOCK_SIZE = 128


def _detect_kernel_provider() -> str:
    """Pick the block-sparse kernel stack available on this hardware.

    - ``"npu"``: the ``attentions`` package (sgl-kernel-npu, Ascend NPU)
      registers the ``torch.ops.attentions`` estimate/ada ops.
    - ``"maca"``: the MetaX ``block_sparse_attn`` package ships the
      Wan2.2-style ``block_sparse_attn_func`` plus a mean-pool block mask.

    The check is lazy so importing this module never fails on hardware that
    only ships one of the two stacks (or neither, when the backend is simply
    not selected).
    """
    try:
        import attentions  # noqa: F401

        return "npu"
    except ImportError:
        pass
    try:
        import block_sparse_attn  # noqa: F401

        return "maca"
    except ImportError as e:
        raise ImportError(
            "The BLOCK_SPARSE_ATTN backend needs either the 'attentions' "
            "package (sgl-kernel-npu, Ascend NPU) or the 'block_sparse_attn' "
            "package (MetaX MACA); neither is importable."
        ) from e


class BlockSparseAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.BLOCK_SPARSE_ATTN

    @staticmethod
    def get_impl_cls() -> type["BlockSparseAttentionImpl"]:
        return BlockSparseAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["BlockSparseAttentionMetadata"]:
        return BlockSparseAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["BlockSparseAttentionMetadataBuilder"]:
        return BlockSparseAttentionMetadataBuilder


@dataclass
class BlockSparseAttentionMetadata(AttentionMetadata):
    current_timestep: int
    skip_first_steps: int
    sparsity: float
    block_frame_stride: int


class BlockSparseAttentionMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(
        self,
        current_timestep: int,
        skip_first_steps: int,
        sparsity: float,
        raw_latent_shape: list[int],
        patch_size: tuple[int, int, int],
        **kwargs: dict[str, Any],
    ) -> BlockSparseAttentionMetadata:
        """
        Builds BlockSparseAttention metadata.

        Args:
            current_timestep: The current diffusion timestep.
            skip_first_steps: Number of initial timesteps to skip before applying
                sparsity. Must be non‑negative.
            sparsity: Fraction of tokens to drop (block‑wise) in the block sparse
                attention mechanism. Must be in the range [0.0, 1.0).
            raw_latent_shape: Shape of the latent tensor before patching.
            patch_size: Patch size as (T, height, width). Only the height
                and width components are used to divide the latent dimensions.
            **kwargs: Additional keyword arguments (ignored, but accepted for
                compatibility with base class or calling conventions).

        Returns:
            BlockSparseAttentionMetadata
        Note:
            The `block_frame_stride` is needed to set the first blocks to be non-sparse.
        """
        if not (skip_first_steps >= 0 and 0.0 <= sparsity < 1.0):
            raise ValueError(
                (
                    "Invalid attention metadata values."
                    f"Sparsity should be in [0.0, 1.0), skip_first_steps should be non-negative."
                    f"Got sparsity={sparsity}, skip_first_steps={skip_first_steps}"
                )
            )

        if sparsity == 0.0:
            logger.warning(
                (
                    "Sparsity is set to 0.0, which means no tokens will be dropped."
                    "For better performance use Laser Attention or increase sparsity."
                )
            )

        if len(raw_latent_shape) >= 5:
            latent_height, latent_width = raw_latent_shape[3:5]
        else:
            latent_height, latent_width = raw_latent_shape[-2:]

        latent_height //= patch_size[1]
        latent_width //= patch_size[2]

        frame_stride = latent_height * latent_width
        block_frame_stride = (frame_stride + BSA_BLOCK_SIZE - 1) // BSA_BLOCK_SIZE

        return BlockSparseAttentionMetadata(
            current_timestep=current_timestep,
            skip_first_steps=skip_first_steps,
            sparsity=sparsity,
            block_frame_stride=block_frame_stride,
        )


class BlockSparseAttentionImpl(AttentionImpl):
    """Block-sparse attention over one shared contract, two kernel stacks.

    ``forward`` keeps the historical batched ``[B, S, H, D]`` interface and
    ``forward_varlen`` adds the packed ``[T, H, D]`` + ``cu_seqlens`` interface
    used by models whose attention core routes multi-document sequences (e.g.
    MiniMax H3). Both entries share the same per-provider kernels:

    - Ascend NPU: ``torch.ops.attentions`` stride-sampled block estimate +
      adaptive block-sparse attention, dense fallback LaserAttention.
    - MetaX MACA: ``block_sparse_attn.block_sparse_attn_func`` with a
      mean-pool + top-k block mask, dense fallback scaled-dot-product
      attention.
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
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.provider = _detect_kernel_provider()
        # Parameters follow the shared --attention-backend-config surface:
        # sparsity (block-drop fraction) and skip_first_steps (dense prefix).
        self.default_sparsity = 0.65
        self.default_skip_first_steps = 0
        try:
            from sglang.multimodal_gen.runtime.server_args import (
                get_global_server_args,
            )

            cfg = getattr(
                get_global_server_args(), "attention_backend_config", None
            ) or {}
            if "sparsity" in cfg:
                self.default_sparsity = float(cfg["sparsity"])
            if "skip_first_steps" in cfg:
                self.default_skip_first_steps = int(cfg["skip_first_steps"])
        except Exception:
            pass
        if not (0.0 <= self.default_sparsity < 1.0):
            raise ValueError(
                f"attention-backend-config sparsity must be in [0.0, 1.0), "
                f"got {self.default_sparsity}"
            )

        self.laser_attn_impl = None
        self._bsa_func = None
        if self.provider == "npu":
            # Imported lazily: laser_attn hard-requires the NPU attentions
            # package and must not break this module on other hardware.
            from sglang.multimodal_gen.runtime.layers.attention.backends.laser_attn import (
                LaserAttentionBackend,
            )

            self.block_size = BSA_BLOCK_SIZE
            self.stride = 8
            self.default_tokens = 214748647
            self.laser_attn_impl = LaserAttentionBackend.get_impl_cls()(
                num_heads,
                head_size,
                causal,
                softmax_scale,
                num_kv_heads,
                prefix,
                **extra_impl_args,
            )
        else:
            import block_sparse_attn as bsa_pkg

            self.block_m = BSA_BLOCK_SIZE
            self.block_n = BSA_BLOCK_SIZE
            self._bsa_func = bsa_pkg.block_sparse_attn_func
        logger.info_once(
            f"BlockSparseAttention initialized (provider={self.provider})"
        )

    # ------------------------------------------------------------------ NPU

    def _get_estimate_mask(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        sparsity: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.attentions.sparse_block_estimate(
            query=query,
            key=key,
            actual_seq_lengths=None,
            actual_seq_lengths_kv=None,
            input_layout="BNSD",
            stride=self.stride,
            sparse_size=self.block_size,
            num_heads=query.shape[1],
            num_key_value_heads=key.shape[1],
            scale_value=self.softmax_scale / self.stride,
            threshold=1.0,
            causal=self.causal,
            keep_sink=True,
            keep_recent=True,
            row_sparse=1.0 - sparsity,
        )

    def _block_sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        smask: torch.Tensor,
        sct: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.attentions.ada_block_sparse_attention(
            query=query,
            key=key,
            value=value,
            sparse_mask=smask,
            sparse_count_table=sct,
            input_layout="BNSD",
            sparse_size=self.block_size,
            num_heads=query.shape[1],
            num_key_value_heads=key.shape[1],
            scale_value=self.softmax_scale,
            causal=self.causal,
            inner_precise=1,
            pre_tokens=self.default_tokens,
            next_tokens=self.default_tokens,
            actual_seq_lengths=None,
            actual_seq_lengths_kv=None,
        )

    def _get_smask(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        block_frame_stride: int,
        sparsity: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        smask, sct = self._get_estimate_mask(
            query,
            key,
            sparsity,
        )

        seq_len = smask.shape[2]

        # Set the first blocks to be non-sparse to ensure the quality of the first few steps
        smask[:, :, :block_frame_stride, :seq_len] = 1
        smask[:, :, :seq_len, :block_frame_stride] = 1
        smask = smask.to(torch.int8)
        sct = smask.sum(dim=-1, dtype=torch.int32)
        return smask, sct

    def _adaptive_block_sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_frame_stride: int,
        sparsity: float,
    ) -> torch.Tensor:
        # TODO Currently implementation for BSND input layout has quality issues
        # When the implementation is improved, transposes can be removed
        q = query.permute(0, 2, 1, 3).contiguous()
        k = key.permute(0, 2, 1, 3).contiguous()
        v = value.permute(0, 2, 1, 3).contiguous()

        smask, sct = self._get_smask(
            q,
            k,
            block_frame_stride,
            sparsity,
        )
        output = self._block_sparse_attention(q, k, v, smask, sct)
        output = output.permute(0, 2, 1, 3).contiguous()

        return output

    # ----------------------------------------------------------------- MACA

    def _generate_block_mask(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        sparsity: float,
    ) -> torch.Tensor:
        """Mean-pool + top-k per-head block mask (Wan2.2 strategy).

        q, k: [B, S, H, D]; returns bool [B, H, num_q_blocks, num_kv_blocks].
        """
        batch_size, q_len, nheads, dim = q.shape
        kv_len = k.shape[1]

        num_q_blocks = q_len // self.block_m
        num_kv_blocks = kv_len // self.block_n

        num_block = int(num_kv_blocks * (1 - sparsity))
        topk = max(10, num_block)
        topk = min(topk, num_kv_blocks)

        q_w = q.view(batch_size, num_q_blocks, self.block_m, nheads, dim)
        k_w = k.view(batch_size, num_kv_blocks, self.block_n, nheads, dim)
        q_pooled = q_w.mean(dim=2).transpose(1, 2).contiguous()
        k_pooled = k_w.mean(dim=2).transpose(1, 2).contiguous()

        attention_scores = torch.matmul(
            q_pooled, k_pooled.transpose(-2, -1)
        ) * (dim**-0.5)

        topk_indices = torch.topk(
            attention_scores, k=topk, dim=-1, sorted=False
        ).indices

        sparse_mask = torch.zeros(
            batch_size,
            nheads,
            num_q_blocks,
            num_kv_blocks,
            device=q.device,
            dtype=torch.bool,
        )
        sparse_mask.scatter_(-1, topk_indices, True)
        return sparse_mask

    def _run_bsa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sparsity: float,
    ) -> torch.Tensor:
        """Wan2.2 block-sparse attention on padded [B, S, H, D] tensors."""
        batch_size, seqlen, num_heads, _ = q.shape
        seqlen_kv = k.shape[1]

        block_mask = self._generate_block_mask(q, k, sparsity)

        compute_dtype = torch.bfloat16
        q_f = q.reshape(batch_size * seqlen, num_heads, -1).to(compute_dtype)
        k_f = k.reshape(batch_size * seqlen_kv, num_heads, -1).to(compute_dtype)
        v_f = v.reshape(batch_size * seqlen_kv, num_heads, -1).to(compute_dtype)

        cu_seqlens_q = torch.arange(
            0, (batch_size + 1) * seqlen, seqlen, device=q.device, dtype=torch.int32
        )
        cu_seqlens_k = torch.arange(
            0,
            (batch_size + 1) * seqlen_kv,
            seqlen_kv,
            device=q.device,
            dtype=torch.int32,
        )
        head_mask_type = torch.ones(num_heads, device=q.device, dtype=torch.int32)

        out = self._bsa_func(
            q_f,
            k_f,
            v_f,
            cu_seqlens_q,
            cu_seqlens_k,
            head_mask_type,
            None,  # streaming_info
            block_mask,  # base_blockmask
            seqlen,  # max_seqlen_q_
            seqlen_kv,  # max_seqlen_k_
            0.0,  # p_dropout
            deterministic=False,
            softmax_scale=self.softmax_scale,
            is_causal=self.causal,
            exact_streaming=False,
            return_attn_probs=False,
        )
        return out.view(batch_size, seqlen, num_heads, -1)

    def _maca_block_sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sparsity: float,
    ) -> torch.Tensor:
        """Zero-pad [B, S, H, D] to the block multiple, run BSA, crop back."""
        orig_dtype = query.dtype
        q_len = query.shape[1]
        kv_len = key.shape[1]

        q_pad = (-q_len) % self.block_m
        kv_pad = (-kv_len) % self.block_n
        q, k, v = query, key, value
        if q_pad:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, q_pad))
        if kv_pad:
            k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, kv_pad))
            v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, kv_pad))

        output = self._run_bsa(q, k, v, sparsity)
        if q_pad:
            output = output[:, :q_len]
        return output.to(orig_dtype)

    # ---------------------------------------------------------------- dense

    def _dense_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Dense fallback for the pre-skip steps (SDPA, mirrors SDPAImpl)."""
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=self.causal,
            scale=self.softmax_scale,
        )
        return out.transpose(1, 2)

    # -------------------------------------------------------------- forward

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        if attn_metadata.current_timestep < attn_metadata.skip_first_steps:
            if self.provider == "npu":
                output = self.laser_attn_impl.forward(
                    query,
                    key,
                    value,
                    attn_metadata,
                )
            else:
                output = self._dense_forward(query, key, value).to(query.dtype)
        elif self.provider == "npu":
            output = self._adaptive_block_sparse_attention(
                query,
                key,
                value,
                attn_metadata.block_frame_stride,
                attn_metadata.sparsity,
            )
        else:
            output = self._maca_block_sparse_attention(
                query,
                key,
                value,
                attn_metadata.sparsity,
            )

        return output

    def _current_timestep(self) -> int | None:
        try:
            from sglang.multimodal_gen.runtime.managers.forward_context import (
                get_forward_context,
            )

            return int(get_forward_context().current_timestep or 0)
        except Exception:
            return None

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
        """Packed-varlen entry point on [T, H, D] rows.

        Each document in ``cu_seqlens`` is attended independently. With
        ``attn_metadata`` the per-step gating (dense before
        ``skip_first_steps``) is honored; without it the gating falls back to
        the diffusion forward context and the config defaults.
        """
        del max_seqlen
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        step = (
            None
            if attn_metadata is not None
            else self._current_timestep()
        )
        output = torch.empty_like(value)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            seg_q = query[start:stop].unsqueeze(0)
            seg_k = key[start:stop].unsqueeze(0)
            seg_v = value[start:stop].unsqueeze(0)
            if attn_metadata is not None:
                out = self.forward(seg_q, seg_k, seg_v, attn_metadata)
            elif (
                step is not None
                and step < self.default_skip_first_steps
            ):
                out = self._dense_forward(seg_q, seg_k, seg_v).to(query.dtype)
            elif self.provider == "npu":
                out = self._adaptive_block_sparse_attention(
                    seg_q, seg_k, seg_v, 1, self.default_sparsity
                )
            else:
                out = self._maca_block_sparse_attention(
                    seg_q, seg_k, seg_v, self.default_sparsity
                )
            output[start:stop] = out[0]
        return output
