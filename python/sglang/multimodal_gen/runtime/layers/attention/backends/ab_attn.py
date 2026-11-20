"""
AB-Attention (anchor-based attention, arXiv 2610.39663) backend — MCUTLASS fwd.

Wires AB-Attention's IBCS block scoring + SIP importance sampling into SGLang's
pluggable attention framework, following the paper's video schedule
(ab_attention/video.py in the AB-Attention repo; the paper's always-
dense layer 0 is dropped — dense attention happens only in the window):

* Steps ``1..dense_steps`` (default 10) run dense (``flash_attn_func``;
  this MetaX build has no CUDNN SDPA kernel). ``dense_layers >= 0``
  narrows the dense-step window to the first ``dense_layers`` DiT
  layers; the window's other layers run sparse. Outside the window
  every layer (layer 0 included) runs sparse.
* Other layers build a fresh sampling plan on steps ``dense_steps+1,
  dense_steps+1+interval, ...`` (default every 4) and REUSE it between
  refreshes, exactly like the reference ``VideoAttention.attend``. Plans are
  kept in pinned host RAM so the video model fits on one GPU (reference
  ``_store_plan``); each layer's pinned storage is allocated once and reused.
* Video tokens are regrouped into 4x4x4 spatio-temporal cubes inside the
  attention call (reference ``use_cube_layout``): the permutation is applied
  after RoPE and undone on the output, so KV4 fine blocks pool a local
  neighbourhood while the DiT keeps its raster token order.

The sparse kernels come from the ``ab_attention`` pip wheel
(ab_attention-0.1.0+git, bundled native _C extension). Set ``AB_ATTN_DIR``
to an AB-Attention repo checkout to override the installed wheel.

Wan2.2 specifics: self-attention sees video tokens only (text/image are
handled by the cross-attention attn2, which the is_sparse fallback routes to
a dense backend), so no video/text LSE merge is needed here.
"""

import os
import sys
from dataclasses import dataclass
from typing import Any

import torch

# The ab_attention package (build_plan/apply_plan + SamplePlan) is provided
# by the ab_attention pip wheel. Set AB_ATTN_DIR to an AB-Attention repo
# checkout to override the wheel, mirroring how the SVOO backend loads its
# mctlass wrapper.
_AB_ATTN_DIR = os.environ.get("AB_ATTN_DIR", "")
ab_available = False
try:
    if _AB_ATTN_DIR and os.path.isdir(_AB_ATTN_DIR) and _AB_ATTN_DIR not in sys.path:
        sys.path.insert(0, _AB_ATTN_DIR)
    import ab_attention as _ab
    from ab_attention import SamplePlan
    # Dense full-attention steps run on flash_attn_func (no CUDNN SDPA on
    # this MetaX build), same as the SVOO backend.
    from flash_attn import flash_attn_func

    ab_available = True
except ImportError:
    ab_available = False

# Kill switch for A/B: AB_ATTN_DENSE=1 forces every step dense while keeping
# the backend wired (plan/cache code paths stay unexercised).
_FORCE_DENSE = os.environ.get("AB_ATTN_DENSE", "0").strip() not in ("", "0", "false", "no")

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Cube token order (reference use_cube_layout).
#
# The (t, h, w) token grid is padded to 4-multiples, reshaped to
# (nt, 4, nh, 4, nw, 4) and permuted cube-major, so each group of 4
# consecutive tokens (one KV4 fine block) is spatially local. Boundary cubes
# keep only their valid tokens; the permutation is a bijection on the video
# tokens, so the sequence length is unchanged.
# ---------------------------------------------------------------------------
_CUBE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _cube_order(t: int, h: int, w: int, device: torch.device):
    key = (t, h, w, str(device))
    hit = _CUBE_CACHE.get(key)
    if hit is not None:
        return hit
    grid = torch.arange(t * h * w).reshape(t, h, w)
    grid = torch.nn.functional.pad(
        grid, (0, -w % 4, 0, -h % 4, 0, -t % 4), value=-1
    )
    nt, nh, nw = (size // 4 for size in grid.shape)
    order = grid.reshape(nt, 4, nh, 4, nw, 4).permute(0, 2, 4, 1, 3, 5)
    order = order.reshape(-1)
    order = order[order >= 0].to(device)
    inverse = torch.argsort(order)
    if len(_CUBE_CACHE) > 4:
        _CUBE_CACHE.clear()
    _CUBE_CACHE[key] = (order, inverse)
    return order, inverse


class AbAttentionBackend(AttentionBackend):

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [128]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.AB_ATTN

    @staticmethod
    def get_impl_cls() -> type["AbAttentionImpl"]:
        return AbAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["AbAttentionMetadata"]:
        return AbAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["AbAttentionMetadataBuilder"]:
        return AbAttentionMetadataBuilder


@dataclass
class AbAttentionMetadata(AttentionMetadata):
    # 0-based denoising step index; the paper schedule is 1-based, so the
    # impl works with step = step_index + 1.
    step_index: int
    # Token grid of the video sequence (post patchify): the self-attention
    # length is num_frame * frame_h * frame_w.
    num_frame: int
    frame_h: int
    frame_w: int
    # 1-based steps that stay dense (paper: 10).
    dense_steps: int = 10
    # Leading DiT layers that stay dense inside the dense-step window;
    # -1 = every layer. Outside the window every layer (layer 0
    # included) runs sparse regardless of this value.
    dense_layers: int = -1
    # Plan refresh cadence in steps between refreshes (paper: 4).
    refresh_interval: int = 4
    # Sampled KV4 pages per 128-query block (paper default 64 -> 8192 keys).
    sample_pages: int = 64
    # Per-request serial: plans cached under an older epoch are discarded.
    plan_epoch: int = 0
    # Sequence-length hints consumed by the dense FA impl that handles
    # cross-attention (attn2) via the is_sparse fallback; FA fills them in
    # on first use (same fields the SVOO metadata carries for this).
    max_seqlen_q: int | None = None
    max_seqlen_k: int | None = None


class AbAttentionMetadataBuilder(AttentionMetadataBuilder):

    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(  # type: ignore[override]
        self,
        step_index: int,
        current_timestep: int,
        raw_latent_shape: tuple[int, ...],
        patch_size: tuple[int, int, int],
        dense_steps: int = 10,
        dense_layers: int = -1,
        refresh_interval: int = 4,
        sample_pages: int = 64,
        plan_epoch: int = 0,
        **kwargs: dict[str, Any],
    ) -> AbAttentionMetadata:
        raw_shape = tuple(raw_latent_shape)
        if len(raw_shape) == 5:
            t, h, w = raw_shape[2:5]
        elif len(raw_shape) == 3:
            t, h, w = raw_shape
        else:
            raise ValueError(
                "raw_latent_shape must be (T, H, W) or (B, C, T, H, W) for AB attention"
            )
        pt, ph, pw = patch_size
        if t % pt != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                "raw_latent_shape must be divisible by patch_size for AB attention"
            )
        return AbAttentionMetadata(
            step_index=step_index,
            current_timestep=current_timestep,
            num_frame=t // pt,
            frame_h=h // ph,
            frame_w=w // pw,
            dense_steps=int(dense_steps),
            dense_layers=int(dense_layers),
            refresh_interval=int(refresh_interval),
            sample_pages=int(sample_pages),
            plan_epoch=int(plan_epoch),
        )


class AbAttentionImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        if causal:
            raise ValueError("AB-Attention does not support causal attention")
        if head_size != 128:
            raise ValueError(
                f"AB-Attention requires head_dim=128 (got {head_size})"
            )
        if not ab_available:
            raise ImportError(
                "AB-Attention backend requires the ab_attention package "
                "(pip install ab_attention; or set AB_ATTN_DIR to a repo "
                "checkout to override the wheel) and flash_attn."
            )
        self.prefix = prefix
        self.layer_idx = self._get_layer_idx(prefix)
        # Plan slot for this (tower, layer): impl instances are per attention
        # module and each Wan2.2 tower is a separate module tree, so instance
        # state is already keyed by (tower, layer). Wan's two sequential CFG
        # calls share one plan, matching the reference schedule.
        self._plan_epoch = -1
        self._plan_anchor: int | None = None
        self._plan_device: SamplePlan | None = None
        self._plan_host: SamplePlan | None = None

    def _get_layer_idx(self, prefix: str) -> int:
        parts = prefix.split(".")
        if len(parts) < 3:
            raise ValueError(f"Invalid prefix for AbAttentionImpl: {prefix}")
        return int(parts[-3])

    # -- plan store / reload (reference _store_plan) -----------------------

    def _store_plan(self, plan: SamplePlan) -> None:
        """Stage the plan into pinned RAM, reusing the existing storage.

        The pinned storage is allocated once per layer and kept for the whole
        server lifetime (no alloc/free churn); it is reallocated only when
        the request shape changes.
        """
        host = self._plan_host
        if host is None or any(
            s.shape != t.shape or s.dtype != t.dtype
            for s, t in zip(host, plan)
        ):
            host = SamplePlan(
                *(torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                  for t in plan)
            )
            self._plan_host = host
        for storage, tensor in zip(host, plan):
            storage.copy_(tensor, non_blocking=True)

    def _load_plan(self, device: torch.device) -> SamplePlan:
        return SamplePlan(
            *(t.to(device, non_blocking=True) for t in self._plan_host)
        )

    # -- forward -----------------------------------------------------------

    def _sparse_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: AbAttentionMetadata,
        step: int,
    ) -> torch.Tensor:
        """Sampled video attention: cube order -> plan -> apply -> undo."""
        # q/k/v: [B, H, S, D] contiguous.
        if q.dtype != torch.bfloat16:
            raise ValueError(
                f"AB-Attention sparse path requires BF16 (got {q.dtype})"
            )
        order, inverse = _cube_order(
            attn_metadata.num_frame,
            attn_metadata.frame_h,
            attn_metadata.frame_w,
            q.device,
        )
        q_cube = q.index_select(2, order)
        k_cube = k.index_select(2, order)
        v_cube = v.index_select(2, order)

        base = attn_metadata.dense_steps + 1
        interval = max(1, attn_metadata.refresh_interval)
        anchor = base + (step - base) // interval * interval

        plan = None
        if (
            self._plan_host is not None
            and self._plan_epoch == attn_metadata.plan_epoch
            and self._plan_anchor == anchor
        ):
            plan = self._load_plan(q.device)
        if plan is None:
            seed = 42 + self.layer_idx * 1_000_003 + anchor * 97
            plan = _ab.build_plan(
                q_cube, k_cube,
                sample_pages=attn_metadata.sample_pages, seed=seed,
            )
            self._store_plan(plan)
            self._plan_epoch = attn_metadata.plan_epoch
            self._plan_anchor = anchor
            logger.debug(
                "AB layer %s step %s: built plan (anchor %s, pages %s)",
                self.layer_idx, step, anchor, attn_metadata.sample_pages,
            )

        output = _ab.apply_plan(q_cube, k_cube, v_cube, plan)
        return output.index_select(2, inverse)

    @torch.no_grad()
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AbAttentionMetadata,
    ) -> torch.Tensor:
        # bshd -> bhsd (kept in bhsd throughout, like the SVOO backend).
        query = query.transpose(1, 2).contiguous()
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()
        batch_size, num_heads, seq_len, dim = query.size()
        if dim != 128:
            raise ValueError(f"AB-Attention requires head_dim=128 (got {dim})")

        real_len = (
            attn_metadata.num_frame
            * attn_metadata.frame_h
            * attn_metadata.frame_w
        )
        # Ulysses sequence parallel pads the gathered sequence up to a
        # multiple of the SP world size (one contiguous tail-pad block);
        # sp_size == 1 never pads. Pad rows must not enter the plan or the
        # dense/sparse attention. (Same invariant as the SVOO backend.)
        sp_size = get_ulysses_parallel_world_size()
        ulysses_pad = seq_len - real_len
        if ulysses_pad != 0 and not (sp_size > 1 and 0 < ulysses_pad < sp_size):
            raise AssertionError(
                f"Query shape: {seq_len} is not equivalent to "
                f"{real_len} video tokens "
                f"(ulysses_pad={ulysses_pad}, sp_size={sp_size})"
            )
        if ulysses_pad > 0:
            query = query[:, :, :real_len, :].contiguous()
            key = key[:, :, :real_len, :].contiguous()
            value = value[:, :, :real_len, :].contiguous()
            seq_len = real_len

        # Dense attention only inside the dense-step window (steps
        # 1..dense_steps): every layer when dense_layers < 0, else only
        # the first `dense_layers` DiT layers. Outside the window all
        # layers (layer 0 included) run sparse.
        step = attn_metadata.step_index + 1
        dense = step <= attn_metadata.dense_steps and (
            attn_metadata.dense_layers < 0
            or self.layer_idx < attn_metadata.dense_layers
        )
        sparse = not _FORCE_DENSE and not dense

        if sparse:
            res = self._sparse_forward(query, key, value, attn_metadata, step)
        else:
            # Dense full attention on MACA: flash_attn_func (bshd), matching
            # the SVOO backend's dense path semantics.
            res = flash_attn_func(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                dropout_p=0.0,
                causal=False,
            ).transpose(1, 2)

        if ulysses_pad > 0:
            # Re-append the stripped tail-pad rows as zeros so the output
            # keeps the padded shape the ulysses output all-to-all expects.
            padded = res.new_zeros(
                batch_size, num_heads, seq_len + ulysses_pad, dim
            )
            padded[:, :, :seq_len] = res
            res = padded

        return res.transpose(1, 2).contiguous()
