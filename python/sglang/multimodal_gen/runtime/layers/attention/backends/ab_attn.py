# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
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
  refreshes, exactly like the reference ``VideoAttention.attend``. Plans
  are streamed dit-layerwise-offload style: each build is staged D2H once
  into pinned host RAM, the first sparse layer's plan stays resident in
  HBM, and while layer x infers with its plan, layer x+1's plan is
  H2D-prefetched on a side stream into a small preallocated device ring.
  Reloads overlap compute, the steady state performs no allocation, and
  only the resident plan plus the ring sit in HBM (keeping every layer's
  plan resident OOMs single-GPU long-sequence runs).
* Video tokens are regrouped into 4x4x4 spatio-temporal cubes inside the
  attention call (reference ``use_cube_layout``): the permutation is applied
  after RoPE and undone on the output, so KV4 fine blocks pool a local
  neighbourhood while the DiT keeps its raster token order. ``use_cube_order
  = False`` skips the permutation and samples the model-native raster order
  (the reference LTX-2 hook has no cube step).

The sparse kernels come from the ``ab_attention`` pip wheel
(ab_attention-0.1.0+git, bundled native _C extension). Set ``AB_ATTN_DIR``
to an AB-Attention repo checkout to override the installed wheel.

Wan2.2 specifics: self-attention sees video tokens only (text/image are
handled by the cross-attention attn2, which the is_sparse fallback routes to
a dense backend), so no video/text LSE merge is needed here.

LTX-2 specifics: the video self-attention (attn1) shares this backend; its
audio self-attention (head_dim 64) is rejected by ``get_supported_head_sizes``
and resolves a dense backend, and sequences shorter than ``min_tokens``
(reference ``AB_MIN_TOKENS``, default 16384 — every Wan2.2 benchmark shape
is above it) stay dense, so LTX-2's stage-1 denoise (S=7812 at
768x1344x241f) never enters the sparse path — only the stage-2 refinement
(S=31248) does.
"""

import math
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

try:
    from flashinfer import merge_state as _merge_lse_state
except ImportError:
    _merge_lse_state = None

_INV_LN2 = 1.0 / math.log(2.0)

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
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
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
    # Sequences shorter than this many tokens stay dense (reference
    # AB_MIN_TOKENS guard): LTX-2's stage-1 denoise (S=7812) and audio
    # self-attention never enter the sparse path — only long sequences
    # (stage-2 refinement, S=31248) do. Every Wan2.2 shape is above it.
    min_tokens: int = 16384
    # Wan2.2 pools KV4 blocks over 4x4x4 cubes; LTX-2 keeps the model's
    # raster token order (the reference ltx2 hook has no cube step).
    use_cube_order: bool = True
    # Per-request serial: plans cached under an older epoch are discarded.
    plan_epoch: int = 0
    # Sequence-length hints consumed by the dense FA impl that handles
    # cross-attention (attn2) via the is_sparse fallback; FA fills them in
    # on first use (same fields the SVOO metadata carries for this).
    max_seqlen_q: int | None = None
    max_seqlen_k: int | None = None


@dataclass
class AbPackedVarlenMetadata(AttentionMetadata):
    """AB-Attention schedule and token partition for packed-varlen sequences."""

    dense_steps: int = 10
    dense_layers: int = -1
    refresh_interval: int = 4
    sample_pages: int = 64
    plan_epoch: int = 0
    sparse_idx: torch.Tensor | None = None
    dense_idx: torch.Tensor | None = None
    used_local: int = 0


class AbAttentionMetadataBuilder(AttentionMetadataBuilder):

    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build_packed_varlen(
        self,
        *,
        used_local: int,
        sparse_idx: torch.Tensor | None,
        dense_idx: torch.Tensor | None = None,
        ab_cfg: dict[str, Any] | None = None,
        plan_epoch: int = 0,
        device: torch.device | None = None,
    ) -> AbPackedVarlenMetadata:
        """Build model-agnostic packed-varlen metadata for AB-Attention."""
        cfg = ab_cfg or {}
        if sparse_idx is not None and sparse_idx.numel() >= 4:
            sparse = sparse_idx.view(-1).to(torch.long)
            dense = (
                dense_idx.view(-1).to(torch.long)
                if dense_idx is not None
                else sparse.new_empty(0)
            )
            if device is not None:
                sparse = sparse.to(device)
                dense = dense.to(device)
        else:
            sparse = dense = None

        return AbPackedVarlenMetadata(
            current_timestep=0,
            dense_steps=int(cfg.get("ab_dense_steps", 10)),
            dense_layers=int(cfg.get("ab_dense_layers", -1)),
            refresh_interval=max(1, int(cfg.get("ab_refresh_interval", 4))),
            sample_pages=max(1, int(cfg.get("ab_sample_pages", 64))),
            plan_epoch=int(plan_epoch),
            sparse_idx=sparse,
            dense_idx=dense,
            used_local=int(used_local),
        )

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
        min_tokens: int = 16384,
        use_cube_order: bool = True,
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
            # Auxiliary shapes (e.g. LTX-2's half-resolution warmup request)
            # can have latent dims the patch grid cannot divide. No valid
            # token grid exists then; keep the raw latent dims so the
            # forward's sequence-mismatch guard runs every layer dense.
            logger.info_once(
                "AB-Attention: latent %dx%dx%d not divisible by patch "
                "%dx%dx%d; no token grid, running dense",
                t, h, w, pt, ph, pw,
            )
            pt = ph = pw = 1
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
            min_tokens=int(min_tokens),
            use_cube_order=bool(use_cube_order),
            plan_epoch=int(plan_epoch),
        )


# Device plans the H2D prefetches ping-pong through. Three slots: the one
# being written next, the one being consumed now, and one layer of slack.
_PLAN_RING_SLOTS = 3


class _PlanStreamer:
    """Streams sampling plans into HBM, dit-layerwise-offload style.

    Each built plan is staged D2H once into a per-layer pinned host slot
    (``publish``; the copy runs on a side stream so it overlaps compute).
    The first layer to publish under a (plan_epoch, anchor) tag keeps its
    plan resident in HBM — the head of every later pass has no earlier
    layer to overlap its load with. Every other layer's plan is copied
    H2D on the side stream while the previous layer infers. The copies
    land in a small ring of preallocated device plans, so the reuse path
    allocates nothing. That matters on MACA: freeing a block whose last
    use was on another stream leaves it reserved-but-unusable (measured:
    one 78-layer wave of per-prefetch allocations stranded ~26 GiB that
    way). Steady state is one resident plan plus the ring.
    """

    def __init__(self) -> None:
        self._tag: tuple[int, int] | None = None
        self._order: list[str] = []            # publish order == exec order
        self._slots: dict[str, SamplePlan] = {}  # pinned host storage
        self._first_key: str | None = None
        self._resident: SamplePlan | None = None  # first key's HBM plan
        self._pending: tuple[str, SamplePlan, Any] | None = None
        self._side: Any = None                 # side stream
        self._keep: list[SamplePlan] = []      # refs vs allocator races
        self._ring: list[SamplePlan] | None = None  # H2D prefetch targets
        self._ring_pos: int = 0

    def _drop_pending(self) -> None:
        """Drop an unconsumed prefetch. Its ring slot is handed out again
        only behind a side.wait_stream(compute) join at the next prefetch,
        so no event wait is needed here (ring slots are never freed)."""
        self._pending = None

    def _invalidate(self) -> None:
        """Reset per-tag state on a new (plan_epoch, anchor) wave."""
        self._drop_pending()
        self._resident = None
        self._first_key = None
        self._order = []

    def publish(self, key: str, tag: tuple[int, int], plan: SamplePlan) -> None:
        """Stage a freshly built plan D2H; the first key stays resident."""
        if self._tag != tag:
            self._invalidate()
            self._tag = tag
        if key not in self._order:
            self._order.append(key)
        slot = self._slots.get(key)
        if slot is None or any(
            s.shape != t.shape or s.dtype != t.dtype
            for s, t in zip(slot, plan)
        ):
            slot = SamplePlan(
                *(torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                  for t in plan)
            )
            self._slots[key] = slot
        dev_mod = torch.get_device_module()
        side = self._side_stream()
        # the plan was produced on the compute stream; the D2H below must
        # wait for those kernels (layerwise-offload prefetch issue pattern)
        side.wait_stream(dev_mod.current_stream())
        with dev_mod.stream(side):
            for storage, tensor in zip(slot, plan):
                storage.copy_(tensor, non_blocking=True)
        for tensor in plan:
            # keep the plan's storage live until the staging copy completes
            tensor.record_stream(side)
        # belt and suspenders on top of record_stream: keep the last two
        # staged plans referenced
        self._keep.append(plan)
        del self._keep[:-2]
        if self._ring is None or any(
            r.shape != t.shape or r.dtype != t.dtype
            for r, t in zip(self._ring[0], plan)
        ):
            # (re)build the device ring the H2D prefetches ping-pong
            # through — only when the plan shape changes (new request /
            # sequence length). Dropping an old ring needs no join: every
            # ring slot's last side-stream write was already waited on by
            # its consumer (wait_event in acquire), so later default-stream
            # work — including any new allocation touching the freed
            # blocks — is ordered behind it.
            self._ring = [
                SamplePlan(
                    *(torch.empty(t.shape, dtype=t.dtype, device=t.device)
                      for t in plan)
                )
                for _ in range(_PLAN_RING_SLOTS)
            ]
            self._ring_pos = 0
        if self._first_key is None:
            self._first_key = key
            self._resident = plan

    def _side_stream(self):
        if self._side is None:
            self._side = torch.get_device_module().Stream()
        return self._side

    def _prefetch(self, key: str, device: torch.device) -> None:
        """Issue key's H2D into the next ring slot, on the side stream."""
        slot = self._slots.get(key)
        ring = self._ring
        if slot is None or ring is None:
            return
        dev_mod = torch.get_device_module()
        side = self._side_stream()
        dev = ring[self._ring_pos]
        self._ring_pos = (self._ring_pos + 1) % len(ring)
        # this slot's previous consumer ran on the compute stream and was
        # enqueued before this call (layer x's kernels precede layer x+1's
        # acquire); wait_stream orders the overwrite behind all of them.
        side.wait_stream(dev_mod.current_stream())
        with dev_mod.stream(side):
            for dst, src in zip(dev, slot):
                dst.copy_(src, non_blocking=True)
            done = dev_mod.Event()
            done.record(side)
        self._pending = (key, dev, done)

    def _prefetch_next(self, key: str, device: torch.device) -> None:
        """Prefetch the key that follows `key` in execution order."""
        if key not in self._order:
            return
        nxt = self._order.index(key) + 1
        if nxt >= len(self._order):
            return  # wraps to the first key, which stays resident
        self._prefetch(self._order[nxt], device)

    def acquire(
        self, key: str, tag: tuple[int, int], device: torch.device
    ) -> SamplePlan | None:
        """Return key's plan on `device`, or None when it must be rebuilt.

        The steady path never host-blocks: the prefetched copy is joined
        to the compute stream with wait_event, and its destination is a
        persistent ring slot — nothing on this path is ever freed.
        """
        # _order holds exactly the keys published under the current tag
        # (_slots persists across tags, so it must not gate the fallback)
        if self._tag != tag or key not in self._order:
            return None
        if key == self._first_key and self._resident is not None:
            plan = self._resident
        elif self._pending is not None and self._pending[0] == key:
            dev_mod = torch.get_device_module()
            _, dev, done = self._pending
            # orders the side-stream copy before the consuming kernels
            dev_mod.current_stream().wait_event(done)
            plan = dev
            self._pending = None
        else:
            # out-of-order access (order capture missed): blocking reload
            self._drop_pending()
            plan = SamplePlan(*(t.to(device) for t in self._slots[key]))
        self._prefetch_next(key, device)
        return plan


_PLAN_STREAMER = _PlanStreamer()

# One KV4 wheel page = 32 fine blocks x 4 keys (page granularity of the
# sequence-length guards below).
_KV_PAGE_SIZE = 4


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
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.causal = causal
        self._packed_trailing_padding = bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        self._dense_varlen_impl = None
        # Sampling plans live in the shared _PLAN_STREAMER, keyed by this
        # impl's prefix (unique per (tower, layer): impl instances are per
        # attention module and each Wan2.2 tower is a separate module tree).
        # Wan's two sequential CFG calls share one plan per tower, matching
        # the reference schedule.

    def _get_layer_idx(self, prefix: str) -> int:
        parts = prefix.split(".")
        if len(parts) >= 3 and parts[-3].isdigit():
            return int(parts[-3])
        if len(parts) >= 3 and parts[-3] == "blocks" and parts[-2].isdigit():
            return int(parts[-2])
        # LTX-2 wraps attention in an extra module below the block.
        for part in reversed(parts):
            if part.isdigit():
                return int(part)
        raise ValueError(f"Invalid prefix for AbAttentionImpl: {prefix}")

    # -- forward -----------------------------------------------------------

    def _sparse_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: AbAttentionMetadata,
        step: int,
    ) -> torch.Tensor:
        """Sampled video attention: (optional) cube order -> plan -> apply."""
        # q/k/v: [B, H, S, D] contiguous.
        if q.dtype != torch.bfloat16:
            raise ValueError(
                f"AB-Attention sparse path requires BF16 (got {q.dtype})"
            )
        if attn_metadata.use_cube_order:
            order, inverse = _cube_order(
                attn_metadata.num_frame,
                attn_metadata.frame_h,
                attn_metadata.frame_w,
                q.device,
            )
            q_in = q.index_select(2, order)
            k_in = k.index_select(2, order)
            v_in = v.index_select(2, order)
        else:
            # Raster (model-native) order: plan and apply sample the
            # sequence exactly as the DiT lays it out.
            q_in, k_in, v_in = q, k, v

        base = attn_metadata.dense_steps + 1
        interval = max(1, attn_metadata.refresh_interval)
        anchor = base + (step - base) // interval * interval

        plan = _PLAN_STREAMER.acquire(
            self.prefix, (attn_metadata.plan_epoch, anchor), q.device
        )
        if plan is None:
            seed = 42 + self.layer_idx * 1_000_003 + anchor * 97
            plan = _ab.build_plan(
                q_in, k_in,
                sample_pages=attn_metadata.sample_pages, seed=seed,
            )
            _PLAN_STREAMER.publish(
                self.prefix, (attn_metadata.plan_epoch, anchor), plan
            )
            logger.debug(
                "AB layer %s step %s: built plan (anchor %s, pages %s)",
                self.layer_idx, step, anchor, attn_metadata.sample_pages,
            )

        output = _ab.apply_plan(q_in, k_in, v_in, plan)
        if attn_metadata.use_cube_order:
            return output.index_select(2, inverse)
        return output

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
            # Not the video grid this metadata describes — e.g. LTX-2's
            # audio self-attention would land here with a far shorter
            # sequence when it resolves this backend (its head_dim 64 is
            # normally rejected by get_supported_head_sizes already).
            # Stay dense instead of failing the step.
            logger.info_once(
                "AB-Attention: sequence %d != grid %d (%dx%dx%d); running dense",
                seq_len, real_len, attn_metadata.num_frame,
                attn_metadata.frame_h, attn_metadata.frame_w,
            )
            return flash_attn_func(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                dropout_p=0.0,
                causal=False,
            )
        if ulysses_pad > 0:
            query = query[:, :, :real_len, :].contiguous()
            key = key[:, :, :real_len, :].contiguous()
            value = value[:, :, :real_len, :].contiguous()
            seq_len = real_len

        # Dense attention only inside the dense-step window (steps
        # 1..dense_steps): every layer when dense_layers < 0, else only
        # the first `dense_layers` DiT layers. Outside the window all
        # layers (layer 0 included) run sparse — provided the sequence
        # clears the reference length guards: below min_tokens, not
        # page-aligned, or a sample budget that already covers the whole
        # sequence, all stay dense.
        step = attn_metadata.step_index + 1
        dense = step <= attn_metadata.dense_steps and (
            attn_metadata.dense_layers < 0
            or self.layer_idx < attn_metadata.dense_layers
        )
        sparse_eligible = (
            real_len >= attn_metadata.min_tokens
            and real_len % _KV_PAGE_SIZE == 0
            and attn_metadata.sample_pages * 32 * _KV_PAGE_SIZE < real_len
        )
        sparse = not _FORCE_DENSE and not dense and sparse_eligible

        if sparse:
            logger.info_once(
                "AB-Attention sparse path engaged: S=%d (%dx%dx%d), "
                "pages=%d, cube_order=%s",
                real_len, attn_metadata.num_frame, attn_metadata.frame_h,
                attn_metadata.frame_w, attn_metadata.sample_pages,
                attn_metadata.use_cube_order,
            )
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

    def _is_varlen_sparse_step(
        self, meta: AbPackedVarlenMetadata, step: int
    ) -> bool:
        dense = step <= meta.dense_steps and (
            meta.dense_layers < 0 or self.layer_idx < meta.dense_layers
        )
        return not _FORCE_DENSE and not dense

    def _dense_varlen_fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if self._dense_varlen_impl is None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
                FlashAttentionImpl,
            )

            self._dense_varlen_impl = FlashAttentionImpl(
                num_heads=self.num_heads,
                head_size=self.head_size,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                num_kv_heads=self.num_kv_heads,
                prefix=self.prefix,
                packed_trailing_padding=self._packed_trailing_padding,
            )
        return self._dense_varlen_impl.forward_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    def _apply_varlen_plan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AbPackedVarlenMetadata,
        step: int,
        *,
        return_lse: bool,
    ):
        base = meta.dense_steps + 1
        interval = max(1, meta.refresh_interval)
        anchor = base + (step - base) // interval * interval
        tag = (meta.plan_epoch, anchor)
        plan = _PLAN_STREAMER.acquire(self.prefix, tag, q.device)
        if plan is None:
            seed = 42 + self.layer_idx * 1_000_003 + anchor * 97
            plan = _ab.build_plan(q, k, sample_pages=meta.sample_pages, seed=seed)
            _PLAN_STREAMER.publish(self.prefix, tag, plan)
        return _ab.apply_plan(q, k, v, plan, return_lse=return_lse)

    @torch.no_grad()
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
        """Packed-varlen attention with optional dense-token LSE partition merge."""
        meta = (
            attn_metadata
            if isinstance(attn_metadata, AbPackedVarlenMetadata)
            else None
        )
        step = 1
        try:
            fwd_ctx = get_forward_context()
            step = int(fwd_ctx.current_timestep or 0) + 1
            if meta is None and isinstance(
                fwd_ctx.attn_metadata, AbPackedVarlenMetadata
            ):
                meta = fwd_ctx.attn_metadata
        except AssertionError:
            pass

        cu_len = (
            len(cu_seqlens_host)
            if cu_seqlens_host is not None
            else int(cu_seqlens.numel())
        )
        single_seq = cu_len == 2 or (
            self._packed_trailing_padding
            and cu_len == 3
            and (
                cu_seqlens_host is None
                or (
                    cu_seqlens_host[0] == 0
                    and cu_seqlens_host[1] == max_seqlen
                    and cu_seqlens_host[2] == int(query.shape[0])
                )
            )
        )
        if (
            self.causal
            or self.head_size != 128
            or not single_seq
            or meta is None
            or meta.sparse_idx is None
            or meta.sample_pages <= 0
            or not self._is_varlen_sparse_step(meta, step)
            or query.dtype != torch.bfloat16
        ):
            return self._dense_varlen_fallback(
                query, key, value, cu_seqlens, max_seqlen, cu_seqlens_host
            )

        used_local = meta.used_local
        n_sparse = int(meta.sparse_idx.numel())
        n_sparse4 = n_sparse - (n_sparse % 4)
        if (
            used_local <= 0
            or int(query.shape[0]) < used_local
            or n_sparse4 <= meta.sample_pages * 128
        ):
            return self._dense_varlen_fallback(
                query, key, value, cu_seqlens, max_seqlen, cu_seqlens_host
            )

        rows_s = meta.sparse_idx
        rows_s_ab = rows_s[:n_sparse4]
        s_tail = rows_s[n_sparse4:]
        other = meta.dense_idx if meta.dense_idx is not None else rows_s[:0]
        if other.numel() and s_tail.numel():
            dense_idx = torch.cat((other, s_tail))
        elif other.numel():
            dense_idx = other
        else:
            dense_idx = s_tail

        if dense_idx.numel() > 0 and _merge_lse_state is None:
            return self._dense_varlen_fallback(
                query, key, value, cu_seqlens, max_seqlen, cu_seqlens_host
            )

        if self.layer_idx == 0:
            logger.info(
                "MiniMax-H3 attention route=ab_attention layer=%s step=%s "
                "dense_steps=%s sample_pages=%s refresh_interval=%s "
                "visual_rows=%s other_rows=%s",
                self.layer_idx,
                step,
                meta.dense_steps,
                meta.sample_pages,
                meta.refresh_interval,
                n_sparse,
                int(other.numel()),
            )

        out = torch.zeros_like(value)
        q_s_nhd = query[:used_local].index_select(0, rows_s_ab)
        k_s_nhd = key[:used_local].index_select(0, rows_s_ab)
        v_s_nhd = value[:used_local].index_select(0, rows_s_ab)
        q_s = q_s_nhd.transpose(0, 1).unsqueeze(0).contiguous()
        k_s = k_s_nhd.transpose(0, 1).unsqueeze(0).contiguous()
        v_s = v_s_nhd.transpose(0, 1).unsqueeze(0).contiguous()

        if dense_idx.numel() > 0:
            v_out, v_lse = self._apply_varlen_plan(
                q_s, k_s, v_s, meta, step, return_lse=True
            )
            k_d = key[:used_local].index_select(0, dense_idx).unsqueeze(0)
            v_d = value[:used_local].index_select(0, dense_idx).unsqueeze(0)
            o_d, lse_d_ln, _ = flash_attn_func(
                q_s_nhd.unsqueeze(0),
                k_d,
                v_d,
                dropout_p=0.0,
                softmax_scale=self.softmax_scale,
                causal=False,
                return_attn_probs=True,
            )
            o_s, _ = _merge_lse_state(
                v_out[0].transpose(0, 1).contiguous(),
                v_lse[0].transpose(0, 1).contiguous(),
                o_d[0].contiguous(),
                # flash_attn returns natural-log LSE; flashinfer.merge_state expects log2.
                (lse_d_ln[0].transpose(0, 1) * _INV_LN2).float().contiguous(),
            )
        else:
            o_s = self._apply_varlen_plan(
                q_s, k_s, v_s, meta, step, return_lse=False
            )[0].transpose(0, 1)
        out[:used_local].index_copy_(0, rows_s_ab, o_s)

        if dense_idx.numel() > 0:
            q_d = query[:used_local].index_select(0, dense_idx).unsqueeze(0)
            o_dense = flash_attn_func(
                q_d,
                key[:used_local].unsqueeze(0),
                value[:used_local].unsqueeze(0),
                dropout_p=0.0,
                softmax_scale=self.softmax_scale,
                causal=False,
            )[0]
            out[:used_local].index_copy_(0, dense_idx, o_dense)

        return out
