"""bf16 SSM state support for the FlashInfer GDN prefill kernel on MACA.

Installed as ``HookType.REPLACE`` hooks so the framework tree stays untouched.

* ``FlashInferGDNKernel.__init__`` enables the state pool on MACA and resolves
  whether bf16 state is requested (``SGLANG_MAMBA_SSM_DTYPE=bfloat16`` or
  ``--mamba-ssm-dtype bfloat16``).
* ``FlashInferGDNKernel.extend`` runs prefill with that state dtype.  bf16
  pools are addressed in place through ``state_indices`` when flashinfer
  supports it, otherwise they stage through packed buffers; without the bf16
  request everything falls back to float32 staging.

Q/K are normalized by the fused ``gdn_prefill_qkv_prepare_fwd`` op by default;
set ``SGLANG_GDN_PREFILL_FUSED_PREPARE=0`` to normalize in-kernel instead.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_server_args

logger = logging.getLogger(__name__)

_KERNEL = (
    "sglang.srt.layers.attention.linear.kernels.gdn_flashinfer.FlashInferGDNKernel"
)

_maca: Optional[bool] = None


def _is_maca() -> bool:
    global _maca
    if _maca is None:
        from sglang.srt.utils import is_maca

        _maca = is_maca()
    return _maca


_state_pool_downgraded = False


def _flashinfer_supports_bf16_state() -> bool:
    """Whether this flashinfer build accepts bf16 GDN SSM state.

    bf16 state is only valid through the indexed (state_indices) prefill path;
    the decode kernel still requires float32.  A missing capability function
    means the wheel predates bf16-state support entirely.
    """
    try:
        from flashinfer.gdn_prefill import supports_gdn_prefill_state_indices
    except Exception:
        return False
    try:
        return bool(
            supports_gdn_prefill_state_indices(
                torch.device("cuda", torch.cuda.current_device())
            )
        )
    except Exception:
        return False


def _downgrade_state_pool_if_unsupported() -> None:
    """Fall back the SSM state pool itself to float32 when flashinfer cannot use bf16.

    The pool dtype comes from ``SGLANG_MAMBA_SSM_DTYPE`` (set from
    ``--mamba-ssm-dtype``) when the state cache params are built, before any
    kernel runs.  The prefill-only fallback in ``_extend_bf16_state`` cannot
    cover the decode path, whose kernel asserts float32 state -- so force the
    env var to float32 once, early (plugin registration), so the pool, decode
    and prefill are all float32.
    """
    global _state_pool_downgraded
    if _state_pool_downgraded or not _bf16_state_fallback_enabled():
        return
    if not _bf16_state_enabled():
        return
    if _flashinfer_supports_bf16_state():
        return
    _state_pool_downgraded = True
    os.environ["SGLANG_MAMBA_SSM_DTYPE"] = "float32"
    logger.warning(
        "flashinfer GDN does not support bf16 SSM state; "
        "falling back the state pool to float32"
    )


def _bf16_state_enabled() -> bool:
    """bf16 state is opt-in: env var or --mamba-ssm-dtype must say bfloat16."""
    if _state_pool_downgraded:
        return False
    if (os.getenv("SGLANG_MAMBA_SSM_DTYPE") or "").strip().lower() == "bfloat16":
        return True
    try:
        args = get_server_args()
    except Exception:
        return False
    value = getattr(args, "mamba_ssm_dtype", None)
    return value is not None and str(value).strip().lower() == "bfloat16"


def _supports_indexed_state(device) -> bool:
    try:
        from flashinfer.gdn_prefill import supports_gdn_prefill_state_indices

        return bool(supports_gdn_prefill_state_indices(device))
    except Exception:
        return False


def _bf16_state_fallback_enabled() -> bool:
    """Whether to fall back to float32 staging when flashinfer lacks bf16 state."""
    return os.getenv("SGLANG_GDN_BF16_STATE_FALLBACK", "1") != "0"


def _signature_ok(fn) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    required = {
        "q",
        "k",
        "v",
        "g",
        "beta",
        "ssm_states",
        "cache_indices",
        "query_start_loc",
    }
    return required.issubset(params)


def _strides_ok(state: torch.Tensor) -> bool:
    """Positive, non-overlapping [H, V, K] blocks (slot stride may be padded)."""
    if state.dim() != 4:
        return False
    heads, values, keys = state.shape[1:]
    slot, head, value, key = state.stride()
    return (
        key > 0
        and value >= key * keys
        and head >= value * values
        and slot >= head * heads
    )


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


def make_init(original_init):
    def init_kernel(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not _is_maca():
            return
        self.use_state_pool = True
        self._bf16_state_requested = _bf16_state_enabled()
        self._prefill_indexed_state = bool(
            self._bf16_state_requested
            and _supports_indexed_state(torch.device("cuda", torch.cuda.current_device()))
        )
        fallback = _bf16_state_fallback_enabled()
        # flashinfer 仅在 indexed(state_indices) 路径接受 bf16 池状态；
        # 非 indexed（packed）路径只接受 fp32。
        self._bf16_state = bool(
            self._bf16_state_requested and self._prefill_indexed_state
        )
        if self._bf16_state_requested and not self._prefill_indexed_state:
            if fallback:
                logger.warning(
                    "flashinfer GDN prefill does not support bf16 state "
                    "(no state_indices support); falling back to fp32 staging"
                )
            else:
                self._bf16_state = True   # 保持旧行为，后续会在 flashinfer 校验处报错
        # sglang 1.0.0's stock prewarm_extend/_run_prefill passes a packed
        # (non-indexed) initial/output state, and flashinfer only accepts bf16
        # for indexed pools; keep the flag True so prewarm uses fp32 staging.
        # Our own extend() overrides this via _bf16_state/_prefill_indexed_state.
        self._prefill_needs_fp32_state = True
        # 1.0.0 gates verify on sm_major; 0.5.21 enabled it on MACA too.
        self.supports_target_verify = True
        logger.info(
            "FlashInfer GDN state: pool=%s bf16=%s indexed=%s",
            self.use_state_pool,
            self._bf16_state,
            self._prefill_indexed_state,
        )

    return init_kernel


def make_extend(original_extend):
    signature_ok = _signature_ok(original_extend)

    def extend(self, *args, **kwargs):
        ssm_states = kwargs.get("ssm_states")
        if (
            not signature_ok
            or ssm_states is None
            or not _is_maca()
            or not getattr(self, "use_state_pool", False)
        ):
            return original_extend(self, *args, **kwargs)
        return _extend_bf16_state(self, *args, **kwargs)

    return extend


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------


def _extend_bf16_state(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_checkpoint_cu_starts: Optional[torch.Tensor] = None,
    num_state_checkpoints: int = 0,
    state_checkpoint_every_n_tokens: int = 0,
    **kwargs,
) -> tuple:
    total_seq_len = q.shape[1]
    num_v_heads, head_v_dim = v.shape[2], v.shape[3]

    # Default: normalize Q/K with the fused Triton prepare op and tell the
    # flashinfer kernel not to normalize again.  Set
    # SGLANG_GDN_PREFILL_FUSED_PREPARE=0 to skip it and let flashinfer 0.7.2
    # normalize Q/K in-kernel (same eps 1e-6 as the Triton reference).
    inline_l2norm = True
    if os.getenv("SGLANG_GDN_PREFILL_FUSED_PREPARE", "1") != "0":
        try:
            from sglang.kernels.ops.attention.fla.l2norm import (
                gdn_prefill_qkv_prepare_fwd,
            )
        except ImportError:
            pass
        else:
            q_fi, k_fi, v_fi = gdn_prefill_qkv_prepare_fwd(q[0], k[0], v[0])
            inline_l2norm = False
    if inline_l2norm:
        q_fi, k_fi, v_fi = q[0].contiguous(), k[0].contiguous(), v[0].contiguous()

    output_fi = None
    output = kwargs.get("output")
    if output is not None:
        expected = (1, total_seq_len, num_v_heads, head_v_dim)
        if tuple(output.shape) != expected:
            raise ValueError(
                "FlashInfer GDN prefill output shape mismatch: "
                f"expected {expected}, got {tuple(output.shape)}"
            )
        if output.dtype != v.dtype or output.device != v.device:
            raise ValueError(
                "FlashInfer GDN prefill output must match v dtype/device, "
                f"got {output.dtype}/{output.device} vs {v.dtype}/{v.device}"
            )
        output_fi = output[0]
        if not output_fi.is_contiguous():
            raise ValueError("FlashInfer GDN prefill output must be contiguous")

    # g (alpha) and beta: [1, seq, HV] -> [seq, HV], float32 for FlashInfer.
    alpha_fi = torch.exp(g[0].to(torch.float32))
    beta_fi = beta[0].to(torch.float32)

    use_pool = bool(getattr(self, "use_state_pool", False))
    bf16_state = bool(getattr(self, "_bf16_state", False)) and use_pool
    if bf16_state and ssm_states.dtype != torch.bfloat16:
        logger.warning(
            "FlashInfer GDN bf16 state requested but the pool is %s; "
            "staging in float32",
            ssm_states.dtype,
        )
        bf16_state = False

    if use_pool:
        # -1 marks slots not yet assigned; clamp to the reserved dummy slot 0.
        slots = cache_indices.clamp(min=0).to(torch.int64)
    else:
        slots = torch.where(
            cache_indices >= 0, cache_indices, ssm_states.shape[0] - 1
        ).to(torch.int64)

    indexed = (
        bf16_state
        and bool(getattr(self, "_prefill_indexed_state", False))
        and _strides_ok(ssm_states)
    )

    if indexed:
        initial_state = ssm_states
        output_state = ssm_states
    else:
        gathered = ssm_states[slots]
        # Fallback disabled: keep the old behavior and let flashinfer's
        # validation reject the bf16 state.
        if bf16_state and not _bf16_state_fallback_enabled():
            initial_state = gathered
        else:
            initial_state = gathered.to(torch.float32)
        output_state = torch.empty(
            initial_state.shape, dtype=torch.float32, device=initial_state.device
        )

    # Checkpoints are always float32 (the kernel writes them from its fp32
    # accumulator), and the checkpoint trio must be fully active or absent.
    if num_state_checkpoints > 0 and state_checkpoint_every_n_tokens > 0:
        state_checkpoints = torch.empty(
            (num_state_checkpoints, *initial_state.shape[1:]),
            dtype=torch.float32,
            device=initial_state.device,
        )
    else:
        state_checkpoints = None
        state_checkpoint_cu_starts = None

    output_fi, output_state_fi = self._prefill_fn(
        q=q_fi,
        k=k_fi,
        v=v_fi,
        g=alpha_fi,
        beta=beta_fi,
        scale=None,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=query_start_loc.to(torch.int64),
        use_qk_l2norm_in_kernel=inline_l2norm,
        output=output_fi,
        output_state=output_state,
        **({"state_indices": slots} if indexed else {}),
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=(
            state_checkpoint_cu_starts.to(torch.int64).contiguous()
            if state_checkpoint_cu_starts is not None
            else None
        ),
        checkpoint_every_n_tokens=state_checkpoint_every_n_tokens,
    )

    if not indexed:
        ssm_states.index_copy_(0, slots, output_state_fi.to(ssm_states.dtype))

    core_attn_out = output_fi.view(1, total_seq_len, num_v_heads, head_v_dim)
    h = state_checkpoints.unsqueeze(0) if state_checkpoints is not None else None
    return core_attn_out, None, h


def hooks():
    _downgrade_state_pool_if_unsupported()
    from sglang.srt.layers.attention.linear.kernels import gdn_flashinfer

    kernel = gdn_flashinfer.FlashInferGDNKernel
    return (
        (f"{_KERNEL}.__init__", make_init(kernel.__init__), HookType.REPLACE),
        (f"{_KERNEL}.extend", make_extend(kernel.extend), HookType.REPLACE),
    )
