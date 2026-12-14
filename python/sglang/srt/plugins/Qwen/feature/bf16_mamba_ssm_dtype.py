"""bf16 SSM state support for the FlashInfer GDN kernel on MACA.

Ported from the container-side adapter patch
(``sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py``); the same
indexed in-place state contract, expressed as hooks so the framework tree
stays untouched.  The kernel side arrives separately as a flashinfer wheel.

Every decision below is derived from runtime state -- the device, the pool
tensor and the installed flashinfer build -- so a server run needs no switch
to turn this on:

Per GDN layer this does what the container patch did:

1. enable the indexed state pool whenever the MACA FlashInfer build supports
   it (``is_maca()``), not only for ``sm_major >= 10``;
2. settle the prefill state dtype once from ``--mamba-ssm-dtype``
   (``ServerArgs.mamba_ssm_dtype``) and cross-check it against the real pool
   dtype on the first prefill call, failing loudly on a mismatch;
3. address the pool rows **in place** through ``state_indices`` when the
   installed flashinfer exposes ``supports_gdn_prefill_state_indices``, and
   keep initial state / final state / checkpoints in one dtype (the pool's);
4. fall back to the gather + float32 staging path only when the installed
   kernel cannot address the pool (older wheel, non-contiguous pool, …).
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

# Parameters ``_extend_bf16_state`` mirrors from ``FlashInferGDNKernel.extend``.
_EXTEND_PARAMS = frozenset(
    {
        "q",
        "k",
        "v",
        "g",
        "beta",
        "ssm_states",
        "cache_indices",
        "query_start_loc",
        "state_checkpoint_cu_starts",
        "num_state_checkpoints",
        "state_checkpoint_every_n_tokens",
        "kwargs",
    }
)

_signature_ok_cache: dict[int, bool] = {}
_maca: Optional[bool] = None


def _is_maca() -> bool:
    """Cached: this runs on every prefill layer via ``extend``."""
    global _maca
    if _maca is None:
        from sglang.srt.utils import is_maca

        _maca = is_maca()
    return _maca


def _supports_indexed_state(device) -> bool:
    """Ask the installed flashinfer whether it can address the pool in place.

    Imported here on purpose: a broken flashinfer (bad ``.so``, missing
    symbols) must not take the whole MetaX patch package down with it, so the
    probe degrades to the gather fallback instead of failing plugin load.
    """
    try:
        from flashinfer.gdn_prefill import supports_gdn_prefill_state_indices
    except ImportError:  # older flashinfer without the indexed-state API
        return False
    except Exception:  # broken install: keep the fallback, stay alive
        logger.warning(
            "FlashInfer GDN indexed-state probe failed; using the gather fallback",
            exc_info=True,
        )
        return False
    try:
        return bool(supports_gdn_prefill_state_indices(device))
    except Exception:  # probe itself failed: keep the gather fallback
        logger.warning(
            "FlashInfer GDN indexed-state probe raised; using the gather fallback",
            exc_info=True,
        )
        return False


def _mamba_ssm_dtype_arg() -> Optional[str]:
    try:
        server_args = get_server_args()
    except Exception:   # 未 publish（单元测试/脚本）：保持原语义返回 None
        return None
    value = getattr(server_args, "mamba_ssm_dtype", None)
    return None if value is None else str(value).lower()


def _signature_compatible(original) -> bool:
    """Only take over ``extend`` when its signature is the one we mirror."""
    key = id(original)
    cached = _signature_ok_cache.get(key)
    if cached is None:
        import inspect

        try:
            params = inspect.signature(original).parameters
        except (TypeError, ValueError):
            params = {}
        cached = _EXTEND_PARAMS.issubset(params)
        _signature_ok_cache[key] = cached
    return cached


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


def init_kernel(original, self, *args, **kwargs):
    original(self, *args, **kwargs)

    changed = []

    # (1) MACA reports capability major 8, but its FlashInfer build supports the
    # indexed state pool decode/prefill; key off is_maca() there.
    use_state_pool = _is_maca() or torch.cuda.get_device_capability()[0] >= 10
    if use_state_pool and not getattr(self, "use_state_pool", False):
        self.use_state_pool = True
        changed.append("use_state_pool")
        # __init__ adapts the bf16 MTP kernel only when the pool is enabled
        # there, so an old baseline that gated on sm_major leaves the float32
        # verify kernel in place. Speculative decoding stays on the fp32 path.
        logger.warning(
            "FlashInfer GDN state pool force-enabled after __init__; "
            "MTP/verify keeps the float32 kernel"
        )
    elif not use_state_pool and getattr(self, "use_state_pool", False):
        self.use_state_pool = False
        changed.append("use_state_pool=False")

    # (2) --mamba-ssm-dtype is the routing input of the prefill state contract:
    # a bfloat16 pool is stored natively by the kernel, while float32/float16
    # pools are staged through a float32 buffer.  A None value means "not
    # resolved yet" and the first prefill call settles it from the state tensor.
    maca_backend = _is_maca()
    sm_major = torch.cuda.get_device_capability()[0]
    ssm_dtype_arg = _mamba_ssm_dtype_arg()
    self._pool_state_is_bf16: Optional[bool] = (
        None if ssm_dtype_arg is None else ssm_dtype_arg == "bfloat16"
    )
    self._prefill_needs_fp32_state = (
        bool(maca_backend or sm_major >= 12)
        if self._pool_state_is_bf16 is None
        else not self._pool_state_is_bf16
    )
    if self._prefill_needs_fp32_state:
        changed.append("fp32_prefill_state")
    else:
        changed.append("bf16_prefill_state")

    # (3) flashinfer owns the capability contract: the indexed prefill op only
    # exists for the native C600 backend, so ask it instead of hardcoding.
    # Indexed in-place writeback is on by default for both state dtypes.
    self._prefill_indexed_state = bool(
        self.use_state_pool
        and _supports_indexed_state(torch.device("cuda", torch.cuda.current_device()))
    )
    changed.append("indexed=%s" % ("on" if self._prefill_indexed_state else "off"))

    logger.info(
        "FlashInfer GDN bf16 state: use_state_pool=%s prefill_needs_fp32_state=%s "
        "indexed_in_place=%s (%s)",
        getattr(self, "use_state_pool", None),
        getattr(self, "_prefill_needs_fp32_state", None),
        self._prefill_indexed_state,
        ", ".join(changed) or "upstream defaults",
    )


def extend(original, self, *args, **kwargs):
    ssm_states = kwargs.get("ssm_states")
    if not _hook_applies(self, ssm_states, original):
        return original(self, *args, **kwargs)
    return _extend_bf16_state(self, *args, **kwargs)


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------


def _hook_applies(self, ssm_states: Optional[torch.Tensor], original) -> bool:
    """Take over ``extend`` only for the pool contract the kernel can serve.

    A float32 pool keeps the framework's own gather/scatter path unless the
    installed kernel can address the pool in place; only a bfloat16 pool is
    taken over unconditionally, because the stock path cannot store bf16
    states and this plugin's fp32 staging is the correct fallback there.
    """
    if ssm_states is None:
        return False
    if not (
        getattr(self, "use_state_pool", False)
        and _is_maca()
        and _signature_compatible(original)
    ):
        return False
    return bool(
        getattr(self, "_prefill_indexed_state", False)
        or ssm_states.dtype == torch.bfloat16
    )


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
    """``FlashInferGDNKernel.extend`` with the container's state contract.

    Mirrors the patched implementation: settle the state dtype from the pool,
    address the pool in place through ``state_indices`` when available, and
    keep initial state, final state and checkpoints in the same dtype.
    """
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

    total_seq_len = q.shape[1]
    num_v_heads = v.shape[2]
    head_v_dim = v.shape[3]

    # MetaX FlashInfer can normalize Q/K inside the prefill kernel; keep the
    # 0.5.19 path (this build has no fused gdn_prefill_qkv_prepare_fwd).
    inline_l2norm = (
        _is_maca()
        and os.getenv("MACA_SGLANG_FLASHINFER_PREFILL_INLINE_L2NORM", "1") == "1"
    )
    if inline_l2norm:
        q_fi = q[0].contiguous()
        k_fi = k[0].contiguous()
    else:
        q_fi = l2norm_fwd(q[0].contiguous())
        k_fi = l2norm_fwd(k[0].contiguous())
    v_fi = v[0].contiguous()

    output = kwargs.get("output")
    output_fi = None
    if output is not None:
        expected_output_shape = (
            1,
            total_seq_len,
            num_v_heads,
            head_v_dim,
        )
        if tuple(output.shape) != expected_output_shape:
            raise ValueError(
                "FlashInfer GDN prefill output shape mismatch: "
                f"expected {expected_output_shape}, got {tuple(output.shape)}"
            )
        if output.dtype != v.dtype or output.device != v.device:
            raise ValueError(
                "FlashInfer GDN prefill output must match v dtype/device, "
                f"got output=({output.dtype}, {output.device}) and "
                f"v=({v.dtype}, {v.device})"
            )
        output_fi = output[0]
        if not output_fi.is_contiguous():
            raise ValueError("FlashInfer GDN prefill output must be contiguous")

    # g (alpha) and beta: [1, seq, HV] -> [seq, HV], float32 for FlashInfer
    alpha_fi = torch.exp(g[0].to(torch.float32))
    beta_fi = beta[0].to(torch.float32)

    # --mamba-ssm-dtype is the single routing input, and the pool tensor
    # carries the same answer: settle the contract here when the server
    # argument was not resolved at construction time, and fail loudly on a
    # mismatch instead of silently mixing the two state dtypes.
    pool_is_bf16 = ssm_states.dtype == torch.bfloat16
    # ``getattr`` keeps this working when the __init__ hook did not run (kernel
    # built before the hooks were applied, subclass overriding __init__, unit
    # tests): the pool dtype is then the only routing input, as documented.
    configured_is_bf16 = getattr(self, "_pool_state_is_bf16", None)
    if configured_is_bf16 is None:
        self._pool_state_is_bf16 = pool_is_bf16
        self._prefill_needs_fp32_state = not pool_is_bf16
        logger.info(
            "FlashInfer GDN prefill: state dtype=%s resolved from the state "
            "pool (--mamba-ssm-dtype unset)",
            "bfloat16" if pool_is_bf16 else "float32",
        )
    elif configured_is_bf16 != pool_is_bf16:
        raise RuntimeError(
            "--mamba-ssm-dtype routing mismatch: configured "
            f"{'bfloat16' if configured_is_bf16 else 'float32'} but "
            f"the state pool is {ssm_states.dtype}"
        )

    # The kernel addresses pool rows in place only when each slot is one
    # contiguous [H, V, K] block and the pool dtype has a native store;
    # anything else keeps the gather/scatter fallback.
    indexed_state = bool(
        getattr(self, "_prefill_indexed_state", False)
        and self.use_state_pool
        and ssm_states.dim() == 4
        and ssm_states.dtype in (torch.bfloat16, torch.float32)
        and ssm_states.stride()
        == (
            ssm_states.shape[1] * ssm_states.shape[2] * ssm_states.shape[3],
            ssm_states.shape[2] * ssm_states.shape[3],
            ssm_states.shape[3],
            1,
        )
    )

    if self.use_state_pool:
        # Negative indices (e.g. -1) are padding markers for slots not yet
        # assigned to a real sequence; clamp them to 0 (the reserved dummy
        # slot) so the FlashInfer kernel never reads out-of-bounds state.
        ssm_cache_indices = cache_indices.clamp(min=0).to(torch.int64)
        if indexed_state:
            # The kernel reads the pool in place through state_indices.
            initial_state_fi = ssm_states
        else:
            # The gather fallback is the fp32 staging path, full stop: a
            # binding that cannot address the pool in place cannot store bf16
            # states either, so the initial state, the final state and the
            # checkpoints all stay float32 here.
            initial_state_fi = ssm_states[ssm_cache_indices].to(torch.float32)
        cu_seqlens = query_start_loc.to(torch.int64)  # kernel requires int64
    else:
        # SM90: preserve original negative-index handling (remap to last slot).
        ssm_cache_indices = torch.where(
            cache_indices >= 0,
            cache_indices,
            ssm_states.shape[0] - 1,
        ).to(torch.int64)
        # State must be float32; kernel requires int64 cu_seqlens.
        initial_state_fi = ssm_states[ssm_cache_indices].to(torch.float32)
        cu_seqlens = query_start_loc.to(torch.int64)

    # Keep final state and checkpoints in one kernel state dtype: the
    # indexed path writes the pool in place (so the checkpoints must carry
    # the pool dtype), the fallback path stages both in float32.
    state_dtype_fi = ssm_states.dtype if indexed_state else torch.float32
    # indexed_state writes the pool in place; otherwise stage in float32
    output_state_fi = (
        ssm_states if indexed_state else torch.empty_like(initial_state_fi)
    )
    state_checkpoints = (
        torch.empty(
            (num_state_checkpoints, *initial_state_fi.shape[1:]),
            dtype=state_dtype_fi,
            device=initial_state_fi.device,
        )
        if num_state_checkpoints > 0
        else None
    )
    # ``state_indices`` only exists on the indexed wheel.  Passing it to an
    # older binding would be a TypeError, and the gather fallback must stay
    # identical to the stock call, so it is added only for the indexed path.
    indexed_kwargs = {"state_indices": ssm_cache_indices} if indexed_state else {}
    output_fi, output_state_fi = self._prefill_fn(
        q=q_fi,
        k=k_fi,
        v=v_fi,
        g=alpha_fi,
        beta=beta_fi,
        scale=None,
        initial_state=initial_state_fi,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=inline_l2norm,
        output=output_fi,
        output_state=output_state_fi,
        **indexed_kwargs,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=state_checkpoint_cu_starts,
        checkpoint_every_n_tokens=state_checkpoint_every_n_tokens,
    )

    # The indexed kernel stored the final rows in place; the fallback path
    # returns a staging buffer that still needs the scatter.
    if not indexed_state:
        ssm_states.index_copy_(
            0,
            ssm_cache_indices,
            output_state_fi.to(ssm_states.dtype),
        )

    # Output: [seq, HV, V] -> [1, seq, HV, V]
    core_attn_out = output_fi.view(1, total_seq_len, num_v_heads, head_v_dim)

    # Match Triton's [1, checkpoints, H, V, K] intermediate-state layout.
    h = state_checkpoints.unsqueeze(0) if state_checkpoints is not None else None
    return core_attn_out, None, h


def hooks():
    return (
        (f"{_KERNEL}.__init__", init_kernel, HookType.AROUND),
        (f"{_KERNEL}.extend", extend, HookType.AROUND),
    )
