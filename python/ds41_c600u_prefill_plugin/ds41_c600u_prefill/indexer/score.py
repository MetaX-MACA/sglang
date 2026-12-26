"""Keep DSPARK verification scoped to the current Decode invocation."""

from contextvars import ContextVar
import os

import torch
from sglang.kernels.ops.attention.dsv4 import index_logits as native

from . import c600u_int8_score

_audit_first_score = os.getenv("DS41_INDEXER_AUDIT") == "1"
_verifying = ContextVar("ds41_c600u_indexer_verify", default=False)


def verify_scope(original, self, inputs):
    # Both ordinary and chunked paths run inside the same native method.
    token = _verifying.set(inputs.is_verify)
    try:
        return original(self, inputs)
    finally:
        _verifying.reset(token)


def paged_logits(
    original,
    q,
    k_cache,
    weights,
    seq_lens,
    page_table,
    deep_gemm_metadata,
    max_seq_len,
    indices=None,
    next_n=None,
):
    """Preserve S1's signature, per-row causal limits and physical page IDs."""
    if (
        _verifying.get()
        and indices is None
        and native.is_maca()
        and native.dsv4_index_cache_kind().is_int8
        and native.maca_fp4_mqa_backend() == "maca_c"
        and isinstance(q, torch.Tensor)
        and q.ndim in (3, 4)
        and k_cache.shape[1:] == (64, 1, 132)
        and q.dtype == k_cache.dtype == torch.int8
        and k_cache.is_contiguous()
        and q.shape[-2:] == (32, 128)
        and page_table.dtype == torch.int32
        and page_table.ndim == 2
        and page_table.shape[1] * 64 >= max_seq_len
        and 0 < max_seq_len <= (1 << 24)
    ):
        # The current MACA planner gives one row per position. Also accept
        # the grouped API when the native scorer would flatten next_n > 2.
        group = next_n if next_n is not None and next_n > 2 else 1
        query = q.unsqueeze(1) if q.dim() == 3 else q
        rows = query.shape[0] * group
        if (
            query.shape[1:] == (group, 32, 128)
            and 0 < rows <= 262140
            and page_table.shape[0] == query.shape[0]
            and weights.shape == (rows, 32)
            and seq_lens.numel() == rows
            and (group > 1 or seq_lens.shape in ((rows,), (rows, 1)))
        ):
            if group > 1:
                query = query.flatten(0, 1).unsqueeze(1)
            lens = seq_lens.to(torch.int32).reshape(rows, 1)
            if group > 1:
                lens = lens.contiguous()
            w = weights.to(native.index_weights_dtype())
            if (
                query.is_contiguous()
                and lens.is_contiguous()
                and w.dtype == torch.float32
                and w.stride(-1) == 1
                and w.stride(0) >= 32
                and w.stride(0) % 4 == 0
                and (query.data_ptr() | k_cache.data_ptr() | w.data_ptr()) % 16 == 0
            ):
                pages = page_table
                if group > 1:
                    pages = pages.repeat_interleave(group, dim=0)
                result = c600u_int8_score.int8_paged_mqa_logits(
                    query,
                    k_cache,
                    w,
                    lens,
                    pages.contiguous(),
                    deep_gemm_metadata,
                    max_seq_len,
                )
                # This also runs at graph capture. Never count this as a replay.
                global _audit_first_score
                if _audit_first_score:
                    print(
                        f"C600U Score4 dispatched pid={os.getpid()} rows={rows}",
                        flush=True,
                    )
                    _audit_first_score = False
                return result
    return original(
        q,
        k_cache,
        weights,
        seq_lens,
        page_table,
        deep_gemm_metadata,
        max_seq_len,
        indices=indices,
        next_n=next_n,
    )
