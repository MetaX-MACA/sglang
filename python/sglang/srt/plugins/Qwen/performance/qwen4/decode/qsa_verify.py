# SPDX-License-Identifier: Apache-2.0
"""Group the indexer's causal target-verify rows as in SGLang PR #46631.

Only _forward_impl sees the speculative batch. Scope grouped MQA scoring to
that call and leave TopK, tie breaking and block expansion to QSAIndexer.
https://github.com/sgl-project/sglang/pull/46631
"""

import logging
from contextvars import ContextVar
from functools import lru_cache

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.plugins.hook_registry import HookType

_verify_shape = ContextVar("qwen_qsa_verify_shape", default=None)


def _with_verify_batch(
    original,
    self,
    hidden_states,
    positions,
    forward_batch,
    indexer_metadata,
    cp_global_rope_positions=None,
):
    args = (
        self,
        hidden_states,
        positions,
        forward_batch,
        indexer_metadata,
        cp_global_rope_positions,
    )
    spec = getattr(forward_batch, "spec_info", None)
    rows = getattr(spec, "draft_token_num", 0) or 0
    if (
        # Keep ContextVar dispatch out of compiled graphs.
        torch.compiler.is_compiling()
        # One row cannot reuse K. Four heads per row fill 16 GEMM columns.
        or not 1 < rows <= 4
        # Packing takes four logical heads of width 128. Decode padding can
        # hide extra heads, which slicing Q would silently discard.
        or (self.index_n_heads, self.index_head_dim) != (4, 128)
        # Graph verify packs each request's causal chain consecutively.
        # The QSA backend already rejects branching drafts (topk != 1).
        or not forward_batch.forward_mode.is_target_verify()
        or not indexer_metadata.is_cuda_graph
        # Preserve native reduction order when TopK must be batch invariant.
        or is_batch_invariant_mode_enabled()
    ):
        return original(*args)
    token = _verify_shape.set((forward_batch.batch_size, rows))
    try:
        return original(*args)
    finally:
        _verify_shape.reset(token)


def _supports_verify(q, cache, batch, rows):
    # The graph supplies dense int32 metadata. The kernel reads BF16 directly
    # and uses the last row's page table, so incomplete groups must fall back.
    return q.dtype == cache.dtype == torch.bfloat16 and q.shape[0] == batch * rows > 0


def _score_decode(
    original,
    q,
    k_cache,
    page_table,
    context_lens,
    max_model_len,
    score_scale=None,
    *,
    min_scored_len=0,
):
    shape = None if torch.compiler.is_compiling() else _verify_shape.get()
    inputs = (q, k_cache, page_table, context_lens, max_model_len)
    if shape is None or not _supports_verify(q, k_cache, *shape):
        return original(*inputs, score_scale, min_scored_len=min_scored_len)

    from .qsa_verify_kernel import verify_scores

    _, rows = shape
    _note(*shape, max_model_len)
    return verify_scores(
        *inputs, rows, score_scale=score_scale, min_scored_len=min_scored_len
    )


@lru_cache(maxsize=128)
def _note(bs, rows, width):
    logging.getLogger(__name__).info(
        "Grouped QSA Verify BS=%d rows=%d width=%d", bs, rows, width
    )


def hooks():
    qsa = "sglang.srt.layers.attention.qsa"
    return (
        (
            f"{qsa}.qsa_indexer.QSAIndexer._forward_impl",
            _with_verify_batch,
            HookType.AROUND,
        ),
        (f"{qsa}.mqa.tilelang_qsa_mqa_decode", _score_decode, HookType.AROUND),
    )
