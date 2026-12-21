"""Reuse full-KV page IDs from QSA graph metadata during speculative decoding."""

import logging

import torch
import triton


class GraphPageLookup:
    def __init__(self):
        self._reported_reuse = False

    def __call__(self, metadata, req_to_token, page_size):
        # graph_metadata.py refreshes FULL KV page IDs for each query row,
        # including the repeated request rows in TARGET_VERIFY. Reuse the
        # persistent graph buffer rather than reconstructing it at every layer.
        indexer = getattr(metadata, "indexer_metadata", None)
        if indexer is None:
            return None
        pool = indexer.token_to_kv_pool
        table = indexer.graph_compressed_page_table
        rows = metadata.sequence_lengths.numel()
        cols = triton.cdiv(req_to_token.shape[1], page_size)
        if (
            table is not None
            and pool.qsa_compressed_page_size * indexer.compress_ratio == page_size
            and table.shape == (rows, cols)
            and table.dtype == torch.int32
            and table.is_contiguous()
        ):
            if not self._reported_reuse:
                logging.getLogger(__name__).info(
                    "Qwen QSA reusing graph pages, shape=%s", table.shape
                )
                self._reported_reuse = True
            return table
        return None
