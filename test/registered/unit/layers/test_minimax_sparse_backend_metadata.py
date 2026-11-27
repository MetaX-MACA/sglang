# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Dependency-free backend control-flow tests; no GPU kernel/numerical validation.

Compile the real backend class from its AST to avoid importing torch or device
extensions. The tensor double implements only the metadata operations used here.
"""

import ast
import copy
import math
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

BACKEND = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/layers/attention/minimax_sparse_backend.py"
)
OPS = "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse"


class Tensor:
    def __init__(self, values, shape=None, dtype="int64"):
        self.values = list(values)
        self.shape = tuple(shape or (len(self.values),))
        self.dtype = dtype
        self.device = "mock-device"

    def to(self, dtype):
        return self if dtype == self.dtype else Tensor(self.values, self.shape, dtype)

    def numel(self):
        return math.prod(self.shape)

    def max(self):
        return SimpleNamespace(item=lambda: max(self.values))

    def item(self):
        raise AssertionError("Unexpected device-to-host scalar read")

    def __add__(self, value):
        return Tensor([x + value for x in self.values], self.shape, self.dtype)

    def __sub__(self, value):
        return self + (-value)

    def __floordiv__(self, value):
        return Tensor([x // value for x in self.values], self.shape, self.dtype)

    def __getitem__(self, key):
        if isinstance(key, slice):
            values = self.values[key]
            return Tensor(values, (len(values), *self.shape[1:]), self.dtype)
        return Tensor([self.values[key]], dtype=self.dtype)

    def __setitem__(self, key, value):
        self.values[key] = value.values

    def cumsum(self, dim):
        total = 0
        result = []
        for value in self.values:
            total += value
            result.append(total)
        return Tensor(result, dtype=self.dtype)

    def reshape(self, *shape):
        shape = tuple(
            self.numel() // math.prod(s for s in shape if s != -1) if x == -1 else x
            for x in shape
        )
        return Tensor(self.values, shape, self.dtype)

    def repeat_interleave(self, count):
        return Tensor([x for x in self.values for _ in range(count)], dtype=self.dtype)

    def contiguous(self):
        return self

    def new_zeros(self, *shape):
        return Tensor([0] * shape[0], shape, self.dtype)


class TorchDouble:
    int32 = "int32"
    int64 = "int64"

    @staticmethod
    def zeros(size, dtype=None, device=None):
        return Tensor([0] * size, dtype=dtype)

    @staticmethod
    def zeros_like(tensor):
        return Tensor([0] * len(tensor.values), tensor.shape, tensor.dtype)

    @staticmethod
    def cumsum(tensor, dim, dtype=None):
        return tensor.to(dtype).cumsum(dim)

    @staticmethod
    def cat(tensors, dim=0):
        return Tensor(
            [v for t in tensors for v in t.values],
            (sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]),
            tensors[0].dtype,
        )


def load_backend():
    tree = ast.parse(BACKEND.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name
        in {
            "MiniMaxSparsePrefillMetadata",
            "MiniMaxSparseLinearVerifyMetadata",
            "MiniMaxSparseAttnBackend",
        }
    ]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    namespace = {
        "__name__": __name__,
        "torch": TorchDouble,
        "dataclass": dataclass,
        "copy": copy,
        "SimpleNamespace": SimpleNamespace,
        "AttentionBackend": object,
    }
    exec(compile(ast.fix_missing_locations(module), str(BACKEND), "exec"), namespace)
    return namespace["MiniMaxSparseAttnBackend"]


def make_backend():
    cls = load_backend()
    backend = cls.__new__(cls)
    backend.is_npu = False
    backend.block_size_q = 2
    backend.block_size_k = 32
    backend.max_context_len = 4096
    backend._msa_owns_decode = False
    backend._use_msa_decode = False
    backend.use_msa = False
    backend.use_dense_sparse_decode = False
    backend.index_cache_enabled = False
    backend.hisparse_coordinator = None
    backend._loc_mapping = None
    backend._prefill_seqblock_meta = None
    backend._linear_verify_metadata = None
    backend.speculative_eagle_topk = 1
    backend.disable_value_layer_ids = set()
    backend.fp8_attn_gemm = False
    backend.topk_blocks = 4
    backend.init_blocks = 1
    backend.local_blocks = 1
    backend.page_size = 1
    backend.req_to_token = Tensor([1])
    backend.score_type = "max"
    backend.kv_pool = Mock()
    backend.kv_pool.get_kv_buffer.return_value = (Tensor([1]), Tensor([1]))
    backend.kv_pool.get_index_kv_buffer.return_value = (Tensor([1]), Tensor([1]))
    return backend


def make_batch(mode="extend"):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode_or_idle=lambda: mode in ("decode", "idle"),
            is_target_verify=lambda: mode == "verify",
        ),
        seq_lens=Tensor([8, 12]),
        seq_lens_cpu=Tensor([8, 12]),
        extend_seq_lens=Tensor([3, 2]),
        extend_seq_lens_cpu=[3, 2],
        extend_prefix_lens=Tensor([5, 10]),
        req_pool_indices=Tensor([2, 7]),
        out_cache_loc=Tensor([1, 2, 3, 4, 5]),
        minimax_m3_precached_sparse_layers=None,
    )


def make_layer():
    return SimpleNamespace(
        layer_id=1,
        **{
            name + "_scale_float": i + 0.5
            for i, name in enumerate(("q", "k", "v", "idx_q", "idx_k", "idx_v"))
        },
    )


class TestTargetPrefillMetadata(unittest.TestCase):
    def test_cache_is_shared_per_batch_but_not_between_tbo_children(self):
        backend, batch, layer = make_backend(), make_batch(), make_layer()
        backend.init_forward_metadata_out_graph(batch)
        ops = types.ModuleType(OPS)
        ops.minimax_sparse_prefill = Mock(
            return_value=(Tensor([1] * 5, (5, 2, 4)), Tensor([2] * 5, (5, 2, 4)))
        )
        utils_name = "sglang.kernels.ops.attention.minimax_sparse.common.utils"
        utils = types.ModuleType(utils_name)
        utils.get_cu_seqblocks = Mock(
            side_effect=lambda *a: (Tensor([0, 2, 3]), 2, 3, None, None, None)
        )
        q = Tensor([0] * 7, (7, 2, 4))
        with patch.dict(sys.modules, {OPS: ops, utils_name: utils}):
            for _ in range(2):
                idx_o, out = backend.forward_extend(
                    q, q, q, layer, batch, idx_q=q, idx_k=q, idx_v=q
                )
                self.assertEqual(out.shape[0], 7)
                self.assertEqual(idx_o.values[-2:], [0, 0])
            first, second = ops.minimax_sparse_prefill.call_args_list
            self.assertIs(first.args[10], second.args[10])
            self.assertIs(
                first.kwargs["cu_seqblocks_q"], second.kwargs["cu_seqblocks_q"]
            )
            self.assertEqual(first.args[0].shape[0], 5)
            child = make_batch()
            child.extend_seq_lens = Tensor([2, 3])
            backend.forward_extend(q, q, q, layer, child, idx_q=q, idx_k=q, idx_v=q)
            self.assertEqual(utils.get_cu_seqblocks.call_count, 2)
            self.assertIs(backend._prefill_seqblock_meta[0], child)
            backend.init_forward_metadata_out_graph(batch)
            self.assertIsNone(backend._prefill_seqblock_meta)


if __name__ == "__main__":
    unittest.main()
