import unittest

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import build_kv_layer_ids, setup_state_kv_args
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_k_only_pool(start_layer: int = 0) -> MiniMaxSparseKVPool:
    """Mirror the released MiniMax-M3 config shape: all sparse layers K-only."""
    dense_layer_ids = [start_layer, start_layer + 1, start_layer + 2]
    sparse_layer_ids = [start_layer + 3 + i for i in range(4)]
    end_layer = sparse_layer_ids[-1] + 1
    return MiniMaxSparseKVPool(
        size=8,
        page_size=4,
        dtype=torch.float32,
        head_num=2,
        head_dim=8,
        idx_head_dim=16,
        dense_layer_ids=dense_layer_ids,
        sparse_layer_ids=sparse_layer_ids,
        disable_value_sparse_layer_ids=sparse_layer_ids,
        device="cpu",
        start_layer=start_layer,
        end_layer=end_layer,
    )


def _make_kv_pool(start_layer: int = 0) -> MiniMaxSparseKVPool:
    """Sparse layers with index value (index_kv_pool != None)."""
    dense_layer_ids = [start_layer, start_layer + 1]
    sparse_layer_ids = [start_layer + 2, start_layer + 3]
    end_layer = sparse_layer_ids[-1] + 1
    return MiniMaxSparseKVPool(
        size=8,
        page_size=4,
        dtype=torch.float32,
        head_num=2,
        head_dim=8,
        idx_head_dim=16,
        dense_layer_ids=dense_layer_ids,
        sparse_layer_ids=sparse_layer_ids,
        disable_value_sparse_layer_ids=[],
        device="cpu",
        start_layer=start_layer,
        end_layer=end_layer,
    )


class TestMiniMaxSparseDisaggStateKvArgs(unittest.TestCase):
    def test_setup_state_kv_args_minimax_components(self):
        pool = _make_k_only_pool()
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, pool)
        self.assertEqual(
            kv_args.state_types,
            [StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV],
        )
        self.assertEqual(len(kv_args.state_data_ptrs), 2)
        self.assertEqual(len(kv_args.state_data_ptrs[0]), pool.index_k_pool.layer_num)
        self.assertEqual(len(kv_args.state_item_lens[0]), pool.index_k_pool.layer_num)
        self.assertEqual(len(kv_args.state_data_ptrs[1]), 6)
        self.assertEqual(len(kv_args.state_item_lens[1]), 6)

    def test_pp_stage_publishes_global_layer_ids(self):
        # Layers 0-1 dense, 2-5 sparse; the second of two PP stages owns 3..5.
        def make_pool(start_layer, end_layer):
            return MiniMaxSparseKVPool(
                size=8,
                page_size=4,
                dtype=torch.float32,
                head_num=2,
                head_dim=8,
                idx_head_dim=16,
                dense_layer_ids=[0, 1],
                sparse_layer_ids=[2, 3, 4, 5],
                disable_value_sparse_layer_ids=[2, 3, 4, 5],
                device="cpu",
                start_layer=start_layer,
                end_layer=end_layer,
            )

        for (start, end), main_ids, index_ids, dense_ids in (
            ((0, 6), [2, 3, 4, 5] * 2, [2, 3, 4, 5], [0, 1] * 2),
            ((0, 2), [], [], [0, 1] * 2),
            ((1, 3), [2] * 2, [2], [1] * 2),
            ((3, 6), [3, 4, 5] * 2, [3, 4, 5], []),
        ):
            with self.subTest(start=start, end=end):
                pool = make_pool(start, end)
                kv_args = KVArgs()
                setup_state_kv_args(kv_args, pool)
                self.assertEqual(
                    build_kv_layer_ids(
                        token_to_kv_pool=pool,
                        draft_token_to_kv_pool=None,
                        num_draft_entries=0,
                        num_hidden_layers=6,
                    ),
                    main_ids,
                )
                self.assertEqual(len(main_ids), len(pool.get_sparse_kv_buf_infos()[0]))
                expected_ids = [index_ids, dense_ids]
                self.assertEqual(
                    kv_args.state_types,
                    [StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV],
                )
                self.assertEqual(kv_args.state_layer_ids, expected_ids)
                for ptrs, ids in zip(kv_args.state_data_ptrs, expected_ids):
                    self.assertEqual(len(ptrs), len(ids))

    def test_index_kv_pool_raises(self):
        pool = _make_kv_pool()
        self.assertIsNotNone(pool.index_kv_pool)
        kv_args = KVArgs()
        with self.assertRaises(NotImplementedError):
            setup_state_kv_args(kv_args, pool)


if __name__ == "__main__":
    unittest.main()
