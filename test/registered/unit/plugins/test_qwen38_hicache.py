from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.plugins.Qwen.feature import hicache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHiCache(TestCase):
    def setUp(self):
        self.store = SimpleNamespace(mha_suffix="tp1", registered_pools={})

    def test_only_qsa_indexer_uses_tp_shard(self):
        transfer = SimpleNamespace(name=PoolName.INDEXER)
        pool = SimpleNamespace(pool_name="qsa_indexer")
        self.store.registered_pools[transfer.name] = pool
        original = Mock(return_value=(["abc_shared_indexer"], 1))
        self.assertEqual(
            hicache.component_keys(original, self.store, ["abc"], transfer),
            (["abc_tp1_qsa_indexer"], 1),
        )
        original.assert_not_called()
        pool.pool_name = "indexer"
        self.assertEqual(
            hicache.component_keys(original, self.store, ["abc"], transfer),
            original.return_value,
        )

    def test_mamba_keys_follow_registered_page_views(self):
        transfer = SimpleNamespace(name=PoolName.MAMBA)
        pool = object.__new__(MambaPoolHost)
        pool.layout = "page_first_direct"
        pool.page_size = 1
        pool.conv_buffer = [torch.empty(3, 2, 1, 8)]
        pool.slot_state_buffers = [
            torch.empty(3, 5),
            torch.empty(3, 4, dtype=torch.int32),
        ]
        pool.slot_state_device_tensors = pool.slot_state_buffers
        self.store.registered_pools[transfer.name] = pool
        for temporal in (0, 2):
            pool.temporal_buffer = torch.empty(3, 2, 1, temporal)
            suffixes = (["temporal"] if temporal else []) + ["conv_0"]
            native = Mock(
                return_value=(
                    [f"{key}_tp1_{s}" for key in "ac" for s in suffixes],
                    len(suffixes),
                )
            )
            keys, width = hicache.component_keys(
                native, self.store, ["a", "c"], transfer
            )
            self.assertEqual(width, len(suffixes) + 2)
            self.assertEqual(
                keys,
                [
                    f"{key}_tp1_{s}"
                    for key in "ac"
                    for s in suffixes + ["ple_0", "ple_1"]
                ],
            )
            indices = torch.tensor([2, 0])
            ptrs, sizes = hicache.buffer_meta(
                lambda store, host_pool, rows: host_pool.get_page_buffer_meta(rows),
                self.store,
                host_pool=pool,
                rows=indices,
            )
            expected = [
                buf[i]
                for i in (2, 0)
                for buf in pool.get_hybrid_pool_buffer()
                if buf.numel()
            ]
            self.assertEqual(ptrs, [row.data_ptr() for row in expected])
            self.assertEqual(sizes, [row.nbytes for row in expected])
            self.assertEqual(len(keys), len(ptrs))
            with self.assertRaises(NotImplementedError):
                pool.get_page_buffer_meta(indices)

    def test_native_pool_passes_through(self):
        pool = SimpleNamespace(slot_state_buffers=[])
        self.store.registered_pools[PoolName.MAMBA] = pool
        self.assertIs(
            hicache.buffer_meta(lambda store, host_pool: host_pool, self.store, pool),
            pool,
        )
