"""Exercise the C600 QSA storage layout including page copies used by PD."""

import unittest
from types import SimpleNamespace

import torch
from sglang.srt.plugins.Qwen.feature.int8_kv import (
    gather_int8_kv,
    packed_head_dim,
    scatter_int8_kv,
)
from sglang.srt.plugins.Qwen.feature.qwen_sparse_attn_adapter import (
    QSAPagedAttention,
)
from sglang.srt.utils import is_maca


@unittest.skipUnless(is_maca(), "requires a supported QSA device")
class TestQSAInt8KV(unittest.TestCase):
    def test_pool_page_size_and_cpu_round_trip(self):
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        from sglang.srt.plugins.Qwen.feature.qsa_int8_pool import QSAInt8KVPool

        pool = QSAInt8KVPool(
            size=128,
            page_size=64,
            dtype=torch.int8,
            head_num=1,
            head_dim=256,
            layer_num=2,
            device="cuda",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        # PD transfers both the payload and the four FP32 scales in each row.
        _, spans, page_bytes = pool.get_contiguous_buf_infos()
        self.assertEqual(page_bytes, [64 * 272] * 4)
        self.assertEqual(spans, [192 * 272] * 4)
        layer = SimpleNamespace(layer_id=7)
        loc = torch.arange(64, 128, device="cuda", dtype=torch.int32)
        k, v = torch.randn(2, 64, 1, 256, device="cuda", dtype=torch.bfloat16)
        pool.set_kv_buffer(layer, KVWriteLoc(loc=loc), k, v, layer_id_override=1)
        pool.load_cpu_copy(pool.get_cpu_copy(loc), loc + 64)
        for buf in (pool.get_key_buffer(1), pool.get_value_buffer(1)):
            self.assertTrue(buf[loc, :, 256:].count_nonzero().item())
            self.assertTrue(torch.equal(buf[loc], buf[loc + 64]))
        with self.assertRaisesRegex(ValueError, "masked DCP"):
            pool.set_kv_buffer(layer, loc, k, v, dcp_kv_mask=loc > 0)

    def test_group_scales_travel_with_payload(self):
        torch.manual_seed(912)
        dim = 256
        device = "cuda"
        loc = torch.tensor([5, 7, 6, 4], dtype=torch.int32, device=device)
        # Noncontiguous QKV splits, two heads, distinct K/V ranges and zero groups.
        source = torch.randn(4, 2, 2 * dim, device=device, dtype=torch.bfloat16)
        k, v = source.split(dim, dim=-1)
        # With a peak of 127 the scale is 1. Both signs must round away from zero.
        k[0, 0, :5] = k.new_tensor([127, 0.5, -0.5, 1.5, -1.5])
        k[:, :, 64:128] = 0
        v[:, :, :64] *= 16
        buffers = [
            torch.zeros(8, 2, packed_head_dim(dim), dtype=torch.int8, device=device)
            for _ in range(2)
        ]
        scatter_int8_kv(k, v, *buffers, loc)
        pages = [buf[4:].clone() for buf in buffers]
        slots = torch.cat([loc - 4, loc.new_tensor([-1])])
        result = gather_int8_kv(*pages, slots, dim)
        for actual, original in zip(result, (k, v)):
            groups = original.cpu().float().reshape(4, 2, -1, 64)
            scale = groups.abs().amax(-1, keepdim=True) / 127
            scale = torch.where(scale == 0, 1.0, scale)
            value = groups / scale
            quant = (value.sign() * (value.abs() + 0.5).floor()).clamp(-127, 127)
            expected = (quant * scale).reshape(original.shape).to(original.dtype)
            torch.testing.assert_close(actual[:-1].cpu(), expected, rtol=0, atol=0)
            self.assertEqual(actual[-1].count_nonzero().item(), 0)

    def test_sparse_page_remapping(self):
        torch.manual_seed(103)
        device = "cuda"
        page, dim = 64, 256
        slots = torch.arange(384, device=device, dtype=torch.int32)
        k, v = torch.randn(2, 384, 1, dim, device=device, dtype=torch.bfloat16)
        packed = [
            torch.zeros(384, 1, packed_head_dim(dim), dtype=torch.int8, device=device)
            for _ in range(2)
        ]
        scatter_int8_kv(k, v, *packed, slots)
        reference = gather_int8_kv(*packed, slots, dim)
        page_ids = torch.tensor([[2, 4, 1], [3, 0, 5]], device=device)
        table = (
            (page_ids[:, :, None] * page + torch.arange(page, device=device))
            .view(2, -1)
            .int()
        )
        indices = torch.full((2, 2051), -1, dtype=torch.int32, device=device)
        indices[0, :12] = torch.tensor(
            [0, 1, 2, 3, 64, 65, 66, 67, 128, 129, 130, 131], device=device
        )
        indices[1, :7] = torch.tensor([4, 5, 6, 7, 64, 65, 66], device=device)
        q = torch.randn(2, 3, dim, device=device, dtype=torch.bfloat16)
        lengths = [133, 67]
        rows = torch.arange(2, device=device, dtype=torch.int32)
        meta = SimpleNamespace(
            token_to_batch_idx=rows,
            row_req_pool_indices=rows,
            token_slot_table=table,
            sequence_lengths=torch.tensor(lengths, device=device, dtype=torch.int32),
        )
        attention = QSAPagedAttention()
        for prefill, graph in [(True, False), (False, False), (False, True)]:
            with self.subTest(prefill=prefill, graph_metadata=graph):
                meta.is_cuda_graph = graph
                options = {
                    "page_size": page,
                    "scaling": dim**-0.5,
                    "compress_ratio": 4,
                    "use_prefill_config": prefill,
                    "seq_lens_cpu": lengths,
                }
                expected = attention(q, *reference, indices, meta, table, **options)
                actual = attention(q, *packed, indices, meta, table, **options)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
