# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""MACA regression for packed DSA INT8 KV, sparse decode and HiCache."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    dequantize_k_cache_paged_dsa,
    dequantize_k_cache_paged_ref,
)
from sglang.kernels.ops.attention.dsa.triton_flashmla_kv import (
    flash_mla_with_kvcache_torch,
    flash_mla_with_kvcache_triton,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import is_maca
from sglang.test.test_utils import CustomTestCase


class TestMacaDsaInt8KV(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not is_maca():
            self.skipTest("Requires the MACA vendor INT8 kernels")
        self.config_scope = get_context().override_server_args(model_path="dummy")
        self.config_scope.install()
        self.addCleanup(self.config_scope.restore)
        parallel = get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0)
        parallel.__enter__()
        self.addCleanup(parallel.__exit__, None, None, None)
        torch.manual_seed(27)

    def make_pool(self, dtype=torch.int8):
        return MLATokenToKVPool(
            size=192,
            page_size=64,
            dtype=dtype,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cuda",
            enable_memory_saver=False,
            use_dsa=True,
            override_kv_cache_dim=656,
        )

    def make_nope_kpool_pool(self):
        return DSATokenToKVPool(
            size=768,
            page_size=256,
            dtype=torch.int8,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            layer_num=2,
            device="cuda",
            index_head_dim=128,
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=2,
            enable_memory_saver=False,
            kv_cache_dim=528,
        )

    def test_store_gather_decode_and_graph(self):
        self.check_store_gather_decode_and_graph(self.make_pool(), 64)

    def test_nope_kpool_store_gather_decode_and_graph(self):
        self.check_store_gather_decode_and_graph(self.make_nope_kpool_pool(), 0)

    def check_store_gather_decode_and_graph(self, pool, rope_dim):
        keys = torch.randn(4, 1, 512, device="cuda", dtype=torch.bfloat16)
        rope = torch.randn(4, 1, rope_dim, device="cuda", dtype=torch.bfloat16)
        keys[0, :, :128] = 0
        locs = [130, 2, 65, 0] if rope_dim else [513, 2, 257, 0]
        loc = torch.tensor(locs, device="cuda", dtype=torch.int64)
        pool.set_mla_kv_buffer(SimpleNamespace(layer_id=0), loc, keys, rope)
        # NoPE callers can also omit the RoPE tensor.
        if not rope_dim:
            pool.set_mla_kv_buffer(SimpleNamespace(layer_id=0), loc, keys, None)
        cache = pool.get_key_buffer(0)
        self.assertEqual(cache.dtype, torch.int8)
        self.assertEqual(cache.shape[-1], 528 + 2 * rope_dim)
        if rope_dim:
            self.assertTrue(torch.all(cache[0] == 0).item())
        actual = dequantize_k_cache_paged_dsa(cache, loc[:3])
        reference = dequantize_k_cache_paged_ref(cache, loc[:3])
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual[..., 512:], rope[:3], rtol=0, atol=0)
        torch.testing.assert_close(actual[..., :512], keys[:3], rtol=0.01, atol=0.02)

        query = torch.randn(
            2, 1, 16, 512 + rope_dim, device="cuda", dtype=torch.bfloat16
        )
        indices = torch.tensor(
            [[[locs[0], locs[1], -1, locs[2]]], [[-1, -1, -1, -1]]],
            device="cuda",
            dtype=torch.int32,
        )
        # Match the production sparse width, including fully invalid tiles.
        indices = F.pad(indices, (0, 2047), value=-1)
        paged = cache.view(-1, 64, 1, cache.shape[-1])
        expected, expected_lse = flash_mla_with_kvcache_torch(query, paged, indices)
        kwargs = dict(
            q=query,
            k_cache=paged,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            indices=indices,
        )
        output, lse = flash_mla_with_kvcache_triton(**kwargs)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
        # The Torch/vendor prefill oracle rounds dequantized keys to BF16;
        # the packed decoder retains FP32 products through the score sum.
        torch.testing.assert_close(lse, expected_lse, rtol=0.01, atol=0.005)
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue((output[1] == 0).all().item())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, _ = flash_mla_with_kvcache_triton(**kwargs)
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0.02, atol=0.02)

        # Exercise the production prefill route, including INT8 gather/dequant
        # and the vendor BF16 sparse attention call at the model's head width.
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.device_sm_major = 8
        backend.dsa_index_kpool = getattr(pool, "index_kpool", 1)
        backend.dsa_index_topk = 2048
        width = backend.dsa_index_topk + backend.dsa_index_kpool - 1
        prefill_indices = indices[:1, :, :width].contiguous()
        prefill_expected, _ = flash_mla_with_kvcache_torch(
            query[:1], paged, prefill_indices
        )
        prefill_output = backend._forward_flashmla_sparse(
            query[0], cache, 512, prefill_indices[:, 0], query.shape[-1] ** -0.5
        )
        torch.testing.assert_close(
            prefill_output, prefill_expected[:, 0], rtol=0.02, atol=0.02
        )

    def test_vendor_decode_preserves_rope_query(self):
        """Packed FP8 decode must include RoPE in attention scores."""
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        loc = torch.tensor([130, 2, 65, 3], device="cuda", dtype=torch.int64)
        keys = torch.randn(4, 1, 512, device="cuda", dtype=torch.bfloat16) * 0.25
        rope = torch.randn(4, 1, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        routes = torch.tensor(
            [[130, 2, 65, 3], [3, 65, -1, 130]], device="cuda", dtype=torch.int32
        )
        routes = F.pad(routes, (0, 2044), value=-1)
        layer = SimpleNamespace(tp_q_head_num=16, head_dim=576)
        metadata = SimpleNamespace(
            flashmla_sched_metadata=SimpleNamespace(tile_scheduler_metadata=None),
            dsa_cache_seqlens_int32=torch.tensor(
                [4, 3], device="cuda", dtype=torch.int32
            )
        )
        scale = 576**-0.5

        pool = self.make_pool(torch.float8_e4m3fn)
        pool.set_mla_kv_buffer(SimpleNamespace(layer_id=0), loc, keys, rope)
        cache = pool.get_key_buffer(0)
        paged = cache.view(-1, 64, 1, 656)
        backend = SimpleNamespace(
            dsa_kv_cache_store_fp8=True,
            dsa_kv_cache_store_int8=False,
            qk_rope_head_dim=64,
            dsa_index_kpool=1,
            _dequantize_flashmla_kpool_fp8=False,
            dsa_kv_cache_is_quantized=True,
            kv_lora_rank=512,
            flashmla_kv_num_q_heads=64,
            physical_page_size=64,
            kv_cache_dim=656,
            dsa_index_topk=2048,
        )
        for heads in (16, 64):
            with self.subTest(heads=heads):
                layer.tp_q_head_num = heads
                query = torch.zeros(2, heads, 576, device="cuda", dtype=torch.bfloat16)
                query[..., 512:] = torch.randn_like(query[..., 512:]) * 8

                def reference():
                    return flash_mla_with_kvcache_torch(
                        query.unsqueeze(1),
                        paged,
                        routes.unsqueeze(1),
                        softmax_scale=scale,
                    )[0]

                def decode():
                    return DeepseekSparseAttnBackend._forward_flashmla_kv_maca(
                        backend, query, cache, 512, scale, layer, metadata, routes
                    )

                expected = reference()
                no_rope, _ = flash_mla_with_kvcache_torch(
                    torch.zeros_like(query).unsqueeze(1),
                    paged,
                    routes.unsqueeze(1),
                    softmax_scale=scale,
                )
                self.assertGreater((expected - no_rope).abs().max().item(), 0.05)
                torch.testing.assert_close(decode(), expected, rtol=0.02, atol=0.02)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = decode()
                for _ in range(2):
                    query[..., 512:].mul_(-1)
                    graph.replay()
                    torch.testing.assert_close(
                        captured, reference(), rtol=0.02, atol=0.02
                    )

    def test_hicache_preserves_packed_bytes(self):
        self.check_hicache_preserves_packed_bytes(self.make_pool())

    def test_nope_kpool_hicache_preserves_packed_bytes(self):
        self.check_hicache_preserves_packed_bytes(self.make_nope_kpool_pool())

    def check_hicache_preserves_packed_bytes(self, pool):
        pool.kv_buffer[0].random_(0, 256)
        host = MLATokenToKVPoolHost(
            buffer_info=pool.get_device_pool_infos()[0].buffer_info,
            device_capacity_tokens=pool.size,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
            target_layer_num=pool.layer_num,
            host_to_device_ratio=1,
            host_size=0,
            page_size=pool.page_size,
            layout="layer_first",
            override_kv_cache_dim=pool.kv_cache_dim,
        )
        # Use the production HiCache per-layer interface in both directions.
        loc = torch.cat(
            [
                torch.arange(
                    p * pool.page_size, (p + 1) * pool.page_size, device="cuda"
                )
                for p in (1, 2)
            ]
        )
        host_loc = torch.arange(2 * pool.page_size, device="cuda", dtype=torch.int64)
        expected = pool.kv_buffer[0][loc].clone()
        host.backup_from_device_all_layer(pool, host_loc, loc, io_backend="kernel")
        torch.cuda.synchronize()
        pool.kv_buffer[0][loc] = 0
        host.load_to_device_per_layer(pool, host_loc, loc, 0, io_backend="kernel")
        torch.cuda.synchronize()
        torch.testing.assert_close(pool.kv_buffer[0][loc], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
