import importlib.util
from pathlib import Path
import unittest

root = Path(__file__).resolve().parents[2]
path = root / "python/sglang/srt/layers/moe/c600u_ep16/policy.py"
spec = importlib.util.spec_from_file_location("decode_policy", path)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class TestDecodeBand(unittest.TestCase):
    def test_live_rows(self):
        for upper in range(513):
            counts = [0] * 14 + [upper // 2, upper]
            bucket = policy.band(counts, 0)
            rows = policy.execution_rows(counts, bucket, True)
            self.assertLessEqual(upper, rows)
            self.assertLessEqual(rows, bucket)
            self.assertEqual(policy.execution_rows(counts, bucket, False), bucket)
            for live in counts:
                self.assertEqual(policy.band(counts, live), bucket)
            if upper % 4 == 0 and upper:
                self.assertEqual(rows, upper)
            if upper == 0:
                self.assertEqual(rows, 6)

    def test_all_sizes(self):
        for width, limit in ((1, 128), (4, 128), (6, 32)):
            for bs in range(limit + 1):
                maximum = bs * width
                counts = [maximum, 0, maximum // 2, *([0] * 13)]
                bands = {policy.band(counts, local) for local in counts}
                self.assertEqual(len(bands), 1)
                upper = bands.pop()
                self.assertGreaterEqual(upper, maximum)
                self.assertIn(upper, (6, 12, 24, 48, 96, 192, 256, 512))
                self.assertTrue(upper == 6 or maximum > upper // 2)

    def test_verify_widths(self):
        for bs, expected in (
            (1, 6),
            (2, 12),
            (4, 24),
            (8, 48),
            (16, 96),
            (32, 192),
            (48, 192),
            (49, 256),
            (64, 256),
            (65, 512),
            (128, 512),
        ):
            counts = [4 * bs, 0] + [4] * 14
            bucket = policy.band(counts, 0)
            self.assertEqual(bucket, expected)
            self.assertEqual(policy.execution_rows(counts, bucket, True), 4 * bs)

    def test_fail_closed(self):
        for counts, local in (
            (None, 2),
            ([1] * 8, 1),
            ([513] * 16, 513),
            ([0] * 15 + [516], 0),
            ([2] * 16, 3),
        ):
            with self.assertRaises(ValueError):
                policy.band(counts, local)

    def test_auto_dispatch(self):
        from types import SimpleNamespace

        model = SimpleNamespace(
            model_type="deepseek_v41",
            hidden_size=5120,
            moe_intermediate_size=2304,
            num_experts_per_tok=6,
            n_routed_experts=384,
            n_shared_experts=1,
            num_hidden_layers=40,
        )
        setup = dict(
            role="decode",
            tp=16,
            dp=16,
            ep=16,
            is_draft=False,
            mega_mhc=True,
            deep_ep=True,
            deep_gemm=True,
            fused_shared=0,
        )
        self.assertTrue(policy.supports_decode(model, **setup))
        for field, val in (
            ("role", "prefill"),
            ("role", "null"),
            ("is_draft", True),
            ("tp", 8),
            ("ep", 8),
            ("dp", 8),
            ("fused_shared", 1),
            ("mega_mhc", False),
            ("deep_ep", False),
            ("deep_gemm", False),
        ):
            self.assertFalse(policy.supports_decode(model, **{**setup, field: val}))
        model.hidden_size = 4096
        self.assertFalse(policy.supports_decode(model, **setup))


if __name__ == "__main__":
    unittest.main()
