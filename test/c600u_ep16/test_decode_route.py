"""Run without torch, the vendor runtime or a GPU."""

import importlib.util
import os
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "python" / "sglang" / "srt"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route(flags):
    with patch.dict(os.environ, flags, clear=True):
        diag = load("diag", ROOT / "flashmla_diag.py")
        with patch.dict(sys.modules, {"sglang.srt.flashmla_diag": diag}):
            return load("route", ROOT / "layers/attention/c600u_decode/route.py"), diag


@dataclass(frozen=True)
class Key:
    size: int = 16
    variant_label: str = None
    logits_variant: str = "sharded"
    attention_variant: str = "v41"


class TestDecodeRoute(unittest.TestCase):
    def test_opt_in(self):
        for flags in (
            {},
            {"FLASHMLA_DIAGNOSTICS": "1"},
            {"AB_D_OBSERVE": "1", "FLASHMLA_DIAG_EP": "1", "DS41_PREFILL_AUDIT": "1"},
        ):
            r, diag = route(flags)
            self.assertFalse(r.enabled_for(None))
            self.assertIsNone(r.counts)
            self.assertFalse(diag.EP or diag.PREFILL or diag.ROUTES)
        r, diag = route({"FLASHMLA_DIAGNOSTICS": "1", "AB_D_OBSERVE": "1"})
        self.assertTrue(diag.ROUTES)
        self.assertFalse(diag.EP or diag.PREFILL)

    def test_wide_buckets_are_explicit(self):
        batch = SimpleNamespace(batch_size=2, _mla_history=1023)
        for flags, limit in [
            ({}, 32),
            ({"DS41_C600U_MLA_WIDE": "0"}, 32),
            ({"DS41_C600U_MLA_WIDE": "1"}, 128),
        ]:
            r, diag = route(flags)
            self.assertEqual(r.MAX_VERIFY_BS, limit)
            self.assertFalse(diag.EP or diag.ROUTES or diag.PREFILL)
            for size in range(1, 130):
                k = Key(size)
                self.assertEqual(
                    r.select(k, batch), Key(size, r.SHORT) if size <= limit else k
                )
                self.assertIs(
                    r.select(k, SimpleNamespace(batch_size=1, _mla_history=1024)), k
                )
            for k in (Key(64, "existing"), Key(0), Key(129)):
                self.assertIs(r.select(k, batch), k)

    def test_bound(self):
        r, _ = route({})
        requests = [
            SimpleNamespace(origin_input_ids=range(n), output_ids=range(i))
            for n, i in [(102400, 0), (1020, 7)]
        ]
        self.assertEqual(r.history(requests, 2, 4), 1023)
        self.assertIsNone(r.history(requests, 1, 4))
        requests[0].input_embeds = object()
        self.assertIsNone(r.history(requests, 2, 4))

    def test_graph_variants(self):
        r, _ = route({})
        batch = SimpleNamespace(batch_size=2, _mla_history=1023)
        for size in range(1, 33):
            key = Key(size)
            alternate = r.select(key, batch)
            self.assertEqual(alternate, Key(size, r.SHORT))
            self.assertEqual(key.variant_label, None)
        for key in (Key(64), Key(0), Key(1, "lora"), Key(8, "nolora")):
            self.assertIs(r.select(key, batch), key)
        for batch in (
            SimpleNamespace(batch_size=0),
            SimpleNamespace(batch_size=1, _mla_history=1024),
            SimpleNamespace(batch_size=2, seq_lens_cpu=[1024, 260096]),
        ):
            self.assertIs(r.select(key := Key(), batch), key)
        self.assertTrue(r.short(SimpleNamespace(batch_size=2, seq_lens_cpu=[4096, 8])))
        self.assertTrue(r.short(SimpleNamespace(batch_size=2, seq_lens_cpu=[4096])))
        dummy = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        self.assertTrue(r.short(SimpleNamespace(batch_size=1, seq_lens_cpu=dummy)))


if __name__ == "__main__":
    unittest.main()
