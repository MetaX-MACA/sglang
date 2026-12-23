"""CPU-only equivalence checks for the optional DS41F input ID helper."""

import importlib.util
import subprocess
import os
import shutil
import sys
import sysconfig
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = Path(__file__).resolve().parent
FIELDS = ROOT / "python/sglang/srt/utils/field_validators.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod





def fields(enabled, module):
    with patch.dict(os.environ, {"DS41_FAST_INPUT_IDS": enabled}, clear=True):
        with patch.dict(sys.modules, {"_sgl_i64_23": module}):
            return load("fields", FIELDS)


def outcome(fn, x):
    try:
        result = fn(x)
    except (TypeError, ValueError, OverflowError) as exc:
        return type(exc), str(exc)
    if isinstance(result, array):
        return result.typecode, result.tobytes()
    return result is x, result


class TestInputIDs(unittest.TestCase):
    def test_no_extension_or_explicit_disable(self):
        for flag, module in (("0", object()), ("1", None)):
            f = fields(flag, module)
            self.assertIsNone(f._fast_ids)
            self.assertEqual(f.pack_input_ids([1, -1]), array("q", [1, -1]))
            with self.assertRaises(ValueError):
                f.validate_list_i64_1d([1, 2**63])

    def test_native_and_fallback(self):
        include = sysconfig.get_path("include")
        if (sys.implementation.name != "cpython" or not shutil.which("cc")
                or not include or not (Path(include) / "Python.h").is_file()):
            self.skipTest("requires a C compiler and CPython headers")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            library = work / "_sgl_i64_23.abi3.so"
            subprocess.run(
                ["cc", "-O3", "-shared", "-fPIC", "-I" + include,
                 str(BUNDLE / "sgl_i64_23.c"), "-o", str(library)], check=True
            )
            native = load("_sgl_i64_23", library)
            self.assertTrue(native.is_exact([-(2**63), 0, 2**63 - 1]))
            self.assertFalse(native.is_exact([True]))
            self.assertIsNone(native.pack_bytes([2**63]))
            base, opt = fields("0", None), fields("1", native)
            self.assertIs(opt._fast_ids, native)
            self.check_equivalence(base, opt)

    def check_equivalence(self, base, opt):
        class IntSubclass(int):
            pass

        class ListSubclass(list):
            pass

        class Index:
            def __index__(self):
                return 7

        cases = [
            None, [], [1, 2], [-(2**63), 2**63 - 1], [True, False], [1, 2**63],
            [1, -(2**63) - 1], [None], [1, 1.5], [1, "x"], [1, Index()],
            [IntSubclass(2)], ListSubclass([1, 2]), [[1, 2], []], [[1], [2, "x"]],
            array("q", [1]), (1, 2), list(range(260096)),
        ]
        for i, x in enumerate(cases):
            with self.subTest(case=i):
                self.assertEqual(
                    outcome(base.validate_optional_list_i64_1d_2d, x),
                    outcome(opt.validate_optional_list_i64_1d_2d, x),
                )
                self.assertEqual(outcome(base.pack_input_ids, x), outcome(opt.pack_input_ids, x))
        ids = [1, 2, 3]
        self.assertIs(opt.validate_list_i64_1d(ids), ids)
        ids[:] = [-1, 4]
        self.assertEqual(opt.pack_input_ids(ids), array("q", [-1, 4]))


if __name__ == "__main__":
    unittest.main()
