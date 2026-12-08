"""Check the actual platform probe without importing the GPU runtime."""
import ast
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / 'python/sglang/srt/utils/common.py'


def probes(torch):
    tree = ast.parse(SOURCE.read_text())
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('is_maca', 'is_musa')]
    ns = {'torch': torch, 'lru_cache': lru_cache}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(SOURCE), 'exec'), ns)
    return ns['is_musa']


class TestMusaProbe(unittest.TestCase):
    def test_maca_never_imports_musa(self):
        probe = probes(SimpleNamespace(__version__='2.10.0+metax3.10', version=SimpleNamespace()))
        with patch('builtins.__import__', side_effect=AssertionError('unexpected import')):
            self.assertFalse(probe())

    def test_missing_musa_still_returns_false(self):
        probe = probes(SimpleNamespace(__version__='2.10.0+cu128', version=SimpleNamespace()))
        with patch('builtins.__import__', side_effect=ImportError('torchada')):
            self.assertFalse(probe())

    def test_musa_build_still_detected(self):
        probe = probes(SimpleNamespace(__version__='2.10.0', version=SimpleNamespace(musa='4.3')))
        with patch('builtins.__import__', return_value=SimpleNamespace()):
            self.assertTrue(probe())


if __name__ == '__main__':
    unittest.main()
