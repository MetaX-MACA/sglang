# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""The native sgl_kernel package still imports this public Python wrapper."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import sgl_kernel.moe as moe
import torch

from sglang.test.test_utils import CustomTestCase


class TestMoEExport(CustomTestCase):
    def test_grouped_fp8_export_preserves_arguments(self):
        operator = Mock()
        operands = [object() for _ in range(18)]
        with patch.object(
            torch.ops.sgl_kernel,
            "fp8_blockwise_scaled_grouped_mm",
            SimpleNamespace(default=operator),
            create=True,
        ):
            moe.fp8_blockwise_scaled_grouped_mm(*operands)
        operator.assert_called_once_with(*operands)


if __name__ == "__main__":
    unittest.main()
