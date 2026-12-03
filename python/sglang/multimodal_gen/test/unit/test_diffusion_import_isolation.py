# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Import smoke tests for the diffusion Torch path."""

import os
import subprocess
import sys
import unittest


class TestDiffusionImportIsolation(unittest.TestCase):
    def test_multimodal_package_import_is_lazy(self):
        """Top-level package discovery must not load the generation runtime."""
        script = """
import sys
import sglang.multimodal_gen
assert "sglang.multimodal_gen.runtime.entrypoints.diffusion_generator" not in sys.modules
"""
        env = os.environ.copy()
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=env,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )

    def test_disabled_backend_does_not_import_mlx(self):
        """Diffusion modules must remain usable without the optional MLX path."""
        script = """
import sys
import torch
from sglang.kernels.ops.diffusion import norm_infer
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
assert norm_infer is not None and RMSNorm is not None
values = torch.randn(2, 8)
actual = norm_infer(values, None, None, 1e-6)
expected = torch.nn.functional.layer_norm(values, (8,), eps=1e-6)
torch.testing.assert_close(actual, expected)
assert not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules)
"""
        env = os.environ.copy()
        env.pop("SGLANG_USE_MLX", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=env,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
