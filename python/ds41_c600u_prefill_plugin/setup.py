"""Build device code alongside the copied Python package, outside the source tree."""

import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPrefill(build_py):
    def run(self):
        super().run()
        package = Path(self.build_lib).resolve() / "ds41_c600u_prefill"
        flashmla = package / "attn" / "flashmla"
        os.environ.update(CUDA_VISIBLE_DEVICES="", MACA_VISIBLE_DEVICES="")
        os.environ["PATH"] = (
            "/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:" + os.environ["PATH"]
        )
        if os.environ.get("DS41_BUILD_INT8_SCORE") == "1":
            runpy.run_path("build_c600u_score.py")["build"](package / "indexer")
        with tempfile.TemporaryDirectory(prefix="ds41-moe-") as tmp:
            subprocess.run(
                ["bash", "build-device.sh", str(package / "moe"), tmp], check=True
            )

        generator = runpy.run_path(str(flashmla / "generate31.py"))
        mla = runpy.run_path(str(flashmla / "mla31.py"))
        registry = mla["metadata"]()
        for name, spec in registry["images"].items():
            path = flashmla / "asm" / (name + ".s")
            if name in registry["primary"]:
                path.write_bytes(generator["assembly"](name).encode())
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise RuntimeError(f"Unexpected assembly for {name}")
        for name in ("direct3", "standard1", "standard16"):
            mla["assemble"](name, rebuild=True)


setup(cmdclass={"build_py": BuildPrefill})
