# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Build hook for the MetaX SOL extensions.

Compiles the .maca sources with mxcc into the runtime package dir
(multimodal_gen/runtime/layers/attention/metax_sol{,/quantization}/*.so) so
both install paths produce them:

- ``pip install -e .`` / wheel build of the sglang main package
  (python/setup.py runs this hook), and
- installing the sgl-kernel package (kernels/aot/setup.py, the only other
  native build step on a MACA host).

Skipped when the runtime .so files already exist; run build.sh by hand to
force a rebuild. Foreign trees (no csrc/) and non-MACA hosts (no mxcc) are
ignored. stdlib-only: this runs inside setup.py where sglang is not
importable yet.
"""

import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RUNTIME_DIR = _HERE.parents[1] / "multimodal_gen/runtime/layers/attention/metax_sol"
_SO_FILES = ("online.so", "sol_attn_fp8.so", "select_proxy.so", "anchor_proxy.so")


def ensure_built() -> None:
    if not (_HERE / "csrc").is_dir():
        return
    mxcc = (
        Path(os.environ.get("MACA_PATH", "/opt/maca"))
        / "mxgpu_llvm"
        / "bin"
        / "mxcc"
    )
    if not mxcc.is_file():
        return  # not a MACA host
    if all((_RUNTIME_DIR / name).exists() for name in _SO_FILES):
        return
    # pip build isolation hides torch from sys.executable (and its PYTHONPATH
    # sitecustomize hijacks spawned pythons); probe via metadata and fall back
    # to the conda python the MACA images ship.
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    python_bin = sys.executable
    probe = subprocess.run(
        [
            python_bin,
            "-c",
            "import importlib.metadata; importlib.metadata.version('torch')",
        ],
        capture_output=True,
        env=env,
    )
    if probe.returncode != 0:
        python_bin = "/opt/conda/bin/python"
    print("Building metax_sol_attn extensions", file=sys.stderr)
    try:
        subprocess.run(
            ["bash", "build.sh"],
            cwd=_HERE,
            check=True,
            env=dict(env, PYTHON_BIN=python_bin),
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"metax_sol_attn build failed ({exc.returncode}); "
            "see the build.log files under .build/metax_sol_attn"
        ) from exc
