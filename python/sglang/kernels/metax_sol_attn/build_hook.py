"""Build hook for the MetaX SOL extensions.

Compiles the .maca sources with mxcc into the runtime package dir
(multimodal_gen/runtime/layers/attention/metax_sol{,/quantization}/*.so) so
both install paths produce them:

- ``pip install -e .`` / wheel build of the sglang main package
  (python/setup.py runs this hook), and
- installing the sgl-kernel package (kernels/aot/setup.py, the only other
  native build step on a MACA host).

Skipped when the runtime .so files already exist or mxcc is unavailable.
An automatic build failure warns and lets installation continue. Run build.sh
directly to force a rebuild and get an error exit status. This hook uses only
the standard library because setup.py can run before sglang is importable.
"""

import os
import runpy
import subprocess
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RUNTIME_DIR = _HERE.parents[1] / "multimodal_gen/runtime/layers/attention/metax_sol"


def _extensions_complete() -> bool:
    names = runpy.run_path(str(_RUNTIME_DIR / "__init__.py"))["REQUIRED_EXTENSIONS"]
    return all((_RUNTIME_DIR / name).is_file() for name in names)


def ensure_built() -> None:
    if not (_HERE / "csrc").is_dir():
        return
    maca_path = Path(os.environ.get("MACA_PATH", "/opt/maca"))
    mxcc = Path(os.environ.get("MXCC", maca_path / "mxgpu_llvm/bin/mxcc"))
    if not mxcc.is_file():
        return  # not a MACA host
    # Both distributions may build concurrently from the same checkout.
    import fcntl

    output = Path(
        os.environ.get("SOL_BUILD_ROOT", _HERE.parents[3] / ".build/metax_sol_attn")
    )
    try:
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not _extensions_complete():
                _build()
    except (OSError, subprocess.CalledProcessError) as exc:
        warnings.warn(
            f"Optional metax_sol_attn build failed ({exc}). "
            f"See {output} or run {_HERE / 'build.sh'} to retry.",
            RuntimeWarning,
        )


def _build() -> None:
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
    subprocess.run(
        ["bash", "build.sh"],
        cwd=_HERE,
        check=True,
        env=dict(env, PYTHON_BIN=python_bin),
    )
