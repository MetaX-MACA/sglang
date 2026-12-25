"""Build the optional C600-U shared-page scorer without touching site-packages."""

import importlib.util
from pathlib import Path
import subprocess
import sys


def build(out):
    directory = Path(__file__).resolve().parent / "ds41_c600u_prefill/indexer"
    include = Path(importlib.util.find_spec("deep_gemm").origin).parent / "include"
    subprocess.run(
        [
            "mxcc",
            "-std=c++17",
            "-x",
            "maca",
            "-I/opt/maca/include",
            f"-I{include}",
            "--offload-arch=xcore1600",
            "--compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi",
            "-mllvm",
            "-metaxgpu-direct-address=disall",
            "-shared",
            str(directory / "c600u_int8_score.cu"),
            "-L/opt/maca/lib",
            "-lmcruntime",
            "-o",
            str(Path(out) / "libc600u_int8_score.so"),
        ],
        check=True,
    )


if __name__ == "__main__":
    build(sys.argv[1])
