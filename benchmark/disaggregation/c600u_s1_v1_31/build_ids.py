"""Build the optional input ID helper in a private import directory."""

import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

FAST_IDS = "_sgl_i64_23.abi3.so"


def build_fast_ids(work):
    """Build for the stable CPython 3.10+ ABI before workers start."""
    cc = shutil.which("cc")
    include = sysconfig.get_path("include")
    if (
        sys.implementation.name != "cpython"
        or not cc
        or not include
        or not (Path(include) / "Python.h").is_file()
    ):
        print(
            "No C toolchain or CPython headers. Using standard input ID conversion.",
            file=sys.stderr,
        )
        return
    with tempfile.TemporaryDirectory(dir=work) as temp:
        lib = Path(temp) / Path(FAST_IDS).name
        try:
            subprocess.run(
                [
                    cc,
                    "-O3",
                    "-std=c11",
                    "-fPIC",
                    "-shared",
                    "-I" + include,
                    str(
                        Path(__file__).resolve().parent.parent
                        / "k4_s1_framework/sgl_i64_23.c"
                    ),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"Using standard input ID conversion ({error})", file=sys.stderr)
            return
        lib.rename(work / FAST_IDS)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    build_fast_ids(dest)
