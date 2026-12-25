#!/usr/bin/env python3
"""Build exactly one offline wheel in a clean staging directory and check its contents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
PACKAGE = "ds41_c600u_prefill"
EXTENSIONS = {".py", ".s", ".in", ".json", ".cuh"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--build-int8-score",
        action="store_true",
        help="Include the optional C600-U Decode INT8 scorer",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ds41-wheel-") as td:
        stage = Path(td)
        for name in (
            "pyproject.toml",
            "setup.cfg",
            "setup.py",
            "build-device.sh",
            "build_c600u_score.py",
        ):
            shutil.copy2(ROOT / name, stage / name)
        expected = {}
        for f in (ROOT / PACKAGE).rglob("*"):
            if (
                not f.is_file()
                or "__pycache__" in f.parts
                or f.suffix not in EXTENSIONS | {".cu"}
            ):
                continue
            key = f.relative_to(ROOT).as_posix()
            if f.suffix != ".cu":
                expected[key] = f.read_bytes()
            target = stage / key
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(f, target)
        flashmla = PACKAGE + "/attn/flashmla/"
        for key in (
            "payload.json",
            "indexer/__init__.py",
            "indexer/plugin.py",
            "indexer/native.json",
            "indexer/score.py",
            "indexer/c600u_int8_score.py",
            "indexer/topk.py",
            "indexer/paged.cuh",
            "indexer/sparse_bf16.cuh",
            "attn/flashmla/kernels.json",
            "attn/flashmla/envelope.s.in",
            "attn/flashmla/grouped_prefill.py",
            "attn/flashmla/prewarm.py",
            "pd/prefill_requests.py",
            "moe/local_replay.py",
            "moe/graph_projection.py",
            "moe/w13_stitch.py",
            "moe/short_layout.py",
        ):
            if f"{PACKAGE}/{key}" not in expected:
                raise RuntimeError(f"Missing input {key}")
        registry = json.loads(expected[flashmla + "kernels.json"])
        generated = {
            flashmla + "asm/" + k + ".s": registry["images"][k]["sha256"]
            for k in registry["primary"]
        }
        for k in ("direct3", "standard1", "standard16"):
            spec = registry["images"][k]
            generated[flashmla + "bin/" + k + "-" + spec["sha256"][:20] + ".elf"] = (
                spec["elf_sha256"],
                spec["elf_sha256_maca311"],
            )
        libs = {
            PACKAGE + "/moe/" + n + ".so"
            for n in ("visibility", "libdeliver", "libquant512", "quant")
        }
        if args.build_int8_score:
            libs.add(PACKAGE + "/indexer/libc600u_int8_score.so")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-index",
                "--no-deps",
                "--no-build-isolation",
                "--no-cache-dir",
                "-w",
                "out",
                ".",
            ],
            cwd=stage,
            env=dict(os.environ, DS41_BUILD_INT8_SCORE=str(int(args.build_int8_score))),
            check=True,
        )
        (wheel,) = (stage / "out").glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Invalid wheel archive")
            actual = {n for n in archive.namelist() if ".dist-info/" not in n}
            wanted = set(expected) | set(generated) | libs
            if actual != wanted:
                raise RuntimeError(
                    f"Unexpected wheel contents: {sorted(actual ^ wanted)}"
                )
            for key in libs:
                if not archive.read(key).startswith(b"\x7fELF"):
                    raise RuntimeError(f"Invalid shared library: {key}")
            for key, digest in generated.items():
                if hashlib.sha256(archive.read(key)).hexdigest() not in (
                    digest if isinstance(digest, tuple) else (digest,)
                ):
                    raise RuntimeError(f"Generated file mismatch: {key}")
            for key, data in expected.items():
                if archive.read(key) != data:
                    raise RuntimeError(f"Wheel file mismatch: {key}")
        args.out.mkdir(parents=True, exist_ok=True)
        dest = args.out / wheel.name
        shutil.copy2(wheel, dest)
        print(f"Verified {len(wanted)} files")
        print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)


if __name__ == "__main__":
    main()
