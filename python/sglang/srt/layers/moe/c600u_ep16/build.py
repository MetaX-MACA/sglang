"""Build DS41F EP16 kernels and a private DeepGEMM header tree, without a GPU."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
SRC = HERE / "csrc"
BUILD = HERE / "_build"
MHC_HEADER = "deep_gemm/impls/bf16_mega_mhc_maca_c.cuh"
# DeepGEMM 0.6 has no int8 packed output parameter. Keep both ABIs
# explicit and reject unknown header revisions before patching a copy.
DG06_SHA = "c684ddb2294055d50c383defe2a9bbcc5e7e24eda59d1e74ba5a8c15d5f69bdd"
K128_HEADERS = {
    DG06_SHA: "b8d01e3beb36190a93be0997b7c2999dd2148d28f8f6d1a6ac7bdcac70cd7806",
    "8a61c35e9687975f2a0f4101dbc03feffb02db7c8dfcaf1db3049f444267552a": "e478e3eae726331793c7228666e64d49dafe1c3cc3cc66a1b8d4244dff332d02",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_headers(out):
    spec = importlib.util.find_spec("deep_gemm")
    if not spec or not spec.origin:
        raise RuntimeError("Install the tested MetaX DeepGEMM package first")
    include = Path(spec.origin).parent / "include"
    base_sha = sha(include / MHC_HEADER)
    if base_sha not in K128_HEADERS:
        raise RuntimeError("Incompatible Mega-mHC header in " + str(include))
    shutil.copytree(include, out)
    header = out / MHC_HEADER
    anchor = "amax = fmaxf(amax, lane_ops::shfl_xor(amax, 2));"
    extra = """
                // Dedicated shifted FFN boundary. Four scales packed in one
                // standard UE8M0 word now agree, so no K32 -> K128 recast.
                if (kIsShifted && hidden==5120 && !y_shared_sf && !y_quant_pack) {
                    amax = fmaxf(amax, lane_ops::shfl_xor(amax, 4));
                    amax = fmaxf(amax, lane_ops::shfl_xor(amax, 8));
                }
"""
    if base_sha == DG06_SHA:
        extra = extra.replace(" && !y_quant_pack", "")
    header.write_text(header.read_text().replace(anchor, anchor + extra))
    if sha(header) != K128_HEADERS[base_sha]:
        raise RuntimeError("K128 header checksum mismatch")


def build_kernel(name, registers, out, rows=0):
    flags = (SRC / "xcore1600.rsp").read_text().splitlines()
    # All specializations sharing an arena must agree on the message protocol.
    # The small and small12 implementations have their own arenas.
    if name == "large":
        relay = os.environ.get("DS41_EP16_MX_RELAY", "0")
        if relay not in ("0", "1"):
            raise ValueError("DS41_EP16_MX_RELAY must be 0 or 1")
        if relay == "1":
            flags.append("-DDS41_EP16_MX_RELAY=1")
    variant = f"verify{rows}" if rows else name
    target = out / variant / "c600u_megamoe_persistent.so"
    target.parent.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for file in (*SRC.glob("*.cuh"), *SRC.glob("*.inc"), *(SRC / name).iterdir()):
            shutil.copyfile(file, Path(tmp) / file.name)
        if name == "small12":
            abi = SRC / "small" / "c600u_megamoe_abi.cuh"
            shutil.copyfile(abi, Path(tmp) / abi.name)
        subprocess.run(
            [
                "/opt/maca/mxgpu_llvm/bin/mxcc",
                *flags,
                f"-DMEGAMOE_VERIFY_ROWS={rows}",
                "-mllvm",
                f"-max-mtreg-number={registers}",
                "-o",
                "m48_pointers.so",
            ],
            cwd=tmp,
            check=True,
        )
        (Path(tmp) / "m48_pointers.so").rename(target)
    print(target.parent.name, sha(target), flush=True)
    return target.relative_to(out).as_posix(), sha(target)


def main():
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        out = Path(work)
        build_headers(out / "include")
        small = build_kernel("small", 128, out)
        small12 = build_kernel("small12", 128, out)
        large = build_kernel("large", 168, out)
        # Widths count tokens per EP rank, not requests. The wide kernel
        # uses 32-bit routing packets and serves all launches above 192 rows.
        variants = {
            4: "small",
            8: "small12",
            16: "large",
            32: "large",
            64: "large",
            128: "large",
        }
        kernels = {
            n: build_kernel(name, 128 if n <= 8 else 168, out, n)
            for n, name in variants.items()
        }
        (out / "row_kernels.json").write_text(json.dumps(kernels, indent=2))
        wide = build_kernel("large", 168, out, 512)
        bands = []
        for rows, capacity, ctas, (lib, digest) in [
            (6, 8, 4, small),
            (12, 12, 4, small12),
            (192, 192, 3, large),
            (512, 512, 3, wide),
        ]:
            profile = dict(
                tile=64,
                capacity=capacity,
                ctas_per_mp=ctas,
                routed_lib=lib,
                routed_sha256=digest,
                shared_lib=lib,
                shared_sha256=digest,
                shared_rows=max(192, capacity),
                shared_groups=1,
                dynamic_shared=True,
            )
            bands.append(dict(through_rows=rows, profile=profile))
        (out / "profiles.json").write_text(json.dumps(dict(bands=bands), indent=2))
        # Stage all outputs before replacing the manifest. Build with workers stopped.
        for name in (
            "include",
            "small",
            "small12",
            "large",
            "verify512",
            *(f"verify{n}" for n in variants),
            "row_kernels.json",
            "profiles.json",
        ):
            target = BUILD / name
            if target.exists() and target.is_dir():
                target.rename(out / ("previous_" + name))
            os.replace(out / name, target)


if __name__ == "__main__":
    main()
