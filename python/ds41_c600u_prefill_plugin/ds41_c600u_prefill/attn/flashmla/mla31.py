"""Opt-in sparse BF16 prefill, MetaX C600-U / xcore1600.

Importing this module does not modify FlashMLA or SGLang. The fast path takes
64 Q heads, 1 KV head, 512 channels and 640 valid keys per row. See README.md.
"""

import ctypes as ct
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import torch

ROOT = Path(__file__).resolve().parent
PTR, I32, U32 = ct.c_void_p, ct.c_int32, ct.c_uint32


class Params(ct.Structure):
    _fields_ = (
        [(key, I32) for key in ("n", "nk", "h", "hk", "d", "v", "k")]
        + [("scale", ct.c_float), ("scale2", ct.c_float), ("arch", I32)]
        + [(key, PTR) for key in ("q", "kv", "ix", "hint", "sink", "lens")]
        + [(key, I32) for key in ("qr", "qh", "kr", "kh", "ir", "ih", "outr", "outh")]
        + [(key, PTR) for key in ("out", "mx", "lse", "stream")]
    )


if ct.sizeof(Params) != 152 or Params.out.offset != 120:
    raise RuntimeError("unexpected 64-bit kernel argument ABI")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def metadata():
    doc = json.loads((ROOT / "kernels.json").read_text())
    if doc["arch"] != "xcore1600" or doc["grid"] != 56:
        raise ValueError("incompatible kernel metadata")
    return doc


def assemble(key, rebuild=False):
    """Assemble the checked-in source, or reuse the verified local ELF."""
    d = metadata()["images"][key]
    digests = {d["elf_sha256"], d.get("elf_sha256_maca311")}
    src = ROOT / "asm" / (key + ".s")
    if _sha(src) != d["sha256"]:
        raise ValueError(f"unexpected assembly for {key}")
    dest = ROOT / "bin"
    dest.mkdir(exist_ok=True)
    elf = dest / (key + "-" + d["sha256"][:20] + ".elf")
    if not rebuild and elf.is_file() and _sha(elf) in digests:
        return elf
    with tempfile.TemporaryDirectory(dir=dest) as td:
        obj = Path(td) / "kernel.o"
        img = Path(td) / "kernel.elf"
        subprocess.run(
            [
                "mxcc",
                "-cc1as",
                "-triple",
                "mxc-metax-macahca",
                "-target-cpu",
                "xcore1600",
                "-filetype",
                "obj",
                "-o",
                obj,
                src,
            ],
            check=True,
        )
        subprocess.run(
            ["ld.lld", "-shared", "-z", "separate-loadable-segments", obj, "-o", img],
            check=True,
        )
        ph = subprocess.check_output(["readelf", "-lW", img], text=True)
        segs = [
            line.split()[1:3]
            for line in ph.splitlines()
            if line.strip().startswith("LOAD ")
        ]
        if not segs or any(int(off, 16) != int(addr, 16) for off, addr in segs):
            raise RuntimeError(
                "the MACA loader requires identical segment offsets and addresses"
            )
        # Only the recorded toolchain output is certified for this test.
        if _sha(img) not in digests:
            raise RuntimeError(
                "the ELF differs from the tested image, check the assembler and linker versions"
            )
        os.replace(img, elf)
    return elf


def _check(rt, status):
    if status:
        raise RuntimeError(rt.mcGetErrorString(status).decode(errors="replace"))


@lru_cache(None)
def _load(device, key):
    rt = ct.CDLL("/opt/maca/lib/libmcruntime.so")
    rt.mcModuleLoad.argtypes = [ct.POINTER(PTR), ct.c_char_p]
    rt.mcModuleGetFunction.argtypes = [ct.POINTER(PTR), PTR, ct.c_char_p]
    rt.mcModuleLaunchKernel.argtypes = (
        [PTR] + [U32] * 7 + [PTR, ct.POINTER(PTR), ct.POINTER(PTR)]
    )
    rt.mcGetErrorString.argtypes = [I32]
    rt.mcGetErrorString.restype = ct.c_char_p
    mod, fn = PTR(), PTR()
    with torch.cuda.device(device):
        _check(rt, rt.mcModuleLoad(ct.byref(mod), os.fsencode(assemble(key))))
        _check(
            rt, rt.mcModuleGetFunction(ct.byref(fn), mod, metadata()["symbol"].encode())
        )
    return rt, mod, fn


def _check_layout(q, kv, indices, sink, lengths):
    n, nk = len(q), len(kv)
    if not (1 <= n <= 16384 and 1 <= nk <= 1048576):
        raise ValueError("row count outside supported range")
    if not q.is_cuda or "C600-U" not in torch.cuda.get_device_name(q.device):
        raise ValueError("expected a MACA C600-U device")
    tensors = q, kv, indices, sink, lengths
    shapes = (n, 64, 512), (nk, 1, 512), (n, 1, 640), (64,), (n,)
    types = torch.bfloat16, torch.bfloat16, torch.int32, torch.float32, torch.int32
    for x, shape, dtype in zip(tensors, shapes, types):
        if (
            x.device != q.device
            or x.shape != shape
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            raise ValueError(
                "unexpected device, tensor shape, dtype, alignment or layout"
            )


def _check_inputs(q, kv, indices, sink, lengths):
    _check_layout(q, kv, indices, sink, lengths)
    good = (lengths == 640).all() & (indices >= 0).all() & (indices < len(kv)).all()
    if not bool(good.item()):
        raise ValueError("this kernel requires exactly 640 valid indices in every row")


@lru_cache(None)
def maps(device):
    """Return source indices for packed Q and KV, in destination order."""
    x = torch.arange(32768, device=device)
    lane = (x // 8) % 64
    g = lane // 16
    qi = (
        (16 * (x // 8192) + lane % 16) * 512
        + (x // 512 % 2) * 256
        + (x // 1024 % 8) * 32
    )
    qi = qi + ((x // 4 % 2) ^ (g % 2)) * 16 + 4 * g + x % 4
    x = torch.arange(512, device=device)
    ki = x // 32 * 32 + ((x // 4 % 2) ^ (x // 8 % 2)) * 16 + (x // 8 % 4) * 4 + x % 4
    return qi, ki


def reference_pack(q, kv):
    a, b = maps(q.device)
    return q.flatten(1).index_select(1, a).view_as(q), kv.index_select(2, b)


class Bound:
    """Two launches, one reusable output tuple. Keep this object alive for graph replay."""

    def __init__(self, packed_q, packed_kv, indices, sink, lengths, primary):
        self.inputs = packed_q, packed_kv, indices, sink, lengths
        self.device = packed_q.device.index
        n = len(packed_q)
        group = 16 if n % 16 == 0 else 1
        replay = "standard" if primary in metadata().get("standard", []) else "replay"
        self.images = (primary, replay + str(group))
        self.grids = min(56, n), n // group
        self.launches = [_load(self.device, key) for key in self.images]
        self.out = (
            torch.empty_like(packed_q),
            torch.empty((n, 64), dtype=torch.float32, device=self.device),
            torch.empty((n, 64), dtype=torch.float32, device=self.device),
        )

    def __call__(self):
        q, kv, ix, sink, lengths = self.inputs
        out, mx, lse = self.out
        scale = 512**-0.5
        if torch.cuda.current_device() != self.device:
            raise RuntimeError(
                "make the input device current before calling this kernel"
            )
        stream = torch.cuda.current_stream().cuda_stream
        p = Params(
            len(q),
            len(kv),
            64,
            1,
            512,
            512,
            640,
            scale,
            scale * math.log2(math.e),
            0,
            q.data_ptr(),
            kv.data_ptr(),
            ix.data_ptr(),
            lengths.data_ptr(),
            sink.data_ptr(),
            None,
            *q.stride()[:2],
            *kv.stride()[:2],
            640,
            640,
            *out.stride()[:2],
            out.data_ptr(),
            mx.data_ptr(),
            lse.data_ptr(),
            stream,
        )
        size = ct.c_size_t(ct.sizeof(p))
        extra = (PTR * 5)(1, ct.addressof(p), 2, ct.addressof(size), None)
        for grid, (rt, _, fn) in zip(self.grids, self.launches):
            _check(
                rt,
                rt.mcModuleLaunchKernel(
                    fn, grid, 1, 1, 512, 1, 1, 131072, stream, None, extra
                ),
            )
        return self.out


def prepare(q, kv, indices, sink, lengths, *, packed=False, variant=None):
    """Validate once before capture. Standard-layout variants read the original Q and KV in place.
    For the other variants, Q and KV are copied into packed layouts unless packed=True.
    For packed=True the caller supplies the exact permutation returned by reference_pack.
    Never mutate validated indices or lengths after preparation. Use independent instances per stream.
    """
    _check_inputs(q, kv, indices, sink, lengths)
    key = metadata()["default"] if variant is None else variant
    if key not in metadata()["primary"]:
        raise ValueError("unknown primary kernel")
    if key in metadata().get("standard", []):
        if packed:
            raise ValueError("the selected kernel takes standard layout only")
    elif not packed:
        q, kv = reference_pack(q, kv)
    return Bound(q, kv, indices, sink, lengths, key)


if __name__ == "__main__":
    for key in metadata()["images"]:
        print(assemble(key, rebuild=True))
