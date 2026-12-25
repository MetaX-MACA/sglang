"""CP8 sparse reader for up to 49,152 new tokens and 32 live SWA windows.

Queries use 64 KiB per row; the largest supported 6,144-row tensor fits
the existing offset ABI. KV offsets are bounded separately below.
"""

import math, torch
from functools import lru_cache
from . import p22_padded

HISTORY = 1 << 20
MAX_ROWS = 6144
MAX_K = HISTORY + (1 << 16)
assert MAX_K * 1024 - 1 < 1 << 31


def supported(q, v, idx, l, s, scale, dv, n):
    return (
        q.ndim == 3
        and tuple(q.shape[1:]) == (64, 512)
        and q.is_cuda
        and 0 < n <= len(q) <= MAX_ROWS
        and 0 < len(v) <= MAX_K
        and tuple(v.shape[1:]) == (1, 512)
        and idx.ndim == 3
        and idx.shape[0] == len(q)
        and idx.shape[1] == 1
        and idx.shape[2] in (128, 640)
        and (len(v) <= HISTORY or idx.shape[2] == 640)
        and l is not None
        and l.shape == (len(q),)
        and s is not None
        and s.shape == (64,)
        and dv == 512
        and math.isclose(scale, 512**-0.5, rel_tol=1e-7)
        and q.dtype == v.dtype == torch.bfloat16
        and idx.dtype == l.dtype == torch.int32
        and s.dtype == torch.float32
        and all(
            t.device == q.device and t.is_contiguous() and not t.data_ptr() % 16
            for t in (q, v, s, idx, l)
        )
        and torch.cuda.current_device() == q.device.index
        and not torch.cuda.is_current_stream_capturing()
        and "C600-U" in torch.cuda.get_device_name(q.device.index)
    )


class Plan(p22_padded.Plan):
    max_rows = MAX_ROWS

    @staticmethod
    def masked_image(device, pitch, kind, n):
        if n <= 2048:
            return p22_padded.code(device, pitch, kind)
        return wide_image(device, kind)

    def run(self, q, v, i, s, l, counter, flag, physical=0):
        # Q/V/sink are validated in kernels.supported before preparing.
        # Verify every shape and bound here too; this is an internal reader.
        n = self.n
        assert torch.cuda.current_device() == self.dev.index
        assert self.stream == torch.cuda.current_stream().cuda_stream and not self.inuse
        assert (
            q.shape == (n, 64, 512)
            and v.shape[1:] == (1, 512)
            and 0 < len(v) <= MAX_K
            and (len(v) <= HISTORY or self.pitch == 640)
            and s.shape == (64,)
        )
        assert (
            i.shape == (n, 1, self.pitch) and l.shape == (n,) and counter.shape == (1,)
        )
        assert (
            q.dtype == v.dtype == torch.bfloat16
            and s.dtype == torch.float32
            and i.dtype == l.dtype == counter.dtype == torch.int32
        )
        assert all(
            t.device == self.dev and t.is_contiguous() and not t.data_ptr() % 16
            for t in (q, v, i, s, l)
        )
        assert counter.device == self.dev
        assert l.untyped_storage().nbytes() >= 4 * (
            l.storage_offset() + (8192 if n > 2048 else 2048)
        )
        if self.matched:
            assert (
                flag is not None
                and flag.shape == (1,)
                and flag.device == self.dev
                and flag.dtype == l.dtype
            )
            assert l.data_ptr() + (self.offset + 2048) * 4 == flag.data_ptr()
            assert flag.untyped_storage().data_ptr() == l.untyped_storage().data_ptr()
            assert l.untyped_storage().nbytes() >= 4 * (
                l.storage_offset() + self.offset + 2049
            )
        else:
            assert flag is None
        self.inuse = True
        try:
            assert physical == 0 or self.n <= physical <= MAX_ROWS
            return self._issue(q, v, i, s, l, counter, flag, physical or n)
        finally:
            self.inuse = False


# Signature pairs are pinned to the generated 13-bit row readers. Keep the
# 11-bit images unchanged for existing callers with only 2048 padded lengths.
WIDE_IMAGES = {
    "b3c3d12": (
        4,
        "660d6acec91829aeff86ec87e3d40b8842b5e90c9a1dd32a55cacf6def628ba4",
        "144b11bc825fe4eb68bdaf4c7deac8852f1623d769689fc6834678813e1023da",
    ),
    "b4c0d8": (
        6,
        "4159fb60033543a8b8673c667c49eb2da2dfe62753c23902605b44698f4f225d",
        "e9ec4aac5deb9b564cb064700fde413314e397d5d25f516a7a9ece849302f669",
    ),
    "b6c5d8": (
        6,
        "c7a62f3b4a5d1c17306e597125df3f9c4fbd8190347ff6d7b1195bf0d94e61f0",
        "64b3f21175efc559747fca123e35642ddc937b6509782585e0c80d12accd3408",
    ),
    "window": (
        2,
        "0a163100a74a995545ae383759d879d46f24ff4b07e05da8948b673084080c01",
        "57894627ba0a4afa49c2fc9f929dffec2648fa9850d2f04e5ce4c0f445aed95b",
    ),
}


def widen(src):
    # QK and PV prefetch lengths independently. Widen only their element
    # offsets: r241 and other 11-bit masks select unrelated LDS addresses.
    lines = src.splitlines(keepends=True)
    count = 0
    for i, line in enumerate(lines):
        if not line.strip().startswith("ldg_b32 ") or ", s46, " not in line:
            continue
        reg = line.split(", ")[2]
        expected = f"and_b32 {reg}, 0x7ff, {reg}"
        if (
            reg not in ("r244", "r252")
            or i < 4
            or lines[i - 3].strip() != expected
            or lines[i - 2].strip() != f"shl_b32 {reg}, 2, {reg}"
            or lines[i - 4].strip() not in (f"mov_b32 {reg}, s4", f"mov_b32 {reg}, s38")
        ):
            raise RuntimeError("Unexpected sparse row-length reader")
        lines[i - 3] = lines[i - 3].replace("0x7ff", "0x1fff")
        count += 1
    if not count:
        raise RuntimeError("Missing sparse row-length reader")
    return "".join(lines), count


@lru_cache(None)
def wide_image(device, kind):
    from . import pd_kshape31, pd_livemix31
    from .pd_lane31 import validate

    if kind == "window":
        src = pd_livemix31.assembly(dict(tiles=4))
    else:
        src = pd_kshape31.assembly(pd_kshape31.IMAGES[kind][0])
    count, asm, elf = WIDE_IMAGES[kind]
    src, actual = widen(src)
    if count != actual:
        raise RuntimeError("Unexpected number of length readers")
    return validate(src, asm, elf, device)
