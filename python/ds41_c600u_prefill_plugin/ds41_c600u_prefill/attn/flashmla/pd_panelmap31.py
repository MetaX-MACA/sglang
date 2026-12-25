"""P-only precomputed panel counts. Each subgroup covers at most sixteen rows.
Eight 32-bit masks live in the fixed-stride kernel's unused fields at 0x58.
This optional image reads the standard length pointer and never writes Q or KV.
"""

import ctypes as ct
import math, re
from .pd_rows31 import program as initial, Rows, g, STABLE, mla31, torch


def trips(role):
    codes = ["sshr_b32 s38, 4, s4", "sand_b32 s38, 31, s38", "sshr_b32 s39, 9, s4"]
    for i in range(3):
        codes += [f"scmp_eq_u32 {i}, s39", "snop 5", f"bra_smsks {role}Word{i}"]
    for i in (3, 2, 1, 0):
        codes += [f"{role}Word{i}:", f"ldu_b64 s58, s0, {0x58 + i * 8:#x}"]
        if i:
            codes += [f"bra {role}Wordready"]
    codes += [
        f"{role}Wordready:",
        "arrive slcnt(0)",
        "sshr_b32 s18, s38, s58",
        "sshr_b32 s59, s38, s59",
        "sand_b32 s18, 1, s18",
        "sand_b32 s59, 1, s59",
        "sadd_co_u32 s18, s59, s18",
    ]
    return codes


def program(c):
    a = initial(dict(c, tiles=20))
    assert not any(re.search(r"\bs(58|59)\b", t) for t in a)
    for role in ("QK", "PV"):
        j = a.index(role + "Lrow:")
        assert a[j + 1] == "smov_b32 s18, 2"
        a[j + 1 : j + 2] = trips(role)
        start = a.index(role + "LAsteady:")
        end = a.index("bra_smsks " + role + "LAsteady")
        assert start < end and a[start - 1] == "barrier"
        a.insert(end + 1, role + "Ltail:")
        a[start:start] = ["scmp_ne_u32 0, s18", "snop 5", "bra_smskz " + role + "Ltail"]
        end = a.index("bra_smsks " + role + "Lrow")
        p = a.index("mov_b32 r252, s4", start, end)
        assert a[p:end].count("mov_b32 r252, s4") == 1
        # Rebase before next_addr. r245's seven low bits identify the
        # physical index lane within a 32-key panel, preserved by +/-128.
        assert "add_u32 r253, 0x10e80, r245" in a[p : p + 16]
        assert "add_u32 r245, 0xfffff680, r245" in a[p : p + 24]
        a[p + 1 : p + 1] = [
            "and_b32 r245, 0x7f, r245",
            "shl_add_u32 r245, 11, r252, r245",
            "shl_add_u32 r245, 9, r252, r245",
            "add_u32 r245, 0x980, r245",
            "snop 5",
        ]
    return a


def assembly(c):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(program(c)))
    )


def encode(lengths):
    if not 1 <= len(lengths) <= 2048 or min(lengths) < 1 or max(lengths) > 640:
        raise ValueError("invalid sparse widths")
    masks = [0] * 8
    for off in range(0, len(lengths), 16):
        end = max(lengths[off : off + 16])
        i = 2 * (off // 512)
        mask = 1 << ((off // 16) % 32)
        if end > 256:
            masks[i] |= mask
        if end > 448:
            masks[i + 1] |= mask
    return [ct.c_int32(x).value for x in masks]


def widths(words, n):
    return [
        32
        * (
            8
            + 6
            * sum(((words[2 * (i // 512) + j] >> ((i // 16) % 32)) & 1) for j in (0, 1))
        )
        for i in range(n)
    ]


class Panel(Rows):
    def __init__(self, z, words, code):
        super().__init__(z, 20, code)
        if len(words) != 8 or any(ct.c_int32(w).value != w for w in words):
            raise ValueError("bad schedule")
        self.words = words

    def __call__(self):
        q, v, i, s, l = self.z
        o, m, h = self.out
        w = self.pitch
        scale = 512**-0.5
        if torch.cuda.current_device() != self.device:
            raise ValueError("device mismatch")
        stream = torch.cuda.current_stream().cuda_stream
        p = mla31.Params(
            len(q),
            len(v),
            64,
            1,
            512,
            512,
            w,
            scale,
            scale * math.log2(math.e),
            0,
            q.data_ptr(),
            v.data_ptr(),
            i.data_ptr(),
            l.data_ptr(),
            s.data_ptr(),
            l.data_ptr(),
            *self.words,
            o.data_ptr(),
            m.data_ptr(),
            h.data_ptr(),
            stream,
        )
        size = ct.c_size_t(ct.sizeof(p))
        extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(size), None)
        rt, mod, fn = self.code
        mla31._check(
            rt,
            rt.mcModuleLaunchKernel(
                fn, min(28, len(q)), 1, 1, 512, 1, 1, 131072, stream, None, extra
            ),
        )
        return self.out
