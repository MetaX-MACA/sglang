"""Reconstruct the checked C600-U main kernels. No GPU or model is required.

Start at schedules() and instructions() below. The functions that follow emit
a role-local instruction list, schedule the steady state and implement the
cross-row handoff. The final assembly is authoritative. The four numerical
replay kernels are standalone assembly sources in asm/.
"""

from pathlib import Path
import argparse
import hashlib
import json
import re

BASE = Path(__file__).resolve().parent


def schedules():
    packed = dict(lead=15, gap=7)
    direct = dict(co=2, mixg=2, panel=3, lead=10, gap=0, std=True)
    reduction = dict(norm=True, begin=4, mix=1, perm=27, ahead=0)
    return {
        "shared": dict(share=6, qr=1, g=16),
        "edge": mainopt,
        "overlap": packed,
        "direct": direct,
        "fused": {**packed, **reduction, "move": 32, "late": 0},
        "direct2": {
            **direct,
            **reduction,
            "move": 0,
            "late": 2,
            "lead": 11,
            "gap": 4,
            "where": 1,
            "split": 5,
        },
        "panel4": {**packed, "sf": 4, "panel": 4, "qr": 2, "tailpos": 42},
        "rotate": {**packed, "rot": (2, 2, 2), "vp": 32, "apart": 2},
        "direct3": {**direct, "rot": (3, 3, 2), "vp": 42, "apart": 2},
    }


def instructions(key, changes=None):
    cfg = {**schedules()[key], **(changes or {})}
    if key in ("shared", "edge"):
        o = params({**o31, **cfg})
        return regions(
            o,
            qstage_start if key == "shared" else qbeg,
            retend if key == "shared" else edgeend,
        )
    o = opts(cfg)
    code = ncode(o) if cfg.get("norm") else xcode(o)
    if cfg.get("rot"):
        code = stage8(code, dict(o, early=8))
    if cfg.get("std"):
        code = plainoutput(qbankinput(code, o))
    return code


def assembly(key, changes=None):
    head = (BASE / "envelope.s.in").read_text()
    assert head.count("@MAIN_BODY@") == 1
    return head.replace("@MAIN_BODY@", emit(instructions(key, changes)))


def check(out=None):
    doc = json.loads((BASE / "kernels.json").read_text())
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    for name in doc["primary"]:
        raw = assembly(name).encode()
        h = hashlib.sha256(raw).hexdigest()
        assert (
            h == doc["images"][name]["sha256"]
            and raw == (BASE / "asm" / (name + ".s")).read_bytes()
        ), (name, h)
        if out is not None:
            (out / (name + ".s")).write_bytes(raw)
        print(name, h)


e3 = {"pp": 4, "pq": 3, "delayed": True, "vs": 6}
mainopt = {
    "edge": True,
    "share": 7,
    "panel": 5,
    "q16": True,
    "cut": 2,
    "vs": 4,
    "g": 16,
    "flip": False,
    "group": 1,
    "vp": 40,
}
o31 = {
    "g": 16,
    "ke": 2,
    "pos": 48,
    "sf": 2,
    "group": 1,
    "r18": 2,
    "stagger": 1,
    "flip": False,
    "vp": 40,
}
p_regs = [228, 230, 232, 242, 252, 254, 224, 226]
rbase = {
    "g": 16,
    "flip": True,
    "early": 0,
    "group": 1,
    "rate": 2,
    "sf": 2,
    "cvt": True,
    "npf": 2,
    "pair": 0,
    "pos": 32,
    "mixstats": False,
    "sd": 16,
    "order": 2,
    "ke": 2,
    "ve": 0,
    "ring": 2,
    "vp": 32,
    "stagger": 0,
    "grid": 56,
}
rto = {"grp20": 8, "grp21": 1, "retime": True, "direct": False}
x22 = {
    "xke": False,
    "ext": 1,
    "tailpos": 32,
    "quarter": False,
    "hpos": 0,
    "lpos": 2,
    "stagger": 3,
}


# gbase31.py


def params(o, grid=56):
    return dict(
        dict(rbase, pos=48, stagger=1),
        **{k: v for k, v in (o or {}).items() if k != "grid"},
        grid=grid,
    )


# banks31.py


def opts(o, g=56):
    return params({**o31, **mainopt, **rto, **e3, **x22, **(o or {})}, g)


# layout31.py


def ldk(slot, j, d):
    return f"lds_b128 r{d}, r{232 + slot}, {j * 1024:#x}"


def ldv(slot, k, g, d):
    return f"lds_b64_trans_4x16 r{d}, r{235 + slot * 2 + g % 2}, {k * 16384 + g // 2 * 1024:#x}"


# swz31.py


def remap(k, opt):
    g = opt.get("g", 8)
    h = k % 3
    v = (k - 1) % 3
    kreg = 232 + h
    vreg = 235 + v * 2
    addr = [
        f"xor_b32 r254, 64, r{kreg}",
        f"xor_b32 r250, 64, r{vreg}",
        f"xor_b32 r251, 64, r{vreg + 1}",
    ]
    pairs = {}
    for j in range(8):
        off = j // 4 * 8192 + (j // 2 % 2) * (4096 if g == 8 else 128)
        pairs[ldk(h, j, 200 + j * 4)] = (
            f"lds_b128 r{200 + j * 4}, r{254 if j % 2 else kreg}, {off:#x}"
        )
        b = j % 4
        off = j // 4 * (g * 16 * 16)
        desc = (250 if b >= 2 else vreg) + b % 2
        for r in [64 + 16 * ((k + 1) % 2) + 2 * j, 200 + 16 * (j // 4) + 2 * b]:
            pairs[ldv(v, j // 4, b, r)] = f"lds_b64_trans_4x16 r{r}, r{desc}, {off:#x}"
    return addr, pairs


# ahead31.py


def avaddr(k, opt):
    return remap(k + 2, opt)[0][1:]


def back(n):
    return [f"arrive gvmcnt({n})", "arrive bsmcnt(0)", "barrier"]


# roles31.py


def choose(label, q, p, after=True):
    return (
        ["scmp_eq_u32 0, s32", "snop 5", "bra_smskz Lpv" + label]
        + q
        + ["bra Ldone" + label, "Lpv" + label + ":"]
        + p
        + ["Ldone" + label + ":"]
        + (["arrive 0", "barrier"] if after else [])
    )


# layout31.py


def idx(offset=0):
    return [f"ldg_b32 r{248 + j}, s44, r245, {offset + j * 64:#x}" for j in range(2)]


# fuse31.py


def next_addr(grid):
    return [
        "mov_b32 r252, s4",
        f"add_u32 r252, {grid}, r252",
        "cmp_gt_u32 s36, s5, r252",
        f"add_u32 r253, {grid * 2560 - 19 * 128:#x}, r245",
        f"add_u32 r252, {grid * 65536:#x}, r247",
        "add_u32 r245, 0xfffff680, r245",
        "snop 4",
        "csel_b32 r245, r253, r245, s36",
        "csel_b32 r247, r252, r247, s36",
        "snop 5",
    ] + idx()[:1]


# roles31.py


def rename(code, m):
    return [re.sub(r"\br(\d+)\b", lambda x: "r" + str(m(int(x[1]))), op) for op in code]


# layout31.py


def setmd(slot, j):
    return f"smov_b32 md, s{20 + slot * 4 + j}"


# swz31.py


def swfetch(k, opt):
    if k >= 19:
        return []
    a = ["shl_add_u32 r192, 10, r248, r246"]
    a += [f"add_u32 r{192 + j}, {j * 256:#x}, r192" for j in range(1, 4)]
    if 0 <= k < 18:
        a = ["add_u32 r245, 0x80, r245"] + a + idx()[:1]
    for j in range(4):
        a += [
            setmd((k + 1) % 3, j),
            "snop 0",
            f"ldg_b128 r0, s42, r{192 + j}, 0x0 ret0_en bsm",
        ]
    return a + ["smov_b32 md, s19"]


# prime31.py


def pgvm(k, opt):
    if k < 18:
        a = swfetch(k + 1, opt)
        if k == 17:
            a += next_addr(opt["grid"])
    elif k == 19:
        a = swfetch(-1, opt) + ["add_u32 r245, 0x80, r245", "snop 4"] + idx()[:1]
    elif k == 20:
        a = swfetch(0, opt)
    else:
        a = []
    return rename(a, lambda r: r + 32 if 192 <= r <= 195 else r)


# index31.py


def doubler(k, opt):
    gv = pgvm(k + 1, opt)
    if k % 2 == 0:
        gv = [s.replace("10, r248, r246", "10, r247, r246") for s in gv]
    if k == 16:
        # Recreate the Q row offset before moving to the next row. r249 is 2*rank.
        j = gv.index("mov_b32 r252, s4")
        gv[j:j] = [
            "and_b32 r247, 63, r255",
            "and_b32 r253, 2, r249",
            "shl_add_u32 r247, 9, r253, r247",
            "shl_b32 r247, 4, r247",
            "shl_add_u32 r247, 16, s4, r247",
        ]
    else:
        j = gv.index(idx()[0])
        dest = 248 if k % 2 else 247
        gv[j : j + 1] = [f"ldg_b32 r{dest}, s44, r245, 0x80"] if k < 15 else []
    return gv


# whot31.py


def ke(k, a, o):
    n = o.get("ke", 2)
    if not n:
        return a
    m = {}
    pos = o.get("pos", 32)
    for h in range(n):
        b = [188, 156, 184][h]
        for t in range(4):
            m[b + t] = [220, 236, 240][h] + t

    # r244 is dead in the QK role. Borrow it for the P address when we need 12 spare regs.
    def regmap(r):
        return m.get(r, r)

    v = []
    b = []
    for op in a:
        if op.startswith("lds_b128"):
            r = int(op.split()[1][1:-1])
            if r in m:
                v.append(rename([op], regmap)[0] if not k % 2 else op)
                continue
        if op.startswith("mma_") and k % 2:
            op = rename([op], regmap)[0]
        if n == 3 and op.startswith("sts_b64 r243"):
            op = op.replace("r243", "r244")
        b.append(op)
    assert len(v) == n
    ins = [j for j, op in enumerate(b) if op.startswith("mma_")]
    # The odd iterations read alternate registers and can start these loads equally early.
    for j in range(n - 1, -1, -1):
        b.insert(ins[pos + 3 * j], v[j])
    if n == 3:
        if k == 2:
            b = ["mov_b32 r244, r243"] + b
        if k == 15:
            b += ["mov_b32 r243, r244"]
    return b


# x31.py


def mma(d, a, b, c=None):
    return f"mma_f32_16x16x16bf16 r{d}, r{a}, r{b}, r{d if c is None else c}"


# prime31.py


def vregs(k, opt):
    if k >= 20:
        return []
    g = opt.get("g", 8)
    base = 128 + 32 * (k % 3)
    ret = []
    for j in range(16):
        b = j % 4
        addr = (250 if b >= 2 else 235 + 2 * (k % 3)) + b % 2
        off = (j // 8) * (16 * g * 16) + j // 4 % 2 * (4096 if g == 8 else 128)
        ret += [f"lds_b64_trans_4x16 r{base + 2 * j}, r{addr}, {off:#x}"]
    return ret


# ahead31.py


def pvdepth(k, opt, gv):
    v = vregs(k + 1, opt)
    if k == 1:
        return gv + v
    old = 128 + 32 * ((k - 2) % 3)
    ps = [228, 230, 232, 242, 252, 254, 224, 226]
    p = [
        f"lds_b64 r{ps[j]}, r244, {8192 + k % 2 * 4096 + j * 512:#x}" for j in range(8)
    ]
    cut = opt.get("early", 4) if k != 16 else 4
    a = ["mov_b32 r234, r255"] + p[:cut] + gv + p[cut:]
    if k == 2:
        a += ["shl_b64 r124, 0, 0", "shl_b64 r126, 0, 0"]
    step = opt.get("group", 1)
    for z in range(2):
        a.append(f"arrive bsmcnt({4 if z == 0 else (8 if v else 0)})")
        for base in range(0, 8, step):
            for h in range(4):
                for b in range(base, base + step):
                    d = 64 * (b // 4) + 16 * h + 4 * (b % 4)
                    a.append(
                        mma(
                            d,
                            old + 16 * z + 2 * b,
                            ps[z * 4 + h],
                            124 if k == 2 and z == 0 else d,
                        )
                    )
            if v:
                a += v[8 * z + base : 8 * z + base + step]
    return a + ["mov_b32 r255, r234"]


# whot31.py


def ve(k, a, o):
    n = o.get("ve", 0)
    if not n:
        return a
    assert 1 <= n <= 4
    # As soon as all four first-half P registers retire, prefetch the V tail into those.
    end = 128 + 32 * ((k - 2) % 3) + 32
    target = [228, 230, 232, 242]
    retain = []
    ops = []
    moves = []
    for v in a:
        if v.startswith("lds_b64_trans"):
            r = int(v.split()[1][1:-1])
            if end - 2 * n <= r < end:
                t = target[len(ops)]
                ops.append(v.replace(f"r{r},", f"r{t},"))
                moves += [f"mov_b32 r{r + j}, r{t + j}" for j in range(2)]
                continue
        retain.append(v)
    assert len(ops) == n
    idx = [j for j, v in enumerate(retain) if v.startswith("mma_")]
    retain[idx[32] : idx[32]] = ops
    return retain + ["arrive bsmcnt(0)"] + moves


# flow31.py


def weave(seq, gv, rate):
    if rate == 0:
        return gv + seq
    n = 0
    a = []
    for ins in seq:
        if ins.startswith("mma_"):
            if n % rate == 0 and gv:
                op = gv.pop(0)
                if op != "snop 0":
                    a.append(op)
            n += 1
        a.append(ins)
    assert not gv
    return a


# prime31.py


def kregs(k, opt):
    _, pairs = remap(k, opt)
    return rename(
        [pairs[ldk(k % 3, j, 200 + 4 * j)] for j in range(8)],
        lambda r: r - 72 if 200 <= r <= 231 else r,
    )


# whole31.py


def wk(k, o):
    v = kregs(k, o)
    hi = []
    for op in v:
        p, t = op.rsplit(", ", 1)
        hi += rename(
            [p + f", {int(t, 0) + 16384:#x}"],
            lambda r: r + 32 if 128 <= r <= 159 else r,
        )
    return v + hi


# line31.py


def addscore(k):
    src = 120 + 4 * ((k - 1) % 2)
    return [
        f"pk_fma_f32 r112, r{src}, s8, r112",
        f"pk_fma_f32 r114, r{src + 2}, s8, r114",
        "max_f32 r253, r253, r112",
        "max_f32 r253, r253, r113",
        "max_f32 r253, r253, r114",
        "max_f32 r253, r253, r115",
        "pk_fma_f32 r112, r112, s6, r196",
        "pk_fma_f32 r114, r114, s6, r196",
        "exp_f32 r116, r112",
        "exp_f32 r117, r113",
        "exp_f32 r118, r114",
        "exp_f32 r119, r115",
        "add_u32 r112, 0x8000, r116",
        "add_u32 r113, 0x8000, r117",
        "add_u32 r114, 0x8000, r118",
        "add_u32 r115, 0x8000, r119",
        "pk_fma_f32 r116, r116, s8, r118",
        "perm_b32 r112, r112, r113, s10",
        "perm_b32 r113, r114, r115, s10",
        "add_f32 r252, r252, r116",
        "add_f32 r252, r252, r117",
        "snop 2",
        f"sts_b64 r243, {8192 + (k - 1) % 2 * 4096:#x}, r112",
    ]


# roles31.py


def redsoft(k, j, opt):
    src = 168 + 8 * ((k - 1) % 2) + 4 * j
    m = {
        **{120 + 4 * ((k - 1) % 2) + i: src + i for i in range(4)},
        **{112 + i: 184 + 4 * j + i for i in range(4)},
        **{116 + i: 196 + 4 * j + i for i in range(4)},
        196: 204,
        252: 208 + 2 * j,
        253: 209 + 2 * j,
    }
    a = rename(addscore(k), lambda r: m.get(r, r))
    a[-1] = f"sts_b64 r243, {8192 + (k - 1) % 2 * 4096 + j * 1024:#x}, r{184 + 4 * j}"
    return a


# whole31.py


def wsoft(k, o):
    if k == 0:
        return []
    w = []
    for j in range(2):
        src = 216 + 4 * j if o.get("local") else 192 + 8 * ((k - 1) % 2) + 4 * j
        dst = 212 + 16 * j if o.get("local") else 212 + 4 * j
        if k == 19 and not o.get("local"):
            dst = 212 + 12 * j
        reg = {
            **{184 + 4 * j + i: src + i for i in range(4)},
            **{196 + 4 * j + i: dst + i for i in range(4)},
            204: 228,
        }
        a = rename(redsoft(k, j, o)[2:], lambda r: reg.get(r, r))
        # Keep a valid zero pair during the bias and exponent calculation.
        if o.get("local"):
            a = rename(a, lambda r: r - 2 if False else r)
            a = a + (
                ["shl_b64 r228, 0, 0", "shl_b64 r230, 0, 0"]
                if j
                else ["snop 0", "snop 0"]
            )
        w.append(a)
    return [v for u in zip(*w) for v in u]


def wq(k, o, read=True):
    soft = wsoft(k, o)
    if k == 20:
        return soft
    loads = wk(k + 1, o) if k < 19 and read else []
    modes = o.get("local", False)
    a = []
    n = 0
    for j in range(8):
        for u in range(4):
            if modes:
                d = u % 2
                b = u // 2
            else:
                d = u // 2
                b = u % 2
            for h in range(2):
                acc = 192 + 4 * h + 8 * (d if modes else k % 2)
                q = 64 * h + j * 8 + d * 4 + b * 2
                v = 128 + j * 4 + d * 32 + 2 * b
                a += [mma(acc, v, q, 228 if j + b == 0 and (not d or modes) else acc)]
                start = o.get("sf", 8)
                if n >= start and soft:
                    a.append(soft.pop(0))
                n += 1
            if loads and b == 1:
                a += [loads[8 * d + j]]
    a += soft
    if modes:
        a += ["snop 5"] + [
            f"pk_fma_f32 r{216 + j}, r{192 + j}, s8, r{200 + j}" for j in range(0, 8, 2)
        ]
    return a


# primeb31.py


def bpv(k, opt):
    v = vregs(k, opt)
    if k < 2:
        return v
    old = 128 + 32 * ((k - 2) % 3)
    ps = [224, 226, 228, 230, 232, 242, 252, 254]
    p = [
        f"lds_b64 r{ps[j]}, r244, {8192 + k % 2 * 4096 + j * 512:#x}" for j in range(8)
    ]
    a = ["mov_b32 r234, r255"] + p
    pre = opt.get("pre", 2)
    a += v[:pre]
    issued = min(len(v), pre)
    for j in range(8):
        a += [f"arrive bsmcnt({min(15, 7 - j + issued)})"]
        for b in range(8):
            a.append(
                mma(
                    64 * (b // 4) + 16 * (j % 4) + 4 * (b % 4),
                    old + (j // 4) * 16 + 2 * b,
                    ps[j],
                )
            )
            if b % 4 == 0 and issued < len(v):
                a.append(v[issued])
                issued += 1
    return a + ["mov_b32 r255, r234"]


# roles31.py


def qload():
    ret = [
        f"add_u32 r{200 + j}, {(j // 4) * 32768 + j % 4 * 4096:#x}, r247"
        for j in range(8)
    ]
    ret += [
        f"ldg_b128 r{j * 4}, s40, r{200 + j // 4}, {j % 4 * 1024:#x}" for j in range(32)
    ]
    return ret


# over31.py


def pload():
    return rename(qload(), lambda r: r + 16 if 200 <= r <= 207 else r)


# whole31.py


def wstep(k, o):
    if k == 19:
        addr, _ = remap(20, o)
        a = addr + pgvm(19, o)
        mm = wq(19, o)
        if o.get("local"):
            q = mm + rename(pload(), lambda r: r - 24 if 216 <= r <= 223 else r)
        else:
            q = pload()[:8]
            n = 0
            for op in mm:
                q.append(op)
                if op.startswith("mma_"):
                    n += 1
                    if n % 8 == 0:
                        j = (n // 8 - 1) * 2
                        q += [pload()[8 + r] for r in (j, j + 1, j + 16, j + 17)]
        q += ["arrive gvmcnt(32)", "arrive bsmcnt(0)"]
        return a + choose("Ox", q, bpv(19, o) + ["arrive 0"], False) + ["barrier"]
    gv = doubler(k, o) if k <= 16 else []
    q = wq(k, o)
    q = weave(q, list(gv), o.get("rate", 1)) if k < 16 else gv + q
    p = pvdepth(k, o, gv)
    addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
    return (
        addr
        + choose("D" + str(k), q, p, False)
        + back(o.get("iwait", 5) if k < 15 else 4 if k == 15 else 0)
    )


# whot31.py


def whotstep(k, o):
    if k < 2 or k > 15:
        return wstep(k, o)
    gv = doubler(k, o)
    q = weave(ke(k, wq(k, o), o), list(gv), o.get("rate", 1))
    p = ve(k, pvdepth(k, o, gv), o)
    addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
    return (
        addr
        + choose("D" + str(k), q, p, False)
        + back(o.get("iwait", 5) if k < 15 else 4)
    )


# flush31.py


def once(a):
    # r241 is score exchange only on QK. Preserve exp(sink) on the PV side for all rows.
    pos = a.index("Lrow:")
    b = [
        "and_b32 r241, 63, r255",
        "shl_b32 r241, 2, r241",
        "snop 5",
        "ldg_b32 r241, s48, r241, 0x0",
        "arrive gvmcnt(0)",
        "mul_f32 r241, 0x3fb8aa3b, r241",
        "exp_f32 r241, r241",
        "snop 5",
    ]
    return a[:pos] + choose("Sink", [], b, False) + a[pos:]


# roles31.py


def doq(k, opt):
    a = []
    if k > 0 and k <= 20:
        a += [
            f"lds_b128 r{184 + 4 * j}, r242, {8192 * ((k - 1) % 2) + 4096 * j:#x}"
            for j in range(2)
        ]
    if k > 19:
        return a + (
            ["arrive bsmcnt(0)"] + redsoft(k, 0, opt) + redsoft(k, 1, opt)
            if k == 20
            else []
        )
    _, pairs = remap(k, opt)
    ds = [160, 164, 168 + 8 * (k % 2), 172 + 8 * (k % 2)]
    loads = rename(
        [pairs[ldk(k % 3, j, 200 + j * 4)] for j in range(8)],
        lambda r: r - 72 if 200 <= r <= 231 else r,
    )
    soft = (
        []
        if not k
        else [op for p in zip(redsoft(k, 0, opt), redsoft(k, 1, opt)) for op in p]
    )
    a += loads
    if k:
        a += ["arrive bsmcnt(8)"]
    for j in range(8):
        a.append(f"arrive bsmcnt({7 - j})")
        for b in range(2):
            for h, d in enumerate(ds):
                q = 8 * j + 64 * (h % 2) + 4 * (h < 2) + b * 2
                a.append(mma(d, 128 + 4 * j + 2 * b, q, d if j + b else 204))
                if soft:
                    a.append(soft.pop(0))
    assert not soft
    return a + [
        "snop 3",
        f"sts_b128 r241, {8192 * (k % 2):#x}, r160",
        f"sts_b128 r241, {8192 * (k % 2) + 4096:#x}, r164",
    ]


# prime31.py


def aq(k, opt):
    if k >= 20:
        return doq(k, opt)
    loads = kregs(k + 1, opt) if k < 19 else []
    keep = 168 + 8 * (k % 2)
    a = []
    if k:
        a = [
            f"lds_b128 r{184 + 4 * j}, r242, {8192 * ((k - 1) % 2) + 4096 * j:#x}"
            for j in range(2)
        ]
    soft = (
        []
        if not k
        else [v for p in zip(redsoft(k, 0, opt), redsoft(k, 1, opt)) for v in p]
    )
    start = opt.get("sf", 12)
    stride = opt.get("stride", 1)
    n = 0
    for j in range(8):
        for b in range(2):
            for h, d in enumerate([160, 164, keep, keep + 4]):
                q = 8 * j + 64 * (h % 2) + 4 * (h < 2) + b * 2
                a.append(mma(d, 128 + 4 * j + 2 * b, q, d if j + b else 204))
                if k and n == start:
                    a += [f"arrive bsmcnt({n // 8 if j < 7 or loads else 0})"]
                if n >= start and soft and (n - start) % stride == 0:
                    a.append(soft.pop(0))
                n += 1
        if loads:
            a.append(loads[j])
    return (
        a
        + soft
        + [
            "snop 3",
            f"sts_b128 r241, {8192 * (k % 2):#x}, r160",
            f"sts_b128 r241, {8192 * (k % 2) + 4096:#x}, r164",
        ]
    )


# primeb31.py


def bstep(k, opt):
    q = aq(k, opt)
    p = bpv(k, opt)
    if k == 20:
        q = rename(qload(), lambda r: r - 72 if 200 <= r <= 207 else r) + q
    addr, _ = remap(k + 1, opt)
    return (
        addr
        + pgvm(k, opt)
        + choose("R" + str(k), q, p, False)
        + (["arrive bsmcnt(0)", "barrier"] if k >= 20 else ["arrive 0", "barrier"])
    )


# over31.py


def last19(opt):
    addr, _ = remap(20, opt)
    if opt.get("count", 32) == 0:
        return bstep(19, opt)
    n = opt.get("count", 32)
    assert n in (8, 16, 24, 32)
    a = addr + pgvm(19, opt)
    ins = aq(19, opt)
    q = pload()[:8]
    use = 0
    for op in ins:
        q.append(op)
        if op.startswith("mma_"):
            use += 1
            if use % 8 == 0:
                j = use // 8 - 1
                for r in [j * 2, j * 2 + 1, 16 + j * 2, 17 + j * 2]:
                    if r < n:
                        q.append(pload()[8 + r])
    assert use == 64
    q += [f"arrive gvmcnt({n})", "arrive bsmcnt(0)"]
    return a + choose("Ox", q, bpv(19, opt) + ["arrive 0"], False) + ["barrier"]


# ahead31.py


def aheadstep(k, opt):
    if k == 19:
        return last19(opt)
    gv = pgvm(k + 1, opt) if k <= 16 else []
    q = aq(k, opt)
    if k < 16:
        q = weave(q, list(gv), opt.get("rate", 1))
    else:
        q = gv + q
    p = pvdepth(k, opt, gv)
    addr = remap(k + 1, opt)[0][:1] + avaddr(k, opt)
    ctrl = choose("D" + str(k), q, p, False)
    post = back(opt.get("wait", 4) if k < 16 else 0)
    return ctrl[:1] + addr + ["snop 3"] + ctrl[2:] + post


# index31.py


def istep(k, opt):
    if k >= 17:
        return aheadstep(k, opt)
    gv = doubler(k, opt)
    q = aq(k, opt)
    if k < 16:
        q = weave(q, list(gv), opt.get("rate", 1))
    else:
        q = gv + q
    p = pvdepth(k, opt, gv)
    addr = remap(k + 1, opt)[0][:1] + avaddr(k, opt)
    ctrl = choose("D" + str(k), q, p, False)
    post = back(opt.get("iwait", 5) if k < 15 else 4 if k == 15 else 0)
    return ctrl[:1] + addr + ["snop 3"] + ctrl[2:] + post


# roles31.py


def qinit():
    return [
        "shl_b64 r204, 0, 0",
        "shl_b64 r206, 0, 0",
        "mov_b32 r208, 0",
        "mov_b32 r209, 0xff800000",
        "mov_b32 r210, 0",
        "mov_b32 r211, 0xff800000",
    ]


# swz31.py


def bitmix(d, t, s=8):
    # s=8 stores slot t at [key, (v ^ swizzle(key))].
    return [
        f"and_b32 r16, 1, r{t}",
        f"and_b32 r17, 4, r{t}",
        f"and_b32 r18, 2, r{t}",
        "shr_b32 r17, 1, r17",
        "shl_add_u32 r18, 1, r18, r16",
        "or_b32 r18, r17, r18",
        f"xor_b32 r{d}, r{d}, r18",
    ]


# layout31.py


def base_regs():
    # r255 = tid. r232:234=K, r235:240=V (two bases per slot),
    # r241:242 partial exchange, r243:244 probability publish/read.
    # r245=row index base r246=KV channel r247=local Q base.
    return [
        "and_b32 r255, 0x3ff, r0",
        "ldu_b64 s2, s0, 0x78",
        "ldu_b32 s5, s0, 0x0",
        "ldu_b32 s6, s0, 0x20",
        "ldu_b256 s40, s0, 0x28",
        "ldu_b64 s48, s0, 0x48",
        "ldu_b64 s50, s0, 0x80",
        "ldu_b64 s52, s0, 0x88",
        "shl_b32 r20, 4, r255",
        "and_b32 r21, 63, r255",
        "shr_b32 r22, 6, r255",
        "rfl_b32 s20, r20",
        "smov_b32 s19, md",
        "and_b32 r23, 0xf, r21",
        "shr_b32 r24, 4, r21",
        "and_b32 r1, 3, r22",
        "shl_add_u32 r2, 10, r1, r21",
        "shl_b32 r247, 4, r2",
        # f=8*(w&1)+j; slot=32768*slot + 16384*(w>>2)
        "and_b32 r1, 1, r22",
        "and_b32 r2, 4, r22",
        "shl_b32 r1, 13, r1",
        "shl_add_u32 r1, 12, r2, r1",
        "and_b32 r2, 8, r23",
        "shl_add_u32 r1, 6, r2, r1",
        "shl_add_u32 r1, 7, r24, r1",
        "and_b32 r2, 2, r24",
        "shl_b32 r2, 1, r2",
        "xor_b32 r2, r23, r2",
        "and_b32 r2, 7, r2",
        "shl_add_u32 r232, 4, r2, r1",
        "add_u32 r233, 0x8000, r232",
        "add_u32 r234, 0x10000, r232",
        # request t=4*(lane>>4)+((lane&15)>>2), v=lane&3, packed_b=b^(v&1)
        "and_b32 r3, 3, r21",
        "shr_b32 r4, 2, r21",
        "and_b32 r5, 8, r4",
        "shl_b32 r5, 6, r5",
        "shl_add_u32 r5, 7, r3, r5",
        "shl_add_u32 r5, 11, r22, r5",
        "and_b32 r1, 2, r3",
        "shl_b32 r1, 1, r1",
        "xor_b32 r1, r4, r1",
        "and_b32 r1, 7, r1",
        "shl_add_u32 r5, 4, r1, r5",
        "and_b32 r1, 1, r3",
        "shl_add_u32 r235, 3, r1, r5",
        "xor_b32 r236, 8, r235",
        "add_u32 r237, 0x8000, r235",
        "add_u32 r238, 0x8000, r236",
        "add_u32 r239, 0x10000, r235",
        "add_u32 r240, 0x10000, r236",
        # Each partner retains one partial and writes the other. Probability layout [key16,head16,lane].
        "add_u32 r241, 0x18000, r20",
        "xor_b32 r242, 0x400, r241",
        "shr_b32 r1, 1, r20",
        "add_u32 r243, 0x1a000, r1",
        "shl_b32 r1, 3, r21",
        "add_u32 r244, 0x1a000, r1",
        # Single indirection per wave, offset k=(l>>5)*8 + ((l&7)^((v&2)<<1))
        "and_b32 r1, 0x30, r21",
        "shr_b32 r1, 2, r1",
        "and_b32 r2, 7, r21",
        "xor_b32 r1, r1, r2",
        "shl_b32 r245, 2, r1",
        "and_b32 r2, 0x18, r21",
        "shl_b32 r2, 1, r2",
        "shl_add_u32 r246, 6, r22, r2",
        "arrive slcnt(0)",
        "smov_b32 s7, s6",
        "smov_b32 s8, 0x3f800000",
        "smov_b32 s9, 0x3f800000",
        "smov_b32 s10, 0x03020706",
        "smov_b32 s12, 0",
        "smov_b32 s13, 0",
    ] + [f"sadd_co_u32 s{20 + j}, {8192 * j:#x}, s20" for j in range(1, 12)]


# pipe31.py


def header():
    return base_regs() + [
        "mov_b32 r1, s4",
        "mul_u32 r1, 0xa00, r1",
        "add_u32 r245, r1, r245",
        "shl_b32 r2, 16, s4",
        "add_u32 r247, r2, r247",
        "snop 5",
        "Lrow:",
    ]


# swz31.py


def swheader(opt):
    g = opt.get("g", 8)
    assert g in [8, 16]
    sh = g.bit_length() - 1
    a = header()
    code = a[: a.index("shl_b32 r247, 4, r2") + 1]
    code += [
        "and_b32 r1, 4, r22",
        "shl_add_u32 r2, 2, r1, r23",
        "and_b32 r1, 1, r22",
        "shl_b32 r1, 14, r1",
        f"shl_add_u32 r1, {sh + 4}, r2, r1",
        "mov_b32 r3, r24",
    ]
    code += bitmix(3, 2) + [
        "shl_add_u32 r232, 4, r3, r1",
        "add_u32 r233, 0x8000, r232",
        "add_u32 r234, 0x10000, r232",
    ]
    code += ["shr_b32 r2, 2, r21", "and_b32 r3, 3, r21"]
    if g == 8:
        code += ["shl_b32 r1, 12, r22"]
    else:
        code += [
            "shr_b32 r1, 1, r22",
            "and_b32 r4, 1, r22",
            "shl_b32 r1, 13, r1",
            "shl_add_u32 r1, 7, r4, r1",
        ]
    code += [
        f"shl_add_u32 r1, {sh + 4}, r2, r1",
        "and_b32 r4, 1, r3",
        "shl_add_u32 r1, 3, r4, r1",
    ]
    code += bitmix(3, 2) + ["shl_add_u32 r235, 4, r3, r1"]
    code += a[a.index("xor_b32 r236, 8, r235") : a.index("and_b32 r1, 0x30, r21")]
    code += [
        f"shr_b32 r2, {sh}, r255",
        "and_b32 r2, 31, r2",
        f"and_b32 r3, {g - 1}, r255",
        "shl_b32 r245, 2, r2",
    ]
    if g == 8:
        code += ["and_b32 r1, 0x100, r255", "shr_b32 r1, 5, r1", "or_b32 r3, r1, r3"]
    code += bitmix(3, 2) + ["shl_b32 r246, 4, r3"]
    code += a[a.index("arrive slcnt(0)") :]
    return code


# roles31.py


def roleheader(opt):
    a = swheader(opt)
    b = opt.get("bit", 2)
    mask = 1 << b
    j = a.index("shr_b32 r22, 6, r255") + 1
    # r249 = twice the rank in a 4-wave role. Virtual wave 0,1,4,5 for QK and 0,2,4,6 for PV.
    a[j:j] = [
        f"and_b32 r10, {mask}, r22",
        f"and_b32 r11, {mask - 1}, r22",
        f"and_b32 r12, {7 - (mask * 2 - 1)}, r22",
        "shr_b32 r12, 1, r12",
        "or_b32 r13, r11, r12",
        "rfl_b32 s32, r10",
        "cmp_eq_u32 s34, 0, r10",
        "shl_b32 r249, 1, r13",
        "and_b32 r14, 2, r13",
        "and_b32 r15, 1, r13",
        "shl_add_u32 r14, 1, r14, r15",
        "snop 4",
        "csel_b32 r22, r14, r249, s34",
    ]
    i = a.index("add_u32 r241, 0x18000, r20")
    a[i : i + 5] = [
        "shl_add_u32 r8, 6, r13, r21",
        "shl_b32 r8, 4, r8",
        "add_u32 r241, 0x18000, r8",
        "xor_b32 r242, 0x400, r241",
        "shl_add_u32 r8, 6, r22, r21",
        "shl_b32 r8, 3, r8",
        "add_u32 r243, 0x1a000, r8",
        "shl_b32 r1, 3, r21",
        "add_u32 r244, 0x1a000, r1",
    ]
    return a


def zeros():
    return [f"shl_b64 r{j}, 0, 0" for j in range(0, 128, 2)]


# prime31.py


def pinit(opt):
    return (
        roleheader(opt)[:-1]
        + idx()[:1]
        + ["arrive gvmcnt(0)"]
        + swfetch(-1, opt)
        + ["add_u32 r245, 0x80, r245", "snop 4"]
        + idx()[:1]
        + ["arrive 0"]
        + swfetch(0, opt)
        + choose("Init", qload() + qinit(), zeros())
        + ["xor_b32 r254, 64, r232", "snop 5"]
        + choose("Ldk", kregs(0, opt), [], False)
        + ["arrive bsmcnt(0)", "barrier"]
    )


# ahead31.py


def warm(opt, label):
    return (
        avaddr(0, opt)
        + pgvm(1, opt)
        + choose(label, [], vregs(1, opt), False)
        + back(opt.get("wait", 4))
    )


# index31.py


def final_steady(opt, fn=istep):
    # t=3..8 and t=9..14 share code. t=15 must not issue a load of index block 20.
    a = (
        pinit(opt)
        + bstep(0, opt)
        + warm(opt, "Warm")
        + ["Lrow:", "smov_b32 s18, 2"]
        + fn(1, opt)
        + fn(2, opt)
        + ["LAsteady:"]
    )
    for j in range(3, 9):
        a += fn(j, opt)
    a += [
        "sadd_co_i32 s18, -1, s18",
        "scmp_ne_u32 0, s18",
        "snop 5",
        "bra_smsks LAsteady",
    ]
    for j in range(15, 20):
        a += fn(j, opt)
    return a


def preload(code):
    off = idx()[0]
    label = "LpvC24:" if "LpvC24:" in code else "LpvWarm:"
    j = code.index(label)
    start = max(i for i, op in enumerate(code[:j]) if op == "scmp_eq_u32 0, s32")
    assert code[start - 1] == "smov_b32 md, s19"
    code.insert(start, "ldg_b32 r247, s44, r245, 0x80")
    return code


# whole31.py


def swapone(a, b, c):
    j = a.index(b[0])
    while a[j : j + len(b)] != b:
        j = a.index(b[0], j + 1)
    a[j : j + len(b)] = c


def winit():
    return rename(qinit(), lambda r: r + 24 if 204 <= r <= 207 else r)


def wcode(o):
    a = pinit(o)
    a[a.index("shl_b32 r1, 14, r1")] = "mov_b32 r1, 0"
    swapone(a, kregs(0, o), wk(0, o))
    swapone(a, qinit(), winit())
    a += (
        remap(1, o)[0]
        + pgvm(0, o)
        + choose("R0", wq(0, o), bpv(0, o), False)
        + ["arrive 0", "barrier"]
    )
    b = final_steady(o, wstep)
    return preload(a + b[b.index("LdoneR0:") + 3 :])


# wdual31.py


def wstart(o):
    a = once(wcode(o))
    j = a.index("Lrow:")
    t = wstep(1, o)
    assert a[j + 2 : j + 2 + len(t)] == t
    return a[:j] + t + a[j : j + 2] + a[j + 2 + len(t) :]


# whot31.py


def altprogram(o, step=whotstep):
    a = wstart(o)
    b = a[: a.index("Lrow:") + 2]
    b += step(2, o) + ["LAsteady:"]
    for j in range(3, 9):
        b += step(j, o)
    b += [
        "sadd_co_i32 s18, -1, s18",
        "scmp_ne_u32 0, s18",
        "snop 5",
        "bra_smsks LAsteady",
    ]
    for j in range(15, 20):
        b += step(j, o)
    return b


# split31.py


def isolate(seq, pv, opt):
    res = []
    role = None
    targets = []
    for op in seq:
        if op == "scmp_eq_u32 0, s32":
            assert role is None
            continue
        if op.startswith("bra_smskz Lpv"):
            assert role is None
            role = False
            targets.append(op.split("Lpv")[1])
            if res[-1].startswith("snop ") and opt.get("trim", True):
                res.pop()
            continue
        if op.startswith("bra Ldone"):
            continue
        if op.startswith("Lpv") and op.endswith(":"):
            assert op == "Lpv" + targets[-1] + ":" and role == False
            role = True
            continue
        if op.startswith("Ldone") and op.endswith(":"):
            assert op == "Ldone" + targets[-1] + ":" and role == True
            role = None
            continue
        if role is not None and role != pv:
            continue
        if opt.get("trim", True):
            if pv and op.startswith("xor_b32 r254, 64, r23"):
                continue
            if not pv and (
                op.startswith("xor_b32 r250, 64, r23")
                or op.startswith("xor_b32 r251, 64, r23")
                or op.startswith("xor_b32 r251, 64, r240")
            ):
                continue
        res.append(op)
    assert role is None
    labs = [s[:-1] for s in res if s.endswith(":")]
    pattern = r"\b(" + "|".join(labs) + r")\b"
    name = "PV" if pv else "QK"
    return [re.sub(pattern, lambda m: name + m[1], s) for s in res]


# edge31.py


def scatter(seq, gs, stride, at=0):
    pending = gs[:]
    if stride == 0:
        return pending + seq
    out = []
    for i, v in enumerate(seq):
        if i >= at and (i - at) % stride == 0 and pending:
            inst = pending.pop(0)
            if inst != "snop 0":
                out.append(inst)
        out.append(v)
    assert not pending
    return out


# earlynorm31.py


def normearly(a, o):
    j = a.index("PVLrest:")
    end = a.index("bra_smsks PVLrow")
    b0, b1, b2, b3 = [i for i, v in enumerate(a[:end]) if v == "barrier"][-4:]
    c20, c21 = a[b0 + 1 : b1], a[b1 + 1 : b2]
    # The r192..223 panel is dead at PV18. Prepare the addresses here.
    if o.get("addr", True):
        p = c21.index("and_b32 r200, 63, r234")
        q = c21.index("lds_b64 r208, r203, 0x0")
        r = c21.index("add_u32 r192, 64, r207")
        s = c21.index("arrive bsmcnt(8)")
        ops = [t for t in c21[p:q] + c21[r:s] if not t.startswith("snop ")]
        assert len(ops) == 12, ops
        c21 = c21[:p] + c21[q:r] + c21[s:]
        j = c20.index("arrive bsmcnt(4)")
        c20 = c20[:j] + scatter(c20[j:], ops, 4)
    if o.get("mix", 2):
        j = c21.index("arrive bsmcnt(15)")
        k = c21.index("cmp_eq_u32 s54, 0, r249")
        # Keep the log latency and sink arithmetics unchanged, interleave reductions only.
        work = c21[j + 1 : k]
        if not o.get("log", True):
            work = work[:14]
        c21 = c21[:j] + c21[j + 1 + len(work) :]
        a0 = [ix for ix, op in enumerate(c21) if op.startswith("mma_")][
            o.get("begin", 12)
        ]
        assert c21.index("arrive bsmcnt(8)") < a0
        q = sum(t.startswith("lds_b64_trans") for t in c21[:a0])
        assert 0 <= q <= 15
        # Issue after mma. Avoid crossing the 2 BSM moves of the 4th gather.
        count = 0
        tail = []
        for ins in c21[a0:]:
            tail.append(ins)
            if ins.startswith("mma_"):
                if count % o["mix"] == 0 and work:
                    tail.append(work.pop(0))
                count += 1
        assert not work
        c21 = c21[:a0] + [f"arrive bsmcnt({q})"] + tail
    return a[: b0 + 1] + c20 + ["barrier"] + c21 + a[b2:]


# q7stage31.py


def allocation(o):
    n = o.get("share", 6)
    return [(o.get("panel", 2) + j) % 8 for j in range(n)]


def queue(k, pv, o):
    blocks = allocation(o)
    panels = blocks[:4] if k == 17 else blocks[4:]
    if not panels:
        return []
    # rank%2 selects the group already encoded in r247. rank//2 selects the channel half.
    a = ["and_b32 r224, 4, r249", "shl_add_u32 r224, 8, r224, r247"]
    a += [
        f"add_u32 r{224 + j}, {2048 * i + (32768 if pv else 0):#x}, r224"
        for j, i in reversed(list(enumerate(panels)))
        if j or i or pv
    ]
    a += [o.get("qn", "snop 4")]
    for j, i in enumerate(panels):
        dst = 28 + j if k == 17 else 14 + j
        a += [
            f"smov_b32 md, s{dst}",
            "snop 0",
            f"ldg_b128 r0, s40, r{224 + j}, 0x0 ret0_en bsm",
        ]
    return a + ["smov_b32 md, s19"]


# ring31.py


def slot_tail(k, n):
    return [128 + 32 * ((k - 2) % 3) + 32 - 2 * n + 2 * j for j in range(n)]


def vring(k, o, gv):
    n = o.get("ring", 2)
    assert n in [1, 2]
    # P now shares the last V registers in each slot. Each exchange is undone three steps later.
    pool = p_regs[:]
    slot = [slot_tail(w, n) for w in (3, 4, 5)]
    for w in range(3, k):
        b = (w - 3) % 3
        pool[b * n : b * n + n], slot[b] = slot[b], pool[b * n : b * n + n]
    b = (k - 3) % 3
    ps = pool[b * n : b * n + n] + pool[: b * n] + pool[b * n + n :]
    v = slot[b]
    # Last V enters the same physical registers as the first n P operands.
    tail = slot_tail(k, n)
    out = []
    pf = []
    for ins in pvdepth(k, o, gv)[1:-1]:
        if ins.startswith("lds_b64 "):
            r = int(ins.split()[1][1:-1])
            ins = ins.replace(f"r{r},", f"r{ps[p_regs.index(r)]},")
        if ins.startswith("mma_"):
            r1, r2 = [int(v.strip()[1:]) for v in ins.split(",")[1:3]]
            ins = (
                ins.split(",")[0]
                + f", r{v[tail.index(r1)] if r1 in tail else r1}, r{ps[p_regs.index(r2)]},"
                + ins.split(",")[-1]
            )
        if ins.startswith("lds_b64_trans"):
            r = int(ins.split()[1][1:-1])
            if r in tail:
                pf += [ins.replace(f"r{r},", f"r{ps[tail.index(r)]},")]
                continue
        out.append(ins)
    j = [i for i, v in enumerate(out) if v.startswith("mma_")][o.get("vp", 32)]
    assert len(pf) == n
    out[j:j] = pf
    if k == 3:
        out = ["mov_b32 r234, r255"] + out
    if k == 8:
        out += ["mov_b32 r255, r234"]
    return out


def rstep(k, o):
    if not 3 <= k <= 8:
        return whotstep(k, o)
    gv = doubler(k, o)
    q = weave(ke(k, wq(k, o), o), list(gv), o.get("rate", 1))
    p = vring(k, o, gv)
    addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
    return addr + choose("D" + str(k), q, p, False) + back(o.get("iwait", 5))


# pullkv31.py


def pullstep(k, o):
    if k == 16:
        a = wstep(k, o)
        assert a[-3:] == back(0)
        return a[:-3] + back(o.get("f16", 5))
    if k == 18:
        # r245 and r248 address index0 of next row. pgvm(1) targets slot0 and prefetches index1.
        gv = pgvm(1, o)
        q = weave(wq(k, o), gv[:], o.get("r18", 1))
        p = pvdepth(k, o, gv)
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        return addr + choose("D" + str(k), q, p, False) + back(o.get("f18", 4))
    if k == 19:
        a = wstep(k, o)
        swapone(a, pgvm(19, o), pgvm(20, o))
        swapone(a, bpv(19, o), pvdepth(19, o, []))
        return a
    return rstep(k, o)


# retire31.py


def tailstep(k, o):
    if k == 16:
        g = doubler(16, o)
        if o.get("weave16", True):
            a = remap(17, o)[0][:1] + avaddr(16, o)
            q = weave(wq(16, o), g[:], 1)
            p = pvdepth(16, o, g)
            return a + choose("D16", q, p, False) + back(o.get("f16", 5))
    a = pullstep(k, o)
    if k == 19:
        n = o.get("f19", 4)
        swapone(a, ["arrive gvmcnt(32)"], [f"arrive gvmcnt({32 + n})"])
        assert a[-3] == "arrive 0"
        a[-3:-2] = back(n)[:-1]
    return a


# q7stage31.py


def q2step(k, o):
    if k == 16 and o.get("q16", True):
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        gv = doubler(16, o)
        q = weave(wq(16, o), gv + queue(18, False, o), 1)
        p = pvdepth(16, o, gv + queue(18, True, o))
        return (
            addr + choose("D16", q, p, False) + back(5 + max(0, o.get("share", 6) - 4))
        )
    if k not in (17, 18, 19):
        return tailstep(k, o)
    blocks = allocation(o)
    if k in (17, 18):
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        g = pgvm(1, o) if k == 18 else []
        qg = (queue(k, False, o) if k == 17 or not o.get("q16", True) else []) + g
        pg = (queue(k, True, o) if k == 17 or not o.get("q16", True) else []) + g
        q = weave(wq(k, o), qg, o.get("qr", 1))
        p = pvdepth(k, o, pg)
        return (
            addr
            + choose("D" + str(k), q, p, False)
            + back(o.get("f18", 4) if k == 18 else o.get("f17", 4))
        )
    a = tailstep(19, o)
    for j, i in enumerate(blocks):
        for h in range(2):
            for d in range(2):
                t = i * 2 + h * 16 + d
                q = pload()[8 + t]
                off = (j + (j == 6)) * 8192 + h * 4096 + d * 2048
                swapone(a, [q], [f"lds_b128 r{4 * t}, r241, {off:#x}"])
    n = o.get("f19", 4)
    swapone(
        a, [f"arrive gvmcnt({32 + n})"], [f"arrive gvmcnt({32 + n - 4 * len(blocks)})"]
    )
    return a


def qbeg(o):
    a = altprogram(o, q2step)
    j = a.index("xor_b32 r242, 0x400, r241") + 1
    a[j:j] = ["and_b32 r241, 0x7ff, r241", "add_u32 r241, 0x10000, r241"]
    j = a.index("sadd_co_u32 s31, 0x16000, s20") + 1
    a[j:j] = [
        "sadd_co_u32 s14, 0x18000, s20",
        "sadd_co_u32 s15, 0x1a000, s20",
        "sadd_co_u32 s16, 0x1e000, s20",
    ]
    return a


# wout31.py


def migrate(a):
    return rename(a, lambda r: r - 48 if 80 <= r <= 87 else r)


# quarter31.py


def qpack(j, dst):
    t = j * 32
    s = [228, 230, 232, 242][(j % 2) * 2 :]
    return (
        [f"pk_fma_f32 r{t + 2 * i}, r{t + 2 * i}, r{s[i // 8]}, s12" for i in range(16)]
        + [f"add_u32 r{dst + i}, 0x8000, r{t + 2 * i + 1}" for i in range(16)]
        + [f"cvt_f32tobf16 r{dst + i}, r{t + 2 * i}" for i in range(16)]
    )


# lean31.py


def lateaddresses():
    return (
        [
            "shl_b32 r40, 12, r249",
            "shl_add_u32 r41, 7, r167, r40",
            "shr_b32 r42, 4, r166",
            "and_b32 r43, 7, r167",
            "shl_b32 r44, 1, r43",
            "xor_b32 r42, r42, r44",
            "shl_add_u32 r48, 3, r42, r41",
            "xor_b32 r49, 32, r48",
            "xor_b32 r50, 64, r48",
            "xor_b32 r51, 0x60, r48",
        ]
        + [f"add_u32 r{52 + j}, 0x18000, r{48 + j}" for j in range(4)]
        + [
            "shr_b32 r44, 3, r166",
            "xor_b32 r45, r44, r43",
            "shl_add_u32 r41, 7, r44, r40",
            "shl_add_u32 r46, 4, r45, r41",
            "add_u32 r47, 0x18000, r46",
            "shl_b32 r41, 7, r249",
            "shl_add_u32 r41, 10, r44, r41",
            "shl_add_u32 r41, 4, r43, r41",
            "shl_add_u32 r80, 16, s4, r41",
        ]
        + [f"add_u32 r{80 + j}, {8192 * j:#x}, r80" for j in range(1, 8)]
    )


# whigh31.py


def small_address():
    a = repeat = [
        "and_b32 r56, 63, r255",
        "and_b32 r57, 15, r255",
        "shl_b32 r40, 11, r249",
        "add_u32 r40, 0x18000, r40",
    ]
    a += rename(lateaddresses()[1:], lambda r: {166: 56, 167: 57}.get(r, r))
    return [
        v
        for v in a
        if not v.startswith(
            tuple(f"add_u32 r{r}, 0x18000" for r in [52, 53, 54, 55, 47])
        )
    ]


# lean31.py


def sendout(opt):
    b = []
    for side in range(2):
        for h in range(0, 4, 2):
            for g in range(4):
                base = 192 * (1 - side) + 8 * h + 2 * g
                m = 48 + g + 4 * side
                if opt.get("dual", True):
                    b += [
                        f"sts_st_b64x2 r{m}, {4 * h:#x}, {4 * h + 4:#x}, r{base}, r{base + 8}"
                    ]
                else:
                    b += [
                        f"sts_b64 r{m}, {2048 * h:#x}, r{base}",
                        f"sts_b64 r{m}, {2048 * (h + 1):#x}, r{base + 8}",
                    ]
    return b


# whigh31.py


def store_quarter(side, part, o):
    s = side * 8 + part * 4
    d = 192 * (1 - side) + part * 16
    before = rename(sendout(o)[s : s + 4], lambda r: r - 4 if r in range(52, 56) else r)
    before = [v.replace("0x8, 0xc,", "0x0, 0x4,") for v in before]
    assert all("0x0, 0x4," in v for v in before)
    grab = [f"lds_b128 r{d + 4 * i}, r46, {i * 1024:#x}" for i in range(4)]
    put = [
        f"stg_b128 s2, r{80 + part * 4 + i}, {128 * side:#x}, r{d + 4 * i} devc"
        for i in range(4)
    ]
    return before, grab, put


# quarter31.py


def quarter_out(o):
    d = [192, 0, 16, 64]
    addr = migrate(small_address())
    v = vregs(2, o)
    hi = v[8:]
    lo = v[:8]
    seq = qpack(0, d[0]) + qpack(1, d[1]) + addr
    # V2 upper is independent of the last normalizer, output and gather addresses.
    n = o.get("hpos", 24)
    seq = scatter(seq, hi, o.get("stride", 3), n)
    later = qpack(2, d[2]) + qpack(3, d[3])
    weights = (
        [24, 24, 24, 24],
        [32, 32, 32, 0],
        [48, 16, 16, 16],
        [16, 16, 32, 32],
        [0, 32, 32, 32],
        [24, 24, 48, 0],
    )[o.get("stagger", 0)]
    for j in range(4):
        pre, lds, put = store_quarter(j // 2, j % 2, o)
        base = (192 if j < 2 else 0) + 16 * (j % 2)
        rem = lambda r: d[j] + r - base if base <= r < base + 16 else r
        for r, part in enumerate([pre, lds]):
            seq += rename(part, rem)
            if j < 2:
                m = weights[2 * j + r]
                seq += later[:m]
                later = later[m:]
            if 1 <= j <= 2:
                cnt = (
                    [2, 2, 2, 2],
                    [4, 4, 0, 0],
                    [0, 0, 4, 4],
                    [8, 0, 0, 0],
                    [0, 0, 0, 8],
                )[o.get("lpos", 1)][2 * (j - 1) + r]
                seq += lo[:cnt]
                lo = lo[cnt:]
            seq += ["arrive bsmcnt(0)"]
        seq += migrate(rename(put, rem))
    assert not later and not lo
    return seq


# finish31.py


def packout():
    ret = ["arrive bsmcnt(0)"]
    for h in range(4):
        ret += [f"mov_b32 r{40 + 2 * h + j}, r{36 + h}" for j in range(2)]
    for j in range(32):
        ret += [f"pk_fma_f32 r{128 + 2 * j}, r{128 + 2 * j}, r{40 + 2 * (j // 8)}, s12"]
    for j in range(64):
        ret += [f"add_u32 r{128 + j}, 0x8000, r{128 + j}"]
    for j in range(32):
        ret += [f"perm_b32 r{64 + j}, r{128 + 2 * j}, r{129 + 2 * j}, s10"]
    return ret


# roles31.py


def packboth():
    a = []
    for side in range(2):

        def f(r):
            if r < 64:
                return r + 128
            if r < 96:
                return 192 + (r - 64) if side == 0 else r - 64
            if 128 <= r <= 191:
                return r - 128 + side * 64
            return r

        a += rename(packout(), f)
    return a


# finish31.py


def stats():
    # r4 = head ID, r7 = local address of head stats
    ret = [
        "sts_b64 r243, 0x0, r252",
        "and_b32 r4, 63, r255",
        "and_b32 r5, 15, r4",
        "and_b32 r6, 0x30, r4",
        "shl_b32 r7, 3, r5",
        "shl_add_u32 r7, 5, r6, r7",
        "add_u32 r7, 0x1a000, r7",
        "shl_b32 r8, 2, r4",
        "snop 5",
        "ldg_b32 r9, s48, r8, 0x0",
        "shl_add_u32 r10, 8, s4, r8",
        "shl_b32 r11, 2, r5",
        "arrive bsmcnt(0)",
        "barrier",
    ]
    ret += [
        f"lds_b64 r{16 + 2 * j}, r7, {j // 4 * 2048 + j % 4 * 128:#x}" for j in range(8)
    ]
    ret += [
        "arrive gvmcnt(0)",
        "mul_f32 r12, 0x3fb8aa3b, r9",
        "exp_f32 r13, r12",
        "add_u32 r32, 64, r11",
        "add_u32 r33, 0x80, r11",
        "add_u32 r34, 0xc0, r11",
        "arrive bsmcnt(0)",
    ]
    for j in [1, 2, 4]:
        for i in range(0, 8, j * 2):
            r = 16 + 2 * i
            ret += [
                f"add_f32 r{r}, r{r}, r{r + 2 * j}",
                f"max_f32 r{r + 1}, r{r + 1}, r{r + 1 + 2 * j}",
            ]
    ret += [
        "add_f32 r18, r13, r16",
        "mul_f32 r19, s6, r17",
        "rcp_f32 r20, r18",
        "log_f32 r21, r16",
        "snop 5",
        "mul_f32 r22, 0x3f317218, r21",
        "cmp_gt_u32 s54, 64, r255",
        "snop 5",
    ]
    ret += ["sm_bperm_b32 r36, r11, 0x0, r20"] + [
        f"sm_bperm_b32 r{37 + j}, r{32 + j}, 0x0, r20" for j in range(3)
    ]
    ret += [
        "and_xmsk s56, s54",
        "snop 1",
        "bra_xmskz Lrest",
        "stg_b32 s50, r10, 0x0, r19 devc",
        "stg_b32 s52, r10, 0x0, r22 devc",
        "Lrest:",
        "sor_b64 xmsk, xmsk, s56",
    ]
    return ret


# bridge31.py


def norm21(opt):
    # Only PV waves need the 4 per-head scale factors.
    pre = rename(stats()[1:], lambda r: r + 128 if r < 64 else r)
    pre = [
        v.replace("0x1a000", "0x1e000").replace(
            "cmp_gt_u32 s54, 64, r255", "cmp_eq_u32 s54, 0, r249"
        )
        for v in pre
        if v != "barrier"
    ]
    pack = packboth()
    assert pack[0] == "arrive bsmcnt(0)" and len(pack) == 2 * (1 + 8 + 32 + 64 + 32)
    v0 = [
        "mov_b32 r166, r132",
        "mov_b32 r167, r133",
        "xor_b32 r250, 64, r235",
        "xor_b32 r251, 64, r236",
        "snop 4",
    ] + vregs(0, opt)
    a = pack[:9] + v0 + pack[9:137] + pack[146:]
    return pre + a


# lean31.py


def repack(opt):
    a = norm21(opt)
    j = next(i for i, v in enumerate(a) if v.startswith("pk_fma_f32 r0,"))
    if not opt.get("cvt"):
        return a
    b = a[:j]
    for side in range(2):
        base = 192 if not side else 0
        orig = side * 64
        if side:
            b += [
                f"pk_fma_f32 r{orig + 2 * j}, r{orig + 2 * j}, r{168 + 2 * (j // 8)}, s12"
                for j in range(32)
            ]
        else:
            b += a[j : j + 32]
        b += [f"add_u32 r{base + x}, 0x8000, r{orig + x * 2 + 1}" for x in range(32)]
        b += [f"cvt_f32tobf16 r{base + x}, r{orig + x * 2}" for x in range(32)]
    return b


# flush31.py


def lastpv(opt):
    a = repack(opt)
    j = a.index("mov_b32 r166, r132")
    pre = a[:j]
    stop = pre.index("and_xmsk s56, s54")
    pre = [
        v.replace("r141, r144", "r241, r144")
        for v in pre
        if not v.startswith(
            ("ldg_b32 r137", "arrive gvm", "mul_f32 r140", "exp_f32 r141")
        )
    ]
    assert any("r241, r144" in op for op in pre)
    # r160..191 contain the last V panel. Keep those live through the last MMA.
    k = pre.index("and_xmsk s56, s54")
    end = pre[k:]
    pre = rename(
        pre[:k], lambda r: r + 32 if 160 <= r <= 167 else 234 if r == 255 else r
    )
    end = rename(end, lambda r: r + 32 if 160 <= r <= 167 else r)
    bp = bpv(21, opt)
    mm = [v for v in bp if v.startswith("mma_")]
    lp = [v for v in bp if v.startswith("lds_b64")]
    assert len(lp) == 8 and len(mm) == 64
    # P and per-head statistics are both ready from C20.
    a = ["mov_b32 r234, r255"] + lp
    cut = pre.index("arrive bsmcnt(0)")
    pre.pop(cut)
    cut = pre.index("arrive bsmcnt(0)")
    a += pre[:cut]
    b = pre[cut + 1 :]
    if opt.get("mixstats", True):
        a += ["arrive bsmcnt(8)"] + mm[:8] + ["arrive bsmcnt(0)"]
        for op in mm[8:]:
            a.append(op)
            if b:
                v = b.pop(0)
                a.append(v)
        assert not b
    else:
        a += ["arrive bsmcnt(8)"] + mm + ["arrive bsmcnt(0)"] + b
    a += ["mov_b32 r255, r234"] + end
    rest = repack(opt)[j:]
    at = next(i for i, v in enumerate(rest) if v.startswith("pk_fma_"))
    return a + rest[:at], rest[at:] + lateaddresses()


# duo31.py


def dualpack(opt):
    p, rest = lastpv(opt)

    def rem(r):
        if 168 <= r <= 175:
            return [228, 229, 230, 231, 232, 233, 242, 243][r - 168]
        return r

    end = rest.index(lateaddresses()[0])
    cut = p.index("mov_b32 r168, r196")
    p = p[:cut] + rename(p[cut:], rem)
    # One thread owns 4 adjacent BF16 values in each head.
    p += [
        "and_b32 r32, 0x30, r166",
        "shr_b32 r32, 1, r32",
        "shl_add_u32 r32, 7, r249, r32",
        "shl_add_u32 r32, 10, r167, r32",
        "shl_add_u32 r32, 16, s4, r32",
    ]
    p += avaddr(0, opt) + ["snop 4"] + vregs(1, opt)
    rest = rename(rest[:end], rem)
    assert len(rest) == 192
    # Cannot touch r32 before the conversion of the lower half. Preserve the address instead.
    p[-24:-19] = rename(p[-24:-19], lambda r: 234 if r == 32 else r)
    return p, rest


# wmerge31.py


def mpack(o):
    k1 = dualpack(o)[0]
    k1 = [
        v
        for v in k1
        if not v.startswith(
            (
                "and_b32 r234",
                "shr_b32 r234",
                "shl_add_u32 r234",
                "mov_b32 r166, r132",
                "mov_b32 r167, r133",
            )
        )
    ]
    raw = dualpack(o)[1]
    off = o.get("off", 24)
    if off > 32:
        seq = raw[:32] + raw[96 : off + 64]
        raw0 = raw[32:96]
        delayed = raw[off + 64 :]
    else:
        seq = raw[:off]
        raw0 = raw[off:96]
        delayed = raw[96:]
    if o.get("thread", False):
        idx = k1.index("lds_b64_trans_4x16 r128, r235, 0x0")
        b = k1[:idx]
        for inst in k1[idx:]:
            b.append(inst)
            if seq:
                b.append(seq.pop(0))
        k1 = b
    k1 = k1 + seq
    a = raw0 + migrate(small_address())
    weights = (
        [24, 24, 24, 24],
        [32, 32, 32, 0],
        [48, 16, 16, 16],
        [16, 16, 32, 32],
        [0, 32, 32, 32],
        [24, 24, 48, 0],
    )[o.get("stagger", 3)]
    vload = vregs(2, o)
    cut = o.get("cut", 2)
    for n in range(4):
        pre, lds, put = store_quarter(n // 2, n % 2, o)
        for j, seq in enumerate([pre, lds]):
            a += seq
            if n in [1, 2]:
                num = (
                    [0, 0, 0, 0],
                    [0, 0, 8, 8],
                    [4, 4, 4, 4],
                    [8, 0, 8, 0],
                    [0, 8, 0, 8],
                )[cut][2 * (n - 1) + j]
                a += vload[:num]
                vload = vload[num:]
            if n < 2:
                m = weights[n * 2 + j]
                a += delayed[:m]
                delayed = delayed[m:]
            if n == 3:
                a += vload[:8]
                vload = vload[8:]
            a += ["arrive bsmcnt(0)"]
        a += migrate(put)
    assert not vload and not delayed
    return k1, a


# whigh31.py


def small_out(o):
    pack = dualpack(o)[1]
    a = pack + small_address()
    order = o.get("order", 0)
    later = []
    for side in range(2):
        for part in range(2):
            pre, lds, put = store_quarter(side, part, o)
            a += pre + ["arrive bsmcnt(0)"] + lds
            if order == 0:
                a += ["arrive bsmcnt(0)"]
                later += put
            elif order == 1:
                a += ["arrive bsmcnt(0)"] + put
            elif order == 2:
                a += later + ["arrive bsmcnt(0)"]
                later = put
    return a + later + vregs(2, o)


# duo31.py


def directstore(side):
    addrs = [f"add_u32 r{32 + j}, {16384 * j + 128 * side:#x}, r234" for j in range(4)]
    stores = [
        f"stg_b64 s2, r{32 + h}, {32 * b:#x}, r{(0 if side else 192) + 8 * h + 2 * b} devc"
        for h in range(4)
        for b in range(4)
    ]
    return addrs, stores


# lean31.py


def fetchout(opt):
    a = []
    for j in range(8):
        for side in range(2):
            a.append(
                f"lds_b128 r{(192 if not side else 0) + 4 * j}, r{46 + side}, {1024 * j:#x}"
            )
    for j in range(8):
        a += [
            f"arrive bsmcnt({14 - 2 * j})",
            f"stg_b128 s2, r{80 + j}, 0x0, r{192 + 4 * j} devc",
            f"stg_b128 s2, r{80 + j}, 0x80, r{4 * j} devc",
        ]
    return a


# bridge31.py


def pub20(opt):
    # K0 of the following row was published by stage 19. The Q load uses spare address registers.
    nxt = rename(qload(), lambda r: r + 16 if 200 <= r <= 207 else r)
    q = nxt + ["xor_b32 r254, 64, r232", "snop 5"] + kregs(0, opt) + aq(20, opt)
    q += ["sts_b64 r243, 0x4000, r208", "sts_b64 r243, 0x4400, r210"]
    return (
        pgvm(20, opt)
        + choose("C20", q, bpv(20, opt), False)
        + ["arrive bsmcnt(0)", "barrier"]
    )


# lean31.py


def change(opt):
    a = pub20(opt)
    qmma = [op for op in aq(0, opt) if op.startswith("mma_")]
    q = qinit() + ["arrive gvmcnt(0)"] + qmma
    p = bpv(21, opt) + repack(opt) + lateaddresses()
    a += choose("C21", q, p)
    a += pgvm(0, opt) + choose(
        "C22", ["xor_b32 r254, 64, r233", "snop 4"] + kregs(1, opt), sendout(opt)
    )
    a += choose("C23", [], fetchout(opt), False) + ["arrive bsmcnt(0)", "barrier"]
    a += choose(
        "C24", ["sts_b128 r241, 0x0, r160", "sts_b128 r241, 0x1000, r164"], [], False
    ) + ["arrive bsmcnt(0)", "barrier"]
    return a


# over31.py


def ovend(opt):
    a = change(opt)
    n = opt.get("count", 32)
    i = a.index(pload()[0])
    assert a[i : i + 40] == pload()
    if n:
        a[i : i + 40] = pload()[8 + n :]
    return a


# duo31.py


def duoend(opt):
    a = ovend(opt)
    a = a[: a.index("LdoneC20:") + 1] + ["arrive 0", "barrier"]
    q = ["xor_b32 r254, 64, r233"] + qinit() + aq(0, opt)
    p, pack = dualpack(opt)
    g = pgvm(0, opt)
    g[g.index(idx()[0]) : g.index(idx()[0]) + 1] = [
        "ldg_b32 r247, s44, r245, 0x0",
        "ldg_b32 r248, s44, r245, 0x80",
    ]
    a += g + choose("C21", q, p)
    # K and V of slots 0 and 1 are in registers. Both slots can now take a fresh gather.
    a += doubler(0, opt)
    q = ["xor_b32 r254, 64, r234"] + weave(
        aq(1, opt), doubler(1, opt), opt.get("rate", 1)
    )
    q += back(opt.get("ewait", 5))[:-1]
    u, v = directstore(0)
    w, y = directstore(1)
    split = opt.get("split", True)
    p = avaddr(1, opt) + doubler(1, opt)
    if split:
        p += (
            pack[:96]
            + u
            + ["snop 4"]
            + v
            + pack[96:128]
            + w
            + vregs(2, opt)
            + pack[128:]
            + y
        )
    else:
        p += pack + u + ["snop 3"] + v + w + vregs(2, opt) + y
    p += back(32 + opt.get("ewait", 5) if opt.get("async", True) else 5)[:-1]
    return a + choose("C22", q, p, False) + ["barrier"]


# dualbs31.py


def reuse0(opt):
    a = ["and_b32 r166, 63, r255", "and_b32 r167, 15, r255"]
    # V1 uses r160..191. Use two dead registers of the first half.
    a += lateaddresses()
    a = rename(a, lambda r: {166: 56, 167: 57}.get(r, r))
    for side in range(2):
        a += rename(
            sendout(opt)[side * 8 : side * 8 + 8],
            lambda r: r - 4 if 52 <= r <= 55 else r,
        )
        a += ["arrive bsmcnt(0)"]
        a += [
            f"lds_b128 r{(192 if not side else 0) + 4 * j}, r46, {1024 * j:#x}"
            for j in range(8)
        ]
        a += ["arrive bsmcnt(0)"]
    return a


def dualbsend(opt):
    a = duoend(opt)
    a = a[: a.index("LdoneC21:") + 3]
    assert a[-1] == "barrier"
    g4 = doubler(1, opt)
    g4[0] = "add_u32 r245, 0x100, r245"
    g3 = doubler(0, opt)[1:]
    g3 = [
        v.replace("ldg_b32 r247, s44, r245, 0x80", "ldg_b32 r247, s44, r245, 0x0")
        for v in g3
    ]
    q = ["xor_b32 r254, 64, r234"] + weave(aq(1, opt), g4[:], opt.get("rate", 1))
    p = avaddr(1, opt) + g4 + dualpack(opt)[1] + reuse0(opt)
    a += choose("C22", q, p, False) + ["arrive bsmcnt(0)", "barrier"]
    a += g3
    stores = [v for v in fetchout(opt) if v.startswith("stg_b128")]
    p = stores + vregs(2, opt)[:]
    p += ["arrive bsmcnt(0)", f"arrive gvmcnt({opt.get('sd', 16)})"]
    return a + choose("C23", ["arrive gvmcnt(0)"], p, False) + ["barrier"]


# wdual31.py


def wfinish(o):
    a = dualbsend(o)
    swapone(a, kregs(0, o), wk(0, o))
    swapone(a, aq(20, o), wsoft(20, o))
    swapone(a, qinit(), winit())
    swapone(a, aq(0, o), wq(0, o))
    g4 = doubler(1, o)
    g4[0] = "add_u32 r245, 0x100, r245"
    r = o.get("rate", 1)
    swapone(a, weave(aq(1, o), g4[:], r), weave(wq(1, o), g4[:], r))
    return a


# whigh31.py


def high_end(o):
    a = wfinish(o)
    a = a[: a.index("LdoneC21:") + 3]
    assert a[-1] == "barrier"
    a += doubler(0, o)
    q = ["xor_b32 r254, 64, r234"] + weave(wq(1, o), doubler(1, o), o.get("rate", 1))
    q += back(5)[:-1]
    p = avaddr(1, o) + doubler(1, o) + small_out(o) + back(o.get("sd", 16) + 5)[:-1]
    return a + choose("C22", q, p, False) + ["barrier"]


# wout31.py


def stagger(o):
    b = dualpack(o)[1]
    assert len(b) == 192
    a = b[:96] + migrate(small_address())
    delayed = b[96:]
    vload = vregs(2, o)
    t = o.get("stagger", 0)
    steps = (
        [24, 24, 24, 24],
        [32, 32, 32, 0],
        [48, 16, 16, 16],
        [16, 16, 32, 32],
        [0, 32, 32, 32],
        [24, 24, 48, 0],
    )[t]
    for part in range(2):
        pre, lds, put = store_quarter(0, part, o)
        for seq, j in zip([pre, lds], steps[2 * part : 2 * part + 2]):
            a += seq + delayed[:j] + ["arrive bsmcnt(0)"]
            delayed = delayed[j:]
        a += migrate(put)
    assert not delayed
    for part in range(2):
        pre, lds, put = store_quarter(1, part, o)
        for seq in [pre, lds]:
            a += seq + vload[:4] + ["arrive bsmcnt(0)"]
            vload = vload[4:]
        a += migrate(put)
    return a


def stagend(o):
    a = high_end(o)
    swapone(a, small_out(o), stagger(o))
    return a


# pullkv31.py


def pullend(o):
    a = stagend(o)
    g = pgvm(0, o)
    g[g.index(idx()[0]) : g.index(idx()[0]) + 1] = [
        "ldg_b32 r247, s44, r245, 0x0",
        "ldg_b32 r248, s44, r245, 0x80",
    ]
    swapone(a, g, [])
    swapone(a, pgvm(20, o), g)
    return a


# retire31.py


def retend(o):
    a = pullend(o)
    j = a.index("LdoneC20:") + 1
    assert a[j] == "arrive 0"
    a[j : j + 1] = back(o.get("f20", 6))[:-1]
    return a


# edge31.py


def edgeend(o):
    a = retend(o)
    a = a[: a.index("LdoneC21:") + 3]
    assert a[-1] == "barrier"
    g0, g1 = doubler(0, o), doubler(1, o)
    # Neither vector uses the scale multipliers in 228:233 or 242:243.
    g = g0 + g1
    q = ["xor_b32 r254, 64, r234"]
    if o.get("first", 1):
        q += weave(wq(1, o), g[:], 1)
    else:
        q += g0 + weave(wq(1, o), g1[:], o.get("rate", 2))
    q += back(5)[:-1]
    p = avaddr(1, o)
    st = stagger(o) if not o.get("cut") else mpack(dict(o, off=0))[1]
    step = o.get("vs", 3)
    at = o.get("start", 0)
    if o.get("step2", False):
        p += g0 + scatter(st, g1, step, at)
    else:
        p += scatter(st, g, step, at)
    p += back(o.get("sd", 16) + 5)[:-1]
    return a + choose("C22", q, p, False) + ["barrier"]


# early331.py


def capend(o):
    a = edgeend(o)
    j = a.index("LdoneC21:") + 3
    assert a[j - 1] == "barrier"
    gv = doubler(1, o)
    q = ["xor_b32 r254, 64, r234"] + weave(wq(1, o), gv[:], o.get("rate1", 1))
    q += back(5)[:-1]
    p = avaddr(1, o)
    st = mpack(dict(o, off=0))[1]
    p += scatter(st, gv, o.get("vs", 3), o.get("start", 0))
    p += back(o.get("sd", 16) + 5)[:-1]
    return a[:j] + choose("C22", q, p, False) + ["barrier"]


# offset31.py


def offset_code(a, o):
    first, second = ("PV", "QK") if o.get("flip") else ("QK", "PV")
    k = a.index(second + "Lrow:")
    assert a[k - 1] == "endk"
    pad = o.get("gap", 0)
    a[k:k] = ["snop 0"] * pad
    pos = a.index(first + "Lrow:")
    a[pos:pos] = ["snop 0"] * o.get("lead", 0)
    return a


# index31.py


def icode(opt):
    return preload(final_steady(opt))


# ahead31.py


def aheadend(opt):
    a = ovend(opt)
    j = a.index("LdoneC23:") + 3
    assert a[j - 1] == "barrier"
    b = choose(
        "C24",
        ["sts_b128 r241, 0x0, r160", "sts_b128 r241, 0x1000, r164"],
        vregs(1, opt),
        False,
    )
    return a[:j] + avaddr(0, opt) + pgvm(1, opt) + b + back(opt.get("wait", 4))


# index31.py


def iend(opt):
    return preload(aheadend(opt))


# pipe31.py


def tail(grid):
    return [
        "arrive 0",
        "barrier",
        f"sadd_co_u32 s4, {grid}, s4",
        f"add_u32 r247, {grid * 65536:#x}, r247",
        f"add_u32 r245, {grid * 2560 - 19 * 128:#x}, r245",
        "scmp_gt_u32 s5, s4",
        "snop 5",
        "bra_smsks Lrow",
        "arrive 0",
        "endk",
    ]


# fuse31.py


def ftail(opt):
    end = tail(opt["grid"])
    return (end[:2] if opt.get("sync") else []) + end[2:3] + end[5:]


# split31.py


def regions(opt, program=icode, finish=iend):
    code = program(opt) + finish(opt) + ftail(opt)
    j = code.index("Lrow:")
    head, rest = code[:j], code[j:]
    q = isolate(rest, False, opt)
    p = isolate(rest, True, opt)
    assert q.count("barrier") == p.count("barrier") == rest.count("barrier")
    # /QK,Lrow and /PV,Lrow are separate loops over identical row and tile counts.
    if opt.get("flip"):
        return head + ["scmp_eq_u32 0, s32", "snop 5", "bra_smsks QKLrow"] + p + q
    return head + ["scmp_eq_u32 0, s32", "snop 5", "bra_smskz PVLrow"] + q + p


# retime12831.py


def next_mmas(base, ps, k, v, o):
    assert len(v) == 16 and len(ps) == 8
    # Read a complete 32-column slab after all four contributions using its register pair.
    step = o.get("grp" + str(k), 1)
    a = []
    for z in range(2):
        if k == 20:
            a += [f"arrive bsmcnt({4 if z == 0 else 8})"]
        for chunk in range(0, 8, step):
            for h in range(4):
                for b in range(chunk, chunk + step):
                    d = 64 * (b // 4) + 16 * h + 4 * (b % 4)
                    a += [mma(d, base + 16 * z + 2 * b, ps[z * 4 + h])]
            a += v[8 * z + chunk : 8 * z + chunk + step]
    return a


def retime(a, o):
    # Track from the PV loop end. PVLrest lives in the C21 per-head side path.
    end = a.index("bra_smsks PVLrow")
    b0, b1, b2, b3 = [i for i, v in enumerate(a[:end]) if v == "barrier"][-4:]
    orig20 = a[b0 + 1 : b1]
    normal = a[b1 + 1 : b2]
    ps = [224, 226, 228, 230, 232, 242, 252, 254]
    lo = orig20.index("arrive bsmcnt(7)")
    hi = orig20.index("mov_b32 r255, r234")
    assert sum(t.startswith("mma_") for t in orig20[lo:hi]) == 64
    m = next_mmas(128, ps, 20, vregs(0, o), o)
    c20 = avaddr(-1, o) + orig20[:lo] + m + orig20[hi:]
    # Remap the statistics and the store address. Leave v0, v1 untouched.
    i = normal.index("mov_b32 r166, r132")
    c21 = normal[:i]
    direct = o.get("direct", True)
    if direct:
        c21 += [
            "and_b32 r234, 0x30, r132",
            "shl_add_u32 r234, 7, r249, r234",
            "shl_add_u32 r234, 10, r133, r234",
            "shl_add_u32 r234, 16, s4, r234",
        ]
    c21 = rename(
        c21, lambda r: r + 68 if 132 <= r <= 139 else r + 64 if 144 <= r <= 159 else r
    )
    # First eight BSM transactions are P, followed by eight statistics vectors.
    k = c21.index("arrive bsmcnt(8)")
    old = c21[k + 1 : k + 65]
    assert sum(t.startswith("mma_") for t in old) == 64
    assert c21[k + 65] == "arrive bsmcnt(0)"
    v = vregs(1, o)
    if o.get("spread", True):
        mm = next_mmas(160, ps, 21, v, o)
        assert sorted(old) == sorted(i for i in mm if i.startswith("mma_"))
        c21 = avaddr(0, o) + c21[: k + 1] + mm + ["arrive bsmcnt(15)"] + c21[k + 66 :]
    else:
        c21 = avaddr(0, o) + c21[: k + 66] + v + c21[k + 66 :]
    c21 += ["arrive 0"]
    return a[: b0 + 1] + c20 + ["barrier"] + c21 + a[b2:]


# early331.py


def under(a, o):
    for role in ["QK", "PV"]:
        end = a.index("bra_smsks " + role + "Lrow")
        lo, hi, c = [j for j, t in enumerate(a[:end]) if t == "barrier"][-3:]
        head = a[lo + 1 : hi - 1]
        assert a[hi - 1] == "arrive 0"
        gv = doubler(0, o)
        if role == "PV":
            gv = rename(gv, lambda r: r - 28 if 224 <= r <= 227 else r)
        # Read index3 only after the two index loads of step 20.
        wait = o.get("delayed", False)
        if not wait:
            assert a[lo - 2] == "arrive gvmcnt(6)"
            a[lo - 2] = "arrive gvmcnt(4)"
        step = o.get("pq", 2) if role == "QK" else o.get("pp", 2)
        addr = next(i for i, v in enumerate(head) if v.startswith("mma_"))
        at = addr if wait else (0 if o.get("at0") else addr)
        start = head[:at] + (["arrive gvmcnt(4)"] if wait else [])
        if role == "PV":
            assert head.index("sm_bperm_b32 r196, r207, 0x0, r212") > at + step * len(
                gv
            )
        a[lo + 1 : hi] = (
            start + scatter(head[at:], gv, step) + back(o.get("carry", 5))[:-1]
        )
    return a


def ucode(o):
    a = regions(o, qbeg, capend)
    a = under(retime(a, o), o)
    return offset_code(a, o)


# quarter31.py


def qcode(o):
    a = ucode(o)
    j = a.index("bra_smsks PVLrow")
    l, r = [i for i, t in enumerate(a[:j]) if t == "barrier"][-2:]
    p = avaddr(1, o) + scatter(quarter_out(o), doubler(1, o), o.get("vs", 4))
    a[l + 1 : r - 2] = p
    return a


# flow2331.py


def rotate(a, o):
    for role in ("QK", "PV"):
        end = a.index("bra_smsks " + role + "Lrow")
        start = a.index(role + "Lrow:") + 1
        assert a[end - 4] == "barrier" and a[end - 5] == "arrive bsmcnt(0)"
        n = o.get("fb", 1) if role == "QK" else o.get("pb", 0)
        if n:
            fence = a[end - 3 - n : end - 3]
            del a[end - 3 - n : end - 3]
            assert fence[-1] == "barrier"
            a[start:start] = fence
    n = o.get("fb", 1)
    if n:
        # First pass through both role entries replaces the prologue's old barrier.
        j = a.index("scmp_eq_u32 0, s32", a.index("LdoneD1:"))
        assert a[j - 1] == "barrier" and o.get("pb", 0)
        del a[j - 1]
    return a


# xring31.py


def xbe(k, o):
    if k == 16 and o.get("xke", True) and o.get("q16", True):
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        gv = doubler(16, o)
        q = weave(ke(k, wq(16, o), o), gv + queue(18, False, o), 1)
        p = pvdepth(16, o, gv + queue(18, True, o))
        return (
            addr + choose("D16", q, p, False) + back(5 + max(0, o.get("share", 6) - 4))
        )
    if k == 17 and o.get("xke", True) and o.get("q16", True):
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        q = weave(ke(k, wq(k, o), o), queue(k, False, o), o.get("qr", 1))
        p = pvdepth(k, o, queue(k, True, o))
        return addr + choose("D17", q, p, False) + back(o.get("f17", 4))
    return q2step(k, o)


def xring(a, o):
    j = a.index("sadd_co_i32 s18, -1, s18", a.index("PVLAsteady:"))
    ix = [i for i, v in enumerate(a[j:], j) if v == "barrier"][:5]
    allout = []
    for k, end in zip(range(15, 20), ix):
        b = a[j : end + 1]
        out = []
        moved = []
        for op in b:
            for base in [15, 16]:
                if not (o.get("ext", 3) & (1 << (base - 15))):
                    continue
                tail = slot_tail(base, 2)
                ps = [[228, 230], [232, 242]][base - 15]
                valid = base < k <= base + 3
                if valid and op.startswith("lds_b64 "):
                    op = rename([op], lambda r: tail[ps.index(r)] if r in ps else r)[0]
                if valid and op.startswith("mma_"):
                    d, v, p, c = [int(t[1:]) for t in op.replace(",", "").split()[1:]]
                    if p in ps:
                        p = tail[ps.index(p)]
                    if v in tail:
                        v = ps[tail.index(v)]
                    op = mma(d, v, p, c)
                if op.startswith("lds_b64_trans") and k in [base, base + 3]:
                    d = int(op.split()[1][1:-1])
                    if d in tail:
                        if k == base:
                            op = op.replace(f"r{d},", f"r{ps[tail.index(d)]},")
                        moved.append(op)
                        op = ""
            if op:
                out.append(op)
        if moved:
            assert len(moved) == 2
            where = [t for t, op in enumerate(out) if op.startswith("mma_")][
                o.get("tailpos", 40)
            ]
            out[where:where] = moved
        allout += out
        j = end + 1
    assert (
        len(allout)
        == ix[-1] - a.index("sadd_co_i32 s18, -1, s18", a.index("PVLAsteady:")) + 1
    )
    a[ix[-1] + 1 - len(allout) : ix[-1] + 1] = allout
    return a


def xcode(o):
    a = qcode(o) if o.get("quarter") else ucode(o)
    if o.get("xke", True):
        b = qbeg(o)
        c = altprogram(o, xbe)
        i = b.index("Lrow:")
        j = c.index("Lrow:")
        assert len(b[i:]) == len(c[j:])
        changed = []
        for k, (old, new) in enumerate(zip(b[i:], c[j:])):
            if old != new:
                changed.append((old, new))
        # Only D16 and D17 change, and only in the QK role.
        orig = isolate(b[i:], False, o)
        alt = isolate(c[j:], False, o)
        j = a.index("QKLrow:")
        assert a[j : j + len(orig)] == orig
        a[j : j + len(orig)] = alt
    if o.get("ext", 3):
        xring(a, o)
    if o.get("norm", False):
        a = normearly(a, o)
    if o.get("fb"):
        a = rotate(a, o)
    return a


# normcross31.py


def finishnorm(a, o):
    end = a.index("bra_smsks PVLrow")
    b0, b1, b2, b3 = [i for i, t in enumerate(a[:end]) if t == "barrier"][-4:]
    p = a[b1 + 1 : b2]
    v = a[b2 + 1 : b3]
    m = o.get("move", 16)
    if m < 0:
        return a
    ps = p.index("sm_bperm_b32 r196, r207, 0x0, r212")
    grp = p[ps : ps + 4]
    assert all(t.startswith("sm_bperm_b32") for t in grp)
    del p[ps : ps + 4]
    fix = lambda r: 216 + 2 * (r - 196) if 196 <= r <= 199 else r
    grp = rename(grp, fix)
    j = p.index("PVLrest:")
    p[j:] = rename(p[j:], fix)
    pf = [v for v in v if v.startswith("pk_fma")][:m]
    assert len(pf) == m
    for inst in pf:
        v.remove(inst)
    # bperm into the live normalizer pair registers after the partial reductions.
    when = o.get("perm", 29)
    ins = [k for k, t in enumerate(p) if t.startswith("mma_")]
    assert p.index("mul_f32 r214, 0x3f317218, r213") < ins[when]
    src = {228: 216, 230: 218, 232: 220, 242: 222}
    pf = rename(pf, lambda r: src.get(r, r))
    # Issue under the top half of PV19; only the first four V pairs (m32..47)
    # contribute to destinations r0..r63.
    normal = [f"mov_b32 r{j + 1}, r{j}" for j in (216, 218, 220, 222)]
    j = ins[48]
    after = p[j:]
    for i in range(when + 3, when - 1, -1):
        p.insert(ins[i], grp[i - when])
    j += 4
    assert p[j:] == after
    w = sum(t.startswith("lds_b64_trans") for t in p[ins[when + 3] + 4 : j])
    ahead = o.get("ahead", 0)
    q = j
    if ahead:
        q = ins[48 - ahead] + 4
    assert p[q].startswith("mma_")
    w = sum(t.startswith("lds_b64_trans") for t in p[ins[when + 3] + 4 : q])
    out = p[:q] + [f"arrive bsmcnt({w})"]
    work = normal[:] if pf else []
    group = o.get("pg", 2)
    for i, t in enumerate(p[q:]):
        out.append(t)
        if t.startswith("mma_"):
            if work:
                out.append(work.pop(0))
            if q + i >= j and not work and pf:
                out += pf[:group]
                pf = pf[group:]
        elif t == "mov_b32 r255, r234" and pf:
            out += pf
            pf = []
    assert not pf
    return a[: b1 + 1] + out + ["barrier"] + v + a[b3:]


# cross231.py


def braid(a, s, n, o):
    ix = a.index("PVLrow:")
    k = a[ix + 1 : a.index("PVLAsteady:")]
    assert len(k) == 119 and k[-1] == "barrier"
    assert (
        k[23].startswith("lds_b64 r228")
        and k[33] == "arrive bsmcnt(4)"
        and k[74] == "arrive bsmcnt(8)"
    )
    first = [k[34 + 5 * j : 39 + 5 * j] for j in range(8)]
    second = [k[75 + 5 * j : 80 + 5 * j] for j in range(8)]
    # Reserve all the low destination registers, and r124 as the zero vector.
    # Compute three parts of the high quadrant independently of r0..51.
    hi = [v for e in first[4:7] + second[4:7] for v in e[:4]]
    vv = [e[4] for e in first[4:7] + second[4:7]]
    rem = first[:4] + first[7:] + second[:4] + second[7:]
    rest = [v for e in rem for v in e]
    assert len(hi) == 24
    p = k[:23]
    split = o.get("split", 5)
    t = o.get("where", 0)
    b, g, w = s[0]
    # Overlap first output BSM writes with the next global gather.
    if t == 0:
        p = (
            p[:split]
            + b
            + p[split:]
            + k[23:33]
            + ["arrive bsmcnt(8)"]
            + g
            + ["arrive bsmcnt(4)"]
        )
    elif t == 1:
        p = (
            p[:split]
            + b
            + p[split:]
            + ["arrive bsmcnt(0)"]
            + g
            + k[23:33]
            + ["arrive bsmcnt(4)"]
        )
    elif t == 2:
        p = (
            p[:split]
            + b
            + p[split:]
            + ["arrive bsmcnt(0)"]
            + g
            + k[23:33]
            + ["arrive bsmcnt(8)"]
            + w
        )
        if n == 2:
            p += s[1][0]
        p += ["arrive bsmcnt(8)" if n == 2 else "arrive bsmcnt(4)"]
    else:
        raise AssertionError
    if t < 2:
        p += hi[:8] + ["arrive bsmcnt(0)"] + w
    if n == 2:
        b, g, w = s[1]
        if t == 2:
            p += hi[:10] + ["arrive bsmcnt(0)"] + g + hi[10:] + ["arrive bsmcnt(0)"] + w
        else:
            p += (
                b
                + hi[8:16]
                + ["arrive bsmcnt(0)"]
                + g
                + hi[16:]
                + ["arrive bsmcnt(0)"]
                + w
            )
    elif t == 2:
        p += hi[:10] + ["arrive bsmcnt(0)"] + hi[10:]
    else:
        p += hi[8:]
    p += vv + rest
    defer = 4 * n if t < 2 else 4 * (n - 1)
    p += [
        "mov_b32 r255, r234",
        f"arrive gvmcnt({5 + defer})",
        "arrive bsmcnt(0)",
        "barrier",
    ]
    assert sorted(x for x in p if x.startswith("mma_")) == sorted(
        x for x in k if x.startswith("mma_")
    )
    return p


def lateparts(s, n):
    tail = []
    for part in range(2 - n, 2):
        before, get, put = store_quarter(1, part, {})
        put = migrate(put)
        ins = s.index(before[0])
        assert s[ins : ins + 4] == before
        a = s.index(get[0], ins)
        assert s[a : a + 4] == get
        b = s.index(put[0], a)
        assert s[b : b + 4] == put
        assert s[a - 1] == s[b - 1] == "arrive bsmcnt(0)"
        rem = s[ins + 4 : a - 1] + s[a + 4 : b - 1]
        assert all(t.startswith("lds_b64_trans") for t in rem)
        s[ins : b + 4] = rem
        tail.append((before, get, put))
    return tail


def lateout(a, o):
    end = a.index("bra_smsks PVLrow")
    start = max(i for i, v in enumerate(a[: end - 5]) if v == "barrier") + 1
    c = a[start:end]
    assert c[-6] == "arrive gvmcnt(21)" and c[-4] == "barrier"
    n = o.get("late", 2)
    s = lateparts(c, n)
    c[-6] = f"arrive gvmcnt({21 - 4 * n})"
    last = []
    for b, g, w in s:
        last += b + ["arrive bsmcnt(0)"] + g + ["arrive bsmcnt(0)"] + w
    tail = braid(a, s, n, o)
    assert a[end + 1 : end + 3] == ["arrive 0", "endk"]
    return (
        a[:start]
        + c
        + ["bra_smsks PVnext"]
        + last
        + ["arrive 0", "endk", "PVnext:"]
        + tail
        + ["bra PVLAsteady"]
        + a[end + 3 :]
    )


# normcross31.py


def ncode(o):
    a = finishnorm(xcode(o), o)
    if o.get("late"):
        a = lateout(a, o)
    return a


# plainQ31.py


def plainoutput(a):
    # Channel group g=(lane>>4). The vector pair order flips when g is odd.
    out = []
    n = 0
    for t in a:
        if t == "shr_b32 r42, 4, r56":
            out += [t, "and_b32 r45, 1, r42", "shl_add_u32 r42, 1, r42, r45"]
            n += 1
            continue
        if t == "xor_b32 r49, 32, r48":
            t = "xor_b32 r49, 8, r48"
        if t == "xor_b32 r51, 0x60, r48":
            t = "xor_b32 r51, 0x48, r48"
        out.append(t)
    assert n == 1
    return out


def plaininput(a, o):
    mode = o.get("source", 0)
    # First-row direct q loads. Add head*1024 + group*16 instead of lane*16.
    j = a.index("shl_add_u32 r2, 10, r1, r21")
    a[j : j + 1] = ["shl_add_u32 r28, 6, r23, r24", "shl_add_u32 r2, 10, r1, r28"]
    j = a.index("and_b32 r241, 0x7ff, r241")
    if mode:
        a[j:j] = [
            "and_b32 r241, 0x400, r241",
            "shl_add_u32 r28, 2, r23, r24",
            "shl_add_u32 r241, 4, r28, r241",
        ]
    if mode == 0:
        route = [
            "and_b32 r247, 15, r255",
            "and_b32 r253, 0x30, r255",
            "shr_b32 r253, 4, r253",
            "shl_add_u32 r247, 6, r247, r253",
        ]
    else:
        route = [
            "and_b32 r247, 60, r255",
            "and_b32 r253, 3, r255",
            "shl_add_u32 r247, 4, r247, r253",
        ]
    cnt = 0
    out = []
    inadv = False
    inside = False
    for op in a:
        if op == "and_b32 r247, 63, r255":
            out += route
            continue
        if op == "and_b32 r224, 4, r249":
            inadv = True
        if inadv and op == "shl_add_u32 r224, 8, r224, r247":
            op = "shl_add_u32 r224, 7, r224, r247"
        if inadv and re.match(r"add_u32 r22[4-7], 0x[0-9a-f]+, r224$", op):
            n = int(op.split(", ")[1], 0)
            assert n % 2048 == 0
            op = op.replace(hex(n), hex(n // 32768 * 32768 + n % 32768 // 2048 * 64))
        if op == "smov_b32 md, s19":
            inadv = False
        if op == "add_u32 r216, 0x0, r247" and mode:
            out += [
                "and_b32 r247, 0xffffc000, r247",
                "and_b32 r253, 0xf, r255",
                "shl_add_u32 r247, 10, r253, r247",
                "and_b32 r253, 0x30, r255",
                "add_u32 r247, r253, r247",
            ]
        m = re.fullmatch(r"add_u32 r(20[0-7]|21[6-9]|22[0-3]), (0x[0-9a-f]+), r247", op)
        if m:
            n = int(m[2], 0)
            assert n % 4096 == 0
            op = op.replace(m[2], hex(n // 32768 * 32768 + n % 32768 // 4096 * 128))
        if op.startswith("ldg_b128") and "s40," in op and "ret0_en" not in op:
            d = int(op.split()[1][1:-1]) // 4
            loc = 512 * (d % 2) + 64 * (d // 2 % 2)
            op = op.rsplit(", ", 1)[0] + f", {loc:#x}"
            cnt += 1
        out.append(op)
    assert cnt == 32 + (8 - o.get("share", 7)) * 4, cnt
    return out


# qbank31.py


def qbankinput(a, o):
    b = o.get("co", 2)
    assert b in (1, 2)
    # g = lane//16 in the QK consumers, and full packed panel byte address = head*64+g*16.
    # Physical slot = (head<<b)+(g&mask xor head>>(4-b))+(g>>b)<<(4+b).
    # Edge b=1 chooses two lanes per head, b=2 chooses four.
    mode = o.get("mixg", 1)
    m = (1 << b) - 1
    a = plaininput(a, dict(o, source=1))
    j = a.index("shl_add_u32 r28, 2, r23, r24")
    s = 4 - b
    f = ["shr_b32 r29, " + str(s) + ", r23"]
    if mode == 2:
        f += ["xor_b32 r29, r29, r23", f"and_b32 r29, {m}, r29"]
    elif mode == 3:
        f += ["xor_b32 r29, r29, r23", "and_b32 r29, 1, r29"]
    f += ["xor_b32 r29, r29, r24"]
    if b == 2:
        f += ["shl_add_u32 r28, 2, r23, r29"]
    else:
        f += [
            "and_b32 r28, 1, r29",
            "and_b32 r29, 2, r29",
            "shl_add_u32 r28, 1, r23, r28",
            "shl_add_u32 r28, 4, r29, r28",
        ]
    a[j : j + 1] = f
    s0 = [
        "and_b32 r247, 60, r255",
        "and_b32 r253, 3, r255",
        "shl_add_u32 r247, 4, r247, r253",
    ]
    headmask = 15 << b
    ss = [
        f"and_b32 r247, {headmask}, r255",
        "shr_b32 r252, 4, r255",
        "xor_b32 r253, r252, r255",
    ]
    if mode == 2:
        ss += [f"shr_b32 r252, {b}, r255", "xor_b32 r253, r252, r253"]
    elif mode == 3 and b == 2:
        ss += [
            f"shr_b32 r252, {b}, r255",
            "xor_b32 r253, r252, r253",
            "and_b32 r253, 1, r253",
            "and_b32 r252, 2, r255",
            "or_b32 r253, r253, r252",
        ]
    ss += [f"and_b32 r253, {m}, r253"]
    if b == 1:
        ss += [
            "and_b32 r252, 32, r255",
            "shr_b32 r252, 4, r252",
            "or_b32 r253, r253, r252",
        ]
    ss += [f"shl_add_u32 r247, {6 - b}, r247, r253"]
    for _ in range(2):
        swapone(a, s0, ss)
    return a


# v8stage31.py


def pairg(k, o):
    g = doubler(k, o)
    assert (
        g[1] == "shl_add_u32 r224, 10, r248, r246"
        or g[1] == "shl_add_u32 r224, 10, r247, r246"
    )
    a = []
    n = 0
    for t in g:
        if t.startswith(("add_u32 r226,", "add_u32 r227,")):
            continue
        if t.startswith("ldg_b128"):
            n += 1
        if t == "snop 0" and n in (1, 2):
            a += [f"add_u32 r{249 + n}, 0x200, r{249 + n}"]
            continue
        if t.startswith("ldg_b32"):
            # The pointer increment needs a gap even if no P loads were moved.
            a += ["snop 2"]
        a += rename([t], lambda r: 250 + r % 2 if r in range(224, 228) else r)
    return a + avaddr(k, o)


def flex(k, o):
    ns = o["rot"]
    assert sum(ns) <= 8 and all(0 < n <= 4 for n in ns)
    b = (k - 3) % 3
    n = ns[b]
    offs = sum(ns[:b])
    pool = p_regs[:]
    slot = [slot_tail(t, ns[t - 3]) for t in (3, 4, 5)]
    for w in range(3, k):
        j = (w - 3) % 3
        r = sum(ns[:j])
        e = r + ns[j]
        pool[r:e], slot[j] = slot[j], pool[r:e]
    ps = pool[offs : offs + n] + pool[:offs] + pool[offs + n :]
    v = slot[b]
    tail = slot_tail(k, n)
    out = ["mov_b32 r234, r255"] if k == 3 else []
    pf = []
    for ins in pvdepth(k, o, pairg(k, o))[1:-1]:
        if ins.startswith("lds_b64 "):
            r = int(ins.split()[1][1:-1])
            ins = ins.replace(f"r{r},", f"r{ps[p_regs.index(r)]},")
        if ins.startswith("mma_"):
            r1, r2 = [int(v.strip()[1:]) for v in ins.split(",")[1:3]]
            ins = (
                ins.split(",")[0]
                + f", r{v[tail.index(r1)] if r1 in tail else r1}, r{ps[p_regs.index(r2)]},"
                + ins.split(",")[-1]
            )
        if ins.startswith("lds_b64_trans"):
            r = int(ins.split()[1][1:-1])
            if r in tail:
                pf += [ins.replace(f"r{r},", f"r{ps[tail.index(r)]},")]
                continue
        out.append(ins)
    idx = [i for i, t in enumerate(out) if t.startswith("mma_")]
    assert len(pf) == n
    for j, t in reversed(list(enumerate(pf))):
        out.insert(idx[o["vp"] + j * o.get("apart", 0)], t)
    if k == 8:
        out += ["mov_b32 r255, r234"]
    return out + back(5)


def stage8(a, o):
    i = a.index("PVLAsteady:") + 1
    j = a.index("sadd_co_i32 s18, -1, s18", i)
    x = []
    for k in range(3, 9):
        x += flex(k, o)
    a[i:j] = x
    return a


# qshare31.py


def qblocks(o):
    n = o.get("share", 6)
    return list(range(8 - n, 8))


def qstage(k, pv, o):
    blocks = qblocks(o)
    panels = blocks[:4] if k == 17 else blocks[4:]
    if not panels:
        return []
    # rank%2 selects the group already encoded in r247. rank//2 selects the channel half.
    a = ["and_b32 r224, 4, r249", "shl_add_u32 r224, 8, r224, r247"]
    a += [
        f"add_u32 r{224 + j}, {2048 * i + (32768 if pv else 0):#x}, r224"
        for j, i in reversed(list(enumerate(panels)))
        if j or i or pv
    ]
    a += ["snop 4"]
    for j, i in enumerate(panels):
        dst = 28 + j if k == 17 else 14 + j
        a += [
            f"smov_b32 md, s{dst}",
            "snop 0",
            f"ldg_b128 r0, s40, r{224 + j}, 0x0 ret0_en bsm",
        ]
    return a + ["smov_b32 md, s19"]


def qstage_step(k, o):
    if k not in (17, 18, 19):
        return tailstep(k, o)
    blocks = qblocks(o)
    if k in (17, 18):
        addr = remap(k + 1, o)[0][:1] + avaddr(k, o)
        g = pgvm(1, o) if k == 18 else []
        qg = qstage(k, False, o) + g
        pg = qstage(k, True, o) + g
        q = weave(wq(k, o), qg, o.get("qr", 1))
        p = pvdepth(k, o, pg)
        return (
            addr
            + choose("D" + str(k), q, p, False)
            + back(o.get("f18", 4) if k == 18 else 0)
        )
    a = tailstep(19, o)
    for j, i in enumerate(blocks):
        for h in range(2):
            for d in range(2):
                t = i * 2 + h * 16 + d
                q = pload()[8 + t]
                off = j * 8192 + h * 4096 + d * 2048
                swapone(a, [q], [f"lds_b128 r{4 * t}, r241, {off:#x}"])
    n = o.get("f19", 4)
    swapone(
        a, [f"arrive gvmcnt({32 + n})"], [f"arrive gvmcnt({32 + n - 4 * len(blocks)})"]
    )
    return a


def qstage_start(o):
    a = altprogram(o, qstage_step)
    j = a.index("xor_b32 r242, 0x400, r241") + 1
    a[j:j] = ["and_b32 r241, 0x7ff, r241", "add_u32 r241, 0x10000, r241"]
    j = a.index("sadd_co_u32 s31, 0x16000, s20") + 1
    a[j:j] = ["sadd_co_u32 s14, 0x18000, s20", "sadd_co_u32 s15, 0x1a000, s20"]
    return a


# x31.py


def emit(ins):
    return "".join(
        t.strip() + "\n" if t.strip().endswith(":") else "\t" + t.strip() + "\n"
        for t in ins
        if t.strip()
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not pass -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path)
    check(ap.parse_args().out_dir)
