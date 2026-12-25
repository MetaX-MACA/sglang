"""Guard dense and numerical replay images with one uniform, pre-barrier early exit.
These variants read one additional int32 after the original 2048 padded
lengths. This is an internal contract, not a generic Rows entry point.
"""

import hashlib
from pathlib import Path
from functools import lru_cache
from .pd_lane31 import validate, mla31

# The parameter at byte 64 is the padded length pointer for Rows.
PREFIX = """	ldu_b64 s46, s0, 0x40
	arrive slcnt(0)
	mov_b32 r252, 0x2000
	snop 5
	ldg_b32 r252, s46, r252, 0x0
	arrive gvmcnt(0)
	rfl_b32 s58, r252
	snop 5
	scmp_ne_u32 0, s58
	snop 5
	bra_smsks LMaskRetry
	endk
LMaskRetry:
"""


def source(kind):
    if kind == "dense":
        from . import pd_knext31 as g

        mod, conf, sig, _ = g.IMAGES["b3n16x3"]
        assert mod == "pd_kmerge31"
        parent = g.full(conf)
        assert hashlib.sha256(parent.encode()).hexdigest() == sig
    else:
        assert kind in ("standard1", "standard16")
        f = Path(mla31.__file__).resolve().parent / "asm" / (kind + ".s")
        parent = f.read_text()
        record = mla31.metadata()["images"][kind]
        sig = hashlib.sha256(parent.encode()).hexdigest()
        assert sig in record.values(), (kind, sig, list(record))
    entry = "\t" + mla31.metadata()["symbol"] + ":"
    assert parent.count(entry) == 1
    a = parent.index(entry)
    b = parent.index("\n", a) + 1
    c = parent.index("\n", b) + 1
    assert "; %bb.0:" in parent[b:c]
    assert (
        "NumSTRegsForWarps/PEU: 62" in parent[c:]
        or "NumSTRegsForWarps/PEU: 64" in parent[c:]
    ), kind
    assert "LDenseOk" not in parent
    assert mla31.Params.hint.offset == 64
    pre = PREFIX.replace("scmp_ne_u32", "scmp_eq_u32").replace("LMaskRetry", "LDenseOk")
    return parent[:c] + pre + parent[c:]


@lru_cache(None)
def binary(dev, kind):
    record = mla31.metadata()["guards"][kind]
    return validate(source(kind), record["asm"], record["elf"], dev)
