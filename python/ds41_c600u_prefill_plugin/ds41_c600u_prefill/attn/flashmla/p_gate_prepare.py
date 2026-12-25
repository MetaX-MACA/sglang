"""Guard a validated masked image with one uniform, pre-barrier early exit.
This variant reads one additional int32 after the original 2048 padded
lengths. This is an internal contract, not a generic Rows entry point.
"""

import hashlib
from functools import lru_cache
from . import pd_kshape31 as shapes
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


def source():
    conf, sig, elf = shapes.IMAGES["b4c0d8"]
    parent = shapes.assembly(conf)
    assert hashlib.sha256(parent.encode()).hexdigest() == sig
    assert mla31.Params.hint.offset == 64 and "LMaskRetry" not in parent
    anchor = "\tand_b32 r255, 0x3ff, r0\n\tldu_b64 s2, s0, 0x78\n\tldu_b32 s5, s0, 0x0"
    assert anchor in parent
    a = parent.index(anchor)
    assert parent[a - 76 : a].strip().endswith("%v1")
    return parent[:a] + PREFIX + parent[a:]


@lru_cache(None)
def binary(dev):
    record = mla31.metadata()["guards"]["image"]
    return validate(source(), record["asm"], record["elf"], dev)
