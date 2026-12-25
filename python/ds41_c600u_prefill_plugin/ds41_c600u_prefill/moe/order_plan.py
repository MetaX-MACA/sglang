from collections import defaultdict
from itertools import permutations
import functools

import numpy as np

import torch


def bf16_bits(values):
    as_bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((as_bits + 32767 + ((as_bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_values(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def signatures(terms):
    probes, world = terms.shape
    candidates = np.array(
        [order for order in permutations(range(world)) if order[0] < order[1]]
    )
    acc = terms[:, candidates[:, 0]].T
    for i in range(1, world):
        acc = bf16_values(bf16_bits(acc + terms[:, candidates[:, i]].T))
    bits = bf16_bits(acc).reshape(len(candidates), probes)
    found = defaultdict(list)
    for order, signature in zip(candidates, bits):
        found[signature.tobytes()].append(order)
    return found


def signature_runs(tensor, probes):
    rows = tensor.view(-1, probes).view(torch.int16)
    starts = torch.cat(
        (
            rows.new_zeros(1, dtype=torch.int64),
            torch.nonzero((rows[1:] != rows[:-1]).any(dim=1)).flatten() + 1,
        )
    )
    signatures = rows.index_select(0, starts).cpu().numpy()
    return [(i * probes, v.tobytes()) for i, v in zip(starts.tolist(), signatures)]


@functools.lru_cache(1)
def patterns():

    rng = np.random.default_rng(91)
    probes = 128
    terms = rng.normal(0, 1, (probes, 8)).astype(np.float32)
    terms *= np.exp2(rng.integers(-3, 6, size=terms.shape)).astype(np.float32)
    terms = bf16_values(bf16_bits(terms))
    return terms, signatures(terms)


def calibrate(tp, work, rank):

    terms, lookup = patterns()
    probes = len(terms)
    elems = work.numel() // 8
    pattern = torch.from_numpy(terms[:, rank].copy()).to(
        device=work.device, dtype=work.dtype
    )
    work.view(-1, probes).copy_(pattern)
    bits = tp.all_reduce(work).view(-1).narrow(0, rank * elems, elems)
    runs = signature_runs(bits, probes)
    # Short CP8 reductions may sum adjacent rank pairs first. Match every
    # probe in this rank's entire slice before selecting read.cu's tree mode.
    if work.shape[0] < 8 * 512 and len(runs) == 1:
        pairs = bf16_values(bf16_bits(terms[:, 0::2] + terms[:, 1::2]))
        total = pairs[:, 0]
        for pair in pairs[:, 1:].T:
            total = bf16_values(bf16_bits(total + pair))
        if runs[0][1] == bf16_bits(total).tobytes():
            # block == 0 selects the fixed tree. The kernel ignores codes.
            return work.new_empty(1, dtype=torch.int32), 0, 1
    table = []
    starts = []
    for start, sig in runs:
        orders = lookup.get(sig, ())
        if len(orders) != 1:
            return None
        starts.append(start)
        table.append(orders[0])
    # Compact rank order in a single 24-bit word per contiguous run.
    codes = np.asarray(
        [sum(int(r) << (i * 3) for i, r in enumerate(order)) for order in table],
        dtype=np.int32,
    )
    block = min(
        512,
        int(np.gcd.reduce(starts + [elems]) & -int(np.gcd.reduce(starts + [elems]))),
    )
    offsets = np.arange(0, elems, block)
    lookup_index = np.searchsorted(starts, offsets, side="right") - 1
    return torch.from_numpy(codes[lookup_index]).to(work.device), block, len(runs)
