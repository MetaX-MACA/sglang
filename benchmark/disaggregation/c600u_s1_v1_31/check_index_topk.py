"""Exercise the optional MACA paged and sparse selectors in one graph with changing rows.

Run in the S1 candidate environment with a single visible, idle C600-U.
Equal cutoff scores may be returned in any order in mode 1. Compare values
and separately check uniqueness, page translation, lengths and padding.
"""

import inspect
import os

import torch

from ds41_c600u_prefill.indexer import topk as plugin
from sglang.kernels.ops.attention.dsv4 import topk
from sglang.srt.plugins import load_plugins


def check(scores, lengths, table, out, valid_cols, page_size=64):
    n, cap = scores.shape
    k = out.shape[1]
    rank = torch.arange(k, device=scores.device)
    valid = rank[None, :] < lengths[:, None]
    assert (out[~valid] == -1).all().item()
    assert ((0 <= out[valid]) & (out[valid] < cap)).all().item()
    # Each row has an independent permutation of the physical KV pages.
    rev = torch.empty_like(table)
    pages = torch.arange(table.shape[1], dtype=table.dtype, device=table.device)
    rev.scatter_(1, table.long(), pages.expand_as(table))
    physical = out.long().clamp_min(0)
    logical = (
        rev.gather(1, physical // page_size).long() * page_size + physical % page_size
    )
    assert ((logical < lengths[:, None]) | ~valid).all().item()
    ids = logical.masked_fill(~valid, cap).sort(dim=1).values
    assert ((ids[:, 1:] != ids[:, :-1]) | (ids[:, 1:] == cap)).all().item()
    selected = scores.gather(1, logical).masked_fill(~valid, -torch.inf)
    expected = scores.masked_fill(~valid_cols, -torch.inf).topk(k, dim=1).values
    assert torch.equal(selected.sort(dim=1, descending=True).values, expected)
    return n * k


def run(rows, width, length, k):
    device = "cuda"
    scores = torch.zeros((rows, width), device=device)
    lengths = torch.full((rows,), length, device=device, dtype=torch.int32)
    table = torch.stack(
        [
            torch.randperm(width // 64, device=device, dtype=torch.int32)
            for _ in range(rows)
        ]
    )
    # The block selector writes untransformed indices. Use an identity
    # mapping only when checking the result in page units.
    raw = k == 2048
    if raw:
        table.copy_(
            torch.arange(width // 64, device=device, dtype=table.dtype).expand_as(table)
        )
    out = torch.empty((rows, k), device=device, dtype=torch.int32)
    col = torch.arange(width, device=device)
    plan = topk.plan_topk_v2(lengths)

    def select():
        topk.plan_topk_v2(lengths, out=plan)
        topk.topk_transform_paged_v2(
            scores, lengths, None if raw else table, out, 1 if raw else 64, plan
        )

    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        select()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        select()

    count = 0
    for j in range(16):
        lengths.fill_(length)
        lengths.sub_(torch.arange(rows, device=device, dtype=torch.int32) % 4)
        if not raw:
            table.copy_(table.roll(11, 1))
        scores.fill_(-1.25)
        if j == 1:
            scores.normal_()
        elif j == 2:
            scores.random_(-8, 8)
        elif j == 3:
            # Exactly k, k-1 and k+1 elements above the proposed threshold.
            scores[:, :k].uniform_(0.01, 2.00)
            scores[1::3, k - 1] = -1.25
            scores[2::3, k] = 2.5
        elif j == 4:
            # A long span of scores above the proposed threshold.
            scores[:, 600:1700].uniform_(0.5, 3.0)
        elif j == 5:
            # One lane owns more than four values above the repeated score.
            scores[:, 128:132] = 1
            scores[:, 4224:4228] = 2
        elif j == 6:
            scores.zero_()
            scores[:, length - 1000 : length].normal_()
            scores[::3, 6::2] = -0.0
        elif j == 7:
            scores.normal_()
            scores[::2].zero_()
            limits = lengths.new_tensor(
                [0, 1, 63, 64, 65, 511, 512, 513, 8192, 16384, 16385, 16387]
            )
            lengths[: limits.numel()].copy_(limits)
        elif j == 8:
            scores[:, 32:1626].uniform_(1.0001, 1.0003)
        elif j == 9:
            scores[:, 4224:7296].normal_()
        elif j == 10:
            # Strictly more than 2048 winners invokes the full histogram.
            scores[:, 4300:7399].uniform_(0.1, 1.0)
        elif j == 11:
            scores[:, 255:256] = 3.0
            scores[:, 3670:4670].uniform_(0.0, 0.25)
        elif j == 12:
            scores[:, 20:2068].uniform_(0.0, 3.0)
            scores[1::2, 1010:2010] = -1.25
        elif j in (13, 14, 15):
            # One or two outlying probes, or a false majority. Even when all
            # probes agree, the full scan must prove sufficient winners.
            q = lengths.long() >> 2
            row = torch.arange(rows, device=device)
            scores[row, q] = 7.0
            if j == 14:
                scores[row, q * 2] = 2.0
            if j == 15:
                scores[row, q * 2] = scores[row, q * 3] = 7.0
        if raw:
            # The block containing the most recent token must be present.
            scores.scatter_(1, (lengths.long() - 1).clamp_min(0)[:, None], torch.inf)
        valid = col[None, :] < lengths[:, None]
        scores.masked_fill_(~valid, 1.0e7)
        out.fill_(-2)
        graph.replay()
        count += check(scores, lengths, table, out, valid)
        if raw:
            assert ((out == lengths[:, None] - 1).any(1) | (lengths == 0)).all().item()
    return count


def run_sparse(width, k, page_size):
    rows = 128
    scores = torch.empty((rows, width), device="cuda", dtype=torch.bfloat16)
    col = torch.arange(width, device="cuda")
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    table = torch.stack(
        [
            torch.randperm(width // page_size, device="cuda", dtype=torch.int32)
            for _ in range(rows)
        ]
    )
    out = torch.empty((rows, k), device="cuda", dtype=torch.int32)

    def select():
        topk.topk_transform_bf16_small(scores, lengths, table, out, page_size)

    scores.zero_()
    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        select()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        select()
    count = 0
    for j in range(6):
        scores.normal_()
        if j == 1:
            scores.zero_()
        elif j == 2:
            scores[:, : width - 768] = 0
        elif j == 3:
            scores.copy_(-scores.abs() - 0.01)
        elif j == 4:
            scores.random_(-8, 8)
        else:
            scores[::3, ::8] = 0
        lengths.fill_(width)
        lengths.sub_(torch.arange(rows, device="cuda", dtype=torch.int32) % 47)
        limits = lengths.new_tensor([0, 1, 7, 8, 63, 64, 65, k - 1, k, k + 1, 4095])
        lengths[: limits.numel()].copy_(limits)
        table.copy_(table.roll(11, 1))
        valid = col[None, :] < lengths[:, None]
        scores.masked_fill_(~valid, 1.0e7)
        out.fill_(-2)
        graph.replay()
        count += check(scores.float(), lengths, table, out, valid, page_size)
    return count


def main():
    assert os.environ.get("DS41_S1_INDEX_TOPK") == "1"
    assert os.environ.get("SGLANG_TOPK_V2_MODE") == "1"
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    load_plugins()
    for target, hook in (
        (topk._jit_topk_v2_module, plugin.paged_module),
        (topk._jit_topk_bf16_small_module, plugin.bf16_module),
    ):
        if inspect.getclosurevars(target).nonlocals.get("hook") is not hook:
            raise RuntimeError("Set SGLANG_PLUGINS=ds41_c600u_indexer")
    torch.manual_seed(20261224)
    with torch.cuda.stream(torch.cuda.Stream()):
        total = sum(
            run(*case)
            for case in (
                (32, 32768, 17012, 512),
                (128, 131072, 102400, 512),
                (128, 262144, 260096, 512),
                (64, 32768, 12800, 2048),
                (128, 32768, 32512, 2048),
            )
        )
        total += sum(
            run_sparse(*case)
            for case in (
                (16384, 512, 8),
                (16384, 2048, 64),
                (4104, 512, 8),
            )
        )
    torch.cuda.synchronize()
    print(
        "PASS 98 token, block and sparse TopK graph replays,", total, "output positions"
    )


if __name__ == "__main__":
    main()
