"""Single-device check for the optional INT8 verifier. Run from the staged S1 runtime."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import deep_gemm
import torch

from ds41_c600u_prefill.indexer import c600u_int8_score as score
from ds41_c600u_prefill.indexer.score import verify_scope
from sglang.kernels.ops.attention.dsv4 import index_logits
from sglang.srt.plugins import load_plugins


def score_call(*args, is_verify):
    def invoke(_, inputs):
        return index_logits.deep_gemm_fp4_paged_mqa_logits(*args, next_n=1)

    return verify_scope(invoke, None, SimpleNamespace(is_verify=is_verify))


def make_inputs(batch, limit):
    """Use the physical DeepGEMM page format and distinct causal positions."""
    n = 4 * batch
    width = (limit + 63) // 64
    p = torch.randperm(batch * width, device="cuda", dtype=torch.int32) + 1
    pages = p.reshape(batch, width).repeat_interleave(4, dim=0)
    cache = torch.empty((p.numel() + 1, 64 * 132), dtype=torch.int8, device="cuda")
    cache[:, :8192].random_(-90, 91)
    cache[:, 8192:].view(torch.float32).uniform_(0.0003, 0.13)
    cache[0].zero_()
    q = torch.randint(-100, 101, (n, 32, 128), dtype=torch.int8, device="cuda")
    weights = torch.randn((n, 32), device="cuda") * 0.0001
    lens = torch.arange(limit - 3, limit + 1, dtype=torch.int32, device="cuda").repeat(
        batch
    )
    return q, cache.view(-1, 64, 1, 132), weights, lens, pages


def run(batch, limit):
    q, kv, weights, lens, pages = make_inputs(batch, limit)
    initial = pages.clone()
    width = pages.size(1) * 64
    columns = torch.arange(width, device=q.device)
    graph = torch.cuda.CUDAGraph()

    def verify(old, new):
        mask = columns[None, :] < lens[:, None]
        if not torch.isfinite(new[mask]).all() or not torch.equal(new[mask], old[mask]):
            raise AssertionError((batch, limit, "INT8 valid score mismatch"))

    def measure(check_dispatch=False):
        sl = lens[:, None].contiguous()
        meta = deep_gemm.get_paged_mqa_logits_metadata(sl, 64, deep_gemm.get_num_sms())
        args = (q, kv, weights, lens, pages, meta, width)
        gold = deep_gemm.int8_paged_mqa_logits(
            q[:, None], kv, weights, sl, pages, meta, width
        )
        if check_dispatch:
            with patch.object(
                score, "int8_paged_mqa_logits", wraps=score.int8_paged_mqa_logits
            ) as op:
                eager = score_call(*args, is_verify=False)
                if op.call_count:
                    raise AssertionError("Only verification may select the scorer")
                verify(gold, eager)
                fast = score_call(*args, is_verify=True)
                if op.call_count != 1:
                    raise AssertionError("Optional scorer was not selected")
                verify(gold, fast)
        return gold, args

    _, args = measure(True)
    with torch.cuda.graph(graph):
        result = score_call(*args, is_verify=True)
    valid = 0
    for step in range(5):
        if step == 1:
            # Partial sharing within each four-row group.
            pages[1::4].copy_(initial[1::4].roll(1, 0))
        elif step == 2:
            for j in range(4):
                pages[j::4].copy_(initial[j::4].roll(j, 0))
        elif step == 3:
            lens.random_(0, limit + 1)
            lens[:4] = torch.tensor(
                [0, 1, 63, 65], device=lens.device, dtype=lens.dtype
            )
            pages[
                torch.arange(pages.size(1), device=q.device)[None, :] * 64
                >= lens[:, None]
            ] = 0
        elif step == 4:
            lens[::3].zero_()
            pages[:, :3].copy_(initial[0, :3].clone().expand(pages.size(0), 3))
            q[1::5].zero_()
        gold, _ = measure()
        graph.replay()
        verify(gold, result)
        valid += int(lens.sum())
    return valid


def main():
    if (
        os.getenv("DS41_S1_INT8_SCORE") != "1"
        or os.getenv("SGLANG_DSV4_INDEX_CACHE_TYPE") != "int8"
    ):
        raise ValueError(
            "Set DS41_S1_INT8_SCORE=1 and SGLANG_DSV4_INDEX_CACHE_TYPE=int8"
        )
    if torch.cuda.device_count() != 1 or "C600-U" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select one free C600-U")
    torch.cuda.set_device(0)
    load_plugins()
    torch.manual_seed(1214)
    total = 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for bs, limit in (
            (1, 511),
            (5, 2051),
            (16, 51200),
            (32, 102400),
            (33, 102400),
            (48, 130048),
            (64, 100000),
            (32, 260096),
        ):
            total += run(bs, limit)
    stream.synchronize()
    print(f"PASS 8 shapes, 40 graph replays, {total} valid replay scores")


if __name__ == "__main__":
    main()
