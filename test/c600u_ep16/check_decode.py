"""Exercise S1 Mega-mHC -> EP16 MoE with attached FP8 input. No server or attention.

Use precomputed activation rows at the attention boundary. Residual, pre/post
and combinations are seeded fixtures. FFN mHC, norm and MoE use checkpoint
weights. Check both DSPARK static verification and ordinary one-token decode.
"""

import ctypes
import dataclasses
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from layer_loader import ep16_runtime, load_native_layer, load_with_sync
import argparse
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    set_global_expert_location_metadata,
)
from sglang.srt.layers.moe.c600u_ep16 import runtime
from sglang.srt.layers.moe.c600u_ep16.mhc_input import MhcFp8, requested
from loaded_evidence import batch_sizes, make_local, tensor_hash

LAYER = 20
parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--samples", type=Path)
parser.add_argument("--dspark-block-size", type=int, choices=(3, 5), default=3)
args = parser.parse_args()
MODEL, OUT = args.model, args.output
OUT.mkdir(exist_ok=True, parents=True)
PLAN = Path(runtime.__file__).parent / "_build" / "profiles.json"
RANK = int(os.environ["LOCAL_RANK"])
DEVICE = torch.device("cuda", RANK)
SIZES = batch_sizes(args.dspark_block_size + 1)


class FFN:
    def __init__(self, moe, config):
        self.mlp = moe
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.rms_norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        names = json.loads((MODEL / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.hashes = {}

        def load(s):
            name = f"layers.{LAYER}." + s
            with safe_open(str(MODEL / names[name]), framework="pt", device="cpu") as f:
                t = f.get_tensor(name)
                self.hashes[s] = tensor_hash(t)
                return t.to(DEVICE)

        self.hc_ffn_fn = load("hc_ffn_fn")
        self.hc_ffn_scale = load("hc_ffn_scale")
        self.hc_ffn_base = load("hc_ffn_base")
        self.norm_weight = load("ffn_norm.weight").bfloat16()
        assert not moe.is_nextn and self.hc_mult == 4


def write(name, entry):
    if not RANK:
        with (OUT / name).open("a") as f:
            print(json.dumps(entry), file=f)


def check_handoff(h, rows):
    assert (
        h.gate.shape == h.values.shape == (rows, 5120)
        and h.gate.dtype == torch.bfloat16
    )
    assert h.values.dtype == torch.float8_e4m3fn and h.words.dtype == torch.int32
    assert h.words.shape == (rows, 40) and h.words.stride() == (
        1,
        ((rows + 3) // 4) * 4,
    )
    raw = h.gate.float().cpu().reshape(rows, 40, 128)
    exp = torch.ceil(torch.log2(raw.abs().amax(2).clamp_min(1e-4) / 448))
    want = (raw / exp.exp2().unsqueeze(2)).to(torch.float8_e4m3fn).reshape(rows, 5120)
    assert torch.equal(h.words.cpu(), (exp.int() + 127) * 0x01010101)
    assert torch.equal(h.values.cpu().view(torch.uint8), want.view(torch.uint8))


def diff(x, target):
    if not x.numel():
        return 0.0
    assert x.shape == target.shape and torch.isfinite(x).all()
    return float(
        (x.float() - target.float()).norm() / target.float().norm().clamp_min(1.0e-9)
    )


def exercise(layer, inputs, group, factor, bs):
    rows = factor * bs
    mode = ForwardMode.TARGET_VERIFY if factor > 1 else ForwardMode.DECODE
    torch.manual_seed(734 + RANK * 1000 + rows + factor * 193)
    ids = torch.zeros(rows, device=DEVICE, dtype=torch.int64)
    valid = torch.full((), rows, device=DEVICE, dtype=torch.int32)
    batch = ForwardBatch(
        forward_mode=mode,
        global_forward_mode=mode,
        dp_padding_mode=DpPaddingMode.MAX_LEN,
        batch_size=bs,
        input_ids=ids,
        req_pool_indices=None,
        seq_lens=None,
        out_cache_loc=None,
        seq_lens_sum=0,
        num_token_non_padded=valid,
        global_num_tokens_cpu=[rows] * 16,
        global_num_tokens_padded_cpu=[rows] * 16,
    )
    assert (
        requested(batch)
        and batch.moe_num_token_non_padded().data_ptr() == valid.data_ptr()
    )
    for other, expect in ((ForwardMode.EXTEND, False), (ForwardMode.IDLE, True)):
        assert (
            requested(dataclasses.replace(batch, global_forward_mode=other)) == expect
        )

    def rnd(*s):
        return torch.randn(*s, dtype=torch.float32, device=DEVICE)

    x = inputs[:rows].contiguous().clone()
    residual = rnd(rows, 4, 5120).bfloat16()
    pre = rnd(rows, 4).sigmoid()
    post = rnd(rows, 4).sigmoid()
    comb = rnd(rows, 4, 4).softmax(-1)
    from sglang.kernels.ops.layernorm.mhc_mega import mhc_mega_boundary_maca

    assert layer.mlp.use_c600u_megamoe

    def run():
        updated, gate, _, _, _, _ = mhc_mega_boundary_maca(
            x,
            residual,
            pre,
            post,
            comb,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            layer.norm_weight,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.rms_norm_eps,
            layer.hc_sinkhorn_iters,
            c600u_fp8=layer.mlp.use_c600u_megamoe,
        )
        layer.handoff = MhcFp8(gate, *gate._c600u_fp8)
        output = layer.mlp(
            gate, batch, input_ids=ids, input_ids_global=ids, leave_output_sum=True
        )
        return output, updated

    expected, post_expected = run()
    assert expected.shape == (rows, 5120) and expected.dtype == torch.bfloat16
    assert (
        post_expected.shape == (rows, 4, 5120) and post_expected.dtype == torch.bfloat16
    )
    expected, post_expected = expected.clone(), post_expected.clone()
    check_handoff(layer.handoff, rows)
    padded = runtime.band([rows] * 16, rows)
    rt = runtime._runtime
    bands = [rt.bands[rt.profiles.select(r)] for r in (4, 8, 16, 32, 64, 128)]
    assert len({b.kernel.binary_sha256 for b in bands}) == 3
    assert bands[2] is bands[3] is bands[4] is bands[5]
    assert len({b.arena.work.data_ptr() for b in bands}) == 3
    selected = rt.profiles.select(padded)
    executed = runtime.execution_rows([rows] * 16, padded, selected.dynamic_shared)
    if factor == 4:
        assert executed == rows, (bs, rows, executed)
    active = rt.specialized.get(executed, rt.bands[selected])
    arena = active.arena
    if factor == 4:
        variant = executed if executed <= 128 else 512
        assert Path(active.kernel.lib._name).parent.name == f"verify{variant}"
    assert arena.args.shape.tokens == executed
    sizes = (ctypes.c_size_t * 16)()
    assert arena.lib.mm_persistent_layout(ctypes.byref(arena.shape), sizes) == 0

    def status():
        return int(arena.work[sizes[2] : sizes[2] + 4].view(torch.int32).item())

    failure = status()
    if failure:
        arena.report_failure_state()
        raise RuntimeError((mode.name, bs, rows, RANK, failure))
    record = make_local(rt, RANK, padded, PLAN, executed)
    torch.cuda.synchronize()
    group.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, post_out = run()
    graph_handoff = layer.handoff
    torch.cuda.synchronize()
    group.barrier()
    graph.replay()
    check_handoff(layer.handoff, rows)
    assert (
        status() == 0
        and diff(out, expected) < 0.01
        and diff(post_out, post_expected) < 0.01
    )
    assert torch.isfinite(out).all() and torch.isfinite(post_out).all()
    record["gate"] = tensor_hash(layer.handoff.gate)
    record["fp8"] = tensor_hash(layer.handoff.values)
    record["scale"] = tensor_hash(layer.handoff.words)
    record["weights"] = layer.hashes
    ranks = group.all_gather_object(record)
    write(
        "grid-loaded.jsonl",
        dict(
            mode=mode.name,
            bs=bs,
            rows=rows,
            executed=executed,
            bucket=padded,
            ranks=ranks,
        ),
    )
    if factor > 1:
        torch.save(
            layer.handoff.gate.cpu().clone(), OUT / f"gate-{LAYER}-{bs}-{RANK}.pt"
        )
        torch.save(out.cpu().clone(), OUT / f"l{LAYER}-b{bs}-r{RANK}.pt")
        write(
            "integrated.jsonl",
            dict(
                layer=LAYER,
                bs=bs,
                input_mode="boundary",
                hash=False,
                input_sha=[v["gate"] for v in ranks],
                fp8_contract=dict(
                    ranks=list(range(16)),
                    rows=rows,
                    activation="E4M3",
                    scale="UE8M0x4",
                    group_size=128,
                ),
            ),
        )
    for size in range(1 if bs == 2 and factor == 4 else bs // 2 + 1, bs + 1):
        counts = [size, 0, 1] + [max(0, size - i) for i in range(3, 16)]
        n = counts[RANK] * factor
        valid.fill_(n)
        graph.replay()
        results = group.all_gather_object(
            (
                n,
                status(),
                diff(out[:n], expected[:n]),
                diff(post_out[:n], post_expected[:n]),
            )
        )
        assert [v[0] for v in results] == [factor * c for c in counts]
        assert all(v[1] == 0 and max(v[2:]) < 0.01 for v in results), results
        write(
            "grid-replay.jsonl",
            dict(
                mode=mode.name,
                bs=bs,
                size=size,
                rows=rows,
                padded=padded,
                ranks=results,
            ),
        )
    # Exercise a second input on the same captured graph, then restore all ranks.
    valid.fill_(rows)
    x.neg_()
    graph.replay()
    changed = out.clone()
    after = layer.handoff.gate.clone()
    assert (
        status() == 0
        and tensor_hash(after) != record["gate"]
        and not torch.equal(changed, expected)
    )
    check_handoff(layer.handoff, rows)
    alt, _ = run()
    assert status() == 0 and diff(changed, alt) < 0.01
    x.neg_()
    graph.replay()
    assert (
        status() == 0
        and diff(out, expected) < 0.01
        and tensor_hash(graph_handoff.gate) == record["gate"]
    )
    group.barrier()
    if RANK == 0:
        print("GRID PASS", mode.name, bs, rows, padded, flush=True)


def check_ep_watchdog(plan):
    """All serving specializations should respect the same build-time budget."""
    bands = [entry["profile"] for entry in json.loads(plan.read_text())["bands"]]
    rows = json.loads((plan.parent / "row_kernels.json").read_text())
    paths = {entry["routed_lib"] for entry in bands} | {
        name for name, _ in rows.values()
    }
    budgets = {}
    for name in sorted(paths):
        get_timeout = ctypes.CDLL(str(plan.parent / name)).mm_persistent_timeout_cycles
        get_timeout.argtypes = []
        get_timeout.restype = ctypes.c_ulonglong
        budgets[name] = get_timeout()
    assert len(set(budgets.values())) == 1 and all(budgets.values()), budgets
    return budgets


def main():
    torch.cuda.set_device(DEVICE)
    assert PLAN.is_file()
    if not RANK:
        print("EP16 service timeout cycles", check_ep_watchdog(PLAN), flush=True)
    with (
        ep16_runtime(MODEL, RANK, dspark_block_size=args.dspark_block_size) as (
            server,
            config,
            group,
        ),
        torch.inference_mode(),
        model_capture_mode(),
    ):
        set_global_expert_location_metadata(
            ExpertLocationMetadata.init_trivial(config, RANK)
        )
        moe = load_with_sync(
            load_native_layer, MODEL, DEVICE, config, server.load_format, LAYER
        )
        layer = FFN(moe, config.hf_text_config)
        assert moe.use_c600u_megamoe, (
            moe.config.model_type,
            server.disaggregation_mode,
        )
        if args.samples:
            sample = torch.load(
                args.samples / f"rank{RANK}.pt", map_location="cpu", weights_only=True
            )["inputs"][LAYER].to(DEVICE)
        else:
            torch.manual_seed(1200 + RANK)
            sample = torch.randn(
                max(SIZES) * (args.dspark_block_size + 1),
                5120,
                device=DEVICE,
                dtype=torch.bfloat16,
            )
        from sglang.srt.runtime_context import get_spec

        width = get_spec().speculative_num_draft_tokens
        assert width == args.dspark_block_size + 1
        if sample.ndim != 2 or sample.shape[1] != 5120 or not sample.shape[0]:
            raise ValueError("Expected a non-empty [rows, 5120] sample")
        if len(sample) < max(SIZES) * width:
            # Captured fixtures can be shorter than the 512-row validation case.
            sample = sample.repeat(
                (max(SIZES) * width + len(sample) - 1) // len(sample), 1
            )
        for factor in (width, 1):
            for size in SIZES:
                exercise(layer, sample, group, factor, size)
        group.barrier()
        if not RANK:
            print("GRID DONE", width, flush=True)


if __name__ == "__main__":
    main()
