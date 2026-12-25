"""Check W4A8 outputs using the FP8 inputs from a completed Decode grid."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from loaded_evidence import batch_sizes

RANKS = 16
WIDTH = 5120


def cases(folder, expected_layers, width):
    if (folder / "grid.rc").read_text().strip() != "0":
        raise RuntimeError("Integrated run did not complete successfully")
    data = {}
    for line in (folder / "integrated.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = layer, bs = row["layer"], row["bs"]
        contract = dict(
            ranks=list(range(RANKS)),
            rows=bs * width,
            activation="E4M3",
            scale="UE8M0x4",
            group_size=128,
        )
        if (
            key in data
            or bs not in batch_sizes(width)
            or not 0 <= layer < 40
            or row["input_mode"] != "boundary"
            or row.get("hash") is not False
            or row.get("fp8_contract") != contract
            or len(row["input_sha"]) != RANKS
        ):
            raise ValueError(f"Unexpected boundary input for {key}")
        data[key] = row["input_sha"]
    layers = expected_layers or sorted({layer for layer, bs in data})
    if (
        not layers
        or len(layers) != len(set(layers))
        or set(data) != {(layer, bs) for layer in layers for bs in batch_sizes(width)}
    ):
        raise ValueError("Expected all configured batches per selected layer")
    return layers, data


def read_tensor(torch, file, rows, digest=None):
    x = torch.load(file, map_location="cpu", weights_only=True)
    if (
        x.shape != (rows, WIDTH)
        or x.dtype != torch.bfloat16
        or not torch.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite [{rows}, {WIDTH}] BF16 in {file}")
    if digest is not None:
        raw = x.contiguous().view(torch.uint8).numpy().tobytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Gate SHA-256 mismatch in {file}")
    return x


def verify_layer(torch, reference, folder, layer, digests, width):
    # Flattening for each expert is independent of the batch. Combining
    # these rows avoids repeated reads and decodes of the layer's FP4 weights.
    gates = torch.stack(
        [
            torch.cat(
                [
                    read_tensor(
                        torch,
                        folder / f"gate-{layer}-{bs}-{rank}.pt",
                        bs * width,
                        digests[layer, bs][rank],
                    )
                    for bs in batch_sizes(width)
                ]
            )
            for rank in range(RANKS)
        ]
    )
    truth = reference(layer, gates)
    if truth.shape != gates.shape or not torch.isfinite(truth).all():
        raise RuntimeError(f"Invalid CPU reference at layer {layer}")
    del gates
    failed = []
    offset = 0
    for bs in batch_sizes(width):
        n = bs * width
        target = truth[:, offset : offset + n].float()
        offset += n
        y = torch.stack(
            [
                read_tensor(torch, folder / f"l{layer}-b{bs}-r{rank}.pt", n)
                for rank in range(RANKS)
            ]
        ).float()
        diff = (y - target).abs()
        bad = (diff > 0.02 + 0.02 * target.abs()).float().mean((1, 2))
        rel = diff.flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1).clamp_min(
            1e-9
        )
        if not torch.isfinite(rel).all():
            raise RuntimeError(f"Invalid error norm at layer {layer} BS{bs}")
        print(
            layer,
            bs,
            round(float(bad.max()) * 100, 6),
            round(float(rel.max()) * 100, 6),
            flush=True,
        )
        failed.extend((layer, bs, rank) for rank in range(RANKS) if bad[rank] >= 0.01)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("layers", nargs="?", help="Expected layer IDs, comma-separated")
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--dspark-block-size", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    width = args.dspark_block_size + 1
    expected = list(map(int, args.layers.split(","))) if args.layers else None
    layers, digests = cases(args.folder, expected, width)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from w4a8 import layer as evaluate

    failed = []
    with torch.inference_mode():
        for layer in layers:
            start = time.monotonic()
            failed.extend(
                verify_layer(torch, evaluate, args.folder, layer, digests, width)
            )
            print(
                f"layer {layer} CPU check {time.monotonic() - start:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    if failed:
        raise SystemExit(f"W4A8 failed (layer, BS, rank) {failed}")
    print(
        f"Boundary W4A8 passed {len(layers) * len(batch_sizes(width)) * RANKS} rank outputs",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
