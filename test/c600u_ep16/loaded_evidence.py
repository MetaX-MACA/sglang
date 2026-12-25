"""Per-rank proof of selected libraries and FP8 inputs, outside timed regions."""

import hashlib
import json
import os
from pathlib import Path


def batch_sizes(width):
    # The eight-shape check uses four verification rows per request.
    if width == 4:
        return (1, 2, 4, 8, 16, 32, 64, 128)
    if width == 6:
        return (1, 2, 4, 8, 16, 32)
    raise ValueError(f"Unsupported DSPARK verification width {width}")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def library(lib, expected_path, expected_digest):
    path = Path(os.fsdecode(lib._name)).resolve(strict=True)
    assert path == Path(expected_path).resolve(strict=True), (path, expected_path)
    value = digest(path.read_bytes())
    assert value == expected_digest, (path, value, expected_digest)
    return str(path), value


def make_local(runtime, rank, rows, plan_path, executed=None):
    path = Path(plan_path).resolve(strict=True)
    raw = path.read_bytes()
    bands = json.loads(raw)["bands"]
    cfg = next(z["profile"] for z in bands if rows <= z["through_rows"])
    selected = runtime.profiles.select(rows)
    instance = runtime.specialized.get(executed, runtime.bands[selected])
    assert instance.arena.grid == 28 * cfg["ctas_per_mp"]
    record = dict(rank=rank, grid=int(instance.arena.grid))
    override = None
    if executed in runtime.specialized:
        raw_widths = (path.parent / "row_kernels.json").read_bytes()
        override = json.loads(raw_widths)[str(executed)]
        record["row_kernels_sha256"] = digest(raw_widths)
    for role, lib in (("routed", instance.arena.lib), ("shared", instance.kernel.lib)):
        name, key = role + "_lib", role + "_sha256"
        filename, checksum = override or (cfg[name], cfg[key])
        target = (path.parent / filename).resolve()
        if override is None:
            assert getattr(selected, name) == str(target)
            assert getattr(selected, key) == checksum
        record[name], record[key] = library(lib, target, checksum)
    return dict(plan=str(path), plan_sha256=digest(raw), record=record)


def tensor_hash(x):
    import torch

    return digest(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
