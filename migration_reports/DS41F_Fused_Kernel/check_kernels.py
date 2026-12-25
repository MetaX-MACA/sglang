"""Check the plugin, MXMesh and EP16 mappings of this deployment only."""

import argparse
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_bytes())


def snapshot(service, runtime, role):
    args = read(service / role / "launch.json")
    env = args["env"]
    d = role == "decode"
    if (
        args["runtime"] != read(runtime / "runtime.json")
        or not args["runtime"]["fused"]
    ):
        raise ValueError(f"Unexpected runtime for {role}")
    if d:
        assert env["DS41_C600U_EP16"] == "1"
        paths = dict(
            ep16=str(runtime / "python/sglang/srt/layers/moe/c600u_ep16/_build") + "/",
            mxmesh=env["MXMESH_DIR"] + "/mxmesh_cpp.",
        )
        pattern = rb" DP(\d+) TP\d+ EP\d+ PID(\d+)\]"
    else:
        assert env["SGLANG_PLUGINS"] == "ds41_c600u_prefill"
        root = runtime / "plugin/ds41_c600u_prefill"
        paths = dict(
            flashmla=str(root / "attn/flashmla/bin") + "/", moe=str(root / "moe") + "/"
        )
        pattern = rb" ATTN_CP(\d+) TP\d+ PID(\d+)\]"
    with (service / f"{role}.log").open("rb") as stream:
        workers = set(re.findall(pattern, stream.read(16 * 1024 * 1024)))
    counts = dict.fromkeys(paths, 0)
    ranks = set()
    for rank, pid in workers:
        proc = Path("/proc") / pid.decode()
        if not (proc / "maps").exists() or (proc / "cwd").resolve() != service / role:
            continue
        if rank in ranks:
            raise RuntimeError(f"Duplicate rank for {role}")
        ranks.add(rank)
        maps = (proc / "maps").read_text()
        for key, prefix in paths.items():
            counts[key] += int(prefix in maps)
    return {"ranks": len(ranks), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("service", type=Path)
    parser.add_argument("phase", choices=("aime", "short", "long", "fixed"))
    args = parser.parse_args()
    roles = ["decode"] if args.phase == "fixed" else ["p1", "p2", "decode"]
    results = {
        role: snapshot(args.service.resolve(), args.runtime.resolve(), role)
        for role in roles
    }
    print(results)
    (args.service / "kernels.json").write_text(json.dumps(results, indent=2) + "\n")
    for role, counts in results.items():
        for key, count in counts.items():
            if key == "moe" and args.phase == "aime":
                continue  # AIME prompts can be below the per-rank FFN threshold.
            if count != (16 if role == "decode" else 8):
                raise RuntimeError(f"Incomplete {role} coverage for {key}: {count}")


if __name__ == "__main__":
    main()
