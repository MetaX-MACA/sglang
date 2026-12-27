"""Node36 loopback PD performance profile. Call only on assigned idle devices."""

import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WEIGHTS = os.getenv("MODEL_PATH")


def require_idle(devices):
    status = subprocess.check_output(["mx-smi"], text=True, timeout=20)
    info = subprocess.check_output(["mx-smi", "--show-memory", "--show-usage"], text=True, timeout=20)
    if "Process:" not in status:
        raise RuntimeError("Unrecognized mx-smi output")
    used = {int(g) for g in re.findall(r"^\|\s*(\d+)\s+\d+\s+", status.split("Process:")[-1], re.M)}
    for gpu in devices:
        block = re.search(rf"GPU#{gpu}\s.*?(?=GPU#|\Z)", info, re.S)
        if block is None:
            raise RuntimeError(f"GPU {gpu} not found")
        if (gpu in used or int(re.search(r"vram used +: +(\d+)", block[0])[1]) >= 1150000
                or int(re.search(r"GPU +: +(\d+)", block[0])[1]) != 0):
            raise RuntimeError(f"GPU {gpu} busy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("role", choices=("d", "p"))
    parser.add_argument("run", type=Path, help="New output directory")
    parser.add_argument("--model-path", default=WEIGHTS)
    parser.add_argument("--port", type=int, default=28702)
    parser.add_argument("--worker", "--aime-role", choices=("p1", "p2", "decode"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.role == "d") != (args.worker == "decode"):
        parser.error("Worker and role mismatch")
    phase = os.environ["BASE_PHASE"]
    if phase not in ("short", "long", "fixed", "aime"):
        parser.error("Choose short, long, fixed or aime")
    args.chunk = 32768
    profile = json.loads((HERE / "profile.json").read_text())[args.role]
    devices, hcas = profile["gpus"], profile["hcas"]
    d = args.role == "d"
    work = args.run.resolve()
    root = args.runtime.resolve()
    meta = json.loads((root / "runtime.json").read_text())
    paths = [root / name for name in ("python", "extra")]
    env = profile["env"]
    if meta.get("fused"):
        if d:
            env["DS41_C600U_EP16"] = "1"
            indexer = os.environ.get("DS41_BENCH_INDEXER", "score4_topk")
            if indexer not in ("native", "score4_topk"):
                parser.error("DS41_BENCH_INDEXER must be native or score4_topk")
            if indexer == "score4_topk":
                paths.insert(0, root / "plugin")
                env.update(
                    SGLANG_PLUGINS="ds41_c600u_indexer",
                    SGLANG_DSV4_INDEX_CACHE_TYPE="int8",
                    SGLANG_TOPK_V2_MODE="1",
                    DS41_S1_INT8_SCORE="1",
                    DS41_S1_INDEX_TOPK="1",
                    DS41_INDEXER_AUDIT="1",
                )
        else:
            paths.insert(0, root / "plugin")
            env.update(
                SGLANG_PLUGINS="ds41_c600u_prefill",
                DS41_CP8_LOCAL_REPLAY="0",
                DS41_CP8_KEEP_PACKED_SHORT="1",
                DS41_CP8_IDLE_JOIN_MS="0",
                DS41_CP8_BURST_GAP_MS="0",
                DS41_PREFILL_AUDIT="0",
            )
    if phase == "aime":
        for key in ("SGLANG_SIMULATE_ACC_LEN", "SGLANG_SIMULATE_ACC_METHOD"):
            os.environ.pop(key, None)
            env.pop(key, None)
        env.pop("SGLANG_PD_FAKE_ENABLE_RADIX_CACHE", None)
        env.pop("MX_ENABLE_DSV41_SKIP_INTERMEDIATE_CHUNK_TAIL", None)
    if d:
        mem, bs, limit, dispatch = (("0.72", 32, 512, 128) if phase == "short"
                                    else ("0.85", 8, 128, 128))
        if phase == "aime":
            mem, bs, limit = "0.65", 32, 512
        if phase == "fixed" and "DS41_DONLY_100K_CAP" in os.environ:
            bs = int(os.environ["DS41_DONLY_100K_CAP"])
            if bs not in (64, 128):
                parser.error("100K Decode requires a per-rank cap of 64 or 128")
            mem = "0.65" if bs == 64 else "0.80"
            limit, dispatch = 16 * bs, 4 * bs
            if bs == 128 and os.environ.get("DS41_DONLY_SINGLE_GRAPH") == "1":
                profile["args"].append("--cuda-graph-bs-decode=128")
                mem = "0.791"
            params = profile["args"]
            params[params.index("--context-length=262144")] = "--context-length=131072"
        env["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] = str(dispatch)
        profile["args"].extend([f"--mem-fraction-static={mem}",
                                f"--max-running-requests={limit}",
                                f"--cuda-graph-max-bs-decode={bs}"])
    else:
        if args.worker == "p1":
            devices = [g - 8 for g in devices]
            hcas = ["mlx5_1"]
        broker = work.parent / "broker" / "store.sock"
        if not args.dry_run and not broker.is_socket():
            parser.error("Start the shared Engram broker first")
        env["SGLANG_DSV41_ENGRAM_BROKER_SOCKET"] = str(broker)
    if not all(p.is_dir() for p in paths):
        parser.error("Missing runtime components. Run stage.sh first.")
    if not 1024 <= args.port <= 64000:
        parser.error("Choose a non-privileged port below 64001")
    hca = work / "hca.json"
    visible = ",".join(map(str, devices))
    for package, expected in meta.get("image_packages", {}).items():
        if version(package) != expected:
            parser.error(f"{package} differs from the build environment")
    if meta["role"] not in (args.role, "both"):
        parser.error("Runtime role mismatch")
    for key in ("PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF","SGLANG_KV_CACHE_NON_EXPANDABLE"):
        os.environ.pop(key,None)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        CUDA_VISIBLE_DEVICES=visible, MACA_VISIBLE_DEVICES=visible,
        MCCL_IB_HCA=",".join(hcas), AB_RUN=str(work), DS41F_FAST_RUN=str(work),
        NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
    )
    for key, sub in (
        ("SGLANG_CACHE_DIR", ""), ("SGLANG_JIT_CACHE_DIR", "jit"),
        ("DG_JIT_CACHE_DIR", "dg"), ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("XDG_CACHE_HOME", ".cache"),
    ):
        env[key] = str(root / "cache" / sub)
    if d:
        mesh = Path(os.environ.get("MXMESH_DIR", "/workspace/mxmesh-6fc8e09-py310")).resolve(strict=True)
        env["MXMESH_DIR"] = str(mesh)
        env["PYTHONPATH"] = str(mesh) + os.pathsep + env["PYTHONPATH"]
        env["MXSHMEM_HCA_LIST"] = ",".join(hcas)
        # The SGLang CLI still selects deepep. Verify the compatibility entry point
        # and the extension in a fresh interpreter with the exact Decode paths.
        check = """
import inspect, json, os, torch, deep_ep, mxmesh, mxmesh_cpp
from pathlib import Path
from importlib.metadata import version
root = Path(os.environ["MXMESH_DIR"])
assert deep_ep.Buffer is mxmesh.Buffer
assert all(Path(m.__file__).resolve().is_relative_to(root) for m in (mxmesh, deep_ep, mxmesh_cpp))
assert version("mxmesh") == "1.0.0+git6fc8e09torch2.10"
assert "topk_weights" in inspect.signature(mxmesh.Buffer.low_latency_dispatch).parameters
print(json.dumps(dict(version=version("mxmesh"), entry=deep_ep.__file__, extension=mxmesh_cpp.__file__)))
"""
        mxmesh_info = json.loads(subprocess.check_output(
            [sys.executable, "-B", "-c", check], env={**os.environ, **env},
            cwd=mesh.parent, text=True, timeout=90,
        ).splitlines()[-1])
    cmd = [
        sys.executable, "-Bu", "-m", "sglang.launch_server",
        f"--model-path={args.model_path}", f"--port={args.port}",
        f"--dist-init-addr=127.0.0.1:{args.port + 120}",
        f"--disaggregation-ib-device={hca if d else hcas[0]}",
        "--numa-node", *[str(g // 16) for g in devices],
        *profile["args"],
        f"--chunked-prefill-size={4096 if d else args.chunk}",
    ]
    if not d:
        cmd.extend([f"--max-prefill-tokens={args.chunk}",
                    f"--disaggregation-bootstrap-port={args.port + 240}"])
    launch = dict(cmd=cmd, env=env, runtime=meta, host=socket.gethostname(), time=time.time())
    if d:
        launch["mxmesh"] = mxmesh_info
    if args.dry_run:
        print(json.dumps(launch, indent=2))
        return
    if launch["host"] != "node36":
        parser.error("This device layout requires node36")
    if not (Path(args.model_path) / "config.json").is_file():
        parser.error("Missing checkpoint config")
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest.items():
        file = root / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime changed: {name}")
    for nic in hcas:
        if "ACTIVE" not in Path("/sys/class/infiniband", nic, "ports/1/state").read_text():
            parser.error(f"Inactive HCA {nic}")
    for offset in (0, 1, 2, 3, 100, 120, 240, 1000, 1120):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port + offset))
    # Retain per-device locks through exec in this namespace. Hardware
    # checks are also required since /tmp may be private to the container.
    for gpu in devices:
        for name in ("hey_pre_cp8", "hey_pd19"):
            fd = os.open(f"/tmp/{name}.{gpu}.lck", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(fd, True)
    require_idle(devices)
    time.sleep(2)
    require_idle(devices)
    work.mkdir(parents=True)
    for key in ("SGLANG_CACHE_DIR", "SGLANG_JIT_CACHE_DIR", "DG_JIT_CACHE_DIR",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    hca.write_text(json.dumps({i: hcas[i // 8] for i in range(len(devices))}))
    (work / "launch.json").write_text(json.dumps(launch, indent=2))
    if d:
        print("Verified MXMesh", mxmesh_info, flush=True)
    os.chdir(work)
    os.execve(cmd[0], cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
