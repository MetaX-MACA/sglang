"""Node36 loopback PD performance profile. Call only on assigned idle devices."""

import argparse
import fcntl
import hashlib
from importlib.metadata import Distribution, version
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WEIGHTS = "/data_share/data_shared/DeepSeek-V4.1-Flash-1214"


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
    parser.add_argument("--chunk", type=int, choices=(4096, 8192, 16384, 32768, 49152), default=32768)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--natural", action="store_true", help="Disable simulated acceptance")
    parser.add_argument("--native-attention", action="store_true",
                        help="Use the S1 FlashMLA path for a Decode attribution run")
    parser.add_argument("--audit", action="store_true", help="Log selected routes for a separate untimed check")
    parser.add_argument("--prefix-cache", action="store_true",
                        help="Leave prefix sharing enabled, for real P requests only")
    parser.add_argument("--warm-fragments", action="store_true",
                        help="Warm tiny and SWA-sized tail chunks before CP8 readiness")
    parser.add_argument("--skip-middle", action="store_true",
                        help="Skip a bounded CP8 tail when the next chunk writes a complete window")
    parser.add_argument("--keep-packed-short", action="store_true",
                        help="Keep CP8 expert weights packed for eligible one-to-seven-row fragments")
    parser.add_argument("--dense-graphs", action="store_true",
                        help="Add intermediate per-rank Decode graph sizes to reduce padding")
    parser.add_argument("--no-draft-filter", action="store_true",
                        help="Load the full checkpoint in the draft worker as in the original S1")
    parser.add_argument("--aime-role", choices=("p1", "p2", "decode"),
                        help="Dedicated 32-device node36 AIME only. Enables natural acceptance.")
    args = parser.parse_args()
    cp8_options = args.skip_middle or args.warm_fragments or args.keep_packed_short
    # Keep these switches local to the chosen profile even when called
    # outside activate.sh from a shell with older experiments enabled.
    for name in (
        "DS41_FAST_INPUT_IDS", "DS41_BLOCKING_COPY_DONE", "DS41_C600U_DECODE_MLA",
        "DS41_DSPARK_MTP_SHARDS", "FLASHMLA_DIAG_EP", "AB_D_OBSERVE",
        "DS41_CP8_LOCAL_REPLAY", "DS41_CP8_IDLE_JOIN_MS", "DS41_CP8_BURST_GAP_MS",
        "DS41_CP8_SKIP_MIDDLE", "DS41_CP8_WARM_FRAGMENTS", "DS41_CP8_KEEP_PACKED_SHORT",
        "S1_STAGE_TRACE",
        "SGLANG_DSV41_ENGRAM_BROKER_SOCKET", "SGLANG_DSV41_ENGRAM_NUMA_NODES",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT", "MC_FORCE_TCP",
    ):
        os.environ.pop(name, None)

    profile = json.loads((HERE / "profile.json").read_text())[args.role]
    devices, hcas = profile["gpus"], profile["hcas"]
    d = args.role == "d"
    work = args.run.resolve()
    root = args.runtime.resolve()
    paths = [root / name for name in ("python", "extra")]
    if args.aime_role:
        if d != (args.aime_role == "decode"):
            parser.error("Mismatched AIME role")
        if (cp8_options or args.chunk != 32768
                or args.audit or args.dense_graphs or args.native_attention
                or args.no_draft_filter or args.model_path != WEIGHTS):
            parser.error("Use the real S1 PD configuration for AIME")
        args.natural = True
        args.prefix_cache = not d
        flags = profile["args"]
        flags[flags.index("--tokenizer-worker-num=1")] = "--tokenizer-worker-num=8"
        flags += ["--enable-metrics", "--enable-metrics-for-all-schedulers"]
        service = profile["env"]
        service["TOKENIZER_WORKER_NUM"] = "8"
        service["SGLANG_DSV4_PD_SWA_BUDGET_FIX"] = "1"
        if d:
            devices = [g + 8 for g in devices]
            hcas = ["mlx5_5", "mlx5_6"]
            flags[flags.index("--mem-fraction-static=0.80")] = "--mem-fraction-static=0.65"
            first = flags.index("--cuda-graph-bs-decode")
            last = flags.index("--disaggregation-mode=decode")
            flags[first:last] = ["--cuda-graph-max-bs-decode=32"]
        else:
            if args.aime_role == "p1":
                devices = [g - 8 for g in devices]
                hcas = ["mlx5_1"]
            broker = work.parent / "broker" / "store.sock"
            if not args.dry_run and not broker.is_socket():
                parser.error("Start the shared Engram broker first")
            service["SGLANG_DSV41_ENGRAM_BROKER_SOCKET"] = str(broker)
            # Use the broker's default physical placement. A per-thread
            # set_mempolicy request is not supported by the stock container.
            os.environ.pop("SGLANG_DSV41_ENGRAM_NUMA_NODES", None)
            flags[flags.index("--engram-config") + 1] = json.dumps({
                "placement": "cpu", "replication": "node_shared_per_rank"
            })
    if not all(p.is_dir() for p in paths):
        parser.error("Missing runtime components. Run prepare_runtime.py first.")
    if not 1024 <= args.port <= 64000:
        parser.error("Choose a non-privileged port below 64001")
    hca = work / "hca.json"
    visible = ",".join(map(str, devices))
    meta = json.loads((root / "runtime.json").read_text())
    for package, expected in meta.get("image_packages", {}).items():
        if version(package) != expected:
            parser.error(f"{package} differs from the build environment")
    if meta["role"] not in (args.role, "both"):
        parser.error("Runtime role mismatch")
    original = False
    if original and (args.native_attention or args.audit):
        parser.error("The original checkout does not support the candidate's route switches")
    for key in ("PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF","SGLANG_KV_CACHE_NON_EXPANDABLE"):
        os.environ.pop(key,None)
    env = profile["env"]
    if d and cp8_options:
        parser.error("The chunk options apply to Prefill only")
    if original and cp8_options:
        parser.error("The original checkout does not implement the chunk options")
    if args.prefix_cache and args.skip_middle:
        parser.error("--skip-middle requires cold requests without prefix sharing")
    if not d:
        env["DS41_CP8_SKIP_MIDDLE"] = str(int(args.skip_middle))
        env["DS41_CP8_WARM_FRAGMENTS"] = str(int(args.warm_fragments))
        env["DS41_CP8_KEEP_PACKED_SHORT"] = str(int(args.keep_packed_short))
    if args.dense_graphs:
        if not d:
            parser.error("--dense-graphs applies to Decode only")
        start = profile["args"].index("--cuda-graph-bs-decode") + 1
        end = start
        while end < len(profile["args"]) and profile["args"][end].isdigit():
            end += 1
        profile["args"][start:end] = list(map(str, (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)))
    if original or args.no_draft_filter:
        env["DS41_DSPARK_MTP_SHARDS"] = "0"
    if original:
        for name in ("DS41_FAST_INPUT_IDS", "DS41_BLOCKING_COPY_DONE", "DS41_C600U_DECODE_MLA"):
            env.pop(name, None)
    if args.audit:
        env["FLASHMLA_DIAGNOSTICS"] = "1"
        if d:
            env.update(FLASHMLA_DIAG_EP="1", AB_D_OBSERVE="1")
        else:
            env["DS41_PREFILL_AUDIT"] = "1"
    env["AB_ATTENTION_COMPARE"] = "0"
    if args.prefix_cache:
        if d:
            parser.error("--prefix-cache is a Prefill option")
        profile["args"].remove("--disable-radix-cache")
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
        env["MXSHMEM_HCA_LIST"] = ",".join(hcas)
        if args.native_attention:
            env["DS41_C600U_DECODE_MLA"] = "0"
    elif args.native_attention:
        parser.error("--native-attention controls Decode only")
    if args.natural:
        for key in ("SGLANG_SIMULATE_ACC_LEN", "SGLANG_SIMULATE_ACC_METHOD"):
            os.environ.pop(key, None)
            env.pop(key, None)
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
    if args.dry_run:
        print(json.dumps(launch, indent=2))
        return
    # node34 was verified only for standalone Decode using the same EP16
    # device order, NUMA placement and HCAs. Keep the other roles on node36.
    if launch["host"] != "node36" and not (
        launch["host"] == "node34" and d and not args.aime_role
    ):
        parser.error("Use node36 for all roles or node34 for standalone Decode")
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
    os.chdir(work)
    os.execve(cmd[0], cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()
