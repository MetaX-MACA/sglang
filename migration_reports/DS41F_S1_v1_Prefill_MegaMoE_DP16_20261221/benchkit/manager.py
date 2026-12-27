"""Launch the node36 Base topology on an allocated, idle 32-device host.

All roles listen on loopback. The server owns its children until the manager
exits. One shared Engram broker backs the two CP8 Prefill replicas.
"""
import argparse
import errno
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from serve import HERE, require_idle


PORTS = {"p1": 21501, "p2": 23501, "decode": 25501, "router": 27501}
IP = "127.0.0.1"


def http(port, path, timeout=8):
    with urllib.request.urlopen(f"http://{IP}:{port}/{path}", timeout=timeout) as response:
        return response.read()


def router_ready():
    """The liveness endpoint may succeed before /workers has both P replicas."""
    try:
        status = json.loads(http(PORTS["router"], "readiness"))
        if (status.get("status") != "ready" or status.get("healthy_workers") != 3
                or status.get("total_workers") != 3):
            return False
        workers = json.loads(http(PORTS["router"], "workers"))["workers"]
    except (OSError, ValueError, KeyError):
        return False
    expected = {
        ("decode" if name == "decode" else "prefill", f"http://{IP}:{PORTS[name]}")
        for name in ("p1", "p2", "decode")
    }
    return len(workers) == 3 and {
        (w.get("worker_type"), w.get("url")) for w in workers
    } == expected


def ports_available():
    for name, port in PORTS.items():
        for offset in ((0, 100) if name == "router" else (0, 1, 2, 3, 100, 120, 240, 1000, 1120)):
            with socket.socket() as sock:
                sock.bind((IP, port + offset))


def serve(runtime, out):
    fixed = os.environ["BASE_PHASE"] == "fixed"
    # A preceding phase can leave loopback sockets in TIME_WAIT.
    deadline = time.monotonic() + 150
    while True:
        try:
            ports_available()
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise
            print(time.ctime(), "waiting for loopback ports", flush=True)
            time.sleep(5)
    require_idle(list(range(32)))
    broker = out / "broker"
    broker.mkdir(mode=0o700)
    store = broker / "store.sock"
    if len(os.fsencode(store)) >= 107:
        raise ValueError("Use a shorter run path for the Unix socket")
    (out / "ports.json").write_text(json.dumps(PORTS, indent=2))
    env = dict(os.environ)
    for name in ("SGLANG_SIMULATE_ACC_LEN", "SGLANG_SIMULATE_ACC_METHOD",
                 "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT", "SGLANG_DSV41_ENGRAM_BROKER_SOCKET",
                 "MC_FORCE_TCP", "WITH_NVIDIA_PEERMEM"):
        env.pop(name, None)
    env.update(NO_PROXY=IP + ",localhost", no_proxy=IP + ",localhost",
               MACA_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", SGLANG_PLUGINS="")
    children = {}

    def launch(name, argv, **kw):
        with (out / f"{name}.log").open("xb") as stream:
            p = subprocess.Popen(
                [sys.executable, "-Bu", *map(str, argv)],
                cwd=out, env={**env, **kw}, start_new_session=True,
                stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
        children[name] = p
        (out / f"{name}.pid").write_text(str(p.pid))
        print(time.ctime(), "started", name, p.pid, flush=True)

    def check():
        for name, p in children.items():
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited unexpectedly ({p.returncode})")
        if (out / "STOP").exists():
            raise KeyboardInterrupt

    def wait_for(predicate, timeout, description):
        stop = time.monotonic() + timeout
        while time.monotonic() < stop:
            check()
            if predicate():
                return
            time.sleep(1)
        raise TimeoutError(description)

    first_ready = None

    def ready():
        nonlocal first_ready
        for role in (("decode",) if fixed else ("p1", "p2", "decode")):
            if (out / f"{role}.server_info.json").is_file():
                continue
            started = (out / f"{role}.log").read_text(errors="ignore").count("The server is fired up")
            if not started:
                return False
            if fixed and "DS41_DONLY_100K_CAP" in os.environ:
                # A flush during concurrent tokenizer warmups can stall Decode.
                launch = json.loads((out / role / "launch.json").read_bytes())
                workers = next(int(a.split("=")[1]) for a in launch["cmd"] if a.startswith("--tokenizer-worker-num="))
                if started < workers:
                    if first_ready is None:
                        first_ready = time.monotonic()
                    if time.monotonic() - first_ready > 90:
                        raise TimeoutError(f"Only {started}/{workers} tokenizer workers ready")
                    return False
            info = json.loads(http(PORTS[role], "server_info", timeout=40))
            (out / f"{role}.server_info.json").write_text(json.dumps(info, indent=2))
            print(time.ctime(), role, "ready", flush=True)
        return True

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if not fixed:
            launch("broker", ["-m", "sglang.srt.layers.engram_sharing.broker", "serve",
                              "--socket", store, "--max-bytes", "225485783040"],
                   PYTHONPATH=str(runtime / "python"), DS41F_FAST_RUN=str(out))
            wait_for(store.is_socket, 100, "Engram broker")
        for name in (("decode",) if fixed else ("decode", "p1", "p2")):
            role = "d" if name == "decode" else "p"
            launch(name, [HERE / "serve.py", runtime, role, out / name, "--port", PORTS[name],
                          "--worker", name])
            if name == "p1":
                started = time.monotonic()
                wait_for(lambda: time.monotonic() >= started + 65, 80, "P1 head start")
        wait_for(ready, 4200, "Model initialization")
        if not fixed:
            router = ["-m", "sglang_router.launch_router", "--pd-disaggregation"]
            for name in ("p1", "p2"):
                port = PORTS[name]
                router.extend(["--prefill", f"http://{IP}:{port}", port + 240])
            launch("router", [*router, "--decode", f"http://{IP}:{PORTS['decode']}",
                              "--host", IP, "--port", PORTS["router"],
                              "--policy", "round_robin", "--prefill-policy", "round_robin",
                              "--max-concurrent-requests", -1, "--prometheus-host", IP,
                              "--prometheus-port", PORTS["router"] + 100,
                              "--request-timeout-secs", 7200])
            wait_for(router_ready, 350, "Router initialization")
        (out / "ready").write_text(str(time.time()))
        print(time.ctime(), "D ready" if fixed else "2P1D ready", flush=True)
        while True:
            check()
            time.sleep(3)
    except KeyboardInterrupt:
        print(time.ctime(), "stopping our services", flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # Keep the broker alive until its users have shut down.
        for broker_pass in (False, True):
            group = [p for k, p in children.items() if (k == "broker") == broker_pass]
            for p in group:
                if p.poll() is None:
                    p.terminate()
            end = time.monotonic() + (25 if broker_pass else 150)
            for p in group:
                try:
                    p.wait(timeout=max(1, end - time.monotonic()))
                except subprocess.TimeoutExpired:
                    if p.poll() is None and os.getpgid(p.pid) == p.pid:
                        os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=45)
        print(time.ctime(), "role exit codes", {k: p.returncode for k, p in children.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if socket.gethostname() != "node36":
        parser.error("The device map requires node36")
    args.out.mkdir(parents=True)
    serve(args.runtime.resolve(), args.out.resolve())
