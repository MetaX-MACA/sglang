"""Check effective SGLang worker settings before measuring the Base matrix."""
import json
import os
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


out = Path(sys.argv[1])
short = os.environ["BASE_PHASE"] == "short"
alloc = {"PYTORCH_ALLOC_CONF": "expandable_segments:True", "SGLANG_KV_CACHE_NON_EXPANDABLE": "1"}
workers = ("decode",) if os.environ["BASE_PHASE"] == "fixed" else ("p1", "p2", "decode")
for worker in workers:
    d = worker == "decode"
    launch = read(out / worker / "launch.json")
    env = launch["env"]
    if d:
        assert launch["mxmesh"]["version"] == "1.0.0+git6fc8e09torch2.10"
        assert env["PYTHONPATH"].split(os.pathsep)[0] == env["MXMESH_DIR"]
        print("Decode uses", launch["mxmesh"], flush=True)
    else:
        assert "MXMESH_DIR" not in env
    server = read(out / f"{worker}.server_info.json")
    args = server.get("server_args", server)
    expected = dict(disable_overlap_schedule=False, disable_radix_cache=d,
                    enable_hierarchical_cache=False, speculative_dspark_block_size=3,
                    speculative_num_draft_tokens=4, max_running_requests=(512 if short else 128) if d else 32)
    if not d:
        expected.update(chunked_prefill_size=32768, max_prefill_tokens=32768)
    else:
        expected.update(attn_dp_size=16, mem_fraction_static=0.72 if short else 0.85)
        if os.environ["BASE_PHASE"] == "fixed" and "DS41_DONLY_100K_CAP" in os.environ:
            cap = int(os.environ["DS41_DONLY_100K_CAP"])
            assert int(env["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"]) == cap * 4
            expected.update(max_running_requests=16 * cap, cuda_graph_max_bs_decode=cap,
                            context_length=131072, mem_fraction_static=0.65 if cap == 64 else 0.80,
                            kv_cache_dtype="fp8_e4m3", tp_size=16, ep_size=16)
            if cap == 128 and os.environ.get("DS41_DONLY_SINGLE_GRAPH") == "1":
                expected.update(mem_fraction_static=0.791, cuda_graph_bs_decode=[128])
    for name, value in expected.items():
        if args.get(name) != value:
            raise RuntimeError(f"{worker} {name} expected {value}, got {args.get(name)}")
    assert env["SGLANG_SIMULATE_ACC_LEN"] == "3.25" and env["SGLANG_SIMULATE_ACC_METHOD"] == "match-expected"
    assert env["SGLANG_FP8_32_TO_128_BLOCK"] == env["MX_ENABLE_DEEP_GEMM_OPS"] == "1"
    suffix = "wkv" if d else ""
    assert env["SGLANG_FP8_32_TO_128_SKIP"] == ",".join(f"mtp.{i}.attn.{suffix}" for i in range(3))
    for key, val in alloc.items():
        assert env.get(key) == (None if d else val) and key not in os.environ
    print(worker, "verified", expected, flush=True)
