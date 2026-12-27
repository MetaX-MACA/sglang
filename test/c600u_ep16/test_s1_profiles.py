"""CPU checks for the 2406 2P1D profiles and the EP16 build matrix."""

import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "migration_reports/DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit"


def report_module(name="compare"):
    report = ROOT / "migration_reports/DS41F_Fused_Kernel"
    with patch.object(sys, "path", [str(report), *sys.path]):
        return runpy.run_path(str(report / f"{name}.py"))


def plan(worker, phase, *, fused=True, indexer=None):
    d = worker == "decode"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for name in ("python", "extra", "plugin", "mesh"):
            (base / name).mkdir()
        (base / "runtime.json").write_text(json.dumps({"role": "both", "fused": fused}))
        env = dict(BASE_PHASE=phase, MXMESH_DIR=str(base / "mesh"), MODEL_PATH="model")
        args = [
            str(KIT / "serve.py"),
            tmp,
            "d" if d else "p",
            str(base / worker),
            "--worker",
            worker,
            "--dry-run",
        ]
        stdout = io.StringIO()
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "argv", args),
            patch("subprocess.check_output", return_value="{}"),
            contextlib.redirect_stdout(stdout),
        ):
            if indexer is None:
                os.environ.pop("DS41_BENCH_INDEXER", None)
            else:
                os.environ["DS41_BENCH_INDEXER"] = indexer
            runpy.run_path(args[0], run_name="__main__")
        return json.loads(stdout.getvalue())


class TestProfiles(unittest.TestCase):
    def test_real_pd(self):
        for phase in ("short", "long", "aime"):
            devices = []
            for role in ("p1", "p2", "decode"):
                launch = plan(role, phase)
                env, args = launch["env"], launch["cmd"]
                devices.extend(map(int, env["MACA_VISIBLE_DEVICES"].split(",")))
                self.assertEqual(env["MACA_EXT_DIRECT_DISPATCH"], "1")
                self.assertIn("--speculative-num-draft-tokens=4", args)
                self.assertNotIn("--disable-overlap-schedule", args)
                if phase == "aime":
                    self.assertFalse(
                        any(k.startswith("SGLANG_SIMULATE_ACC") for k in env)
                    )
                else:
                    self.assertEqual(env["SGLANG_SIMULATE_ACC_LEN"], "3.25")
                if role == "decode":
                    self.assertEqual(env["DS41_C600U_EP16"], "1")
                    self.assertEqual(env["SGLANG_PLUGINS"], "ds41_c600u_indexer")
                    self.assertIn("--attn-dp-size=16", args)
                    self.assertNotIn("PYTORCH_ALLOC_CONF", env)
                    mem = {"aime": "0.65", "short": "0.72", "long": "0.85"}[phase]
                    self.assertIn(f"--mem-fraction-static={mem}", args)
                else:
                    self.assertEqual(env["SGLANG_PLUGINS"], "ds41_c600u_prefill")
                    self.assertEqual(env["DS41_CP8_KEEP_PACKED_SHORT"], "1")
                    self.assertEqual(env["DS41_CP8_IDLE_JOIN_MS"], "0")
                    self.assertIn("--chunked-prefill-size=32768", args)
                    self.assertIn("--max-prefill-tokens=32768", args)
            self.assertEqual(sorted(devices), list(range(32)))

    def test_default_score4_and_topk_only_on_fused_decode(self):
        for phase in ("aime", "short", "long", "fixed"):
            env = plan("decode", phase)["env"]
            self.assertEqual(env["SGLANG_PLUGINS"], "ds41_c600u_indexer")
            self.assertEqual(env["SGLANG_DSV4_INDEX_CACHE_TYPE"], "int8")
            self.assertEqual(env["DS41_C600U_EP16"], "1")
            self.assertEqual(env["DS41_S1_INT8_SCORE"], "1")
            self.assertEqual(env["DS41_S1_INDEX_TOPK"], "1")
            self.assertEqual(env["SGLANG_TOPK_V2_MODE"], "1")
            self.assertEqual(env["DS41_INDEXER_AUDIT"], "1")
            self.assertEqual(
                Path(env["PYTHONPATH"].split(os.pathsep)[1]).name, "plugin"
            )
        for worker, fused in (("p1", True), ("p2", True), ("decode", False)):
            env = plan(worker, "short", fused=fused)["env"]
            self.assertNotIn("DS41_S1_INT8_SCORE", env)
            self.assertNotIn("DS41_S1_INDEX_TOPK", env)
            self.assertEqual(
                env["SGLANG_PLUGINS"], "ds41_c600u_prefill" if fused else ""
            )

    def test_report_requires_both_plugins_on_every_rank(self):
        require_indexer = report_module()["require_indexer"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            service = out / "service-fixed"
            (service / "decode").mkdir(parents=True)
            launch = service / "decode/launch.json"
            record = service / "kernels.json"
            counts = dict(
                ranks=16,
                ep16=16,
                mxmesh=16,
                score4_library=16,
                score4_dispatch=16,
                topk_paged=16,
                topk_bf16=16,
            )
            record.write_text(json.dumps({"decode": counts}))
            launch.write_text(json.dumps(plan("decode", "fixed", indexer="native")))
            with self.assertRaises(ValueError):
                require_indexer(out, "fixed")
            launch.write_text(json.dumps(plan("decode", "fixed")))
            require_indexer(out, "fixed")
            for key in counts:
                record.write_text(json.dumps({"decode": {**counts, key: 15}}))
                with self.assertRaises(ValueError):
                    require_indexer(out, "fixed")

    def test_pd_concurrency(self):
        compare = report_module()
        metrics = dict(
            formal_window_seconds=3,
            d_running_request_seconds=4,
            d_running_peak=2,
            d_sample_errors=0,
            d_incomplete_rank_samples=0,
            d_samples=6,
        )
        # A completion and a simultaneous start keep the peak at two.
        events = [
            {"event": "end", "warmup": True},
            {"event": "start", "warmup": False},
            *[
                dict(event="end", warmup=False, success=True, start=a, end=b)
                for a, b in [(0, 2), (0, 1), (1, 3)]
            ],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            window = compare["pd_window"](path, metrics, 3, short=False)
            with self.assertRaises(ValueError):
                compare["pd_window"](path, metrics, 4, short=False)
            metrics["d_incomplete_rank_samples"] = 1
            with self.assertRaises(ValueError):
                compare["pd_window"](path, metrics, 3, short=False)
        other = dict(
            requests=3,
            formal_seconds=1,
            client_request_seconds=3,
            client_peak=3,
            d_request_seconds=1,
            d_peak=1,
        )
        self.assertEqual(window["client_peak"], 2)
        self.assertEqual(
            compare["pd_concurrency"]([window, other], 6),
            dict(client_mean=2.0, client_peak=3, d_mean=1.25, d_peak=2),
        )

    def test_prefill_refills_slots_and_checks_cache(self):
        profile = report_module("p_only")
        run_round = profile["run_round"]
        measure = profile["measure"]
        pending = 0
        peak = 0

        async def serve(session, url, payload, row, prefill):
            nonlocal pending, peak
            pending += 1
            peak = max(peak, pending)
            await asyncio.sleep(0)
            pending -= 1
            row["meta"] = dict(prompt_tokens=1024, completion_tokens=1, cached_tokens=0)
            return {"ttft_ms": (time.perf_counter() - row["start"]) * 1000}

        payloads = [dict(rid=str(i), input_ids=range(1024)) for i in range(8)]
        events = asyncio.run(run_round(None, serve, payloads, 2, 0))
        self.assertEqual(sorted(e["index"] for e in events), list(range(8)))
        self.assertEqual(peak, 2)
        self.assertEqual(measure(events, 2)["peak"], 2)
        with self.assertRaisesRegex(ValueError, "Invalid P-only response"):
            asyncio.run(run_round(None, serve, payloads, 2, 256))

    def test_prefill_uses_wall_time_and_measured_concurrency(self):
        profile = report_module()
        measure = report_module("p_only")["measure"]
        spans = [dict(start=a, first=b) for a, b in [(0, 1), (0, 2), (1, 3)]]
        self.assertEqual(measure(spans, 2), dict(seconds=3, request_seconds=5, peak=2))
        with self.assertRaises(ValueError):
            measure(spans, 3)

        data = []
        for length, slots, n in profile["cases"]("long"):
            # Unequal windows distinguish pooled throughput from a mean of rates.
            rounds = [
                dict(seconds=s, request_seconds=s * (slots - 0.25), peak=slots)
                for s in (8, 10, 12)
            ]
            data.append(
                dict(
                    length=length,
                    concurrency=slots,
                    n=3 * n,
                    cached_tokens=profile["prefix_size"](length),
                    input_digest="a" * 64,
                    rounds=rounds,
                    ttft_ms=10000 * (slots - 0.25) / n,
                    p99_ttft_ms=2000,
                )
            )
        result = profile["prefill_rows"](data, "long")["p-only", "64000 / C2"]
        self.assertEqual(result["client_mean"], 1.75)
        self.assertEqual(result["input_tps"], 64000 * 144 / 30)
        self.assertEqual(result["uncached_tps"], 6400 * 144 / 30)
        for key, value in (("ttft_ms", 100), ("cached_tokens", 0), ("n", 143)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                profile["prefill_rows"]([{**data[0], key: value}, *data[1:]], "long")

    def test_explicit_native_worker(self):
        env = plan("decode", "short", indexer="native")["env"]
        self.assertEqual(env["SGLANG_PLUGINS"], "")
        self.assertNotIn("DS41_S1_INT8_SCORE", env)
        self.assertNotIn("DS41_S1_INDEX_TOPK", env)

    def test_base_stays_native(self):
        for role in ("decode", "p1"):
            env = plan(role, "short", fused=False)["env"]
            self.assertEqual(env["SGLANG_PLUGINS"], "")
            self.assertNotIn("DS41_C600U_EP16", env)

    def test_fixed_bs(self):
        cmd = plan("decode", "fixed")["cmd"]
        self.assertIn("--max-running-requests=128", cmd)
        self.assertIn("--cuda-graph-max-bs-decode=8", cmd)

    def test_100k_decode(self):
        for cap, mem in [(64, "0.65"), (128, "0.80")]:
            with (
                self.subTest(cap=cap),
                patch.dict(os.environ, DS41_DONLY_100K_CAP=str(cap)),
            ):
                for fused in (True, False):
                    d = plan("decode", "fixed", fused=fused)
                    self.assertIn("--context-length=131072", d["cmd"])
                    self.assertIn(f"--max-running-requests={16 * cap}", d["cmd"])
                    self.assertIn(f"--cuda-graph-max-bs-decode={cap}", d["cmd"])
                    self.assertIn(f"--mem-fraction-static={mem}", d["cmd"])
                    self.assertEqual(
                        d["env"]["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"],
                        str(4 * cap),
                    )
                    self.assertEqual(
                        d["env"]["SGLANG_PLUGINS"],
                        "ds41_c600u_indexer" if fused else "",
                    )
                self.assertIn("--context-length=262144", plan("decode", "long")["cmd"])

    def test_100k_reserve_is_specific_to_bs128(self):
        with patch.dict(
            os.environ, DS41_DONLY_SINGLE_GRAPH="1", DS41_DONLY_100K_CAP="128"
        ):
            for fused in (True, False):
                cmd = plan("decode", "fixed", fused=fused)["cmd"]
                self.assertIn("--mem-fraction-static=0.791", cmd)
                self.assertIn("--cuda-graph-bs-decode=128", cmd)
                self.assertIn("--max-running-requests=2048", cmd)
            os.environ["DS41_DONLY_100K_CAP"] = "64"
            cmd = plan("decode", "fixed")["cmd"]
            self.assertIn("--mem-fraction-static=0.65", cmd)
            self.assertNotIn("--cuda-graph-bs-decode=128", cmd)

    def test_100k_oom_requires_failed_startup_and_release(self):
        check = report_module("compare_100k")["check_service"]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            service = run / "service-fixed"
            service.mkdir()
            (run / "fixed.rc").write_text("1")
            (run / "gpu-final-fixed.log").write_text("no process found")
            log = service / "decode.log"
            log.write_text("unrelated failure")
            with self.assertRaises(ValueError):
                check(run, "base", 128)
            log.write_text("Capture cuda graph failed: CUDA out of memory.")
            self.assertEqual(check(run, "base", 128), "graph_capture_oom")
            log.write_text(
                "Start of pd disaggregation warmup\ntorch.OutOfMemoryError: CUDA out of memory."
            )
            self.assertEqual(check(run, "base", 128, True), "warmup_oom")
            (service / "ready").touch()
            with self.assertRaises(ValueError):
                check(run, "base", 128)
            (service / "ready").unlink()
            with self.assertRaises(ValueError):
                check(run, "base", 64)
            (run / "gpu-final-fixed.log").write_text("still running")
            with self.assertRaises(ValueError):
                check(run, "base", 128)

    def test_100k_requires_full_plateau(self):
        check = report_module("compare_100k")["checked_round"]
        data = dict(
            errors=0,
            bs=8,
            rep=1,
            completed=128,
            ranks={str(r): 8 for r in range(16)},
            concurrency=dict(d_running_peak=128),
            fixed=dict(
                seconds=2, samples=6, min_delta=50, tokens=14000, output_tps=7000
            ),
            verify_tokens_per_step=3.25,
            e2e_tps=6800,
            ttft_ms=1000,
            tpot_ms=18,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(data))
            self.assertEqual(check(path, 8, 1)["system_tps"], 7000)
            for k, val in (
                ("seconds", 1),
                ("samples", 3),
                ("min_delta", 0),
                ("tokens", 1),
            ):
                with self.subTest(metric=k), self.assertRaises(ValueError):
                    path.write_text(
                        json.dumps({**data, "fixed": {**data["fixed"], k: val}})
                    )
                    check(path, 8, 1)

    def test_ep16_relay_build_flags(self):
        build = ROOT / "python/sglang/srt/layers/moe/c600u_ep16/build.py"
        compile_kernel = runpy.run_path(str(build))["build_kernel"]
        env = "DS41_EP16_MX_RELAY"
        flag = "-DDS41_EP16_MX_RELAY=1"

        def capture(argv, *, cwd, check):
            self.assertTrue(check)
            (Path(cwd) / argv[argv.index("-o") + 1]).touch()

        with (
            patch("subprocess.run", side_effect=capture) as compiler,
            patch.dict(os.environ),
        ):
            for kind, rows in (
                ("small", 4),
                ("small12", 8),
                ("large", 0),
                ("large", 16),
                ("large", 32),
                ("large", 64),
                ("large", 128),
                ("large", 512),
            ):
                for value in (None, "0", "1"):
                    if value is None:
                        os.environ.pop(env, None)
                    else:
                        os.environ[env] = value
                    with (
                        self.subTest(kind=kind, rows=rows, switch=value),
                        tempfile.TemporaryDirectory() as d,
                    ):
                        with contextlib.redirect_stdout(io.StringIO()):
                            compile_kernel(kind, 168, Path(d), rows)
                        args = compiler.call_args.args[0]
                        self.assertEqual(flag in args, value == "1" and kind == "large")
            os.environ[env] = "auto"
            with (
                self.assertRaisesRegex(ValueError, env),
                tempfile.TemporaryDirectory() as d,
            ):
                compile_kernel("large", 168, Path(d))
