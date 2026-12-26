"""CPU checks for the 2406 2P1D profiles and the EP16 build matrix."""

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "migration_reports/DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit"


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
        script = ROOT / "migration_reports/DS41F_Fused_Kernel/compare.py"
        require_indexer = runpy.run_path(str(script))["require_indexer"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            service = out / "service-fixed"
            (service / "decode").mkdir(parents=True)
            launch = service / "decode/launch.json"
            record = service / "kernels.json"
            counts = dict(
                ranks=16,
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
            for key in ("score4_dispatch", "topk_paged", "topk_bf16"):
                record.write_text(json.dumps({"decode": {**counts, key: 15}}))
                with self.assertRaises(ValueError):
                    require_indexer(out, "fixed")

    def test_pd_concurrency(self):
        compare = runpy.run_path(
            str(ROOT / "migration_reports/DS41F_Fused_Kernel/compare.py")
        )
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
