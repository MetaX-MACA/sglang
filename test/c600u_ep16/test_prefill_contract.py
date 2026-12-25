"""CPU-only S1 CP8 guards. No installed SGLang or GPU is required."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "python"
PLUGIN = ROOT / "ds41_c600u_prefill_plugin" / "ds41_c600u_prefill"
DIAG = ROOT / "sglang/srt/flashmla_diag.py"


def module(name, **kwargs):
    m = types.ModuleType(name)
    vars(m).update(kwargs)
    return m


class Request:
    def __init__(self, length=64):
        self.input_ids = range(length)


class Socket:
    def __init__(self):
        self.queue = []


class Poller:
    def __init__(self):
        self.sockets = []

    def register(self, sock, _):
        self.sockets.append(sock)

    def poll(self, timeout):
        return [(sock, 1) for sock in self.sockets if sock.queue]


@contextlib.contextmanager
def hooks(**env):
    par = types.SimpleNamespace(
        pp_size=1,
        tp_size=8,
        attn_cp_size=8,
        attn_dp_size=1,
        attn_tp_rank=0,
        attn_cp_rank=0,
        dp_size=1,
    )
    schedule = types.SimpleNamespace(max_running_requests=32, chunked_prefill_size=4096)
    modules = {
        "zmq": module("zmq", Socket=Socket, Poller=Poller, POLLIN=1, NOBLOCK=2),
        "sglang": module("sglang"),
        "sglang.srt": module("srt", flashmla_diag=types.SimpleNamespace(PREFILL=False)),
        "sglang.srt.managers": module("managers"),
        "sglang.srt.managers.io_struct": module(
            "io_struct",
            TokenizedGenerateReqInput=Request,
            sock_recv=lambda s, f: s.queue.pop(0),
        ),
        "sglang.srt.runtime_context": module(
            "runtime_context",
            get_parallel=lambda: par,
            get_schedule=lambda: schedule,
            get_disagg=lambda: types.SimpleNamespace(disaggregation_mode="prefill"),
        ),
    }
    with patch.dict(sys.modules, modules), patch.dict(os.environ, env, clear=True):
        yield runpy.run_path(str(PLUGIN / "pd/prefill_requests.py")), par, schedule


class TestCP8(unittest.TestCase):
    def test_fragment_bounds_and_consumers(self):
        from types import SimpleNamespace as NS

        skip = runpy.run_path(str(PLUGIN / "pd/middle_chunk.py"))["can_skip_tail"]
        cfg = NS(
            disaggregation_mode="prefill",
            enable_prefill_cp=True,
            cp_strategy="interleave",
            enable_decoder_swa_bounded_replay=True,
            disable_radix_cache=True,
            enable_hierarchical_cache=False,
            enable_dynamic_chunking=False,
            enable_mixed_chunk=False,
            enable_two_batch_overlap=False,
            enable_return_hidden_states=False,
            cuda_graph_backend_prefill="disabled",
            schedule_policy="fcfs",
            page_size=256,
            swa_prefix_tails=128,
            chunked_prefill_size=16384,
        )
        par = NS(
            tp_size=8,
            attn_cp_size=8,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            moe_ep_size=1,
        )
        runner = NS(
            spec_algorithm=NS(is_dspark=lambda: True),
            server_args=cfg,
            is_draft_worker=False,
        )
        req = NS(extend_end=16384, prefix_len=0, output_ids=[])
        batch = NS(reqs=[req], return_logprob=False, return_hidden_states=False)
        args = "sglang.srt.arg_groups.model_override_base"
        with patch.dict(
            sys.modules, {args: module("overlay", resolved_view=lambda cfg: cfg)}
        ):
            for chunk in (4096, 8192, 16384, 32768, 49152):
                cfg.chunked_prefill_size = chunk
                req.extend_end, req.prefix_len = chunk * 3, chunk * 2
                for future in (0, 1, 127, 128, 511, 512, 513, 262144):
                    req.full_untruncated_fill_ids = range(req.extend_end + future)
                    self.assertEqual(skip(batch, runner, par), future >= 512)
            for name, obj, value in (
                ("return_hidden_states", batch, True),
                ("return_logprob", batch, True),
                ("reqs", batch, [req, req]),
                ("extend_end", req, req.extend_end - 1),
                ("prefix_len", req, 0),
                ("output_ids", req, [0]),
                ("disagg_decode_prefix_len", req, 4096),
                ("mm_inputs", req, object()),
                ("grammar", req, object()),
                ("return_routed_experts", req, True),
                ("is_retracted", req, True),
                ("page_size", cfg, 64),
                ("disable_radix_cache", cfg, False),
                ("enable_dynamic_chunking", cfg, True),
                ("enable_mixed_chunk", cfg, True),
                ("enable_two_batch_overlap", cfg, True),
                ("schedule_policy", cfg, "random"),
                ("cuda_graph_backend_prefill", cfg, "piecewise"),
                ("disaggregation_mode", cfg, "decode"),
                ("attn_cp_size", par, 4),
                ("is_draft_worker", runner, True),
            ):
                with (
                    self.subTest(name=name),
                    patch.object(obj, name, value, create=True),
                ):
                    self.assertFalse(skip(batch, runner, par))

    def test_fragment_warmup(self):
        backend = "sglang.srt.layers.attention.deepseek_v4_backend"
        with hooks(DS41_CP8_WARM_FRAGMENTS="1") as (api, _, _):
            with patch.dict(sys.modules, {backend: module("backend", SWA_WINDOW=128)}):
                lengths = api["warmup_lengths"]
                self.assertEqual(lengths(8192, 131072)[-2:], (8193, 8320))
                self.assertNotIn(8193, lengths(8192, 8193))
                self.assertNotIn(8320, lengths(8192, 8320))
                self.assertEqual(lengths(4096, 4096), (1024, 2051))
                self.assertEqual(lengths(-1, None), ())

    def test_mlp_restore_optional_output(self):
        import ast
        from types import SimpleNamespace as NS

        # Exercise the real S1 post-processing method without importing a
        # driver. It must unpad metadata even on KV-only steps.
        path = ROOT / "sglang/srt/model_executor/forward_batch_info.py"
        (method,) = (
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef)
            and node.name == "post_forward_mlp_sync_batch"
        )
        kind = NS(EAGLE_DRAFT_EXTEND=10)
        scope = {"LogitsProcessorOutput": object, "SpecInputType": kind}
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
            scope,
        )
        post = scope[method.name]
        mode = NS(
            is_decode=lambda: False,
            is_target_verify=lambda: False,
            is_idle=lambda: False,
            is_extend=lambda: True,
            is_draft_extend_v2=lambda: False,
        )
        for spec in (None, NS(spec_input_type=11)):
            for produce in (False, True):
                with self.subTest(spec=bool(spec), produce=produce):
                    b = NS(
                        _original_forward_mode=mode,
                        _original_batch_size=1,
                        _original_num_tokens=5,
                        batch_size=8,
                        spec_info=spec,
                        positions=list(range(8)),
                        seq_lens=[5, 0],
                        seq_lens_cpu=[5, 0],
                        req_pool_indices=[1, 0],
                        req_pool_indices_cpu=[1, 0],
                    )
                    out = NS(
                        cp8_kv_only=not produce,
                        next_token_logits=range(8) if produce else None,
                        hidden_states=range(8) if produce else None,
                        mm_input_embeds=None,
                        last_hidden_states=None,
                    )
                    post(b, out)
                    self.assertEqual(b.batch_size, 1)
                    if spec is None:
                        self.assertEqual(len(b.positions), 5)
                        self.assertEqual(b.seq_lens_cpu, [5])
                        self.assertEqual(b.req_pool_indices, [1])
                    expected = range(1 if spec else 5) if produce else None
                    self.assertEqual(out.next_token_logits, expected)
                    self.assertEqual(out.hidden_states, expected)

    def test_local_replay_output(self):
        called = []

        class Pieces:
            pass

        class Finalize:
            def __init__(self, output):
                self.output = output

            def complete(self, *, reduce):
                called.append((self.output, reduce))
                return tensor

        unpack = runpy.run_path(str(PLUGIN / "moe/replay_output.py"))["local_rows"]
        paths = {
            "sglang.srt.models.deepseek_common.moe_transport": module(
                "moe_transport", MoeFinalize=Finalize
            ),
            "sglang.srt.models.deepseek_v2": module("v2", MoEOutput=Pieces),
        }
        tensor = object()
        output = Pieces()
        with patch.dict(sys.modules, paths):
            self.assertIs(unpack(output), tensor)
            self.assertIs(unpack(tensor), tensor)
        self.assertEqual(called, [(output, False)])

    def test_hashes_and_signatures(self):
        plan = json.loads((PLUGIN / "payload.json").read_text())
        self.assertEqual(len(plan), 8)
        for name, record in plan.items():
            source = (ROOT / (name.replace(".", "/") + ".py")).read_text(
                encoding="utf-8"
            )
            self.assertEqual(
                hashlib.sha256(source.encode()).hexdigest(),
                record["native_sha256"],
                name,
            )
            compile(record["imports"] or "", name, "exec")
            for symbol, item in record["targets"].items():
                compile(item["source"], symbol, "exec")
        listed = (PLUGIN.parent / "plugin.sha256").read_text().splitlines()
        for row in listed:
            digest, path = row.split("  ", 1)
            self.assertEqual(
                hashlib.sha256((PLUGIN.parent / path).read_bytes()).hexdigest(),
                digest,
                path,
            )

    def test_diagnostics(self):
        for key in (
            "FLASHMLA_DIAG_EP",
            "DS41_PREFILL_AUDIT",
            "AB_D_OBSERVE",
            "AB_ATTENTION_COMPARE",
        ):
            for master in (False, True):
                with patch.dict(
                    os.environ,
                    {key: "1", "FLASHMLA_DIAGNOSTICS": str(int(master))},
                    clear=True,
                ):
                    flags = runpy.run_path(str(DIAG))
                self.assertEqual(
                    sum(flags[k] for k in ("PREFILL", "EP", "ROUTES", "COMPARE")),
                    int(master),
                )
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(
                runpy.run_path(str(ROOT / "sglang/srt/plugins/prefill.py"))["enabled"]()
            )

    def test_warmup(self):
        with hooks() as (api, _, _):
            lengths = api["warmup_lengths"]
            self.assertEqual(lengths(4096, 8192), (4096, 1024, 2051))
            self.assertEqual(lengths(16384, 262144), (4096, 1024, 2051, 16384, 32768))
            self.assertEqual(lengths(123, 16384), ())
        with self.assertRaises(ValueError), hooks(DS41_CP8_IDLE_JOIN_MS="100"):
            pass
        with hooks(DS41_CP8_IDLE_JOIN_MS="0") as (api, _, _):
            self.assertFalse(api["join_ms"])

    def test_order_and_budget(self):
        sock, rpc = Socket(), Socket()
        rcv = types.SimpleNamespace(
            get_last_batch=lambda: None,
            recv_limit_reached=lambda n: False,
            scripted_scheduler_hook=None,
            input_blocker=None,
            recv_from_tokenizer=sock,
            recv_from_rpc=rpc,
        )
        with hooks() as (api, par, schedule):
            join = api["join_requests"]
            req = [Request(), Request(4032), Request()]
            sock.queue = req[1:]
            pending = req[:1]
            par.tp_size = 4
            join(rcv, pending)
            self.assertEqual(pending, req[:1])
            par.tp_size = 8
            rpc.queue.append(object())
            join(rcv, pending)
            self.assertEqual(pending, req[:1])
            rpc.queue.clear()
            join(rcv, pending)
            self.assertEqual(pending, req[:2])
            self.assertEqual(sock.queue, req[2:])
            schedule.max_running_requests = 1
            join(rcv, req[:1])
            self.assertEqual(sock.queue, req[2:])
            schedule.max_running_requests = 32
            req[0].priority = 0
            join(rcv, req[:1])
            self.assertEqual(sock.queue, req[2:])


if __name__ == "__main__":
    unittest.main()
