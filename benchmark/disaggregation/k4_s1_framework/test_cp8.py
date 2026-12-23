"""Exercise the service functions with a local ZMQ socket and fake HTTP responses."""
import ast
import asyncio
import errno
import logging
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Dict, List, Union
from unittest.mock import patch

import aiohttp
import zmq

SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def load_functions(filename, names, env):
    tree = ast.parse((SRT / filename).read_text())
    tree.body = [
        fn for fn in tree.body
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name in names
    ]
    assert len(tree.body) == len(names)
    exec(compile(tree, filename, "exec"), env)


class CP8(unittest.TestCase):
    def setUp(self):
        self.par = NS(tp_size=8, pp_size=1, attn_cp_size=8, num_dp_ranks=1,
                      attn_tp_rank=0, attn_cp_rank=0)
        self.cfg = NS(chunked_prefill_size=16384, max_running_requests=32)
        self.env = dict(
            globals(), get_parallel=lambda: self.par, get_schedule=lambda: self.cfg,
            get_disagg=lambda: NS(disaggregation_mode="prefill"),
            TokenizedGenerateReqInput=NS, sock_recv=lambda s, flags: s.recv_pyobj(flags),
            _IDLE_JOIN_MS=5, _BURST_GAP_MS=2, _CP8_AUDIT=False,
            logger=logging.getLogger("cp8"),
            FAKE_BOOTSTRAP_HOST="2.2.2.2", envs=NS(MX_ENABLE_WARMUP_OUTPUT=NS(get=lambda: False)),
        )
        load_functions("managers/scheduler_components/request_receiver.py",
                       {"_idle_ms", "_join_idle_prefill"}, self.env)
        load_functions("entrypoints/http_server.py",
                       {"_send_disaggregation_warmup_requests"}, self.env)

    def test_receive(self):
        ctx = zmq.Context()
        rx, tx = ctx.socket(zmq.PAIR), ctx.socket(zmq.PAIR)
        rx.bind("inproc://cp8")
        tx.connect("inproc://cp8")
        try:
            r = NS(get_last_batch=lambda: None, recv_from_tokenizer=rx, recv_from_rpc=None,
                   scripted_scheduler_hook=None, input_blocker=None,
                   recv_limit_reached=lambda count: count >= 3)
            pending = [NS(input_ids=[1])]
            for i in [2, 3, 4]:
                tx.send_pyobj(NS(input_ids=[i]))
            self.par.attn_cp_size = 4
            self.env["_join_idle_prefill"](r, pending)
            self.assertEqual(len(pending), 1)
            self.par.attn_cp_size = 8
            self.env["_join_idle_prefill"](r, [NS(input_ids=range(64000))])
            self.env["_join_idle_prefill"](r, pending)
            self.assertEqual([x.input_ids[0] for x in pending], [1, 2, 3])
            self.assertEqual(rx.recv_pyobj(zmq.NOBLOCK).input_ids[0], 4)
        finally:
            rx.close(0)
            tx.close(0)
            ctx.term()

    def test_warmup(self):
        lengths = []

        class Session:
            def __init__(self, **kwargs):
                self.status = 200

            def post(self, url, json, **kwargs):
                self.length = len(json["input_ids"])
                lengths.append(self.length)
                return self

            async def read(self):
                return b""

            async def json(self):
                return {"meta_info": {"prompt_tokens": self.length, "completion_tokens": 1}}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        with patch.object(aiohttp, "ClientSession", Session):
            for flag in ("0", "1"):
                lengths.clear()
                with patch.dict(os.environ, DS41_P_WARMUP=flag):
                    fn = self.env["_send_disaggregation_warmup_requests"]
                    self.assertEqual(asyncio.run(fn(url="local", headers={}, ssl_verify=False, timeout=60)), [200])
                self.assertEqual(lengths, [4] if flag == "0" else [4, 4096, 1024, 2051, 16384, 32768])


if __name__ == "__main__":
    unittest.main()
