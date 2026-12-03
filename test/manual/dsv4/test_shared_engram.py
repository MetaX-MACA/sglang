"""Exercise the Engram host gather on two MACA devices without a full checkpoint."""

import gc
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers import engram
from sglang.srt.utils import is_maca


def _read_shared_rows(device, state, barrier):
    torch.cuda.set_device(device)
    parallel = SimpleNamespace(tp_rank=1, tp_size=3)
    model = SimpleNamespace(model_path=state, revision="test")
    with (
        patch.object(engram, "get_parallel", return_value=parallel),
        patch.object(engram, "get_model", return_value=model),
    ):
        embedding = engram.EngramEmbedding(11, 256, layer_id=4)
        weight = torch.arange(11, dtype=torch.float32).view(-1, 1).expand(11, 256)
        scale = torch.ones((11, embedding.scale.shape[1]), dtype=torch.float32)
        embedding.weight.weight_loader(embedding.weight, weight)
        embedding.scale.weight_loader(embedding.scale, scale)
        embedding.finish_load("test")
        ids = torch.tensor([2, 3, 5, 6, 7, 3], dtype=torch.int64, device="cuda")
        gathered = embedding._owned_rows(ids).cpu()
        expected = torch.tensor([0, 3, 5, 6, 0, 3], dtype=torch.bfloat16)
        torch.testing.assert_close(gathered, expected[:, None].expand_as(gathered))

        st = os.fstat(embedding.host_table.lease.fd)
        Path(state, f"identity-{device}").write_text(f"{st.st_dev}:{st.st_ino}")
        # Keep the first lease alive until both readers have finished.
        barrier.wait()
        lease = embedding.host_table.lease
        with torch.cuda.device(1 - device):
            del embedding
            gc.collect()
        if lease.fd is not None:
            raise AssertionError(
                "device unregistration did not release the shard lease"
            )


@unittest.skipUnless(
    is_maca() and torch.cuda.device_count() >= 2, "requires two MACA devices"
)
class TestCrossInstanceEngram(unittest.TestCase):
    def test_shared_fp8_gather(self):
        from sglang.srt.layers.engram_sharing import broker

        with tempfile.TemporaryDirectory() as state:
            socket_path = str(Path(state, "store.sock"))
            proc = subprocess.Popen(
                [
                    sys.executable,
                    broker.__file__,
                    "serve",
                    "--socket",
                    socket_path,
                    "--max-bytes",
                    "65536",
                ]
            )
            try:
                deadline = time.monotonic() + 10
                while not Path(socket_path).is_socket():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        self.fail("broker failed to start")
                    time.sleep(0.01)
                with patch.dict(
                    os.environ,
                    {
                        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "true",
                        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "node_shared_per_rank",
                        "SGLANG_DSV41_ENGRAM_BROKER_SOCKET": socket_path,
                    },
                ):
                    os.environ.pop("SGLANG_DSV41_ENGRAM_NUMA_NODES", None)
                    barrier = torch.multiprocessing.get_context("spawn").Barrier(
                        2, timeout=120
                    )
                    torch.multiprocessing.spawn(
                        _read_shared_rows, args=(state, barrier), nprocs=2
                    )
                self.assertEqual(
                    Path(state, "identity-0").read_text(),
                    Path(state, "identity-1").read_text(),
                )
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
