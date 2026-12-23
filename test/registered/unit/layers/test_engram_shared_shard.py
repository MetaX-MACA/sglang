import hashlib
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

if sys.platform == "linux":
    import fcntl

    import torch
    from sglang.srt.layers.engram_sharing import broker
    from sglang.srt.layers.engram_sharing.shard import (
        SharedEngramShard,
        rank_numa_nodes,
    )


@unittest.skipUnless(sys.platform == "linux", "requires Unix fd passing and memfd")
class TestShardLoader(unittest.TestCase):
    def test_embedding_uses_tp_row_range_only_when_enabled(self):
        from sglang.srt.layers import engram

        tp = SimpleNamespace(tp_rank=1, tp_size=3)
        cfg = engram.EngramConfig.from_dict({"placement": "cpu", "replication": "node_shared_per_rank"})
        with (
            patch.object(engram, "get_parallel", return_value=tp),
            patch.object(engram, "get_model", return_value=SimpleNamespace(model_path="/models/test", revision="v1")),
            patch.object(engram, "resolve_engram_config", return_value=cfg),
            patch.object(engram, "_is_maca", True),
            patch.object(engram, "_sorted_host_reads", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.dict(os.environ, {"SGLANG_DSV41_ENGRAM_BROKER_SOCKET": "/tmp/test/store.sock",
                                    "SGLANG_DSV41_ENGRAM_NUMA_NODES": "[[4],[0,2],[3]]"}),
        ):
            for packed in (False, True):
                embedding = engram.EngramEmbedding(11, 256, layer_id=4, column_bounds=(0, 11), mxfp4=packed)
                shard = embedding.shared_shard
                self.assertEqual((shard.key["row_start"], shard.key["rows"]), (3, 4))
                self.assertEqual(shard.nodes, (0, 2))
                width = 128 if packed else 256
                dtype = torch.uint8 if packed else torch.float32
                weights = torch.arange(11, dtype=dtype).view(11, 1).expand(-1, width)
                with patch.object(shard, "load") as load:
                    embedding.weight.weight_loader(embedding.weight, weights)
                name, local = load.call_args.args
                self.assertEqual(name, "weight")
                torch.testing.assert_close(local, weights[3:7])
                shard.device_ptr = 0x12340000
                self.assertEqual(embedding._table_ptrs(), (shard.device_ptr, shard.device_ptr + 4 * width))
            with self.assertRaises(ValueError):
                engram.EngramConfig.from_dict({"placement": "gpu", "replication": "node_shared_per_rank"})

    def test_placement_is_optional_and_indexed_by_tp_rank(self):
        self.assertEqual(rank_numa_nodes(None, 3, 1), ())
        self.assertEqual(rank_numa_nodes("[[4],[0,2],[3]]", 3, 1), (0, 2))
        for config in ("{}", "[[0]]", "[[0],[0,0],[1]]", "[[0],[true],[1]]"):
            with self.subTest(config=config), self.assertRaises(ValueError):
                rank_numa_nodes(config, 3, 0)

    def test_shared_loader_and_checkpoint_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock = str(Path(tmp) / "broker.sock")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    broker.__file__,
                    "serve",
                    "--socket",
                    sock,
                    "--max-bytes",
                    "65536",
                ]
            )
            try:
                deadline = time.monotonic() + 10
                while not Path(sock).is_socket():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        self.fail("broker failed to start")
                    time.sleep(0.01)

                def shard():
                    return SharedEngramShard(
                        model_path=tmp,
                        revision="v1",
                        layer=5,
                        rank=1,
                        tp_size=3,
                        row_start=2,
                        shapes={"weight": (2, 4), "scale": (2, 1)},
                        dtypes={"weight": torch.int8, "scale": torch.bfloat16},
                        block_size=4,
                        socket_path=sock,
                        nodes=(),
                    )

                weight = torch.arange(8, dtype=torch.int8).view(2, 4)
                scale = torch.ones((2, 1), dtype=torch.bfloat16)
                writer, reader, wrong = shard(), shard(), shard()
                writer.load("weight", weight)
                reader.load("scale", scale)
                reader.load("weight", weight)
                writer.load("scale", scale)
                try:
                    reader.lease.await_ready()
                    self.assertEqual(reader.lease.digest, reader._combined_digest())
                    self.assertTrue(
                        os.path.samestat(
                            os.fstat(writer.lease.fd), os.fstat(reader.lease.fd)
                        )
                    )
                    writer.lease.close()
                    expected = (
                        weight.numpy().tobytes()
                        + scale.view(torch.uint8).numpy().tobytes()
                    )
                    self.assertEqual(
                        os.pread(reader.lease.fd, len(expected), 0), expected
                    )
                    wrong.load("scale", scale + 1)
                    wrong.load("weight", weight)
                    with self.assertRaisesRegex(RuntimeError, "checkpoint differs"):
                        wrong.finish(None, "changed scale")
                    self.assertIsNone(wrong.lease.fd)
                finally:
                    writer.lease.close()
                    reader.lease.close()
                    if wrong.lease:
                        wrong.lease.close()
            finally:
                proc.terminate()
                proc.wait(timeout=10)


@unittest.skipUnless(sys.platform == "linux", "shared shards use Linux memfd seals")
class TestSharedEngramShard(unittest.TestCase):
    def setUp(self):
        self.data = bytes(range(16))
        self.broker = broker.Broker(2 * len(self.data))
        # Page placement needs a suitable NUMA host. Preserve the real memfd,
        # fd passing, publication, and locking paths in this CPU regression.
        placement = patch.object(broker, "_place_and_fault")
        placement.start()
        self.addCleanup(placement.stop)

    def connect(self, **key):
        client, server = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.settimeout(5)
        worker = threading.Thread(
            target=self.broker.handle, args=(server,), daemon=True
        )
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(client.close)
        broker._send(
            client,
            {
                "key": {"layer": 1, "rank": 0, "revision": "v1", **key},
                "size": len(self.data),
                "nodes": [0],
            },
        )
        return client

    def receive_fd(self, client, state):
        message, fd = broker._receive(client)
        self.assertEqual(message["state"], state)
        self.assertIsNotNone(fd)
        self.addCleanup(os.close, fd)
        return fd

    def test_reader_gets_same_sealed_shard_and_survives_writer_exit(self):
        writer = self.connect()
        writable = self.receive_fd(writer, "writer")
        reader = self.connect()
        self.assertEqual(broker._receive(reader), ({"state": "pending"}, None))
        os.pwrite(writable, self.data, 0)
        digest = hashlib.sha256(self.data).hexdigest()
        broker._send(writer, {"op": "publish", "digest": digest})
        published = self.receive_fd(writer, "ready")
        writer.close()
        broker._send(reader, {"op": "wait"})
        received = self.receive_fd(reader, "ready")
        self.assertTrue(os.path.samestat(os.fstat(published), os.fstat(received)))
        self.assertEqual(os.pread(received, len(self.data), 0), self.data)
        self.assertEqual(fcntl.fcntl(received, broker.F_GET_SEALS), broker.SEALS)
        with self.assertRaises(OSError):
            os.pwrite(writable, b"x", 0)

    def test_wrong_revision_cannot_attach_to_live_shard(self):
        self.receive_fd(self.connect(), "writer")
        wrong = self.connect(revision="v2")
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            broker._receive(wrong)

    def test_waiting_reader_rejects_unpublished_data(self):
        writer = self.connect()
        writable = self.receive_fd(writer, "writer")
        os.pwrite(writable, self.data[:4], 0)
        reader = self.connect()
        self.assertEqual(broker._receive(reader), ({"state": "pending"}, None))
        writer.close()
        broker._send(reader, {"op": "wait"})
        with self.assertRaisesRegex(RuntimeError, "before publishing"):
            broker._receive(reader)


if __name__ == "__main__":
    unittest.main()
