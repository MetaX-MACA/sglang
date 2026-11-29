"""Read-only, process-local MACA view of one host-shared Engram shard."""

import ctypes
import hashlib
import json
import logging
import mmap
import os
import threading
import weakref
from contextlib import ExitStack

import torch

from .broker import ShardLease

LOG = logging.getLogger(__name__)
CHUNK = 8 * 1024 * 1024
_UNRELEASED = []


def rank_numa_nodes(config: str | None, tp_size: int, rank: int) -> tuple[int, ...]:
    """Return this rank's host-memory placement, or inherit the broker's policy."""
    if config is None:
        return ()
    mapping = json.loads(config)
    if not isinstance(mapping, list) or len(mapping) != tp_size:
        raise ValueError("SGLANG_DSV41_ENGRAM_NUMA_NODES needs one list per TP rank")
    for nodes in mapping:
        if (
            not isinstance(nodes, list)
            or not 1 <= len(nodes) <= 2
            or not all(type(node) is int and 0 <= node < 1024 for node in nodes)
            or len(set(nodes)) != len(nodes)
        ):
            raise ValueError("Expected one or two distinct NUMA node IDs per TP rank")
    return tuple(sorted(mapping[rank]))


def _unregister(device, address, mm, lease):
    # Keep the mapping and broker lease alive through device synchronization and unpin.
    try:
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            status = int(torch.cuda.cudart().cudaHostUnregister(address))
        if status:
            raise RuntimeError(f"cudaHostUnregister returned {status}")
    except Exception:
        _UNRELEASED.append((mm, lease))
        LOG.exception(
            "Unable to release Engram host registration; retaining lease until process exit"
        )
        return
    lease.close()


class SharedEngramShard:
    """Load a TP rank's rows once and register its sealed mapping in each worker."""

    layout = "node_shared_per_rank"

    def __init__(
        self,
        model_path: str,
        revision: str | None,
        layer: int,
        rank: int,
        tp_size: int,
        row_start: int,
        shapes: dict[str, tuple[int, int]],
        dtypes: dict[str, torch.dtype],
        block_size: int,
        socket_path: str | None,
        nodes: tuple[int, ...],
    ):
        if not socket_path or not os.path.isabs(socket_path):
            raise ValueError(
                "node_shared_per_rank requires an absolute SGLANG_DSV41_ENGRAM_BROKER_SOCKET"
            )
        self.socket_path = socket_path
        self.shapes = shapes
        self.dtypes = dtypes
        weight_rows, dim = shapes["weight"]
        self.offsets = {
            "weight": 0,
            "scale": weight_rows * dim * dtypes["weight"].itemsize,
        }
        self.nbytes = (
            self.offsets["scale"]
            + weight_rows * shapes["scale"][1] * dtypes["scale"].itemsize
        )
        if self.nbytes == 0:
            raise ValueError("Empty Engram shard")
        self.nodes = nodes
        self.key = {
            "format": 1,
            "checkpoint": os.path.realpath(model_path),
            "revision": revision,
            "layer": layer,
            "rank": rank,
            "tp_size": tp_size,
            "row_start": row_start,
            "rows": weight_rows,
            "dim": dim,
            "block_size": block_size,
            "weight_dtype": str(dtypes["weight"]),
            "scale_dtype": str(dtypes["scale"]),
        }
        self.lease: ShardLease | None = None
        self.device_ptr: int | None = None
        self.digests: dict[str, str] = {}
        self._lock = threading.Lock()
        self._failed = False

    def load(self, part: str, source: torch.Tensor) -> None:
        # The loader can invoke weight and scale callbacks on different threads.
        with self._lock:
            if self._failed or self.device_ptr is not None:
                raise RuntimeError(
                    f"Cannot reload an aborted or active immutable Engram shard {self.key}"
                )
            try:
                self._load_part(part, source)
            except BaseException:
                self._failed = True
                if self.lease is not None:
                    self.lease.close()
                raise

    def _load_part(self, part, source):
        if part in self.digests:
            raise RuntimeError(
                f"Duplicate load of immutable Engram {part}, key={self.key}"
            )
        if tuple(source.shape) != self.shapes[part]:
            raise ValueError(
                f"Unexpected {part} shape {tuple(source.shape)} != {self.shapes[part]}"
            )
        if self.lease is None:
            self.lease = ShardLease(
                self.socket_path,
                self.key,
                self.nbytes,
                self.nodes,
                defer_reader=True,
            )
        digest = hashlib.sha256()
        row_bytes = self.shapes[part][1] * self.dtypes[part].itemsize
        chunk_rows = max(1, CHUNK // row_bytes)
        for start in range(0, source.shape[0], chunk_rows):
            chunk = (
                source[start : start + chunk_rows]
                .detach()
                .to(device="cpu", dtype=self.dtypes[part])
                .contiguous()
                .view(torch.uint8)
            )
            data = memoryview(chunk.numpy()).cast("B")
            digest.update(data)
            if self.lease.writer:
                offset = self.offsets[part] + start * row_bytes
                while data:
                    count = os.pwrite(self.lease.fd, data, offset)
                    if count <= 0:
                        raise OSError("Short write to shared Engram shard")
                    offset += count
                    data = data[count:]
        self.digests[part] = digest.hexdigest()
        if len(self.digests) == 2 and self.lease.writer:
            self.lease.publish(self._combined_digest())

    def _combined_digest(self):
        return hashlib.sha256(
            json.dumps(self.digests, sort_keys=True).encode()
        ).hexdigest()

    def finish(self, embedding, label):
        with self._lock:
            if self._failed:
                raise RuntimeError(
                    f"{label}: cannot finish an aborted immutable Engram shard"
                )
            if self.device_ptr is not None:
                return
            try:
                with ExitStack() as rollback:
                    if self.lease is not None:
                        rollback.callback(self.lease.close)
                    self._finish(embedding, label, rollback)
            except BaseException:
                self._failed = True
                raise

    def _finish(self, embedding, label, rollback):
        if set(self.digests) != {"weight", "scale"}:
            raise RuntimeError(f"{label}: missing weight or scale for {self.key}")
        lease = self.lease
        lease.await_ready()
        if lease.digest != self._combined_digest():
            raise RuntimeError(
                f"{label}: checkpoint differs from shared shard, key={self.key}"
            )
        mm = mmap.mmap(
            lease.fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
        )
        # Verify the sealed bytes themselves against the checkpoint observed by this loader.
        for name in ("weight", "scale"):
            start = self.offsets[name]
            end = self.offsets["scale"] if name == "weight" else self.nbytes
            digest = hashlib.sha256()
            for offset in range(start, end, CHUNK):
                digest.update(memoryview(mm)[offset : min(end, offset + CHUNK)])
            if digest.hexdigest() != self.digests[name]:
                mm.close()
                raise RuntimeError(
                    f"{label}: immutable shared {name} bytes differ from checkpoint"
                )
        data = torch.frombuffer(mm, dtype=torch.uint8)
        addr = data.data_ptr()
        device = torch.cuda.current_device()
        cudart = torch.cuda.cudart()
        status = int(
            cudart.cudaHostRegister(addr, self.nbytes, 8)
        )  # cudaHostRegisterReadOnly
        if status:
            raise RuntimeError(
                f"{label}: MACA read-only host registration failed, status={status}"
            )
        # MACA can access this VMA now. The rollback must retain both the
        # mapping and the lease if unregistration cannot be confirmed.
        rollback.pop_all()
        rollback.callback(_unregister, device, addr, mm, lease)
        from sglang.srt.utils import load_library_fn

        get_ptr = load_library_fn(
            "libcuda.so",
            "cudaHostGetDevicePointer",
            argtypes=[ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint],
            restype=ctypes.c_int,
        )
        ptr = ctypes.c_void_p()
        err = int(get_ptr(ctypes.byref(ptr), ctypes.c_void_p(addr), 0))
        if err or ptr.value is None:
            raise RuntimeError(
                f"{label}: cudaHostGetDevicePointer failed, status={err}"
            )
        weight = (
            data[: self.offsets["scale"]]
            .view(self.dtypes["weight"])
            .view(self.shapes["weight"])
        )
        scale = (
            data[self.offsets["scale"] :]
            .view(self.dtypes["scale"])
            .view(self.shapes["scale"])
        )
        stat = os.fstat(lease.fd)
        from sglang.srt.layers.engram import _huge_pages_backing

        resident_kb, huge_kb = _huge_pages_backing(addr)
        LOG.info(
            "%s shared Engram layer=%d rank=%d inode=%s:%s nbytes=%d nodes=%s resident_kb=%d huge_kb=%d",
            label,
            self.key["layer"],
            self.key["rank"],
            stat.st_dev,
            stat.st_ino,
            self.nbytes,
            self.nodes,
            resident_kb,
            huge_kb,
        )
        old_weight = embedding.weight.data
        old_scale = embedding.scale.data
        embedding.weight.data = weight
        rollback.callback(setattr, embedding.weight, "data", old_weight)
        embedding.scale.data = scale
        rollback.callback(setattr, embedding.scale, "data", old_scale)
        release = weakref.finalize(embedding, _unregister, device, addr, mm, lease)
        rollback.callback(release.detach)
        release.atexit = False
        self.mm = mm
        self.device_ptr = ptr.value
        rollback.pop_all()
