"""A bounded, same-host read buffer for replicated Mooncake KV pages."""

import ctypes
import fcntl
import hashlib
import mmap
import os
import struct
import time
from contextlib import contextmanager
from pathlib import Path

_HEADER = struct.Struct("32sIQ")
_PUBLISHER = struct.Struct("Q")
_PAYLOAD_OFFSET = 4096
_SLOT_COUNT = 4
_SLOT_NUMA_NODES = (0, 2, 6, 7)
_NUMA_MASK_BITS = ctypes.sizeof(ctypes.c_ulong) * 8
_NUMA = ctypes.CDLL("libnuma.so.1", use_errno=True)
_NUMA.get_mempolicy.argtypes = [
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
    ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
]
_NUMA.set_mempolicy.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong,
]
_MPOL_DEFAULT, _MPOL_BIND, _MPOL_LOCAL = 0, 2, 4
_LOCK_WAIT_SECONDS = 1.0
_REUSE_NS = 5_000_000_000


@contextmanager
def _lock(fd, mode):
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    while True:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                yield False
                return
            time.sleep(0.0005)
    try:
        yield True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _fault_slot_on_node(fd, length, node):
    mode, nodes = ctypes.c_int(), ctypes.c_ulong()
    if _NUMA.get_mempolicy(
        ctypes.byref(mode), ctypes.byref(nodes), _NUMA_MASK_BITS, None, 0
    ):
        raise OSError(ctypes.get_errno(), "get_mempolicy")

    wanted = ctypes.c_ulong(1 << node)
    if _NUMA.set_mempolicy(_MPOL_BIND, ctypes.byref(wanted), _NUMA_MASK_BITS):
        raise OSError(ctypes.get_errno(), "set_mempolicy")
    try:
        os.posix_fallocate(fd, 0, length)
        with mmap.mmap(fd, length) as slot:
            for offset in range(0, length, mmap.PAGESIZE):
                slot[offset] = 0
    finally:
        old_mask = ctypes.byref(nodes) if mode.value not in (_MPOL_DEFAULT, _MPOL_LOCAL) else None
        if _NUMA.set_mempolicy(mode.value, old_mask, _NUMA_MASK_BITS if old_mask else 0):
            raise RuntimeError(f"Restoring the prefetch worker NUMA policy failed: {ctypes.get_errno()}")


class _Slot:
    def __init__(self, filename, length, *, numa_node=None):
        fd = os.open(filename, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            existing = os.fstat(fd).st_size
            if existing == 0:
                with _lock(fd, fcntl.LOCK_EX) as locked:
                    if not locked:
                        raise TimeoutError("Timed out opening shared Store buffer")
                    existing = os.fstat(fd).st_size
                    if existing == 0:
                        if numa_node is None:
                            os.ftruncate(fd, length)
                        else:
                            try:
                                _fault_slot_on_node(fd, length, numa_node)
                            except BaseException:
                                os.ftruncate(fd, 0)
                                raise
                        existing = length
            if existing != length:
                raise ValueError("Shared Store slot has a different size")
            self.buffer = mmap.mmap(fd, length)
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        self.length = length
        self.registered = False

    def close(self, store):
        if self.registered and store.unregister_buffer(self.ptr) != 0:
            return False
        self.buffer.close()
        os.close(self.fd)
        return True


class SharedMooncakeRead:
    """Share reads for the same request and object batch between local CP ranks."""

    def __init__(self, directory: str, model_group: str, max_payload: int):
        self.directory = Path(directory)
        self.group = model_group
        self.max_payload = max_payload
        self.slots = {}
        self.failed_slots = set()

    def read(
        self, store, request_id, keys, ptrs, sizes, *, batch_id=None, before_restore=None,
    ):
        # Prefetch passes no destinations and publishes whole shared batches only.
        object_count = len(keys)
        if (
            not request_id
            or object_count == 0
            or object_count % 2
            or (ptrs is not None and len(ptrs) != object_count)
            or len(sizes) != object_count
            or sum(sizes) > self.max_payload
        ):
            return None

        signature = hashlib.sha256("\0".join([request_id, *keys]).encode())
        signature.update(struct.pack(f"{object_count}Q", *sizes))
        digest = signature.digest()
        slot_seed = digest[0]
        if batch_id is not None:
            slot_seed = hashlib.sha256(request_id.encode()).digest()[0] + batch_id
        slot_id = slot_seed % _SLOT_COUNT
        if slot_id in self.failed_slots:
            return None
        slot = self.slots.get(slot_id)
        if slot is None:
            try:
                slot = _Slot(
                    self.directory / f"{self.group}-{slot_id}.bin",
                    self.max_payload + _PAYLOAD_OFFSET,
                    numa_node=_SLOT_NUMA_NODES[slot_id],
                )
            except TimeoutError:
                return None
            except (OSError, ValueError):
                self.failed_slots.add(slot_id)
                return None
            self.slots[slot_id] = slot

        page_count = object_count // 2
        sources = []
        address = slot.ptr + _PAYLOAD_OFFSET
        for size in sizes:
            sources.append(address)
            address += size

        def cached_prefix():
            saved_digest, hits, timestamp = _HEADER.unpack_from(slot.buffer)
            if (
                saved_digest == digest
                and hits <= page_count
                and 0 <= time.monotonic_ns() - timestamp <= _REUSE_NS
            ):
                return hits
            return None

        def restore(hits):
            if before_restore is not None and hits == page_count:
                publisher, = _PUBLISHER.unpack_from(slot.buffer, _HEADER.size)
                if publisher == os.getpid():
                    before_restore()
            if ptrs is None:
                return
            # The read records objects KV first and indexer second.
            for offset in (0, page_count):
                for index in range(offset, offset + hits):
                    ctypes.memmove(ptrs[index], sources[index], sizes[index])

        with _lock(slot.fd, fcntl.LOCK_SH) as locked:
            if not locked:
                return None
            hits = cached_prefix()
            if hits is not None:
                restore(hits)
                return hits, False

        with _lock(slot.fd, fcntl.LOCK_EX) as locked:
            if not locked:
                return None
            hits = cached_prefix()
            if hits is not None:
                restore(hits)
                return hits, False
            if not slot.registered:
                if store.register_buffer(slot.ptr, slot.length) != 0:
                    self.failed_slots.add(slot_id)
                    return None
                slot.registered = True
            _HEADER.pack_into(slot.buffer, 0, bytes(32), 0, 0)
            results = store.batch_get_into(keys, sources, sizes)
            if len(results) != object_count:
                return None
            hits = next(
                (
                    i
                    for i in range(page_count)
                    if results[i] != sizes[i]
                    or results[i + page_count] != sizes[i + page_count]
                ),
                page_count,
            )
            if ptrs is None and hits < page_count:
                # Let the normal demand read retry an incomplete prefetch.
                return 0, True
            if hits:
                _PUBLISHER.pack_into(slot.buffer, _HEADER.size, os.getpid())
                _HEADER.pack_into(slot.buffer, 0, digest, hits, time.monotonic_ns())
                restore(hits)
            return hits, True

    def close(self, store):
        for slot_id, slot in list(self.slots.items()):
            if slot.close(store):
                del self.slots[slot_id]
