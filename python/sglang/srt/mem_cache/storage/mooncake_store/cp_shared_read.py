"""Same-host CP exchange for replicated, page-first MLA and DSA pools."""

import ctypes
import errno
import fcntl
import hashlib
import logging
import mmap
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

CP_SIZE = 4
BATCH_PAGES = 128
SLOT_PAGES = BATCH_PAGES // CP_SIZE
_ALL = (1 << CP_SIZE) - 1
_CONTROL = struct.Struct("<II")
_FRAME = struct.Struct("<Q32sIIII4I")
Frame = namedtuple(
    "Frame", "generation signature votes cancelled ready done hits0 hits1 hits2 hits3"
)
_FUTEX_SYSCALL = {"x86_64": 202, "aarch64": 98}
_FUTEX_WAIT, _FUTEX_WAKE = 0, 1
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long


class _Timespec(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_long), ("nanoseconds", ctypes.c_long)]


class _Mapping:
    def __init__(self, path, size, *, owner=False):
        flags = os.O_RDWR | os.O_NOFOLLOW
        self.fd = os.open(path, flags | (os.O_CREAT | os.O_EXCL if owner else 0), 0o600)
        self.buffer = None
        try:
            if owner:
                # The scheduler already applied the production NUMA policy.
                # The owner reserves and faults source pages before peers map them.
                os.posix_fallocate(self.fd, 0, size)
            if os.fstat(self.fd).st_size != size:
                raise ValueError(f"Incorrect CP shared mapping size for {path}")
            self.buffer = mmap.mmap(self.fd, size)
            self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
            self.size = size
            if owner:
                for offset in range(0, size, mmap.PAGESIZE):
                    self.buffer[offset] = 0
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _PeerFailed(RuntimeError):
    pass


@dataclass
class _BatchDiagnostics:
    # Local only. Lookahead can read a different generation concurrently.
    request_id: str
    pp: int
    rank: int
    generation: int
    page_start: int
    pages: int
    timeout_ns: int
    discard: bool = False
    slot_ns: int = 0
    worker_slot_ns: int = 0
    io_start: int = 0
    io_end: int = 0
    copy_ns: int = 0
    wait_ns: int = 0

    def context(self, now):
        start = self.io_start
        end = self.io_end
        io = "skipped" if end else "not_started"
        if start:
            io = f"{((end or now) - start) / 1e6:.3f}"
            if not end:
                io += "(in_progress)"
        return (
            f"rid={self.request_id} pp={self.pp} cp={self.rank} "
            f"generation={self.generation} page_start={self.page_start} pages={self.pages} "
            f"slot_ms={self.slot_ns / 1e6:.3f} worker_slot_ms={self.worker_slot_ns / 1e6:.3f} "
            f"store_ms={io} copy_ms={self.copy_ns / 1e6:.3f} wait_ms={self.wait_ns / 1e6:.3f}"
        )

    def record_wait(self, duration, slot, worker):
        if worker:
            self.worker_slot_ns += duration
        elif slot:
            self.slot_ns += duration
        else:
            self.wait_ns += duration

    def wait(self, control, seq, deadline, frame, *, slot=False, worker=False):
        start = time.monotonic_ns()
        try:
            control.wait(seq, deadline)
        except TimeoutError as exc:
            now = time.monotonic_ns()
            self.record_wait(now - start, slot, worker)
            if slot:
                stage = "WAIT_SLOT"
            elif frame.votes == _ALL:
                stage = "WAIT_READY"
            elif frame.ready == _ALL:
                stage = "WAIT_VOTE"
            else:
                stage = "WAIT_VOTE_AND_READY"

            def missing(mask):
                return [i for i in range(CP_SIZE) if not mask & (1 << i)]

            # Use the frame checked under the lock before sleeping. A peer may
            # already have aborted or reused the slot by the time we log.
            phase = f"DISCARD wait_stage={stage}" if self.discard else stage
            elapsed = now - deadline + self.timeout_ns
            exc.args = (
                f"{exc} stage={phase} source={'worker' if worker else 'consumer'} "
                f"{self.context(now)} timeout_ms={self.timeout_ns / 1e6:.3f} "
                f"elapsed_ms={elapsed / 1e6:.3f} last_seen_generation={frame.generation} "
                f"votes={frame.votes:04b} ready={frame.ready:04b} done={frame.done:04b} "
                f"missing_ready={missing(frame.ready)} missing_votes={missing(frame.votes)} "
                f"missing_done={missing(frame.done)} cancelled={bool(frame.cancelled)}",
            )
            raise
        self.record_wait(time.monotonic_ns() - start, slot, worker)


class _Control:
    def __init__(self, path, *, owner):
        if platform.machine() not in _FUTEX_SYSCALL:
            raise RuntimeError("CP shared read requires Linux x86_64 or aarch64")
        self.futex = _FUTEX_SYSCALL[platform.machine()]
        self.mapping = _Mapping(path, mmap.PAGESIZE, owner=owner)
        self.local_lock = threading.Lock()

    @contextmanager
    def locked(self):
        # flock serializes distinct open handles; the local lock also serializes
        # the Store worker and the consumer sharing this handle.
        with self.local_lock:
            fcntl.flock(self.mapping.fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self.mapping.fd, fcntl.LOCK_UN)

    @staticmethod
    def offset(generation):
        return _CONTROL.size + (generation % 2) * _FRAME.size

    def load(self, generation):
        return Frame._make(
            _FRAME.unpack_from(self.mapping.buffer, self.offset(generation))
        )

    def save(self, frame):
        _FRAME.pack_into(self.mapping.buffer, self.offset(frame.generation), *frame)
        self.changed()

    def changed(self, *, failed=False):
        seq, fatal = _CONTROL.unpack_from(self.mapping.buffer)
        _CONTROL.pack_into(
            self.mapping.buffer, 0, (seq + 1) & 0xFFFFFFFF, fatal or failed
        )

    def sequence(self):
        seq, fatal = _CONTROL.unpack_from(self.mapping.buffer)
        if fatal:
            raise _PeerFailed("A peer failed in the CP shared read")
        return seq

    def wake(self):
        _LIBC.syscall(
            self.futex,
            ctypes.c_void_p(self.mapping.ptr),
            _FUTEX_WAKE,
            CP_SIZE * 2,
            0,
            0,
            0,
        )

    def wait(self, seq, deadline):
        remaining = deadline - time.monotonic_ns()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for CP shared read")
        timeout = _Timespec(*divmod(remaining, 1_000_000_000))
        result = _LIBC.syscall(
            self.futex,
            ctypes.c_void_p(self.mapping.ptr),
            _FUTEX_WAIT,
            ctypes.c_uint32(seq),
            ctypes.byref(timeout),
            0,
            0,
        )
        if result == -1:
            error = ctypes.get_errno()
            if error == errno.ETIMEDOUT:
                raise TimeoutError("Timed out waiting for CP shared read")
            if error not in (errno.EAGAIN, errno.EINTR):
                raise OSError(error, os.strerror(error))

    def abort(self):
        with self.locked():
            self.changed(failed=True)
        self.wake()

    def prepare(self, generation, signature, deadline, diag, *, worker=False):
        while True:
            with self.locked():
                seq = self.sequence()
                frame = self.load(generation)
                if frame.generation == generation:
                    if frame.signature != signature:
                        raise RuntimeError(
                            "CP shared read disagrees on request or batch"
                        )
                    return
                if frame.generation > generation:
                    raise RuntimeError("CP shared read observed a reused generation")
                if (frame.generation == 0 and generation <= 2) or (
                    frame.generation == generation - 2 and frame.done == _ALL
                ):
                    self.save(Frame(generation, signature, 0, 0, 0, 0, 0, 0, 0, 0))
                    break
            diag.wait(self, seq, deadline, frame, slot=True, worker=worker)
        self.wake()

    def vote(self, generation, rank, cancelled):
        rank_bit = 1 << rank
        with self.locked():
            self.sequence()
            frame = self.load(generation)
            if frame.generation != generation or frame.votes & rank_bit:
                raise RuntimeError("Invalid CP shared cancellation vote")
            self.save(
                frame._replace(
                    votes=frame.votes | rank_bit,
                    cancelled=frame.cancelled | (rank_bit if cancelled else 0),
                )
            )
        self.wake()

    def publish(self, generation, rank, mask):
        rank_bit = 1 << rank
        with self.locked():
            self.sequence()
            frame = self.load(generation)
            if frame.generation != generation or frame.ready & rank_bit:
                raise RuntimeError("Invalid CP shared publication")
            self.save(
                frame._replace(ready=frame.ready | rank_bit, **{f"hits{rank}": mask})
            )
            published = time.monotonic_ns()
        self.wake()
        return published

    def acknowledge(self, generation, rank):
        rank_bit = 1 << rank
        with self.locked():
            self.sequence()
            frame = self.load(generation)
            if (
                frame.generation != generation
                or frame.votes != _ALL
                or frame.ready != _ALL
                or frame.done & rank_bit
            ):
                raise RuntimeError("Invalid CP shared consumption acknowledgement")
            self.save(frame._replace(done=frame.done | rank_bit))
        self.wake()


@lru_cache(maxsize=1)
def _stream_copy():
    if platform.machine() != "x86_64":
        return None
    try:
        # Private build directory, no shared executable cache or source-tree writes.
        with tempfile.TemporaryDirectory(prefix="sglang-cp-copy-") as tmp:
            lib = os.path.join(tmp, "cp_copy.so")
            subprocess.run(
                [
                    "cc",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    str(Path(__file__).with_name("cp_copy.c")),
                    "-o",
                    lib,
                ],
                check=True,
                timeout=30,
                capture_output=True,
            )
            copy = ctypes.CDLL(lib).copy_l2_page
            copy.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
            copy.restype = ctypes.c_int
            return copy
    except (OSError, subprocess.SubprocessError, AttributeError):
        logger.warning("CP streaming copy unavailable, using memmove", exc_info=True)
        return None


class CPSharedRead:
    """One ordered consumer per rank. Only the worker writes receive slots."""

    @classmethod
    def connect(cls, group, pp, rank, widths, store, directory):
        """Join at storage attach, before any request. No collectives during I/O."""
        import torch.distributed as dist

        if dist.get_world_size(group) != CP_SIZE:
            raise ValueError("Expected four ranks in CP read group")
        directory = directory or "/dev/shm"
        reader = None
        local_dir = None

        def gather(value):
            values = [None] * CP_SIZE
            dist.all_gather_object(values, value, group=group)
            return values

        def run_all(action):
            error = None
            try:
                action()
            except Exception as exc:
                error = f"CP{rank}: {exc}"
            errors = gather(error)
            if any(errors):
                raise RuntimeError(f"CP shared read initialization failed: {errors}")

        try:

            def create_directory():
                nonlocal local_dir
                if rank == 0:
                    os.makedirs(directory, exist_ok=True)
                    local_dir = tempfile.mkdtemp(prefix="cp-read-", dir=directory)

            run_all(create_directory)
            descriptors = gather((rank, local_dir, widths))
            if sorted(r for r, _, _ in descriptors) != list(range(CP_SIZE)):
                raise ValueError("Invalid CP rank assignment")
            if any(w != widths for _, _, w in descriptors):
                raise ValueError("Inconsistent CP page widths")
            path = next(d for _, d, _ in descriptors if d)
            reader = cls(path, pp, rank, widths)
            run_all(reader.create_local)
            run_all(reader.open_peers)
            run_all(lambda: reader.register(store))
            return reader
        except BaseException:
            if reader is not None:
                reader.close()
            raise
        finally:
            # Mappings survive unlink. A restart cannot see stale control frames.
            if local_dir:
                shutil.rmtree(local_dir, ignore_errors=True)

    def __init__(self, directory, pp, rank, widths, group_pages=8, timeout=10):
        if group_pages not in (1, 2, 4, 8, 16):
            raise ValueError("Invalid CP shared ownership granularity")
        if len(widths) != 2 or min(widths) <= 0:
            raise ValueError("CP shared read needs MLA and DSA page widths")
        self.directory = Path(directory)
        self.pp = pp
        self.rank = rank
        self.widths = tuple(widths)
        self.group_pages = group_pages
        self.timeout_ns = int(timeout * 1e9)
        self.generation = 0
        self.control = None
        self.slots = {}
        self.registered = []
        self.store = None
        self.executor = None
        self.stream_copy = None
        self.avx2_copies = 0

    def _control_path(self):
        return self.directory / f"pp{self.pp}-control"

    def _map_slot(self, owner, slot):
        return _Mapping(
            self.directory / f"pp{self.pp}-cp{owner}-slot{slot}",
            SLOT_PAGES * sum(self.widths),
            owner=owner == self.rank,
        )

    def create_local(self):
        if self.rank == 0:
            self.control = _Control(self._control_path(), owner=True)
        for slot in range(2):
            self.slots[self.rank, slot] = self._map_slot(self.rank, slot)

    def open_peers(self):
        if self.control is None:
            self.control = _Control(self._control_path(), owner=False)
        for owner in range(CP_SIZE):
            if owner != self.rank:
                for slot in range(2):
                    self.slots[owner, slot] = self._map_slot(owner, slot)

    def register(self, store):
        if self.store is store:
            return
        if self.store is not None:
            raise RuntimeError(
                "CP shared reader still owns a different Store registration"
            )
        self.store = store
        try:
            for slot in range(2):
                mapping = self.slots[self.rank, slot]
                if store.register_buffer(mapping.ptr, mapping.size) != 0:
                    raise RuntimeError(
                        "Mooncake failed to register a CP shared receive slot"
                    )
                self.registered.append(mapping.ptr)
        except BaseException:
            self.unregister()
            raise
        self.stream_copy = _stream_copy()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cp-shm-store"
        )
        logger.info(
            "Mooncake CP shared read PP%d CP%d page_bytes=%s group_pages=%d",
            self.pp,
            self.rank,
            self.widths,
            self.group_pages,
        )

    def unregister(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        for ptr in reversed(self.registered.copy()):
            if self.store.unregister_buffer(ptr) != 0:
                raise RuntimeError(
                    "Mooncake failed to unregister a CP shared receive slot"
                )
            self.registered.remove(ptr)
        self.store = None

    def close(self):
        self.unregister()
        for slot in self.slots.values():
            slot.close()
        self.slots.clear()
        if self.control is not None:
            self.control.mapping.close()
            self.control = None

    def _slot_ptr(self, generation, owner, plane, row):
        return (
            self.slots[owner, generation % 2].ptr
            + (SLOT_PAGES * self.widths[0] if plane else 0)
            + row * self.widths[plane]
        )

    def _read(self, generation, signature, owners, keys, diag, native_read, deadline):
        try:
            slot_wait_start = time.monotonic_ns()
            self.control.prepare(generation, signature, deadline, diag, worker=True)
            slot_wait_ns = time.monotonic_ns() - slot_wait_start
            with self.control.locked():
                self.control.sequence()
                frame = self.control.load(generation)
            owned = owners[self.rank]
            count = len(owned)
            addresses = [
                self._slot_ptr(generation, self.rank, plane, row)
                for plane in range(2)
                for row in range(count)
            ]
            sizes = [width for width in self.widths for _ in owned]
            key_count = len(keys) // 2
            owned_keys = [
                keys[plane * key_count + page] for plane in range(2) for page in owned
            ]
            start = time.monotonic_ns()
            issued = bool(count and not frame.cancelled)
            diag.io_start = start if issued else 0
            results = native_read(owned_keys, addresses, sizes) if issued else []
            io_finished = time.monotonic_ns()
            diag.io_end = io_finished
            mask = 0
            if len(results) == 2 * count:
                for row in range(count):
                    if (
                        results[row] == sizes[row]
                        and results[count + row] == sizes[count + row]
                    ):
                        mask |= 1 << row
            published = self.control.publish(generation, self.rank, mask)
            return (
                start,
                io_finished,
                published,
                count if issued else 0,
                sum(max(0, value) for value in results),
                slot_wait_ns,
            )
        except BaseException as exc:
            self.control.abort()
            # A poisoned frame can make the consumer exit before future.result().
            if isinstance(exc, TimeoutError):
                if diag.io_start and not diag.io_end:
                    diag.io_end = time.monotonic_ns()
                    exc.args = (
                        f"{exc} stage=STORE_READ source=worker {diag.context(diag.io_end)}",
                    )
                logger.error("CP shared read worker timeout: %s", exc)
            raise

    def copy_page(self, dst, src, size):
        if self.use_streaming and self.stream_copy is not None:
            self.avx2_copies += self.stream_copy(dst, src, size)
        else:
            ctypes.memmove(dst, src, size)

    def _consume(self, generation, owners, addresses, deadline, diag):
        next_owner = 0
        copy_started = copy_finished = 0
        copy_windows = []
        while True:
            with self.control.locked():
                seq = self.control.sequence()
                frame = self.control.load(generation)
            if frame.generation != generation:
                raise RuntimeError("CP shared read lost an active generation")
            if addresses is not None and not frame.cancelled:
                hits = frame[-CP_SIZE:]
                # Stagger the source order across consumers. A fixed order per
                # rank also keeps simultaneous readers from converging on one node
                # when several owners publish in the same window.
                while next_owner < CP_SIZE:
                    owner = (self.rank + next_owner) % CP_SIZE
                    if not (frame.ready & (1 << owner)):
                        break
                    next_owner += 1
                    if not hits[owner]:
                        continue
                    positions = owners[owner]
                    started = time.monotonic_ns()
                    copy_started = copy_started or started
                    for plane, width in enumerate(self.widths):
                        plane_offset = len(addresses) // 2 * plane
                        for row, page in enumerate(positions):
                            if hits[owner] & (1 << row):
                                self.copy_page(
                                    addresses[plane_offset + page],
                                    self._slot_ptr(generation, owner, plane, row),
                                    width,
                                )
                    copy_finished = time.monotonic_ns()
                    diag.copy_ns += copy_finished - started
                    copy_windows.append((started, copy_finished))
            if frame.ready == frame.votes == _ALL:
                break
            diag.wait(self.control, seq, deadline, frame)

        prefix = 0
        if addresses is not None and not frame.cancelled:
            pages = sum(map(len, owners))
            good = [False] * pages
            for positions, mask in zip(owners, frame[-CP_SIZE:]):
                for row, page in enumerate(positions):
                    good[page] = bool(mask & (1 << row))
            prefix = next((page for page, hit in enumerate(good) if not hit), pages)
        confirm_start = time.monotonic_ns()
        self.control.acknowledge(generation, self.rank)
        return (
            prefix,
            copy_started,
            copy_finished,
            diag.copy_ns,
            diag.wait_ns,
            time.monotonic_ns() - confirm_start,
            copy_windows,
        )

    def transfer(
        self,
        request_id,
        logical_keys,
        prepare_batch,
        native_read,
        is_cancelled,
        *,
        page_size=64,
    ):
        """Yield the confirmed page count for each batch until a miss or cancellation."""
        prepared = None
        diag = None
        # The long-prefix probe covered 80,768 tokens. Keep short reads cached.
        self.use_streaming = len(logical_keys) * page_size >= 80_768
        previous_windows = []

        def prepare(start):
            self.generation += 1
            generation = self.generation
            keys, destinations, sizes = prepare_batch(start)
            count = len(keys) // 2
            if (
                not 0 < count <= BATCH_PAGES
                or len(keys) != 2 * count
                or len(destinations) != 2 * count
                or sizes != [width for width in self.widths for _ in range(count)]
            ):
                raise RuntimeError(
                    "CP shared read does not match the registered page widths"
                )
            owners = [[] for _ in range(CP_SIZE)]
            for page in range(count):
                owners[((start + page) // self.group_pages) % CP_SIZE].append(page)
            signature = hashlib.sha256(
                repr(
                    (
                        request_id,
                        start,
                        len(logical_keys),
                        keys,
                        self.widths,
                        self.group_pages,
                    )
                ).encode()
            ).digest()
            diag = _BatchDiagnostics(
                request_id,
                self.pp,
                self.rank,
                generation,
                start,
                count,
                self.timeout_ns,
            )
            return generation, signature, owners, keys, diag, destinations

        try:
            for start in range(0, len(logical_keys), BATCH_PAGES):
                deadline = time.monotonic_ns() + self.timeout_ns
                first = prepared is None
                if first:
                    prepared = prepare(start)
                generation, signature, owners, keys, diag, destinations = prepared
                self.control.prepare(generation, signature, deadline, diag)
                self.control.vote(generation, self.rank, is_cancelled())
                if first:
                    current = self.executor.submit(
                        self._read,
                        generation,
                        signature,
                        owners,
                        keys,
                        diag,
                        native_read,
                        deadline,
                    )
                next_start = start + BATCH_PAGES
                if next_start < len(logical_keys):
                    prepared = prepare(next_start)
                    future = self.executor.submit(
                        self._read, *prepared[:5], native_read, deadline
                    )
                else:
                    prepared = None
                    future = None
                self.avx2_copies = 0
                prefix, copy_start, copy_end, copy_ns, wait_ns, ack_ns, windows = (
                    self._consume(generation, owners, destinations, deadline, diag)
                )
                (
                    read_start,
                    read_end,
                    published,
                    store_pages,
                    store_bytes,
                    slot_wait_ns,
                ) = current.result()
                # This batch's Store call overlapped the previous batch's copies.
                overlap_ns = sum(
                    max(0, min(end, read_end) - max(start, read_start))
                    for start, end in previous_windows
                )
                previous_windows = windows
                logger.debug(
                    "Mooncake CP shared batch rid=%s pp=%d cp=%d page_start=%d pages=%d "
                    "store_pages=%d store_bytes=%d prefix_pages=%d read_start_ns=%d "
                    "read_end_ns=%d publish_ns=%d copy_start_ns=%d copy_end_ns=%d "
                    "copy_ns=%d wait_ns=%d ack_ns=%d slot_wait_ns=%d "
                    "overlap_ns=%d avx2_copies=%d copy_windows=%s",
                    request_id,
                    self.pp,
                    self.rank,
                    start,
                    len(keys) // 2,
                    store_pages,
                    store_bytes,
                    prefix,
                    read_start,
                    read_end,
                    published,
                    copy_start,
                    copy_end,
                    copy_ns,
                    wait_ns,
                    ack_ns,
                    slot_wait_ns,
                    overlap_ns,
                    self.avx2_copies,
                    ",".join(f"{start_ns}:{end_ns}" for start_ns, end_ns in windows),
                )
                if prefix != len(keys) // 2:
                    if prepared is not None:
                        generation, signature, owners, _, diag, _ = prepared
                        diag.discard = True
                        self.control.prepare(generation, signature, deadline, diag)
                        self.control.vote(generation, self.rank, True)
                        self._consume(generation, owners, None, deadline, diag)
                        _, _, _, pages, size, _ = future.result()
                        logger.debug(
                            "Mooncake CP shared discarded rid=%s pp=%d cp=%d page_start=%d "
                            "store_pages=%d store_bytes=%d",
                            request_id,
                            self.pp,
                            self.rank,
                            next_start,
                            pages,
                            size,
                        )
                    yield prefix
                    return
                current = future
                yield prefix
        except Exception as exc:
            self.control.abort()
            if isinstance(exc, _PeerFailed) and diag is not None:
                exc.args = (
                    f"{exc} stage=PEER_ABORT {diag.context(time.monotonic_ns())}",
                )
            raise
