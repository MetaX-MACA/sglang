"""Linux-only node-local Engram shard broker. Run in the job's memory cgroup."""

import argparse
import array
import contextlib
import ctypes
import fcntl
import json
import logging
import mmap
import os
import re
import select
import socket
import stat
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOG = logging.getLogger("engram.node_store")
PACKET_LIMIT = 8192
# Python builds using older Linux userspace headers can omit these names even
# when the running kernel supports them. Use the Linux UAPI operation numbers;
# the kernel still must actually add and report every requested seal.
F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
SEALS = (
    getattr(fcntl, "F_SEAL_SEAL", 1)
    | getattr(fcntl, "F_SEAL_SHRINK", 2)
    | getattr(fcntl, "F_SEAL_GROW", 4)
    | getattr(fcntl, "F_SEAL_WRITE", 8)
)
MFD_FLAGS = getattr(os, "MFD_CLOEXEC", 1) | getattr(os, "MFD_ALLOW_SEALING", 2)
SCM_RIGHTS = getattr(socket, "SCM_RIGHTS", 1)
MSG_CMSG_CLOEXEC = getattr(socket, "MSG_CMSG_CLOEXEC", 0x40000000)
SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)


def _memfd_create(name):
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, MFD_FLAGS)
    libc = ctypes.CDLL(None, use_errno=True)
    create = libc.memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    fd = create(name.encode(), MFD_FLAGS)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"memfd_create: {os.strerror(err)}")
    return fd


def _send(sock, message, fd=None):
    payload = json.dumps(message, separators=(",", ":")).encode()
    if len(payload) > PACKET_LIMIT:
        raise ValueError("oversize Engram control message")
    anc = (
        [] if fd is None else [(socket.SOL_SOCKET, SCM_RIGHTS, array.array("i", [fd]))]
    )
    if sock.sendmsg([payload], anc) != len(payload):
        raise IOError("incomplete control packet")


def _receive(sock):
    fds = array.array("i")
    data, anc, flags, _ = sock.recvmsg(
        PACKET_LIMIT, socket.CMSG_SPACE(fds.itemsize), MSG_CMSG_CLOEXEC
    )
    for level, kind, value in anc:
        if level == socket.SOL_SOCKET and kind == SCM_RIGHTS:
            fds.frombytes(value[: len(value) - len(value) % fds.itemsize])
    try:
        if not data:
            raise EOFError("peer disconnected")
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(fds) > 1:
            raise ValueError("invalid control packet")
        message = json.loads(data)
        if not isinstance(message, dict):
            raise ValueError("control message must be an object")
        if "error" in message:
            raise RuntimeError(message["error"])
        return message, (fds[0] if fds else None)
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def _control(sock):
    message, fd = _receive(sock)
    if fd is not None:
        os.close(fd)
        raise ValueError("unexpected control fd")
    return message


def _lock(path, flags, create):
    mode = (
        os.O_CLOEXEC
        | os.O_NOFOLLOW
        | (os.O_CREAT | os.O_RDWR if create else os.O_RDONLY)
    )
    fd = os.open(path, mode, 0o600)
    try:
        fcntl.flock(fd, flags)
    except BaseException:
        os.close(fd)
        raise
    return fd


class ShardLease:
    """Keep the lease alive until all consuming mappings have been released."""

    def __init__(self, socket_path, key, nbytes, nodes, defer_reader=False):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.fd = None
        self.guard = None
        self.digest = None
        self.writer = False
        try:
            # Prevent replacing a dead broker while its shards are still in use.
            self.guard = _lock(str(socket_path) + ".generation", fcntl.LOCK_SH, False)
            self.sock.connect(str(socket_path))
            _send(self.sock, {"key": key, "size": nbytes, "nodes": list(nodes)})
            message, self.fd = _receive(self.sock)
            self.writer = message["state"] == "writer"
            self.digest = message.get("digest")
            if self.fd is None and not defer_reader:
                self.await_ready()
        except BaseException:
            self.close()
            raise

    def await_ready(self):
        if self.fd is None:
            _send(self.sock, {"op": "wait"})
            message, self.fd = _receive(self.sock)
            self.digest = message["digest"]
        return self.fd

    def publish(self, digest):
        if not self.writer:
            raise ValueError("only the creating lease can publish")
        # The caller must have unmapped every writable shared view by now.
        os.close(self.fd)
        self.fd = None
        _send(self.sock, {"op": "publish", "digest": digest})
        message, self.fd = _receive(self.sock)
        self.digest = message["digest"]
        self.writer = False
        return self.fd

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.sock.close()
        if self.guard is not None:
            os.close(self.guard)
            self.guard = None


def _allowed_nodes():
    line = next(
        v
        for v in Path("/proc/thread-self/status").read_text().splitlines()
        if v.startswith("Mems_allowed_list:")
    )
    allowed = set()
    for part in line.split()[1].split(","):
        bounds = [int(v) for v in part.split("-")]
        allowed.update(range(bounds[0], bounds[-1] + 1))
    return allowed


def _nodemask(nodes):
    ulong = ctypes.c_ulong
    bits = ctypes.sizeof(ulong) * 8
    words = (max(nodes) // bits) + 1
    mask = (ulong * words)()
    for node in nodes:
        mask[node // bits] |= 1 << (node % bits)
    # Older kernels exclude the final maxnode bit when copying the nodemask.
    # Pad by a whole word if the top target is itself the last bit in a word.
    if max(nodes) + 1 == words * bits:
        words += 1
        padded = (ulong * words)()
        padded[: words - 1] = mask[:]
        mask = padded
    return mask, words * bits


def _check_placement(record, size, nodes):
    # For an ordinary shmem memfd, Linux's numa_maps walker counts one base
    # page per PTE and HPAGE_PMD_SIZE/PAGE_SIZE per resident transparent PMD.
    # Only explicit hugetlb VMAs ("huge") count one unit per huge page.
    if "huge" in record.split():
        raise RuntimeError(f"unsupported hugetlb VMA for ordinary memfd: {record}")
    counts = {
        int(n): int(k)
        for n, k in re.findall(r"(?:^|\s)N(\d+)=(\d+)(?=\s|$)", record)
        if int(k)
    }
    if not counts or set(counts) - set(nodes):
        raise RuntimeError(
            f"unexpected shard placement, requested={nodes}, actual={record}"
        )
    page_size = mmap.PAGESIZE
    page_kib = re.search(r"(?:^|\s)kernelpagesize_kB=(\d+)(?=\s|$)", record)
    if page_kib is None or int(page_kib[1]) * 1024 != page_size:
        raise RuntimeError(
            f"unsupported ordinary memfd VMA page size (base={page_size}): {record}"
        )
    expected_pages = (size + page_size - 1) // page_size
    resident_pages = sum(counts.values())
    if resident_pages != expected_pages:
        raise RuntimeError(
            f"shard residency mismatch: {resident_pages} of {expected_pages} base pages, "
            f"size={size} base={page_size}: {record}"
        )
    if expected_pages >= len(nodes) and set(counts) != set(nodes):
        raise RuntimeError(
            f"shared shard did not reach all target nodes {nodes}: {record}"
        )
    if len(nodes) == 2 and size >= 4 * 1024**3:
        least_share = min(counts.values()) / resident_pages
        if least_share < 0.40:
            raise RuntimeError(
                f"shared shard is outside 40:60 placement on {nodes}: {record}"
            )


def _place_and_fault(fd, size, nodes):
    if not nodes:
        # First-touch under the broker's inherited memory policy.
        with mmap.mmap(fd, size, access=mmap.ACCESS_WRITE) as area:
            ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(area)), 0, size)
        return
    # set_mempolicy is per native thread. Use a fresh thread, then join it on
    # success or error before returning the fd to its owner. This preserves the
    # caller's policy, flags, nodemask and interleave cursor. Reapplying a saved
    # interleave policy on the caller would reset its cursor on Linux 4.19.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-fault") as worker:
        worker.submit(_fault_with_task_policy, fd, size, nodes).result()


def _fault_with_task_policy(fd, size, nodes):
    if not set(nodes) <= _allowed_nodes():
        raise ValueError(
            f"requested NUMA nodes {nodes} outside fault thread's memory cpuset"
        )
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    ulong = ctypes.c_ulong
    mask, maxnode = _nodemask(nodes)
    numa.mbind.argtypes = [
        ctypes.c_void_p,
        ulong,
        ctypes.c_int,
        ctypes.POINTER(ulong),
        ulong,
        ctypes.c_uint,
    ]
    numa.mbind.restype = ctypes.c_long
    numa.set_mempolicy.argtypes = [ctypes.c_int, ctypes.POINTER(ulong), ulong]
    numa.set_mempolicy.restype = ctypes.c_long
    # The shmem fault path can allocate under the task policy even
    # when numa_maps shows the requested mapping policy. Apply both.
    mode = (2 if len(nodes) == 1 else 3) | (1 << 15)  # BIND or INTERLEAVE, STATIC_NODES
    if numa.set_mempolicy(mode, mask, maxnode):
        err = ctypes.get_errno()
        raise OSError(err, f"set_mempolicy {nodes}: {os.strerror(err)}")
    with mmap.mmap(
        fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
    ) as area:
        address = ctypes.addressof(ctypes.c_char.from_buffer(area))
        if numa.mbind(address, size, mode, mask, maxnode, 0):
            err = ctypes.get_errno()
            raise OSError(err, f"mbind {nodes}: {os.strerror(err)}")
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        if libc.madvise(address, size, MADV_HUGEPAGE):
            LOG.warning("MADV_HUGEPAGE: %s", os.strerror(ctypes.get_errno()))
        # Commit from the broker cgroup, before transferring any writable fd.
        ctypes.memset(address, 0, size)
        prefix = f"{address:x} "
        with open("/proc/self/numa_maps", encoding="ascii") as mappings:
            record = next(
                (line.strip() for line in mappings if line.startswith(prefix)), ""
            )
        _check_placement(record, size, nodes)
        LOG.info("placement nodes=%s bytes=%d actual=%s", nodes, size, record)


class _Entry:
    def __init__(self, key, size, nodes):
        self.key = key
        self.size = size
        self.nodes = nodes
        self.fd = None
        self.digest = None
        self.failed = False
        self.holders = 0


class Broker:
    def __init__(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = max_bytes
        self.entries = {}
        self.reservations = None
        self.changed = threading.Condition()

    @staticmethod
    def shape(key, size, nodes):
        ident = key["layer"], key["rank"]
        if not all(type(num) is int and num >= 0 for num in ident):
            raise ValueError("rank and layer must be nonnegative integers")
        if type(size) is not int or size <= 0:
            raise ValueError("size must be a positive integer")
        if (
            not isinstance(nodes, list)
            or len(nodes) > 2
            or not all(type(n) is int and 0 <= n < 1024 for n in nodes)
            or len(set(nodes)) != len(nodes)
        ):
            raise ValueError("expected at most two distinct NUMA nodes")
        return ident, tuple(sorted(nodes))

    @staticmethod
    def allocate(ident, entry):
        fd = _memfd_create(f"engram-L{ident[0]}-TP{ident[1]}")
        try:
            os.ftruncate(fd, entry.size)
            _place_and_fault(fd, entry.size, entry.nodes)
        except BaseException:
            os.close(fd)
            raise
        entry.fd = fd

    def reserve(self, spec):
        if not isinstance(spec, list) or not spec:
            raise ValueError("reserve spec requires a nonempty array of shards")
        reservations = {}
        for row in spec:
            ident, nodes = self.shape(row, row["nbytes"], row["nodes"])
            if ident in reservations:
                raise ValueError(f"duplicate reservation for {ident}")
            key = row.get("key")
            if key is not None and (key["layer"], key["rank"]) != ident:
                raise ValueError(f"reservation and checkpoint key disagree for {ident}")
            reservations[ident] = _Entry(key, row["nbytes"], nodes)
        total = sum(e.size for e in reservations.values())
        if total > self.max_bytes:
            raise ValueError("reservations exceed broker byte budget")
        self.reservations = reservations
        try:
            for ident, entry in reservations.items():
                self.allocate(ident, entry)
                LOG.info(
                    "reserved shard %s inode=%d bytes=%d nodes=%s",
                    ident,
                    os.fstat(entry.fd).st_ino,
                    entry.size,
                    entry.nodes,
                )
        except BaseException:
            self.close_reservations()
            raise
        LOG.info("reservation complete: %d shards, %d bytes", len(reservations), total)

    def close_reservations(self):
        if self.reservations is not None:
            for entry in self.reservations.values():
                if entry.fd is not None:
                    os.close(entry.fd)
                    entry.fd = None

    def acquire(self, request):
        key = request["key"]
        size = request["size"]
        ident, nodes = self.shape(key, size, request["nodes"])
        with self.changed:
            entry = self.entries.get(ident)
            writer = entry is None
            if writer and self.reservations is not None:
                entry = self.reservations.get(ident)
                if entry is None:
                    raise ValueError(f"no matching reservation for shard {ident}")
                if (entry.key is not None and entry.key != key) or (
                    entry.size,
                    entry.nodes,
                ) != (size, nodes):
                    raise ValueError(f"reservation mismatch for {ident}")
                # A reservation is transferred, not duplicated. The active
                # entry is released when its final writer/reader exits.
                entry.key = key
                self.entries[ident] = self.reservations.pop(ident)
            elif writer:
                if size + sum(e.size for e in self.entries.values()) > self.max_bytes:
                    raise ValueError("requested shards exceed broker byte budget")
                entry = self.entries[ident] = _Entry(key, size, nodes)
            elif (entry.key, entry.size, entry.nodes) != (
                key,
                size,
                nodes,
            ) or entry.failed:
                raise ValueError(f"shard mismatch or incomplete writer for {ident}")
            entry.holders += 1
            return ident, entry, writer

    @staticmethod
    def deliver(sock, entry):
        # Reopen, not dup: the recipient gets an O_RDONLY open file description.
        readonly = os.open(f"/proc/self/fd/{entry.fd}", os.O_RDONLY | os.O_CLOEXEC)
        try:
            _send(sock, {"state": "ready", "digest": entry.digest}, readonly)
        finally:
            os.close(readonly)

    def handle(self, sock):
        entry = None
        writer = False
        try:
            _, uid, _ = struct.unpack(
                "3i", sock.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, 12)
            )
            if uid != os.geteuid():
                raise PermissionError(
                    "broker and clients must use the same effective UID"
                )
            ident, entry, writer = self.acquire(_control(sock))
            if writer:
                if entry.fd is None:
                    self.allocate(ident, entry)
                _send(sock, {"state": "writer"}, entry.fd)
                message = _control(sock)
                digest = message.get("digest", "")
                if message.get("op") != "publish" or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    raise ValueError("publish requires SHA256 of the checkpoint shard")
                fcntl.fcntl(entry.fd, F_ADD_SEALS, SEALS)
                if fcntl.fcntl(entry.fd, F_GET_SEALS) & SEALS != SEALS:
                    raise RuntimeError("kernel did not apply all required Engram seals")
                with self.changed:
                    entry.digest = digest
                    self.changed.notify_all()
            elif entry.digest is None:
                _send(sock, {"state": "pending"})
                if _control(sock).get("op") != "wait":
                    raise ValueError("invalid wait operation")
                with self.changed:
                    while not entry.digest and not entry.failed:
                        self.changed.wait(timeout=2)
                        if select.select([sock], [], [], 0)[0]:
                            raise EOFError("reader left while waiting")
                    if entry.failed:
                        raise RuntimeError("Engram writer exited before publishing")
            self.deliver(sock, entry)
            if sock.recv(1):
                raise ValueError("unexpected operation on sealed lease")
        except EOFError:
            pass
        except Exception as exc:
            LOG.warning("shard session: %s", exc)
            with contextlib.suppress(OSError):
                _send(sock, {"error": str(exc)})
        finally:
            if entry is not None:
                with self.changed:
                    if writer and entry.digest is None:
                        entry.failed = True
                    entry.holders -= 1
                    if entry.holders == 0:
                        del self.entries[ident]
                        if entry.fd is not None:
                            os.close(entry.fd)
                        if self.reservations is not None:
                            # Retain the approved shape and checkpoint identity, but
                            # never retain old pages, seals, digest or failed state.
                            # The next creator allocates, faults and verifies a new fd.
                            self.reservations[ident] = _Entry(
                                entry.key, entry.size, entry.nodes
                            )
                    self.changed.notify_all()
            sock.close()


def serve(path, max_bytes, reserve_spec=None):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = path.parent.stat()
    if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise PermissionError("use a dedicated 0700 run directory owned by the broker")
    with contextlib.ExitStack() as cleanup:
        singleton = _lock(str(path) + ".broker", fcntl.LOCK_EX | fcntl.LOCK_NB, True)
        cleanup.callback(os.close, singleton)
        guard = _lock(str(path) + ".generation", fcntl.LOCK_EX | fcntl.LOCK_NB, True)
        cleanup.callback(os.close, guard)
        if path.exists():
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise ValueError("refusing to replace non-socket")
            path.unlink()
        broker = Broker(max_bytes)
        if reserve_spec is not None:
            broker.reserve(json.loads(Path(reserve_spec).read_text(encoding="utf-8")))
            cleanup.callback(broker.close_reservations)
        listener = cleanup.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        )
        listener.bind(str(path))
        cleanup.callback(path.unlink, missing_ok=True)
        os.chmod(path, 0o600)
        listener.listen(64)
        fcntl.flock(guard, fcntl.LOCK_SH)
        LOG.info("listening on %s budget=%d bytes", path, max_bytes)
        while True:
            conn, _ = listener.accept()
            threading.Thread(target=broker.handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--socket", required=True)
    parser.add_argument(
        "--max-bytes",
        type=int,
        required=True,
        help="Host memory budget for all shards, in bytes",
    )
    parser.add_argument(
        "--reserve-spec",
        help="JSON list of layer/rank/nbytes/nodes (optional full key)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    serve(args.socket, args.max_bytes, args.reserve_spec)
