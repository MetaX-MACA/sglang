"""Validate CP8 transfers on host addresses. No GPU process is started."""

import argparse
import ctypes as c
from itertools import permutations
from pathlib import Path


class Task(c.Structure):
    _fields_ = [
        ("dst", c.c_uint64),
        ("via", c.c_uint64),
        ("src", c.c_int),
        ("length", c.c_int),
    ]


def check(lib, rows, phys, capacity=6144):
    # Give every rank a separate 4 GiB address range. These pointers are
    # passed to the plan builder only. The test never dereferences them.
    size = 1 << 32
    base = (c.c_uint64 * 8)(*[size * (j + 1) for j in range(8)])
    compact = rows >= 4096 or 19 * rows > 16 * capacity
    stride = rows * 160 * 16
    plan = []
    for rank in range(8):
        jobs = (Task * 38)()
        passes = lib.fill_inbox_plan(
            rank, rows, capacity, (c.c_int * 8)(*phys), base, jobs
        )
        assert passes == 2 + int(compact)
        plan.append(jobs)

    sent = set()
    final = set()
    stage = {}
    limits = [0, 11, 24, 35] if compact else [0, 20, 38]

    def read_src(rank, job):
        assert job.src % job.length == 0
        token = job.src // job.length
        assert 0 <= token < 32 and (rank, token) not in sent
        sent.add((rank, token))
        return rank, token // 4, token % 4

    for phase, (lo, hi) in enumerate(zip(limits, limits[1:])):
        written = set()
        prev = stage.copy()
        reads = set()
        for rank, jobs in enumerate(plan):
            links = [0] * 8
            for job in jobs[lo:hi]:
                assert job.length * 16 == stride
                dest = job.dst // size - 1
                assert 0 <= dest < 8 and (job.dst % size) % stride == 0
                assert job.dst % size + stride <= 8 * capacity * 10240
                assert (
                    job.dst not in written
                    and job.dst not in prev
                    and job.dst not in final
                )
                written.add(job.dst)
                links[phys[rank] ^ phys[dest]] += 1
                if job.via:
                    assert job.via in prev and job.via not in reads
                    assert job.via // size == rank + 1
                    reads.add(job.via)
                    origin, target, quarter = stage.pop(job.via)
                    assert target == dest
                    if phase == 2:
                        # Each lane replaces precisely the local word it consumes.
                        a, b, q = read_src(rank, job)
                        assert a == b == rank
                        assert job.via == base[rank] + (rank * 4 + q) * stride
                        assert job.via not in final and job.via not in written
                        final.add(job.via)
                        written.add(job.via)
                    else:
                        assert phase == 1
                else:
                    origin, target, quarter = read_src(rank, job)
                if dest == target:
                    assert job.dst == base[dest] + (origin * 4 + quarter) * stride
                    final.add(job.dst)
                else:
                    assert not job.via and (phys[origin] ^ phys[dest]) == 1
                    assert (phys[origin] ^ phys[target]) in (3, 5, 7)
                    stage[job.dst] = origin, target, quarter
            if compact:
                assert links[2::2] == [2, 2, 2] and sum(links[3::2]) == 2
                assert links[1] == (3, 4, 3)[phase]
        assert prev.keys() == reads
        assert len(stage) == ((24, 24, 0) if compact else (48, 0))[phase]
    assert len(final) == len(sent) == 256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--all-permutations", action="store_true")
    args = parser.parse_args()
    lib = c.CDLL(str(args.runtime / "plugin/ds41_c600u_prefill/moe/visibility.so"))
    assert c.sizeof(Task) == 24 and lib.plan_bytes() == 38 * c.sizeof(Task)
    lib.fill_inbox_plan.argtypes = [c.c_int] * 3 + [c.c_void_p] * 3
    phys = (0, 1, 3, 2, 4, 5, 7, 6)
    for rows in range(1, 6145):
        check(lib, rows, phys)
    for rows in (1, 8, 64, 320, 512, 2048, 4096, 6144):
        check(lib, rows, tuple(range(8)), rows)
    n = 0
    for index, order in enumerate(permutations(range(8))):
        if args.all_permutations or index % 105 == 0:
            check(lib, 6144, order)
            check(lib, 2048, order)
            n += 1
    storage = (c.c_uint64 * 8)(*range(16, 144, 16))
    for rank, rows, capacity, order in [
        (0, 0, 6144, phys),
        (-1, 64, 6144, phys),
        (8, 64, 6144, phys),
        (0, 6145, 6144, phys),
        (0, 64, 6145, phys),
        (0, 64, 64, (1,) * 8),
    ]:
        assert (
            lib.fill_inbox_plan(
                rank, rows, capacity, (c.c_int * 8)(*order), storage, (Task * 38)()
            )
            < 0
        )
    print(
        "PASS",
        6152 + n * 2,
        "plans, 6144 row counts,",
        n,
        "permutations per schedule, six invalid inputs",
    )


if __name__ == "__main__":
    main()
