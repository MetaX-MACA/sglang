"""Explicit, digest-pinned EP16 Decode row bands and native workspace contracts."""

from bisect import bisect_left
from dataclasses import asdict, dataclass
import ctypes as ct
import json
from pathlib import Path

from .problem import frozen_service_problem, integer


@dataclass(frozen=True)
class Profile:
    tile: int
    capacity: int
    ctas_per_mp: int
    routed_lib: str
    routed_sha256: str
    shared_lib: str
    shared_sha256: str
    shared_rows: int
    shared_groups: int
    dynamic_shared: bool

    def __post_init__(self):
        integer("tile", self.tile)
        if self.tile not in (16, 32, 48, 64):
            raise ValueError("unsupported EP16 tile")
        integer("routed capacity", self.capacity, 1, 32768)
        integer("CTA per MP", self.ctas_per_mp, 1, 6)
        integer("shared rows", self.shared_rows, 1, 32768)
        integer("shared worker groups", self.shared_groups, 1, 4)
        if type(self.dynamic_shared) is not bool:
            raise ValueError("dynamic_shared must be a boolean")
        for path in (self.routed_lib, self.shared_lib):
            if not isinstance(path, str) or not Path(path).is_absolute():
                raise ValueError("EP16 plan requires absolute library paths")
        for digest in (self.routed_sha256, self.shared_sha256):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError("EP16 plan requires complete lowercase SHA256 digests")

    def problem(self, *, clamp=10.0):
        return frozen_service_problem(
            "main", 0, ranks=16, max_tokens=self.capacity, clamp=clamp
        )


@dataclass(frozen=True)
class TilePlan:
    upper_rows: tuple[int, ...]
    entries: tuple[Profile, ...]

    @classmethod
    def read(cls, path, capacity):
        integer("EP16 service capacity", capacity, 1, 32768)
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            type(payload) is not dict
            or set(payload) != {"bands"}
            or type(payload["bands"]) is not list
        ):
            raise ValueError("EP16 tile plan must contain a bands array")
        bounds, profiles = [], []
        last_bound = -1
        for item in payload["bands"]:
            if type(item) is not dict or set(item) != {"through_rows", "profile"}:
                raise ValueError("invalid EP16 row band")
            end = item["through_rows"]
            integer("EP16 row band end", end, last_bound + 1, capacity)
            if type(item["profile"]) is not dict:
                raise ValueError("invalid EP16 specialization")
            try:
                fields = item["profile"]
                for key in ("routed_lib", "shared_lib"):
                    fields[key] = str(
                        (Path(path).resolve().parent / fields[key]).resolve()
                    )
                profile = Profile(**fields)
            except TypeError as exc:
                raise ValueError("invalid EP16 specialization fields") from exc
            if (
                end > min(profile.capacity, profile.shared_rows)
                or profile.capacity > capacity
            ):
                raise ValueError(
                    "EP16 row band exceeds its routed/shared workspace envelope"
                )
            if profiles and profile == profiles[-1]:
                bounds[-1] = end
            else:
                bounds.append(end)
                profiles.append(profile)
            last_bound = end
        if last_bound != capacity:
            raise ValueError(
                "EP16 tile plan must cover all rows from zero to the service capacity"
            )
        return cls(tuple(bounds), tuple(profiles))

    def select(self, group_rows):
        integer("EP16 group rows", group_rows, 0, self.upper_rows[-1])
        return self.entries[bisect_left(self.upper_rows, group_rows)]

    def validate_static_verify_graphs(self, request_width, capture_bs):
        """Check that static Verify graph padding preserves the selected native profile."""
        integer("Verify request width", request_width, 1, self.upper_rows[-1])
        capture_bs = tuple(capture_bs)
        if not capture_bs:
            raise ValueError(
                "EP16 tile selection requires explicit static Verify graph sizes"
            )
        for bs in capture_bs:
            integer("Verify graph batch", bs, 1, self.upper_rows[-1] // request_width)
        if any(left >= right for left, right in zip(capture_bs, capture_bs[1:])):
            raise ValueError("Verify graph batches must be strictly increasing")
        result = []
        raw_start = 0
        for bs in capture_bs:
            graph_rows = bs * request_width
            profile = self.select(graph_rows)
            for raw_bs in range(raw_start, bs + 1):
                raw_rows = raw_bs * request_width
                if self.select(raw_rows) != profile:
                    raise ValueError(
                        f"Static Verify padding {raw_rows} to {graph_rows} rows changes the EP16 profile"
                    )
            result.append(
                dict(
                    graph_bs=bs,
                    raw_bs_min=raw_start,
                    raw_bs_max=bs,
                    rows=graph_rows,
                    tile=profile.tile,
                    capacity=profile.capacity,
                    routed_sha256=profile.routed_sha256,
                    shared_sha256=profile.shared_sha256,
                )
            )
            raw_start = bs + 1
        return result

    def profiles(self):
        return tuple(dict.fromkeys(self.entries))

    def identity(self):
        return [
            {"through_rows": end, "profile": asdict(profile)}
            for end, profile in zip(self.upper_rows, self.entries, strict=True)
        ]


def load_profile(profile, problem):
    from .native_contract import load_native_contract
    from .shared_service import SharedFp8Kernel

    routed, contract = load_native_contract(
        profile.routed_lib,
        problem,
        "main",
        block_m=profile.tile,
        expected_sha256=profile.routed_sha256,
    )
    fused, _ = SharedFp8Kernel.load_contract(
        profile.shared_lib,
        profile.shared_sha256,
        profile.shared_rows,
        profile.shared_groups,
        routed_tile=profile.tile,
        require_dynamic_rows=profile.dynamic_shared,
    )
    # Shared kernels have their own model ABI. Compare the physical weight
    # format and dispatch fields that both concrete kernels expose.
    stage_k = fused.mm_persistent_stage_major_weights()
    vector_gateup = fused.mm_persistent_gateup_vector_weight()
    dispatch_ctas = fused.mm_persistent_dispatch_ctas()
    value = tuple(contract.values[i] for i in (5, 6, 10, 13, 14, 15))
    if (stage_k, vector_gateup, dispatch_ctas) != (
        value[0],
        value[1],
        value[3],
    ) or dispatch_ctas != 4:
        raise ValueError(
            "EP16 routed and shared kernels disagree on the FP4 or dispatch contract"
        )
    return routed, fused, contract, value


def profile_workspace(profile, routed, fused, shape, grid):
    from .persistent_ep2 import Problem, SIZE, bind, check_status

    ring_capacity = bind(
        fused, "mm_persistent_ring_capacity", ct.c_int, ct.POINTER(Problem), ct.c_int
    )
    shape.ring_slots = ring_capacity(ct.byref(shape), grid)
    integer("EP16 ring slots", shape.ring_slots)
    routed_sizes, fused_sizes, scratch = (SIZE * 15)(), (SIZE * 15)(), (SIZE * 3)()
    layout_args = (ct.POINTER(Problem), ct.POINTER(SIZE))
    for kernel, sizes in ((routed, routed_sizes), (fused, fused_sizes)):
        query = bind(kernel, "mm_persistent_layout", ct.c_int, *layout_args)
        check_status(query(ct.byref(shape), sizes), "EP16 row-band routed workspace")
    if routed_sizes[8] != profile.tile or tuple(routed_sizes) != tuple(fused_sizes):
        raise ValueError("EP16 row-band routed and fused workspace layouts differ")
    shared = bind(
        fused,
        "mm_persistent_shared_layout",
        ct.c_int,
        ct.POINTER(Problem),
        ct.c_int,
        ct.c_int,
        ct.POINTER(SIZE),
        ct.c_int,
    )
    check_status(
        shared(ct.byref(shape), 16, 1, scratch, 3), "EP16 row-band shared scratch"
    )
    if not all(scratch):
        raise ValueError("EP16 row-band shared scratch is empty")
    return tuple(routed_sizes), tuple(scratch)
