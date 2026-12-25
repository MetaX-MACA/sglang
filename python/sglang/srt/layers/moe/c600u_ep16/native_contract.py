"""Bind compiled model semantics to a loaded library and its workspace owner.

Queries execute host code only. Unknown old libraries cannot infer model shape
from compatible buffer sizes. Frozen release fallbacks are keyed by whole-SO SHA.
"""

import ctypes as ct
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .problem import MoEProblem, frozen_recipe, integer


FIELDS = (
    "schema",
    "hidden",
    "intermediate",
    "topk",
    "numerical_recipe",
    "stage_k",
    "vector_gateup",
    "block_m",
    "w13_tile_n",
    "w2_tile_n",
    "kernel_args_bytes",
    "max_ranks",
    "max_local_experts",
    "dispatch_ctas",
    "weight_format",
    "scale_group_k",
)

# cdf20cf published release: no query symbol, independently pinned full binaries.
FROZEN = {
    "6d913ddc476fb71d98abffa8c12847966c67b519bbf4c8173285c3edf98e2ccb": (
        1,
        5120,
        2304,
        6,
        1,
        128,
        1,
        16,
        64,
        256,
        408,
        32,
        256,
        4,
        1,
        32,
    ),
    "864cb00d3e64c78de73b88cbced8cde0e06c71864917335d8642abd07c226894": (
        1,
        5120,
        2304,
        6,
        1,
        128,
        1,
        48,
        64,
        128,
        408,
        32,
        256,
        4,
        1,
        32,
    ),
    "ade197051a507d6bf7aa5d66eb179fc1f7c272ac92240deab8719abbc0c77e0e": (
        1,
        5120,
        2304,
        3,
        2,
        128,
        1,
        32,
        64,
        192,
        408,
        32,
        256,
        4,
        1,
        32,
    ),
}


@dataclass(frozen=True)
class NativeContract:
    binary_sha256: str
    values: tuple
    source: str

    def __post_init__(self):
        if (
            type(self.values) is not tuple
            or len(self.values) != len(FIELDS)
            or any(type(v) is not int for v in self.values)
            or self.values[0] != 1
        ):
            raise ValueError("unsupported native model contract schema")
        if (
            not isinstance(self.binary_sha256, str)
            or len(self.binary_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.binary_sha256)
        ):
            raise ValueError("native contract requires a complete binary SHA256")

    def validate(self, problem, role, block_m=None):
        if not isinstance(problem, MoEProblem):
            raise ValueError("native model validation requires a MoEProblem")
        values = dict(zip(FIELDS, self.values))
        model = problem.model
        if (values["hidden"], values["intermediate"], values["topk"]) != (
            model.hidden,
            model.intermediate,
            model.topk,
        ):
            raise ValueError("compiled H/I/top-k differs from requested model")
        recipe = {"main": 1, "draft": 2}.get(role)
        if (
            recipe is None
            or values["numerical_recipe"] != recipe
            or model.numerical != frozen_recipe(role, model.numerical.clamp)
        ):
            raise ValueError("compiled numerical recipe differs from requested model")
        if (
            values["kernel_args_bytes"] != 408
            or values["weight_format"] != 1
            or values["scale_group_k"] != 32
            or values["stage_k"] != 128
            or values["vector_gateup"] not in (0, 1)
        ):
            raise ValueError("native ABI or packed FP4 layout is unsupported")
        if (
            model.shared
            or model.ranks > values["max_ranks"]
            or model.local_experts > values["max_local_experts"]
        ):
            raise ValueError("model exceeds native routing capacity")
        if block_m is not None and block_m != values["block_m"]:
            raise ValueError("compiled M tile differs from requested specialization")
        return self


def inspect_native_contract(lib, digest):
    query = getattr(lib, "mm_persistent_model_contract", None)
    if query is None:
        if digest not in FROZEN:
            raise ValueError(
                "native library lacks a model contract and is not a frozen release"
            )
        return NativeContract(digest, FROZEN[digest], "frozen_whole_so_sha256")
    query.argtypes, query.restype = [ct.POINTER(ct.c_int), ct.c_int], ct.c_int
    values = (ct.c_int * len(FIELDS))()
    if query(values, len(FIELDS)) != 0:
        raise ValueError("native model contract query failed")
    return NativeContract(digest, tuple(values), "native_host_query")


def load_native_contract(library, problem, role, *, block_m=None, expected_sha256=None):
    path = Path(library)
    digest = sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("native library SHA256 differs from the selected artifact")
    lib = ct.CDLL(str(path))
    contract = inspect_native_contract(lib, digest).validate(problem, role, block_m)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("native library changed while loading")
    return lib, contract


@dataclass(frozen=True)
class WorkspaceIdentity:
    binary_sha256: str
    model: tuple
    capacity: int
    rank: int
    device: str
    layout: tuple
    grid: int
    private: bool


def workspace_identity(native, problem, role, rank, device, layout, grid, private):
    native.validate(problem, role)
    integer("rank", rank, 0, problem.model.ranks - 1)
    integer("grid", grid)
    layout = tuple(layout)
    if (
        len(layout) != 15
        or any(type(v) is not int or v < 0 for v in layout)
        or device is None
        or type(private) is not bool
    ):
        raise ValueError("invalid workspace layout, device or allocation kind")
    model = asdict(problem.model)
    # Clamp is a launch scalar, including distinct draft stages in one arena.
    model["numerical"].pop("clamp")
    numerical = tuple(sorted(model.pop("numerical").items()))
    model = tuple(sorted(model.items())) + (("numerical", numerical),)
    return WorkspaceIdentity(
        native.binary_sha256,
        model,
        problem.capacity.max_tokens,
        rank,
        str(device),
        layout,
        grid,
        private,
    )


def bind_workspace_identity(
    owner, native, problem, role, rank, device, layout, grid, private
):
    identity = workspace_identity(
        native, problem, role, rank, device, layout, grid, private
    )
    previous = getattr(owner, "_megamoe_workspace_identity", None)
    if previous is not None and previous != identity:
        raise ValueError(
            "live arena cannot change model, library or workspace identity"
        )
    owner._megamoe_workspace_identity = identity
    return identity
