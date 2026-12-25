"""CPU-only MoE descriptions; representability does not imply kernel support.

Model structure, numerical recipe and token capacity have independent lifetimes.
Actual rows may vary per rank. Capacity and the communication layout must agree
within an EP group; validating that agreement belongs to the arena constructor.
"""

from dataclasses import dataclass, field
import math
import struct


def native_clamp(value):
    """Canonical finite positive float32 accepted by the current native ABI."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("clamp must be a finite positive float32")
    try:
        result = struct.unpack("=f", struct.pack("=f", value))[0]
    except (OverflowError, struct.error):
        raise ValueError("clamp must be a finite positive float32") from None
    if not math.isfinite(result) or result <= 0:
        raise ValueError("clamp must be a finite positive float32")
    return result


def integer(name, value, minimum=1, maximum=(1 << 31) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def checked_product(name, *values, maximum=(1 << 63) - 1):
    product = 1
    for value in values:
        integer(name, value, 0, maximum)
        if value and product > maximum // value:
            raise ValueError(f"{name} exceeds addressable range")
        product *= value
    return product


@dataclass(frozen=True)
class NumericalRecipe:
    activation: str = "bf16"
    weight: str = "fp4_e2m1"
    scale: str = "ue8m0"
    scale_group_k: int = 32
    mma_operand: str = "bf16"
    accumulator: str = "fp32"
    w13_output: str = "bf16"
    intermediate: str = "bf16"
    w2_output: str = "bf16"
    output: str = "bf16"
    activation_function: str = "swiglu"
    gate_clamp: str = "upper"
    up_clamp: str = "symmetric"
    swiglu_evaluation: str = "expf_divide"
    clamp: float = 10.0
    # The frozen device path weights SwiGLU before BF16 rounding and W2.
    routing_weight_position: str = "swiglu_before_w2"
    combine_accumulation: str = "fp32_add"

    def __post_init__(self):
        integer("scale_group_k", self.scale_group_k)
        object.__setattr__(self, "clamp", native_clamp(self.clamp))


@dataclass(frozen=True)
class MoEModel:
    hidden: int
    intermediate: int
    experts: int
    topk: int
    ranks: int
    # Count only shared experts fused into this operator, not external modules.
    shared: int = 0
    numerical: NumericalRecipe = field(default_factory=NumericalRecipe)

    def __post_init__(self):
        for name in ("hidden", "intermediate", "experts", "topk", "ranks"):
            integer(name, getattr(self, name))
        integer("shared", self.shared, 0)
        if not isinstance(self.numerical, NumericalRecipe):
            raise ValueError("numerical recipe is required")
        if self.experts % self.ranks:
            raise ValueError("experts must be evenly sharded across EP ranks")
        if self.topk > self.experts:
            raise ValueError("topk exceeds the global expert count")
        if self.numerical.weight == "fp4_e2m1" and (
            self.hidden % self.numerical.scale_group_k
            or self.intermediate % self.numerical.scale_group_k
            or self.hidden % 2
            or self.intermediate % 2
        ):
            raise ValueError("FP4 dimensions must align to packing and scale groups")
        checked_product(
            "expert matrix elements",
            self.local_experts,
            2,
            self.hidden,
            self.intermediate,
        )

    @property
    def local_experts(self):
        return self.experts // self.ranks

    def expected_expert_rows(self, local_tokens):
        integer("local_tokens", local_tokens, 0)
        return local_tokens * self.ranks * self.topk / self.experts

    def validate_upstream_routing(self):
        self.shared_geometry().combine_slot(self.topk)

    def shared_geometry(self):
        return SharedExpertGeometry(self.hidden, self.intermediate, self.shared)


@dataclass(frozen=True)
class TokenCapacity:
    max_tokens: int
    tokens: int

    def __post_init__(self):
        integer("max_tokens", self.max_tokens)
        integer("tokens", self.tokens, 0, self.max_tokens)


@dataclass(frozen=True)
class SharedExpertGeometry:
    """Replicated local projection shapes, independent of routed expert IDs."""

    hidden: int
    intermediate: int
    count: int

    def __post_init__(self):
        integer("hidden", self.hidden)
        integer("intermediate", self.intermediate)
        integer("shared", self.count, 0)
        checked_product(
            "shared W13 dimension",
            2,
            self.intermediate,
            self.count,
            maximum=(1 << 31) - 1,
        )
        checked_product("shared W13 elements", 2, self.hidden, self.width)

    @property
    def width(self):
        return self.intermediate * self.count

    def combine_slot(self, topk):
        integer("topk", topk)
        if topk + int(self.count > 0) > 32:
            raise ValueError("upstream combine requires topk + shared slot <= 32")
        return topk if self.count else None

    def checkpoint_fp8_projections(self):
        """DeepSeek compressed FP8/E8M0 tensors, before runtime layout transforms."""
        if not self.count:
            return ()
        if self.hidden % 32 or self.width % 32:
            raise ValueError("shared FP8 checkpoint dimensions require 32x32 blocks")
        return (
            ("w1", self.width, self.hidden),
            ("w3", self.width, self.hidden),
            ("w2", self.hidden, self.width),
        )


@dataclass(frozen=True)
class MoEProblem:
    model: MoEModel
    capacity: TokenCapacity

    def __post_init__(self):
        if not isinstance(self.model, MoEModel) or not isinstance(
            self.capacity, TokenCapacity
        ):
            raise ValueError("model and capacity descriptions are required")
        checked_product(
            "routed activation bytes",
            self.capacity.max_tokens,
            self.model.ranks,
            self.model.topk,
            self.model.hidden,
            2,
        )

    def validate_frozen_service(self, role, *, ranks=8, max_tokens=None):
        """Reject unsupported requests before allocating/loading a device arena.

        EP8 serves the published shape domain. Explicit EP16 preparation uses
        the frozen D-only service geometry and requires separately tested binaries.
        """
        experts, topk, maximum = service_geometry(role, ranks, max_tokens=max_tokens)
        model = self.model
        if (
            model.hidden,
            model.intermediate,
            model.experts,
            model.topk,
            model.ranks,
            model.shared,
        ) != (5120, 2304, experts, topk, ranks, 0):
            raise ValueError(f"shape is not supported by frozen {role} kernels")
        recipe = model.numerical
        if recipe != frozen_recipe(role, recipe.clamp):
            raise ValueError(
                "numerical recipe is not supported by frozen C600U kernels"
            )
        if self.capacity.max_tokens != maximum:
            raise ValueError(f"frozen {role} communication capacity must be {maximum}")


def frozen_recipe(role, clamp=10.0):
    if role == "main":
        return NumericalRecipe(clamp=clamp)
    if role == "draft":
        return NumericalRecipe(
            clamp=clamp,
            routing_weight_position="combine",
            combine_accumulation="fp32_fma",
            swiglu_evaluation="mxc_rcpf_exp_intrinsic",
        )
    raise ValueError(f"unknown frozen service role: {role}")


EP16_MAIN_DEFAULT_CAPACITY = 24
EP16_DRAFT_DEFAULT_CAPACITY = 20


def service_geometry(role, ranks, *, max_tokens=None):
    if ranks not in (8, 16):
        raise ValueError("service preparation supports EP8 or D-only EP16")
    domains = {
        "main": (384, 6, EP16_MAIN_DEFAULT_CAPACITY if ranks == 16 else 256),
        "draft": (128, 3, EP16_DRAFT_DEFAULT_CAPACITY),
    }
    if role not in domains:
        raise ValueError(f"unknown frozen service role: {role}")
    experts, topk, default_maximum = domains[role]
    if max_tokens is None:
        return experts, topk, default_maximum
    integer("max_tokens", max_tokens)
    if ranks != 16 and max_tokens != default_maximum:
        raise ValueError("capacity override requires an EP16 service path")
    return experts, topk, max_tokens


def frozen_service_problem(role, tokens, *, clamp=10.0, ranks=8, max_tokens=None):
    experts, topk, maximum = service_geometry(role, ranks, max_tokens=max_tokens)
    result = MoEProblem(
        MoEModel(
            5120, 2304, experts, topk, ranks, numerical=frozen_recipe(role, clamp)
        ),
        TokenCapacity(maximum, tokens),
    )
    result.validate_frozen_service(role, ranks=ranks, max_tokens=maximum)
    return result
