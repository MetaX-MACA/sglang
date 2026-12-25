import ctypes as ct
from .single_layer import bind as bind, check_status as check_status

PTR = ct.c_void_p
SIZE = ct.c_size_t


class Problem(ct.Structure):
    _fields_ = [
        (key, ct.c_int)
        for key in (
            "rank",
            "ranks",
            "local_experts",
            "max_tokens",
            "tokens",
            "ring_slots",
        )
    ] + [("clamp", ct.c_float)]


class Projection(ct.Structure):
    _fields_ = [
        ("weight", PTR),
        ("scale", PTR),
        ("expert_stride", SIZE),
        ("group_stride", SIZE),
        ("n_stride", SIZE),
    ]

    @classmethod
    def from_tensors(cls, tensors):
        weight, scale = tensors
        if (
            not weight.is_contiguous()
            or weight.element_size() != 1
            or scale.element_size() != 1
        ):
            raise ValueError(
                f"expected packed contiguous weights and byte scales, got "
                f"weight={weight.dtype} {tuple(weight.shape)} {weight.stride()}, scale={scale.dtype}"
            )
        return cls(weight.data_ptr(), scale.data_ptr(), *scale.stride())


class KernelArgs(ct.Structure):
    _fields_ = [
        ("shape", Problem),
        ("input", PTR),
        ("experts", PTR),
        ("routing_weight", PTR),
        ("output", PTR),
        ("gateup", Projection),
        ("down", Projection),
        ("work", PTR),
        ("peers", PTR * 32),
    ]
