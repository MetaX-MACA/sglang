import ctypes as ct
import torch
from .persistent_ep2 import PTR, SIZE, Problem, bind, check_status


class DecodeFp8:
    """All layers borrow the same native workspace."""

    def __init__(self, kernel, arena):
        self.arena = arena
        self.weights = {}
        self.set_result = bind(kernel.lib, "set_external_shared_result", None, PTR)
        self.bind_event = bind(kernel.lib, "bind_shared_ready_event", None, PTR)
        spare = bind(
            kernel.lib,
            "mm_fp8_shared_spare",
            ct.c_int,
            ct.POINTER(Problem),
            ct.POINTER(SIZE),
            ct.POINTER(SIZE),
        )
        offset, size = SIZE(), SIZE()
        check_status(
            spare(ct.byref(arena.shape), ct.byref(offset), ct.byref(size)),
            "FP8 shared workspace",
        )
        rows = arena.problem.capacity.max_tokens
        qbytes = rows * 5120
        sbytes = rows * (5120 // 32) * 4
        ybytes = rows * 5120 * 2
        if (
            qbytes + sbytes + ybytes > size.value
            or offset.value + size.value > arena.work.numel()
        ):
            raise ValueError("incompatible FP8 shared-expert scratch space")
        free = arena.work.narrow(0, offset.value, qbytes + sbytes + ybytes)
        self.q = free[:qbytes].view(torch.float8_e4m3fn)
        self.s = free[qbytes : qbytes + sbytes].view(torch.float32)
        self.y = free[qbytes + sbytes :].view(torch.bfloat16)
