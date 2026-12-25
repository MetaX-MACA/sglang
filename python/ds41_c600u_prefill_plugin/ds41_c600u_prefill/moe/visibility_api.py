import ctypes

from pathlib import Path


import torch

import torch.distributed as dist


from .ipc import peer_memory, check as status


class Mailbox:
    def __init__(self, tp, max_rows, kind=0):
        rank = tp.rank_in_group
        self.tp = tp
        self.dll = ctypes.CDLL(str(Path(__file__).parent / "visibility.so"))
        self.dll.arena_alloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.raw = ctypes.c_void_p()
        amount = 8 * max_rows * 5120
        # Torch expandable segments can span many MACA IPC handles. Export
        # one dedicated allocation for the whole lifetime of this TP group.
        rows = 8 * max_rows
        size_bytes = amount * 2
        ret = self.dll.arena_alloc(ctypes.byref(self.raw), size_bytes, kind)
        lib = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
        base, extent = ctypes.c_void_p(), ctypes.c_size_t()
        if not ret and self.raw.value:
            ret = lib.mcMemGetAddressRange(
                ctypes.byref(base), ctypes.byref(extent), self.raw
            )
        valid = (
            not ret
            and self.raw.value is not None
            and self.raw.value == base.value
            and extent.value >= size_bytes
        )
        # Make all ranks stop before opening peers if any allocation failed.
        errors = [None] * 8
        dist.all_gather_object(
            errors, None if valid else (rank, ret, extent.value, size_bytes)
        )
        if any(errors):
            if self.raw.value:
                lib.mcFree(self.raw)
            raise RuntimeError(f"MoE IPC arena validation failed: {errors}")
        device = torch.device("cuda", torch.cuda.current_device())
        storage = torch._C._construct_storage_from_data_pointer(
            self.raw.value, device, size_bytes
        )

        def view(dtype, offset, width):
            tensor = torch.empty(0, device=device, dtype=dtype)
            tensor.set_(
                storage, offset // tensor.element_size(), (rows, width), (width, 1)
            )
            if tensor.data_ptr() != self.raw.value + offset:
                raise RuntimeError("invalid IPC view offset")
            return tensor

        self.g = view(torch.bfloat16, 0, 5120)
        self.lib, self.maps, self.ptrs = peer_memory(self.g, rank, 8)
        self.dll.publish_fp4_moe.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.dll.ordered_read.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.flags = self.flag.new_empty(8)

    def fence(self):
        self.tp.all_gather_into_tensor(self.flags, self.flag)

    def push(self, routes, sh, codes, block, out, method):
        rank = self.tp.rank_in_group
        n = out.numel()
        self.fence()
        stream = torch.cuda.current_stream().cuda_stream
        ret = self.dll.publish_fp4_moe(
            routes.data_ptr(),
            sh.data_ptr(),
            self.ptrs.data_ptr(),
            rank,
            n,
            method,
            stream,
        )
        if ret:
            raise RuntimeError(("publish", ret))
        self.fence()
        ret = self.dll.ordered_read(
            self.g.data_ptr(),
            codes.data_ptr(),
            out.data_ptr(),
            n,
            block,
            int(block == 0),
            stream,
        )
        if ret:
            raise RuntimeError(("consume", ret))
        return out

    def close(self):
        dist.barrier()
        torch.cuda.synchronize()
        for ptr in self.maps:
            status(self.lib, self.lib.mcIpcCloseMemHandle(ptr), "close")
        dist.barrier()  # peers have unmapped this allocation
        self.g = None
        if self.raw.value:
            status(self.lib, self.lib.mcFree(self.raw), "free")


# Resolve once during import. The default class and its launch path are unchanged.
import os as _os

if _os.environ.get("DS41_PREFILL_MX_RELAY", "0") == "1":
    from .mx_relay import mailbox_class

    Mailbox = mailbox_class(Mailbox)
