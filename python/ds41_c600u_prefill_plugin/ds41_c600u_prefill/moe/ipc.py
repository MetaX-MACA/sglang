import ctypes

import torch

import torch.distributed as dist


class MacaHandle(ctypes.Structure):
    # mcr/mc_runtime_types.h: MC_IPC_HANDLE_SIZE and eight-byte union alignment.
    _fields_ = [("data", ctypes.c_uint64 * 10)]


def maca_ipc_functions():
    library = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    library.mcIpcGetMemHandle.argtypes = [ctypes.POINTER(MacaHandle), ctypes.c_void_p]
    library.mcIpcGetMemHandle.restype = ctypes.c_int
    library.mcIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        MacaHandle,
        ctypes.c_uint,
    ]
    library.mcIpcOpenMemHandle.restype = ctypes.c_int
    library.mcIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    library.mcIpcCloseMemHandle.restype = ctypes.c_int
    library.mcGetErrorString.argtypes = [ctypes.c_int]
    library.mcGetErrorString.restype = ctypes.c_char_p
    return library


def check(library, status, operation):
    if status != 0:
        error = library.mcGetErrorString(status)
        raise RuntimeError(f"{operation} failed with MACA error {status}: {error!r}")


def peer_memory(working, rank, world):
    library = maca_ipc_functions()
    local = ctypes.c_void_p(working.data_ptr())
    handle = MacaHandle()
    check(
        library,
        library.mcIpcGetMemHandle(ctypes.byref(handle), local),
        "mcIpcGetMemHandle",
    )
    encoded = bytes(handle)
    handles = [None] * world
    dist.all_gather_object(handles, encoded)
    pointers = []
    error = None
    try:
        for peer, handle in enumerate(handles):
            ptr = local
            if peer != rank:
                ptr = ctypes.c_void_p()
                status = library.mcIpcOpenMemHandle(
                    ctypes.byref(ptr),
                    MacaHandle.from_buffer_copy(handle),
                    1,
                )
                check(library, status, f"mcIpcOpenMemHandle peer {peer}")
            pointers.append(ptr)
    except RuntimeError as failure:
        error = str(failure)
    errors = [None] * world
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"CUDA IPC peer mapping failed: {errors}")
    remote = [ptr for peer, ptr in enumerate(pointers) if peer != rank]
    gpu_table = torch.tensor(
        [ptr.value for ptr in pointers], dtype=torch.int64, device="cuda"
    )
    return library, remote, gpu_table
