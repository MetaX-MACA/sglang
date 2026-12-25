import ctypes
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(1)
def kernel():
    fn = ctypes.CDLL(str(Path(__file__).with_name("quant.so"))).run_quant
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def activate_quant(up):
    if (
        up.ndim != 2
        or up.shape[1] != 768
        or up.dtype != torch.bfloat16
        or not up.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 W128 gate/up projection")
    q = up.new_empty((len(up), 384), dtype=torch.float8_e4m3fn)
    scales = up.new_empty((len(up), 3), dtype=torch.float32)
    rc = kernel()(
        up.data_ptr(),
        q.data_ptr(),
        scales.data_ptr(),
        len(up),
        torch.cuda.current_stream(up.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(("W128 activation quantization", rc))
    return q, scales


def shared(g, plan):
    import deep_gemm
    from .w128 import project

    q, scales = activate_quant(project(g, plan.up, plan.su))
    out = torch.empty_like(g)
    deep_gemm.fp8_gemm_nt((q, scales), (plan.down, plan.sd), out, recipe=(1, 128, 128))
    return out
