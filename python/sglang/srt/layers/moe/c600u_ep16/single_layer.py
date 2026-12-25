import torch
from .weight_layout import FP4WeightLayout
from .fp4_checkpoint import stage_major_fp4


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


def check_status(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation}: status {status}")


def stage_major_weight_in_place(weight, stage_k, *, vector_gateup=False):
    layout = FP4WeightLayout(stage_k, vector_gateup)
    layout.validate_source_shape(weight.shape)
    if weight.dtype not in (torch.int8, torch.uint8) or not weight.is_contiguous():
        raise ValueError("stage-major FP4 requires contiguous packed bytes")
    packed = weight.detach().view(torch.uint8)
    staged = stage_major_fp4(packed.cpu().numpy(), stage_k, vector_gateup=vector_gateup)
    resident = packed.view(-1)
    resident.copy_(torch.from_numpy(staged).view(-1))
    return resident
