from .weight_layout import FP4WeightLayout


def stage_major_fp4(packed, stage_k, *, vector_gateup=False):
    return FP4WeightLayout(stage_k, vector_gateup).pack(packed)
