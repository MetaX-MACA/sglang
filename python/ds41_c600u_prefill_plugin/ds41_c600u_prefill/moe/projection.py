import torch


def launch(
    gemm, activation, weight, output, scales, route_weights, layout, topk, tactic, down
):
    ids, experts, padded = layout
    gemm(
        activation.shape[0],
        weight.shape[1],
        activation.shape[1],
        weight.shape[0],
        ids.numel(),
        topk,
        activation,
        weight.view(torch.quint4x2),
        output,
        None,
        scales,
        None,
        route_weights,
        ids,
        experts,
        padded,
        down,
        is_blockwise=True,
        group_size=32,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        scale_b_layout="n-major",
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
        filter_expert=False,
        kernel_key=f"GROUPWISE32_GEMM_FP4BF16_TN_{tactic}",
    )
