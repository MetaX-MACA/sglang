"""Share native W128 values without sharing mutable module metadata."""

import torch
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp


def convert(up, down):
    # Native conversion is lazy, changes Parameter objects and pads N and K independently.
    for mod, n, k in ((up, 576, 5120), (down, 5120, 288)):
        mod.quant_method._convert_to_block_128(mod)
        if not (
            getattr(mod, "_fp8_block_128", False)
            and (mod._fp8_block_128_orig_n, mod._fp8_block_128_orig_k) == (n, k)
            and mod.weight.shape == ((n + 255) // 256 * 256, (k + 127) // 128 * 128)
            and mod.weight.dtype == torch.float8_e4m3fn
            and mod.weight.is_contiguous()
            and mod.weight_scale_inv.dtype == torch.float32
            and mod.weight_scale_inv.shape
            == (mod.weight.size(0) // 128, mod.weight.size(1) // 128)
            and mod.weight_scale_inv.is_contiguous()
        ):
            raise RuntimeError(f"W128 conversion missing or invalid for {mod.prefix}")
    return up.weight, up.weight_scale_inv, down.weight, down.weight_scale_inv


def project(x, w, s):
    import deep_gemm

    q, scale = sglang_per_token_group_quant_fp8(x, 128, scale_ue8m0=True)
    out = x.new_empty((len(x), len(w)))
    deep_gemm.fp8_gemm_nt((q, scale), (w, s), out, recipe=(1, 128, 128))
    return out


def activate(up):
    # Remove N padding separately per rank, then pad the *activated* K for W2.
    real = up.view(-1, 768)[:, :576].contiguous()
    y = real.new_empty((len(real), 288))
    silu_and_mul_clamp(real, y, 10.0)
    return torch.nn.functional.pad(y, (0, 96))
