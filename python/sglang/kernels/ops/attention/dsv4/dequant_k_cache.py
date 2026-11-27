# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import get_jit_cuda_arch, is_hip_runtime
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.kernels.ops.attention.dsv4.kv_layout import (
    DSV4KVCacheFormat,
    HEAD_DIM,
    KVLayout,
    NOPE_DIM,
    ROPE_DIM,
    get_kv_cache_format,
)
from sglang.srt.utils import is_gfx95_supported

fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn

# v4 KV cache layout (see dsv4.index_buf_accessor._set_k_and_s_triton_kernel):
#   per-token: 448 fp8 nope + 64 bf16 rope (= 576 contiguous bytes) +
#              7 ue8m0 scales padded to 8 bytes.
#   per-page:  [token 0..P-1 nope+rope (P*576 bytes)] [token 0..P-1 scale (P*8 bytes)]
#              padded up to a multiple of 576.
# These are read off KVLayout.V4 rather than repeated here. They stay module
# constants by construction: the V4 kernel is hard-wired to that row (it reads
# the RoPE tail as bf16), so it can never be handed another layout.
DIM_NOPE = NOPE_DIM  # 448
DIM_ROPE = ROPE_DIM  # 64
TILE_SIZE = KVLayout.V4.tile_size  # 64, one nope scale tile = 64 fp8 values
NUM_SCALE_TILES = DIM_NOPE // TILE_SIZE  # 7
NOPE_ROPE_BYTES = KVLayout.V4.data_bytes  # 576
PADDED_SCALE_PER_TOKEN = KVLayout.V4.scale_bytes  # 8

# V4.1 INT8 layout constants: 512 int8 (rope quantized into the data region,
# unlike V4) + 16 fp32 scales, one per 32 values.
V41_HEAD_DIM = HEAD_DIM  # 512
V41_TILE_SIZE = KVLayout.V41_INT8.tile_size  # 32
V41_NUM_SCALE_TILES = V41_HEAD_DIM // V41_TILE_SIZE  # 16
V41_NOPE_ROPE_BYTES = KVLayout.V41_INT8.data_bytes  # 512
V41_SCALE_BYTES_PER_TOKEN = KVLayout.V41_INT8.int8_scale_bytes  # 64


@triton.jit
def _gather_bf16_k_cache_paged_kernel(
    cache,
    token_ids,
    out,
    CACHE_PAGE_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_ids + row).to(tl.int64)
    cols = tl.arange(0, BLOCK_DIM)
    values = tl.load(
        cache
        + (token // PAGE_SIZE) * CACHE_PAGE_STRIDE
        + (token % PAGE_SIZE) * HEAD_DIM
        + cols,
        mask=(token >= 0) & (cols < HEAD_DIM),
        other=0,
    )
    tl.store(out + row * OUT_STRIDE + cols, values, mask=cols < HEAD_DIM)


def gather_k_cache_paged(
    k_cache: torch.Tensor,
    token_ids: torch.Tensor,
    page_size: int,
    out: torch.Tensor,
    layout: Union[KVLayout, str] = KVLayout.V4,
) -> torch.Tensor:
    """Gather live rows into an existing BF16 sparse-prefill workspace.

    Quantized inputs retain their layout-specific dequantization. BF16 inputs
    use physical page strides directly, without flattening the entire pool.
    Negative token IDs produce zero BF16 rows.
    """
    if k_cache.dtype != torch.bfloat16:
        return dequantize_k_cache_paged(
            k_cache, token_ids, page_size=page_size, out=out, layout=layout
        )

    head_dim = DIM_NOPE + DIM_ROPE
    assert k_cache.ndim == 2 and k_cache.stride(1) == 1
    assert page_size > 0 and k_cache.shape[1] >= page_size * head_dim
    assert token_ids.ndim == 1 and token_ids.is_contiguous()
    assert token_ids.dtype in (torch.int32, torch.int64)
    assert out.shape == (token_ids.numel(), 1, head_dim)
    assert out.dtype == torch.bfloat16 and out.stride(-1) == 1
    assert k_cache.device == token_ids.device == out.device
    if token_ids.numel():
        _gather_bf16_k_cache_paged_kernel[(token_ids.numel(),)](
            k_cache,
            token_ids,
            out,
            CACHE_PAGE_STRIDE=k_cache.stride(0),
            OUT_STRIDE=out.stride(0),
            PAGE_SIZE=page_size,
            HEAD_DIM=head_dim,
            BLOCK_DIM=triton.next_power_of_2(head_dim),
        )
    return out


def dequantize_k_cache_paged(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: Union[KVLayout, str] = KVLayout.V4,
) -> torch.Tensor:
    """Dequantize the DeepSeek v4 paged KV cache for a list of token IDs.

    Args:
        quant_k_cache: FP8/uint8 or INT8 view of
            (num_pages, bytes_per_page_padded).
        page_table_1_flattened: (num_tokens,) int ??token IDs into the cache.
        page_size: number of tokens per page.
        out: optional (num_tokens, 1, DIM_NOPE + DIM_ROPE) bf16 destination.
            May be a slice of a larger workspace; the kernel uses out.stride(0)
            so contiguous-along-dim-0 slices work.
        layout: the cache's :class:`KVLayout`. This is the single dispatch point
            for the paged readers: V4 is decoded here (FP8 or INT8 by buffer
            dtype), V41 / V41_FP4 go to :func:`dequantize_k_cache_paged_v41`,
            V41_INT8 to :func:`dequantize_k_cache_paged_int8_v41`.

    Returns:
        (num_tokens, 1, DIM_NOPE + DIM_ROPE) bfloat16.
    """
    layout = KVLayout.parse(layout)
    # Dispatch on layout, never on dtype: V4-INT8 and V41_INT8 both carry
    # torch.int8 but have different rows (576 B with a bf16 RoPE tail plus 32 B
    # of scales, vs 512 B of quantized RoPE plus 64 B of fp32 scales), so
    # falling through to the V4 reader would silently misread the buffer.
    if layout is KVLayout.V41_INT8:
        return dequantize_k_cache_paged_int8_v41(
            quant_k_cache, page_table_1_flattened, page_size, out=out, layout=layout
        )
    if layout is not KVLayout.V4:
        return dequantize_k_cache_paged_v41(
            quant_k_cache, page_table_1_flattened, page_size, out=out, layout=layout
        )
    cache_format = get_kv_cache_format(quant_k_cache.dtype)
    assert cache_format in (DSV4KVCacheFormat.FP8, DSV4KVCacheFormat.INT8)
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)

    # The buffer's dtype is whatever the pool exposes (often bf16); the
    # underlying storage is uint8. Reinterpret to byte-space first.
    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    # Three typed views over the same underlying bytes.
    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_int8 = quant_k_cache_u8.view(torch.int8).reshape(-1)
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)
    buf_fp32 = quant_k_cache_u8.view(torch.float32).reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16

    _dequantize_k_cache_paged_kernel[(num_tokens,)](
        out,
        buf_fp8,
        buf_int8,
        buf_bf16,
        buf_uint8,
        buf_fp32,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        SCALE_BYTES_PER_TOKEN=(
            # V4 is hard-wired to this row: 7 ue8m0 scale bytes for FP8, 7 fp32
            # scales padded to a 32-byte record for INT8.
            KVLayout.V4.scale_bytes
            if cache_format == DSV4KVCacheFormat.FP8
            else KVLayout.V4.int8_scale_bytes
        ),
        S_OFFSET_BYTES=s_offset_bytes,
        CACHE_FORMAT=int(cache_format),
    )
    return out


def dequantize_k_cache_paged_v41(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: KVLayout = KVLayout.V41,
) -> torch.Tensor:
    """Dequantize a V4.1 paged cache (fp8 ``V41`` or fp4 ``V41_FP4``) for a list
    of token IDs into ``(num_tokens, 1, 512)`` bf16.

    Bit-exact with the pure-torch dequantizer of these formats.
    """
    layout = KVLayout.parse(layout)
    assert layout in (KVLayout.V41, KVLayout.V41_FP4), layout
    if is_hip_runtime():
        supported = is_gfx95_supported()
    else:
        supported = get_jit_cuda_arch().major >= 10
    if not supported:
        raise RuntimeError(
            "DeepSeek V4.1 KV cache dequantization requires CUDA SM100 or newer, or gfx950"
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )
    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16
    if num_tokens == 0:
        return out

    kernel = (
        _dequantize_k_cache_paged_v41_fp8_kernel
        if layout is KVLayout.V41
        else _dequantize_k_cache_paged_v41_fp4_kernel
    )
    kernel[(num_tokens,)](
        out,
        buf_fp8,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DATA_BYTES=layout.data_bytes,
        SCALE_BYTES=layout.scale_bytes,
        TILE_SIZE=layout.tile_size,
        S_OFFSET_BYTES=layout.scale_offset(page_size),
        IS_HIP=is_hip_runtime(),
    )
    return out


def dequantize_k_cache_paged_int8_v41(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: KVLayout = KVLayout.V41_INT8,
) -> torch.Tensor:
    """Dequantize V4.1 INT8 KV cache (all-INT8 with per-32-element FP32 scales).

    Layout per token (576 bytes):
      [0, 512)   INT8 data  (16 groups x 32 dims = 448 nope + 64 rope)
      [512, 576) FP32 scales (16 x 4 bytes)

    Args:
        quant_k_cache: (num_pages, bytes_per_page) int8/uint8 view.
        page_table_1_flattened: (num_tokens,) token IDs into the cache.
        page_size: number of tokens per page.
        out: optional (num_tokens, 1, 512) bf16 destination.

    Returns:
        (num_tokens, 1, 512) bfloat16.
    """
    layout = KVLayout.parse(layout)
    assert layout is KVLayout.V41_INT8, layout
    assert quant_k_cache.ndim == 2
    assert quant_k_cache.is_contiguous()
    assert quant_k_cache.dtype in (torch.int8, torch.uint8)
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.int8_bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )

    buf_int8 = quant_k_cache_u8.view(torch.int8).reshape(-1)
    buf_fp32 = quant_k_cache_u8.view(torch.float32).reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, HEAD_DIM),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, HEAD_DIM)
        assert out.dtype == torch.bfloat16

    _dequantize_k_cache_paged_int8_v41_kernel[(num_tokens,)](
        out,
        buf_int8,
        buf_fp32,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DATA_BYTES=layout.data_bytes,
        SCALE_BYTES=layout.int8_scale_bytes,
        TILE_SIZE=layout.tile_size,
        NUM_SCALE_TILES=HEAD_DIM // layout.tile_size,
        S_OFFSET_BYTES=layout.scale_offset(page_size),
    )
    return out


def gather_dequant_requant_fp8_paged(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    extra_rows: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather DeepSeek-V4 paged KV cache into a flat FP8 workspace.

    This is the Q8KV8 sparse-prefill adapter for the DeepSeek-V4 packed layout.
    It gathers token IDs from the existing paged cache, dequantizes the 448-dim
    nope region with its UE8M0 per-64 scales, casts the 64-dim BF16 rope tail to
    FP8, and writes the result as ``(num_tokens + extra_rows, 1, 512)`` FP8.

    ``extra_rows`` appends zero rows for kernels that map masked sparse indices
    to a valid zero landing pad.
    """
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    assert extra_rows >= 0

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    total_rows = num_tokens + extra_rows
    bytes_per_page = quant_k_cache_u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.zeros(
            (total_rows, 1, DIM_NOPE + DIM_ROPE),
            dtype=fp8_dtype,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (total_rows, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == fp8_dtype
        if extra_rows:
            out[num_tokens:].zero_()

    if num_tokens == 0:
        return out

    _gather_dequant_requant_fp8_paged_kernel[(num_tokens,)](
        out,
        buf_fp8,
        buf_bf16,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=s_offset_bytes,
    )
    return out


def q8kv8_padded_num_heads(num_heads: int) -> int:
    """Return a Q-head count supported by the SM90 Q8KV8 kernel."""
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if num_heads <= 64:
        return 64
    if num_heads <= 128:
        return 128
    raise ValueError(
        "DeepSeek-V4 Q8KV8 sparse prefill supports at most 128 local "
        f"query heads, got {num_heads}"
    )


def cast_q_fp8_for_q8kv8_prefill(
    q: torch.Tensor,
    padded_num_heads: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast DeepSeek-V4 sparse-prefill Q to the Q8KV8 kernel format.

    The incoming Q is the model-produced BF16/FP16 tensor already shaped as
    ``(num_tokens, num_heads, 512)`` after removing the singleton MQA axis.

    The SM90 kernel processes query heads in 64-head blocks. Tensor parallelism
    commonly leaves fewer than 64 local heads, so the active heads are copied
    into a zero-padded 64/128-head FP8 tensor.
    """
    assert q.ndim == 3
    assert q.shape[-1] == DIM_NOPE + DIM_ROPE

    num_tokens, num_heads, head_dim = q.shape
    if padded_num_heads is None:
        padded_num_heads = q8kv8_padded_num_heads(num_heads)

    if padded_num_heads not in (64, 128) or padded_num_heads < num_heads:
        raise ValueError(
            f"invalid padded_num_heads={padded_num_heads} for num_heads={num_heads}"
        )

    expected_shape = (num_tokens, padded_num_heads, head_dim)

    if out is None:
        q_fp8 = torch.zeros(
            expected_shape,
            dtype=fp8_dtype,
            device=q.device,
        )
    else:
        if (
            out.shape != expected_shape
            or out.dtype != fp8_dtype
            or out.device != q.device
        ):
            raise ValueError(
                "Q8KV8 Q output must have shape/dtype/device "
                f"{expected_shape}/{fp8_dtype}/{q.device}, got "
                f"{tuple(out.shape)}/{out.dtype}/{out.device}"
            )
        q_fp8 = out
        if padded_num_heads > num_heads:
            q_fp8[:, num_heads:].zero_()

    q_fp8[:, :num_heads].copy_(q)
    q_scale = torch.ones((), dtype=torch.float32, device=q.device)
    return q_fp8, q_scale


@triton.jit
def _dequantize_k_cache_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_int8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    buf_fp32_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    SCALE_BYTES_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    CACHE_FORMAT: tl.constexpr,
):
    # One program per token: load page_table[token_id] once and emit all
    # NUM_SCALE_TILES nope tiles + rope tail via tl.static_range.
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * SCALE_BYTES_PER_TOKEN
    )
    out_row_base = token_id * output_stride_0

    nope_offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        fp8_off = token_data_base + tile_id * TILE_SIZE + nope_offs
        if CACHE_FORMAT == 1:
            quant_vals = tl.load(buf_fp8_ptr + fp8_off).to(tl.float32)
            scale_u8 = tl.load(buf_uint8_ptr + token_scale_base + tile_id).to(tl.int32)
            scale = tl.exp2((scale_u8 - 127).to(tl.float32))
        else:
            quant_vals = tl.load(buf_int8_ptr + fp8_off).to(tl.float32)
            scale = tl.load(buf_fp32_ptr + token_scale_base // 4 + tile_id)

        out_off = out_row_base + tile_id * TILE_SIZE + nope_offs
        tl.store(
            output_ptr + out_off,
            (quant_vals * scale).to(output_ptr.dtype.element_ty),
        )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base + DIM_NOPE) // 2 + rope_offs
    rope_data = tl.load(buf_bf16_ptr + bf16_off)
    tl.store(output_ptr + out_row_base + DIM_NOPE + rope_offs, rope_data)


@triton.jit
def _ue8m0_to_fp32(scale_u8):
    # Follows torch.float8_e8m0fnu: byte 0 is the denormal 2 ** -127, byte 255
    # is NaN, otherwise 2 ** (byte - 127).
    normal = (scale_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    denormal = tl.full(scale_u8.shape, 0x00400000, tl.int32).to(
        tl.float32, bitcast=True
    )
    scale = tl.where(scale_u8 == 0, denormal, normal)
    return tl.where(scale_u8 == 255, float("nan"), scale)


@triton.jit
def _e2m1_code_to_fp32(code):
    # The 4-bit e2m1 code: bit 3 is the sign, bits 0-2 index into
    # [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    m = code & 7
    e = m >> 1
    f = (m & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * f, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * f))
    # Set the sign bit directly: a negated zero must stay -0.0 (code 0x8).
    sign = (code & 8).to(tl.int32) << 28
    return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _v41_dequant_to_bf16(value, IS_HIP: tl.constexpr):
    result = value.to(tl.bfloat16)
    if IS_HIP:
        # HIP conversion can produce negative NaNs; match the torch format
        # reference's canonical positive BF16 NaN without changing finite bits.
        bits = result.to(tl.uint16, bitcast=True)
        bits = tl.where((bits & 0x7FFF) > 0x7F80, 0x7FC0, bits).to(tl.uint16)
        result = bits.to(tl.bfloat16, bitcast=True)
    return result


@triton.jit
def _dequantize_k_cache_paged_v41_fp8_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    # V41: 512 e4m3 values per token, then 16 ue8m0 scales (one per 32 values).
    tl.static_assert(DATA_BYTES == 512 and SCALE_BYTES == 16 and TILE_SIZE == 32)
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_BYTES
    token_scale_base = page_byte_base + S_OFFSET_BYTES + in_page * SCALE_BYTES

    offs = tl.arange(0, DATA_BYTES)
    vals = tl.load(buf_fp8_ptr + token_data_base + offs).to(tl.float32)
    scale_u8 = tl.load(buf_uint8_ptr + token_scale_base + offs // TILE_SIZE)
    out = vals * _ue8m0_to_fp32(scale_u8)
    tl.store(
        output_ptr + token_id * output_stride_0 + offs,
        _v41_dequant_to_bf16(out, IS_HIP),
    )


@triton.jit
def _dequantize_k_cache_paged_v41_fp4_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    # V41_FP4: 512 e2m1 codes packed two per byte (even index in the low nibble),
    # then 32 e4m3 scales (one per 16 values).
    tl.static_assert(DATA_BYTES == 256 and SCALE_BYTES == 32 and TILE_SIZE == 16)
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_BYTES
    token_scale_base = page_byte_base + S_OFFSET_BYTES + in_page * SCALE_BYTES

    boffs = tl.arange(0, DATA_BYTES)
    packed = tl.load(buf_uint8_ptr + token_data_base + boffs)
    # Byte j holds elements 2j (low nibble) and 2j + 1, both in tile (2j) // 16.
    scale = tl.load(buf_fp8_ptr + token_scale_base + (2 * boffs) // TILE_SIZE).to(
        tl.float32
    )
    lo = _e2m1_code_to_fp32(packed & 0xF) * scale
    hi = _e2m1_code_to_fp32(packed >> 4) * scale
    out_base = output_ptr + token_id * output_stride_0
    tl.store(out_base + 2 * boffs, _v41_dequant_to_bf16(lo, IS_HIP))
    tl.store(out_base + 2 * boffs + 1, _v41_dequant_to_bf16(hi, IS_HIP))


@triton.jit
def _dequantize_k_cache_paged_int8_v41_kernel(
    output_ptr,
    buf_int8_ptr,
    buf_fp32_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
):
    """Dequantize V4.1 INT8 KV cache: all 512 dims are INT8 with per-32 FP32 scales."""
    # V41_INT8: 512 int8 values per token, then 16 fp32 scales (one per 32 values).
    tl.static_assert(DATA_BYTES == 512 and SCALE_BYTES == 64 and TILE_SIZE == 32)
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_BYTES
    token_scale_base = page_byte_base + S_OFFSET_BYTES + in_page * SCALE_BYTES
    out_row_base = token_id * output_stride_0

    offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        # Load 32 INT8 values
        data_off = token_data_base + tile_id * TILE_SIZE + offs
        quant_vals = tl.load(buf_int8_ptr + data_off).to(tl.float32)

        # Load 1 FP32 scale (token_scale_base is in bytes, buf_fp32_ptr is float32)
        scale = tl.load(buf_fp32_ptr + token_scale_base // 4 + tile_id)

        # Dequantize and store
        out_off = out_row_base + tile_id * TILE_SIZE + offs
        tl.store(
            output_ptr + out_off,
            (quant_vals * scale).to(output_ptr.dtype.element_ty),
        )


@triton.jit
def _gather_dequant_requant_fp8_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
):
    token_id = tl.program_id(0)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_id * output_stride_0

    nope_offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        fp8_off = token_data_base + tile_id * TILE_SIZE + nope_offs
        fp8_vals = tl.load(buf_fp8_ptr + fp8_off).to(tl.float32)

        scale_u8 = tl.load(buf_uint8_ptr + token_scale_base + tile_id).to(tl.int32)
        scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))

        out_off = out_row_base + tile_id * TILE_SIZE + nope_offs
        tl.store(
            output_ptr + out_off,
            (fp8_vals * scale_pow2).to(output_ptr.dtype.element_ty),
        )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base + DIM_NOPE) // 2 + rope_offs
    rope_data = tl.load(buf_bf16_ptr + bf16_off)
    tl.store(
        output_ptr + out_row_base + DIM_NOPE + rope_offs,
        rope_data.to(output_ptr.dtype.element_ty),
    )


def dequantize_k_cache_paged_ref(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Pure-torch reference for :func:`dequantize_k_cache_paged`.

    Decodes the same v4 paged layout with vectorized torch indexing instead of
    a Triton kernel. Used to validate the kernel (see the ``__main__`` block
    below); not on any hot path.
    """
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    assert quant_k_cache.ndim == 2
    cache_format = get_kv_cache_format(quant_k_cache.dtype)
    assert cache_format in (DSV4KVCacheFormat.FP8, DSV4KVCacheFormat.INT8)
    u8 = quant_k_cache.view(torch.uint8)
    bytes_per_page = u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    flat_u8 = u8.reshape(-1)
    flat_fp8 = u8.view(fp8_dtype).reshape(-1)
    flat_int8 = u8.view(torch.int8).reshape(-1)
    flat_bf16 = u8.view(torch.bfloat16).reshape(-1)
    flat_fp32 = u8.view(torch.float32).reshape(-1)

    loc = page_table_1_flattened.to(torch.int64)
    page_idx = loc // page_size
    in_page = loc % page_size
    page_byte_base = page_idx * bytes_per_page
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    scale_stride = (
        KVLayout.V4.scale_bytes
        if cache_format == DSV4KVCacheFormat.FP8
        else KVLayout.V4.int8_scale_bytes
    )
    token_scale_base = page_byte_base + s_offset_bytes + in_page * scale_stride

    device = quant_k_cache.device
    nope_byte = (
        token_data_base[:, None] + torch.arange(DIM_NOPE, device=device)[None, :]
    )
    if cache_format == DSV4KVCacheFormat.FP8:
        nope_quant = flat_fp8[nope_byte].to(torch.float32)
        scale_byte = token_scale_base[:, None] + torch.arange(
            NUM_SCALE_TILES, device=device
        )[None, :]
        scale_u8 = flat_u8[scale_byte].to(torch.int32)
        scales = torch.exp2((scale_u8 - 127).to(torch.float32))
        scales = torch.where(
            scales < (2.0**-126), torch.zeros_like(scales), scales
        )
    else:
        nope_quant = flat_int8[nope_byte].to(torch.float32)
        scale_idx = token_scale_base[:, None] // 4 + torch.arange(
            NUM_SCALE_TILES, device=device
        )[None, :]
        scales = flat_fp32[scale_idx]
    nope = nope_quant * scales.repeat_interleave(TILE_SIZE, dim=1)

    rope_bf16_base = (token_data_base + DIM_NOPE) // 2
    rope_idx = rope_bf16_base[:, None] + torch.arange(DIM_ROPE, device=device)[None, :]
    rope = flat_bf16[rope_idx]

    out = torch.empty(
        (loc.shape[0], 1, DIM_NOPE + DIM_ROPE),
        dtype=torch.bfloat16,
        device=device,
    )
    out[:, 0, :DIM_NOPE] = nope.to(torch.bfloat16)
    out[:, 0, DIM_NOPE:] = rope
    return out


def gather_dequant_requant_fp8_paged_ref(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    extra_rows: int = 0,
) -> torch.Tensor:
    """Torch reference for :func:`gather_dequant_requant_fp8_paged`."""
    active = dequantize_k_cache_paged_ref(
        quant_k_cache,
        page_table_1_flattened,
        page_size,
    ).to(fp8_dtype)
    if extra_rows == 0:
        return active
    out = torch.zeros(
        (active.shape[0] + extra_rows, 1, DIM_NOPE + DIM_ROPE),
        dtype=fp8_dtype,
        device=active.device,
    )
    out[: active.shape[0]] = active
    return out
