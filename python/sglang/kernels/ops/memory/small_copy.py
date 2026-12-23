import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_LOG_SPECIALIZATIONS = (
    os.getenv("SGLANG_LOG_SMALL_COPY_SPECIALIZATIONS", "0") == "1"
)
_SMALL_COPY_WARMING = False
_SMALL_COPY_WARMUP_COMPLETE = False
_WARMED_SMALL_COPY_SIGNATURES = set()
_REPORTED_MISS_SIGNATURES = set()


_MAX_ENCODED_INT = (1 << 27) - 1


def _encode_int(value: int) -> int:
    # Triton keys compiled kernels on every int inside a tuple argument
    # (equal to 1, divisible by 16) even under do_not_specialize.
    # (v << 4) | 3 is always odd, never 1, and never divisible by 16,
    # collapsing all size/col/stride/offset specializations into one kernel.
    return (int(value) << 4) | 3


def _align_tensor_16b(tensor: torch.Tensor):
    """Return a 16-byte-aligned base view and element offset for ``tensor``.

    If ``tensor`` is already 16-byte aligned (the common case for fresh CUDA
    allocations), return ``(tensor, 0)`` with zero extra tensor creation.
    Otherwise shift ``storage_offset`` down to the nearest 16-byte boundary
    within the same storage (valid because CUDA/MACA allocations are >=256B
    aligned and supported dtypes divide 16). Returns ``(None, 0)`` if the
    underlying storage itself is not 16-byte aligned.
    """
    misalign = tensor.data_ptr() & 15
    if misalign == 0:
        return tensor, 0
    elem_size = tensor.element_size()
    if misalign % elem_size != 0:
        return None, 0
    align_elems = misalign // elem_size
    storage_offset = tensor.storage_offset()
    if storage_offset < align_elems:
        return None, 0
    aligned_view = torch.as_strided(
        tensor,
        size=(1,),
        stride=(1,),
        storage_offset=storage_offset - align_elems,
    )
    if (aligned_view.data_ptr() & 15) != 0:
        return None, 0
    return aligned_view, align_elems


def _small_copy_signature(
    dsts,
    srcs,
    bit_widths,
):
    return (
        tuple(dst.dtype for dst in dsts),
        tuple(src.dtype for src in srcs),
        tuple(bit_widths),
    )


@triton.jit
def _small_copy_kernel(
    sources,
    destinations,
    src_offsets,
    dst_offsets,
    sizes,
    cols,
    source_strides,
    dest_strides,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if field == i:
            size = sizes[i] >> 4
            col = cols[i] >> 4
            src_base_off = src_offsets[i] >> 4
            dst_base_off = dst_offsets[i] >> 4
            src_stride0 = source_strides[i][0] >> 4
            src_stride1 = source_strides[i][1] >> 4
            dst_stride0 = dest_strides[i][0] >> 4
            dst_stride1 = dest_strides[i][1] >> 4
            src_offset = (
                src_base_off
                + offsets // col * src_stride0
                + offsets % col * src_stride1
            )
            dst_offset = (
                dst_base_off
                + offsets // col * dst_stride0
                + offsets % col * dst_stride1
            )
            src = sources[i]
            dst = destinations[i]
            if BIT_WIDTHS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BIT_WIDTHS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BIT_WIDTHS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BIT_WIDTHS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + src_offset, offsets < size, other=0)
            tl.store(dst + dst_offset, values, offsets < size)


def try_small_copy(dsts, srcs):
    if len(dsts) < 2 or len(dsts) != len(srcs):
        return False
    supported = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
    device = dsts[0].device
    if device.type != "cuda":
        return False
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    aligned_srcs, aligned_dsts, src_offsets, dst_offsets = [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > 8192
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return False
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64)
            and src.dtype in (torch.int32, torch.int64)
        ):
            return False
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return False
        if (
            ss[0] < 0
            or ss[1] < 0
            or ss[0] > _MAX_ENCODED_INT
            or ss[1] > _MAX_ENCODED_INT
            or ds[0] < 0
            or ds[0] > _MAX_ENCODED_INT
            or ds[1] > _MAX_ENCODED_INT
        ):
            return False
        a_src, s_off = _align_tensor_16b(src)
        a_dst, d_off = _align_tensor_16b(dst)
        if a_src is None or a_dst is None:
            return False
        aligned_srcs.append(a_src)
        aligned_dsts.append(a_dst)
        src_offsets.append(s_off)
        dst_offsets.append(d_off)
        sizes.append(n)
        cols.append(c)
        src_strides.append(ss)
        dst_strides.append(ds)
        bit_widths.append(dst.element_size() * 8 if same_dtype else 0)
        for tensor, ranges in ((src, src_ranges), (dst, dst_ranges)):
            first = tensor.data_ptr()
            extent = (
                (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
                * tensor.element_size()
                if n
                else 0
            )
            ranges.append((first, first + extent))
    for i, (first, last) in enumerate(dst_ranges):
        for j, (other_first, other_last) in enumerate(src_ranges):
            if first < other_last and other_first < last:
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return False
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return False
    largest = max(sizes)
    if _SMALL_COPY_WARMING or _LOG_SPECIALIZATIONS:
        signature = _small_copy_signature(dsts, srcs, bit_widths)
        if _SMALL_COPY_WARMING:
            if signature in _WARMED_SMALL_COPY_SIGNATURES:
                return True
            _WARMED_SMALL_COPY_SIGNATURES.add(signature)
        elif (
            _SMALL_COPY_WARMUP_COMPLETE
            and signature not in _WARMED_SMALL_COPY_SIGNATURES
            and signature not in _REPORTED_MISS_SIGNATURES
        ):
            _REPORTED_MISS_SIGNATURES.add(signature)
            logger.warning("TRY_SMALL_COPY_PREWARM_MISS signature=%s", signature)

    cache_size_before = None
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if _LOG_SPECIALIZATIONS:
        try:
            cache_size_before = len(_small_copy_kernel.device_caches[device_index][0])
        except Exception:
            cache_size_before = None

    if largest:
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, 256))](
            tuple(aligned_srcs),
            tuple(aligned_dsts),
            tuple(_encode_int(v) for v in src_offsets),
            tuple(_encode_int(v) for v in dst_offsets),
            tuple(_encode_int(v) for v in sizes),
            tuple(_encode_int(v) for v in cols),
            tuple((_encode_int(s0), _encode_int(s1)) for s0, s1 in src_strides),
            tuple((_encode_int(s0), _encode_int(s1)) for s0, s1 in dst_strides),
            tuple(bit_widths),
            BLOCK=256,
        )
    if _LOG_SPECIALIZATIONS:
        try:
            cache_size_after = len(_small_copy_kernel.device_caches[device_index][0])
        except Exception:
            cache_size_after = None
        if (
            cache_size_before is not None
            and cache_size_after is not None
            and cache_size_after > cache_size_before
        ):
            logger.warning(
                "TRY_SMALL_COPY_SPECIALIZATION_ADD sizes=%s src_div16=%s "
                "dst_div16=%s bit_widths=%s source_strides=%s dest_strides=%s",
                tuple(sizes),
                tuple(src.data_ptr() % 16 == 0 for src in srcs),
                tuple(dst.data_ptr() % 16 == 0 for dst in dsts),
                tuple(bit_widths),
                tuple(src_strides),
                tuple(dst_strides),
            )
    return True


def _dummy_copy_tensor(tensor, *, nonaligned: bool):
    if tensor.ndim not in (1, 2) or any(stride <= 0 for stride in tensor.stride()):
        return None
    extent = (
        sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
        + 1
    )
    storage = torch.zeros(extent + 2, dtype=tensor.dtype, device=tensor.device)
    for storage_offset in range(3):
        view = torch.as_strided(
            storage,
            size=tensor.shape,
            stride=tensor.stride(),
            storage_offset=storage_offset,
        )
        is_nonaligned = view.data_ptr() % 16 != 0
        if is_nonaligned == nonaligned:
            return view
    return None


def warmup_small_copy_alignments(dsts, srcs) -> int:
    """Pre-compile the single specialization for this (dst_dtypes, src_dtypes) group.

    Because ``try_small_copy`` normalizes every pointer to a 16-byte boundary
    and bit-packs every size/col/stride/offset via ``_encode_int``, a single
    aligned launch warms all runtime alignments and batch sizes without the
    exponential ``2**N`` compile explosion.
    """
    if (
        len(dsts) != len(srcs)
        or len(dsts) < 2
        or dsts[0].device.type != "cuda"
    ):
        return 0

    bit_widths = [
        dst.element_size() * 8 if dst.dtype == src.dtype else 0
        for dst, src in zip(dsts, srcs)
    ]
    signature = _small_copy_signature(dsts, srcs, bit_widths)
    if signature in _WARMED_SMALL_COPY_SIGNATURES:
        return 0

    dummy_dsts = []
    dummy_srcs = []
    for dst, src in zip(dsts, srcs):
        dummy_dst = _dummy_copy_tensor(dst, nonaligned=False)
        dummy_src = _dummy_copy_tensor(src, nonaligned=False)
        if dummy_dst is None or dummy_src is None:
            return 0
        dummy_dsts.append(dummy_dst)
        dummy_srcs.append(dummy_src)

    global _SMALL_COPY_WARMING, _SMALL_COPY_WARMUP_COMPLETE
    launches = 0
    _SMALL_COPY_WARMING = True
    try:
        with torch.inference_mode():
            if try_small_copy(dummy_dsts, dummy_srcs):
                launches += 1
    finally:
        _SMALL_COPY_WARMING = False
        _SMALL_COPY_WARMUP_COMPLETE = True
    return launches


@triton.jit
def _write_host_ints_kernel(destinations, encoded):
    for i in tl.static_range(len(encoded)):
        for j in tl.static_range(len(encoded[i])):
            tl.store(destinations[i] + j, encoded[i][j] >> 4)


def write_host_ints(dsts, values):
    """Write host integer lists into small 1-D CUDA tensors with one launch.

    The values travel as kernel arguments, so unlike a host-to-device copy the
    write never waits on a copy engine behind other transfers.
    """
    if len(dsts) != len(values):
        raise ValueError(
            f"write_host_ints got {len(dsts)} tensors and {len(values)} value lists"
        )
    for dst, row in zip(dsts, values):
        if (
            dst.device.type != "cuda"
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
        ):
            raise ValueError(
                "write_host_ints needs contiguous 1-D int32/int64 CUDA tensors "
                f"matching the value counts; got {dst.dtype} {tuple(dst.shape)} "
                f"on {dst.device} for {len(row)} values"
            )
    # Triton keys a compiled kernel on every int inside a tuple argument (equal to
    # 1, divisible by 16) even under do_not_specialize. 16 * v + 3 is odd and never
    # 1, so one compiled kernel serves all values of a given shape.
    encoded = tuple(tuple(16 * int(v) + 3 for v in row) for row in values)
    _write_host_ints_kernel[(1,)](tuple(dsts), encoded, num_warps=1)
