"""Opt-in INT8 index scoring for S1 on the 28-CU C600-U.

MACA 3.10, q=[rows,1,32,128], one causal length and page row per query.
The user of this low-level entry must run on the input device and mask score
columns past seq_lens. No lengths, page ids, or other device data are read
back on the host. The native DeepGEMM entry stays unmodified.
"""

import ctypes as ct
from pathlib import Path

import torch

_P, _I = ct.c_void_p, ct.c_int


class _Params(ct.Structure):
    _fields_ = [(s, _P) for s in ("q", "k", "w", "len", "pages", "out")] + [
        (s, _I)
        for s in ("rows", "limit", "npage", "ps", "kstride", "wstride", "ostride")
    ]


_lib = ct.CDLL(str(Path(__file__).resolve().with_name("libc600u_int8_score.so")))
_launch = _lib.launch
_launch.argtypes = [ct.POINTER(_Params), _I, _I, _I, _P]
_launch.restype = _I


def stripes(rows, width):
    # The shape here is available even while capturing a graph. Lengths can
    # change on every replay. Keep the GPU work searchable across the row.
    groups = (rows + 3) // 4
    blocks = 28 * (24 if groups >= 28 else 12)
    return max(1, min((width + 255) // 256, (blocks + groups - 1) // groups))


def int8_paged_mqa_logits(
    q, k_cache, weights, seq_lens, page_table, metadata, max_seq_len
):
    """Drop-in for the single-position SGLang MACA INT8 path only."""
    del metadata  # The four-row scheduler reads actual page ids and row lengths.
    n = q.shape[0]
    width = max_seq_len
    if not isinstance(width, int) or width < 0 or width > (1 << 24):
        raise ValueError("Expected a nonnegative host-side index width")
    if not (
        q.is_cuda
        and q.device.index == torch.cuda.current_device()
        and all(t.device == q.device for t in (k_cache, weights, seq_lens, page_table))
    ):
        raise ValueError("All inputs must be on the current MACA device")
    if n == 0 or width == 0:
        return torch.empty((n, width), device=q.device, dtype=torch.float32)
    if not (
        q.dtype == torch.int8
        and q.is_contiguous()
        and q.shape in ((n, 1, 32, 128), (n, 32, 128))
        and k_cache.dtype == torch.int8
        and k_cache.shape[1:] == (64, 1, 132)
        and k_cache.is_contiguous()
        and weights.shape == (n, 32)
        and weights.dtype == torch.float32
        and weights.stride(-1) == 1
        and seq_lens.dtype == torch.int32
        and seq_lens.shape in ((n,), (n, 1))
        and seq_lens.is_contiguous()
        and page_table.dtype == torch.int32
        and page_table.ndim == 2
        and page_table.shape[0] == n
        and page_table.shape[1] * 64 >= width
        and page_table.stride(1) == 1
    ):
        raise ValueError(
            f"Unsupported INT8 score layout {[(tuple(t.shape), t.dtype, t.stride()) for t in (q, k_cache, weights, seq_lens, page_table)]}, {width=}"
        )
    stride = (width + 63) // 64 * 64
    out = torch.empty((n, stride), device=q.device, dtype=torch.float32)
    dims = (
        n,
        width,
        k_cache.size(0),
        page_table.stride(0),
        k_cache.stride(0),
        weights.stride(0),
        out.stride(0),
    )
    if any(d < 1 or d >= (1 << 31) for d in dims):
        raise ValueError(f"Invalid packed strides or dimensions {dims}")
    args = _Params(
        *(t.data_ptr() for t in (q, k_cache, weights, seq_lens, page_table, out)), *dims
    )
    status = _launch(
        ct.byref(args), 4, 4, stripes(n, width), torch.cuda.current_stream().cuda_stream
    )
    if status:
        raise RuntimeError(f"INT8 page score launch failed {status=} {dims=}")
    return out if stride == width else out[:, :width]
