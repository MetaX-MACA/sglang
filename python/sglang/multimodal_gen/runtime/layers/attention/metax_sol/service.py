"""H3 packed attention: FA2 initially, then SOL on the video segment only."""

from functools import lru_cache
from pathlib import Path

import torch

from . import REQUIRED_EXTENSIONS


@lru_cache(maxsize=1)
def extension_available() -> bool:
    """True when the compiled SOL extensions sit next to this package.

    Cached: kernels are built before the server starts, so one probe serves
    the process lifetime.
    """
    runtime = Path(__file__).parent
    return all((runtime / name).is_file() for name in REQUIRED_EXTENSIONS)


def flash_varlen(q, k, v, *, cu_seqlens, cu_seqlens_host, max_seqlen, scale):
    from flash_attn import flash_attn_varlen_func

    if q.shape[0] == 0:
        return torch.empty_like(v)
    if cu_seqlens_host is None or len(cu_seqlens_host) == 2:
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
        )
    out = torch.empty_like(v)
    for i, (start, stop) in enumerate(zip(cu_seqlens_host[:-1], cu_seqlens_host[1:])):
        n = stop - start
        if n > 0:
            cu = cu_seqlens[i : i + 2] - start
            out[start:stop] = flash_attn_varlen_func(
                q[start:stop],
                k[start:stop],
                v[start:stop],
                cu,
                cu,
                n,
                n,
                dropout_p=0.0,
                softmax_scale=scale,
                causal=False,
            )
    return out


@torch.no_grad()
def varlen(
    q, k, v, *, cu_seqlens, cu_seqlens_host, max_seqlen, scale, sparse, tau=-0.37
):
    if not sparse:
        return flash_varlen(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            scale=scale,
        )
    bounds = (
        tuple(cu_seqlens_host)
        if cu_seqlens_host is not None
        else tuple(cu_seqlens.tolist())
    )
    if len(bounds) < 2:
        return torch.empty_like(v)
    from flash_attn import flash_attn_varlen_func

    from .attention import attention
    from .fused_layout import prepare

    video = max(range(len(bounds) - 1), key=lambda i: bounds[i + 1] - bounds[i])
    out = torch.empty_like(v)
    current, default = (
        torch.cuda.current_stream(q.device),
        torch.cuda.default_stream(q.device),
    )
    if current != default:
        default.wait_stream(current)
    with torch.cuda.device(q.device), torch.cuda.stream(default):
        for i, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            n = stop - start
            if n <= 0:
                continue
            if i == video and n >= 4096:
                a, b, c = prepare(q[start:stop], k[start:stop], v[start:stop])
                value = attention(a, b, c, real_tokens=n, tau=tau)[:n]
            else:
                cu = cu_seqlens[i : i + 2] - start
                value = flash_attn_varlen_func(
                    q[start:stop],
                    k[start:stop],
                    v[start:stop],
                    cu,
                    cu,
                    n,
                    n,
                    dropout_p=0.0,
                    softmax_scale=scale,
                    causal=False,
                )
            out[start:stop] = value
    if current != default:
        current.wait_stream(default)
        for tensor in (q, k, v, out):
            tensor.record_stream(default)
    return out
