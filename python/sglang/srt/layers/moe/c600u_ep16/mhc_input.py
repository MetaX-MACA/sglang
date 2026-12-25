"""Decode-only input handoff from the preceding Mega-mHC."""

import hashlib
from pathlib import Path
from functools import lru_cache
from typing import NamedTuple
import torch


class MhcFp8(NamedTuple):
    gate: torch.Tensor
    values: torch.Tensor
    words: torch.Tensor


@lru_cache(maxsize=1)
def configure_producer():
    """Select the isolated K128 headers before any model forward."""
    import deep_gemm
    from deep_gemm._env import set_jit_include_dir
    from .build import MHC_HEADER, K128_HEADERS

    build = Path(__file__).resolve().parent / "_build"
    inc = build / "include"
    h = inc / MHC_HEADER
    if not (build / "profiles.json").is_file() or not h.is_file():
        raise RuntimeError(
            "Build c600u_ep16 with python -m sglang.srt.layers.moe.c600u_ep16.build first"
        )
    base = Path(deep_gemm.__file__).parent / "include" / MHC_HEADER
    target = K128_HEADERS.get(hashlib.sha256(base.read_bytes()).hexdigest())
    if hashlib.sha256(h.read_bytes()).hexdigest() != target:
        raise RuntimeError("Incorrect K128 header for FP8 handoff")
    set_jit_include_dir(str(inc))


def requested(batch):
    mode = (
        batch.global_forward_mode
        if batch.global_forward_mode is not None
        else batch.forward_mode
    )
    return mode.is_target_verify() or mode.is_decode() or mode.is_idle()


def allocate(gate):
    rows, h = gate.shape
    if h != 5120 or gate.dtype != torch.bfloat16:
        raise ValueError("expected BF16 DS41F hidden states")
    q = torch.empty_like(gate, dtype=torch.float8_e4m3fn)
    words = torch.empty_strided(
        (rows, 40), (1, (rows + 3) // 4 * 4), dtype=torch.int32, device=gate.device
    )
    return MhcFp8(gate, q, words)
