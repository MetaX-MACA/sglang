"""
MC3-17873 / MC3-18097: QSA MQA decode on MetaX.

sglang 1.0.0 already schedules the decode kernel with a fixed CTAs-per-row
grid (``_decode_ctas_per_row``).  Keep the old MACA tuning of 64 CTAs per
query row by wrapping the in-tree kernel builder; the kernel itself is the
1.0.0 implementation so its ``min_scored_len``/dtype handling is preserved.
"""

from sglang.srt.plugins.hook_registry import HookType

_TARGET = "sglang.srt.layers.attention.qsa.mqa._tilelang_qsa_mqa_decode_kernel"
_CTAS_PER_ROW = 64


def hooks():
    from sglang.srt.layers.attention.qsa import mqa

    original = mqa._tilelang_qsa_mqa_decode_kernel

    def build_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        ctas_per_row: int = 1,
        min_scored_len: int = 0,
        threads: int = 128,
        dtype: str = "bfloat16",
    ):
        return original(
            heads=heads,
            head_dim=head_dim,
            page_size=page_size,
            ctas_per_row=_CTAS_PER_ROW,
            min_scored_len=min_scored_len,
            threads=threads,
            dtype=dtype,
        )

    return ((_TARGET, build_decode_kernel, HookType.REPLACE),)
