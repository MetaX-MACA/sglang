# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Backward-compatibility shim for the pre-split HF utilities module.

``sglang.srt.utils.hf_transformers_utils`` was split into the
``sglang.srt.hf_transformers`` package (common / config / tokenizer /
processor).  External tooling (e.g. the frozen ModelZoo eval clients) still
imports ``get_tokenizer`` from the old path, so re-export it here.
"""

from sglang.srt.hf_transformers import get_tokenizer

__all__ = ["get_tokenizer"]
