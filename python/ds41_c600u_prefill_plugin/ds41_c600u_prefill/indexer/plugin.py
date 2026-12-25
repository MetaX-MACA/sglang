"""S1 Decode Indexer entry point. Independent of the Prefill entry point."""

from hashlib import sha256
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
from pkgutil import resolve_name

ENTRY_POINT = "ds41_c600u_indexer"
_OPS = "sglang.kernels.ops.attention.dsv4"
_INDEXERS = "sglang.srt.layers.attention.dsv4.v41_indexer"
_installed = False
logger = logging.getLogger(__name__)


def _check_sources(score, topk):
    # Validate only the selected hooks. Never write into the native package.
    root = Path(find_spec("sglang").origin).resolve().parent
    manifest = Path(__file__).with_name("native.json")
    hashes = json.loads(manifest.read_text(encoding="utf-8"))
    for group, enabled in (("score", score), ("topk", topk)):
        if enabled:
            for name, expected in hashes[group].items():
                if sha256((root / name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Unexpected S1 source for {name}")


def _hooks(score, topk):
    if score:
        from .score import paged_logits, verify_scope

        yield f"{_INDEXERS}.full_topk.FullTopKIndexer._deep_gemm_decode", verify_scope
        yield (
            f"{_INDEXERS}.sparse_table.SparseTableBackend.publish_decode",
            verify_scope,
        )
        yield f"{_OPS}.index_logits.deep_gemm_fp4_paged_mqa_logits", paged_logits
    if topk:
        from .topk import bf16_module, paged_module

        yield f"{_OPS}.topk._jit_topk_v2_module", paged_module
        yield f"{_OPS}.topk._jit_topk_bf16_small_module", bf16_module


def install():
    global _installed
    selected = {key.strip() for key in os.getenv("SGLANG_PLUGINS", "").split(",")}
    if _installed or ENTRY_POINT not in selected:
        return
    score = os.getenv("DS41_S1_INT8_SCORE") == "1"
    topk = os.getenv("DS41_S1_INDEX_TOPK") == "1"
    if not (score or topk):
        return
    try:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        _check_sources(score, topk)
        hooks = list(_hooks(score, topk))
        for name, _ in hooks:
            if not callable(resolve_name(name)):
                raise TypeError(f"Invalid S1 target {name}")
        for name, hook in hooks:
            HookRegistry.register(name, hook, HookType.AROUND)
    except Exception as exc:
        # SGLang treats ordinary plugin exceptions as optional. A requested
        # benchmark variant must not silently measure the native kernels.
        logger.exception("Cannot activate the requested C600U Indexer plugin")
        raise SystemExit(f"{ENTRY_POINT} activation failed: {exc}") from exc
    _installed = True
    logger.info("Registered %d C600U Indexer hooks", len(hooks))
