import hashlib
import inspect
import json
import logging
import os
import re
import threading
from collections import OrderedDict

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def patch_tokenizer(tokenizer):
    if not envs.SGLANG_PATCH_TOKENIZER.get():
        return tokenizer

    if _is_kimi_tiktoken_tokenizer(tokenizer):
        logger.info(
            f"Applying special tokens cache patch for Kimi tokenizer: {type(tokenizer)}"
        )
        return _SpecialTokensCachePatcher.patch(tokenizer)

    if _needs_pad_padding_side_shim(tokenizer):
        logger.info(
            f"Applying _pad(padding_side=...) compat shim for {type(tokenizer)}"
        )
        tokenizer = _PadPaddingSideShim.patch(tokenizer)

    if _should_enable_fast_long_tokenizer(tokenizer):
        tokenizer = _FastLongTextTokenizerPatcher.patch(tokenizer)

    return tokenizer


def _needs_pad_padding_side_shim(tokenizer) -> bool:
    pad_fn = getattr(type(tokenizer), "_pad", None)
    if pad_fn is None:
        return False
    try:
        sig = inspect.signature(pad_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "padding_side" in params:
        return False
    return not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def unpatch_tokenizer(tokenizer):
    tokenizer = _FastLongTextTokenizerPatcher.unpatch(tokenizer)
    tokenizer = _PadPaddingSideShim.unpatch(tokenizer)
    return _SpecialTokensCachePatcher.unpatch(tokenizer)


def _is_kimi_tiktoken_tokenizer(tokenizer):
    cls = type(tokenizer)
    class_name = cls.__name__
    module_name = cls.__module__ or ""
    return class_name == "TikTokenTokenizer" and "tokenization_kimi" in module_name


def decode_without_hf_kwargs(tokenizer, token_ids, skip_special_tokens):
    if skip_special_tokens:
        special_ids = getattr(tokenizer, "all_special_ids_set", None)
        if special_ids is None:
            special_ids = getattr(tokenizer, "all_special_ids", None)
        if special_ids is not None:
            special_ids_set = set(special_ids)
            token_ids = [tid for tid in token_ids if tid not in special_ids_set]
    return tokenizer.decode(token_ids)


class _PadPaddingSideShim:
    _PATCHED_FLAG = "_sglang_pad_padding_side_patched"

    @classmethod
    def patch(cls, tokenizer):
        tokenizer_cls = type(tokenizer)

        if getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer

        original_pad = tokenizer_cls._pad

        def patched_pad(self, *args, **kwargs):
            padding_side = kwargs.pop("padding_side", None)
            if padding_side is None or padding_side == self.padding_side:
                return original_pad(self, *args, **kwargs)
            previous_padding_side = self.padding_side
            self.padding_side = padding_side
            try:
                return original_pad(self, *args, **kwargs)
            finally:
                self.padding_side = previous_padding_side

        tokenizer_cls._original_pad = original_pad
        tokenizer_cls._pad = patched_pad
        setattr(tokenizer_cls, cls._PATCHED_FLAG, True)

        return tokenizer

    @classmethod
    def unpatch(cls, tokenizer):
        tokenizer_cls = type(tokenizer)

        if not getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer

        tokenizer_cls._pad = tokenizer_cls._original_pad
        del tokenizer_cls._original_pad
        delattr(tokenizer_cls, cls._PATCHED_FLAG)

        return tokenizer


class _SpecialTokensCachePatcher:
    _PATCHED_FLAG = "_sglang_special_tokens_patched"
    _CACHED_TOKENS_ATTR = "_sglang_cached_special_tokens"
    _CACHED_IDS_ATTR = "_sglang_cached_special_ids"

    @classmethod
    def patch(cls, tokenizer):
        tokenizer_cls = type(tokenizer)

        if getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer

        tokenizer_cls._original_all_special_tokens = (
            tokenizer_cls.all_special_tokens.fget
        )
        tokenizer_cls._original_all_special_ids = tokenizer_cls.all_special_ids.fget
        tokenizer_cls._original_add_special_tokens = tokenizer_cls.add_special_tokens
        tokenizer_cls._original_add_tokens = tokenizer_cls.add_tokens

        patched_all_special_tokens = _make_cached_property(
            cls._CACHED_TOKENS_ATTR, tokenizer_cls._original_all_special_tokens
        )
        patched_all_special_ids = _make_cached_property(
            cls._CACHED_IDS_ATTR, tokenizer_cls._original_all_special_ids
        )

        def patched_add_special_tokens(self, *args, **kwargs):
            assert False, (
                "Cannot modify special tokens after patch. Call unpatch_tokenizer first."
            )

        def patched_add_tokens(self, new_tokens, special_tokens=False):
            assert not special_tokens, (
                "Cannot add special tokens after patch. Call unpatch_tokenizer first."
            )
            return tokenizer_cls._original_add_tokens(
                self, new_tokens, special_tokens=False
            )

        tokenizer_cls.all_special_tokens = patched_all_special_tokens
        tokenizer_cls.all_special_ids = patched_all_special_ids
        tokenizer_cls.add_special_tokens = patched_add_special_tokens
        tokenizer_cls.add_tokens = patched_add_tokens
        setattr(tokenizer_cls, cls._PATCHED_FLAG, True)

        return tokenizer

    @classmethod
    def unpatch(cls, tokenizer):
        tokenizer_cls = type(tokenizer)

        if not getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer

        tokenizer_cls.all_special_tokens = property(
            tokenizer_cls._original_all_special_tokens
        )
        tokenizer_cls.all_special_ids = property(
            tokenizer_cls._original_all_special_ids
        )
        tokenizer_cls.add_special_tokens = tokenizer_cls._original_add_special_tokens
        tokenizer_cls.add_tokens = tokenizer_cls._original_add_tokens

        del tokenizer_cls._original_all_special_tokens
        del tokenizer_cls._original_all_special_ids
        del tokenizer_cls._original_add_special_tokens
        del tokenizer_cls._original_add_tokens
        delattr(tokenizer_cls, cls._PATCHED_FLAG)

        for attr in [cls._CACHED_TOKENS_ATTR, cls._CACHED_IDS_ATTR]:
            if hasattr(tokenizer, attr):
                delattr(tokenizer, attr)

        logger.info(f"Unpatched special tokens cache for {tokenizer_cls.__name__}")
        return tokenizer


def _make_cached_property(cache_attr, original_fn):
    @property
    def cached_prop(self):
        if getattr(self, cache_attr, None) is None:
            setattr(self, cache_attr, original_fn(self))
        return getattr(self, cache_attr)

    return cached_prop


# ---------------------------------------------------------------------------
# Lossless Fast Long-Text Tokenizer Patch (Safe-Boundary Block Cache + Parallel)
# ---------------------------------------------------------------------------
# Safe split boundaries for ByteLevel BPE tokenizers with empty normalizer,
# ByteLevel(add_prefix_space=False) pre-tokenizer, ByteLevel/None post-processor,
# and no whitespace inside added_tokens (e.g., DeepSeek-V4.1):
#   1. Right after '\n' when the next char is non-whitespace (\S).
#   2. Fallback: right before ASCII ' ' between [A-Za-z0-9] and [A-Za-z].
_NL_SAFE_RE = re.compile(r"\n(?=\S)")
_SP_SAFE_RE = re.compile(r"(?<=[A-Za-z0-9]) (?=[A-Za-z])")


def _should_enable_fast_long_tokenizer(tokenizer) -> bool:
    if os.environ.get("SGLANG_FAST_LONG_TOKENIZER", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False

    if not getattr(tokenizer, "is_fast", False):
        return False

    rust_tok = getattr(tokenizer, "_tokenizer", None)
    if (
        rust_tok is None
        or not hasattr(rust_tok, "encode_batch")
        or not hasattr(rust_tok, "to_str")
    ):
        return False

    if not hasattr(tokenizer, "_encode_plus"):
        return False

    try:
        cfg = json.loads(rust_tok.to_str())
    except Exception:
        return False

    # 1. Must be BPE with no normalizer mutation
    if cfg.get("model", {}).get("type") != "BPE":
        return False
    norm = cfg.get("normalizer")
    if norm is not None:
        if not (
            norm.get("type") == "Sequence" and len(norm.get("normalizers") or []) == 0
        ):
            return False

    # 2. Post-processor must not inject BOS/EOS tokens
    post = cfg.get("post_processor")
    if post is not None and post.get("type") != "ByteLevel":
        return False

    # 3. Pre-tokenizer must be a Sequence of Split(Isolated) ending with ByteLevel(add_prefix_space=False)
    pre = cfg.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return False
    pretoks = pre.get("pretokenizers") or []
    if len(pretoks) < 2:
        return False
    last_pt = pretoks[-1]
    if (
        last_pt.get("type") != "ByteLevel"
        or last_pt.get("add_prefix_space", False)
        or last_pt.get("use_regex", False)
    ):
        return False
    for pt in pretoks[:-1]:
        if (
            pt.get("type") != "Split"
            or pt.get("behavior") != "Isolated"
            or pt.get("invert", False)
        ):
            return False

    # 4. No added_token may contain whitespace so '\n' and ' ' boundaries can never split an added token
    for tok_info in cfg.get("added_tokens") or []:
        content = tok_info.get("content", "")
        if any(c in content for c in (" ", "\n", "\r", "\t")):
            return False

    return True


def _split_safe_blocks(
    text: str, block_size: int = 32768, search_window: int = 4096
) -> list[str]:
    n = len(text)
    if n <= block_size:
        return [text]

    blocks: list[str] = []
    pos = 0
    while pos < n:
        target = pos + block_size
        if target >= n:
            blocks.append(text[pos:])
            break
        win_end = min(n, target + search_window)
        m = _NL_SAFE_RE.search(text, target, win_end)
        if m is not None:
            cut = m.end()
        else:
            m2 = _SP_SAFE_RE.search(text, target, win_end)
            if m2 is not None:
                cut = m2.start()
            else:
                m = _NL_SAFE_RE.search(text, win_end)
                if m is not None:
                    cut = m.end()
                else:
                    m2 = _SP_SAFE_RE.search(text, win_end)
                    if m2 is not None:
                        cut = m2.start()
                    else:
                        blocks.append(text[pos:])
                        break
        blocks.append(text[pos:cut])
        pos = cut
    return blocks


class _FastLongTokenizerState:
    """Deepcopy- and pickle-safe state container for fast long-text tokenization."""

    def __init__(self, min_chars: int, block_size: int, max_cache_blocks: int):
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.min_chars = min_chars
        self.block_size = block_size
        self.max_cache_blocks = max_cache_blocks

    def __deepcopy__(self, memo):
        return _FastLongTokenizerState(
            self.min_chars, self.block_size, self.max_cache_blocks
        )

    def __getstate__(self):
        return {
            "min_chars": self.min_chars,
            "block_size": self.block_size,
            "max_cache_blocks": self.max_cache_blocks,
        }

    def __setstate__(self, state):
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.min_chars = state["min_chars"]
        self.block_size = state["block_size"]
        self.max_cache_blocks = state["max_cache_blocks"]


class _FastLongTextTokenizerPatcher:
    _PATCHED_FLAG = "_sglang_fast_long_tok_patched"
    _ORIG_ENCODE_PLUS_ATTR = "_sglang_orig_encode_plus"
    _STATE_ATTR = "_sglang_fast_long_tok_state"

    @classmethod
    def patch(cls, tokenizer):
        if getattr(tokenizer, cls._PATCHED_FLAG, False):
            return tokenizer

        min_chars = int(os.environ.get("SGLANG_FAST_TOKENIZER_MIN_CHARS", "32768"))
        block_size = int(os.environ.get("SGLANG_FAST_TOKENIZER_BLOCK_SIZE", "32768"))
        max_cache_blocks = int(
            os.environ.get("SGLANG_FAST_TOKENIZER_CACHE_BLOCKS", "2048")
        )

        orig_encode_plus = tokenizer._encode_plus
        state = _FastLongTokenizerState(
            min_chars=min_chars,
            block_size=block_size,
            max_cache_blocks=max_cache_blocks,
        )

        from transformers.tokenization_utils_base import (
            BatchEncoding,
            PaddingStrategy,
            TruncationStrategy,
        )

        def _fast_encode_one(rust_tok, text: str) -> list[int]:
            if len(text) < min_chars:
                return rust_tok.encode(text, add_special_tokens=False).ids

            blocks = _split_safe_blocks(text, block_size=block_size)
            n_blocks = len(blocks)
            if n_blocks == 1:
                return rust_tok.encode(text, add_special_tokens=False).ids

            cache = state.cache
            lock = state.lock
            results: list[list[int] | None] = [None] * n_blocks
            keys: list[tuple[bytes, int]] = []
            miss_indices: list[int] = []
            miss_blocks: list[str] = []

            for b in blocks:
                h = hashlib.blake2b(b.encode("utf-8"), digest_size=16).digest()
                keys.append((h, len(b)))

            if max_cache_blocks > 0:
                with lock:
                    for i, k in enumerate(keys):
                        hit = cache.get(k)
                        if hit is not None:
                            cache.move_to_end(k)
                            results[i] = hit
                        else:
                            miss_indices.append(i)
                            miss_blocks.append(blocks[i])
            else:
                miss_indices = list(range(n_blocks))
                miss_blocks = blocks

            if miss_blocks:
                encs = rust_tok.encode_batch(miss_blocks, add_special_tokens=False)
                new_entries = []
                for idx, enc in zip(miss_indices, encs):
                    ids = enc.ids
                    results[idx] = ids
                    new_entries.append((keys[idx], ids))

                if max_cache_blocks > 0:
                    with lock:
                        for k, ids in new_entries:
                            cache[k] = ids
                            cache.move_to_end(k)
                        while len(cache) > max_cache_blocks:
                            cache.popitem(last=False)

            out: list[int] = []
            for ids in results:
                out.extend(ids)  # type: ignore[arg-type]
            return out

        def patched_encode_plus(
            text,
            text_pair=None,
            add_special_tokens=True,
            padding_strategy=PaddingStrategy.DO_NOT_PAD,
            truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
            max_length=None,
            stride=0,
            is_split_into_words=False,
            pad_to_multiple_of=None,
            padding_side=None,
            return_tensors=None,
            return_token_type_ids=None,
            return_attention_mask=None,
            return_overflowing_tokens=False,
            return_special_tokens_mask=False,
            return_offsets_mapping=False,
            return_length=False,
            verbose=True,
            split_special_tokens=None,
            **kwargs,
        ):
            rust_tok = tokenizer._tokenizer
            can_fast = (
                text_pair is None
                and not is_split_into_words
                and padding_strategy == PaddingStrategy.DO_NOT_PAD
                and truncation_strategy == TruncationStrategy.DO_NOT_TRUNCATE
                and return_tensors is None
                and not return_token_type_ids
                and not return_overflowing_tokens
                and not return_special_tokens_mask
                and not return_offsets_mapping
                and not return_length
                and not split_special_tokens
                and not kwargs
                and rust_tok.truncation is None
                and rust_tok.padding is None
            )

            if can_fast:
                if isinstance(text, str) and len(text) >= min_chars:
                    ids = _fast_encode_one(rust_tok, text)
                    if verbose:
                        tokenizer._eventual_warn_about_too_long_sequence(
                            ids, max_length, verbose
                        )
                    need_mask = (
                        return_attention_mask
                        if return_attention_mask is not None
                        else "attention_mask"
                        in getattr(tokenizer, "model_input_names", ())
                    )
                    data = {"input_ids": ids}
                    if need_mask:
                        data["attention_mask"] = [1] * len(ids)
                    return BatchEncoding(data)

                if (
                    isinstance(text, list)
                    and len(text) > 0
                    and all(isinstance(t, str) for t in text)
                    and any(len(t) >= min_chars for t in text)
                ):
                    batch_ids = [_fast_encode_one(rust_tok, t) for t in text]
                    if verbose:
                        for ids in batch_ids:
                            tokenizer._eventual_warn_about_too_long_sequence(
                                ids, max_length, verbose
                            )
                    need_mask = (
                        return_attention_mask
                        if return_attention_mask is not None
                        else "attention_mask"
                        in getattr(tokenizer, "model_input_names", ())
                    )
                    data = {"input_ids": batch_ids}
                    if need_mask:
                        data["attention_mask"] = [[1] * len(ids) for ids in batch_ids]
                    return BatchEncoding(data)

            return orig_encode_plus(
                text=text,
                text_pair=text_pair,
                add_special_tokens=add_special_tokens,
                padding_strategy=padding_strategy,
                truncation_strategy=truncation_strategy,
                max_length=max_length,
                stride=stride,
                is_split_into_words=is_split_into_words,
                pad_to_multiple_of=pad_to_multiple_of,
                padding_side=padding_side,
                return_tensors=return_tensors,
                return_token_type_ids=return_token_type_ids,
                return_attention_mask=return_attention_mask,
                return_overflowing_tokens=return_overflowing_tokens,
                return_special_tokens_mask=return_special_tokens_mask,
                return_offsets_mapping=return_offsets_mapping,
                return_length=return_length,
                verbose=verbose,
                split_special_tokens=split_special_tokens,
                **kwargs,
            )

        setattr(tokenizer, cls._ORIG_ENCODE_PLUS_ATTR, orig_encode_plus)
        setattr(tokenizer, cls._STATE_ATTR, state)
        tokenizer._encode_plus = patched_encode_plus
        setattr(tokenizer, cls._PATCHED_FLAG, True)
        logger.info(
            "Applied lossless fast long-text tokenizer patch "
            f"(min_chars={min_chars}, block_size={block_size}, cache_blocks={max_cache_blocks})"
        )
        return tokenizer

    @classmethod
    def unpatch(cls, tokenizer):
        if not getattr(tokenizer, cls._PATCHED_FLAG, False):
            return tokenizer

        orig = getattr(tokenizer, cls._ORIG_ENCODE_PLUS_ATTR, None)
        if orig is not None:
            tokenizer._encode_plus = orig
            delattr(tokenizer, cls._ORIG_ENCODE_PLUS_ATTR)
        if hasattr(tokenizer, cls._STATE_ATTR):
            delattr(tokenizer, cls._STATE_ATTR)
        delattr(tokenizer, cls._PATCHED_FLAG)
        return tokenizer
