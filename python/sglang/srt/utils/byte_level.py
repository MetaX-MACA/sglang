"""Raw GPT-2 bytes and bounded UTF-8 recovery for native ByteLevel decoders."""

import codecs
from functools import lru_cache


def _build_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord(chr(0xA1)), ord(chr(0xAC)) + 1))
        + list(range(ord(chr(0xAE)), ord(chr(0xFF)) + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(cs, bs))


class ByteLevelRecovery:
    """Recover only a possibly incomplete suffix, never re-decode the output."""

    @classmethod
    def create(cls, tokenizer):
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel
        from transformers import PreTrainedTokenizerFast

        # An arbitrary wrapper, decoder sequence or whitespace cleanup can
        # change already emitted text. The OpenAI logprob heuristic is not
        # sufficient to establish this stronger streaming contract.
        if (
            type(tokenizer) is not PreTrainedTokenizerFast
            or tokenizer.clean_up_tokenization_spaces
        ):
            return None
        backend = tokenizer.backend_tokenizer
        if type(backend) is not Tokenizer or type(backend.decoder) is not ByteLevel:
            return None

        return cls._from_backend(backend)

    @classmethod
    @lru_cache(maxsize=1)
    def _from_backend(cls, backend):
        # Scheduler requests share one immutable tokenizer per process.
        # all_special_ids can omit thousands of backend-only special tokens.
        special = frozenset(
            i
            for i, token in backend.get_added_tokens_decoder().items()
            if token.special
        )
        table = _build_byte_decoder()
        ids = [0] * 256
        for char, byte in table.items():
            i = backend.token_to_id(char)
            if i is None or i in special or backend.id_to_token(i) != char:
                return None
            ids[byte] = i
        return cls(backend, table, ids, special)

    def __init__(self, backend, table, ids, special):
        self.ids = ids
        self.special = special

        @lru_cache(maxsize=4096)
        def suffix(token_id):
            piece = backend.id_to_token(token_id)
            if not piece:
                return b""
            try:
                # ByteLevel falls back to the WHOLE literal piece if even
                # one character is outside the GPT-2 alphabet. Such a piece
                # ends on a complete code point, hence acts as a barrier.
                return bytes(map(table.__getitem__, piece))[-3:]
            except KeyError:
                return b"\x00"

        self.suffix = suffix

    def tail_ids(self, ids, start, skip_special_tokens):
        """Return equivalent byte IDs for the only suffix future IDs can change."""
        tail = b""
        for index in range(len(ids) - 1, start - 1, -1):
            token_id = ids[index]
            if skip_special_tokens and token_id in self.special:
                continue
            tail = self.suffix(token_id) + tail
            if len(tail) >= 3:
                break

        # final=False consumes malformed sequences (including stray
        # continuation bytes at the left cut), but leaves a valid unfinished
        # prefix of a 2/3/4-byte scalar unconsumed.
        _, consumed = codecs.utf_8_decode(tail[-3:], "replace", False)
        pending = tail[-3:][consumed:]
        # CPython can buffer ED A0..BF until a third byte arrives. This
        # already targets a surrogate, so Rust emits two final replacements.
        if len(pending) == 2 and pending[0] == 0xED and pending[1] >= 0xA0:
            return []
        return [self.ids[b] for b in pending]
