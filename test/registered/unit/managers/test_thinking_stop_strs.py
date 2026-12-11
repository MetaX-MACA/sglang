"""Unit tests for ignoring user stop strings/tokens during the thinking phase."""

import types
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeTokenizer:
    def __init__(self, id_to_text: dict[int, str], eos_token_id: int = 2):
        self._map = id_to_text
        self.eos_token_id = eos_token_id
        self.additional_stop_token_ids = set()

    def decode(self, ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        return "".join(self._map.get(i, "") for i in ids)


class _FakeTokenSeqMatcher:
    def __init__(self, seq):
        self._seq = list(seq)

    def __len__(self):
        return len(self._seq)

    def advance(self, matched: int, token: int) -> int:
        if matched < len(self._seq) and token == self._seq[matched]:
            return matched + 1
        return 1 if self._seq and token == self._seq[0] else 0


class TestThinkingStopStrings(unittest.TestCase):
    def _make_req(
        self,
        *,
        require_reasoning: bool = True,
        stop_strs=None,
        stop_token_ids=None,
        max_new_tokens: int = 64,
    ):
        from sglang.srt.managers.schedule_batch import Req

        vocab = {
            1: "Prompt: ",
            2: "<eos>",
            10: "Need copy: ",
            11: "BEGIN",
            12: "__",
            13: "CUT__",
            14: "END",
            99: "</think>",
            50: "STOPTOK",
        }
        tok = _FakeTokenizer(vocab)

        req = object.__new__(Req)
        req.rid = "test-req"
        req.tokenizer = tok
        req.vocab_size = 1000
        req.output_ids = []
        req.decoded_text = ""
        req.finished_reason = None
        req.finished_len = None
        req.to_finish = None
        req.grammar = None
        req.eos_token_ids = {2}
        req.require_reasoning = require_reasoning
        req._is_reasoning_over = False
        req.reasoning_tokens = 0
        req._think_end_matcher = None
        req._think_end_match_len = 0
        req.sampling_params = types.SimpleNamespace(
            stop_strs=list(stop_strs or []),
            stop_regex_strs=[],
            stop_str_max_len=3,
            stop_regex_max_len=0,
            stop_token_ids=set(stop_token_ids or []),
            ignore_eos=False,
            max_new_tokens=max_new_tokens,
        )
        return req

    def test_stop_str_ignored_inside_think_and_fires_after_think(self):
        req = self._make_req(require_reasoning=True, stop_strs=["__CUT__"])

        # Thinking phase mentions "__CUT__": must NOT finish or trigger prefix hold
        for tok_id in [10, 11, 12, 13, 14]:
            req.output_ids.append(tok_id)
            req.decoded_text += req.tokenizer.decode([tok_id])
            req.update_reasoning_tokens(tok_id, [99])
            req.update_finish_state(1)
            self.assertFalse(req.finished())
            self.assertFalse(req.check_match_stop_str_prefix())

        # Closing </think>: still must NOT retroactively match __CUT__ in <think>
        req.output_ids.append(99)
        req.decoded_text += req.tokenizer.decode([99])
        req.update_reasoning_tokens(99, [99])
        req.update_finish_state(1)
        self.assertTrue(req._is_reasoning_over)
        self.assertEqual(req.reasoning_tokens, 6)
        self.assertFalse(req.finished())

        # Answer phase: "BEGIN" -> still running
        req.output_ids.append(11)
        req.decoded_text += req.tokenizer.decode([11])
        req.update_finish_state(1)
        self.assertFalse(req.finished())

        # Answer phase: "__" -> prefix match holds stream
        req.output_ids.append(12)
        req.decoded_text += req.tokenizer.decode([12])
        req.update_finish_state(1)
        self.assertFalse(req.finished())
        self.assertTrue(req.check_match_stop_str_prefix())

        # Answer phase: "CUT__" -> now finishes with __CUT__
        req.output_ids.append(13)
        req.decoded_text += req.tokenizer.decode([13])
        req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.to_json()["matched"], "__CUT__")
        self.assertEqual(req.finished_len, 9)

    def test_speculative_step_crossing_think_end_and_stop_str(self):
        req = self._make_req(require_reasoning=True, stop_strs=["__CUT__"])

        # Thinking tokens with __CUT__
        for tok_id in [10, 11, 12, 13]:
            req.output_ids.append(tok_id)
            req.update_reasoning_tokens(tok_id, [99])
            req.update_finish_state(1)
        self.assertFalse(req.finished())

        # One speculative step of 5 tokens: </think>, BEGIN, __, CUT__, END
        spec_tokens = [99, 11, 12, 13, 14]
        req.output_ids.extend(spec_tokens)
        req.update_reasoning_tokens(spec_tokens, [99])
        req.update_finish_state(len(spec_tokens))
        self.assertTrue(req._is_reasoning_over)
        self.assertEqual(req.reasoning_tokens, 5)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.to_json()["matched"], "__CUT__")
        # Truncates right after CUT__ (index 8), dropping trailing END
        self.assertEqual(req.finished_len, 8)

    def test_user_stop_token_ignored_during_think_but_eos_still_stops(self):
        req = self._make_req(require_reasoning=True, stop_token_ids=[50])
        req.output_ids.append(10)
        req.update_reasoning_tokens(10, [99])
        req.update_finish_state(1)

        # User stop_token_id during <think> is ignored
        req.output_ids.append(50)
        req.update_reasoning_tokens(50, [99])
        req.update_finish_state(1)
        self.assertFalse(req.finished())

        # Real EOS still finishes even during <think>
        req.output_ids.append(2)
        req.update_reasoning_tokens(2, [99])
        req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.to_json()["matched"], 2)

    def test_detokenizer_trim_matched_stop_respects_search_start(self):
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager

        mgr = object.__new__(DetokenizerManager)
        mgr.is_tool_call_parser_gpt_oss = False
        full = "Need copy: BEGIN__CUT__END</think>BEGIN__CUT__"
        after_think = full.index("</think>") + len("</think>")
        trimmed = mgr.trim_matched_stop(
            full,
            {"type": "stop", "matched": "__CUT__"},
            no_stop_trim=False,
            search_start=after_think,
        )
        self.assertEqual(trimmed, "Need copy: BEGIN__CUT__END</think>BEGIN")

    def test_non_thinking_stop_str_unchanged(self):
        req = self._make_req(require_reasoning=False, stop_strs=["__CUT__"])
        for tok_id in [11, 12, 13]:
            req.output_ids.append(tok_id)
            req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 3)


if __name__ == "__main__":
    unittest.main()
