"""DeepSeek-V4.1-Flash-1214 prompt encoding and tokenization boundaries.

The 1214 release changed the reference encoder so template control tokens are
tokenized as their IDs while the same spellings in user text and tool results
stay ordinary text.  These tests exercise that contract without loading a model
checkpoint.
"""

import copy
import unittest
from types import SimpleNamespace

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from sglang.srt.entrypoints.openai import encoding_dsv41
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _build_tokenizer():
    """A byte-level tokenizer with every V4.1 control token added."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tokenizer = Tokenizer(
        models.BPE(
            vocab={char: index for index, char in enumerate(alphabet)}, merges=[]
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    controls = [
        encoding_dsv41.bos_token,
        encoding_dsv41.eos_token,
        encoding_dsv41.thinking_start_token,
        encoding_dsv41.thinking_end_token,
        encoding_dsv41.dsml_token,
        encoding_dsv41.USER_SP_TOKEN,
        encoding_dsv41.ASSISTANT_SP_TOKEN,
        encoding_dsv41.SYSTEM_SP_TOKEN,
        encoding_dsv41.LATEST_REMINDER_SP_TOKEN,
        encoding_dsv41.IMAGE_PLACEHOLDER,
        *encoding_dsv41.DS_TASK_SP_TOKENS.values(),
        *encoding_dsv41._GROUNDING_TOKENS,
    ]
    tokenizer.add_tokens([AddedToken(token, special=True) for token in controls])
    return tokenizer


class TestDSV41Tokenization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = _build_tokenizer()
        cls.tokenizer = SimpleNamespace(backend_tokenizer=cls.backend)

    def _token_id(self, token):
        return self.backend.token_to_id(token)

    def test_literal_user_tokens_keep_template_boundaries(self):
        prompt = encoding_dsv41.encode_messages(
            [{"role": "user", "content": "Explain <think>, ｜DSML｜ and <｜ref｜>."}],
            thinking_mode="chat",
        )
        token_ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        self.assertEqual(token_ids[0], self._token_id(encoding_dsv41.bos_token))
        self.assertEqual(
            token_ids[-2:],
            [
                self._token_id(encoding_dsv41.ASSISTANT_SP_TOKEN),
                self._token_id(encoding_dsv41.thinking_end_token),
            ],
        )
        self.assertFalse(
            {
                self._token_id(encoding_dsv41.thinking_start_token),
                self._token_id(encoding_dsv41.dsml_token),
                self._token_id("<｜ref｜>"),
            }
            & set(token_ids)
        )
        self.assertEqual(
            self.backend.decode(token_ids, skip_special_tokens=False), str(prompt)
        )

    def test_tokenization_ignores_backend_padding_and_truncation(self):
        configured = Tokenizer.from_str(self.backend.to_str())
        configured.enable_padding(length=16, pad_id=2)
        configured.enable_truncation(max_length=2)
        wrapper = SimpleNamespace(backend_tokenizer=configured)
        prompt = encoding_dsv41.encode_messages(
            [{"role": "user", "content": "one two three four five six"}],
            thinking_mode="chat",
        )
        self.assertEqual(
            encoding_dsv41.tokenize_prompt(prompt, wrapper),
            encoding_dsv41.tokenize_prompt(prompt, self.tokenizer),
        )
        self.assertIsNotNone(configured.padding)
        self.assertIsNotNone(configured.truncation)

    def test_previous_prompt_is_literal_input_text(self):
        previous = encoding_dsv41.encode_messages(
            [{"role": "user", "content": "hello"}], thinking_mode="chat"
        )
        prompt = encoding_dsv41.encode_messages(
            [
                {"role": "user", "content": previous},
                {"role": "assistant", "content": "acknowledged"},
                {"role": "tool", "content": previous},
            ],
            thinking_mode="chat",
        )
        token_ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        self.assertEqual(token_ids.count(self._token_id(encoding_dsv41.bos_token)), 1)
        self.assertEqual(
            token_ids.count(self._token_id(encoding_dsv41.USER_SP_TOKEN)), 2
        )
        self.assertEqual(
            token_ids.count(self._token_id(encoding_dsv41.ASSISTANT_SP_TOKEN)), 2
        )
        self.assertEqual(
            self.backend.decode(token_ids, skip_special_tokens=False), str(prompt)
        )

    def test_grounding_tokens_only_control_in_assistant_content(self):
        text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
        prompt = encoding_dsv41.encode_messages(
            [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": "<｜box｜>1,2<｜/box｜>",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": '{"target": "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": text},
            ],
            thinking_mode="chat",
        )
        token_ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        for token in (
            "<｜/box｜>",
            "<｜box｜>",
            "<｜/ref｜>",
            "<｜ref｜>",
        ):
            self.assertEqual(token_ids.count(self._token_id(token)), 1, token)
        self.assertNotIn(self._token_id(encoding_dsv41.thinking_start_token), token_ids)
        self.assertIn(self._token_id(encoding_dsv41.dsml_token), token_ids)
        self.assertEqual(
            self.backend.decode(token_ids, skip_special_tokens=False), str(prompt)
        )

    def test_image_placeholders_keep_image_ids(self):
        prompt, media = encoding_dsv41.encode_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare <think> and <｜ref｜>:"},
                        {"type": "image_url", "image_url": {"url": "red.png"}},
                        {"type": "image_url", "image_url": {"url": "blue.png"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "answer.png"}},
                    ],
                },
            ],
            thinking_mode="chat",
            return_multi_modal_data=True,
        )
        token_ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        self.assertEqual(
            token_ids.count(self._token_id(encoding_dsv41.IMAGE_PLACEHOLDER)), 3
        )
        self.assertFalse(
            {
                self._token_id(encoding_dsv41.thinking_start_token),
                self._token_id("<｜ref｜>"),
            }
            & set(token_ids)
        )
        self.assertEqual(
            [image["url"] for image in media["images"]],
            ["red.png", "blue.png", "answer.png"],
        )
        self.assertEqual(
            self.backend.decode(token_ids, skip_special_tokens=False), str(prompt)
        )

    def test_literal_image_placeholder_is_not_an_image_token(self):
        prompt = encoding_dsv41.encode_messages(
            [
                {
                    "role": "user",
                    "content": (
                        f"look {encoding_dsv41.IMAGE_PLACEHOLDER} and <think>"
                    ),
                }
            ],
            thinking_mode="chat",
        )
        token_ids = encoding_dsv41.tokenize_prompt(prompt, self.tokenizer)
        self.assertNotIn(
            self._token_id(encoding_dsv41.IMAGE_PLACEHOLDER), token_ids
        )
        self.assertNotIn(
            self._token_id(encoding_dsv41.thinking_start_token), token_ids
        )
        self.assertEqual(
            self.backend.decode(token_ids, skip_special_tokens=False), str(prompt)
        )

    def test_developer_role_matches_system_rendering(self):
        prompt = encoding_dsv41.encode_messages(
            [
                {"role": "developer", "content": "Dev"},
                {"role": "user", "content": "Hi"},
            ],
            thinking_mode="chat",
        )
        self.assertTrue(
            str(prompt).startswith(
                "<｜begin▁of▁sentence｜><｜System｜>Dev<｜User｜>Hi"
            )
        )

    def test_tool_result_images_follow_prompt_order(self):
        image = encoding_dsv41.IMAGE_PLACEHOLDER
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "history.png"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": name,
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                    for name in ("a", "b")
                ],
            },
        ]
        results = [
            {
                "type": "tool_result",
                "tool_use_id": name,
                "content": [
                    {"type": "text", "text": f"result {name}"},
                    {"type": "image_url", "image_url": {"url": f"{name}.png"}},
                ],
            }
            for name in ("b", "a")
        ]
        for input_format in (
            "content_blocks",
            "tool_messages",
            "tool_content_blocks",
            "context",
        ):
            with self.subTest(input_format=input_format):
                if input_format in ("tool_messages", "tool_content_blocks"):
                    content_field = (
                        "content_blocks"
                        if input_format == "tool_content_blocks"
                        else "content"
                    )
                    messages = history + [
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            content_field: block["content"],
                        }
                        for block in results
                    ]
                    context = []
                elif input_format == "context":
                    messages = [{"role": "user", "content_blocks": results}]
                    context = history
                else:
                    messages = history + [{"role": "user", "content_blocks": results}]
                    context = []
                original = copy.deepcopy((messages, context))

                prompt, media = encoding_dsv41.encode_messages(
                    messages,
                    thinking_mode="chat",
                    context=context,
                    return_multi_modal_data=True,
                )

                self.assertTrue(
                    str(prompt).endswith(
                        f"<｜User｜><tool_result>result a\n\n{image}</tool_result>\n\n"
                        f"<tool_result>result b\n\n{image}</tool_result>"
                        "<｜Assistant｜></think>"
                    ),
                    prompt,
                )
                expected_urls = (
                    ["a.png", "b.png"]
                    if context
                    else ["history.png", "a.png", "b.png"]
                )
                self.assertEqual(
                    media, {"images": [{"url": url} for url in expected_urls]}
                )
                self.assertEqual((messages, context), original)

    def test_tool_result_does_not_drop_current_turn_thinking(self):
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "q2"},
            {
                "role": "assistant",
                "reasoning_content": "r2",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "value"},
        ]
        prompt = encoding_dsv41.encode_messages(
            messages, thinking_mode="thinking", drop_thinking=True
        )
        self.assertIn(
            "<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>", prompt
        )
        self.assertNotIn("r1", prompt)
        self.assertIn("<think>r2</think>", prompt)
        self.assertTrue(
            str(prompt).endswith(
                "<tool_result>value</tool_result><｜Assistant｜><think>"
            )
        )

        next_turn = encoding_dsv41.encode_messages(
            messages + [{"role": "user", "content": "q3"}],
            thinking_mode="thinking",
        )
        self.assertNotIn("r2", next_turn)
        self.assertTrue(str(next_turn).endswith("q3<｜Assistant｜><think>"))


class TestLiteralImagePlaceholder(unittest.TestCase):
    """SGLang keeps a quoted image placeholder as text instead of rejecting it."""

    def _assert_literal_text(self, prompt):
        self.assertNotIn(encoding_dsv41.IMAGE_PLACEHOLDER, prompt)
        self.assertIn("<|deepseek_image|>", prompt)
        specials = [prompt[start:end] for start, end in prompt.special_spans]
        self.assertFalse(
            any(
                encoding_dsv41.IMAGE_PLACEHOLDER in token
                or "<|deepseek_image|>" in token
                for token in specials
            )
        )

    def test_tool_result_literal_placeholder_is_text(self):
        messages = [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "calling tool",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"query": "q"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "a",
                "content": (
                    f"result mentions {encoding_dsv41.IMAGE_PLACEHOLDER} literally"
                ),
            },
        ]
        prompt, media = encoding_dsv41.encode_messages(
            messages, thinking_mode="chat", return_multi_modal_data=True
        )
        self.assertEqual(media["images"], [])
        self._assert_literal_text(prompt)

    def test_user_text_block_literal_placeholder_is_text(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "please explain "
                            f"{encoding_dsv41.IMAGE_PLACEHOLDER}"
                        ),
                    }
                ],
            },
        ]
        prompt, media = encoding_dsv41.encode_messages(
            messages, thinking_mode="chat", return_multi_modal_data=True
        )
        self.assertEqual(media["images"], [])
        self._assert_literal_text(prompt)

    def test_string_content_literal_placeholder_is_text(self):
        messages = [
            {
                "role": "user",
                "content": (
                    "What does the token "
                    f"{encoding_dsv41.IMAGE_PLACEHOLDER} mean?"
                ),
            },
        ]
        prompt, media = encoding_dsv41.encode_messages(
            messages, thinking_mode="thinking", return_multi_modal_data=True
        )
        self.assertEqual(media["images"], [])
        self._assert_literal_text(prompt)

    def test_reasoning_content_literal_placeholder_is_text(self):
        messages = [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "reasoning_content": (
                    f"thinking about {encoding_dsv41.IMAGE_PLACEHOLDER}"
                ),
                "content": "answer",
            },
        ]
        prompt = encoding_dsv41.encode_messages(
            messages, thinking_mode="thinking", drop_thinking=False
        )
        self._assert_literal_text(prompt)

    def test_context_messages_literal_placeholder_does_not_raise(self):
        context = [
            {
                "role": "user",
                "content": (
                    f"earlier turn said {encoding_dsv41.IMAGE_PLACEHOLDER}"
                ),
            },
            {"role": "assistant", "content": "earlier answer"},
        ]
        original = copy.deepcopy(context)
        prompt = encoding_dsv41.encode_messages(
            [{"role": "user", "content": "follow-up"}],
            thinking_mode="chat",
            context=context,
        )
        self.assertIn("follow-up", prompt)
        self.assertEqual(context, original)

    def test_caller_messages_are_not_mutated(self):
        messages = [
            {
                "role": "user",
                "content": f"echo {encoding_dsv41.IMAGE_PLACEHOLDER} back",
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "again"},
        ]
        original = copy.deepcopy(messages)
        encoding_dsv41.encode_messages(messages, thinking_mode="chat")
        self.assertEqual(messages, original)

    def test_real_image_block_still_inserts_placeholder(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    },
                    {"type": "text", "text": "what is this?"},
                ],
            },
        ]
        prompt, media = encoding_dsv41.encode_messages(
            messages, thinking_mode="chat", return_multi_modal_data=True
        )
        self.assertEqual(str(prompt).count(encoding_dsv41.IMAGE_PLACEHOLDER), 1)
        self.assertEqual(
            media, {"images": [{"url": "https://example.com/cat.png"}]}
        )

    def test_double_encoded_tool_arguments_use_object_parameters(self):
        import json

        arguments = json.dumps(json.dumps({"target": "value"}))
        prompt = encoding_dsv41.encode_messages(
            [
                {"role": "user", "content": "question"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": arguments},
                        }
                    ],
                },
            ],
            thinking_mode="chat",
        )
        self.assertIn(
            '<｜DSML｜ parameter name="target" string="true">value</｜DSML｜ parameter>',
            prompt,
        )
        self.assertNotIn('name="arguments" string="true">', prompt)


if __name__ == "__main__":
    unittest.main()
