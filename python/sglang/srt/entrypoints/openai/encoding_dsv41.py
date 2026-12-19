# Adapted from the DeepSeek-V4.1-Flash-1214 release reference implementation.
"""Encode DeepSeek-V4.1 chat messages.

Mid-conversation system messages trigger the assistant generation header.
Template control-token boundaries are preserved for ``tokenize_prompt``.
"""

import copy
import json
import re
from functools import lru_cache
from string import Formatter
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# ============================================================
# Special Tokens
# ============================================================

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
SYSTEM_SP_TOKEN = "<｜System｜>"
LATEST_REMINDER_SP_TOKEN = "<｜latest_reminder｜>"

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

# Task special tokens for internal classification tasks
DS_TASK_SP_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())


class _Prompt(str):
    """Keep template control-token boundaries without changing the prompt text."""

    special_spans: Tuple[Tuple[int, int], ...]

    def __new__(
        cls,
        text: str,
        special_spans: Tuple[Tuple[int, int], ...] = (),
    ) -> "_Prompt":
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])


def _join_prompts(parts: Iterable[str], separator: str = "") -> _Prompt:
    texts: List[str] = []
    spans: List[Tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend(
                (start + offset, end + offset) for start, end in part.special_spans
            )
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> _Prompt:
    return _Prompt(text, ((0, len(text)),) if text else ())


def _format_prompt(template: str, **values: object) -> _Prompt:
    parts: List[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            assert not format_spec and conversion is None
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ""))
    return _join_prompts(parts)


_GROUNDING_TOKENS = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile(
    "|".join(re.escape(token) for token in _GROUNDING_TOKENS)
)


def _assistant_content(text: str) -> _Prompt:
    # These eight grounding markers can be generated and passed back by the assistant.
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    spans.extend(match.span() for match in _GROUNDING_PATTERN.finditer(text))
    return _Prompt(text, tuple(sorted(spans)))


def _strip_input_spans(value: Any) -> Any:
    """Discard caller-supplied control annotations in already-copied message data."""
    if isinstance(value, _Prompt):
        return str(value)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _strip_input_spans(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _strip_input_spans(item)
    return value


def _tokenizer_cache_key(backend: Any) -> Tuple[int, int]:
    try:
        return (
            backend.get_vocab_size(with_added_tokens=False),
            len(backend.get_added_tokens_decoder()),
        )
    except (AttributeError, TypeError):
        data = json.loads(backend.to_str())
        return (
            len(data.get("model", {}).get("vocab", {})),
            len(data.get("added_tokens", [])),
        )


@lru_cache(maxsize=2)
def _literal_tokenizer(
    backend: Any, _model_vocab_size: int, _added_token_count: int
) -> Tuple[Any, Dict[str, int]]:
    # Both counts are part of the cache key, so vocabulary additions invalidate the snapshot.
    # Keep only two backend copies; do not attach caches to caller-owned tokenizer objects.
    data = json.loads(backend.to_str())
    special_ids = {token["content"]: token["id"] for token in data["added_tokens"]}
    data["added_tokens"] = []
    # HF batch encoding can leave these enabled. Never pad/truncate individual slices.
    data["padding"] = None
    data["truncation"] = None
    try:
        literal = type(backend).from_str(json.dumps(data, ensure_ascii=False))
    except (AttributeError, TypeError):
        # fastokens exposes a JSON constructor but no ``from_str``; the reference
        # ``tokenizers`` backend can load the same stripped JSON.
        from tokenizers import Tokenizer

        literal = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    return literal, special_ids


def tokenize_prompt(
    prompt: str,
    tokenizer: Any,
    special_token_ids: Optional[Dict[str, int]] = None,
) -> List[int]:
    """Tokenize an intact encode_messages result with a fast tokenizer.

    Template markers retain their IDs; same-named text in user input and tool results
    is encoded as ordinary text. Converting or serializing the prompt to a plain str
    loses these boundaries and is rejected. The tokenizer is not modified.
    """
    if not isinstance(prompt, _Prompt):
        raise TypeError(
            "Use the intact prompt returned by encode_messages() or encode_case()"
        )
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError("tokenize_prompt requires a Hugging Face fast tokenizer")
    # Including added tokens in get_vocab_size merges the entire vocabulary on every call.
    # Model size and the small added-token table provide the same invalidation without that scan.
    plain, special_ids = _literal_tokenizer(
        backend, *_tokenizer_cache_key(backend)
    )
    overrides = special_token_ids or {}
    token_ids: List[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            token_ids.extend(
                plain.encode(prompt[cursor:start], add_special_tokens=False).ids
            )
        token = prompt[start:end]
        token_id = overrides.get(token, special_ids.get(token))
        if token_id is None:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        token_ids.append(token_id)
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(
            plain.encode(prompt[cursor:], add_special_tokens=False).ids
        )
    return token_ids


# ============================================================
# Templates
# ============================================================

system_msg_template: str = "{content}"
user_msg_template: str = "{content}"
latest_reminder_msg_template: str = "{content}"
assistant_msg_template: str = "{reasoning}{content}{tool_calls}" + eos_token
assistant_msg_wo_eos_template: str = "{reasoning}{content}{tool_calls}"
thinking_template: str = "{reasoning_content}"

response_format_template: str = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"

tool_calls_block_name: str = " calls"
tool_call_tag_name: str = " invoke"
tool_parameter_tag_name: str = " parameter"

tool_call_template: str = '<{dsml_token}{tool_call_tag_name} name="{name}">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>'
tool_calls_template = (
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
)

tool_output_template: str = "<tool_result>{content}</tool_result>"

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 50,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}
DEFAULT_REASONING_EFFORT = "high"

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

# ============================================================
# Utility Functions
# ============================================================


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except:
        return json.dumps(value, ensure_ascii=True)


def tools_from_openai_format(tools):
    return [tool["function"] for tool in tools]


def tool_calls_from_openai_format(tool_calls):
    return [
        {
            "name": tool_call["function"]["name"],
            "arguments": tool_call["function"]["arguments"],
        }
        for tool_call in tool_calls
    ]


def encode_arguments_to_dsml(tool_call: Dict[str, Any]) -> str:
    p_dsml_template = (
        '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
        "{value}</{dsml_token}{tool_parameter_tag_name}>"
    )
    P_dsml_strs = []

    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        # Tolerate JSON strings, including double-encoded ones.
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}

    for k, v in arguments.items():
        P_dsml_strs.append(
            _format_prompt(
                p_dsml_template,
                dsml_token=_special(dsml_token),
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=_assistant_content(str(k)),
                is_str="true" if isinstance(v, str) else "false",
                value=_assistant_content(v if isinstance(v, str) else to_json(v)),
            )
        )

    return _join_prompts(P_dsml_strs, "\n")


def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]]) -> str:
    tools_json = [to_json(t) for t in tools]

    return _format_prompt(
        TOOLS_TEMPLATE,
        tool_schemas="\n".join(tools_json),
        dsml_token=_special(dsml_token),
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=_special(thinking_start_token),
        thinking_end_token=_special(thinking_end_token),
    )


def render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: Union[str, int, None],
) -> str:
    """Render the numeric reasoning effort prefix (thinking mode, index 0 only)."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if not (
        (type(effort) is int and 1 <= effort <= 100)
        or effort in REASONING_EFFORT_MAPPINGS
    ):
        raise ValueError(
            f"Invalid reasoning effort for deepseek_v41: {effort!r}, should be "
            f"int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}"
        )
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ""


def find_last_user_index(messages: List[Dict[str, Any]]) -> int:
    """Mid-conversation system messages also count as user messages here;
    they trigger the assistant generation header.
    User messages containing only tool results do not start a new turn.
    """
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role in ["user", "developer"] or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url")
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def attach_task_to_last_user_message(messages: List[Dict[str, Any]], task: str) -> None:
    """Set `task` on the most recent user/developer message; raise if none exists."""
    idx = find_last_user_index(messages)
    if idx == -1:
        raise ValueError(
            "`task` requires at least one message with role='user' or 'developer'."
        )
    messages[idx]["task"] = task


# ============================================================
# Message Rendering
# ============================================================


def render_message(
    index: int,
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: Union[str, int, None] = None,
) -> str:
    assert 0 <= index < len(messages)
    assert thinking_mode in [
        "chat",
        "thinking",
    ], f"Invalid thinking_mode `{thinking_mode}`"

    msg = messages[index]
    last_user_idx = find_last_user_index(messages)

    role = msg.get("role")
    if role == "developer":
        role = "system"
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    reasoning_effort_prompt = render_reasoning_effort(
        index, thinking_mode, reasoning_effort
    )
    # Index 0 also emits the system token for the effort prompt, even before a user.
    prompt = _special(
        SYSTEM_SP_TOKEN
        if index == 0 and (reasoning_effort_prompt or role == "system")
        else ""
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            prompt += _special(SYSTEM_SP_TOKEN)
        prompt += _format_prompt(system_msg_template, content=content or "")
        if tools:
            prompt += "\n\n" + escape_image_placeholder(render_tools(tools))
        if response_format:
            prompt += "\n\n" + response_format_template.format(
                schema=escape_image_placeholder(to_json(response_format))
            )

    elif role == "user":
        prompt += _special(USER_SP_TOKEN)

        # Handle content blocks (tool results mixed with text)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = _join_prompts(text_parts, "\n\n")
                    parts.append(
                        _format_prompt(tool_output_template, content=tool_content)
                    )
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += _join_prompts(parts, "\n\n")
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += _special(LATEST_REMINDER_SP_TOKEN) + _format_prompt(
            latest_reminder_msg_template, content=content
        )

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        thinking_part = ""
        tc_content = ""

        if tool_calls:
            tc_list = [
                _format_prompt(
                    tool_call_template,
                    dsml_token=_special(dsml_token),
                    tool_call_tag_name=tool_call_tag_name,
                    name=tc.get("name"),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content += "\n\n" + _format_prompt(
                tool_calls_template,
                dsml_token=_special(dsml_token),
                tool_calls=escape_image_placeholder(
                    _join_prompts(tc_list, "\n")
                ),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = _assistant_content(content or "")
        rc = _assistant_content(reasoning_content or "")

        # Check if previous message has a task - if so, this is a task output (no thinking)
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt(
                    thinking_template, reasoning_content=rc
                ) + _special(thinking_end_token)
            else:
                thinking_part = ""

        if wo_eos:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                assistant_msg_template.replace(eos_token, "{eos}"),
                eos=_special(eos_token),
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
    else:
        raise NotImplementedError(f"Unknown role: {role}")

    # Append transition tokens based on what follows
    if index + 1 < len(messages) and messages[index + 1].get("role") not in [
        "assistant",
        "latest_reminder",
    ]:
        return prompt

    task = messages[index].get("task")
    if task is not None:
        # Task special token for internal classification tasks
        assert task in VALID_TASKS, (
            f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
        )
        task_sp_token = DS_TASK_SP_TOKENS[task]

        if task != "action":
            # Non-action tasks: append task sp token directly after the message
            prompt += _special(task_sp_token)
        else:
            # Action task: append Assistant + thinking token + action sp token
            prompt += _special(ASSISTANT_SP_TOKEN)
            prompt += _special(
                thinking_end_token
                if thinking_mode != "thinking"
                else thinking_start_token
            )
            prompt += _special(task_sp_token)

    elif role == "user" or (role == "system" and index > 0):
        # Normal generation: append Assistant + thinking token
        prompt += _special(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == "thinking":
            prompt += _special(thinking_start_token)
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt += _special(thinking_start_token)
        else:
            prompt += _special(thinking_end_token)

    return prompt


# ============================================================
# Preprocessing
# ============================================================


def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tool results are encoded within user messages;
    DeepSeek-V4.1 has no standalone tool role.
    """
    merged: List[Dict[str, Any]] = []

    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        role = msg.get("role")
        if role == "developer":
            # The serving/recipe conversion maps developer messages to system
            # messages; render them with <｜System｜> like the reference.
            role = "system"
            msg["role"] = role

        if role == "tool":
            # Convert tool message to a user message with tool_result block
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            # Merge into previous message if it's already a user (merged tool)
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append(
                    {
                        "role": "user",
                        "content_blocks": [tool_block],
                    }
                )
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = (
                    content
                    if isinstance(content, list)
                    else [{"type": "text", "text": content}]
                )
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                # Keeps structured content and every message-level field.
                new_msg = msg
                new_msg["content_blocks"] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)

    return merged


def sort_tool_results_by_call_order(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    last_tool_call_order: Dict[str, int] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx

        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [
                b for b in msg["content_blocks"] if b.get("type") == "tool_result"
            ]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks

    return messages


# ============================================================
# Vision Message Preprocessing
# ============================================================


def _is_image_block(block: Dict[str, Any]) -> bool:
    return isinstance(block, dict) and block.get("type") == "image_url"


def _extract_image(block: Dict[str, Any]) -> Dict[str, Any]:
    image_url = block.get("image_url")
    url = image_url if isinstance(image_url, str) else (image_url or {}).get("url", "")
    if not url:
        raise ValueError("Image block does not contain a valid source")
    return {"url": url}


def escape_image_placeholder(text: str) -> str:
    """Reserve the fullwidth placeholder for actual image_url blocks."""
    if IMAGE_PLACEHOLDER not in text:
        return text
    if not isinstance(text, _Prompt):
        return text.replace(IMAGE_PLACEHOLDER, "<|deepseek_image|>")
    parts: List[str] = []
    spans: List[Tuple[int, int]] = []
    offset = 0
    cursor = 0
    for start, end in text.special_spans:
        plain = text[cursor:start].replace(
            IMAGE_PLACEHOLDER, "<|deepseek_image|>"
        )
        parts.append(plain)
        offset += len(plain)
        token = text[start:end]
        spans.append((offset, offset + len(token)))
        parts.append(token)
        offset += len(token)
        cursor = end
    parts.append(
        text[cursor:].replace(IMAGE_PLACEHOLDER, "<|deepseek_image|>")
    )
    return _Prompt("".join(parts), tuple(spans))


def _process_image_blocks(
    blocks: List[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Replace image blocks with placeholders and collect their records in order.

    Literal image-placeholder tokens in user-supplied text are escaped so they
    can never be mistaken for the placeholder inserted for real image content.
    """
    new_blocks: List[Any] = []
    images: List[Dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": _special(image_placeholder)})
            images.append(_extract_image(block))
            continue

        if block.get("type") == "tool_result":
            content = block.get("content")
            if isinstance(content, list):
                content, nested_images = _process_image_blocks(
                    content, image_placeholder
                )
                images.extend(nested_images)
                block = {**block, "content": content}
            elif isinstance(content, str):
                block = {**block, "content": escape_image_placeholder(content)}
        elif block.get("type") == "text" and isinstance(block.get("text"), str):
            block = {**block, "text": escape_image_placeholder(block["text"])}
        new_blocks.append(block)
    return new_blocks, images


def process_image_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    processed: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        for field in ("content", "reasoning_content"):
            if isinstance(msg.get(field), str):
                msg[field] = escape_image_placeholder(msg[field])

        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")

        if msg.get("content_blocks"):
            msg["content_blocks"], message_images = _process_image_blocks(
                msg["content_blocks"]
            )
            images.extend(message_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = _join_prompts(texts, "\n\n")

        processed.append(msg)
    return processed, images


# ============================================================
# Main Encoding Function
# ============================================================


def _drop_thinking_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            msg = copy.copy(msg)
            msg.pop("reasoning_content", None)
            result.append(msg)
        # developer and other roles before last_user_idx are dropped

    return result


def _encode_messages_text(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Union[str, int, None] = None,
) -> str:
    """Encode preprocessed (text-only) messages into the V4.1 prompt format."""
    context = context if context else []

    full_messages = context + messages

    prompt = _special(
        bos_token if add_default_bos_token and len(context) == 0 else ""
    )

    # Resolve drop_thinking: if any message has tools defined, don't drop thinking
    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    if thinking_mode == "thinking" and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(context))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)

    for idx in range(num_to_render):
        prompt += render_message(
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
        )

    return prompt


def encode_messages(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Union[str, int, None] = None,
    return_multi_modal_data: bool = False,
) -> Any:
    """Encode a list of messages into the DeepSeek-V4.1 prompt format.

    Returns the prompt string, or ``(prompt, {"images": [...]})`` when
    ``return_multi_modal_data`` is set; the image records are in prompt order.
    """
    # Collect images only after tool results are in their final prompt order.
    context = merge_tool_messages(context or [])
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context) :]
    processed_context, _ = process_image_messages(context) if context else ([], [])
    processed_messages, images = process_image_messages(messages)
    prompt = _encode_messages_text(
        processed_messages,
        thinking_mode=thinking_mode,
        context=processed_context if processed_context else None,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=reasoning_effort,
    )
    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt
