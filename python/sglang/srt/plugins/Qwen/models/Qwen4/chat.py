"""Register chat handling for the Qwen4 tokenizer and released checkpoint."""

from typing import Literal, Union

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
    StreamingParseResult,
)

from .tool_detector import Qwen4Detector


class ReasoningDetector(BaseReasoningFormatDetector):
    def __init__(
        self,
        stream_reasoning=True,
        force_reasoning=True,
        previous_content="",
        continue_final_message=False,
        force_nonempty_content=False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
            previous_content=previous_content,
            continue_final_message=continue_final_message,
            force_nonempty_content=force_nonempty_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
        )
        self._in_reasoning = bool(
            force_reasoning and "</think>" not in previous_content
        )

    def _detect_and_parse_impl(self, text):
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=text)
        reasoning, _, answer = text.partition("</think>")
        return StreamingParseResult(reasoning_text=reasoning, normal_text=answer)


def is_qwen4(service):
    return any(
        cls.__name__.startswith("Qwen4Tokenizer")
        for cls in type(service.tokenizer_manager.tokenizer).__mro__
    )


def process(original, service, request, *args, **kwargs):
    if is_qwen4(service):
        opts = {
            **(service.default_chat_template_kwargs or {}),
            **(request.chat_template_kwargs or {}),
        }
        effort = opts.get("reasoning_effort", request.reasoning_effort)
        effort = {
            "none": "off",
            "minimal": "low",
            "medium": "high",
            "max": "xhigh",
        }.get(effort, effort)
        if opts.get("enable_thinking") is False:
            effort = "off"
        if effort is not None:
            opts.update(
                reasoning_effort=effort, enable_thinking=effort not in ("off", 0)
            )
        # Keep Qwen4's special </think> token until the parser splits off the
        # answer. Apply the upstream fix here only for separate reasoning.
        # https://github.com/sgl-project/sglang/pull/56457
        if service.reasoning_parser == "qwen4" and request.separate_reasoning:
            request.skip_special_tokens = False
        request.chat_template_kwargs = opts
        request.reasoning_effort = None
    return original(service, request, *args, **kwargs)


def reasoning(original, service, request):
    if is_qwen4(service):
        return (request.chat_template_kwargs or {}).get("enable_thinking", True)
    return original(service, request)


def probe(original, service):
    return is_qwen4(service) or original(service)


def auto(original, server_args):
    import json
    from pathlib import Path

    config = Path(server_args.model_path) / "config.json"
    if (
        config.is_file()
        and json.loads(config.read_text()).get("model_type") == "qwen4_moe"
    ):
        from sglang.srt.parser.template_detection import (
            declare_resolution,
            resolving_view,
        )

        cfg = resolving_view(server_args)
        resolved = {
            name: "qwen4"
            for name in ("reasoning_parser", "tool_call_parser")
            if getattr(cfg, name) == "auto"
        }
        if resolved:
            declare_resolution(server_args, "qwen4-plugin", **resolved)
        return
    return original(server_args)


def register():
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    field = ChatCompletionRequest.model_fields["reasoning_effort"]
    field.annotation = Union[field.annotation, Literal["off"]]
    ChatCompletionRequest.model_rebuild(force=True)
    FunctionCallParser.ToolCallParserEnum["qwen4"] = Qwen4Detector
    ReasoningParser.DetectorMap["qwen4"] = ReasoningDetector
    base = "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat."
    for target, func in (
        (base + "_process_messages", process),
        (base + "_get_reasoning_from_request", reasoning),
        (base + "_probe_prompt_text_round_trip", probe),
        (base + "_engine_prompt", engine_prompt),
        (
            "sglang.srt.parser.template_manager.TemplateManager.load_chat_template",
            media_template,
        ),
        (
            "sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.process_and_combine_mm_data_async",
            combine,
        ),
        ("sglang.srt.parser.template_detection.resolve_auto_parsers", auto),
    ):
        HookRegistry.register(target, func, HookType.AROUND)


def media_template(original, manager, tokenizer_manager, chat_template_arg, model_path):
    result = original(manager, tokenizer_manager, chat_template_arg, model_path)
    if not chat_template_arg and any(
        c.__name__.startswith("Qwen4Tokenizer")
        for c in type(tokenizer_manager.tokenizer).__mro__
    ):
        manager._jinja_template_content_format = "openai"
    return result


def engine_prompt(original, service, processed_messages, is_multimodal):
    if is_qwen4(service) and isinstance(processed_messages.prompt_ids, list):
        return "input_ids", processed_messages.prompt_ids
    return original(service, processed_messages, is_multimodal)


def combine(original, processor, base_output, *args, **kwargs):
    if type(processor._processor).__name__ == "Qwen4VLProcessor" and isinstance(
        base_output.input_ids, list
    ):
        kwargs["input_ids"] = base_output.input_ids
    return original(processor, base_output, *args, **kwargs)
