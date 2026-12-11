import json
import logging
import re
from typing import Optional

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.core_types import StreamingParseResult, ToolCallItem
from sglang.srt.function_call.deepseekv32_detector import (
    DeepSeekV32Detector,
    _reject_json_constant,
)

logger = logging.getLogger(__name__)


def _longest_prefix_suffix(text: str, targets: tuple[str, ...]) -> int:
    """Return length of the longest suffix of `text` that is a strict prefix of any target."""
    if not text:
        return 0
    max_hold = 0
    for target in targets:
        limit = min(len(text), len(target) - 1)
        for k in range(limit, max_hold, -1):
            if text.endswith(target[:k]):
                max_hold = k
                break
    return max_hold


def _json_escape_fragment(fragment: str) -> str:
    """JSON-escape a string slice without surrounding quotes.

    Because Python 3 strings are Unicode codepoint sequences, this is
    homomorphic over concatenation: escape(a) + escape(b) == escape(a + b).
    """
    if not fragment:
        return ""
    return json.dumps(fragment, ensure_ascii=False)[1:-1]


class DeepSeekV41Detector(DeepSeekV32Detector):
    """DeepSeek V4.1 DSML detector with incremental argument streaming.

    The leading space in each tag name below is intentional, not a typo.
    """

    tool_calls_block_name = " calls"
    invoke_tag_name = " invoke"
    parameter_tag_name = " parameter"
    strip_string_param_value: bool = False

    # The encoder joins an assistant turn's content and its calls block with a
    # blank line, and renders it even when there is no content.
    tool_calls_prefix = "\n\n"
    think_end_token = "</think>"

    def __init__(self):
        super().__init__()
        parameter = f"{self.dsml_token}{self.parameter_tag_name}"
        invoke = f"{self.dsml_token}{self.invoke_tag_name}"
        self.param_start_token = f"<{parameter}"
        self.param_end_token = f"</{parameter}>"
        self.invoke_open_re = re.compile(
            rf'<{invoke}\s+name="(?P<name>[^"]+)"\s*(?P<close>/>|>)',
            re.DOTALL,
        )
        self.param_open_re = re.compile(
            rf'<{parameter}\s+name="(?P<name>[^"]+)"(?:\s+string="(?P<string>[^"]+)")?\s*>',
            re.DOTALL,
        )
        # Degraded bare XML tags (missing the `｜DSML｜` prefix) occasionally
        # emitted in very long agent contexts.
        self._bare_param_open_re = re.compile(
            r'<parameter\s+name="(?P<name>[^"]+)"(?:\s+string="(?P<string>[^"]+)")?\s*>',
            re.DOTALL,
        )
        self._bare_param_end_token = "</parameter>"
        self._bare_invoke_end_token = "</invoke>"

        # Incremental streaming state machine
        self._state: str = "NORMAL"  # NORMAL | IN_CALLS | IN_INVOKE | IN_STRING_PARAM | IN_NONSTRING_PARAM | IN_JSON_BODY
        self._active_tool_id: int = -1
        self._active_tool_name: str = ""
        self._active_param_name: str = ""
        self._active_param_count: int = 0
        self._active_invoke_mode: Optional[str] = None  # None | "xml" | "json"
        self._active_degraded: bool = False
        self._active_close_tags: tuple[str, ...] = (self.invoke_end_token,)
        self._active_param_end_tags: tuple[str, ...] = (self.param_end_token,)
        self._json_or_nonstring_buf: str = ""
        self._has_emitted_any_tool: bool = False

    def get_structural_tag_name(self) -> Optional[str]:
        return "deepseek_v4_1"

    def _tool_names(self, tools: list[Tool]) -> list[str]:
        return [
            t.function.name
            for t in (tools or [])
            if getattr(t, "function", None) is not None and t.function.name
        ]

    def _degraded_invoke_re(self, tools: list[Tool]) -> Optional[re.Pattern]:
        names = self._tool_names(tools)
        parts = [r'<invoke\s+name="(?P<inv_name>[^"]+)"\s*(?P<inv_close>/>|>)']
        if names:
            escaped = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
            # Match `<Bash">` or `<Bash>` only when followed by `<parameter`
            parts.append(
                rf'<(?P<tag_name>{escaped})(?:"|\s[^>]*)?>\s*(?=<parameter\b)'
            )
        return re.compile("|".join(parts), re.DOTALL)

    def _emit_delta(
        self,
        calls: list[ToolCallItem],
        tool_index: int,
        name: Optional[str],
        params_delta: str,
    ) -> None:
        while len(self.prev_tool_call_arr) <= tool_index:
            self.prev_tool_call_arr.append({})
        while len(self.streamed_args_for_tool) <= tool_index:
            self.streamed_args_for_tool.append("")

        if params_delta:
            self.streamed_args_for_tool[tool_index] += params_delta
        if name is not None:
            self.prev_tool_call_arr[tool_index] = {
                "name": name,
                "arguments": self.streamed_args_for_tool[tool_index],
            }
        elif self.prev_tool_call_arr[tool_index]:
            self.prev_tool_call_arr[tool_index]["arguments"] = (
                self.streamed_args_for_tool[tool_index]
            )

        # Coalesce consecutive argument-only deltas for the same tool within one call.
        if (
            calls
            and name is None
            and calls[-1].tool_index == tool_index
        ):
            calls[-1].parameters = (calls[-1].parameters or "") + params_delta
            return

        calls.append(
            ToolCallItem(
                tool_index=tool_index,
                name=name,
                parameters=params_delta,
            )
        )

    def _start_invoke(
        self,
        calls: list[ToolCallItem],
        func_name: str,
        *,
        self_closing: bool,
        degraded: bool,
    ) -> None:
        if self.current_tool_id == -1:
            self.current_tool_id = 0
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []
        self._has_emitted_any_tool = True
        tid = self.current_tool_id

        if self_closing:
            self._emit_delta(calls, tid, func_name, "{}")
            self.current_tool_id += 1
            self._state = "IN_CALLS"
            return

        self._active_tool_id = tid
        self._active_tool_name = func_name
        self._active_param_name = ""
        self._active_param_count = 0
        self._active_invoke_mode = None
        self._active_degraded = degraded
        if degraded:
            self._active_close_tags = (
                self.invoke_end_token,
                self._bare_invoke_end_token,
                f"</{func_name}>",
                self.eot_token,
            )
            self._active_param_end_tags = (
                self.param_end_token,
                self._bare_param_end_token,
            )
        else:
            self._active_close_tags = (self.invoke_end_token,)
            self._active_param_end_tags = (self.param_end_token,)
        self._json_or_nonstring_buf = ""
        self._emit_delta(calls, tid, func_name, "")
        self._state = "IN_INVOKE"

    def _close_active_invoke(self, calls: list[ToolCallItem]) -> None:
        tid = self._active_tool_id
        if self._active_invoke_mode == "xml":
            self._emit_delta(calls, tid, None, "}")
        elif self._active_invoke_mode is None:
            # Empty invoke body (zero-arg tool call)
            self._emit_delta(calls, tid, None, "{}")
        # For "json" mode, the full JSON object was emitted before closing.
        self.current_tool_id = tid + 1
        self._active_tool_id = -1
        self._active_tool_name = ""
        self._active_param_name = ""
        self._active_param_count = 0
        self._active_invoke_mode = None
        self._active_degraded = False
        self._json_or_nonstring_buf = ""
        self._state = "IN_CALLS"

    def _find_earliest_tag(
        self, text: str, tags: tuple[str, ...]
    ) -> tuple[int, str]:
        best_idx = -1
        best_tag = ""
        for tag in tags:
            idx = text.find(tag)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
                best_tag = tag
        return best_idx, best_tag

    def _hold_len_for_normal(self, text: str, tools: list[Tool]) -> int:
        """Compute trailing characters to keep buffered in NORMAL state so a
        split DSML or degraded tool-tag opener is never leaked as prose."""
        bar = self.dsml_token[0]
        targets = [
            self.bot_token,
            self.invoke_start_token,
            self.eot_token,
            self.invoke_end_token,
            f"<{bar}",
            f"</{bar}",
            "<invoke",
            "</invoke>",
            "<parameter",
            "</parameter>",
        ]
        hold = _longest_prefix_suffix(text, tuple(targets))

        # Also check if the tail has an incomplete `<invoke ...>` or `<ToolName"> <param...`
        # waiting for `>` or `<parameter`. Scan from the start of a bounded tail window
        # (not just `rfind("<")`) because `<Bash"> <param` already contains a second `<`.
        names = self._tool_names(tools)
        max_tail = max((len(n) for n in names), default=8) + 32
        window_start = max(0, len(text) - max_tail)
        pos = text.find("<", window_start)
        while pos != -1:
            tail = text[pos:]
            if (
                tail.startswith("<invoke")
                or tail.startswith(f"<{bar}")
                or tail.startswith(f"</{bar}")
            ):
                hold = max(hold, len(tail))
                break
            if names:
                matched_tool = False
                for n in names:
                    if f"<{n}".startswith(tail) or tail.startswith(f"<{n}"):
                        if "\n\n" not in tail and not re.search(
                            r">\s*[^<\s]", tail
                        ):
                            hold = max(hold, len(tail))
                            matched_tool = True
                        break
                if matched_tool:
                    break
            pos = text.find("<", pos + 1)
        return hold

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """Incremental state-machine streaming parser for DeepSeek V4.1 DSML."""
        self._buffer += new_text
        normal_chunks: list[str] = []
        calls: list[ToolCallItem] = []

        try:
            while self._buffer:
                if self._state == "NORMAL":
                    buf = self._buffer
                    # 1. Check earliest trigger: bot_token, bare DSML invoke, or degraded XML invoke
                    bot_idx = buf.find(self.bot_token)
                    inv_match = self.invoke_open_re.search(buf)
                    inv_idx = inv_match.start() if inv_match else -1

                    deg_re = self._degraded_invoke_re(tools)
                    deg_match = deg_re.search(buf) if deg_re else None
                    deg_idx = deg_match.start() if deg_match else -1

                    candidates = []
                    if bot_idx != -1:
                        candidates.append((bot_idx, "bot", None))
                    if inv_idx != -1:
                        candidates.append((inv_idx, "inv", inv_match))
                    if deg_idx != -1:
                        candidates.append((deg_idx, "deg", deg_match))

                    if candidates:
                        candidates.sort(key=lambda x: x[0])
                        pos, kind, match = candidates[0]
                        before = buf[:pos].removesuffix("\n\n")
                        if before:
                            normal_chunks.append(before)
                        if kind == "bot":
                            self._buffer = buf[pos + len(self.bot_token) :]
                            self._state = "IN_CALLS"
                            continue
                        elif kind == "inv":
                            func_name = match.group("name").strip()
                            self_closing = match.group("close") == "/>"
                            self._buffer = buf[match.end() :]
                            self._start_invoke(
                                calls,
                                func_name,
                                self_closing=self_closing,
                                degraded=False,
                            )
                            continue
                        else:  # kind == "deg"
                            if match.group("inv_name") is not None:
                                func_name = match.group("inv_name").strip()
                                self_closing = match.group("inv_close") == "/>"
                            else:
                                func_name = match.group("tag_name").strip()
                                self_closing = False
                            self._buffer = buf[match.end() :]
                            self._start_invoke(
                                calls,
                                func_name,
                                self_closing=self_closing,
                                degraded=True,
                            )
                            continue

                    # Strip any stray closing DSML tags if seen in NORMAL state
                    for stray in (self.eot_token, self.invoke_end_token):
                        if stray in buf:
                            buf = buf.replace(stray, "")
                            self._buffer = buf

                    # No complete opener yet: hold potential tag prefix + trailing whitespace
                    hold = self._hold_len_for_normal(buf, tools)
                    emit_end = len(buf) - hold
                    if emit_end <= 0:
                        break
                    # Also hold trailing whitespace ahead of a possible `\n\n<｜DSML｜ calls>`
                    candidate_text = buf[:emit_end]
                    stripped = candidate_text.rstrip()
                    if not stripped:
                        break
                    normal_chunks.append(stripped)
                    self._buffer = buf[len(stripped) :]
                    break

                elif self._state == "IN_CALLS":
                    buf = self._buffer
                    eot_idx = buf.find(self.eot_token)
                    inv_match = self.invoke_open_re.search(buf)
                    inv_idx = inv_match.start() if inv_match else -1

                    deg_re = self._degraded_invoke_re(tools)
                    deg_match = deg_re.search(buf) if deg_re else None
                    deg_idx = deg_match.start() if deg_match else -1

                    candidates = []
                    if eot_idx != -1:
                        candidates.append((eot_idx, "eot", None))
                    if inv_idx != -1:
                        candidates.append((inv_idx, "inv", inv_match))
                    if deg_idx != -1:
                        candidates.append((deg_idx, "deg", deg_match))

                    if not candidates:
                        # Discard leading whitespace inside calls block, wait for invoke or eot
                        self._buffer = buf.lstrip()
                        break

                    candidates.sort(key=lambda x: x[0])
                    pos, kind, match = candidates[0]
                    if kind == "eot":
                        self._buffer = buf[pos + len(self.eot_token) :]
                        # Stay in IN_CALLS after closing a calls block so any
                        # subsequent calls block is still parsed while trailing
                        # post-call tokens (e.g. `<｜end▁of▁sentence｜>`) are
                        # not leaked into normal prose.
                        continue
                    elif kind == "inv":
                        func_name = match.group("name").strip()
                        self_closing = match.group("close") == "/>"
                        self._buffer = buf[match.end() :]
                        self._start_invoke(
                            calls,
                            func_name,
                            self_closing=self_closing,
                            degraded=False,
                        )
                        continue
                    else:  # kind == "deg"
                        if match.group("inv_name") is not None:
                            func_name = match.group("inv_name").strip()
                            self_closing = match.group("inv_close") == "/>"
                        else:
                            func_name = match.group("tag_name").strip()
                            self_closing = False
                        self._buffer = buf[match.end() :]
                        self._start_invoke(
                            calls,
                            func_name,
                            self_closing=self_closing,
                            degraded=True,
                        )
                        continue

                elif self._state == "IN_INVOKE":
                    buf = self._buffer
                    stripped = buf.lstrip()
                    if not stripped:
                        self._buffer = ""
                        break
                    if stripped is not buf:
                        buf = stripped
                        self._buffer = buf

                    # Direct JSON invoke body (Format 2) when no XML params seen yet
                    if self._active_invoke_mode is None and buf.startswith("{"):
                        self._active_invoke_mode = "json"
                        self._state = "IN_JSON_BODY"
                        continue

                    close_idx, close_tag = self._find_earliest_tag(
                        buf, self._active_close_tags
                    )
                    pm = self.param_open_re.search(buf)
                    if pm is None and self._active_degraded:
                        pm = self._bare_param_open_re.search(buf)
                    elif self._active_degraded:
                        bpm = self._bare_param_open_re.search(buf)
                        if bpm is not None and bpm.start() < pm.start():
                            pm = bpm
                    param_idx = pm.start() if pm else -1

                    if param_idx != -1 and (close_idx == -1 or param_idx < close_idx):
                        param_name = pm.group("name")
                        string_attr = pm.group("string")
                        is_string = (
                            True
                            if string_attr is None
                            else string_attr.strip().lower() == "true"
                        )
                        self._buffer = buf[pm.end() :]
                        self._active_invoke_mode = "xml"
                        self._active_param_name = param_name
                        prefix = "{" if self._active_param_count == 0 else ", "
                        key_json = json.dumps(param_name, ensure_ascii=False)
                        if is_string:
                            self._emit_delta(
                                calls,
                                self._active_tool_id,
                                None,
                                f'{prefix}{key_json}: "',
                            )
                            self._active_param_count += 1
                            self._state = "IN_STRING_PARAM"
                        else:
                            self._json_or_nonstring_buf = ""
                            self._state = "IN_NONSTRING_PARAM"
                        continue

                    if close_idx != -1:
                        self._buffer = buf[close_idx + len(close_tag) :]
                        self._close_active_invoke(calls)
                        continue

                    # Neither param opener nor invoke closer is complete yet; wait.
                    break

                elif self._state == "IN_STRING_PARAM":
                    buf = self._buffer
                    end_idx, end_tag = self._find_earliest_tag(
                        buf, self._active_param_end_tags
                    )
                    if end_idx != -1:
                        chunk = buf[:end_idx]
                        self._buffer = buf[end_idx + len(end_tag) :]
                        escaped = _json_escape_fragment(chunk)
                        self._emit_delta(
                            calls, self._active_tool_id, None, f'{escaped}"'
                        )
                        self._state = "IN_INVOKE"
                        continue

                    # Also guard against missing param close before invoke close
                    inv_close_idx, inv_close_tag = self._find_earliest_tag(
                        buf, self._active_close_tags
                    )
                    if inv_close_idx != -1:
                        chunk = buf[:inv_close_idx]
                        self._buffer = buf[inv_close_idx:]
                        escaped = _json_escape_fragment(chunk)
                        self._emit_delta(
                            calls, self._active_tool_id, None, f'{escaped}"'
                        )
                        self._state = "IN_INVOKE"
                        continue

                    hold = _longest_prefix_suffix(
                        buf, self._active_param_end_tags + self._active_close_tags
                    )
                    safe_len = len(buf) - hold
                    if safe_len > 0:
                        safe_chunk = buf[:safe_len]
                        self._buffer = buf[safe_len:]
                        escaped = _json_escape_fragment(safe_chunk)
                        if escaped:
                            self._emit_delta(
                                calls, self._active_tool_id, None, escaped
                            )
                    break

                elif self._state == "IN_NONSTRING_PARAM":
                    buf = self._buffer
                    end_idx, end_tag = self._find_earliest_tag(
                        buf, self._active_param_end_tags
                    )
                    if end_idx == -1:
                        # Guard against missing param close before invoke close
                        inv_close_idx, _ = self._find_earliest_tag(
                            buf, self._active_close_tags
                        )
                        if inv_close_idx == -1:
                            break
                        raw_val = (self._json_or_nonstring_buf + buf[:inv_close_idx]).strip()
                        self._buffer = buf[inv_close_idx:]
                    else:
                        raw_val = (self._json_or_nonstring_buf + buf[:end_idx]).strip()
                        self._buffer = buf[end_idx + len(end_tag) :]

                    self._json_or_nonstring_buf = ""
                    try:
                        parsed_val = json.loads(
                            raw_val, parse_constant=_reject_json_constant
                        )
                    except (json.JSONDecodeError, ValueError):
                        parsed_val = raw_val
                    prefix = "{" if self._active_param_count == 0 else ", "
                    key_json = json.dumps(self._active_param_name, ensure_ascii=False)
                    val_json = json.dumps(parsed_val, ensure_ascii=False)
                    self._emit_delta(
                        calls,
                        self._active_tool_id,
                        None,
                        f"{prefix}{key_json}: {val_json}",
                    )
                    self._active_param_count += 1
                    self._state = "IN_INVOKE"
                    continue

                elif self._state == "IN_JSON_BODY":
                    buf = self._buffer
                    close_idx, close_tag = self._find_earliest_tag(
                        buf, self._active_close_tags
                    )
                    if close_idx == -1:
                        break
                    raw_json = buf[:close_idx].strip()
                    self._buffer = buf[close_idx + len(close_tag) :]
                    try:
                        parsed = json.loads(
                            raw_json, parse_constant=_reject_json_constant
                        )
                        if not isinstance(parsed, dict):
                            raise ValueError("DeepSeek tool arguments must be a JSON object")
                        self._emit_delta(
                            calls,
                            self._active_tool_id,
                            None,
                            json.dumps(parsed, ensure_ascii=False),
                        )
                    except Exception as e:
                        logger.warning(f"Malformed direct JSON in V4.1 invoke: {e}")
                        self._emit_delta(calls, self._active_tool_id, None, "{}")
                    self._close_active_invoke(calls)
                    continue

            return StreamingParseResult(
                normal_text="".join(normal_chunks), calls=calls
            )
        except Exception as e:
            logger.error(f"Error in DeepSeekV41Detector.parse_streaming_increment: {e}")
            self._buffer = ""
            return StreamingParseResult(
                normal_text="".join(normal_chunks), calls=calls
            )

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        """Flush buffered text or cleanly close a truncated in-progress tool call."""
        calls: list[ToolCallItem] = []
        buffered = self._buffer
        self._buffer = ""

        if self._state == "IN_STRING_PARAM":
            # Truncated mid-parameter (e.g. max_tokens): drop any partial closing
            # tag prefix held at the end, flush remaining content, and close JSON.
            hold = _longest_prefix_suffix(
                buffered, self._active_param_end_tags + self._active_close_tags
            )
            if hold > 0 and buffered[-hold:].startswith("<"):
                buffered = buffered[:-hold]
            escaped = _json_escape_fragment(buffered)
            self._emit_delta(calls, self._active_tool_id, None, f'{escaped}"')
            self._state = "IN_INVOKE"
            self._close_active_invoke(calls)
            return StreamingParseResult(calls=calls)

        if self._state == "IN_NONSTRING_PARAM":
            raw_val = (self._json_or_nonstring_buf + buffered).strip()
            self._json_or_nonstring_buf = ""
            if raw_val:
                try:
                    parsed_val = json.loads(
                        raw_val, parse_constant=_reject_json_constant
                    )
                except (json.JSONDecodeError, ValueError):
                    parsed_val = raw_val
                prefix = "{" if self._active_param_count == 0 else ", "
                key_json = json.dumps(self._active_param_name, ensure_ascii=False)
                val_json = json.dumps(parsed_val, ensure_ascii=False)
                self._emit_delta(
                    calls,
                    self._active_tool_id,
                    None,
                    f"{prefix}{key_json}: {val_json}",
                )
                self._active_param_count += 1
            self._state = "IN_INVOKE"
            self._close_active_invoke(calls)
            return StreamingParseResult(calls=calls)

        if self._state == "IN_JSON_BODY":
            raw_json = buffered.strip()
            emitted = "{}"
            if raw_json:
                try:
                    parsed = json.loads(
                        raw_json, parse_constant=_reject_json_constant
                    )
                    if isinstance(parsed, dict):
                        emitted = json.dumps(parsed, ensure_ascii=False)
                except (json.JSONDecodeError, ValueError):
                    pass
            self._emit_delta(calls, self._active_tool_id, None, emitted)
            self._close_active_invoke(calls)
            return StreamingParseResult(calls=calls)

        if self._state == "IN_INVOKE":
            self._close_active_invoke(calls)
            return StreamingParseResult(calls=calls)

        if self._state == "IN_CALLS" or self._has_emitted_any_tool:
            self._state = "IN_CALLS"
            return StreamingParseResult()

        # NORMAL state: release remaining prose before any DSML or bare tool XML fragment.
        if not buffered:
            return StreamingParseResult()
        cleaned = self._text_before_dsml(buffered)
        cleaned = self._strip_stray_tool_xml(cleaned, tools)
        return StreamingParseResult(normal_text=cleaned)

    def _strip_stray_tool_xml(self, text: str, tools: list[Tool]) -> str:
        """Trim any trailing/stray degraded XML tool tags from normal prose."""
        if not text:
            return ""
        deg_re = self._degraded_invoke_re(tools)
        if deg_re is not None:
            m = deg_re.search(text)
            if m is not None:
                text = text[: m.start()].removesuffix("\n\n")
        for marker in ("<invoke", "</invoke>", "<parameter", "</parameter>"):
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx].removesuffix("\n\n")
        return text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """One-shot parsing supporting both DSML and degraded bare XML invokes."""
        res = super().detect_and_parse(text, tools)
        if res.calls or self.has_tool_call(text):
            return res

        # Fallback for degraded bare XML invokes (e.g. `<Bash"> <parameter ...>`)
        deg_re = self._degraded_invoke_re(tools)
        if deg_re is None:
            return res
        first = deg_re.search(text)
        if first is None:
            return res

        # Reuse the streaming state machine on the full text for consistent parsing.
        tmp = DeepSeekV41Detector()
        r1 = tmp.parse_streaming_increment(text, tools)
        r2 = tmp.finish(tools)
        normal = (r1.normal_text or "") + (r2.normal_text or "")
        assembled: dict[int, dict[str, str]] = {}
        for c in list(r1.calls) + list(r2.calls):
            slot = assembled.setdefault(c.tool_index, {"name": "", "args": ""})
            if c.name:
                slot["name"] = c.name
            slot["args"] += c.parameters or ""
        calls = [
            ToolCallItem(tool_index=idx, name=v["name"], parameters=v["args"])
            for idx, v in sorted(assembled.items())
            if v["name"]
        ]
        return StreamingParseResult(normal_text=normal, calls=calls)
