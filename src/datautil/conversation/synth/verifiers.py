"""Pluggable programmatic verifiers for SFT synthesis rejection sampling."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, Sequence

from datautil.common.plugins import load_plugin, register_plugin
from datautil.conversation.code_lint import inspect_code_blocks
from datautil.conversation.hygiene import inspect_conversation_hygiene
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.synth.config import VerifierSpec
from datautil.conversation.synth.strategies import TaskSpec

_CANNED_OPENER_RE = re.compile(
    r"^(?:"
    r"(?:好的|当然|没问题|非常好的问题|这是一个很好的问题)[，,！!。.\s]*"
    r"|(?:Sure|Certainly|Of course|Great question|Here is|Here's)[,!.\s]+"
    r")",
    re.IGNORECASE,
)

_WAIT_LOOP_RE = re.compile(r"\b(?:wait|hold on|let me re-?check|actually)\b|等等|不对|让我重新", re.IGNORECASE)
_FENCE_RE = re.compile(r"```")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)、])\s+\S")


class SampleVerifier(Protocol):
    """Protocol implemented by built-in and custom .py synthesis verifiers."""

    name: str

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]: ...


def _to_record(task: TaskSpec, messages: Sequence[dict[str, Any]]) -> DatasetRecord:
    conv_msgs = tuple(
        Message(
            role=str(m.get("role") or ""),
            content=str(m.get("content") or ""),
            reasoning_content=str(m["reasoning_content"]) if m.get("reasoning_content") else None,
            tool_call_id=str(m["tool_call_id"]) if m.get("tool_call_id") is not None else None,
            name=str(m["name"]) if m.get("name") is not None else None,
        )
        for m in messages
    )
    return DatasetRecord(
        record_id=task.task_id,
        conversation=Conversation(messages=conv_msgs),
        source_location="synth",
        metadata={"domain": task.domain, "lang": task.lang},
    )


def _final_assistant_text(messages: Sequence[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return str(m.get("content") or "").strip()
    return ""


def _assistant_reasonings(messages: Sequence[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        rc = str(m.get("reasoning_content") or "").strip()
        if rc:
            out.append(rc)
            continue
        content = str(m.get("content") or "")
        match = re.search(r"<think>(.*?)</think>", content, re.DOTALL | re.IGNORECASE)
        if match and match.group(1).strip():
            out.append(match.group(1).strip())
    return out


class HygieneVerifier:
    """Reject vendor self-ID, internal tags, non-RP NSFW, AI breakout, lang mismatch, or canned openers."""

    name = "hygiene"

    def __init__(
        self,
        *,
        forbid_vendor_id: bool = True,
        forbid_role_tags: bool = True,
        forbid_reserved_tokens: bool = True,
        forbid_non_rp_nsfw: bool = True,
        forbid_ai_breakout: bool = False,
        forbid_lang_mismatch: bool = False,
        forbid_canned_openers: bool = False,
        min_final_chars: int = 1,
    ) -> None:
        self.forbid_vendor_id = bool(forbid_vendor_id)
        self.forbid_role_tags = bool(forbid_role_tags)
        self.forbid_reserved_tokens = bool(forbid_reserved_tokens)
        self.forbid_non_rp_nsfw = bool(forbid_non_rp_nsfw)
        self.forbid_ai_breakout = bool(forbid_ai_breakout)
        self.forbid_lang_mismatch = bool(forbid_lang_mismatch)
        self.forbid_canned_openers = bool(forbid_canned_openers)
        self.min_final_chars = max(0, int(min_final_chars))

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]:
        del tools
        errors: list[str] = []
        final_text = _final_assistant_text(messages)
        if self.min_final_chars and len(final_text) < self.min_final_chars:
            errors.append(f"hygiene: final assistant response too short ({len(final_text)} < {self.min_final_chars})")
        rec = _to_record(task, messages)
        report = inspect_conversation_hygiene(rec, skip_lang_check_for_code=(task.domain.lower() == "code"))
        if self.forbid_vendor_id and report.vendor_self_claim:
            errors.append("hygiene: vendor self-ID detected")
        if self.forbid_role_tags and report.internal_tag_leak:
            errors.append("hygiene: internal role/think tag leak detected")
        if self.forbid_reserved_tokens and report.reserved_token_leak:
            errors.append("hygiene: reserved special token leak detected")
        if self.forbid_non_rp_nsfw and task.domain.lower() != "roleplay" and report.non_rp_nsfw:
            errors.append("hygiene: non-RP NSFW phrase detected")
        if self.forbid_ai_breakout and report.ai_cliche_or_refusal:
            errors.append("hygiene: AI-assistant breakout/refusal cliche detected")
        if self.forbid_lang_mismatch and report.lang_mismatch:
            errors.append("hygiene: prompt/response language mismatch detected")
        if self.forbid_canned_openers and final_text and _CANNED_OPENER_RE.search(final_text):
            errors.append("hygiene: canned assistant opener detected")
        return errors


class CodeLintVerifier:
    """Reject generated coding responses that fail multi-language syntax/placeholder/unclosed-fence checks."""

    name = "code_lint"

    def __init__(
        self,
        *,
        require_code_block: bool = False,
        check_syntax: bool = True,
        check_placeholders: bool = True,
        check_mixed_indent: bool = False,
        use_tree_sitter: bool = True,
        use_sqlglot: bool = True,
    ) -> None:
        self.require_code_block = bool(require_code_block)
        self.check_syntax = bool(check_syntax)
        self.check_placeholders = bool(check_placeholders)
        self.check_mixed_indent = bool(check_mixed_indent)
        self.use_tree_sitter = bool(use_tree_sitter)
        self.use_sqlglot = bool(use_sqlglot)

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]:
        del tools
        rec = _to_record(task, messages)
        report = inspect_code_blocks(
            rec,
            check_syntax=self.check_syntax,
            check_placeholders=self.check_placeholders,
            check_mixed_indent=self.check_mixed_indent,
            use_tree_sitter=self.use_tree_sitter,
            use_sqlglot=self.use_sqlglot,
        )
        errors: list[str] = []
        if self.require_code_block and report.code_block_count == 0:
            errors.append("code_lint: expected at least one fenced code block")
        if report.has_unclosed_fence:
            errors.append("code_lint: unclosed markdown code fence")
        if report.syntax_errors:
            errors.append(f"code_lint: syntax errors in {', '.join(report.syntax_errors[:3])}")
        if report.has_placeholder_stub:
            errors.append("code_lint: placeholder/stub code detected")
        if self.check_mixed_indent and report.has_mixed_indent:
            errors.append("code_lint: mixed tab/space indentation detected")
        return errors


class ConstraintsVerifier:
    """Deterministic IFEval-style verifier for structured constraints in task.metadata['constraints']."""

    name = "constraints"

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]:
        del tools
        spec = task.metadata.get("constraints")
        if not isinstance(spec, dict) or not spec:
            return []
        text = _final_assistant_text(messages)
        errors: list[str] = []

        if spec.get("no_markdown_fence") and _FENCE_RE.search(text):
            errors.append("constraints: response contains forbidden markdown code fence (```)")
        if spec.get("valid_json"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                errors.append(f"constraints: response is not valid raw JSON ({exc.msg})")
                parsed = None
            req_keys = spec.get("json_required_keys")
            if parsed is not None and isinstance(req_keys, list):
                if not isinstance(parsed, dict):
                    errors.append("constraints: JSON output must be an object")
                else:
                    missing = [str(k) for k in req_keys if str(k) not in parsed]
                    if missing:
                        errors.append(f"constraints: JSON missing required keys {missing}")
        max_chars = spec.get("max_chars")
        if isinstance(max_chars, int) and len(text) > max_chars:
            errors.append(f"constraints: length {len(text)} exceeds max_chars={max_chars}")
        min_chars = spec.get("min_chars")
        if isinstance(min_chars, int) and len(text) < min_chars:
            errors.append(f"constraints: length {len(text)} is below min_chars={min_chars}")
        exact_lines = spec.get("exact_lines")
        if isinstance(exact_lines, int):
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if len(lines) != exact_lines:
                errors.append(f"constraints: expected {exact_lines} non-empty lines, got {len(lines)}")
        exact_bullets = spec.get("exact_bullets")
        if isinstance(exact_bullets, int):
            bullets = [ln for ln in text.splitlines() if _BULLET_LINE_RE.match(ln)]
            if len(bullets) != exact_bullets:
                errors.append(f"constraints: expected {exact_bullets} bullet items, got {len(bullets)}")
        must_include = spec.get("must_include")
        if isinstance(must_include, list):
            for kw in must_include:
                if str(kw) not in text:
                    errors.append(f"constraints: missing required substring {kw!r}")
        must_not_include = spec.get("must_not_include")
        if isinstance(must_not_include, list):
            for kw in must_not_include:
                if str(kw) and str(kw) in text:
                    errors.append(f"constraints: contains forbidden substring {kw!r}")
        start_with = spec.get("start_with")
        if isinstance(start_with, str) and start_with and not text.startswith(start_with):
            errors.append(f"constraints: response must start with {start_with!r}")
        end_with = spec.get("end_with")
        if isinstance(end_with, str) and end_with and not text.endswith(end_with):
            errors.append(f"constraints: response must end with {end_with!r}")
        return errors


class ThinkingBoundsVerifier:
    """Enforce direct-mode zero-thinking or bounded, non-looping reasoning_content."""

    name = "thinking_bounds"

    def __init__(
        self,
        *,
        forbid_thinking: bool = False,
        min_reasoning_chars: int = 0,
        max_reasoning_chars: int | None = None,
        max_self_doubt_hits: int | None = None,
    ) -> None:
        self.forbid_thinking = bool(forbid_thinking)
        self.min_reasoning_chars = max(0, int(min_reasoning_chars))
        self.max_reasoning_chars = int(max_reasoning_chars) if max_reasoning_chars is not None else None
        self.max_self_doubt_hits = int(max_self_doubt_hits) if max_self_doubt_hits is not None else None

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]:
        del task, tools
        reasonings = _assistant_reasonings(messages)
        errors: list[str] = []
        if self.forbid_thinking and reasonings:
            errors.append("thinking_bounds: reasoning_content/<think> present while forbid_thinking=true")
            return errors
        total_chars = sum(len(r) for r in reasonings)
        if self.min_reasoning_chars and total_chars < self.min_reasoning_chars:
            errors.append(
                f"thinking_bounds: reasoning length {total_chars} < min_reasoning_chars={self.min_reasoning_chars}"
            )
        if self.max_reasoning_chars is not None and total_chars > self.max_reasoning_chars:
            errors.append(
                f"thinking_bounds: reasoning length {total_chars} > max_reasoning_chars={self.max_reasoning_chars}"
            )
        if self.max_self_doubt_hits is not None and reasonings:
            hits = len(_WAIT_LOOP_RE.findall("\n".join(reasonings)))
            if hits > self.max_self_doubt_hits:
                errors.append(
                    f"thinking_bounds: excessive self-doubt/loop markers ({hits} > {self.max_self_doubt_hits})"
                )
        return errors


class ToolSchemaVerifier:
    """Validate tool_calls required parameters against declared JSON Schema and negative-call intent."""

    name = "tool_schema"

    def __init__(self, *, require_tool_call_when_tools_present: bool = False) -> None:
        self.require_tool_call_when_tools_present = bool(require_tool_call_when_tools_present)

    def verify(
        self,
        task: TaskSpec,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> list[str]:
        errors: list[str] = []
        schema_by_name: dict[str, dict[str, Any]] = {}
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                schema_by_name[str(fn["name"])] = fn

        call_count = 0
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue
            for call in msg.get("tool_calls") or []:
                call_count += 1
                fn = call.get("function") or {}
                fname = str(fn.get("name") or "")
                schema = schema_by_name.get(fname)
                if schema is None:
                    continue
                params = schema.get("parameters") or {}
                required = params.get("required") or []
                try:
                    args = json.loads(str(fn.get("arguments") or "{}"))
                except json.JSONDecodeError:
                    continue
                if isinstance(args, dict) and isinstance(required, list):
                    missing = [str(k) for k in required if str(k) not in args]
                    if missing:
                        errors.append(f"tool_schema: messages[{idx}] call {fname!r} missing required params {missing}")

        expect_no_call = bool(task.metadata.get("expect_no_tool_call"))
        if expect_no_call and call_count > 0:
            errors.append(f"tool_schema: expected 0 tool calls for negative sample, got {call_count}")
        elif not expect_no_call and self.require_tool_call_when_tools_present and tools and call_count == 0:
            errors.append("tool_schema: tools provided but assistant emitted 0 tool calls")
        return errors


def load_verifiers(specs: Sequence[VerifierSpec]) -> list[SampleVerifier]:
    """Instantiate configured synthesis verifiers via the plugin registry."""
    register_builtin_verifiers()
    return [load_plugin("synth_verifier", spec.name, **spec.options) for spec in specs]


def register_builtin_verifiers() -> None:
    register_plugin("synth_verifier", "hygiene", HygieneVerifier)
    register_plugin("synth_verifier", "code_lint", CodeLintVerifier)
    register_plugin("synth_verifier", "constraints", ConstraintsVerifier)
    register_plugin("synth_verifier", "thinking_bounds", ThinkingBoundsVerifier)
    register_plugin("synth_verifier", "tool_schema", ToolSchemaVerifier)


register_builtin_verifiers()
