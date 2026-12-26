"""Tool schemas, message normalization, and structural validation for SFT synthesis fillers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any, Sequence

from datautil.conversation.synth.client import split_reasoning_and_content
from datautil.conversation.synth.strategies import TaskSpec, normalize_tool_schema

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})

SUBMIT_SFT_SAMPLE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_sft_sample",
        "description": (
            "Submit a complete, valid OpenAI-Messages SFT trajectory including thinking "
            "(reasoning_content), optional multi-step tool_calls and matching tool responses, "
            "and a final assistant answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tools": {
                    "type": "array",
                    "description": "OpenAI function tool schemas referenced by any assistant tool_calls.",
                    "items": {"type": "object"},
                },
                "messages": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                            "content": {"type": "string"},
                            "reasoning_content": {
                                "type": "string",
                                "description": "Internal chain-of-thought reasoning for assistant turns.",
                            },
                            "tool_calls": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "type": {"type": "string", "enum": ["function"]},
                                        "function": {
                                            "type": "object",
                                            "properties": {
                                                "name": {"type": "string"},
                                                "arguments": {"type": "string"},
                                            },
                                            "required": ["name", "arguments"],
                                        },
                                    },
                                    "required": ["id", "function"],
                                },
                            },
                            "tool_call_id": {"type": "string"},
                            "name": {"type": "string"},
                        },
                        "required": ["role"],
                    },
                },
            },
            "required": ["messages"],
        },
    },
}

SUBMIT_TOOL_OUTPUT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_tool_output",
        "description": "Return a realistic simulated tool execution output as a JSON string or text.",
        "parameters": {
            "type": "object",
            "properties": {
                "output": {"type": "string", "description": "Tool execution result payload."},
                "is_error": {"type": "boolean"},
            },
            "required": ["output"],
        },
    },
}


@dataclass(frozen=True)
class GeneratedSample:
    """Validated synthetic OpenAI-Messages sample ready for export."""

    sample_id: str
    task_id: str
    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...] = ()
    lineage: dict[str, Any] = field(default_factory=dict)

    def to_record(self, *, include_lineage: bool = True) -> dict[str, Any]:
        rec: dict[str, Any] = {"id": self.sample_id, "messages": [dict(m) for m in self.messages]}
        if self.tools:
            rec["tools"] = [dict(t) for t in self.tools]
        if include_lineage and self.lineage:
            rec["_lineage"] = dict(self.lineage)
        return rec

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "task_id": self.task_id,
            "messages": [dict(m) for m in self.messages],
            "tools": [dict(t) for t in self.tools],
            "lineage": dict(self.lineage),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GeneratedSample":
        return cls(
            sample_id=str(data["sample_id"]),
            task_id=str(data["task_id"]),
            messages=tuple(dict(m) for m in (data.get("messages") or ())),
            tools=tuple(dict(t) for t in (data.get("tools") or ())),
            lineage=dict(data.get("lineage") or {}),
        )


def _normalize_tool_call_entry(raw: Any, idx: int) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = fn.get("arguments")
    if isinstance(args, dict):
        args_str = json.dumps(args, ensure_ascii=False)
    elif isinstance(args, str):
        args_str = args.strip() or "{}"
    else:
        args_str = "{}"
    call_id = str(raw.get("id") or f"call_{idx + 1}").strip()
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name.strip(), "arguments": args_str},
    }


def normalize_messages(raw_messages: Sequence[Any], *, thinking_format: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = "" if item.get("content") is None else str(item.get("content"))
        msg: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            clean_content, reasoning = split_reasoning_and_content(
                content,
                str(item["reasoning_content"]) if item.get("reasoning_content") is not None else None,
            )
            if thinking_format == "inline_think":
                msg["content"] = (
                    f"<think>\n{reasoning}\n</think>\n\n{clean_content}".strip() if reasoning else clean_content
                )
            else:
                msg["content"] = clean_content
                if reasoning:
                    msg["reasoning_content"] = reasoning
            raw_calls = item.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                calls = [c for i, rc in enumerate(raw_calls) if (c := _normalize_tool_call_entry(rc, i)) is not None]
                if calls:
                    msg["tool_calls"] = calls
        elif role == "tool":
            if item.get("tool_call_id") is not None:
                msg["tool_call_id"] = str(item["tool_call_id"]).strip()
            if item.get("name") is not None:
                msg["name"] = str(item["name"]).strip()
        normalized.append(msg)
    return normalized


def validate_generated_sample(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    *,
    require_thinking: bool,
    allow_tool_calls: bool,
    thinking_format: str = "reasoning_content",
    forbid_thinking: bool = False,
) -> list[str]:
    """Perform strict schema-level validation of generated OpenAI messages."""
    errors: list[str] = []
    if not messages:
        return ["messages array is empty"]

    declared_tools = {
        str(t["function"]["name"])
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    }
    has_user = False
    has_thinking = False
    pending_call_ids: dict[str, str] = {}

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role not in _VALID_ROLES:
            errors.append(f"messages[{idx}]: invalid role {role!r}")
            continue
        if role == "user" and str(msg.get("content") or "").strip():
            has_user = True
        if pending_call_ids and role != "tool":
            errors.append(
                f"messages[{idx}]: unresolved tool_call_id(s) {sorted(pending_call_ids)} before role={role!r}"
            )
            pending_call_ids.clear()

        if role == "assistant":
            rc = str(msg.get("reasoning_content") or "").strip()
            content = str(msg.get("content") or "")
            if rc or (thinking_format == "inline_think" and "<think>" in content.lower() and "</think>" in content.lower()):
                has_thinking = True
            calls = msg.get("tool_calls") or []
            if calls:
                if not allow_tool_calls:
                    errors.append(f"messages[{idx}]: tool_calls emitted while allow_tool_calls=false")
                for c_idx, call in enumerate(calls):
                    cid = str(call.get("id") or "").strip()
                    fn = call.get("function") or {}
                    fname = str(fn.get("name") or "").strip()
                    fargs = fn.get("arguments")
                    if not cid or not fname:
                        errors.append(f"messages[{idx}].tool_calls[{c_idx}]: missing id or function.name")
                        continue
                    if declared_tools and fname not in declared_tools:
                        errors.append(
                            f"messages[{idx}].tool_calls[{c_idx}]: undeclared tool {fname!r} (declared={sorted(declared_tools)})"
                        )
                    if not isinstance(fargs, str):
                        errors.append(f"messages[{idx}].tool_calls[{c_idx}]: arguments must be JSON string")
                    else:
                        try:
                            parsed = json.loads(fargs)
                            if not isinstance(parsed, dict):
                                errors.append(f"messages[{idx}].tool_calls[{c_idx}]: arguments must decode to JSON object")
                        except json.JSONDecodeError as exc:
                            errors.append(f"messages[{idx}].tool_calls[{c_idx}]: invalid JSON arguments ({exc})")
                    pending_call_ids[cid] = fname
        elif role == "tool":
            if not allow_tool_calls:
                errors.append(f"messages[{idx}]: tool role emitted while allow_tool_calls=false")
            tcid = str(msg.get("tool_call_id") or "").strip()
            if not tcid or tcid not in pending_call_ids:
                errors.append(f"messages[{idx}]: tool_call_id {tcid!r} does not match any pending assistant tool_call")
            else:
                pending_call_ids.pop(tcid)

    if pending_call_ids:
        errors.append(f"Unresolved tool_call_id(s) at end of trajectory: {sorted(pending_call_ids)}")
    if not has_user:
        errors.append("Trajectory must contain at least one nonempty user message")
    last = messages[-1]
    if last.get("role") != "assistant" or not str(last.get("content") or "").strip() or last.get("tool_calls"):
        errors.append("Final message must be an assistant turn with nonempty content and no pending tool_calls")
    if require_thinking and not has_thinking:
        errors.append("require_thinking=true but no assistant turn contains reasoning_content/<think>")
    if forbid_thinking and has_thinking:
        errors.append("forbid_thinking=true but an assistant turn contains reasoning_content/<think>")
    return errors


def build_lineage(task: TaskSpec, filler_mode: str, teacher_model: str, prompt_model: str) -> dict[str, Any]:
    return {
        "strategy": task.strategy,
        "filler_mode": filler_mode,
        "prompt_model": prompt_model,
        "teacher_model": teacher_model,
        "seed_ids": list(task.seed_ids),
        "evol_depth": task.evol_depth,
        "persona": task.persona or "",
        "domain": task.domain,
        "lang": task.lang,
        "difficulty": task.difficulty,
    }


def canonical_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize and sort tool schemas by function name for byte-identical prefix caching."""
    norm = [nt for t in tools if (nt := normalize_tool_schema(t)) is not None]
    norm.sort(key=lambda t: str(t.get("function", {}).get("name", "")))
    return norm


def canonical_tools_json(tools: Sequence[dict[str, Any]]) -> str:
    """Serialize tool schemas deterministically with sorted tool names and sorted JSON keys."""
    if not tools:
        return ""
    return json.dumps(canonical_tools(tools), sort_keys=True, ensure_ascii=False)


def merge_incremental_messages(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str | None,
    user_prompt: str,
) -> list[dict[str, Any]]:
    """Prepend known system/user prefix when the model returns only assistant/tool trajectory turns."""
    has_user = any(m.get("role") == "user" and str(m.get("content") or "").strip() for m in messages)
    if has_user:
        if system_prompt and (not messages or messages[0].get("role") != "system"):
            return [{"role": "system", "content": system_prompt}, *messages]
        return messages
    prefix: list[dict[str, Any]] = []
    if system_prompt:
        prefix.append({"role": "system", "content": system_prompt})
    prefix.append({"role": "user", "content": user_prompt})
    return prefix + [m for m in messages if m.get("role") != "system"]


def select_active_tools(
    task: TaskSpec, tool_pool: Sequence[dict[str, Any]], allow_tool_calls: bool, rng: random.Random
) -> list[dict[str, Any]]:
    if not allow_tool_calls:
        return []
    if task.tools:
        return canonical_tools(task.tools)
    if tool_pool:
        k = min(len(tool_pool), max(1, rng.randint(1, min(4, len(tool_pool)))))
        return canonical_tools(rng.sample(list(tool_pool), k))
    return []
