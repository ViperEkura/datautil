"""Trajectory fillers (tool_fill & interactive) with CoT + tool-call structural validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any, Callable, Protocol, Sequence
import uuid

from datautil.common.errors import DataError
from datautil.common.plugins import register_plugin, resolve_plugin_factory
from datautil.conversation.synth.client import OpenAIToolClient, split_reasoning_and_content
from datautil.conversation.synth.config import FillerConfig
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
                    "minItems": 2,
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


class TrajectoryFiller(Protocol):
    """Protocol implemented by built-in and custom .py trajectory fillers."""

    name: str

    def fill(
        self,
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        tool_pool: Sequence[dict[str, Any]],
        rng: random.Random,
    ) -> GeneratedSample: ...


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


def _normalize_messages(
    raw_messages: Sequence[Any], *, thinking_format: str
) -> list[dict[str, Any]]:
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
                msg["content"] = f"<think>\n{reasoning}\n</think>\n\n{clean_content}".strip() if reasoning else clean_content
            else:
                msg["content"] = clean_content
                if reasoning:
                    msg["reasoning_content"] = reasoning
            raw_calls = item.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                calls = [
                    c for i, rc in enumerate(raw_calls) if (c := _normalize_tool_call_entry(rc, i)) is not None
                ]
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
) -> list[str]:
    """Perform strict schema-level validation of generated OpenAI messages (no quality scoring)."""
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
    return errors


def _build_lineage(task: TaskSpec, filler_mode: str, teacher_model: str, prompt_model: str) -> dict[str, Any]:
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


def _select_active_tools(
    task: TaskSpec, tool_pool: Sequence[dict[str, Any]], allow_tool_calls: bool, rng: random.Random
) -> list[dict[str, Any]]:
    if not allow_tool_calls:
        return []
    if task.tools:
        return [nt for t in task.tools if (nt := normalize_tool_schema(t)) is not None]
    if tool_pool:
        k = min(len(tool_pool), max(1, rng.randint(1, min(4, len(tool_pool)))))
        return [nt for t in rng.sample(list(tool_pool), k) if (nt := normalize_tool_schema(t)) is not None]
    return []


class ToolFillFiller:
    """Fills complete thinking + tool-call SFT trajectories via forced submit_sft_sample tool call."""

    name = "tool_fill"

    def __init__(self, config: FillerConfig, *, prompt_model_name: str = "") -> None:
        self.config = config
        self.prompt_model_name = prompt_model_name

    def fill(
        self,
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        tool_pool: Sequence[dict[str, Any]],
        rng: random.Random,
    ) -> GeneratedSample:
        del simulator_client
        active_tools = _select_active_tools(task, tool_pool, self.config.allow_tool_calls, rng)
        sys_prompt = task.system_prompt or self.config.system_prompt
        source_text = str(task.metadata.get("source_text") or "").strip()

        requirements: list[str] = [
            "Call submit_sft_sample with a complete, valid OpenAI-format conversation.",
            "Preserve the user's task prompt faithfully in the user message.",
        ]
        if self.config.require_thinking:
            requirements.append(
                "Every assistant turn MUST include clear, step-by-step reasoning in `reasoning_content`."
            )
        if self.config.allow_tool_calls:
            if active_tools:
                requirements.append(
                    "Use the provided tools via `tool_calls` (with valid JSON object string `arguments`), "
                    "follow each assistant tool-calling turn immediately with matching `role: \"tool\"` responses "
                    "having identical `tool_call_id`, and end with a final assistant answer."
                )
            else:
                requirements.append(
                    "If tools help solve the task, declare their OpenAI schemas in `tools` and invoke them with "
                    "matching `tool_call_id` tool responses before the final assistant answer."
                )
        else:
            requirements.append("Do NOT emit `tool_calls` or `tool` role messages.")
        if sys_prompt:
            requirements.append(f"Include this system prompt as the first message: {sys_prompt}")

        user_parts = [f"Task prompt:\n{task.user_prompt}"]
        if source_text:
            user_parts.append(f"Grounded source passage:\n{source_text[:4000]}")
        if active_tools:
            user_parts.append(f"Provided tools:\n{json.dumps(active_tools, ensure_ascii=False)}")
        user_parts.append("Requirements:\n- " + "\n- ".join(requirements))

        convo: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an SFT trajectory synthesizer. Produce accurate, high-signal trajectories "
                    "strictly via the submit_sft_sample tool."
                ),
            },
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        last_errors: list[str] = []
        for attempt in range(self.config.max_retries + 1):
            payload = teacher_client.call_tool(
                convo, tool_schema=SUBMIT_SFT_SAMPLE_TOOL, tool_name="submit_sft_sample"
            )
            raw_tools = payload.get("tools")
            sample_tools = [
                nt for t in raw_tools if (nt := normalize_tool_schema(t)) is not None
            ] if isinstance(raw_tools, list) and raw_tools else list(active_tools)
            messages = _normalize_messages(
                payload.get("messages") or [], thinking_format=self.config.thinking_format
            )
            errors = validate_generated_sample(
                messages,
                sample_tools,
                require_thinking=self.config.require_thinking,
                allow_tool_calls=self.config.allow_tool_calls,
                thinking_format=self.config.thinking_format,
            )
            if not errors:
                return GeneratedSample(
                    sample_id=f"syn_{uuid.uuid4().hex[:12]}",
                    task_id=task.task_id,
                    messages=tuple(messages),
                    tools=tuple(sample_tools),
                    lineage=_build_lineage(
                        task, self.name, teacher_client.config.model, self.prompt_model_name
                    ),
                )
            last_errors = errors
            if attempt < self.config.max_retries:
                convo.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous submit_sft_sample output failed structural validation:\n- "
                            + "\n- ".join(errors)
                            + "\nFix all issues and call submit_sft_sample again."
                        ),
                    }
                )
        raise DataError(
            "synth_validation_failed",
            f"ToolFillFiller failed validation for {task.task_id}: {'; '.join(last_errors)}",
        )


class InteractiveToolFiller:
    """Native multi-turn rollout: teacher model emits reasoning + tool_calls; simulator/executor answers tools."""

    name = "interactive"

    def __init__(self, config: FillerConfig, *, prompt_model_name: str = "") -> None:
        self.config = config
        self.prompt_model_name = prompt_model_name
        self._executor: Callable[..., Any] | None = (
            resolve_plugin_factory("synth_filler", config.tool_executor, default_script_attr="execute")
            if config.tool_executor
            else None
        )

    def _run_tool(
        self,
        call: dict[str, Any],
        tools: Sequence[dict[str, Any]],
        task: TaskSpec,
        simulator_client: OpenAIToolClient,
    ) -> str:
        name = call["name"]
        args_str = call["arguments"]
        if self._executor is not None:
            parsed_args = json.loads(args_str) if args_str else {}
            out = self._executor(name, parsed_args)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        sim_messages = [
            {
                "role": "system",
                "content": (
                    "You are a deterministic tool execution simulator. Given a tool schema and call arguments, "
                    "return a realistic JSON or text tool output via submit_tool_output."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task context: {task.user_prompt}\n"
                    f"Available tools: {json.dumps(list(tools), ensure_ascii=False)}\n"
                    f"Tool invoked: {name}\nArguments: {args_str}"
                ),
            },
        ]
        res = simulator_client.call_tool(
            sim_messages, tool_schema=SUBMIT_TOOL_OUTPUT_TOOL, tool_name="submit_tool_output"
        )
        return str(res.get("output") or "{}")

    def fill(
        self,
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        tool_pool: Sequence[dict[str, Any]],
        rng: random.Random,
    ) -> GeneratedSample:
        active_tools = _select_active_tools(task, tool_pool, self.config.allow_tool_calls, rng)
        sys_parts: list[str] = []
        if task.system_prompt or self.config.system_prompt:
            sys_parts.append(str(task.system_prompt or self.config.system_prompt))
        source_text = str(task.metadata.get("source_text") or "").strip()
        if source_text:
            sys_parts.append(f"Reference passage:\n{source_text[:4000]}")
        if self.config.require_thinking:
            sys_parts.append("Think carefully step-by-step before responding or invoking tools.")

        last_errors: list[str] = []
        for _attempt in range(self.config.max_retries + 1):
            messages: list[dict[str, Any]] = []
            if sys_parts:
                messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
            messages.append({"role": "user", "content": task.user_prompt})

            for _round in range(self.config.max_tool_rounds):
                api_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
                turn = teacher_client.chat_completion(
                    api_msgs, tools=active_tools if (self.config.allow_tool_calls and active_tools) else None
                )
                asst_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
                if turn.reasoning_content:
                    asst_msg["reasoning_content"] = turn.reasoning_content
                if turn.tool_calls and self.config.allow_tool_calls:
                    asst_msg["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        for c in turn.tool_calls
                    ]
                messages.append(asst_msg)
                if not asst_msg.get("tool_calls"):
                    break
                for c in turn.tool_calls:
                    out_str = self._run_tool(c, active_tools, task, simulator_client)
                    messages.append(
                        {"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": out_str}
                    )
            else:
                if messages and messages[-1]["role"] == "tool":
                    api_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
                    final_turn = teacher_client.chat_completion(api_msgs, tools=None)
                    final_msg: dict[str, Any] = {"role": "assistant", "content": final_turn.content}
                    if final_turn.reasoning_content:
                        final_msg["reasoning_content"] = final_turn.reasoning_content
                    messages.append(final_msg)

            norm_msgs = _normalize_messages(messages, thinking_format=self.config.thinking_format)
            errors = validate_generated_sample(
                norm_msgs,
                active_tools,
                require_thinking=self.config.require_thinking,
                allow_tool_calls=self.config.allow_tool_calls,
                thinking_format=self.config.thinking_format,
            )
            if not errors:
                return GeneratedSample(
                    sample_id=f"syn_{uuid.uuid4().hex[:12]}",
                    task_id=task.task_id,
                    messages=tuple(norm_msgs),
                    tools=tuple(active_tools),
                    lineage=_build_lineage(
                        task, self.name, teacher_client.config.model, self.prompt_model_name
                    ),
                )
            last_errors = errors
        raise DataError(
            "synth_validation_failed",
            f"InteractiveToolFiller failed validation for {task.task_id}: {'; '.join(last_errors)}",
        )


def register_builtin_fillers() -> None:
    register_plugin("synth_filler", "tool_fill", ToolFillFiller)
    register_plugin("synth_filler", "interactive", InteractiveToolFiller)


register_builtin_fillers()
