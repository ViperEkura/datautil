"""Trajectory fillers (tool_fill & interactive) with CoT, tool-call, and pluggable verifier validation."""

from __future__ import annotations

import hashlib
import json
import random
import threading
from typing import Any, Callable, Protocol, Sequence
import uuid

from datautil.common.errors import DataError
from datautil.common.plugins import register_plugin, resolve_plugin_factory
from datautil.conversation.synth._filler_schema import (
    SUBMIT_SFT_SAMPLE_TOOL,
    SUBMIT_TOOL_OUTPUT_TOOL,
    GeneratedSample,
    build_lineage,
    canonical_tools,
    canonical_tools_json,
    merge_incremental_messages,
    normalize_messages,
    select_active_tools,
    validate_generated_sample,
)
from datautil.conversation.synth.client import OpenAIToolClient
from datautil.conversation.synth.config import FillerConfig
from datautil.conversation.synth.strategies import TaskSpec

__all__ = [
    "GeneratedSample",
    "InteractiveToolFiller",
    "SUBMIT_SFT_SAMPLE_TOOL",
    "SUBMIT_TOOL_OUTPUT_TOOL",
    "ToolFillFiller",
    "TrajectoryFiller",
    "register_builtin_fillers",
    "validate_generated_sample",
]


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


def _run_verifiers(
    verifiers: Sequence[Any],
    task: TaskSpec,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
) -> list[str]:
    errs: list[str] = []
    for verifier in verifiers:
        errs.extend(verifier.verify(task, messages, tools))
    return errs


def _prefix_cache_id(prefix_blob: str) -> str:
    return "synth-" + hashlib.sha256(prefix_blob.encode("utf-8")).hexdigest()[:16]


class ToolFillFiller:
    """Fills complete thinking + tool-call SFT trajectories via forced submit_sft_sample tool call."""

    name = "tool_fill"

    def __init__(self, config: FillerConfig, *, prompt_model_name: str = "") -> None:
        from datautil.conversation.synth.verifiers import load_verifiers

        self.config = config
        self.prompt_model_name = prompt_model_name
        self._verifiers = load_verifiers(config.verifiers)
        self._tool_group_lock = threading.Lock()
        self._cached_tool_group: list[dict[str, Any]] = []
        self._tool_group_uses = 0
        self._static_system_prompt = self._build_static_system_prompt()

    def _build_static_system_prompt(self) -> str:
        """Build a 100% static system prompt so every call shares the exact same KV prefix."""
        reqs: list[str] = [
            "Call submit_sft_sample with a valid OpenAI-format conversation.",
            "Preserve the user's task prompt faithfully.",
        ]
        if self.config.incremental_output:
            reqs.append(
                "To save tokens, do NOT repeat provided `tools` schemas or the initial `user` message; "
                "submit only the `assistant` and `tool` turns (unless generating a multi-turn conversation)."
            )
        if self.config.require_thinking:
            reqs.append("Every assistant turn MUST include clear, step-by-step reasoning in `reasoning_content`.")
        elif self.config.forbid_thinking:
            reqs.append("Do NOT emit `reasoning_content` or `<think>` tags; answer directly.")
        if self.config.allow_tool_calls:
            reqs.append(
                "When using tools, emit `tool_calls` with valid JSON object string `arguments`, "
                'follow each assistant tool-calling turn immediately with matching `role: "tool"` responses '
                "having identical `tool_call_id`, and end with a final assistant answer."
            )
        else:
            reqs.append("Do NOT emit `tool_calls` or `tool` role messages.")
        if self.config.system_prompt:
            reqs.append(f"Default system prompt for the sample: {self.config.system_prompt}")
        return (
            "You are an SFT trajectory synthesizer. Produce accurate, high-signal trajectories "
            "strictly via the submit_sft_sample tool.\n\nRequirements:\n- " + "\n- ".join(reqs)
        )

    def _resolve_tools(
        self, task: TaskSpec, tool_pool: Sequence[dict[str, Any]], rng: random.Random
    ) -> list[dict[str, Any]]:
        if not self.config.allow_tool_calls:
            return []
        if task.tools:
            return canonical_tools(task.tools)
        if not tool_pool:
            return []
        reuse = max(1, int(self.config.tool_group_reuse))
        if reuse <= 1:
            return select_active_tools(task, tool_pool, True, rng)
        with self._tool_group_lock:
            if not self._cached_tool_group or self._tool_group_uses >= reuse:
                self._cached_tool_group = select_active_tools(task, tool_pool, True, rng)
                self._tool_group_uses = 0
            self._tool_group_uses += 1
            return list(self._cached_tool_group)

    def fill(
        self,
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        tool_pool: Sequence[dict[str, Any]],
        rng: random.Random,
    ) -> GeneratedSample:
        del simulator_client
        active_tools = self._resolve_tools(task, tool_pool, rng)
        sys_prompt = task.system_prompt or self.config.system_prompt
        source_text = str(task.metadata.get("source_text") or "").strip()

        # Prefix-cache friendly layout: shared canonical tools -> shared source passage -> per-task prompt LAST
        tools_blob = canonical_tools_json(active_tools)
        shared_parts: list[str] = []
        if tools_blob:
            shared_parts.append(f"Provided tools:\n{tools_blob}")
        if source_text:
            shared_parts.append(f"Grounded source passage:\n{source_text[: self.config.max_source_chars]}")
        if task.system_prompt and task.system_prompt != self.config.system_prompt:
            shared_parts.append(f"Sample system prompt:\n{task.system_prompt}")

        user_parts = [*shared_parts, f"Task prompt:\n{task.user_prompt}"]
        cache_key = _prefix_cache_id(
            f"{self._static_system_prompt}\n{tools_blob}\n{source_text[:512]}"
        )

        convo: list[dict[str, Any]] = [
            {"role": "system", "content": self._static_system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        last_errors: list[str] = []
        for attempt in range(self.config.max_retries + 1):
            payload = teacher_client.call_tool(
                convo,
                tool_schema=SUBMIT_SFT_SAMPLE_TOOL,
                tool_name="submit_sft_sample",
                prompt_cache_key=cache_key,
            )
            raw_tools = payload.get("tools")
            sample_tools = (
                canonical_tools(raw_tools)
                if isinstance(raw_tools, list) and raw_tools
                else list(active_tools)
            )
            messages = normalize_messages(payload.get("messages") or [], thinking_format=self.config.thinking_format)
            if self.config.incremental_output:
                messages = merge_incremental_messages(
                    messages, system_prompt=sys_prompt, user_prompt=task.user_prompt
                )
            errors = validate_generated_sample(
                messages,
                sample_tools,
                require_thinking=self.config.require_thinking,
                allow_tool_calls=self.config.allow_tool_calls,
                thinking_format=self.config.thinking_format,
                forbid_thinking=self.config.forbid_thinking,
            )
            if not errors and self._verifiers:
                errors = _run_verifiers(self._verifiers, task, messages, sample_tools)
            if not errors:
                return GeneratedSample(
                    sample_id=f"syn_{uuid.uuid4().hex[:12]}",
                    task_id=task.task_id,
                    messages=tuple(messages),
                    tools=tuple(sample_tools),
                    lineage=build_lineage(task, self.name, teacher_client.config.model, self.prompt_model_name),
                )
            last_errors = errors
            if attempt < self.config.max_retries:
                convo.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous submit_sft_sample output failed validation:\n- "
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
    """Native multi-turn rollout: teacher emits reasoning + tool_calls; simulator/executor answers tools & follow-ups."""

    name = "interactive"

    def __init__(self, config: FillerConfig, *, prompt_model_name: str = "") -> None:
        from datautil.conversation.synth.verifiers import load_verifiers

        self.config = config
        self.prompt_model_name = prompt_model_name
        self._verifiers = load_verifiers(config.verifiers)
        self._tool_group_lock = threading.Lock()
        self._cached_tool_group: list[dict[str, Any]] = []
        self._tool_group_uses = 0
        self._executor: Callable[..., Any] | None = (
            resolve_plugin_factory("synth_filler", config.tool_executor, default_script_attr="execute")
            if config.tool_executor
            else None
        )

    def _resolve_tools(
        self, task: TaskSpec, tool_pool: Sequence[dict[str, Any]], rng: random.Random
    ) -> list[dict[str, Any]]:
        if not self.config.allow_tool_calls:
            return []
        if task.tools:
            return canonical_tools(task.tools)
        if not tool_pool:
            return []
        reuse = max(1, int(self.config.tool_group_reuse))
        if reuse <= 1:
            return select_active_tools(task, tool_pool, True, rng)
        with self._tool_group_lock:
            if not self._cached_tool_group or self._tool_group_uses >= reuse:
                self._cached_tool_group = select_active_tools(task, tool_pool, True, rng)
                self._tool_group_uses = 0
            self._tool_group_uses += 1
            return list(self._cached_tool_group)

    def _run_tool(
        self,
        call: dict[str, Any],
        tools: Sequence[dict[str, Any]],
        task: TaskSpec,
        simulator_client: OpenAIToolClient,
    ) -> str:
        name, args_str = call["name"], call["arguments"]
        if self._executor is not None:
            parsed_args = json.loads(args_str) if args_str else {}
            out = self._executor(name, parsed_args)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        tools_blob = canonical_tools_json(tools)
        # Prefix-cache friendly: put canonical Available tools BEFORE dynamic Task context and Arguments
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
                    f"Available tools: {tools_blob}\n"
                    f"Task context: {task.user_prompt}\n"
                    f"Tool invoked: {name}\nArguments: {args_str}"
                ),
            },
        ]
        res = simulator_client.call_tool(
            sim_messages,
            tool_schema=SUBMIT_TOOL_OUTPUT_TOOL,
            tool_name="submit_tool_output",
            prompt_cache_key=_prefix_cache_id(f"sim\n{tools_blob}"),
        )
        return str(res.get("output") or "{}")

    def _run_assistant_turn(
        self,
        messages: list[dict[str, Any]],
        active_tools: list[dict[str, Any]],
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        *,
        cache_key: str,
    ) -> None:
        for _round in range(self.config.max_tool_rounds):
            api_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
            turn = teacher_client.chat_completion(
                api_msgs,
                tools=active_tools if (self.config.allow_tool_calls and active_tools) else None,
                prompt_cache_key=cache_key,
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
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": out_str})
        else:
            if messages and messages[-1]["role"] == "tool":
                api_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
                final_turn = teacher_client.chat_completion(api_msgs, tools=None, prompt_cache_key=cache_key)
                final_msg: dict[str, Any] = {"role": "assistant", "content": final_turn.content}
                if final_turn.reasoning_content:
                    final_msg["reasoning_content"] = final_turn.reasoning_content
                messages.append(final_msg)

    def _simulate_user_followup(
        self, messages: Sequence[dict[str, Any]], task: TaskSpec, simulator_client: OpenAIToolClient
    ) -> str:
        transcript = "\n".join(
            f"{m['role']}: {str(m.get('content') or '')[:600]}"
            for m in messages
            if m.get("role") in {"user", "assistant"}
        )
        sim_msgs = [
            {
                "role": "system",
                "content": (
                    "You are simulating the user in a realistic multi-turn conversation. "
                    "Write one concise, natural follow-up user turn that probes deeper, asks for a refinement, "
                    "or challenges an edge case. Reply with ONLY the user message text."
                ),
            },
            {
                "role": "user",
                "content": f"Domain: {task.domain} | Lang: {task.lang}\nConversation so far:\n{transcript}",
            },
        ]
        return simulator_client.chat_completion(sim_msgs, tools=None, max_tokens=256).content.strip()

    def fill(
        self,
        task: TaskSpec,
        teacher_client: OpenAIToolClient,
        simulator_client: OpenAIToolClient,
        tool_pool: Sequence[dict[str, Any]],
        rng: random.Random,
    ) -> GeneratedSample:
        active_tools = self._resolve_tools(task, tool_pool, rng)
        # Prefix-cache friendly: put static system prompt & fixed instructions BEFORE per-task source passage
        sys_parts: list[str] = []
        if task.system_prompt or self.config.system_prompt:
            sys_parts.append(str(task.system_prompt or self.config.system_prompt))
        if self.config.require_thinking:
            sys_parts.append("Think carefully step-by-step before responding or invoking tools.")
        source_text = str(task.metadata.get("source_text") or "").strip()
        if source_text:
            sys_parts.append(f"Reference passage:\n{source_text[: self.config.max_source_chars]}")
        sys_content = "\n\n".join(sys_parts)
        cache_key = _prefix_cache_id(f"int\n{canonical_tools_json(active_tools)}\n{sys_content[:512]}")

        raw_followups = task.metadata.get("followup_prompts")
        followups = [str(x).strip() for x in raw_followups if str(x).strip()] if isinstance(raw_followups, list) else []
        planned_turns = (
            min(self.config.max_turns, 1 + len(followups))
            if followups
            else (self.config.max_turns if self.config.multi_turn else 1)
        )

        last_errors: list[str] = []
        messages: list[dict[str, Any]] = []
        for attempt in range(self.config.max_retries + 1):
            has_prior_work = any(m.get("role") == "tool" for m in messages[:-1]) or (
                sum(1 for m in messages[:-1] if m.get("role") == "assistant") >= 1
            )
            can_repair_last = (
                attempt > 0
                and self.config.repair_last_turn_only
                and has_prior_work
                and messages[-1].get("role") == "assistant"
                and not messages[-1].get("tool_calls")
            )
            if can_repair_last:
                # Preserve all preceding turns & tool outputs (reuses KV prefix cache and skips re-running tools)
                prefix_msgs = list(messages[:-1])
                repair_api = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
                repair_api.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous final response failed validation:\n- "
                            + "\n- ".join(last_errors)
                            + "\nProvide a corrected final assistant response directly answering the last turn."
                        ),
                    }
                )
                rep_turn = teacher_client.chat_completion(repair_api, tools=None, prompt_cache_key=cache_key)
                rep_msg: dict[str, Any] = {"role": "assistant", "content": rep_turn.content}
                if rep_turn.reasoning_content:
                    rep_msg["reasoning_content"] = rep_turn.reasoning_content
                messages = [*prefix_msgs, rep_msg]
            else:
                messages = []
                if sys_content:
                    messages.append({"role": "system", "content": sys_content})
                messages.append({"role": "user", "content": task.user_prompt})
                self._run_assistant_turn(
                    messages, active_tools, task, teacher_client, simulator_client, cache_key=cache_key
                )

                for turn_idx in range(1, planned_turns):
                    next_user = (
                        followups[turn_idx - 1]
                        if turn_idx - 1 < len(followups)
                        else self._simulate_user_followup(messages, task, simulator_client)
                    )
                    if not next_user:
                        break
                    messages.append({"role": "user", "content": next_user})
                    self._run_assistant_turn(
                        messages, active_tools, task, teacher_client, simulator_client, cache_key=cache_key
                    )

            norm_msgs = normalize_messages(messages, thinking_format=self.config.thinking_format)
            errors = validate_generated_sample(
                norm_msgs,
                active_tools,
                require_thinking=self.config.require_thinking,
                allow_tool_calls=self.config.allow_tool_calls,
                thinking_format=self.config.thinking_format,
                forbid_thinking=self.config.forbid_thinking,
            )
            if not errors and self._verifiers:
                errors = _run_verifiers(self._verifiers, task, norm_msgs, active_tools)
            if not errors:
                return GeneratedSample(
                    sample_id=f"syn_{uuid.uuid4().hex[:12]}",
                    task_id=task.task_id,
                    messages=tuple(norm_msgs),
                    tools=tuple(active_tools),
                    lineage=build_lineage(task, self.name, teacher_client.config.model, self.prompt_model_name),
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
