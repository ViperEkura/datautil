"""Built-in literature-backed SFT task proposal strategies using OpenAI tool calling."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any, Protocol
import uuid

from datautil.common.plugins import register_plugin
from datautil.conversation.synth.client import OpenAIToolClient
from datautil.conversation.synth.seeds import SeedItem, SeedPool

DEFAULT_EVOL_MUTATIONS: tuple[str, ...] = (
    "add_constraints",
    "deepen_reasoning",
    "concretize",
    "complicate_input",
    "multi_step_tools",
)

_DEFAULT_PERSONAS: tuple[str, ...] = (
    "a senior backend reliability engineer debugging production incidents",
    "a data scientist designing reproducible statistical experiments",
    "a technical educator explaining complex concepts with concrete examples",
    "a security auditor reviewing edge cases and failure modes",
    "a product analyst synthesizing structured recommendations from messy data",
)

SUBMIT_TASK_BATCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_task_batch",
        "description": "Submit a batch of synthesized SFT tasks for downstream trajectory generation.",
        "parameters": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "system": {"type": "string", "description": "Optional system instruction."},
                            "user_prompt": {"type": "string", "description": "Self-contained user instruction."},
                            "tools": {
                                "type": "array",
                                "description": "Optional OpenAI function tool definitions needed for this task.",
                                "items": {"type": "object"},
                            },
                            "domain": {"type": "string"},
                            "lang": {"type": "string"},
                            "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
                        },
                        "required": ["user_prompt"],
                    },
                }
            },
            "required": ["tasks"],
        },
    },
}


@dataclass(frozen=True)
class TaskSpec:
    """Proposed task specification passed from Stage 1 (Strategy) to Stage 2 (Filler)."""

    task_id: str
    strategy: str
    user_prompt: str
    system_prompt: str | None = None
    tools: tuple[dict[str, Any], ...] = ()
    domain: str = "general"
    lang: str = "auto"
    difficulty: str = "medium"
    seed_ids: tuple[str, ...] = ()
    evol_depth: int = 0
    persona: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "strategy": self.strategy,
            "user_prompt": self.user_prompt,
            "system_prompt": self.system_prompt,
            "tools": list(self.tools),
            "domain": self.domain,
            "lang": self.lang,
            "difficulty": self.difficulty,
            "seed_ids": list(self.seed_ids),
            "evol_depth": self.evol_depth,
            "persona": self.persona,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=str(data["task_id"]),
            strategy=str(data.get("strategy", "unknown")),
            user_prompt=str(data["user_prompt"]),
            system_prompt=data.get("system_prompt"),
            tools=tuple(data.get("tools") or ()),
            domain=str(data.get("domain", "general")),
            lang=str(data.get("lang", "auto")),
            difficulty=str(data.get("difficulty", "medium")),
            seed_ids=tuple(str(x) for x in (data.get("seed_ids") or ())),
            evol_depth=int(data.get("evol_depth", 0)),
            persona=data.get("persona"),
            metadata=dict(data.get("metadata") or {}),
        )


class TaskStrategy(Protocol):
    """Protocol implemented by built-in and custom .py synthesis strategies."""

    name: str
    requires_prompt_model: bool

    def propose(
        self,
        pool: SeedPool,
        client: OpenAIToolClient,
        rng: random.Random,
        count: int,
    ) -> list[TaskSpec]: ...


def normalize_tool_schema(raw: Any) -> dict[str, Any] | None:
    """Normalize a tool definition into canonical OpenAI function tool schema."""
    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") if raw.get("type") == "function" and isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    params = fn.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "description": str(fn.get("description") or f"Invoke {name.strip()}."),
            "parameters": params,
        },
    }


def _format_seed_examples(seeds: list[SeedItem]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(seeds, start=1):
        body = item.prompt or item.text
        lines.append(f"Example {idx} (domain={item.domain}, lang={item.lang}):\nPrompt: {body[:600]}")
        if item.tools:
            tool_names = [t.get("function", {}).get("name", t.get("name", "")) for t in item.tools]
            lines.append(f"Tools: {[n for n in tool_names if n]}")
    return "\n\n".join(lines)


def _parse_task_batch(
    payload: dict[str, Any],
    *,
    strategy: str,
    default_domain: str,
    default_lang: str,
    seed_ids: tuple[str, ...],
    evol_depth: int = 0,
    persona: str | None = None,
    fallback_tools: list[dict[str, Any]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> list[TaskSpec]:
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list):
        return []
    out: list[TaskSpec] = []
    for entry in raw_tasks:
        if not isinstance(entry, dict):
            continue
        prompt = str(entry.get("user_prompt") or "").strip()
        if not prompt:
            continue
        raw_tools = entry.get("tools")
        norm_tools: list[dict[str, Any]] = []
        if isinstance(raw_tools, list):
            for t in raw_tools:
                nt = normalize_tool_schema(t)
                if nt is not None:
                    norm_tools.append(nt)
        if not norm_tools and fallback_tools:
            norm_tools = [nt for t in fallback_tools if (nt := normalize_tool_schema(t)) is not None]
        diff = str(entry.get("difficulty") or "medium").lower()
        if diff not in {"easy", "medium", "hard"}:
            diff = "medium"
        out.append(
            TaskSpec(
                task_id=f"tsk_{uuid.uuid4().hex[:12]}",
                strategy=strategy,
                user_prompt=prompt,
                system_prompt=str(entry["system"]).strip() if entry.get("system") else None,
                tools=tuple(norm_tools),
                domain=str(entry.get("domain") or default_domain),
                lang=str(entry.get("lang") or default_lang),
                difficulty=diff,
                seed_ids=seed_ids,
                evol_depth=evol_depth,
                persona=persona,
                metadata=dict(extra_meta or {}),
            )
        )
    return out


class SelfInstructStrategy:
    """Few-shot seed expansion strategy (Wang et al., Self-Instruct)."""

    name = "self_instruct"

    def __init__(
        self,
        *,
        few_shot_k: int = 3,
        proposals_per_call: int = 3,
        with_tools: bool = False,
        domain: str | None = None,
        lang: str | None = None,
        instruction: str | None = None,
    ) -> None:
        self.few_shot_k = max(1, int(few_shot_k))
        self.proposals_per_call = max(1, int(proposals_per_call))
        self.with_tools = bool(with_tools)
        self.domain = domain
        self.lang = lang
        self.instruction = instruction

    def propose(
        self, pool: SeedPool, client: OpenAIToolClient, rng: random.Random, count: int
    ) -> list[TaskSpec]:
        n_req = max(1, min(self.proposals_per_call, count))
        seeds = pool.sample(rng, self.few_shot_k, kind="conversations")
        if not seeds:
            seeds = pool.sample(rng, self.few_shot_k)
        default_domain = self.domain or (seeds[0].domain if seeds else "general")
        default_lang = self.lang or (seeds[0].lang if seeds else "auto")
        fallback_tools = sorted(
            pool.sample_tools(rng), key=lambda t: str(t.get("function", {}).get("name", ""))
        ) if self.with_tools else []
        tool_hint = (
            "Include realistic OpenAI function tool definitions in each task's `tools` field."
            if self.with_tools
            else "Tools are optional; omit `tools` unless genuinely needed."
        )
        if fallback_tools:
            tool_hint += f"\nAvailable reference tools:\n{json.dumps(fallback_tools, sort_keys=True, ensure_ascii=False)}"
        extra = f"\nAdditional guidance: {self.instruction}" if self.instruction else ""
        # Static guidance & shared tools/seeds first, dynamic batch request count LAST
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert SFT dataset designer. Generate novel, diverse, self-contained tasks "
                    "inspired by the seed examples without copying them verbatim. Always call submit_task_batch."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{tool_hint}{extra}\n\nSeed examples:\n{_format_seed_examples(seeds)}\n\n"
                    f"Generate {n_req} distinct new tasks (domain={default_domain}, lang={default_lang})."
                ),
            },
        ]
        payload = client.call_tool(messages, tool_schema=SUBMIT_TASK_BATCH_TOOL, tool_name="submit_task_batch")
        return _parse_task_batch(
            payload,
            strategy=self.name,
            default_domain=default_domain,
            default_lang=default_lang,
            seed_ids=tuple(s.seed_id for s in seeds),
            fallback_tools=fallback_tools,
        )


class EvolInstructStrategy:
    """Multi-round complexity evolution strategy (Xu et al., WizardLM / Evol-Instruct)."""

    name = "evol_instruct"

    def __init__(
        self,
        *,
        rounds: int = 2,
        mutations: list[str] | tuple[str, ...] | None = None,
        with_tools: bool = True,
        keep_intermediate: bool = False,
        domain: str | None = None,
        lang: str | None = None,
    ) -> None:
        self.rounds = max(1, int(rounds))
        self.mutations = tuple(mutations) if mutations else DEFAULT_EVOL_MUTATIONS
        self.with_tools = bool(with_tools)
        self.keep_intermediate = bool(keep_intermediate)
        self.domain = domain
        self.lang = lang

    def propose(
        self, pool: SeedPool, client: OpenAIToolClient, rng: random.Random, count: int
    ) -> list[TaskSpec]:
        seeds = pool.sample(rng, max(1, min(count, 2)), kind="conversations")
        if not seeds:
            seeds = pool.sample(rng, max(1, min(count, 2)))
        results: list[TaskSpec] = []
        for seed in seeds:
            current_prompt = seed.prompt or seed.text
            current_tools: list[dict[str, Any]] = list(seed.tools)
            if not current_tools and self.with_tools:
                current_tools = pool.sample_tools(rng)
            current_tools = sorted(current_tools, key=lambda t: str(t.get("function", {}).get("name", "")))
            applied: list[str] = []
            last_task: TaskSpec | None = None
            default_domain = self.domain or seed.domain
            default_lang = self.lang or seed.lang
            for r_idx in range(1, self.rounds + 1):
                mutation = rng.choice(self.mutations)
                applied.append(mutation)
                tool_note = (
                    "Ensure the evolved task requires calling one or more tools and include their OpenAI `tools` schemas."
                    if (self.with_tools or mutation == "multi_step_tools")
                    else "Preserve clarity while increasing complexity."
                )
                if current_tools:
                    tool_note += f"\nReference tools:\n{json.dumps(current_tools, sort_keys=True, ensure_ascii=False)}"
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are an Evol-Instruct prompt rewriter. Rewrite the prompt into a strictly more "
                            "challenging, realistic, self-contained task using the requested mutation operator. "
                            "Submit exactly 1 evolved task via submit_task_batch."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{tool_note}\n\n"
                            f"Evolution round {r_idx}/{self.rounds} | Mutation operator: {mutation}\n"
                            f"Original prompt:\n{current_prompt}"
                        ),
                    },
                ]
                payload = client.call_tool(messages, tool_schema=SUBMIT_TASK_BATCH_TOOL, tool_name="submit_task_batch")
                batch = _parse_task_batch(
                    payload,
                    strategy=self.name,
                    default_domain=default_domain,
                    default_lang=default_lang,
                    seed_ids=(seed.seed_id,),
                    evol_depth=r_idx,
                    fallback_tools=current_tools if self.with_tools else None,
                    extra_meta={"mutations": list(applied)},
                )
                if not batch:
                    break
                last_task = batch[0]
                if self.keep_intermediate and r_idx < self.rounds:
                    results.append(last_task)
                current_prompt = last_task.user_prompt
                if last_task.tools:
                    current_tools = sorted(
                        list(last_task.tools), key=lambda t: str(t.get("function", {}).get("name", ""))
                    )
            if last_task is not None:
                results.append(last_task)
        return results


class PersonaInstructStrategy:
    """Persona-driven task diversity strategy (Chan et al., Persona Hub)."""

    name = "persona_instruct"

    def __init__(
        self,
        *,
        few_shot_k: int = 2,
        proposals_per_call: int = 3,
        with_tools: bool = False,
        domain: str | None = None,
        lang: str | None = None,
    ) -> None:
        self.few_shot_k = max(0, int(few_shot_k))
        self.proposals_per_call = max(1, int(proposals_per_call))
        self.with_tools = bool(with_tools)
        self.domain = domain
        self.lang = lang

    def propose(
        self, pool: SeedPool, client: OpenAIToolClient, rng: random.Random, count: int
    ) -> list[TaskSpec]:
        n_req = max(1, min(self.proposals_per_call, count))
        persona = pool.sample_persona(rng) or rng.choice(_DEFAULT_PERSONAS)
        seeds = pool.sample(rng, self.few_shot_k) if self.few_shot_k > 0 else []
        default_domain = self.domain or (seeds[0].domain if seeds else "general")
        default_lang = self.lang or (seeds[0].lang if seeds else "auto")
        fallback_tools = sorted(
            pool.sample_tools(rng), key=lambda t: str(t.get("function", {}).get("name", ""))
        ) if self.with_tools else []
        tool_hint = (
            f"Include relevant OpenAI tool schemas in `tools`.\nReference tools:\n{json.dumps(fallback_tools, sort_keys=True, ensure_ascii=False)}"
            if self.with_tools and fallback_tools
            else ("Include realistic OpenAI tool schemas in `tools`." if self.with_tools else "")
        )
        prefix_blocks = [b for b in (tool_hint, f"Reference style seeds:\n{_format_seed_examples(seeds)}" if seeds else "") if b]
        prefix_text = ("\n\n".join(prefix_blocks) + "\n\n") if prefix_blocks else ""
        # Shared tools & reference seeds first, dynamic Persona & count LAST
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a Persona-Hub prompt synthesizer. Create realistic user prompts written from "
                    "the given persona's exact perspective, goals, and constraints. Call submit_task_batch."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{prefix_text}"
                    f"Persona: {persona}\n"
                    f"Generate {n_req} authentic tasks (domain={default_domain}, lang={default_lang})."
                ),
            },
        ]
        payload = client.call_tool(messages, tool_schema=SUBMIT_TASK_BATCH_TOOL, tool_name="submit_task_batch")
        return _parse_task_batch(
            payload,
            strategy=self.name,
            default_domain=default_domain,
            default_lang=default_lang,
            seed_ids=tuple(s.seed_id for s in seeds),
            persona=persona,
            fallback_tools=fallback_tools,
        )


class DocToQaStrategy:
    """Document-grounded QA and reasoning task generation strategy."""

    name = "doc_to_qa"

    def __init__(
        self,
        *,
        questions_per_chunk: int = 3,
        with_tools: bool = False,
        domain: str | None = None,
        lang: str | None = None,
        max_source_chars: int = 8000,
    ) -> None:
        self.questions_per_chunk = max(1, int(questions_per_chunk))
        self.with_tools = bool(with_tools)
        self.domain = domain
        self.lang = lang
        self.max_source_chars = max(200, int(max_source_chars))

    def propose(
        self, pool: SeedPool, client: OpenAIToolClient, rng: random.Random, count: int
    ) -> list[TaskSpec]:
        n_req = max(1, min(self.questions_per_chunk, count))
        chunks = pool.sample(rng, 1, kind="documents")
        if not chunks:
            chunks = pool.sample(rng, 1)
        chunk = chunks[0]
        source_text = (chunk.text or chunk.prompt).strip()
        default_domain = self.domain or chunk.domain
        default_lang = self.lang or chunk.lang
        fallback_tools = sorted(
            pool.sample_tools(rng), key=lambda t: str(t.get("function", {}).get("name", ""))
        ) if self.with_tools else []
        tool_hint = (
            "Include OpenAI function tool definitions if tool usage helps answer the question."
            if self.with_tools
            else "Focus on grounded reasoning questions answerable from the passage."
        )
        # Put static hint & source passage BEFORE dynamic question count
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a document-grounded QA designer. Propose high-value, self-contained questions or "
                    "analysis tasks grounded strictly in the provided passage. Always call submit_task_batch."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{tool_hint}\n\n"
                    f"Source passage ({chunk.seed_id}):\n{source_text[: self.max_source_chars]}\n\n"
                    f"Generate {n_req} grounded tasks (domain={default_domain}, lang={default_lang})."
                ),
            },
        ]
        payload = client.call_tool(messages, tool_schema=SUBMIT_TASK_BATCH_TOOL, tool_name="submit_task_batch")
        return _parse_task_batch(
            payload,
            strategy=self.name,
            default_domain=default_domain,
            default_lang=default_lang,
            seed_ids=(chunk.seed_id,),
            fallback_tools=fallback_tools,
            extra_meta={"source_text": source_text, "doc_id": chunk.metadata.get("doc_id", chunk.seed_id)},
        )


def register_builtin_strategies() -> None:
    from datautil.conversation.synth.verifiable_strategies import (
        SeedPassthroughStrategy,
        VerifiableIFStrategy,
    )

    register_plugin("synth_strategy", "self_instruct", SelfInstructStrategy)
    register_plugin("synth_strategy", "evol_instruct", EvolInstructStrategy)
    register_plugin("synth_strategy", "persona_instruct", PersonaInstructStrategy)
    register_plugin("synth_strategy", "doc_to_qa", DocToQaStrategy)
    register_plugin("synth_strategy", "seed_passthrough", SeedPassthroughStrategy)
    register_plugin("synth_strategy", "verifiable_if", VerifiableIFStrategy)


register_builtin_strategies()
