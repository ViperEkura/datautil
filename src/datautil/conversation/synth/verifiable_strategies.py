"""Zero-prompt-call seed passthrough and deterministic verifiable-IF synthesis strategies."""

from __future__ import annotations

import random
import threading
from typing import Any
import uuid

from datautil.conversation.synth.client import OpenAIToolClient
from datautil.conversation.synth.seeds import SeedItem, SeedPool
from datautil.conversation.synth.strategies import TaskSpec, normalize_tool_schema

_ZH_JSON_KEYS = ("summary", "key_points", "conclusion")
_EN_JSON_KEYS = ("summary", "key_points", "conclusion")


class SeedPassthroughStrategy:
    """Emit pre-curated seeds directly as TaskSpecs without calling prompt_model.

    Supports deterministic sequential consumption (without replacement) across waves
    and preserves seed metadata such as ``system``, ``constraints``, ``source_text``,
    ``expect_no_tool_call``, and ``followup_prompts``.
    """

    name = "seed_passthrough"
    requires_prompt_model = False

    def __init__(
        self,
        *,
        kind: str | None = None,
        sequential: bool = True,
        shuffle: bool = False,
        domain: str | None = None,
        lang: str | None = None,
        system_prompt: str | None = None,
        with_tools: bool = False,
    ) -> None:
        self.kind = kind.strip().lower() if isinstance(kind, str) and kind.strip() else None
        self.sequential = bool(sequential)
        self.shuffle = bool(shuffle)
        self.domain = domain
        self.lang = lang
        self.system_prompt = system_prompt
        self.with_tools = bool(with_tools)
        self._lock = threading.Lock()
        self._cursor = 0
        self._order: list[int] | None = None
        self._consumed_seed_ids: set[str] = set()

    def mark_consumed_seeds(self, seed_ids: set[str]) -> None:
        """Skip seed_ids already present in checkpointed tasks on resume."""
        with self._lock:
            self._consumed_seed_ids.update(seed_ids)

    def _select_seeds(self, pool: SeedPool, rng: random.Random, count: int) -> list[SeedItem]:
        items = pool.by_kind(self.kind) if self.kind else list(pool.items)
        if not items:
            items = list(pool.items)
        if not items:
            return []
        if not self.sequential:
            return [rng.choice(items) for _ in range(count)]

        with self._lock:
            if self._order is None or len(self._order) != len(items):
                self._order = list(range(len(items)))
                if self.shuffle:
                    rng.shuffle(self._order)
                self._cursor = 0
            chosen: list[SeedItem] = []
            while self._cursor < len(self._order) and len(chosen) < count:
                cand = items[self._order[self._cursor]]
                self._cursor += 1
                if cand.seed_id in self._consumed_seed_ids:
                    continue
                self._consumed_seed_ids.add(cand.seed_id)
                chosen.append(cand)
            return chosen

    def _seed_to_task(self, item: SeedItem, pool: SeedPool, rng: random.Random) -> TaskSpec:
        meta = dict(item.metadata) if isinstance(item.metadata, dict) else {}
        sys_prompt = self.system_prompt
        if isinstance(meta.get("system"), str) and meta["system"].strip():
            sys_prompt = meta["system"].strip()
        elif isinstance(meta.get("system_prompt"), str) and meta["system_prompt"].strip():
            sys_prompt = meta["system_prompt"].strip()

        raw_tools: list[dict[str, Any]] = list(item.tools)
        if not raw_tools and self.with_tools:
            raw_tools = pool.sample_tools(rng)
        norm_tools = tuple(nt for t in raw_tools if (nt := normalize_tool_schema(t)) is not None)

        prompt = (item.prompt or item.text).strip()
        if item.kind == "documents" and "source_text" not in meta and item.text.strip():
            meta["source_text"] = item.text.strip()

        return TaskSpec(
            task_id=f"tsk_{uuid.uuid4().hex[:12]}",
            strategy=self.name,
            user_prompt=prompt,
            system_prompt=sys_prompt,
            tools=norm_tools,
            domain=self.domain or item.domain,
            lang=self.lang or item.lang,
            difficulty=str(meta.get("difficulty") or "medium"),
            seed_ids=(item.seed_id,),
            persona=str(meta["persona"]) if meta.get("persona") else None,
            metadata=meta,
        )

    def propose(
        self,
        pool: SeedPool,
        client: OpenAIToolClient,
        rng: random.Random,
        count: int,
    ) -> list[TaskSpec]:
        del client
        chosen = self._select_seeds(pool, rng, max(1, count))
        return [self._seed_to_task(it, pool, rng) for it in chosen if (it.prompt or it.text).strip()]


class VerifiableIFStrategy:
    """Programmatically attach verifiable formatting/length/negative constraints to seed prompts.

    Requires zero ``prompt_model`` API calls and attaches structured ``constraints`` metadata
    so ``ConstraintsVerifier`` can enforce 100% deterministic rejection sampling.
    """

    name = "verifiable_if"
    requires_prompt_model = False

    def __init__(
        self,
        *,
        lang: str = "auto",
        domain: str = "instruction_format",
        negative_fence_ratio: float = 0.5,
        sequential: bool = True,
        shuffle: bool = True,
        system_prompt: str | None = None,
    ) -> None:
        self.lang = lang
        self.domain = domain
        self.negative_fence_ratio = max(0.0, min(1.0, float(negative_fence_ratio)))
        self.system_prompt = system_prompt
        self._passthrough = SeedPassthroughStrategy(
            sequential=sequential,
            shuffle=shuffle,
            domain=domain,
            lang=None if lang == "auto" else lang,
            system_prompt=system_prompt,
        )

    def mark_consumed_seeds(self, seed_ids: set[str]) -> None:
        self._passthrough.mark_consumed_seeds(seed_ids)

    @staticmethod
    def _is_zh(text: str, lang: str) -> bool:
        if lang.lower().startswith("zh"):
            return True
        if lang.lower().startswith("en"):
            return False
        return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff") >= 4

    def _build_constraint_bundle(
        self, rng: random.Random, *, is_zh: bool
    ) -> tuple[str, dict[str, Any]]:
        if rng.random() < self.negative_fence_ratio:
            mode = rng.choice(("raw_json", "no_fence_bullets"))
            if mode == "raw_json":
                keys = list(_ZH_JSON_KEYS if is_zh else _EN_JSON_KEYS)
                constraints: dict[str, Any] = {
                    "no_markdown_fence": True,
                    "valid_json": True,
                    "json_required_keys": keys,
                }
                if is_zh:
                    instr = (
                        f"请严格输出合法的裸 JSON 对象，必须包含键 {keys}；"
                        "严禁使用 Markdown 代码块（不要输出 ``` 或 ```json），也不要附加任何前后说明文字。"
                    )
                else:
                    instr = (
                        f"Respond with a strictly valid raw JSON object containing keys {keys}. "
                        "Do NOT wrap the output in Markdown code fences (no ``` or ```json) and do NOT add any surrounding text."
                    )
                return instr, constraints

            n_bullets = rng.choice((3, 4, 5))
            max_chars = 600 if is_zh else 1200
            constraints = {
                "no_markdown_fence": True,
                "exact_bullets": n_bullets,
                "max_chars": max_chars,
            }
            if is_zh:
                instr = (
                    f"请严格使用 {n_bullets} 条以 `- ` 开头的要点作答，总字数不超过 {max_chars} 字；"
                    "严禁使用任何 Markdown 代码块（不要出现 ```），不要额外输出开场白或总结段。"
                )
            else:
                instr = (
                    f"Reply using strictly {n_bullets} bullet items starting with `- `, keeping total length under {max_chars} characters. "
                    "Do NOT use Markdown code fences (```) and omit any intro or outro."
                )
            return instr, constraints

        mode = rng.choice(("exact_lines", "end_marker"))
        if mode == "exact_lines":
            n_lines = rng.choice((3, 4))
            max_chars = 450 if is_zh else 900
            constraints = {"exact_lines": n_lines, "max_chars": max_chars, "no_markdown_fence": True}
            if is_zh:
                instr = f"请严格用 {n_lines} 行非空纯文本作答，总字数不超过 {max_chars} 字，禁止使用 Markdown 代码块。"
            else:
                instr = f"Answer in strictly {n_lines} non-empty plain-text lines, under {max_chars} characters total, without Markdown code fences."
            return instr, constraints

        marker = "【完毕】" if is_zh else "[END]"
        max_chars = 500 if is_zh else 1000
        constraints = {"end_with": marker, "max_chars": max_chars, "no_markdown_fence": True}
        if is_zh:
            instr = f"请在 {max_chars} 字以内直接回答，禁止使用 Markdown 代码块，且回答末尾必须严格以 `{marker}` 结尾。"
        else:
            instr = f"Answer concisely within {max_chars} characters without Markdown code fences, and end your response with exactly `{marker}`."
        return instr, constraints

    def propose(
        self,
        pool: SeedPool,
        client: OpenAIToolClient,
        rng: random.Random,
        count: int,
    ) -> list[TaskSpec]:
        base_tasks = self._passthrough.propose(pool, client, rng, count)
        out: list[TaskSpec] = []
        for task in base_tasks:
            is_zh = self._is_zh(task.user_prompt, task.lang if self.lang == "auto" else self.lang)
            instr, constraints = self._build_constraint_bundle(rng, is_zh=is_zh)
            meta = dict(task.metadata)
            meta["constraints"] = constraints
            out.append(
                TaskSpec(
                    task_id=task.task_id,
                    strategy=self.name,
                    user_prompt=f"{task.user_prompt}\n\n{instr}",
                    system_prompt=task.system_prompt,
                    tools=task.tools,
                    domain=self.domain,
                    lang="zh" if is_zh else "en",
                    difficulty=task.difficulty,
                    seed_ids=task.seed_ids,
                    persona=task.persona,
                    metadata=meta,
                )
            )
        return out
