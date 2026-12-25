"""Seed loading for conversations, prompts, documents (chunked), personas, and tool pools."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Sequence

import yaml

from datautil.common.errors import DataError
from datautil.common.storage import iter_raw
from datautil.conversation.reader import read_records
from datautil.conversation.synth.config import SeedSourceConfig


@dataclass(frozen=True)
class SeedItem:
    """Normalized seed unit consumed by synthesis strategies."""

    seed_id: str
    source: str
    kind: str
    domain: str
    lang: str
    prompt: str = ""
    response: str = ""
    thinking: str = ""
    text: str = ""
    tools: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SeedPool:
    """In-memory collection of seeds, optional personas, and optional tool definitions."""

    items: tuple[SeedItem, ...]
    personas: tuple[str, ...] = ()
    tool_pool: tuple[dict[str, Any], ...] = ()

    def by_kind(self, kind: str) -> list[SeedItem]:
        return [it for it in self.items if it.kind == kind]

    def sample(
        self,
        rng: random.Random,
        k: int,
        *,
        kind: str | None = None,
    ) -> list[SeedItem]:
        pool = self.by_kind(kind) if kind else list(self.items)
        if not pool:
            pool = list(self.items)
        if not pool:
            return []
        if len(pool) <= k:
            chosen = list(pool)
            rng.shuffle(chosen)
            return chosen
        return rng.sample(pool, k)

    def sample_persona(self, rng: random.Random) -> str | None:
        return rng.choice(self.personas) if self.personas else None

    def sample_tools(self, rng: random.Random, max_k: int = 4) -> list[dict[str, Any]]:
        if not self.tool_pool:
            return []
        k = min(len(self.tool_pool), max(1, rng.randint(1, max_k)))
        return list(rng.sample(list(self.tool_pool), k))


def _expand_paths(path: Path, suffixes: set[str]) -> list[Path]:
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in suffixes)
        if not files:
            raise DataError("invalid_synth_config", f"No seed files found in directory: {path}")
        return files
    if not path.exists():
        raise DataError("invalid_synth_config", f"Seed path does not exist: {path}")
    return [path]


def _chunk_text(text: str, chunk_chars: int, overlap_chars: int) -> list[tuple[int, int, str]]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [(0, len(cleaned), cleaned)]
    step = max(1, chunk_chars - overlap_chars)
    out: list[tuple[int, int, str]] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_chars)
        piece = cleaned[start:end].strip()
        if piece:
            out.append((start, end, piece))
        if end >= n:
            break
        start += step
    return out


def _load_conversations(src: SeedSourceConfig) -> list[SeedItem]:
    items: list[SeedItem] = []
    for fpath in _expand_paths(src.path, {".jsonl", ".ndjson", ".json", ".parquet"}):
        for rec in read_records(str(fpath), format_name=src.format_name):
            if src.max_items is not None and len(items) >= src.max_items:
                return items
            users = [m.content.strip() for m in rec.conversation.messages if m.role == "user" and m.content.strip()]
            assts = [m for m in rec.conversation.messages if m.role == "assistant"]
            prompt = "\n\n".join(users)
            response = "\n\n".join(m.content.strip() for m in assts if m.content.strip())
            thinking = "\n\n".join(
                m.reasoning_content.strip() for m in assts if m.reasoning_content and m.reasoning_content.strip()
            )
            raw_tools = rec.metadata.get("tools") if isinstance(rec.metadata, dict) else None
            tools = tuple(raw_tools) if isinstance(raw_tools, list) else ()
            if not prompt and not response:
                continue
            items.append(
                SeedItem(
                    seed_id=f"{src.name}:{rec.record_id}",
                    source=src.name,
                    kind="conversations",
                    domain=src.domain,
                    lang=src.lang,
                    prompt=prompt,
                    response=response,
                    thinking=thinking,
                    text=prompt,
                    tools=tools,
                    metadata=dict(rec.metadata) if isinstance(rec.metadata, dict) else {},
                )
            )
    return items


def _load_prompts(src: SeedSourceConfig) -> list[SeedItem]:
    items: list[SeedItem] = []
    for fpath in _expand_paths(src.path, {".jsonl", ".ndjson", ".json", ".parquet", ".txt"}):
        if fpath.suffix.lower() == ".txt":
            for lineno, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
                if src.max_items is not None and len(items) >= src.max_items:
                    return items
                txt = line.strip()
                if not txt:
                    continue
                items.append(
                    SeedItem(
                        seed_id=f"{src.name}:{fpath.name}:{lineno}",
                        source=src.name,
                        kind="prompts",
                        domain=src.domain,
                        lang=src.lang,
                        prompt=txt,
                        text=txt,
                    )
                )
        else:
            for idx, (_loc, row) in enumerate(iter_raw(str(fpath)), start=1):
                if src.max_items is not None and len(items) >= src.max_items:
                    return items
                if not isinstance(row, dict):
                    continue
                txt = str(row.get("prompt") or row.get("question") or row.get("instruction") or row.get("text") or "").strip()
                if not txt:
                    continue
                rid = str(row.get("id") or f"{fpath.name}:{idx}")
                raw_tools = row.get("tools")
                extra_meta = {
                    k: v
                    for k, v in row.items()
                    if k not in {"id", "prompt", "question", "instruction", "text", "response", "answer", "tools", "domain", "lang"}
                }
                items.append(
                    SeedItem(
                        seed_id=f"{src.name}:{rid}",
                        source=src.name,
                        kind="prompts",
                        domain=str(row.get("domain") or src.domain),
                        lang=str(row.get("lang") or src.lang),
                        prompt=txt,
                        response=str(row.get("response") or row.get("answer") or "").strip(),
                        text=txt,
                        tools=tuple(raw_tools) if isinstance(raw_tools, list) else (),
                        metadata=extra_meta,
                    )
                )
    return items


def _load_documents(src: SeedSourceConfig) -> list[SeedItem]:
    items: list[SeedItem] = []
    for fpath in _expand_paths(src.path, {".jsonl", ".ndjson", ".json", ".parquet", ".txt", ".md"}):
        if fpath.suffix.lower() in {".txt", ".md"}:
            raw_docs = [(fpath.stem, fpath.read_text(encoding="utf-8"), {})]
        else:
            raw_docs = []
            for idx, (_loc, row) in enumerate(iter_raw(str(fpath)), start=1):
                if not isinstance(row, dict):
                    continue
                body = str(row.get("text") or row.get("content") or row.get("document") or "")
                if body.strip():
                    raw_docs.append((str(row.get("id") or f"{fpath.name}:{idx}"), body, row))
        for doc_id, body, meta in raw_docs:
            for c_idx, (c_start, c_end, chunk) in enumerate(
                _chunk_text(body, src.chunk_chars, src.overlap_chars)
            ):
                if src.max_items is not None and len(items) >= src.max_items:
                    return items
                items.append(
                    SeedItem(
                        seed_id=f"{src.name}:{doc_id}#c{c_idx}",
                        source=src.name,
                        kind="documents",
                        domain=str(meta.get("domain") or src.domain),
                        lang=str(meta.get("lang") or src.lang),
                        text=chunk,
                        metadata={"doc_id": doc_id, "char_start": c_start, "char_end": c_end},
                    )
                )
    return items


def _load_personas(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    if not path.exists():
        raise DataError("invalid_synth_config", f"Personas file does not exist: {path}")
    out: list[str] = []
    if path.suffix.lower() in {".txt", ".md"}:
        out = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        for _loc, row in iter_raw(str(path)):
            if isinstance(row, str) and row.strip():
                out.append(row.strip())
            elif isinstance(row, dict):
                val = str(row.get("persona") or row.get("description") or row.get("text") or "").strip()
                if val:
                    out.append(val)
    return tuple(out)


def _load_tool_pool(path: Path | None) -> tuple[dict[str, Any], ...]:
    if path is None:
        return ()
    if not path.exists():
        raise DataError("invalid_synth_config", f"tool_pool file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) if path.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
    if isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        raw = raw["tools"]
    if not isinstance(raw, list):
        raise DataError("invalid_synth_config", f"tool_pool must contain a list of tool schemas: {path}")
    return tuple(item for item in raw if isinstance(item, dict))


def load_seed_pool(
    sources: Sequence[SeedSourceConfig],
    *,
    personas_path: Path | None = None,
    tool_pool_path: Path | None = None,
) -> SeedPool:
    """Load all configured seed sources, personas, and optional tool definitions."""
    all_items: list[SeedItem] = []
    for src in sources:
        if src.kind == "conversations":
            all_items.extend(_load_conversations(src))
        elif src.kind == "prompts":
            all_items.extend(_load_prompts(src))
        elif src.kind == "documents":
            all_items.extend(_load_documents(src))
    if not all_items:
        raise DataError("invalid_synth_config", "Loaded 0 seed items from configured seeds")
    return SeedPool(
        items=tuple(all_items),
        personas=_load_personas(personas_path),
        tool_pool=_load_tool_pool(tool_pool_path),
    )
