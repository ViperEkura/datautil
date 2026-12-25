"""Helper utilities for SFT recipe decontamination, stratified splits, and domain export."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any, Callable, Sequence

from datautil.common.errors import DataError
from datautil.conversation.decontamination import ReferenceIndex, collect_reference_files
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import project_record_text


def decontam_shingle_indices(
    records: Sequence[DatasetRecord],
    active_indices: Sequence[int],
    refs: Sequence[str],
    base_dir: Path,
    *,
    fields: tuple[str, ...],
    window_chars: int = 48,
    min_chars: int = 24,
) -> set[int]:
    """Exact sliding-window alphanumeric+CJK decontamination backed by ``ReferenceIndex``."""
    resolved_refs: list[str] = []
    for raw in refs:
        rpath = Path(raw)
        resolved = rpath if rpath.is_absolute() else (base_dir / rpath).resolve()
        if not resolved.exists():
            raise DataError("invalid_sft_recipe", f"Decontam reference not found: {resolved}")
        resolved_refs.append(str(resolved))

    index = ReferenceIndex(window_chars=int(window_chars), min_chars=int(min_chars))
    for benchmark, path in collect_reference_files(resolved_refs):
        if path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                text = line.strip()
                if text:
                    index.add_text(benchmark, text)
        elif path.suffix.lower() in {".jsonl", ".ndjson"}:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                    val = (
                        obj.get("question")
                        or obj.get("prompt")
                        or obj.get("text")
                        or text
                        if isinstance(obj, dict)
                        else text
                    )
                except json.JSONDecodeError:
                    val = text
                index.add_text(benchmark, str(val))
        else:
            from datautil.conversation.decontamination import _read_reference_texts

            for text in _read_reference_texts(path):
                index.add_text(benchmark, text)

    if not index.hashes and not index.windows:
        return set()

    hits: set[int] = set()
    for idx in active_indices:
        proj = project_record_text(records[idx], fields=fields)
        if proj and index.match(proj) is not None:
            hits.add(idx)
    return hits


def stratified_train_val_split(
    rows: list[dict[str, Any]],
    metas: Sequence[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ``rows`` into ``(train_rows, val_rows)`` stratified by (domain, lang, has_thinking)."""
    if val_ratio <= 0 or len(rows) < 2:
        return rows, []
    rng = random.Random(seed)
    groups: dict[tuple[str, str, bool], list[int]] = defaultdict(list)
    for idx, meta in enumerate(metas):
        key = (
            str(meta.get("domain", "unknown")),
            str(meta.get("lang", "unknown")),
            bool(meta.get("has_thinking", False)),
        )
        groups[key].append(idx)

    val_indices: set[int] = set()
    for key in sorted(groups):
        bucket = list(groups[key])
        rng.shuffle(bucket)
        if len(bucket) < 2:
            continue
        k = max(1, min(len(bucket) - 1, int(round(len(bucket) * val_ratio))))
        val_indices.update(bucket[:k])

    if not val_indices:
        val_indices.add(0)

    train_rows = [row for i, row in enumerate(rows) if i not in val_indices]
    val_rows = [row for i, row in enumerate(rows) if i in val_indices]
    return train_rows, val_rows


def write_grouped_by_domain(
    rows: list[dict[str, Any]],
    data_dir: Path,
    *,
    fmt: str,
    num_shards: int,
    writer_fn: Callable[..., list[str]],
) -> list[str]:
    """Write training rows into ``data_dir/<domain>/train-*.<ext>`` subdirectories."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        dom = str(row.get("domain") or "default").strip() or "default"
        grouped[dom].append(row)
    written: list[str] = []
    for dom in sorted(grouped):
        written.extend(
            writer_fn(
                grouped[dom],
                data_dir / dom,
                prefix="train",
                fmt=fmt,
                num_shards=num_shards,
            )
        )
    return written
