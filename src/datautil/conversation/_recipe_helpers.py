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


def dedup_uses_quality_score(policy: dict[str, Any]) -> bool:
    """Return True if any enabled dedup stage resolves clusters using ``quality_score``."""
    return any(
        str(stage.get("resolver", "first")) in {"quality_score", "source_priority"}
        for stage in (policy.get("stages") or ())
    )


def run_scorer_stage(
    records: Sequence[DatasetRecord],
    metadata: list[dict[str, Any]],
    annotate_cfg: dict[str, Any],
    *,
    base_dir: Path,
    cache_dir: Path,
    use_resume: bool,
    show_progress: bool,
    resolve_path_fn: Callable[[Path, str], Path],
) -> dict[str, Any] | None:
    """Run external_parquet or plugin scorer over ``records`` and update ``metadata`` in place."""
    from datautil.common.plugins import resolve_plugin_factory, resolve_script_spec_path
    from datautil.conversation.metadata import merge_external_scores

    scorer_cfg = annotate_cfg.get("scorer") or {}
    scorer_backend = scorer_cfg.get("backend", "heuristic")
    if scorer_backend == "external_parquet" and scorer_cfg.get("external_path"):
        ext_p = resolve_path_fn(base_dir, str(scorer_cfg["external_path"]))
        merged = merge_external_scores(metadata, ext_p)
        metadata[:] = merged
        return None
    if scorer_backend in {"heuristic", "external_parquet", None, ""}:
        return None

    scorer_opts = dict(scorer_cfg.get("options") or {})
    backend_spec = resolve_script_spec_path(str(scorer_backend), base_dir)
    factory = resolve_plugin_factory("scorer", backend_spec)
    prep = getattr(factory, "prepare_recipe_options", None)
    if callable(prep):
        scorer_opts = prep(
            scorer_opts,
            base_dir=base_dir,
            cache_dir=cache_dir,
            resume=use_resume,
            progress=show_progress,
        )
    plugin = factory(**scorer_opts) if callable(factory) else factory
    scores = plugin.score_batch(records, metadata)
    if len(scores) != len(metadata):
        raise DataError(
            "invalid_plugin_output",
            f"Scorer plugin {scorer_backend!r} returned {len(scores)} scores for {len(metadata)} records",
        )
    for meta_row, sc in zip(metadata, scores):
        meta_row["quality_score"] = float(sc)
    plugin_stats = getattr(plugin, "last_stats", None)
    return dict(plugin_stats) if isinstance(plugin_stats, dict) and plugin_stats else None


def save_clean_stage_cache(
    records: Sequence[DatasetRecord],
    metadata: Sequence[dict[str, Any]],
    stats: dict[str, Any],
    *,
    records_path: Path,
    meta_path: Path,
    stats_path: Path,
) -> None:
    """Persist Stage 1 cleaned records, metadata, and counts for reuse across downstream tweaks."""
    from datautil.conversation.formats import ADAPTERS
    from datautil.conversation.metadata import write_metadata_parquet

    adapter = ADAPTERS["openai-messages"]
    write_metadata_parquet(metadata, meta_path)
    with records_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(adapter.serialize(rec), ensure_ascii=False) + "\n")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def load_clean_stage_cache(
    *,
    records_path: Path,
    meta_path: Path,
    stats_path: Path,
) -> tuple[list[DatasetRecord], list[dict[str, Any]], dict[str, Any]]:
    """Load persisted Stage 1 cleaned records, metadata, and stats."""
    from datautil.conversation.formats import ADAPTERS
    from datautil.conversation.metadata import read_metadata_parquet

    adapter = ADAPTERS["openai-messages"]
    recs: list[DatasetRecord] = []
    with records_path.open("r", encoding="utf-8", newline="\n") as fh:
        for lineno, line in enumerate(fh, start=1):
            if line.strip():
                recs.append(adapter.parse(json.loads(line), f"{records_path}:{lineno}"))
    meta = read_metadata_parquet(meta_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return recs, meta, stats


def load_selected_jsonl_rows(
    path: Path,
    selected_indices: Sequence[int],
    *,
    keep_fields: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Stream a cached pool JSONL file and deserialize only rows referenced by ``selected_indices``."""
    needed = set(selected_indices)
    if not needed:
        return []
    max_needed = max(needed)
    loaded: dict[int, dict[str, Any]] = {}
    idx = 0
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            if idx in needed:
                row = json.loads(line)
                if keep_fields:
                    row = {k: row[k] for k in keep_fields if k in row}
                loaded[idx] = row
                if len(loaded) == len(needed):
                    break
            idx += 1
            if idx > max_needed:
                break
    return [loaded[i] for i in selected_indices]


def normalize_parquet_row(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure homogeneous Arrow-safe column types across heterogeneous sources."""
    out: dict[str, Any] = {}
    for k, v in item.items():
        if k == "id" and v is not None:
            out[k] = str(v)
        elif k == "tools" and v is not None and not isinstance(v, str):
            out[k] = json.dumps(v, ensure_ascii=False)
        elif k == "messages" and isinstance(v, list):
            norm_msgs = []
            for m in v:
                if not isinstance(m, dict):
                    continue
                nm = {
                    "role": str(m.get("role", "")),
                    "content": str(m.get("content", "") or ""),
                    "reasoning_content": str(m["reasoning_content"]) if m.get("reasoning_content") else None,
                    "tool_calls": (
                        json.dumps(m["tool_calls"], ensure_ascii=False)
                        if m.get("tool_calls") and not isinstance(m["tool_calls"], str)
                        else (m.get("tool_calls") or None)
                    ),
                    "tool_call_id": str(m["tool_call_id"]) if m.get("tool_call_id") is not None else None,
                    "name": str(m["name"]) if m.get("name") is not None else None,
                }
                norm_msgs.append(nm)
            out[k] = norm_msgs
        else:
            out[k] = v
    return out


def write_sharded(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str,
    fmt: str,
    num_shards: int,
) -> list[str]:
    from datautil.common.storage import output_writer

    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".parquet" if fmt == "parquet" else ".jsonl"
    shards = max(1, min(num_shards, max(1, len(rows))))
    written_paths: list[str] = []
    for s in range(shards):
        chunk = rows[s::shards]
        fname = f"{prefix}-{s:05d}-of-{shards:05d}{ext}" if shards > 1 else f"{prefix}{ext}"
        fpath = out_dir / fname
        with output_writer(str(fpath)) as writer:
            for item in chunk:
                writer.write(normalize_parquet_row(item) if fmt == "parquet" else item)
        written_paths.append(str(fpath))
    return written_paths
