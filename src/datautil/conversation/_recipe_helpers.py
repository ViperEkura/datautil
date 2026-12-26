"""Helper utilities for SFT recipe decontamination, stratified splits, and domain export."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from typing import Any, Callable, Sequence

from datautil.common.errors import DataError
from datautil.common.progress import ProgressBar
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


def _clean_and_annotate_chunk(
    args: tuple[
        list[DatasetRecord],
        list[dict[str, Any]],
        str,
        str,
        str,
        float,
        tuple[str, ...],
    ]
) -> tuple[list[DatasetRecord], list[dict[str, Any]], int]:
    from datautil.conversation.cleaning import apply_rules
    from datautil.conversation.metadata import extract_record_metadata

    chunk, rules, sname, domain, lang, priority, forbidden = args
    kept_recs: list[DatasetRecord] = []
    kept_meta: list[dict[str, Any]] = []
    dropped = 0
    for rec in chunk:
        if rules:
            cleaned, _ = apply_rules(rec, rules)
            if cleaned is None:
                dropped += 1
                continue
            rec = cleaned
        meta = extract_record_metadata(
            rec,
            source=sname,
            domain=domain,
            lang=lang,
            forbidden_tokens=forbidden,
        )
        meta["priority"] = priority
        kept_recs.append(rec)
        kept_meta.append(meta)
    return kept_recs, kept_meta, dropped


def run_clean_stage(
    cfg: dict[str, Any],
    *,
    clean_cfg: dict[str, Any],
    base_dir: Path,
    default_on_invalid: str,
    forbidden: tuple[str, ...],
    use_resume: bool,
    show_progress: bool,
    token_counter: Callable[[str], int] | None,
    clean_records_path: Path,
    clean_meta_path: Path,
    clean_stats_path: Path,
    build_domain_rules_fn: Callable[[dict[str, Any], str], list[dict[str, Any]]],
    expand_source_paths_fn: Callable[[Path], list[Path]],
    resolve_path_fn: Callable[[Path, str], Path],
) -> tuple[list[DatasetRecord], list[dict[str, Any]], int, int, dict[str, int]]:
    """Stage 1: load cached clean output or ingest, clean, and annotate all recipe sources."""
    from datautil.conversation.cleaning import apply_rules
    from datautil.conversation.metadata import extract_record_metadata
    from datautil.conversation.reader import read_records

    if (
        use_resume
        and token_counter is None
        and clean_records_path.exists()
        and clean_meta_path.exists()
        and clean_stats_path.exists()
    ):
        records, metadata, c_stats = load_clean_stage_cache(
            records_path=clean_records_path,
            meta_path=clean_meta_path,
            stats_path=clean_stats_path,
        )
        return (
            records,
            metadata,
            int(c_stats["total_raw"]),
            int(c_stats["clean_dropped"]),
            dict(c_stats.get("invalid_counts") or {}),
        )

    records: list[DatasetRecord] = []
    metadata: list[dict[str, Any]] = []
    total_raw = 0
    clean_dropped = 0
    invalid_counts: dict[str, int] = {}

    workers = max(1, int(cfg.get("workers", 1)))
    num_sources = len(cfg["sources"])
    pool = (
        ProcessPoolExecutor(max_workers=workers)
        if (workers > 1 and token_counter is None)
        else None
    )
    try:
        for s_idx, src in enumerate(cfg["sources"], start=1):
            sname = str(src["name"])
            domain = str(src.get("domain", "general"))
            lang = str(src.get("lang", "auto"))
            priority = float(src.get("priority", 0.0))
            max_records = src.get("max_records")
            fmt_hint = src.get("format")
            if fmt_hint == "openai":
                fmt_hint = "openai-messages"
            rules = build_domain_rules_fn(clean_cfg, domain)
            src_paths = expand_source_paths_fn(resolve_path_fn(base_dir, str(src["path"])))

            with ProgressBar(
                f"1/5 clean {s_idx}/{num_sources} {sname}",
                enabled=show_progress,
            ) as pbar:
                raw_batch: list[DatasetRecord] = []
                pending_futures = []
                taken = 0
                chunk_size = 512

                def _flush_pending(drain_all: bool = False) -> None:
                    nonlocal clean_dropped
                    limit = 0 if drain_all else (workers * 2)
                    while len(pending_futures) > limit:
                        fut = pending_futures.pop(0)
                        k_recs, k_meta, drp = fut.result()
                        records.extend(k_recs)
                        metadata.extend(k_meta)
                        clean_dropped += drp
                        pbar.update(len(k_recs) + drp)

                src_on_invalid = str(src.get("on_invalid", default_on_invalid))
                for spath in src_paths:
                    for rec in read_records(
                        str(spath),
                        format_name=fmt_hint,
                        on_invalid=src_on_invalid,
                        invalid_counts=invalid_counts,
                    ):
                        if max_records is not None and taken >= int(max_records):
                            break
                        total_raw += 1
                        taken += 1
                        if pool is not None:
                            raw_batch.append(rec)
                            if len(raw_batch) >= chunk_size:
                                pending_futures.append(
                                    pool.submit(
                                        _clean_and_annotate_chunk,
                                        (raw_batch, rules, sname, domain, lang, priority, forbidden),
                                    )
                                )
                                raw_batch = []
                                _flush_pending(drain_all=False)
                        else:
                            if rules:
                                cleaned, _ = apply_rules(rec, rules)
                                if cleaned is None:
                                    clean_dropped += 1
                                    pbar.update(1)
                                    continue
                                rec = cleaned
                            meta = extract_record_metadata(
                                rec,
                                source=sname,
                                domain=domain,
                                lang=lang,
                                token_counter=token_counter,
                                forbidden_tokens=forbidden,
                            )
                            meta["priority"] = priority
                            records.append(rec)
                            metadata.append(meta)
                            pbar.update(1)
                if pool is not None:
                    if raw_batch:
                        pending_futures.append(
                            pool.submit(
                                _clean_and_annotate_chunk,
                                (raw_batch, rules, sname, domain, lang, priority, forbidden),
                            )
                        )
                        raw_batch = []
                    _flush_pending(drain_all=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if use_resume and token_counter is None:
        save_clean_stage_cache(
            records,
            metadata,
            {
                "total_raw": total_raw,
                "clean_dropped": clean_dropped,
                "invalid_counts": invalid_counts,
            },
            records_path=clean_records_path,
            meta_path=clean_meta_path,
            stats_path=clean_stats_path,
        )
    return records, metadata, total_raw, clean_dropped, invalid_counts


def run_pool_stage(
    records: list[DatasetRecord],
    metadata: list[dict[str, Any]],
    *,
    clean_cfg: dict[str, Any],
    dedup_cfg: dict[str, Any],
    decontam_cfg: dict[str, Any],
    annotate_cfg: dict[str, Any],
    base_dir: Path,
    cache_dir: Path,
    use_resume: bool,
    show_progress: bool,
    embedding_backend: Any,
    decontam_fn: Callable[[list[DatasetRecord], list[int], dict[str, Any], Path], set[int]],
    resolve_path_fn: Callable[[Path, str], Path],
) -> tuple[list[DatasetRecord], list[dict[str, Any]], dict[str, Any]]:
    """Stage 2-4: apply length clip, dedup, decontamination, and optional scoring in cost-optimal order."""
    from datautil.conversation.dedup_policy import run_dedup_policy, validate_dedup_policy
    from datautil.conversation.length_clip import apply_length_clip

    records, metadata, length_clip_dropped, length_clip_report = apply_length_clip(
        records, metadata, clean_cfg.get("length_clip")
    )
    policy = validate_dedup_policy(dedup_cfg, "dedup")
    if dedup_uses_quality_score(policy):
        with ProgressBar("2/5 decontam", total=len(records), enabled=show_progress) as dcpbar:
            decontam_hits_set = decontam_fn(records, list(range(len(records))), decontam_cfg, base_dir)
            dcpbar.update(len(records), note=f"hits={len(decontam_hits_set):,}")
        if decontam_hits_set:
            records = [r for i, r in enumerate(records) if i not in decontam_hits_set]
            metadata = [m for i, m in enumerate(metadata) if i not in decontam_hits_set]

        scorer_stats = run_scorer_stage(
            records,
            metadata,
            annotate_cfg,
            base_dir=base_dir,
            cache_dir=cache_dir,
            use_resume=use_resume,
            show_progress=show_progress,
            resolve_path_fn=resolve_path_fn,
        )

        with ProgressBar("3/5 dedup", total=len(records), enabled=show_progress) as dpbar:
            dedup_res = run_dedup_policy(
                records, metadata, policy, embedding_backend=embedding_backend
            )
            dpbar.update(len(records), note=f"kept={dedup_res.total_kept:,}")
        pool_records = [records[i] for i in dedup_res.kept_indices]
        pool_meta = [metadata[i] for i in dedup_res.kept_indices]
    else:
        with ProgressBar("2/5 dedup", total=len(records), enabled=show_progress) as dpbar:
            dedup_res = run_dedup_policy(
                records, metadata, policy, embedding_backend=embedding_backend
            )
            dpbar.update(len(records), note=f"kept={dedup_res.total_kept:,}")
        active = dedup_res.kept_indices

        with ProgressBar("3/5 decontam", total=len(active), enabled=show_progress) as dcpbar:
            decontam_hits_set = decontam_fn(records, active, decontam_cfg, base_dir)
            dcpbar.update(len(active), note=f"hits={len(decontam_hits_set):,}")
        if decontam_hits_set:
            active = [i for i in active if i not in decontam_hits_set]

        pool_records = [records[i] for i in active]
        pool_meta = [metadata[i] for i in active]

        scorer_stats = run_scorer_stage(
            pool_records,
            pool_meta,
            annotate_cfg,
            base_dir=base_dir,
            cache_dir=cache_dir,
            use_resume=use_resume,
            show_progress=show_progress,
            resolve_path_fn=resolve_path_fn,
        )

    stage_stats: dict[str, Any] = {
        "length_clip_dropped": length_clip_dropped,
        "length_clip_report": length_clip_report,
        "dedup_drops": dedup_res.dropped_by_stage,
        "decontam_hits": len(decontam_hits_set),
    }
    if scorer_stats is not None:
        stage_stats["scorer_stats"] = scorer_stats
    return pool_records, pool_meta, stage_stats

