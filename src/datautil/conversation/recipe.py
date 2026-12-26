"""Declarative multi-source SFT recipe runner with stage caching and sharded export."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Iterable

import yaml

from datautil.common.errors import DataError
from concurrent.futures import ProcessPoolExecutor
from datautil.common.progress import ProgressBar
from datautil.common.storage import output_writer
from datautil.conversation.audit import (
    build_summary_stats,
    evaluate_contract,
    write_audit_artifacts,
)
from datautil.conversation.cleaning import (
    apply_rules,
    load_preset_rules,
    validate_rules,
)
from datautil.conversation.dedup_policy import (
    EmbeddingBackend,
    run_dedup_policy,
    validate_dedup_policy,
)
from datautil.conversation.formats import ADAPTERS
from datautil.conversation.length_clip import apply_length_clip
from datautil.conversation.metadata import (
    extract_record_metadata,
    read_metadata_parquet,
    write_metadata_parquet,
)
from datautil.conversation.mixer import mix_by_token_budget
from datautil.conversation.model import DatasetRecord
from datautil.conversation.reader import read_records
from datautil.conversation.repetition import DEFAULT_FORBIDDEN_TOKENS
from datautil.conversation._recipe_helpers import (
    decontam_shingle_indices,
    dedup_uses_quality_score,
    load_clean_stage_cache,
    load_selected_jsonl_rows,
    normalize_parquet_row as _normalize_parquet_row,
    run_scorer_stage,
    save_clean_stage_cache,
    stratified_train_val_split,
    write_grouped_by_domain,
    write_sharded as _write_sharded,
)
from datautil.conversation.text import normalize_text, project_record_text, resolve_fields


def _resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def _expand_source_paths(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(
            f
            for f in path.iterdir()
            if f.is_file() and f.suffix.lower() in {".jsonl", ".json", ".parquet"}
        )
        if not files:
            raise DataError("invalid_sft_recipe", f"No dataset shards found in {path}")
        return files
    if not path.exists():
        raise DataError("invalid_sft_recipe", f"Source path does not exist: {path}")
    return [path]


def _stage_fingerprint(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def load_sft_recipe(path: str | Path) -> dict[str, Any]:
    recipe_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError("invalid_sft_recipe", str(exc), str(recipe_path)) from exc
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise DataError("invalid_sft_recipe", "SFT recipe requires version: 1", str(recipe_path))
    if not isinstance(raw.get("sources"), list) or not raw["sources"]:
        raise DataError("invalid_sft_recipe", "SFT recipe requires nonempty sources list", str(recipe_path))
    if not isinstance(raw.get("output_dir"), str) or not raw["output_dir"]:
        raise DataError("invalid_sft_recipe", "SFT recipe requires output_dir", str(recipe_path))
    raw = dict(raw)
    raw["_base_dir"] = str(recipe_path.parent)
    raw["_recipe_path"] = str(recipe_path)
    return raw


def _build_domain_rules(clean_cfg: dict[str, Any], domain: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    preset = clean_cfg.get("preset")
    if preset:
        rules.extend(load_preset_rules(str(preset)))
    base_conds = dict(clean_cfg.get("rules") or {})
    overrides = (clean_cfg.get("domain_overrides") or {}).get(domain) or {}
    merged = {**base_conds, **overrides}
    if merged:
        rules.extend(
            validate_rules(
                {"version": 1, "rules": [{"op": "keep_if", "conditions": merged}]},
                f"clean:{domain}",
            )
        )
    return rules




def _decontam_indices(
    records: list[DatasetRecord],
    active_indices: list[int],
    decontam_cfg: dict[str, Any],
    base_dir: Path,
) -> set[int]:
    if not decontam_cfg or not decontam_cfg.get("enabled", True):
        return set()
    refs = decontam_cfg.get("references") or []
    if not refs:
        return set()
    ngram = int(decontam_cfg.get("ngram_size", 13))
    fields = resolve_fields(
        fields=decontam_cfg.get("fields"),
        scope=decontam_cfg.get("scope", "prompt_no_system")
        if decontam_cfg.get("fields") is None
        else None,
    )

    mode = str(decontam_cfg.get("mode", "ngram")).lower()
    if mode not in {"ngram", "shingle", "both"}:
        raise DataError("invalid_sft_recipe", f"Unsupported decontam mode {mode!r}; expected ngram, shingle, or both")

    hits: set[int] = set()
    if mode in {"shingle", "both"}:
        hits |= decontam_shingle_indices(
            records,
            active_indices,
            refs,
            base_dir,
            fields=fields,
            window_chars=int(decontam_cfg.get("window_chars", 48)),
            min_chars=int(decontam_cfg.get("min_chars", 24)),
        )
    if mode == "shingle":
        return hits

    ref_ngrams: set[str] = set()
    for ref in refs:
        rpath = _resolve_path(base_dir, str(ref))
        if not rpath.exists():
            raise DataError("invalid_sft_recipe", f"Decontam reference not found: {rpath}")
        for line in rpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    txt = (
                        obj.get("question")
                        or obj.get("prompt")
                        or obj.get("text")
                        or line
                    )
                else:
                    txt = line
            except json.JSONDecodeError:
                txt = line
            norm = normalize_text(str(txt))
            words = norm.split()
            if len(words) >= ngram:
                for i in range(len(words) - ngram + 1):
                    ref_ngrams.add(" ".join(words[i : i + ngram]))
            elif len(norm) >= 24:
                ref_ngrams.add(norm)

    if not ref_ngrams:
        return hits

    for idx in active_indices:
        if idx in hits:
            continue
        proj = project_record_text(records[idx], fields=fields)
        if not proj:
            continue
        norm = normalize_text(proj)
        words = norm.split()
        if len(words) >= ngram:
            for i in range(len(words) - ngram + 1):
                if " ".join(words[i : i + ngram]) in ref_ngrams:
                    hits.add(idx)
                    break
        elif norm in ref_ngrams:
            hits.add(idx)
    return hits


def _serialize_record(
    record: DatasetRecord,
    meta: dict[str, Any],
    keep_fields: list[str] | None,
) -> dict[str, Any]:
    adapter = ADAPTERS["openai-messages"]
    row = adapter.serialize(record)
    row["domain"] = meta.get("domain", "")
    row["lang"] = meta.get("lang", "")
    row["source"] = meta.get("source", "")
    row["has_thinking"] = bool(meta.get("has_thinking", False))
    if keep_fields:
        return {k: row[k] for k in keep_fields if k in row}
    return row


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


def run_sft_recipe(
    recipe_path: str | Path,
    *,
    resume: bool | None = None,
    embedding_backend: EmbeddingBackend | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Execute a multi-source SFT recipe end-to-end with stage caching and audit."""
    cfg = load_sft_recipe(recipe_path)
    base_dir = Path(cfg["_base_dir"])
    out_dir = _resolve_path(base_dir, cfg["output_dir"])
    cache_dir = out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    use_resume = cfg.get("resume", True) if resume is None else resume
    seed = int(cfg.get("seed", 42))
    run_name = str(cfg.get("run_name") or out_dir.name)

    tok_cfg = cfg.get("tokenizer") or {}
    forbidden = tuple(tok_cfg.get("forbidden_raw_tokens") or DEFAULT_FORBIDDEN_TOKENS)

    default_on_invalid = str(cfg.get("on_invalid", "raise"))
    if default_on_invalid not in {"raise", "drop"}:
        raise DataError("invalid_sft_recipe", f"Unsupported on_invalid {default_on_invalid!r}; expected 'raise' or 'drop'")
    clean_cfg = cfg.get("clean") or {}
    dedup_cfg = cfg.get("dedup") or {"resolver": "first", "stages": []}
    decontam_cfg = cfg.get("decontam") or {}
    annotate_cfg = cfg.get("annotate") or {}

    clean_fp = _stage_fingerprint(
        {
            "sources": cfg["sources"],
            "clean": clean_cfg,
            "forbidden": forbidden,
            "on_invalid": default_on_invalid,
        }
    )
    upstream_fp = _stage_fingerprint(
        {
            "clean_fp": clean_fp,
            "dedup": dedup_cfg,
            "decontam": decontam_cfg,
            "annotate": annotate_cfg,
        }
    )
    clean_records_path = cache_dir / f"clean_{clean_fp}.jsonl"
    clean_meta_path = cache_dir / f"clean_meta_{clean_fp}.parquet"
    clean_stats_path = cache_dir / f"clean_stats_{clean_fp}.json"
    cache_records_path = cache_dir / f"pool_{upstream_fp}.jsonl"
    cache_meta_path = cache_dir / f"meta_{upstream_fp}.parquet"
    cache_stats_path = cache_dir / f"stats_{upstream_fp}.json"

    cached_records: list[dict[str, Any]] | None = None
    if (
        use_resume
        and cache_records_path.exists()
        and cache_meta_path.exists()
        and cache_stats_path.exists()
    ):
        pool_meta = read_metadata_parquet(cache_meta_path)
        upstream_stats = json.loads(cache_stats_path.read_text(encoding="utf-8"))
        reused_cache = True
    else:
        reused_cache = False
        show_progress = bool(cfg.get("progress", True))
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
            total_raw = int(c_stats["total_raw"])
            clean_dropped = int(c_stats["clean_dropped"])
            invalid_counts = dict(c_stats.get("invalid_counts") or {})
        else:
            records = []
            metadata = []
            total_raw = 0
            clean_dropped = 0
            invalid_counts = {}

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
                    rules = _build_domain_rules(clean_cfg, domain)
                    src_paths = _expand_source_paths(_resolve_path(base_dir, str(src["path"])))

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

        # Apply zero-cost length clipping before dedup/decontam/scoring
        records, metadata, length_clip_dropped, length_clip_report = apply_length_clip(
            records, metadata, clean_cfg.get("length_clip")
        )

        policy = validate_dedup_policy(dedup_cfg, "dedup")
        if dedup_uses_quality_score(policy):
            # Dedup resolves clusters by score: still run free decontam first before calling expensive scorer
            with ProgressBar("2/5 decontam", total=len(records), enabled=show_progress) as dcpbar:
                decontam_hits_set = _decontam_indices(records, list(range(len(records))), decontam_cfg, base_dir)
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
                resolve_path_fn=_resolve_path,
            )

            with ProgressBar("3/5 dedup", total=len(records), enabled=show_progress) as dpbar:
                dedup_res = run_dedup_policy(
                    records,
                    metadata,
                    policy,
                    embedding_backend=embedding_backend,
                )
                dpbar.update(len(records), note=f"kept={dedup_res.total_kept:,}")
            pool_records = [records[i] for i in dedup_res.kept_indices]
            pool_meta = [metadata[i] for i in dedup_res.kept_indices]
        else:
            # Default: run free dedup + decontam BEFORE expensive LLM/logp scorer so dropped rows cost 0 API calls
            with ProgressBar("2/5 dedup", total=len(records), enabled=show_progress) as dpbar:
                dedup_res = run_dedup_policy(
                    records,
                    metadata,
                    policy,
                    embedding_backend=embedding_backend,
                )
                dpbar.update(len(records), note=f"kept={dedup_res.total_kept:,}")
            active = dedup_res.kept_indices

            with ProgressBar("3/5 decontam", total=len(active), enabled=show_progress) as dcpbar:
                decontam_hits_set = _decontam_indices(records, active, decontam_cfg, base_dir)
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
                resolve_path_fn=_resolve_path,
            )

        # Save sidecar metadata & upstream cache
        meta_out = (
            _resolve_path(base_dir, str(annotate_cfg["output"]))
            if annotate_cfg.get("output")
            else (out_dir / "metadata.parquet")
        )
        write_metadata_parquet(pool_meta, meta_out)
        write_metadata_parquet(pool_meta, cache_meta_path)

        cached_records = [
            _serialize_record(r, m, keep_fields=None)
            for r, m in zip(pool_records, pool_meta)
        ]
        with cache_records_path.open("w", encoding="utf-8") as fh:
            for row in cached_records:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        upstream_stats = {
            "total_raw": total_raw,
            "invalid_drops": sum(invalid_counts.values()),
            "invalid_drop_reasons": dict(sorted(invalid_counts.items())),
            "clean_dropped": clean_dropped,
            "length_clip_dropped": length_clip_dropped,
            "length_clip_report": length_clip_report,
            "dedup_drops": dedup_res.dropped_by_stage,
            "decontam_hits": len(decontam_hits_set),
            "pool_size": len(pool_meta),
        }
        if scorer_stats is not None:
            upstream_stats["scorer_stats"] = scorer_stats
        cache_stats_path.write_text(
            json.dumps(upstream_stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Stage 5: Token-budget mix (always fast — reads only pool_meta)
    mix_cfg = cfg.get("mix")
    if mix_cfg and mix_cfg.get("targets"):
        mix_res = mix_by_token_budget(
            pool_meta,
            total_tokens=int(mix_cfg["total_tokens"]),
            targets=mix_cfg["targets"],
            selection=str(mix_cfg.get("selection", "quality_top")),
            max_epoch=float(mix_cfg.get("max_epoch", 1.0)),
            backfill=bool(mix_cfg.get("backfill", False)),
            seed=seed,
        )
        selected_indices = mix_res.selected_indices
        bucket_reports = [asdict(b) for b in mix_res.buckets]
    else:
        selected_indices = list(range(len(pool_meta)))
        bucket_reports = []

    export_cfg = cfg.get("export") or {}
    if export_cfg.get("shuffle", True):
        rng = random.Random(seed)
        rng.shuffle(selected_indices)

    selected_meta = [pool_meta[i] for i in selected_indices]
    keep_fields = export_cfg.get("keep_fields")
    if cached_records is None:
        export_rows = load_selected_jsonl_rows(
            cache_records_path, selected_indices, keep_fields=keep_fields
        )
    else:
        export_rows = [
            (
                {k: cached_records[i][k] for k in keep_fields if k in cached_records[i]}
                if keep_fields
                else cached_records[i]
            )
            for i in selected_indices
        ]

    val_ratio = float(export_cfg.get("val_ratio", 0.0))
    if val_ratio > 0 and len(export_rows) >= 2:
        if export_cfg.get("stratified_val", False):
            train_rows, val_rows = stratified_train_val_split(
                export_rows, selected_meta, val_ratio=val_ratio, seed=seed
            )
        else:
            val_n = max(1, int(round(len(export_rows) * val_ratio)))
            val_rows = export_rows[:val_n]
            train_rows = export_rows[val_n:]
    else:
        val_rows = []
        train_rows = export_rows

    exp_fmt = str(export_cfg.get("format", "parquet"))
    num_shards = int(export_cfg.get("num_shards", 1))
    data_dir = out_dir / "data"
    with ProgressBar("5/5 export", total=len(train_rows), enabled=bool(cfg.get("progress", True))) as epbar:
        if export_cfg.get("group_by_domain", False):
            train_files = write_grouped_by_domain(
                train_rows, data_dir, fmt=exp_fmt, num_shards=num_shards, writer_fn=_write_sharded
            )
        else:
            train_files = _write_sharded(
                train_rows, data_dir, prefix="train", fmt=exp_fmt, num_shards=num_shards
            )
        epbar.update(len(train_rows), note=f"shards={len(train_files)}")
    val_files = (
        _write_sharded(val_rows, data_dir, prefix="val", fmt=exp_fmt, num_shards=1)
        if val_rows
        else []
    )

    # Stage 6: Data contract & audit report
    contract_cfg = cfg.get("contract") or {}
    violations = evaluate_contract(
        selected_meta,
        bucket_reports=bucket_reports,
        decontam_hits=int(upstream_stats["decontam_hits"]),
        contract=contract_cfg,
    )
    manifest: dict[str, Any] = {
        "version": 1,
        "run_name": run_name,
        "reused_upstream_cache": reused_cache,
        "total_raw": upstream_stats["total_raw"],
        "invalid_drops": upstream_stats.get("invalid_drops", 0),
        "invalid_drop_reasons": upstream_stats.get("invalid_drop_reasons", {}),
        "clean_dropped": upstream_stats["clean_dropped"],
        "length_clip_dropped": upstream_stats.get("length_clip_dropped", 0),
        "length_clip_report": upstream_stats.get("length_clip_report", []),

        "dedup_drops": upstream_stats["dedup_drops"],
        "decontam_hits": upstream_stats["decontam_hits"],
        "summary": build_summary_stats(selected_meta),
        "buckets": bucket_reports,
        "train_files": train_files,
        "val_files": val_files,
        "violations": violations,
    }
    if upstream_stats.get("scorer_stats"):
        manifest["scorer_stats"] = upstream_stats["scorer_stats"]

    manifest_path = (
        _resolve_path(base_dir, str(contract_cfg["manifest"]))
        if contract_cfg.get("manifest")
        else (out_dir / "manifest.json")
    )
    report_path = (
        _resolve_path(base_dir, str(contract_cfg["audit_report"]))
        if contract_cfg.get("audit_report")
        else (out_dir / "audit_report.md")
    )
    write_audit_artifacts(manifest, manifest_path=manifest_path, report_path=report_path)

    if violations and contract_cfg.get("fail_on_violation", True):
        raise DataError(
            "contract_violation",
            "; ".join(violations),
            str(manifest_path),
        )

    manifest["manifest_path"] = str(manifest_path)
    manifest["audit_report_path"] = str(report_path)
    return manifest
