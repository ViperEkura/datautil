"""``label`` command: external classification or label statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.common.errors import DataError, Issue
from datautil.common.index import DiskIndex
from datautil.common.storage import iter_raw, output_writer
from datautil.conversation.classification import OpenAICompatibleClassifier, load_labels
from datautil.conversation.reader import read_records, replayable_input, source_format


def _run_classify(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.sample is not None and args.sample <= 0:
        raise DataError("invalid_argument", "sample must be positive")
    workers = getattr(args, "workers", 1)
    max_retries = getattr(args, "max_retries", 0)
    resume = getattr(args, "resume", False)
    if workers < 1:
        raise DataError("invalid_argument", "workers must be positive")
    if max_retries < 0:
        raise DataError("invalid_argument", "max_retries must be non-negative")
    model = args.model or os.environ.get("DATAUTIL_MODEL")
    if not model:
        raise DataError("missing_model", "Set --model or DATAUTIL_MODEL")
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise DataError("missing_api_key", f"Set {args.api_key_env}")
    base_url = args.base_url or os.environ.get(
        "DATAUTIL_API_BASE_URL", "https://api.openai.com/v1"
    )
    labels = load_labels(args.labels, args.scheme)
    shared_cache = os.environ.get("DATAUTIL_CACHE_DIR", "").strip()
    cache_path = (Path(shared_cache).expanduser().resolve() / "classify_cache.jsonl") if shared_cache else None
    classifier = OpenAICompatibleClassifier(
        base_url, model, api_key, max_retries=max_retries, cache_path=cache_path
    )
    prompt = classifier.build_prompt(labels, args.scheme)
    labels_hash = hashlib.sha256(
        json.dumps(labels, sort_keys=True).encode()
    ).hexdigest()
    label_field = "domain" if args.scheme == "subject" else "usage_topic"
    counts: Counter[str] = Counter()
    issues: list[dict[str, Any]] = []
    issue_count = 0
    sampled_count = 0

    existing_labels: dict[str, str] = {}
    output_path = Path(args.output)
    if resume and args.output != "-" and output_path.exists():
        for location, row in iter_raw(args.output, "jsonl"):
            if isinstance(row, dict) and isinstance(row.get("record_id"), str):
                existing = row.get(label_field)
                if isinstance(existing, str):
                    existing_labels[row["record_id"]] = existing

    def classify_one(record: Any) -> tuple[Any, str | None, DataError | None]:
        try:
            label = classifier.classify(record, labels, args.scheme, prompt=prompt)
            return record, label, None
        except DataError as exc:
            return record, None, exc

    with (
        classifier,
        replayable_input(args.input) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-classify-") as directory,
        ExitStack() as stack,
    ):
        index = DiskIndex(directory)
        stack.callback(index.close)
        if args.sample is None:
            chosen_indexes = None
            records = read_records(
                replay,
                args.source_format,
                id_index=index,
                location_alias=args.input,
            )
        else:
            source = source_format(replay, args.source_format)
            total = sum(
                1
                for _ in read_records(
                    replay, source, id_index=index, location_alias=args.input
                )
            )
            chosen_indexes = set(
                random.Random(args.seed).sample(range(total), min(args.sample, total))
            )
            records = read_records(
                replay,
                source,
                check_duplicate_ids=False,
                location_alias=args.input,
            )

        if resume and args.output != "-":
            output_path.parent.mkdir(parents=True, exist_ok=True)
            append_stream = stack.enter_context(
                output_path.open("a", encoding="utf-8", newline="\n")
            )

            def write_row(payload: dict[str, Any]) -> None:
                append_stream.write(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                append_stream.flush()
        else:
            writer = stack.enter_context(output_writer(args.output, "jsonl"))
            write_row = writer.write

        def record_outcome(
            record: Any, label: str | None, error: DataError | None
        ) -> None:
            nonlocal issue_count
            if error is not None:
                issue_count += 1
                if len(issues) < 1000:
                    issues.append(
                        Issue(
                            error.code,
                            str(error),
                            error.location,
                            record.record_id,
                        ).as_dict()
                    )
                return
            write_row(
                {
                    "record_id": record.record_id,
                    label_field: label,
                    "model": model,
                    "labels_sha256": labels_hash,
                }
            )
            counts[label] += 1

        if workers == 1:
            for position, record in enumerate(records):
                if chosen_indexes is not None and position not in chosen_indexes:
                    continue
                sampled_count += 1
                if record.record_id in existing_labels:
                    counts[existing_labels[record.record_id]] += 1
                    continue
                _, label, error = classify_one(record)
                record_outcome(record, label, error)
        else:
            batch_limit = max(workers * 4, 32)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending: list[Any] = []
                for position, record in enumerate(records):
                    if chosen_indexes is not None and position not in chosen_indexes:
                        continue
                    sampled_count += 1
                    if record.record_id in existing_labels:
                        counts[existing_labels[record.record_id]] += 1
                        continue
                    pending.append(record)
                    if len(pending) >= batch_limit:
                        for item, label, error in pool.map(classify_one, pending):
                            record_outcome(item, label, error)
                        pending.clear()
                if pending:
                    for item, label, error in pool.map(classify_one, pending):
                        record_outcome(item, label, error)

    distribution_key = "domains" if args.scheme == "subject" else "usage_topics"
    summary = {
        "sampled_count": sampled_count,
        "classified_count": sum(counts.values()),
        distribution_key: dict(counts),
        "issue_count": issue_count,
        "issues": issues,
        "issues_truncated": issue_count > len(issues),
        "output": args.output,
    }
    return summary, (1 if issue_count else 0)


def _run_stats(args: argparse.Namespace) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    total = 0
    selected = args.by
    for location, value in iter_raw(args.input):
        if not isinstance(value, dict):
            raise DataError("invalid_labels", "Expected a label object", location)
        if selected is None:
            available = [
                key
                for key in ("domain", "usage_topic")
                if isinstance(value.get(key), str)
            ]
            if len(available) != 1:
                raise DataError(
                    "invalid_labels",
                    "Cannot infer label field; pass --by",
                    location,
                )
            selected = available[0]
        if not isinstance(value.get(selected), str):
            raise DataError("invalid_labels", f"Expected {selected} label", location)
        counts[value[selected]] += 1
        total += 1
    if selected is None:
        raise DataError(
            "invalid_labels",
            "Cannot infer label field from an empty file; pass --by",
        )
    return {
        "by": selected,
        "count": total,
        selected + "s": dict(counts),
        "shares": {key: value / total for key, value in counts.items()} if total else {},
    }


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    if args.mode == "stats":
        summary = _run_stats(args)
        emit_report(args, outcome, summary, to_stdout=True, mode="stats")
        return 0
    summary, exit_code = _run_classify(args)
    emit_report(args, outcome, summary, mode="classify")
    return exit_code
