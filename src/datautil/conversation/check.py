"""Single-pass conversation dataset health check (validate + summary + repetition)."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import re
import tempfile
from typing import Any

from datautil.common.errors import DataError, Issue
from datautil.common.index import DiskIndex
from datautil.common.storage import storage_for, iter_raw, output_writer
from datautil.conversation.analysis import _ROLES, _histogram, analyze_record
from datautil.conversation.formats import ADAPTERS, detect_record, validate_record
from datautil.conversation.model import DatasetRecord
from datautil.conversation.repetition import (
    evaluate_repetition_reasons,
    inspect_conversation_repetition,
)

VALID_CHECK_SECTIONS = ("validate", "summary", "repetition")
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PREFIX_LEN = 24
_MAX_PREFIX_TRACKED = 50_000


def parse_check_sections(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return VALID_CHECK_SECTIONS
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not parts:
        raise DataError(
            "invalid_argument",
            "only must list one or more of: validate, summary, repetition",
        )
    unknown = [part for part in parts if part not in VALID_CHECK_SECTIONS]
    if unknown:
        raise DataError(
            "invalid_argument",
            f"Unknown check section(s): {', '.join(unknown)}; expected validate, summary, repetition",
        )
    selected = set(parts)
    return tuple(section for section in VALID_CHECK_SECTIONS if section in selected)


def check_dataset(
    input_path: str,
    *,
    source: str | None = None,
    target: str | None = None,
    sections: tuple[str, ...] = VALID_CHECK_SECTIONS,
    sample: int | None = None,
    max_errors: int = 1000,
    output_path: str | None = None,
    max_dup_line_ratio: float = 0.30,
    max_dup_paragraph_ratio: float = 0.30,
    max_dup_ngram_ratio: float = 0.25,
    max_tail_dup_ngram_ratio: float = 0.35,
    min_compression_ratio: float = 0.20,
    max_repeated_tool_calls: int = 2,
    sample_flagged_limit: int = 20,
) -> dict[str, Any]:
    """Run validation, summary statistics, and repetition diagnostics in a single pass."""
    if sample is not None and sample <= 0:
        raise DataError("invalid_argument", "sample must be positive")
    if max_errors < 0:
        raise DataError("invalid_argument", "max_errors must be non-negative")
    if source and source not in ADAPTERS:
        raise DataError("unknown_format", f"Unknown format {source!r}")
    if target and target not in ADAPTERS:
        raise DataError("unknown_format", f"Unknown format {target!r}")
    for name, val in (
        ("max_dup_line_ratio", max_dup_line_ratio),
        ("max_dup_paragraph_ratio", max_dup_paragraph_ratio),
        ("max_dup_ngram_ratio", max_dup_ngram_ratio),
        ("max_tail_dup_ngram_ratio", max_tail_dup_ngram_ratio),
    ):
        if not (0 <= val <= 1):
            raise DataError("invalid_argument", f"{name} must be in [0, 1]")
    if not (0 < min_compression_ratio <= 1):
        raise DataError("invalid_argument", "min_compression_ratio must be in (0, 1]")
    if max_repeated_tool_calls < 1:
        raise DataError("invalid_argument", "max_repeated_tool_calls must be positive")

    want_validate = "validate" in sections
    want_summary = "summary" in sections
    want_repetition = "repetition" in sections

    container = storage_for(
        input_path,
        "auto",
        getattr(ADAPTERS[source], "storage_hint", None) if source else None,
    )

    read_count = 0
    valid_count = 0
    issue_count = 0
    issues: list[dict[str, Any]] = []
    observed_format = source

    # Summary accumulators
    messages_total = 0
    content_chars_total = 0
    thinking_records = 0
    thinking_chars = 0
    tool_records = 0
    tool_calls = 0
    unanswered_calls = 0
    malformed = 0
    roles: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    message_lengths: Counter[int] = Counter()
    content_lengths: Counter[int] = Counter()
    thinking_lengths: Counter[int] = Counter()
    chain_histogram: Counter[int] = Counter()
    max_chain_histogram: Counter[int] = Counter()

    # Repetition accumulators
    flagged_count = 0
    reason_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()
    sample_flagged: list[dict[str, Any]] = []

    with (
        tempfile.TemporaryDirectory(prefix="datautil-check-") as directory,
        DiskIndex(directory) as index,
        (
            output_writer(output_path, "jsonl") if output_path else nullcontext(None)
        ) as writer,
    ):
        for location, raw in iter_raw(input_path, container, errors="yield"):
            if sample is not None and read_count >= sample:
                break
            read_count += 1
            try:
                if isinstance(raw, DataError):
                    raise raw
                selected = source or detect_record(raw)
                if isinstance(selected, list):
                    if len(selected) != 1:
                        raise DataError(
                            "ambiguous_format", f"Matches {selected}", location
                        )
                    selected = selected[0]
                record = ADAPTERS[selected].parse(raw, location)
                if record.source_format != selected:
                    record = DatasetRecord(
                        record.record_id,
                        record.conversation,
                        record.source_location,
                        record.metadata,
                        selected,
                    )
                validate_record(record)
                if not index.add_unique(record.record_id, location):
                    raise DataError(
                        "duplicate_record_id",
                        f"Duplicate record ID {record.record_id!r}; first seen at {index.first_location(record.record_id)}",
                        location,
                    )
                if target:
                    ADAPTERS[target].serialize(record)
            except DataError as exc:
                if want_validate:
                    issue_count += 1
                    if len(issues) < max_errors:
                        issues.append(
                            Issue(
                                exc.code, str(exc), exc.location or location
                            ).as_dict()
                        )
                    continue
                raise

            valid_count += 1
            observed_format = record.source_format

            if want_summary:
                row = analyze_record(record)
                messages_total += row["message_count"]
                content_chars_total += row["content_chars"]
                for r_key, r_cnt in row["role_counts"].items():
                    if r_cnt:
                        roles[r_key] += r_cnt
                message_lengths[row["message_count"]] += 1
                content_lengths[row["content_chars"]] += 1
                thinking_lengths[row["thinking_chars"]] += 1
                thinking_records += int(row["thinking_observed"])
                thinking_chars += row["thinking_chars"]
                tool_records += int(row["tool_call_count"] > 0)
                tool_calls += row["tool_call_count"]
                unanswered_calls += row["unanswered_tool_calls"]
                malformed += row["malformed_thinking_messages"]
                source_counts[row["thinking_source"]] += 1
                max_chain_histogram[row["max_tool_chain_length"]] += 1
                if row["tool_chain_lengths"]:
                    chain_histogram.update(row["tool_chain_lengths"])
                if writer is not None and not want_repetition:
                    writer.write(row)

            if want_repetition:
                for message in record.conversation.messages:
                    if message.role == "assistant" and message.content:
                        content = message.content
                        clean_visible = (
                            _THINK_BLOCK.sub("", content)
                            if "<think>" in content
                            else content
                        )
                        prefix = " ".join(clean_visible.split())[:_PREFIX_LEN]
                        if len(prefix) >= 12 and (
                            prefix in prefix_counts
                            or len(prefix_counts) < _MAX_PREFIX_TRACKED
                        ):
                            prefix_counts[prefix] += 1
                        break
                metrics = inspect_conversation_repetition(record)
                reasons = evaluate_repetition_reasons(
                    metrics,
                    max_dup_line_ratio=max_dup_line_ratio,
                    max_dup_paragraph_ratio=max_dup_paragraph_ratio,
                    max_dup_ngram_ratio=max_dup_ngram_ratio,
                    max_tail_dup_ngram_ratio=max_tail_dup_ngram_ratio,
                    min_compression_ratio=min_compression_ratio,
                    max_repeated_tool_calls=max_repeated_tool_calls,
                )
                if reasons:
                    flagged_count += 1
                    reason_counts.update(reasons)
                    detail: dict[str, Any] = {
                        "record_id": record.record_id,
                        "location": record.source_location,
                        "reasons": reasons,
                        "max_dup_line_ratio": round(metrics.max_dup_line_ratio, 4),
                        "max_dup_paragraph_ratio": round(
                            metrics.max_dup_paragraph_ratio, 4
                        ),
                        "max_dup_ngram_ratio": round(metrics.max_dup_ngram_ratio, 4),
                        "max_tail_dup_ngram_ratio": round(
                            metrics.max_tail_dup_ngram_ratio, 4
                        ),
                        "min_compression_ratio": (
                            round(metrics.min_compression_ratio, 4)
                            if metrics.min_compression_ratio is not None
                            else None
                        ),
                        "trailing_loop": metrics.has_trailing_loop,
                        "trailing_loop_source": metrics.trailing_loop_source,
                        "trailing_loop_repeats": metrics.trailing_loop_repeats,
                        "trailing_loop_excerpt": metrics.trailing_loop_excerpt,
                        "malformed_thinking": metrics.malformed_thinking,
                        "unclosed_code_fence": metrics.has_unclosed_code_fence,
                        "max_repeated_tool_calls": metrics.max_repeated_tool_calls,
                    }
                    if writer is not None:
                        writer.write(detail)
                    if len(sample_flagged) < sample_flagged_limit:
                        sample_flagged.append(detail)

    result: dict[str, Any] = {
        "source_format": observed_format,
        "sections": list(sections),
        "read_count": read_count,
        "valid_count": valid_count,
        "sampled": sample is not None,
    }
    if sample is not None:
        result["sample_limit"] = sample

    if want_validate:
        result["validation"] = {
            "read_count": read_count,
            "valid_count": valid_count,
            "issue_count": issue_count,
            "issues": issues,
            "issues_truncated": issue_count > len(issues),
        }

    if want_summary:
        adapter = ADAPTERS.get(observed_format) if observed_format else None
        source_labels: Counter[str] = Counter()
        for role, role_count in roles.items():
            if role_count:
                source_labels[adapter.display_label(role) if adapter else role] += (
                    role_count
                )
        message_distribution, message_method = _histogram(message_lengths)
        content_distribution, content_method = _histogram(
            content_lengths, separate_zero=True
        )
        thinking_distribution, thinking_method = _histogram(
            thinking_lengths, separate_zero=True
        )
        chain_distribution, chain_method = _histogram(
            max_chain_histogram, separate_zero=True
        )
        result["summary"] = {
            "source_format": observed_format,
            "source_label_heading": adapter.label_heading if adapter else "Message roles",
            "source_label_counts": dict(source_labels),
            "record_count": valid_count,
            "message_count_total": messages_total,
            "average_messages_per_record": (
                messages_total / valid_count if valid_count else 0
            ),
            "role_counts": {role: roles[role] for role in _ROLES},
            "content_chars_total": content_chars_total,
            "message_count_distribution": message_distribution,
            "content_chars_distribution": content_distribution,
            "thinking_chars_distribution": thinking_distribution,
            "tool_chain_bucket_distribution": chain_distribution,
            "histogram_binning": {
                "message_count": message_method,
                "content_chars": content_method,
                "thinking_chars": thinking_method,
                "tool_chain": chain_method,
                "max_bins": 12,
                "zero_bucket": "separate",
            },
            "thinking_observed_records": thinking_records,
            "thinking_chars_total": thinking_chars,
            "thinking_source_counts": dict(source_counts),
            "malformed_thinking_messages": malformed,
            "tool_records": tool_records,
            "tool_call_count": tool_calls,
            "unanswered_tool_calls": unanswered_calls,
            "tool_chain_length_distribution": {
                str(key): value for key, value in sorted(chain_histogram.items())
            },
            "max_tool_chain_length_distribution": {
                str(key): value for key, value in sorted(max_chain_histogram.items())
            },
        }

    if want_repetition:
        top_prefixes = [
            {
                "prefix": prefix,
                "count": count,
                "share": round(count / valid_count, 4),
            }
            for prefix, count in prefix_counts.most_common(10)
            if count >= 2 and valid_count
        ]
        result["repetition"] = {
            "record_count": valid_count,
            "flagged_count": flagged_count,
            "flagged_rate": (
                round(flagged_count / valid_count, 4) if valid_count else 0.0
            ),
            "reason_counts": dict(reason_counts),
            "thresholds": {
                "max_dup_line_ratio": max_dup_line_ratio,
                "max_dup_paragraph_ratio": max_dup_paragraph_ratio,
                "max_dup_ngram_ratio": max_dup_ngram_ratio,
                "max_tail_dup_ngram_ratio": max_tail_dup_ngram_ratio,
                "min_compression_ratio": min_compression_ratio,
                "max_repeated_tool_calls": max_repeated_tool_calls,
            },
            "top_assistant_prefixes": top_prefixes,
            "sample_flagged": sample_flagged,
            "sample_flagged_truncated": flagged_count > len(sample_flagged),
        }

    return result
