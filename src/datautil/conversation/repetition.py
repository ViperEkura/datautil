"""Intra-conversation repetition, truncation, and tool-loop diagnostics for SFT."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import json
import re
import tempfile
from typing import Any

from datautil.common.index import DiskIndex
from datautil.common.io import output_writer
from datautil.common.repetition import (
    TextRepetitionMetrics,
    measure_text_repetition,
)
from datautil.conversation.model import DatasetRecord
from datautil.conversation.reader import read_records

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PREFIX_LEN = 24
_MAX_PREFIX_TRACKED = 50_000


@dataclass(frozen=True)
class ConversationRepetition:
    assistant_messages: int
    assistant_chars: int
    thinking_chars: int
    max_dup_line_ratio: float
    max_dup_line_char_ratio: float
    max_dup_paragraph_ratio: float
    max_dup_paragraph_char_ratio: float
    max_dup_ngram_ratio: float
    max_top_ngram_ratio: float
    max_tail_dup_ngram_ratio: float
    min_compression_ratio: float | None
    has_trailing_loop: bool
    trailing_loop_source: str | None
    trailing_loop_excerpt: str
    trailing_loop_repeats: int
    has_unclosed_code_fence: bool
    malformed_thinking: bool
    max_repeated_tool_calls: int
    worst_source: str | None


def _update_worst(
    current: dict[str, Any], metrics: TextRepetitionMetrics, source: str
) -> None:
    if metrics.duplicate_line_ratio > current["max_dup_line_ratio"]:
        current["max_dup_line_ratio"] = metrics.duplicate_line_ratio
        current["worst_source"] = source
    if metrics.duplicate_line_char_ratio > current["max_dup_line_char_ratio"]:
        current["max_dup_line_char_ratio"] = metrics.duplicate_line_char_ratio
    if metrics.duplicate_paragraph_ratio > current["max_dup_paragraph_ratio"]:
        current["max_dup_paragraph_ratio"] = metrics.duplicate_paragraph_ratio
    if metrics.duplicate_paragraph_char_ratio > current["max_dup_paragraph_char_ratio"]:
        current["max_dup_paragraph_char_ratio"] = metrics.duplicate_paragraph_char_ratio
    if metrics.duplicate_ngram_ratio > current["max_dup_ngram_ratio"]:
        current["max_dup_ngram_ratio"] = metrics.duplicate_ngram_ratio
        current["worst_source"] = source
    if metrics.top_ngram_ratio > current["max_top_ngram_ratio"]:
        current["max_top_ngram_ratio"] = metrics.top_ngram_ratio
    if metrics.tail_duplicate_ngram_ratio > current["max_tail_dup_ngram_ratio"]:
        current["max_tail_dup_ngram_ratio"] = metrics.tail_duplicate_ngram_ratio
    if metrics.compression_ratio is not None and (
        current["min_compression_ratio"] is None
        or metrics.compression_ratio < current["min_compression_ratio"]
    ):
        current["min_compression_ratio"] = metrics.compression_ratio
    if metrics.trailing_loop.detected and (
        not current["has_trailing_loop"]
        or metrics.trailing_loop.span_chars > current["trailing_loop_span"]
    ):
        current["has_trailing_loop"] = True
        current["trailing_loop_source"] = source
        current["trailing_loop_excerpt"] = metrics.trailing_loop.excerpt
        current["trailing_loop_repeats"] = metrics.trailing_loop.repeats
        current["trailing_loop_span"] = metrics.trailing_loop.span_chars
    if metrics.unclosed_code_fence:
        current["has_unclosed_code_fence"] = True


def inspect_conversation_repetition(
    record: DatasetRecord,
    *,
    include_lines: bool = True,
    include_ngrams: bool = True,
    include_tail_ngrams: bool = True,
    include_compression: bool = True,
    include_trailing_loop: bool = True,
    include_code_fence: bool = True,
) -> ConversationRepetition:
    """Measure intra-sample repetition across assistant content, thinking, and tool calls."""
    state: dict[str, Any] = {
        "max_dup_line_ratio": 0.0,
        "max_dup_line_char_ratio": 0.0,
        "max_dup_paragraph_ratio": 0.0,
        "max_dup_paragraph_char_ratio": 0.0,
        "max_dup_ngram_ratio": 0.0,
        "max_top_ngram_ratio": 0.0,
        "max_tail_dup_ngram_ratio": 0.0,
        "min_compression_ratio": None,
        "has_trailing_loop": False,
        "trailing_loop_source": None,
        "trailing_loop_excerpt": "",
        "trailing_loop_repeats": 0,
        "trailing_loop_span": 0,
        "has_unclosed_code_fence": False,
        "worst_source": None,
    }
    assistant_messages = 0
    assistant_chars = 0
    thinking_chars = 0
    malformed_thinking = False
    max_repeated_tool_calls = 0
    last_tool_sig: tuple[str, str] | None = None
    consecutive_tool_repeats = 0
    need_text_metrics = (
        include_lines
        or include_ngrams
        or include_tail_ngrams
        or include_compression
        or include_trailing_loop
        or include_code_fence
    )

    for message in record.conversation.messages:
        role = message.role
        if role == "user":
            last_tool_sig = None
            consecutive_tool_repeats = 0
            continue
        if role != "assistant":
            continue

        assistant_messages += 1
        content = message.content
        assistant_chars += len(content)

        if "<think>" in content or "</think>" in content:
            blocks = _THINK_BLOCK.findall(content)
            if content.count("<think>") != len(blocks) or content.count(
                "</think>"
            ) != len(blocks):
                malformed_thinking = True
        else:
            blocks = ()

        thinking_text = (
            message.thinking
            if message.thinking
            else ("\n\n".join(blocks) if blocks else "")
        )
        if thinking_text:
            thinking_chars += len(thinking_text)
            if need_text_metrics:
                _update_worst(
                    state,
                    measure_text_repetition(
                        thinking_text,
                        include_lines=include_lines,
                        include_counts=False,
                        include_ngrams=include_ngrams,
                        include_tail_ngrams=include_tail_ngrams,
                        include_top_ngram=False,
                        include_compression=include_compression,
                        include_trailing_loop=include_trailing_loop,
                        include_code_fence=include_code_fence,
                    ),
                    "thinking",
                )

        if need_text_metrics:
            visible_text = (
                _THINK_BLOCK.sub("", content).strip() if blocks else content
            )
            if visible_text:
                _update_worst(
                    state,
                    measure_text_repetition(
                        visible_text,
                        include_lines=include_lines,
                        include_counts=False,
                        include_ngrams=include_ngrams,
                        include_tail_ngrams=include_tail_ngrams,
                        include_top_ngram=False,
                        include_compression=include_compression,
                        include_trailing_loop=include_trailing_loop,
                        include_code_fence=include_code_fence,
                    ),
                    "content",
                )

        if message.tool_calls:
            for call in message.tool_calls:
                arguments = call.arguments
                if not isinstance(arguments, str):
                    arguments = json.dumps(
                        arguments, ensure_ascii=False, sort_keys=True
                    )
                sig = (call.name, arguments)
                if sig == last_tool_sig:
                    consecutive_tool_repeats += 1
                else:
                    last_tool_sig = sig
                    consecutive_tool_repeats = 1
                if consecutive_tool_repeats > max_repeated_tool_calls:
                    max_repeated_tool_calls = consecutive_tool_repeats
        else:
            last_tool_sig = None
            consecutive_tool_repeats = 0

    return ConversationRepetition(
        assistant_messages=assistant_messages,
        assistant_chars=assistant_chars,
        thinking_chars=thinking_chars,
        max_dup_line_ratio=state["max_dup_line_ratio"],
        max_dup_line_char_ratio=state["max_dup_line_char_ratio"],
        max_dup_paragraph_ratio=state["max_dup_paragraph_ratio"],
        max_dup_paragraph_char_ratio=state["max_dup_paragraph_char_ratio"],
        max_dup_ngram_ratio=state["max_dup_ngram_ratio"],
        max_top_ngram_ratio=state["max_top_ngram_ratio"],
        max_tail_dup_ngram_ratio=state["max_tail_dup_ngram_ratio"],
        min_compression_ratio=state["min_compression_ratio"],
        has_trailing_loop=state["has_trailing_loop"],
        trailing_loop_source=state["trailing_loop_source"],
        trailing_loop_excerpt=state["trailing_loop_excerpt"],
        trailing_loop_repeats=state["trailing_loop_repeats"],
        has_unclosed_code_fence=state["has_unclosed_code_fence"],
        malformed_thinking=malformed_thinking,
        max_repeated_tool_calls=max_repeated_tool_calls,
        worst_source=state["worst_source"],
    )


def evaluate_repetition_reasons(
    metrics: ConversationRepetition,
    *,
    max_dup_line_ratio: float = 0.30,
    max_dup_paragraph_ratio: float = 0.30,
    max_dup_ngram_ratio: float = 0.25,
    max_tail_dup_ngram_ratio: float = 0.35,
    min_compression_ratio: float = 0.20,
    max_repeated_tool_calls: int = 2,
    check_trailing_loop: bool = True,
    check_malformed_thinking: bool = True,
    check_unclosed_code_fence: bool = True,
) -> list[str]:
    reasons: list[str] = []
    if check_trailing_loop and metrics.has_trailing_loop:
        reasons.append("trailing_loop")
    if metrics.max_dup_line_ratio > max_dup_line_ratio:
        reasons.append("duplicate_line_ratio")
    if metrics.max_dup_paragraph_ratio > max_dup_paragraph_ratio:
        reasons.append("duplicate_paragraph_ratio")
    if metrics.max_dup_ngram_ratio > max_dup_ngram_ratio:
        reasons.append("duplicate_ngram_ratio")
    if metrics.max_tail_dup_ngram_ratio > max_tail_dup_ngram_ratio:
        reasons.append("tail_duplicate_ngram_ratio")
    if (
        metrics.min_compression_ratio is not None
        and metrics.min_compression_ratio < min_compression_ratio
    ):
        reasons.append("low_compression_ratio")
    if check_malformed_thinking and metrics.malformed_thinking:
        reasons.append("malformed_thinking")
    if check_unclosed_code_fence and metrics.has_unclosed_code_fence:
        reasons.append("unclosed_code_fence")
    if metrics.max_repeated_tool_calls > max_repeated_tool_calls:
        reasons.append("repeated_tool_calls")
    return reasons


def analyze_dataset_repetition(
    input_path: str,
    output_path: str | None = None,
    source_format: str | None = None,
    *,
    max_dup_line_ratio: float = 0.30,
    max_dup_paragraph_ratio: float = 0.30,
    max_dup_ngram_ratio: float = 0.25,
    max_tail_dup_ngram_ratio: float = 0.35,
    min_compression_ratio: float = 0.20,
    max_repeated_tool_calls: int = 2,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Stream conversations and report intra-sample repetition, truncation, and template concentration."""
    record_count = 0
    flagged_count = 0
    reason_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()
    sample_flagged: list[dict[str, Any]] = []

    with (
        tempfile.TemporaryDirectory(prefix="datautil-repetition-") as directory,
        DiskIndex(directory) as index,
        (
            output_writer(output_path, "jsonl") if output_path else nullcontext(None)
        ) as writer,
    ):
        for record in read_records(input_path, source_format, id_index=index):
            record_count += 1
            for message in record.conversation.messages:
                if message.role == "assistant" and message.content:
                    clean_visible = _THINK_BLOCK.sub("", message.content)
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
            if not reasons:
                continue

            flagged_count += 1
            reason_counts.update(reasons)
            detail: dict[str, Any] = {
                "record_id": record.record_id,
                "location": record.source_location,
                "reasons": reasons,
                "max_dup_line_ratio": round(metrics.max_dup_line_ratio, 4),
                "max_dup_paragraph_ratio": round(metrics.max_dup_paragraph_ratio, 4),
                "max_dup_ngram_ratio": round(metrics.max_dup_ngram_ratio, 4),
                "max_tail_dup_ngram_ratio": round(metrics.max_tail_dup_ngram_ratio, 4),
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
            if len(sample_flagged) < sample_limit:
                sample_flagged.append(detail)

    top_prefixes = [
        {"prefix": prefix, "count": count, "share": round(count / record_count, 4)}
        for prefix, count in prefix_counts.most_common(10)
        if count >= 2 and record_count
    ]

    return {
        "record_count": record_count,
        "flagged_count": flagged_count,
        "flagged_rate": round(flagged_count / record_count, 4) if record_count else 0.0,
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
