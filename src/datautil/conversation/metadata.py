"""Sidecar feature extraction and Parquet metadata tables for SFT conversations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from datautil.conversation.model import DatasetRecord
from datautil.conversation.repetition import (
    DEFAULT_FORBIDDEN_TOKENS,
    ConversationRepetition,
    inspect_conversation_repetition,
)

METADATA_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source", pa.string()),
        ("domain", pa.string()),
        ("lang", pa.string()),
        ("has_thinking", pa.bool_()),
        ("has_tool_calls", pa.bool_()),
        ("message_count", pa.int32()),
        ("token_len", pa.int32()),
        ("user_chars", pa.int32()),
        ("assistant_chars", pa.int32()),
        ("thinking_chars", pa.int32()),
        ("think_ratio", pa.float32()),
        ("dup_ngram_ratio", pa.float32()),
        ("thinking_dup_ngram_ratio", pa.float32()),
        ("special_token_leaks", pa.int32()),
        ("malformed_thinking", pa.bool_()),
        ("has_trailing_loop", pa.bool_()),
        ("quality_score", pa.float32()),
    ]
)


def detect_language_heuristic(text: str) -> str:
    """Fast character-ratio language detector returning 'zh' or 'en'."""
    if not text:
        return "en"
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= max(4, len(text) // 10) else "en"


def estimate_token_length(
    record: DatasetRecord,
    token_counter: Callable[[str], int] | None = None,
) -> int:
    """Estimate or count total tokens across all conversation messages."""
    parts: list[str] = []
    for msg in record.conversation.messages:
        if msg.content:
            parts.append(msg.content)
        if msg.reasoning_content:
            parts.append(msg.reasoning_content)
        for call in msg.tool_calls:
            parts.append(call.name)
            parts.append(str(call.arguments))
    joined = "\n".join(parts)
    if token_counter is not None:
        return max(1, int(token_counter(joined)))
    cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
    other = len(joined) - cjk
    return max(1, int(cjk * 1.1 + other / 3.8))


def compute_quality_score(rep: ConversationRepetition, *, token_len: int) -> float:
    """Compute a deterministic [0.0, 1.0] heuristic quality score."""
    score = 1.0
    if rep.malformed_thinking:
        score -= 0.45
    if rep.has_trailing_loop:
        score -= 0.45
    if rep.has_unclosed_code_fence:
        score -= 0.15
    if rep.special_token_leaks > 0:
        score -= 0.35
    score -= min(0.30, rep.max_dup_ngram_ratio)
    score -= min(0.25, rep.thinking_dup_ngram_ratio)
    if rep.thinking_to_answer_ratio is not None and rep.thinking_to_answer_ratio > 10.0:
        score -= min(0.20, (rep.thinking_to_answer_ratio - 10.0) * 0.01)
    if rep.assistant_chars < 4:
        score -= 0.25
    if token_len < 16:
        score -= 0.10
    return round(max(0.0, min(1.0, score)), 4)


def extract_record_metadata(
    record: DatasetRecord,
    *,
    source: str = "",
    domain: str = "",
    lang: str = "auto",
    token_counter: Callable[[str], int] | None = None,
    forbidden_tokens: tuple[str, ...] = DEFAULT_FORBIDDEN_TOKENS,
    cached_rep: ConversationRepetition | None = None,
) -> dict[str, Any]:
    """Extract a structured sidecar metadata row for a single conversation."""
    rep = (
        cached_rep
        if cached_rep is not None
        else inspect_conversation_repetition(record, forbidden_tokens=forbidden_tokens)
    )
    has_tool_calls = any(bool(m.tool_calls) for m in record.conversation.messages)
    resolved_lang = lang
    if not resolved_lang or resolved_lang == "auto":
        sample_text = " ".join(m.content for m in record.conversation.messages[:4])
        resolved_lang = detect_language_heuristic(sample_text)
    tok_len = estimate_token_length(record, token_counter=token_counter)
    score = compute_quality_score(rep, token_len=tok_len)
    return {
        "record_id": record.record_id,
        "source": source,
        "domain": domain,
        "lang": resolved_lang,
        "has_thinking": rep.thinking_chars > 0,
        "has_tool_calls": has_tool_calls,
        "message_count": len(record.conversation.messages),
        "token_len": tok_len,
        "user_chars": rep.user_chars,
        "assistant_chars": rep.assistant_chars,
        "thinking_chars": rep.thinking_chars,
        "think_ratio": float(rep.thinking_to_answer_ratio)
        if rep.thinking_to_answer_ratio is not None
        else 0.0,
        "dup_ngram_ratio": float(rep.max_dup_ngram_ratio),
        "thinking_dup_ngram_ratio": float(rep.thinking_dup_ngram_ratio),
        "special_token_leaks": int(rep.special_token_leaks),
        "malformed_thinking": bool(rep.malformed_thinking),
        "has_trailing_loop": bool(rep.has_trailing_loop),
        "quality_score": float(score),
    }


def write_metadata_parquet(
    rows: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> int:
    """Write sidecar metadata rows to a Zstd-compressed Parquet file."""
    materialized = list(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if materialized:
        columns = {
            field.name: [row[field.name] for row in materialized]
            for field in METADATA_SCHEMA
        }
    else:
        columns = {field.name: [] for field in METADATA_SCHEMA}
    table = pa.table(columns, schema=METADATA_SCHEMA)
    pq.write_table(table, out, compression="zstd")
    return len(materialized)


def read_metadata_parquet(path: str | Path) -> list[dict[str, Any]]:
    """Read a sidecar metadata Parquet file as a list of row dictionaries."""
    table = pq.read_table(path)
    return table.to_pylist()


def merge_external_scores(
    rows: list[dict[str, Any]],
    scores_path: str | Path,
    *,
    id_column: str = "record_id",
    score_column: str = "quality_score",
) -> list[dict[str, Any]]:
    """Override quality_score values from an external Parquet score table."""
    ext_table = pq.read_table(scores_path, columns=[id_column, score_column])
    score_map = {
        str(rid): float(sc)
        for rid, sc in zip(
            ext_table[id_column].to_pylist(),
            ext_table[score_column].to_pylist(),
        )
        if rid is not None and sc is not None
    }
    updated: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if item["record_id"] in score_map:
            item["quality_score"] = score_map[item["record_id"]]
        updated.append(item)
    return updated
