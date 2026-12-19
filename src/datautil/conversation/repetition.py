"""Intra-conversation repetition, truncation, and tool-loop diagnostics for SFT."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import re
from typing import Any

from datautil.common.repetition_metrics import (
    TextRepetitionMetrics,
    measure_text_repetition,
)
from datautil.conversation.model import DatasetRecord

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
DEFAULT_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "<｜im▁start｜>",
    "<｜im▁end｜>",
    "<|im_start|>",
    "<|im_end|>",
)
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
    user_chars: int = 0
    thinking_to_answer_ratio: float | None = None
    thinking_dup_ngram_ratio: float = 0.0
    special_token_leaks: int = 0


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
    forbidden_tokens: tuple[str, ...] = DEFAULT_FORBIDDEN_TOKENS,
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
    visible_answer_chars = 0
    thinking_chars = 0
    user_chars = 0
    thinking_dup_ngram_ratio = 0.0
    special_token_leaks = 0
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
        if forbidden_tokens:
            for tok in forbidden_tokens:
                if tok and tok in message.content:
                    special_token_leaks += message.content.count(tok)
                if tok and message.reasoning_content and tok in message.reasoning_content:
                    special_token_leaks += message.reasoning_content.count(tok)
        role = message.role
        if role == "user":
            user_chars += len(message.content.strip())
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
            message.reasoning_content
            if message.reasoning_content
            else ("\n\n".join(blocks) if blocks else "")
        )
        if thinking_text:
            thinking_chars += len(thinking_text)
            if need_text_metrics:
                think_rep = measure_text_repetition(
                    thinking_text,
                    include_lines=include_lines,
                    include_counts=False,
                    include_ngrams=include_ngrams,
                    include_tail_ngrams=include_tail_ngrams,
                    include_top_ngram=False,
                    include_compression=include_compression,
                    include_trailing_loop=include_trailing_loop,
                    include_code_fence=include_code_fence,
                )
                if think_rep.duplicate_ngram_ratio > thinking_dup_ngram_ratio:
                    thinking_dup_ngram_ratio = think_rep.duplicate_ngram_ratio
                _update_worst(state, think_rep, "thinking")

        visible_text = _THINK_BLOCK.sub("", content).strip() if blocks else content.strip()
        visible_answer_chars += len(visible_text)
        if need_text_metrics:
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
        user_chars=user_chars,
        thinking_to_answer_ratio=(
            (thinking_chars / max(1, visible_answer_chars))
            if thinking_chars > 0
            else None
        ),
        thinking_dup_ngram_ratio=thinking_dup_ngram_ratio,
        special_token_leaks=special_token_leaks,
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
