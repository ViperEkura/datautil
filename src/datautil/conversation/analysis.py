"""Observable thinking and tool-trajectory measurements for conversations."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from datautil.conversation.model import DatasetRecord

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ROLES = ("system", "developer", "user", "assistant", "tool")


def _quantile(items: list[tuple[int, int]], proportion: float) -> float:
    total = sum(count for _, count in items)
    position = proportion * (total - 1)

    def at(rank: int) -> int:
        seen = 0
        for value, count in items:
            seen += count
            if rank < seen:
                return value
        raise ValueError("rank exceeds histogram")

    lower = math.floor(position)
    fraction = position - lower
    return at(lower) * (1 - fraction) + at(math.ceil(position)) * fraction


def _histogram(
    values: Counter[int], *, separate_zero: bool = False, max_bins: int = 12
) -> tuple[dict[str, int], str]:
    """Use Freedman-Diaconis widths, Sturges for zero IQR, and a display cap."""
    result = {"0": values[0]} if separate_zero and values[0] else {}
    items = sorted(
        (value, count)
        for value, count in values.items()
        if count and (value != 0 or not separate_zero)
    )
    if not items:
        return result, "empty"
    minimum, maximum = items[0][0], items[-1][0]
    if minimum == maximum:
        result[str(minimum)] = sum(count for _, count in items)
        return result, "single-value"
    total = sum(count for _, count in items)
    span = maximum - minimum + 1
    iqr = _quantile(items, 0.75) - _quantile(items, 0.25)
    if iqr > 0:
        width = max(1, math.ceil(2 * iqr / total ** (1 / 3)))
        method = "freedman-diaconis"
    else:
        width = max(1, math.ceil(span / (math.ceil(math.log2(total)) + 1)))
        method = "sturges-fallback"
    width = max(width, math.ceil(span / max_bins))
    bins: Counter[tuple[int, int]] = Counter()
    for value, count in items:
        lower = minimum + (value - minimum) // width * width
        upper = min(maximum, lower + width - 1)
        bins[(lower, upper)] += count
    for (lower, upper), count in sorted(bins.items()):
        result[str(lower) if lower == upper else f"{lower}-{upper}"] = count
    return result, method


def analyze_record(record: DatasetRecord) -> dict[str, Any]:
    thinking_chars = thinking_messages = malformed_thinking_messages = 0
    field_messages = tag_messages = duplicate_sources = 0
    call_ids: list[str] = []
    result_ids: set[str] | None = None
    chain_lengths: list[int] = []
    current_chain = max_parallel_calls = 0
    content_chars = user_chars = assistant_chars = 0
    role_counts = {
        "system": 0,
        "developer": 0,
        "user": 0,
        "assistant": 0,
        "tool": 0,
    }
    messages = record.conversation.messages

    for message in messages:
        role = message.role
        if role in role_counts:
            role_counts[role] += 1
        content = message.content
        c_len = len(content)
        content_chars += c_len
        if role == "user":
            user_chars += c_len
            if current_chain:
                chain_lengths.append(current_chain)
                current_chain = 0
            continue
        if role == "assistant":
            assistant_chars += c_len
            if "<think>" in content or "</think>" in content:
                blocks = _THINK_BLOCK.findall(content)
                if content.count("<think>") != len(blocks) or content.count(
                    "</think>"
                ) != len(blocks):
                    malformed_thinking_messages += 1
            else:
                blocks = ()
            if message.reasoning_content is not None and blocks:
                duplicate_sources += 1
            if message.reasoning_content:
                thinking_chars += len(message.reasoning_content)
                thinking_messages += 1
                field_messages += 1
            elif blocks:
                thinking_chars += sum(len(block) for block in blocks)
                thinking_messages += 1
                tag_messages += 1

            if message.tool_calls:
                current_chain += 1
                call_ids.extend(call.id for call in message.tool_calls)
                n_calls = len(message.tool_calls)
                if n_calls > max_parallel_calls:
                    max_parallel_calls = n_calls
                continue
        elif role == "tool" and message.tool_call_id:
            if result_ids is None:
                result_ids = set()
            result_ids.add(message.tool_call_id)
            continue
        if current_chain:
            chain_lengths.append(current_chain)
            current_chain = 0

    if current_chain:
        chain_lengths.append(current_chain)
    if field_messages and tag_messages:
        thinking_source = "field+tag"
    elif field_messages:
        thinking_source = "field"
    elif tag_messages:
        thinking_source = "tag"
    else:
        thinking_source = "none"
    if call_ids:
        unanswered = (
            len(call_ids)
            if result_ids is None
            else sum(call_id not in result_ids for call_id in call_ids)
        )
        max_chain = max(chain_lengths, default=0)
        tool_rounds = sum(chain_lengths)
    else:
        unanswered = 0
        max_chain = 0
        tool_rounds = 0
    return {
        "record_id": record.record_id,
        "message_count": len(messages),
        "role_counts": role_counts,
        "content_chars": content_chars,
        "user_chars": user_chars,
        "assistant_chars": assistant_chars,
        "thinking_observed": bool(thinking_messages),
        "thinking_chars": thinking_chars,
        "thinking_messages": thinking_messages,
        "thinking_source": thinking_source,
        "malformed_thinking_messages": malformed_thinking_messages,
        "duplicate_thinking_sources": duplicate_sources,
        "tool_call_count": len(call_ids),
        "tool_rounds": tool_rounds,
        "tool_chain_lengths": chain_lengths,
        "max_tool_chain_length": max_chain,
        "max_parallel_calls": max_parallel_calls,
        "unanswered_tool_calls": unanswered,
    }
