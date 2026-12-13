"""Fast, language-agnostic intra-sample repetition and truncation checks.

Works on English, Chinese (CJK), mixed text, and code using only the Python
standard library so it can be shared by conversation and pretraining modules.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import zlib

# Word tokens (ASCII/Latin/digits) or single CJK/Kana/Hangul characters.
_UNIT_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
)
_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

_TAIL_WINDOW_CHARS = 2000
_TAIL_NGRAM_WINDOW_CHARS = 1000
_DEFAULT_MIN_COMPRESSION_BYTES = 200
_DEFAULT_MIN_NGRAM_UNITS = 40
_DEFAULT_MIN_LINES = 4
_DEFAULT_MIN_PARAGRAPHS = 3


@dataclass(frozen=True)
class TrailingLoop:
    detected: bool
    period: int = 0
    repeats: int = 0
    span_chars: int = 0
    excerpt: str = ""


@dataclass(frozen=True)
class TextRepetitionMetrics:
    char_count: int
    byte_count: int
    line_count: int
    paragraph_count: int
    unit_count: int
    ngram_size: int
    duplicate_line_ratio: float
    duplicate_line_char_ratio: float
    duplicate_paragraph_ratio: float
    duplicate_paragraph_char_ratio: float
    duplicate_ngram_ratio: float
    top_ngram_ratio: float
    tail_duplicate_ngram_ratio: float
    compression_ratio: float | None
    trailing_loop: TrailingLoop
    unclosed_code_fence: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "char_count": self.char_count,
            "line_count": self.line_count,
            "paragraph_count": self.paragraph_count,
            "duplicate_line_ratio": round(self.duplicate_line_ratio, 4),
            "duplicate_line_char_ratio": round(self.duplicate_line_char_ratio, 4),
            "duplicate_paragraph_ratio": round(self.duplicate_paragraph_ratio, 4),
            "duplicate_paragraph_char_ratio": round(
                self.duplicate_paragraph_char_ratio, 4
            ),
            "duplicate_ngram_ratio": round(self.duplicate_ngram_ratio, 4),
            "top_ngram_ratio": round(self.top_ngram_ratio, 4),
            "tail_duplicate_ngram_ratio": round(self.tail_duplicate_ngram_ratio, 4),
            "ngram_size": self.ngram_size,
            "compression_ratio": (
                round(self.compression_ratio, 4)
                if self.compression_ratio is not None
                else None
            ),
            "trailing_loop": self.trailing_loop.detected,
            "trailing_loop_period": self.trailing_loop.period,
            "trailing_loop_repeats": self.trailing_loop.repeats,
            "trailing_loop_span": self.trailing_loop.span_chars,
            "trailing_loop_excerpt": self.trailing_loop.excerpt,
            "unclosed_code_fence": self.unclosed_code_fence,
        }


def _excess_duplicate_ratios(items: list[str], min_items: int) -> tuple[float, float]:
    total = len(items)
    if total < min_items:
        return 0.0, 0.0
    counts = Counter(items)
    if len(counts) == total:
        return 0.0, 0.0
    dup_items = 0
    dup_chars = 0
    total_chars = 0
    for item, count in counts.items():
        length = len(item)
        total_chars += length * count
        if count > 1:
            excess = count - 1
            dup_items += excess
            dup_chars += length * excess
    item_ratio = dup_items / total
    char_ratio = dup_chars / total_chars if total_chars else 0.0
    return item_ratio, char_ratio


def _choose_ngram_size(units: list[str], override: int | None) -> int:
    if override is not None:
        return override
    if not units:
        return 5
    sample = units[:200]
    cjk_units = sum(1 for u in sample if len(u) == 1 and _CJK_RE.match(u))
    return 10 if (cjk_units / len(sample)) >= 0.3 else 5


def _ngram_ratios(
    units: list[str], ngram_size: int, min_units: int
) -> tuple[float, float]:
    n_units = len(units)
    if n_units < max(min_units, ngram_size + 1):
        return 0.0, 0.0
    total_ngrams = n_units - ngram_size + 1
    ngrams = zip(*(units[offset:] for offset in range(ngram_size)))
    counts = Counter(ngrams)
    if len(counts) == total_ngrams:
        return 0.0, 0.0
    dup_excess = 0
    max_count = 1
    for count in counts.values():
        if count > 1:
            dup_excess += count - 1
            if count > max_count:
                max_count = count
    dup_ratio = dup_excess / total_ngrams
    top_ratio = min(1.0, (max_count * ngram_size) / n_units) if max_count > 1 else 0.0
    return dup_ratio, top_ratio


def detect_trailing_loop(
    text: str,
    *,
    window_chars: int = _TAIL_WINDOW_CHARS,
    max_period: int = 512,
    min_repeats: int = 3,
    min_span_chars: int = 48,
) -> TrailingLoop:
    """Detect periodic repetition at the end of a string (tolerating mid-period cutoff)."""
    if len(text) < min_span_chars:
        return TrailingLoop(False)
    tail = " ".join(text[-window_chars:].split())
    m = len(tail)
    if m < min_span_chars:
        return TrailingLoop(False)

    anchor_len = 8
    anchor = tail[m - anchor_len :]
    search_end = m - 1
    best = TrailingLoop(False)

    while search_end >= anchor_len:
        pos = tail.rfind(anchor, 0, search_end)
        if pos == -1:
            break
        period = (m - anchor_len) - pos
        if period > max_period:
            break
        if period >= 1:
            # Extend periodic match backwards in period-sized blocks for C-speed comparison.
            idx = m - period
            while idx >= period and tail[idx - period : idx] == tail[idx : idx + period]:
                idx -= period
            # Fine-scan remaining < period characters.
            while idx > 0 and tail[idx - 1] == tail[idx - 1 + period]:
                idx -= 1
            span = m - idx
            repeats = span // period
            required_repeats = min_repeats if period >= 4 else max(min_repeats, 12)
            if repeats >= required_repeats and span >= min_span_chars:
                # Prefer the smallest period that covers the largest repeated span.
                if not best.detected or span > best.span_chars or (
                    span == best.span_chars and period < best.period
                ):
                    excerpt = tail[m - min(period, 120) :]
                    best = TrailingLoop(
                        detected=True,
                        period=period,
                        repeats=repeats,
                        span_chars=span,
                        excerpt=excerpt,
                    )
                # Once a clear full-window loop is found, no need to keep scanning.
                if span >= m - period:
                    break
        search_end = pos + anchor_len - 1

    return best


def has_unclosed_code_fence(text: str) -> bool:
    """Return True when a Markdown fenced code block (``` or ~~~) is opened without closing."""
    if "```" not in text and "~~~" not in text:
        return False
    open_char: str | None = None
    open_len = 0
    for line in text.splitlines():
        match = _FENCE_RE.match(line)
        if match is None:
            continue
        marker = match.group(1)
        ch = marker[0]
        length = len(marker)
        if open_char is None:
            open_char = ch
            open_len = length
        elif ch == open_char and length >= open_len and not line[match.end() :].strip():
            open_char = None
            open_len = 0
    return open_char is not None


def measure_text_repetition(
    text: str,
    *,
    ngram_size: int | None = None,
    min_compression_bytes: int = _DEFAULT_MIN_COMPRESSION_BYTES,
    min_ngram_units: int = _DEFAULT_MIN_NGRAM_UNITS,
) -> TextRepetitionMetrics:
    """Compute intra-sample repetition and structural truncation metrics for one text."""
    char_count = len(text)
    raw_bytes = text.encode("utf-8")
    byte_count = len(raw_bytes)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    dup_line_ratio, dup_line_char_ratio = _excess_duplicate_ratios(
        lines, _DEFAULT_MIN_LINES
    )

    paragraphs = [
        " ".join(part.split())
        for part in _PARAGRAPH_SPLIT_RE.split(text)
        if part.strip()
    ]
    dup_para_ratio, dup_para_char_ratio = _excess_duplicate_ratios(
        paragraphs, _DEFAULT_MIN_PARAGRAPHS
    )

    units = _UNIT_RE.findall(text.casefold())
    resolved_n = _choose_ngram_size(units, ngram_size)
    dup_ngram_ratio, top_ngram_ratio = _ngram_ratios(
        units, resolved_n, min_ngram_units
    )

    if char_count > _TAIL_NGRAM_WINDOW_CHARS:
        tail_units = _UNIT_RE.findall(text[-_TAIL_NGRAM_WINDOW_CHARS :].casefold())
        tail_n = _choose_ngram_size(tail_units, ngram_size)
        tail_dup_ngram_ratio, _ = _ngram_ratios(
            tail_units, tail_n, min(min_ngram_units, 30)
        )
    else:
        tail_dup_ngram_ratio = dup_ngram_ratio

    compression_ratio = (
        len(zlib.compress(raw_bytes, level=1)) / byte_count
        if byte_count >= min_compression_bytes
        else None
    )
    trailing = detect_trailing_loop(text)
    unclosed_fence = has_unclosed_code_fence(text)

    return TextRepetitionMetrics(
        char_count=char_count,
        byte_count=byte_count,
        line_count=len(lines),
        paragraph_count=len(paragraphs),
        unit_count=len(units),
        ngram_size=resolved_n,
        duplicate_line_ratio=dup_line_ratio,
        duplicate_line_char_ratio=dup_line_char_ratio,
        duplicate_paragraph_ratio=dup_para_ratio,
        duplicate_paragraph_char_ratio=dup_para_char_ratio,
        duplicate_ngram_ratio=dup_ngram_ratio,
        top_ngram_ratio=top_ngram_ratio,
        tail_duplicate_ngram_ratio=tail_dup_ngram_ratio,
        compression_ratio=compression_ratio,
        trailing_loop=trailing,
        unclosed_code_fence=unclosed_fence,
    )
