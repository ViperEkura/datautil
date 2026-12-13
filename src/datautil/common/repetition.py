"""Fast, language-agnostic intra-sample repetition and truncation checks.

Works on English, Chinese (CJK), mixed text, and code using only the Python
standard library so it can be shared by conversation and pretraining modules.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import islice
import re
import zlib

# Word tokens (ASCII/Latin/digits) or single CJK/Kana/Hangul characters.
_UNIT_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
)
_ASCII_UNIT_RE = re.compile(r"[a-z0-9_]+")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
# Pure Markdown/LaTeX/code structural delimiter lines (e.g. "---", "$$", "```", "|---|---|", "}").
_STRUCTURAL_DELIM_RE = re.compile(
    r"^(?:[-=_*]{3,}|`{3,}|~{3,}|\$\$|\\\[|\\\]|\|(?:[\s:\-]+\|)+|[{}()\[\];,]+)$"
)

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


_NO_LOOP = TrailingLoop(False)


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
    if len(set(items)) == total:
        return 0.0, 0.0
    counts = Counter(items)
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


def _lines_and_paragraphs(text: str) -> tuple[list[str], list[str]]:
    """Extract non-empty content lines and whitespace-normalized paragraphs in one pass.

    Pure Markdown/LaTeX/code structural delimiter lines (such as ``---``, ``$$``,
    ````` ``` `````, or ``|---|---|``) are excluded so structured formatting does not
    inflate duplicate line/paragraph ratios.
    """
    if "\n" not in text:
        stripped = text.strip()
        if not stripped or _STRUCTURAL_DELIM_RE.match(stripped):
            return [], []
        return [stripped], [stripped]
    lines: list[str] = []
    para_groups: list[list[str]] = []
    cur: list[str] = []
    append_line = lines.append
    append_cur = cur.append
    delim_match = _STRUCTURAL_DELIM_RE.match
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped:
            if not delim_match(stripped):
                append_line(stripped)
                append_cur(stripped)
            elif cur:
                para_groups.append(cur)
                cur = []
                append_cur = cur.append
        elif cur:
            para_groups.append(cur)
            cur = []
            append_cur = cur.append
    if cur:
        para_groups.append(cur)
    if len(para_groups) < _DEFAULT_MIN_PARAGRAPHS:
        paragraphs = [" ".join(group) for group in para_groups]
    else:
        paragraphs = [" ".join(" ".join(group).split()) for group in para_groups]
    return lines, paragraphs


def _choose_ngram_size(
    units: list[str], override: int | None, *, is_ascii: bool = False
) -> int:
    if override is not None:
        return override
    if is_ascii or not units:
        return 5
    # Every token produced by _UNIT_RE is either ASCII [A-Za-z0-9_]+ or a single CJK char.
    sample = units[:200]
    n_sample = len(sample)
    cjk_units = n_sample - sum(map(str.isascii, sample))
    return 10 if (cjk_units * 10 >= n_sample * 3) else 5


def _ngram_stream(units: list[str], ngram_size: int):
    if ngram_size == 5:
        return zip(units, units[1:], units[2:], units[3:], units[4:])
    if ngram_size == 10:
        return zip(
            units,
            units[1:],
            units[2:],
            units[3:],
            units[4:],
            units[5:],
            units[6:],
            units[7:],
            units[8:],
            units[9:],
        )
    return zip(*(islice(units, offset, None) for offset in range(ngram_size)))


def _ngram_ratios(
    units: list[str],
    ngram_size: int,
    min_units: int,
    *,
    need_top: bool = True,
) -> tuple[float, float]:
    n_units = len(units)
    if n_units < max(min_units, ngram_size + 1):
        return 0.0, 0.0
    total_ngrams = n_units - ngram_size + 1

    # Pure single-character units (common for CJK) map bijectively to string slices,
    # avoiding tuple allocation per n-gram while producing identical counts.
    joined = "".join(units) if ngram_size > 5 else None
    if joined is not None and len(joined) == n_units:
        unique_count = len({joined[i : i + ngram_size] for i in range(total_ngrams)})
        if unique_count == total_ngrams:
            return 0.0, 0.0
        dup_ratio = (total_ngrams - unique_count) / total_ngrams
        if not need_top:
            return dup_ratio, 0.0
        counts = Counter(joined[i : i + ngram_size] for i in range(total_ngrams))
        max_count = max(counts.values())
        top_ratio = min(1.0, (max_count * ngram_size) / n_units)
        return dup_ratio, top_ratio

    unique_count = len(set(_ngram_stream(units, ngram_size)))
    if unique_count == total_ngrams:
        return 0.0, 0.0
    dup_ratio = (total_ngrams - unique_count) / total_ngrams
    if not need_top:
        return dup_ratio, 0.0
    counts = Counter(_ngram_stream(units, ngram_size))
    max_count = max(counts.values())
    top_ratio = min(1.0, (max_count * ngram_size) / n_units)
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
        return _NO_LOOP
    tail = " ".join(text[-window_chars:].split())
    m = len(tail)
    if m < min_span_chars:
        return _NO_LOOP

    anchor_len = 8
    anchor = tail[m - anchor_len :]
    search_end = m - 1
    best = _NO_LOOP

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
    include_lines: bool = True,
    include_counts: bool = True,
    include_ngrams: bool = True,
    include_tail_ngrams: bool = True,
    include_top_ngram: bool = True,
    include_compression: bool = True,
    include_trailing_loop: bool = True,
    include_code_fence: bool = True,
) -> TextRepetitionMetrics:
    """Compute intra-sample repetition and structural truncation metrics for one text."""
    char_count = len(text)
    is_ascii = text.isascii()

    if include_lines and (include_counts or text.count("\n") >= _DEFAULT_MIN_LINES - 1):
        lines, paragraphs = _lines_and_paragraphs(text)
        line_count = len(lines)
        paragraph_count = len(paragraphs)
        dup_line_ratio, dup_line_char_ratio = _excess_duplicate_ratios(
            lines, _DEFAULT_MIN_LINES
        )
        dup_para_ratio, dup_para_char_ratio = _excess_duplicate_ratios(
            paragraphs, _DEFAULT_MIN_PARAGRAPHS
        )
    else:
        line_count = 0
        paragraph_count = 0
        dup_line_ratio = dup_line_char_ratio = 0.0
        dup_para_ratio = dup_para_char_ratio = 0.0

    unit_count = 0
    resolved_n = ngram_size if ngram_size is not None else 5
    dup_ngram_ratio = top_ngram_ratio = tail_dup_ngram_ratio = 0.0

    if include_ngrams or include_tail_ngrams:
        if include_ngrams or char_count <= _TAIL_NGRAM_WINDOW_CHARS:
            units = (
                _ASCII_UNIT_RE.findall(text.lower())
                if is_ascii
                else _UNIT_RE.findall(text.casefold())
            )
            unit_count = len(units)
            resolved_n = _choose_ngram_size(units, ngram_size, is_ascii=is_ascii)
            dup_ngram_ratio, top_ngram_ratio = _ngram_ratios(
                units, resolved_n, min_ngram_units, need_top=include_top_ngram
            )
        if include_tail_ngrams:
            if char_count > _TAIL_NGRAM_WINDOW_CHARS:
                tail_slice = text[-_TAIL_NGRAM_WINDOW_CHARS :]
                tail_ascii = is_ascii or tail_slice.isascii()
                tail_units = (
                    _ASCII_UNIT_RE.findall(tail_slice.lower())
                    if tail_ascii
                    else _UNIT_RE.findall(tail_slice.casefold())
                )
                tail_n = _choose_ngram_size(
                    tail_units, ngram_size, is_ascii=tail_ascii
                )
                tail_dup_ngram_ratio, _ = _ngram_ratios(
                    tail_units,
                    tail_n,
                    min(min_ngram_units, 30),
                    need_top=False,
                )
            else:
                tail_dup_ngram_ratio = dup_ngram_ratio

    if include_compression:
        # UTF-8 is at most 4 bytes/char (1 byte/char for ASCII), so skip encoding tiny strings.
        if is_ascii:
            byte_count = char_count
            if byte_count >= min_compression_bytes:
                compression_ratio = (
                    len(zlib.compress(text.encode("ascii"), level=1)) / byte_count
                )
            else:
                compression_ratio = None
        elif char_count * 4 < min_compression_bytes:
            byte_count = len(text.encode("utf-8"))
            compression_ratio = None
        else:
            raw_bytes = text.encode("utf-8")
            byte_count = len(raw_bytes)
            compression_ratio = (
                len(zlib.compress(raw_bytes, level=1)) / byte_count
                if byte_count >= min_compression_bytes
                else None
            )
    else:
        byte_count = char_count if is_ascii else 0
        compression_ratio = None

    trailing = detect_trailing_loop(text) if include_trailing_loop else _NO_LOOP
    unclosed_fence = has_unclosed_code_fence(text) if include_code_fence else False

    return TextRepetitionMetrics(
        char_count=char_count,
        byte_count=byte_count,
        line_count=line_count,
        paragraph_count=paragraph_count,
        unit_count=unit_count,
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
