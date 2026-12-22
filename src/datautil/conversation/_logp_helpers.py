"""Token log-probability extraction, sliding windows, score transforms, and Parquet export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from datautil.common.errors import DataError

DEFAULT_SEQUENCE_FIELDS: tuple[str, ...] = (
    "system",
    "user",
    "assistant.thinking",
    "assistant.content",
    "assistant.tool_calls",
    "tool",
)
DEFAULT_PROMPT_FIELDS: tuple[str, ...] = ("system", "user", "tool")
DEFAULT_RESPONSE_FIELDS: tuple[str, ...] = (
    "assistant.thinking",
    "assistant.content",
    "assistant.tool_calls",
)

VALID_LOGP_MODES: frozenset[str] = frozenset({"sequence", "conditional", "ifd"})
VALID_SCORE_TRANSFORMS: frozenset[str] = frozenset({"low_ppl", "high_ppl", "band_ppl", "ifd"})

LOGP_DETAILS_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("quality_score", pa.float32()),
        ("token_count", pa.int32()),
        ("total_logp", pa.float32()),
        ("total_nll", pa.float32()),
        ("mean_nll", pa.float32()),
        ("ppl", pa.float32()),
        ("uncond_ppl", pa.float32()),
        ("ifd", pa.float32()),
        ("model", pa.string()),
        ("mode", pa.string()),
        ("cached", pa.bool_()),
        ("error", pa.string()),
    ]
)


@dataclass(frozen=True)
class LogpResult:
    """Structured token log-probability and perplexity metrics for one sample."""

    record_id: str
    quality_score: float
    token_count: int
    total_logp: float | None
    total_nll: float | None
    mean_nll: float | None
    ppl: float | None
    uncond_ppl: float | None = None
    ifd: float | None = None
    model: str = ""
    mode: str = "sequence"
    cached: bool = False
    error: str = ""


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_choice_logprobs(
    choice: Any, *, drop_trailing: int = 0
) -> tuple[list[float | None], list[int] | None]:
    """Extract (token_logprobs, text_offsets) from an OpenAI completion choice."""
    lp_obj = _attr(choice, "logprobs")
    if lp_obj is None:
        raise DataError("logp_response", "Completion choice missing logprobs field")
    raw_lps = _attr(lp_obj, "token_logprobs")
    if not isinstance(raw_lps, Sequence) or isinstance(raw_lps, (str, bytes)):
        raise DataError("logp_response", "Completion logprobs missing token_logprobs list")
    lps: list[float | None] = []
    for v in raw_lps:
        if v is None:
            lps.append(None)
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            lps.append(float(v))
        else:
            raise DataError("logp_response", f"Invalid token logprob value {v!r}")

    raw_offsets = _attr(lp_obj, "text_offset")
    offsets: list[int] | None = None
    if (
        isinstance(raw_offsets, Sequence)
        and not isinstance(raw_offsets, (str, bytes))
        and len(raw_offsets) == len(lps)
    ):
        offsets = [int(o) for o in raw_offsets]

    if drop_trailing > 0 and len(lps) > drop_trailing:
        lps = lps[:-drop_trailing]
        if offsets is not None:
            offsets = offsets[:-drop_trailing]
    return lps, offsets


def summarize_logprobs(
    token_logprobs: Sequence[float | None],
    text_offsets: Sequence[int] | None = None,
    *,
    start_char_offset: int = 0,
) -> tuple[float, int]:
    """Sum valid token log-probabilities at or after ``start_char_offset``."""
    total = 0.0
    count = 0
    if start_char_offset > 0 and text_offsets is not None and len(text_offsets) == len(token_logprobs):
        for lp, off in zip(token_logprobs, text_offsets):
            if lp is None or off < start_char_offset:
                continue
            total += lp
            count += 1
        return total, count

    for lp in token_logprobs:
        if lp is None:
            continue
        total += lp
        count += 1
    return total, count


def split_sliding_windows(
    text: str, window_chars: int, stride_chars: int
) -> list[tuple[str, int]]:
    """Split ``text`` into overlapping windows as ``(chunk_text, score_start_char)``.

    The first window scores from character 0; each subsequent window preserves
    context overlap while scoring only the newly advanced suffix.
    """
    if window_chars <= 0 or len(text) <= window_chars:
        return [(text, 0)]
    step = max(1, min(stride_chars, window_chars))
    windows: list[tuple[str, int]] = []
    start = 0
    prev_end = 0
    n = len(text)
    while start < n:
        end = min(n, start + window_chars)
        chunk = text[start:end]
        score_from = max(0, prev_end - start)
        windows.append((chunk, score_from))
        if end >= n:
            break
        prev_end = end
        start += step
    return windows


def compute_ppl(mean_nll: float) -> float:
    """Compute overflow-safe perplexity from mean negative log-likelihood."""
    return math.exp(min(max(mean_nll, 0.0), 80.0))


def transform_logp_score(
    *,
    mean_nll: float,
    ppl: float,
    ifd: float | None,
    score_transform: str,
    target_ppl: float = 10.0,
    max_ppl: float | None = None,
    max_ifd: float = 1.0,
) -> float:
    """Map NLL / PPL / IFD into a deterministic [0.0, 1.0] quality score."""
    if max_ppl is not None and ppl > max_ppl:
        return 0.0
    if score_transform == "low_ppl":
        score = 1.0 / (1.0 + max(0.0, mean_nll))
    elif score_transform == "high_ppl":
        nll = max(0.0, mean_nll)
        score = nll / (1.0 + nll)
    elif score_transform == "band_ppl":
        target_nll = math.log(max(1.01, target_ppl))
        diff = abs(max(0.0, mean_nll) - target_nll)
        score = math.exp(-(diff * diff) / max(0.5, target_nll))
    elif score_transform == "ifd":
        val = 0.0 if ifd is None or not math.isfinite(ifd) or ifd <= 0.0 else ifd
        if val <= max_ifd:
            score = val / max(1e-6, max_ifd)
        else:
            score = 0.0
    else:
        raise DataError("invalid_logp_config", f"Unsupported score_transform {score_transform!r}")
    return round(max(0.0, min(1.0, score)), 4)


def write_logp_details(results: Sequence[LogpResult], path: Path) -> None:
    """Export per-record logp/NLL/PPL/IFD metrics to Zstd Parquet or JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        columns = {
            "record_id": [r.record_id for r in results],
            "quality_score": [float(r.quality_score) for r in results],
            "token_count": [int(r.token_count) for r in results],
            "total_logp": [float(r.total_logp) if r.total_logp is not None else None for r in results],
            "total_nll": [float(r.total_nll) if r.total_nll is not None else None for r in results],
            "mean_nll": [float(r.mean_nll) if r.mean_nll is not None else None for r in results],
            "ppl": [float(r.ppl) if r.ppl is not None else None for r in results],
            "uncond_ppl": [float(r.uncond_ppl) if r.uncond_ppl is not None else None for r in results],
            "ifd": [float(r.ifd) if r.ifd is not None else None for r in results],
            "model": [r.model for r in results],
            "mode": [r.mode for r in results],
            "cached": [bool(r.cached) for r in results],
            "error": [r.error for r in results],
        }
        table = pa.table(columns, schema=LOGP_DETAILS_SCHEMA)
        pq.write_table(table, path, compression="zstd")
    else:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in results:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
