"""Token log-probability extraction, sliding windows, score transforms, and Parquet export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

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


def load_score_transform(
    spec: str | Callable[[dict[str, Any]], float] | None,
    *,
    default_name: str,
) -> tuple[str | None, Callable[[dict[str, Any]], float] | None]:
    """Resolve ``score_transform`` into ``(builtin_name, custom_callable)``.

    Accepts a built-in preset name, a Python callable, a standalone plugin script
    path (``path/to/script.py`` or ``path/to/script.py:func``), or a dotted import
    path (``package.module:func``).
    """
    if spec is None:
        return default_name, None
    if callable(spec):
        return None, spec
    if not isinstance(spec, str) or not spec.strip():
        raise DataError("invalid_logp_config", "score_transform must be a preset name, script/module spec, or callable")
    raw = spec.strip()
    lower = raw.lower()
    if lower in VALID_SCORE_TRANSFORMS:
        return lower, None

    if ".py:" in raw or raw.endswith(".py"):
        if ".py:" in raw:
            file_part, _, attr = raw.rpartition(":")
        else:
            file_part, attr = raw, "score"
        script_path = Path(file_part.strip())
        if not script_path.is_file():
            raise DataError("invalid_logp_config", f"Score transform script not found: {script_path}")
        if not attr.strip():
            raise DataError("invalid_logp_config", f"Missing function name in score_transform {raw!r}")
        mod_id = "_datautil_score_plugin_" + hashlib.sha256(str(script_path.resolve()).encode("utf-8")).hexdigest()[:12]
        mod_spec = importlib.util.spec_from_file_location(mod_id, script_path)
        if mod_spec is None or mod_spec.loader is None:
            raise DataError("invalid_logp_config", f"Could not load score transform script: {script_path}")
        mod = importlib.util.module_from_spec(mod_spec)
        try:
            mod_spec.loader.exec_module(mod)
        except Exception as exc:
            raise DataError("invalid_logp_config", f"Error importing {script_path}: {exc}") from exc
        target: Any = mod
        for part in attr.strip().split("."):
            if not hasattr(target, part):
                raise DataError("invalid_logp_config", f"Attribute {attr!r} not found in {script_path}")
            target = getattr(target, part)
        if not callable(target):
            raise DataError("invalid_logp_config", f"{raw!r} is not callable")
        return None, target

    if ":" in raw:
        module_name, _, attr = raw.partition(":")
        if not module_name or not attr:
            raise DataError("invalid_logp_config", f"Invalid dotted score_transform {raw!r}; expected 'module:func'")
        try:
            mod = importlib.import_module(module_name)
        except ImportError as exc:
            raise DataError("invalid_logp_config", f"Could not import {module_name!r}: {exc}") from exc
        target = mod
        for part in attr.split("."):
            if not hasattr(target, part):
                raise DataError("invalid_logp_config", f"Attribute {attr!r} not found in {module_name!r}")
            target = getattr(target, part)
        if not callable(target):
            raise DataError("invalid_logp_config", f"{raw!r} is not callable")
        return None, target

    raise DataError(
        "invalid_logp_config",
        f"score_transform must be one of {sorted(VALID_SCORE_TRANSFORMS)}, a 'script.py[:func]' path, or 'module:func', got {raw!r}",
    )


def invoke_custom_transform(fn: Callable[[dict[str, Any]], float], metrics: dict[str, Any]) -> float:
    """Invoke a user-defined score transform callable and validate its [0.0, 1.0] output."""
    try:
        val = fn(metrics)
    except DataError:
        raise
    except Exception as exc:
        raise DataError("score_transform_error", f"Custom score_transform failed: {exc}") from exc
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise DataError("score_transform_error", f"Custom score_transform must return a finite float, got {val!r}")
    return round(max(0.0, min(1.0, float(val))), 4)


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


def load_logp_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load valid cached logp records keyed by cache_key."""
    if cache_path is None or not cache_path.exists():
        return {}
    loaded: dict[str, dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(item, dict)
                and isinstance(item.get("cache_key"), str)
                and isinstance(item.get("mean_nll"), (int, float))
                and not item.get("error")
            ):
                loaded[item["cache_key"]] = item
    return loaded


def build_score_metrics(
    *,
    record_id: str,
    mode: str,
    token_count: int,
    total_logp: float | None,
    total_nll: float | None,
    mean_nll: float,
    ppl: float,
    uncond_ppl: float | None,
    ifd: float | None,
    meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the metrics dictionary passed to custom score_transform plugins."""
    heur = float(meta.get("quality_score", 0.5)) if meta else 0.5
    return {
        "record_id": record_id,
        "mode": mode,
        "token_count": token_count,
        "total_logp": total_logp,
        "total_nll": total_nll,
        "mean_nll": mean_nll,
        "ppl": ppl,
        "uncond_ppl": uncond_ppl,
        "ifd": ifd,
        "heuristic_score": heur,
        "domain": str(meta.get("domain", "")) if meta else "",
        "lang": str(meta.get("lang", "")) if meta else "",
        "source": str(meta.get("source", "")) if meta else "",
        "meta": dict(meta) if meta else {},
    }

