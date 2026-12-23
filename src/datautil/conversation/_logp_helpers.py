"""Transport client, JSONL cache, logp math, and score_plugin helpers for OpenAILogpScorer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from openai import APIError, OpenAI
import pyarrow as pa
import pyarrow.parquet as pq

from datautil.common.errors import DataError
from datautil.common.plugins import register_plugin, resolve_plugin_factory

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
VALID_SCORE_PLUGINS: frozenset[str] = frozenset({"low_ppl", "high_ppl", "band_ppl", "ifd"})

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
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def resolve_openai_credentials(
    *,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    api_key_env: str | None,
    has_injected_client: bool,
) -> tuple[str, str, str | None]:
    """Resolve (model, base_url, api_key) with zero-boilerplate defaults for local servers."""
    resolved_model = model or os.environ.get("DATAUTIL_MODEL")
    if not resolved_model or not str(resolved_model).strip():
        raise DataError("missing_model", "Logp scorer requires options.model or DATAUTIL_MODEL")
    resolved_url = str(
        base_url
        or os.environ.get("DATAUTIL_API_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    if has_injected_client:
        return str(resolved_model).strip(), resolved_url, None
    if api_key is not None and str(api_key).strip():
        resolved_key = str(api_key).strip()
    elif api_key_env:
        resolved_key = os.environ.get(str(api_key_env), "")
        if not resolved_key:
            raise DataError("missing_api_key", f"Environment variable {api_key_env} is not set")
    else:
        resolved_key = os.environ.get("DATAUTIL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    return str(resolved_model).strip(), resolved_url, resolved_key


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
    """Split ``text`` into overlapping windows as ``(chunk_text, score_start_char)``."""
    if window_chars <= 0 or len(text) <= window_chars:
        return [(text, 0)]
    step = max(1, min(stride_chars, window_chars))
    windows: list[tuple[str, int]] = []
    start = 0
    prev_end = 0
    n = len(text)
    while start < n:
        end = min(n, start + window_chars)
        windows.append((text[start:end], max(0, prev_end - start)))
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
    score_plugin: str,
    target_ppl: float = 10.0,
    max_ppl: float | None = None,
    max_ifd: float = 1.0,
) -> float:
    """Map NLL / PPL / IFD into a deterministic [0.0, 1.0] quality score."""
    if max_ppl is not None and ppl > max_ppl:
        return 0.0
    if score_plugin == "low_ppl":
        score = 1.0 / (1.0 + max(0.0, mean_nll))
    elif score_plugin == "high_ppl":
        nll = max(0.0, mean_nll)
        score = nll / (1.0 + nll)
    elif score_plugin == "band_ppl":
        target_nll = math.log(max(1.01, target_ppl))
        diff = abs(max(0.0, mean_nll) - target_nll)
        score = math.exp(-(diff * diff) / max(0.5, target_nll))
    elif score_plugin == "ifd":
        val = 0.0 if ifd is None or not math.isfinite(ifd) or ifd <= 0.0 else ifd
        score = (val / max(1e-6, max_ifd)) if val <= max_ifd else 0.0
    else:
        raise DataError("invalid_logp_config", f"Unsupported score_plugin {score_plugin!r}")
    return round(max(0.0, min(1.0, score)), 4)


def load_score_plugin(
    spec: str | Callable[[dict[str, Any]], float] | None,
    *,
    default_name: str,
) -> tuple[str | None, Callable[[dict[str, Any]], float] | None]:
    """Resolve ``score_plugin`` via the unified ``datautil.common.plugins`` loader."""
    if spec is None:
        return default_name, None
    if callable(spec):
        return None, spec
    if not isinstance(spec, str) or not spec.strip():
        raise DataError("invalid_logp_config", "score_plugin must be a preset name, script/module spec, or callable")
    raw = spec.strip()
    lower = raw.lower()
    if lower in VALID_SCORE_PLUGINS:
        return lower, None
    try:
        target = resolve_plugin_factory("score_plugin", raw, default_script_attr="score")
    except DataError as exc:
        raise DataError("invalid_logp_config", str(exc), exc.location) from exc
    if not callable(target):
        raise DataError("invalid_logp_config", f"score_plugin {raw!r} is not callable")
    return None, target


def invoke_score_plugin(fn: Callable[[dict[str, Any]], float], metrics: dict[str, Any]) -> float:
    """Invoke a user-defined score_plugin callable and validate its [0.0, 1.0] output."""
    try:
        val = fn(metrics)
    except DataError:
        raise
    except Exception as exc:
        raise DataError("score_plugin_error", f"Custom score_plugin failed: {exc}") from exc
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise DataError("score_plugin_error", f"Custom score_plugin must return a finite float, got {val!r}")
    return round(max(0.0, min(1.0, float(val))), 4)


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
    """Assemble the metrics dictionary passed to custom score_plugin functions."""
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
        pq.write_table(pa.table(columns, schema=LOGP_DETAILS_SCHEMA), path, compression="zstd")
    else:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in results:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


class JsonlScoreCache:
    """Thread-safe, append-only JSONL disk cache for raw logp metrics."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._fh: Any = None
        self._lock = threading.Lock()
        self.entries: dict[str, dict[str, Any]] = {}

    def load(self) -> dict[str, dict[str, Any]]:
        if self.path is None or not self.path.exists():
            self.entries = {}
            return self.entries
        loaded: dict[str, dict[str, Any]] = {}
        with self.path.open("r", encoding="utf-8", newline="\n") as fh:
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
        self.entries = loaded
        return loaded

    def open_append(self) -> None:
        if self.path is None or self._fh is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    def append(self, cache_key: str, res: LogpResult) -> None:
        if self._fh is None:
            return
        entry = {
            "cache_key": cache_key,
            "record_id": res.record_id,
            "token_count": res.token_count,
            "total_logp": res.total_logp,
            "total_nll": res.total_nll,
            "mean_nll": res.mean_nll,
            "ppl": res.ppl,
            "uncond_ppl": res.uncond_ppl,
            "ifd": res.ifd,
            "model": res.model,
            "mode": res.mode,
        }
        with self._lock:
            self._fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "JsonlScoreCache":
        self.load()
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        self.close()


class CompletionsLogpClient:
    """OpenAI-compatible ``/v1/completions`` transport with retries and max_tokens=0->1 fallback."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        max_tokens: int = 0,
        extra_body: dict[str, Any] | None = None,
        batch_size: int = 8,
        window_chars: int | None = None,
        stride_chars: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        injected_client: Any | None = None,
        openai_cls: Any = OpenAI,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._api_key = api_key
        self._max_tokens = int(max_tokens)
        self._max_tokens_lock = threading.Lock()
        self.extra_body = dict(extra_body) if extra_body else None
        self.batch_size = int(batch_size)
        self.window_chars = window_chars
        self.stride_chars = stride_chars
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self._injected_client = injected_client
        self._openai_cls = openai_cls
        self._client: Any = None

    def __enter__(self) -> "CompletionsLogpClient":
        self._client = (
            self._injected_client
            if self._injected_client is not None
            else self._openai_cls(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
        )
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        if self._injected_client is None and self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None

    def fetch_batch(
        self, prompts: list[str], location: str = ""
    ) -> list[tuple[list[float | None], list[int] | None]]:
        """Fetch echo token logprobs for one or more prompts."""
        attempt = 0
        while True:
            with self._max_tokens_lock:
                cur_max_tokens = self._max_tokens
            body: dict[str, Any] = {
                "model": self.model,
                "prompt": prompts if len(prompts) > 1 else prompts[0],
                "max_tokens": cur_max_tokens,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 1,
            }
            if self.extra_body:
                body["extra_body"] = self.extra_body
            try:
                response = self._client.completions.create(**body)
                choices = response.choices
                if len(choices) != len(prompts):
                    raise DataError(
                        "logp_response",
                        f"Expected {len(prompts)} choices, got {len(choices)}",
                        location,
                    )
                ordered = sorted(choices, key=lambda c: int(_attr(c, "index", 0)))
                return [extract_choice_logprobs(ch, drop_trailing=cur_max_tokens) for ch in ordered]
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                if cur_max_tokens == 0 and status in {400, 422}:
                    with self._max_tokens_lock:
                        self._max_tokens = 1
                    continue
                retriable = status is None or status in {408, 409, 429} or status >= 500
                if attempt < self.max_retries and retriable:
                    attempt += 1
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise DataError("logp_api_error", str(exc), location) from exc
            except DataError:
                raise
            except (IndexError, TypeError, AttributeError) as exc:
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise DataError("logp_response", f"Malformed completions response: {exc}", location) from exc

    def score_sequence(
        self, text: str, *, start_char_offset: int = 0, location: str = ""
    ) -> tuple[float, int]:
        """Score a single sequence with optional sliding windows or prefix subtraction fallback."""
        if not text:
            return 0.0, 0
        if self.window_chars is not None and len(text) > self.window_chars:
            step = max(1, min(self.stride_chars or self.window_chars, self.window_chars))
            windows = split_sliding_windows(text, self.window_chars, step)
            chunks = [w[0] for w in windows]
            parsed: list[tuple[list[float | None], list[int] | None]] = []
            for i in range(0, len(chunks), self.batch_size):
                parsed.extend(self.fetch_batch(chunks[i : i + self.batch_size], location))
            total_lp, total_tok, abs_pos = 0.0, 0, 0
            for (chunk, win_start), (lps, offs) in zip(windows, parsed):
                eff_start = max(win_start, start_char_offset - abs_pos)
                if eff_start < len(chunk):
                    lp_sum, tok_n = summarize_logprobs(lps, offs, start_char_offset=eff_start)
                    total_lp += lp_sum
                    total_tok += tok_n
                abs_pos += step
            return total_lp, total_tok

        lps, offs = self.fetch_batch([text], location)[0]
        if start_char_offset > 0 and offs is None:
            pref_lps, _ = self.fetch_batch([text[:start_char_offset]], location)[0]
            full_lp, full_tok = summarize_logprobs(lps)
            pref_lp, pref_tok = summarize_logprobs(pref_lps)
            return full_lp - pref_lp, max(0, full_tok - pref_tok)
        return summarize_logprobs(lps, offs, start_char_offset=start_char_offset)


# Register built-in score plugins in the unified registry for discoverability.
for _builtin_name in sorted(VALID_SCORE_PLUGINS):
    register_plugin(
        "score_plugin",
        _builtin_name,
        lambda m, _n=_builtin_name: transform_logp_score(
            mean_nll=float(m["mean_nll"]),
            ppl=float(m["ppl"]),
            ifd=m.get("ifd"),
            score_plugin=_n,
        ),
    )
