"""OpenAI-compatible ``/v1/completions`` log-probability, PPL, and IFD scorer plugin."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from openai import APIError, OpenAI

from datautil.common.errors import DataError
from datautil.common.plugins import register_plugin
from datautil.common.progress import ProgressBar
from datautil.conversation._logp_helpers import (
    DEFAULT_PROMPT_FIELDS,
    DEFAULT_RESPONSE_FIELDS,
    DEFAULT_SEQUENCE_FIELDS,
    LOGP_DETAILS_SCHEMA,
    VALID_LOGP_MODES,
    VALID_SCORE_TRANSFORMS,
    LogpResult,
    compute_ppl,
    extract_choice_logprobs,
    split_sliding_windows,
    summarize_logprobs,
    transform_logp_score,
    write_logp_details,
)
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import project_record_text, resolve_fields

__all__ = [
    "DEFAULT_PROMPT_FIELDS",
    "DEFAULT_RESPONSE_FIELDS",
    "DEFAULT_SEQUENCE_FIELDS",
    "LOGP_DETAILS_SCHEMA",
    "LogpResult",
    "OpenAILogpScorer",
    "VALID_LOGP_MODES",
    "VALID_SCORE_TRANSFORMS",
    "compute_ppl",
    "extract_choice_logprobs",
    "split_sliding_windows",
    "summarize_logprobs",
    "transform_logp_score",
]


class OpenAILogpScorer:
    """Score texts or conversations via OpenAI-compatible ``/v1/completions`` (``echo=True, logprobs=1``).

    Supports three modes:
    - ``sequence``: full-text token logp, mean NLL, and perplexity.
    - ``conditional``: assistant response logp conditioned on prompt ``log P(A|Q)``.
    - ``ifd``: Instruction-Following Difficulty ``PPL(A|Q) / PPL(A)``.

    Registered as built-in ``scorer`` plugins ``openai-logp``, ``logp``, and ``openai-ppl``.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        mode: str = "sequence",
        score_transform: str | None = None,
        target_ppl: float = 10.0,
        max_ppl: float | None = None,
        max_ifd: float = 1.0,
        fields: Sequence[str] | None = None,
        scope: str | None = None,
        prompt_fields: Sequence[str] | None = None,
        response_fields: Sequence[str] | None = None,
        separator: str = "\n\n",
        max_input_chars: int = 16000,
        window_chars: int | None = None,
        stride_chars: int | None = None,
        max_tokens: int = 0,
        extra_body: dict[str, Any] | None = None,
        batch_size: int = 8,
        workers: int = 4,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        cache_path: str | None = None,
        details_path: str | None = None,
        on_error: str = "fallback",
        fallback_score: float | None = None,
        blend_heuristic_weight: float = 0.0,
        progress: bool = True,
        client: Any | None = None,
    ) -> None:
        resolved_model = model or os.environ.get("DATAUTIL_MODEL")
        if not resolved_model or not str(resolved_model).strip():
            raise DataError("missing_model", "Logp scorer requires options.model or DATAUTIL_MODEL")
        self.model = str(resolved_model).strip()
        self.base_url = str(
            base_url
            or os.environ.get("DATAUTIL_API_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        self.api_key_env = str(api_key_env) if api_key_env else None

        if client is None:
            if api_key is not None and str(api_key).strip():
                resolved_key = str(api_key).strip()
            elif self.api_key_env:
                resolved_key = os.environ.get(self.api_key_env, "")
                if not resolved_key:
                    raise DataError("missing_api_key", f"Environment variable {self.api_key_env} is not set")
            else:
                resolved_key = (
                    os.environ.get("DATAUTIL_API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                    or "EMPTY"
                )
            self._api_key: str | None = resolved_key
        else:
            self._api_key = None

        resolved_mode = str(mode).strip().lower()
        if resolved_mode not in VALID_LOGP_MODES:
            raise DataError(
                "invalid_logp_config",
                f"mode must be one of {sorted(VALID_LOGP_MODES)}, got {mode!r}",
            )
        resolved_transform = (
            str(score_transform).strip().lower()
            if score_transform is not None
            else ("ifd" if resolved_mode == "ifd" else "low_ppl")
        )
        if resolved_transform not in VALID_SCORE_TRANSFORMS:
            raise DataError(
                "invalid_logp_config",
                f"score_transform must be one of {sorted(VALID_SCORE_TRANSFORMS)}, got {score_transform!r}",
            )
        if batch_size < 1 or workers < 1 or max_retries < 0 or retry_backoff < 0:
            raise DataError(
                "invalid_logp_config",
                "batch_size and workers must be >= 1; max_retries and retry_backoff >= 0",
            )
        if max_tokens not in {0, 1}:
            raise DataError("invalid_logp_config", "max_tokens must be 0 or 1 for echo logp scoring")
        if on_error not in {"fallback", "raise"}:
            raise DataError("invalid_logp_config", f"on_error must be 'fallback' or 'raise', got {on_error!r}")
        if not (0.0 <= float(blend_heuristic_weight) < 1.0):
            raise DataError("invalid_logp_config", "blend_heuristic_weight must be in [0.0, 1.0)")
        if fallback_score is not None and not (0.0 <= float(fallback_score) <= 1.0):
            raise DataError("invalid_logp_config", "fallback_score must be in [0.0, 1.0]")
        if window_chars is not None and int(window_chars) <= 0:
            raise DataError("invalid_logp_config", "window_chars must be positive")
        if stride_chars is not None and int(stride_chars) <= 0:
            raise DataError("invalid_logp_config", "stride_chars must be positive")

        self.mode = resolved_mode
        self.score_transform = resolved_transform
        self.target_ppl = float(target_ppl)
        self.max_ppl = float(max_ppl) if max_ppl is not None else None
        self.max_ifd = float(max_ifd)
        self.fields = resolve_fields(
            fields=fields if (fields is not None or scope is not None) else DEFAULT_SEQUENCE_FIELDS,
            scope=scope,
        )
        self.prompt_fields = resolve_fields(
            fields=prompt_fields if prompt_fields is not None else DEFAULT_PROMPT_FIELDS
        )
        self.response_fields = resolve_fields(
            fields=response_fields if response_fields is not None else DEFAULT_RESPONSE_FIELDS
        )
        self.separator = str(separator)
        self.max_input_chars = int(max_input_chars)
        self.window_chars = int(window_chars) if window_chars is not None else None
        self.stride_chars = (
            int(stride_chars)
            if stride_chars is not None
            else (max(1, self.window_chars // 2) if self.window_chars is not None else None)
        )
        self._max_tokens = int(max_tokens)
        self._max_tokens_lock = threading.Lock()
        self.extra_body = dict(extra_body) if extra_body else None
        self.batch_size = int(batch_size)
        self.workers = int(workers)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.cache_path = Path(cache_path) if cache_path else None
        self.details_path = Path(details_path) if details_path else None
        self.on_error = on_error
        self.fallback_score = float(fallback_score) if fallback_score is not None else None
        self.blend_heuristic_weight = float(blend_heuristic_weight)
        self.progress = bool(progress)

        cfg_payload = json.dumps(
            {
                "model": self.model,
                "mode": self.mode,
                "fields": list(self.fields),
                "prompt_fields": list(self.prompt_fields),
                "response_fields": list(self.response_fields),
                "separator": self.separator,
                "max_input_chars": self.max_input_chars,
                "window_chars": self.window_chars,
                "stride_chars": self.stride_chars,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        self.config_hash = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:16]
        self._injected_client = client
        self.last_results: list[LogpResult] = []
        self.last_stats: dict[str, Any] = {}

    def _clip(self, text: str) -> str:
        if self.window_chars is None and self.max_input_chars > 0 and len(text) > self.max_input_chars:
            return text[: self.max_input_chars]
        return text

    def _prepare_item(self, record: DatasetRecord) -> tuple[str, str]:
        """Return (primary_text, prefix_text) according to mode."""
        if self.mode == "sequence":
            full = project_record_text(record, fields=self.fields) or ""
            return self._clip(full), ""
        prompt_txt = project_record_text(record, fields=self.prompt_fields) or ""
        resp_txt = project_record_text(record, fields=self.response_fields) or ""
        if not resp_txt:
            return "", ""
        prefix = (prompt_txt + self.separator) if prompt_txt else ""
        full = prefix + resp_txt
        if self.window_chars is None and self.max_input_chars > 0 and len(full) > self.max_input_chars:
            if len(prefix) >= self.max_input_chars:
                # Keep tail of prefix + response when prompt alone exceeds max_input_chars
                keep_resp = min(len(resp_txt), max(1, self.max_input_chars // 2))
                keep_pref = self.max_input_chars - keep_resp
                prefix = prefix[-keep_pref:] if keep_pref > 0 else ""
                resp_txt = resp_txt[:keep_resp]
                full = prefix + resp_txt
            else:
                full = full[: self.max_input_chars]
        return full, prefix

    def _cache_key(self, primary: str, prefix: str) -> str:
        blob = f"{self.config_hash}\n{len(prefix)}\n{primary}".encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        loaded: dict[str, dict[str, Any]] = {}
        with self.cache_path.open("r", encoding="utf-8", newline="\n") as fh:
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

    def _call_completions(
        self, client: Any, prompts: list[str], location: str = ""
    ) -> list[tuple[list[float | None], list[int] | None]]:
        """Call ``/v1/completions`` with echo=True and logprobs=1, auto-falling back to max_tokens=1."""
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
                response = client.completions.create(**body)
                choices = response.choices
                if len(choices) != len(prompts):
                    raise DataError(
                        "logp_response",
                        f"Expected {len(prompts)} choices, got {len(choices)}",
                        location,
                    )
                ordered = sorted(
                    choices,
                    key=lambda c: int(c.get("index", 0) if isinstance(c, dict) else getattr(c, "index", 0)),
                )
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

    def _score_text_sequence(
        self, client: Any, text: str, *, start_char_offset: int = 0, location: str = ""
    ) -> tuple[float, int]:
        if not text:
            return 0.0, 0
        if self.window_chars is not None and len(text) > self.window_chars:
            windows = split_sliding_windows(text, self.window_chars, self.stride_chars or self.window_chars)
            chunks = [w[0] for w in windows]
            parsed_windows: list[tuple[list[float | None], list[int] | None]] = []
            for i in range(0, len(chunks), self.batch_size):
                parsed_windows.extend(self._call_completions(client, chunks[i : i + self.batch_size], location))
            total_lp = 0.0
            total_tok = 0
            abs_pos = 0
            step = max(1, min(self.stride_chars or self.window_chars, self.window_chars))
            for (chunk, win_start), (lps, offs) in zip(windows, parsed_windows):
                effective_start = max(win_start, start_char_offset - abs_pos)
                if effective_start < len(chunk):
                    lp_sum, tok_n = summarize_logprobs(lps, offs, start_char_offset=effective_start)
                    total_lp += lp_sum
                    total_tok += tok_n
                abs_pos += step
            return total_lp, total_tok

        lps, offs = self._call_completions(client, [text], location)[0]
        if start_char_offset > 0 and offs is None:
            pref_lps, _ = self._call_completions(client, [text[:start_char_offset]], location)[0]
            full_lp, full_tok = summarize_logprobs(lps)
            pref_lp, pref_tok = summarize_logprobs(pref_lps)
            return full_lp - pref_lp, max(0, full_tok - pref_tok)
        return summarize_logprobs(lps, offs, start_char_offset=start_char_offset)

    def _finalize_score(
        self,
        *,
        mean_nll: float,
        ppl: float,
        ifd: float | None,
        meta: dict[str, Any] | None,
    ) -> float:
        base = transform_logp_score(
            mean_nll=mean_nll,
            ppl=ppl,
            ifd=ifd,
            score_transform=self.score_transform,
            target_ppl=self.target_ppl,
            max_ppl=self.max_ppl,
            max_ifd=self.max_ifd,
        )
        if self.blend_heuristic_weight <= 0.0:
            return base
        heur = float(meta.get("quality_score", 0.5)) if meta else 0.5
        blended = (1.0 - self.blend_heuristic_weight) * base + self.blend_heuristic_weight * heur
        return round(max(0.0, min(1.0, blended)), 4)

    def _build_result(
        self,
        *,
        record_id: str,
        total_logp: float,
        token_count: int,
        uncond_ppl: float | None,
        ifd: float | None,
        meta: dict[str, Any] | None,
        cached: bool,
    ) -> LogpResult:
        if token_count <= 0:
            raise DataError("logp_response", "No scored tokens returned for sample")
        total_nll = -total_logp
        mean_nll = total_nll / token_count
        ppl = compute_ppl(mean_nll)
        qscore = self._finalize_score(mean_nll=mean_nll, ppl=ppl, ifd=ifd, meta=meta)
        return LogpResult(
            record_id=record_id,
            quality_score=qscore,
            token_count=token_count,
            total_logp=round(total_logp, 6),
            total_nll=round(total_nll, 6),
            mean_nll=round(mean_nll, 6),
            ppl=round(ppl, 4),
            uncond_ppl=round(uncond_ppl, 4) if uncond_ppl is not None else None,
            ifd=round(ifd, 6) if ifd is not None else None,
            model=self.model,
            mode=self.mode,
            cached=cached,
        )

    def _score_prepared_batch(
        self,
        items: Sequence[tuple[int, str, str, str, str, dict[str, Any]]],
    ) -> list[LogpResult]:
        """Core batched execution engine shared by ``score_texts`` and ``score_batch``."""
        total = len(items)
        if total == 0:
            self.last_results = []
            self.last_stats = {
                "model": self.model,
                "mode": self.mode,
                "total": 0,
                "scored": 0,
                "cached": 0,
                "errors": 0,
                "mean_score": 0.0,
                "mean_ppl": 0.0,
            }
            if self.details_path is not None:
                write_logp_details([], self.details_path)
            return []

        cache = self._load_cache()
        results: list[LogpResult | None] = [None] * total
        pending: list[tuple[int, str, str, str, str, dict[str, Any], str]] = []
        cached_hits = 0

        for idx, rid, loc, primary, prefix, meta in items:
            ckey = self._cache_key(primary, prefix)
            hit = cache.get(ckey)
            if hit is not None:
                mean_nll = float(hit["mean_nll"])
                ppl = float(hit.get("ppl", compute_ppl(mean_nll)))
                uncond_ppl = float(hit["uncond_ppl"]) if hit.get("uncond_ppl") is not None else None
                ifd = float(hit["ifd"]) if hit.get("ifd") is not None else None
                qscore = self._finalize_score(mean_nll=mean_nll, ppl=ppl, ifd=ifd, meta=meta)
                results[idx] = LogpResult(
                    record_id=rid,
                    quality_score=qscore,
                    token_count=int(hit.get("token_count", 0)),
                    total_logp=float(hit["total_logp"]) if hit.get("total_logp") is not None else None,
                    total_nll=float(hit["total_nll"]) if hit.get("total_nll") is not None else None,
                    mean_nll=mean_nll,
                    ppl=ppl,
                    uncond_ppl=uncond_ppl,
                    ifd=ifd,
                    model=self.model,
                    mode=self.mode,
                    cached=True,
                )
                cached_hits += 1
            else:
                pending.append((idx, rid, loc, primary, prefix, meta, ckey))

        owned_client = self._injected_client is None
        client = (
            self._injected_client
            if not owned_client
            else OpenAI(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
        )

        cache_fh = None
        cache_lock = threading.Lock()
        errors = 0
        scored_fresh = 0

        try:
            if self.cache_path is not None and pending:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_fh = self.cache_path.open("a", encoding="utf-8", newline="\n")

            def _write_cache(ckey: str, res: LogpResult) -> None:
                if cache_fh is None:
                    return
                entry = {
                    "cache_key": ckey,
                    "record_id": res.record_id,
                    "token_count": res.token_count,
                    "total_logp": res.total_logp,
                    "total_nll": res.total_nll,
                    "mean_nll": res.mean_nll,
                    "ppl": res.ppl,
                    "uncond_ppl": res.uncond_ppl,
                    "ifd": res.ifd,
                    "model": self.model,
                    "mode": self.mode,
                }
                with cache_lock:
                    cache_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    cache_fh.flush()

            def _make_error(rid: str, meta: dict[str, Any], exc: DataError) -> LogpResult:
                if self.on_error == "raise":
                    raise exc
                fb = (
                    self.fallback_score
                    if self.fallback_score is not None
                    else float(meta.get("quality_score", 0.5))
                )
                return LogpResult(
                    record_id=rid,
                    quality_score=round(max(0.0, min(1.0, fb)), 4),
                    token_count=0,
                    total_logp=None,
                    total_nll=None,
                    mean_nll=None,
                    ppl=None,
                    model=self.model,
                    mode=self.mode,
                    cached=False,
                    error=f"{exc.code}: {exc}",
                )

            def _score_one(
                item: tuple[int, str, str, str, str, dict[str, Any], str],
            ) -> tuple[int, LogpResult]:
                idx, rid, loc, primary, prefix, meta, ckey = item
                try:
                    if not primary:
                        raise DataError("empty_input", "No scoreable text projected for sample", loc)
                    start_off = len(prefix) if self.mode in {"conditional", "ifd"} else 0
                    total_lp, tok_n = self._score_text_sequence(
                        client, primary, start_char_offset=start_off, location=loc
                    )
                    uncond_ppl: float | None = None
                    ifd: float | None = None
                    if self.mode == "ifd":
                        resp_only = primary[start_off:]
                        u_lp, u_tok = self._score_text_sequence(
                            client, resp_only, start_char_offset=0, location=loc
                        )
                        if u_tok <= 0 or tok_n <= 0:
                            raise DataError("logp_response", "Empty token count for IFD computation", loc)
                        uncond_ppl = compute_ppl(-u_lp / u_tok)
                        cond_ppl = compute_ppl(-total_lp / tok_n)
                        ifd = cond_ppl / max(1e-8, uncond_ppl)
                    res = self._build_result(
                        record_id=rid,
                        total_logp=total_lp,
                        token_count=tok_n,
                        uncond_ppl=uncond_ppl,
                        ifd=ifd,
                        meta=meta,
                        cached=False,
                    )
                    _write_cache(ckey, res)
                    return idx, res
                except DataError as exc:
                    return idx, _make_error(rid, meta, exc)

            def _score_chunk(
                chunk: list[tuple[int, str, str, str, str, dict[str, Any], str]],
            ) -> list[tuple[int, LogpResult]]:
                can_fast_batch = (
                    self.mode == "sequence"
                    and len(chunk) > 1
                    and self.window_chars is None
                    and all(bool(item[3]) for item in chunk)
                )
                if not can_fast_batch:
                    return [_score_one(item) for item in chunk]
                try:
                    prompts = [item[3] for item in chunk]
                    parsed = self._call_completions(client, prompts, chunk[0][2])
                    out: list[tuple[int, LogpResult]] = []
                    for item, (lps, offs) in zip(chunk, parsed):
                        idx, rid, _loc, _prim, _pref, meta, ckey = item
                        try:
                            total_lp, tok_n = summarize_logprobs(lps, offs, start_char_offset=0)
                            res = self._build_result(
                                record_id=rid,
                                total_logp=total_lp,
                                token_count=tok_n,
                                uncond_ppl=None,
                                ifd=None,
                                meta=meta,
                                cached=False,
                            )
                            _write_cache(ckey, res)
                            out.append((idx, res))
                        except DataError as exc:
                            out.append((idx, _make_error(rid, meta, exc)))
                    return out
                except DataError as exc:
                    if self.on_error == "raise":
                        raise
                    return [_score_one(item) for item in chunk]

            chunks = [
                pending[i : i + self.batch_size]
                for i in range(0, len(pending), self.batch_size)
            ]

            def _record_many(pairs: list[tuple[int, LogpResult]], pbar: ProgressBar) -> None:
                nonlocal errors, scored_fresh
                for idx, res in pairs:
                    results[idx] = res
                    if res.error:
                        errors += 1
                    else:
                        scored_fresh += 1
                pbar.update(len(pairs), note=f"cached={cached_hits:,} err={errors:,}")

            with ProgressBar(f"score (openai-logp:{self.mode})", total=total, enabled=self.progress) as pbar:
                if cached_hits:
                    pbar.update(cached_hits, note=f"cached={cached_hits:,}")
                if self.workers == 1 or len(chunks) <= 1:
                    for ch in chunks:
                        _record_many(_score_chunk(ch), pbar)
                else:
                    with ThreadPoolExecutor(max_workers=self.workers) as pool:
                        futures = [pool.submit(_score_chunk, ch) for ch in chunks]
                        for fut in as_completed(futures):
                            _record_many(fut.result(), pbar)
        finally:
            if cache_fh is not None:
                cache_fh.close()
            if owned_client and hasattr(client, "close"):
                client.close()

        final_results = [r for r in results if r is not None]
        scores = [r.quality_score for r in final_results]
        ppls = [r.ppl for r in final_results if r.ppl is not None]
        self.last_results = final_results
        self.last_stats = {
            "model": self.model,
            "mode": self.mode,
            "total": total,
            "scored": scored_fresh,
            "cached": cached_hits,
            "errors": errors,
            "mean_score": round(sum(scores) / max(1, len(scores)), 4),
            "mean_ppl": round(sum(ppls) / max(1, len(ppls)), 4) if ppls else 0.0,
        }
        if self.details_path is not None:
            write_logp_details(final_results, self.details_path)
        return final_results

    def score_texts(
        self,
        texts: Sequence[str],
        *,
        record_ids: Sequence[str] | None = None,
    ) -> list[LogpResult]:
        """Score raw documents or strings directly, returning full ``LogpResult`` objects."""
        if self.mode != "sequence":
            raise DataError(
                "invalid_logp_config",
                "score_texts() requires mode='sequence'; pass DatasetRecords to score_batch() for conditional/ifd",
            )
        ids = list(record_ids) if record_ids is not None else [f"doc-{i}" for i in range(len(texts))]
        if len(ids) != len(texts):
            raise DataError("invalid_argument", "record_ids length must match texts length")
        items = [
            (idx, str(rid), f"text:{idx}", self._clip(str(txt)), "", {})
            for idx, (rid, txt) in enumerate(zip(ids, texts))
        ]
        return self._score_prepared_batch(items)

    def score_batch(
        self,
        records: Sequence[DatasetRecord],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        """Score a batch of conversations and return normalized [0.0, 1.0] quality scores."""
        meta_list: list[dict[str, Any]] = (
            list(metadata) if metadata is not None else [{} for _ in range(len(records))]
        )
        items = []
        for idx, (rec, meta) in enumerate(zip(records, meta_list)):
            primary, prefix = self._prepare_item(rec)
            items.append((idx, rec.record_id, rec.source_location, primary, prefix, meta))
        results = self._score_prepared_batch(items)
        return [r.quality_score for r in results]


register_plugin("scorer", "openai-logp", OpenAILogpScorer)
register_plugin("scorer", "logp", OpenAILogpScorer)
register_plugin("scorer", "openai-ppl", OpenAILogpScorer)
