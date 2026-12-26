"""OpenAI-compatible ``/v1/completions`` log-probability, PPL, and IFD scorer plugin."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from openai import OpenAI

from datautil.common.errors import DataError
from datautil.common.jsonl_store import resolve_shared_cache_dir
from datautil.common.llm_client import UsageCounter
from datautil.common.plugins import register_plugin, resolve_script_spec_path
from datautil.common.progress import ProgressBar
from datautil.conversation._logp_helpers import (
    DEFAULT_PROMPT_FIELDS,
    DEFAULT_RESPONSE_FIELDS,
    DEFAULT_SEQUENCE_FIELDS,
    LOGP_DETAILS_SCHEMA,
    VALID_LOGP_MODES,
    VALID_SCORE_PLUGINS,
    CompletionsLogpClient,
    JsonlScoreCache,
    LogpResult,
    build_score_metrics,
    compute_ppl,
    extract_choice_logprobs,
    invoke_score_plugin,
    load_score_plugin,
    resolve_openai_credentials,
    split_sliding_windows,
    summarize_logprobs,
    transform_logp_score,
    write_logp_details,
)
from datautil.conversation._logp_strategies import (
    STRATEGIES,
    LogpConfig,
    LogpStrategy,
    RawMetrics,
    WorkItem,
    clip_sequence,
)
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import resolve_fields

__all__ = [
    "CompletionsLogpClient",
    "DEFAULT_PROMPT_FIELDS",
    "DEFAULT_RESPONSE_FIELDS",
    "DEFAULT_SEQUENCE_FIELDS",
    "JsonlScoreCache",
    "LOGP_DETAILS_SCHEMA",
    "LogpConfig",
    "LogpResult",
    "OpenAILogpScorer",
    "VALID_LOGP_MODES",
    "VALID_SCORE_PLUGINS",
    "compute_ppl",
    "extract_choice_logprobs",
    "load_score_plugin",
    "split_sliding_windows",
    "summarize_logprobs",
    "transform_logp_score",
]


class OpenAILogpScorer:
    """Score texts or conversations via OpenAI-compatible ``/v1/completions`` (``echo=True, logprobs=1``).

    Supports ``sequence`` (full PPL), ``conditional`` (``PPL(A|Q)``), and ``ifd``
    (``PPL(A|Q)/PPL(A)``) modes with pluggable ``score_plugin`` scripts.
    Registered as built-in ``scorer`` plugins ``openai-logp``, ``logp``, and ``openai-ppl``.
    """

    @classmethod
    def prepare_recipe_options(
        cls,
        options: dict[str, Any],
        *,
        base_dir: Path,
        cache_dir: Path,
        resume: bool,
        progress: bool,
    ) -> dict[str, Any]:
        """Resolve recipe-relative paths and apply recipe defaults without coupling ``recipe.py``."""
        out = dict(options)
        for path_key in ("cache_path", "details_path"):
            val = out.get(path_key)
            if val is False:
                out[path_key] = None
            elif isinstance(val, str) and val.strip():
                p = Path(val.strip())
                out[path_key] = str(p if p.is_absolute() else (base_dir / p).resolve())
        sp = out.get("score_plugin")
        if isinstance(sp, str) and sp.strip():
            out["score_plugin"] = resolve_script_spec_path(sp, base_dir)
        if "cache_path" not in out and resume:
            out["cache_path"] = str(resolve_shared_cache_dir(cache_dir) / "logp_cache.jsonl")
        out.setdefault("progress", progress)
        return out

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        mode: str = "sequence",
        score_plugin: str | Callable[[dict[str, Any]], float] | None = None,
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
        rpm: float | None = None,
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
        self._rpm = float(rpm) if rpm is not None else None
        resolved_model, resolved_url, resolved_key = resolve_openai_credentials(
            model=model,
            base_url=base_url,
            api_key=api_key,
            api_key_env=api_key_env,
            has_injected_client=client is not None,
        )
        resolved_mode = str(mode).strip().lower()
        if resolved_mode not in VALID_LOGP_MODES:
            raise DataError("invalid_logp_config", f"mode must be one of {sorted(VALID_LOGP_MODES)}, got {mode!r}")
        builtin_plugin, custom_plugin = load_score_plugin(
            score_plugin, default_name="ifd" if resolved_mode == "ifd" else "low_ppl"
        )
        if batch_size < 1 or workers < 1 or max_retries < 0 or retry_backoff < 0:
            raise DataError("invalid_logp_config", "batch_size/workers must be >= 1; max_retries/retry_backoff >= 0")
        if max_tokens not in {0, 1}:
            raise DataError("invalid_logp_config", "max_tokens must be 0 or 1 for echo logp scoring")
        if on_error not in {"fallback", "raise"}:
            raise DataError("invalid_logp_config", f"on_error must be 'fallback' or 'raise', got {on_error!r}")
        if not (0.0 <= float(blend_heuristic_weight) < 1.0):
            raise DataError("invalid_logp_config", "blend_heuristic_weight must be in [0.0, 1.0)")
        if fallback_score is not None and not (0.0 <= float(fallback_score) <= 1.0):
            raise DataError("invalid_logp_config", "fallback_score must be in [0.0, 1.0]")
        if (window_chars is not None and int(window_chars) <= 0) or (
            stride_chars is not None and int(stride_chars) <= 0
        ):
            raise DataError("invalid_logp_config", "window_chars and stride_chars must be positive")

        res_fields = resolve_fields(
            fields=fields if (fields is not None or scope is not None) else DEFAULT_SEQUENCE_FIELDS,
            scope=scope,
        )
        res_prompt = resolve_fields(fields=prompt_fields if prompt_fields is not None else DEFAULT_PROMPT_FIELDS)
        res_resp = resolve_fields(fields=response_fields if response_fields is not None else DEFAULT_RESPONSE_FIELDS)
        win = int(window_chars) if window_chars is not None else None
        stride = int(stride_chars) if stride_chars is not None else (max(1, win // 2) if win is not None else None)
        cfg_blob = json.dumps(
            {
                "model": resolved_model,
                "mode": resolved_mode,
                "fields": list(res_fields),
                "prompt_fields": list(res_prompt),
                "response_fields": list(res_resp),
                "separator": str(separator),
                "max_input_chars": int(max_input_chars),
                "window_chars": win,
                "stride_chars": stride,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        self.config = LogpConfig(
            model=resolved_model,
            base_url=resolved_url,
            mode=resolved_mode,
            score_plugin=builtin_plugin or "custom",
            target_ppl=float(target_ppl),
            max_ppl=float(max_ppl) if max_ppl is not None else None,
            max_ifd=float(max_ifd),
            fields=res_fields,
            prompt_fields=res_prompt,
            response_fields=res_resp,
            separator=str(separator),
            max_input_chars=int(max_input_chars),
            window_chars=win,
            stride_chars=stride,
            max_tokens=int(max_tokens),
            extra_body=dict(extra_body) if extra_body else None,
            batch_size=int(batch_size),
            workers=int(workers),
            timeout=float(timeout),
            max_retries=int(max_retries),
            retry_backoff=float(retry_backoff),
            cache_path=Path(cache_path) if cache_path else None,
            details_path=Path(details_path) if details_path else None,
            on_error=on_error,
            fallback_score=float(fallback_score) if fallback_score is not None else None,
            blend_heuristic_weight=float(blend_heuristic_weight),
            progress=bool(progress),
            config_hash=hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()[:16],
        )
        self.model = self.config.model
        self.base_url = self.config.base_url
        self.mode = self.config.mode
        self.score_plugin = self.config.score_plugin
        self._api_key = resolved_key
        self._custom_score_plugin = custom_plugin
        self._injected_client = client
        self._strategy: LogpStrategy = STRATEGIES[resolved_mode]()
        self.last_results: list[LogpResult] = []
        self.last_stats: dict[str, Any] = {}

    def _cache_key(self, primary: str, prefix: str) -> str:
        return hashlib.sha256(f"{self.config.config_hash}\n{len(prefix)}\n{primary}".encode("utf-8")).hexdigest()

    def _make_error(self, item: WorkItem, exc: DataError) -> LogpResult:
        if self.config.on_error == "raise":
            raise exc
        fb = (
            self.config.fallback_score
            if self.config.fallback_score is not None
            else float(item.meta.get("quality_score", 0.5))
        )
        return LogpResult(
            record_id=item.record_id,
            quality_score=round(max(0.0, min(1.0, fb)), 4),
            token_count=0,
            total_logp=None,
            total_nll=None,
            mean_nll=None,
            ppl=None,
            model=self.config.model,
            mode=self.config.mode,
            cached=False,
            error=f"{exc.code}: {exc}",
        )

    def _finalize_item(
        self,
        item: WorkItem,
        *,
        token_count: int,
        total_logp: float | None,
        total_nll: float | None,
        mean_nll: float,
        ppl: float,
        uncond_ppl: float | None,
        ifd: float | None,
        cached: bool,
    ) -> LogpResult:
        try:
            heur = float(item.meta.get("quality_score", 0.5))
            if self._custom_score_plugin is not None:
                metrics = build_score_metrics(
                    record_id=item.record_id,
                    mode=self.config.mode,
                    token_count=token_count,
                    total_logp=total_logp,
                    total_nll=total_nll,
                    mean_nll=mean_nll,
                    ppl=ppl,
                    uncond_ppl=uncond_ppl,
                    ifd=ifd,
                    meta=item.meta,
                )
                base = invoke_score_plugin(self._custom_score_plugin, metrics)
            else:
                base = transform_logp_score(
                    mean_nll=mean_nll,
                    ppl=ppl,
                    ifd=ifd,
                    score_plugin=self.config.score_plugin,
                    target_ppl=self.config.target_ppl,
                    max_ppl=self.config.max_ppl,
                    max_ifd=self.config.max_ifd,
                )
            w = self.config.blend_heuristic_weight
            qscore = base if w <= 0.0 else round(max(0.0, min(1.0, (1.0 - w) * base + w * heur)), 4)
            return LogpResult(
                record_id=item.record_id,
                quality_score=qscore,
                token_count=token_count,
                total_logp=round(total_logp, 6) if total_logp is not None else None,
                total_nll=round(total_nll, 6) if total_nll is not None else None,
                mean_nll=round(mean_nll, 6),
                ppl=round(ppl, 4),
                uncond_ppl=round(uncond_ppl, 4) if uncond_ppl is not None else None,
                ifd=round(ifd, 6) if ifd is not None else None,
                model=self.config.model,
                mode=self.config.mode,
                cached=cached,
            )
        except DataError as exc:
            return self._make_error(item, exc)

    def _materialize_raw(self, item: WorkItem, raw: RawMetrics, *, cached: bool) -> LogpResult:
        if raw.token_count <= 0:
            return self._make_error(item, DataError("logp_response", "No scored tokens returned for sample", item.location))
        total_nll = -raw.total_logp
        mean_nll = total_nll / raw.token_count
        return self._finalize_item(
            item,
            token_count=raw.token_count,
            total_logp=raw.total_logp,
            total_nll=total_nll,
            mean_nll=mean_nll,
            ppl=compute_ppl(mean_nll),
            uncond_ppl=raw.uncond_ppl,
            ifd=raw.ifd,
            cached=cached,
        )

    def _score_chunk(
        self,
        transport: CompletionsLogpClient,
        reps: list[WorkItem],
        peers_by_key: dict[str, list[WorkItem]],
        cache: JsonlScoreCache,
    ) -> list[tuple[int, LogpResult]]:
        def _fan_out(rep: WorkItem, raw: RawMetrics) -> list[tuple[int, LogpResult]]:
            rep_res = self._materialize_raw(rep, raw, cached=False)
            if not rep_res.error:
                cache.append(rep.cache_key, rep_res)
            pairs = [(rep.index, rep_res)]
            for peer in peers_by_key[rep.cache_key][1:]:
                pairs.append((peer.index, self._materialize_raw(peer, raw, cached=True)))
            return pairs

        def _fan_out_error(rep: WorkItem, exc: DataError) -> list[tuple[int, LogpResult]]:
            return [(peer.index, self._make_error(peer, exc)) for peer in peers_by_key[rep.cache_key]]

        win = self.config.window_chars
        can_batch = (
            len(reps) > 1
            and all(bool(it.primary) and (win is None or len(it.primary) <= win) for it in reps)
        )
        if can_batch:
            try:
                raws = self._strategy.score_batch(transport, reps)
                out: list[tuple[int, LogpResult]] = []
                for rep, raw in zip(reps, raws):
                    out.extend(_fan_out(rep, raw))
                return out
            except DataError:
                if self.config.on_error == "raise":
                    raise
                # Fall through to isolate individual failing samples in the batch.

        out = []
        for rep in reps:
            try:
                out.extend(_fan_out(rep, self._strategy.score_one(transport, rep)))
            except DataError as exc:
                out.extend(_fan_out_error(rep, exc))
        return out

    def _run_items(self, items: Sequence[WorkItem]) -> list[LogpResult]:
        total = len(items)
        if total == 0:
            self.last_results = []
            self.last_stats = {
                "model": self.config.model, "mode": self.config.mode, "total": 0,
                "scored": 0, "cached": 0, "errors": 0, "mean_score": 0.0, "mean_ppl": 0.0,
            }
            if self.config.details_path is not None:
                write_logp_details([], self.config.details_path)
            return []

        results: list[LogpResult | None] = [None] * total
        peers_by_key: dict[str, list[WorkItem]] = defaultdict(list)
        unique_reps: list[WorkItem] = []
        cached_hits = 0
        errors = 0
        scored_fresh = 0
        usage_counter = UsageCounter()

        with JsonlScoreCache(self.config.cache_path) as cache:
            for item in items:
                hit = cache.entries.get(item.cache_key)
                if hit is not None:
                    mean_nll = float(hit["mean_nll"])
                    res = self._finalize_item(
                        item,
                        token_count=int(hit.get("token_count", 0)),
                        total_logp=float(hit["total_logp"]) if hit.get("total_logp") is not None else None,
                        total_nll=float(hit["total_nll"]) if hit.get("total_nll") is not None else None,
                        mean_nll=mean_nll,
                        ppl=float(hit.get("ppl", compute_ppl(mean_nll))),
                        uncond_ppl=float(hit["uncond_ppl"]) if hit.get("uncond_ppl") is not None else None,
                        ifd=float(hit["ifd"]) if hit.get("ifd") is not None else None,
                        cached=True,
                    )
                    results[item.index] = res
                    if res.error:
                        errors += 1
                    else:
                        cached_hits += 1
                else:
                    if item.cache_key not in peers_by_key:
                        unique_reps.append(item)
                    peers_by_key[item.cache_key].append(item)

            if unique_reps:
                cache.open_append()
                transport = CompletionsLogpClient(
                    model=self.config.model,
                    base_url=self.config.base_url,
                    api_key=self._api_key,
                    max_tokens=self.config.max_tokens,
                    extra_body=self.config.extra_body,
                    batch_size=self.config.batch_size,
                    window_chars=self.config.window_chars,
                    stride_chars=self.config.stride_chars,
                    timeout=self.config.timeout,
                    max_retries=self.config.max_retries,
                    retry_backoff=self.config.retry_backoff,
                    rpm=self._rpm,
                    usage_counter=usage_counter,
                    injected_client=self._injected_client,
                    openai_cls=OpenAI,
                )
                # Cluster shared prefixes (conditional/ifd Q prompts) then length-bucket within each prefix group
                win = self.config.window_chars
                short_reps = [it for it in unique_reps if win is None or len(it.primary) <= win]
                long_reps = [it for it in unique_reps if win is not None and len(it.primary) > win]
                short_reps.sort(key=lambda it: (it.prefix[:2048], len(it.primary)))
                chunks = [
                    short_reps[i : i + self.config.batch_size]
                    for i in range(0, len(short_reps), self.config.batch_size)
                ]
                chunks.extend([it] for it in long_reps)

                def _record_many(pairs: list[tuple[int, LogpResult]], pbar: ProgressBar) -> None:
                    nonlocal errors, scored_fresh, cached_hits
                    for idx, res in pairs:
                        results[idx] = res
                        if res.error:
                            errors += 1
                        elif res.cached:
                            cached_hits += 1
                        else:
                            scored_fresh += 1
                    pbar.update(len(pairs), note=f"cached={cached_hits:,} err={errors:,}")

                with transport, ProgressBar(
                    f"score (openai-logp:{self.config.mode})", total=total, enabled=self.config.progress
                ) as pbar:
                    if cached_hits + errors:
                        pbar.update(cached_hits + errors, note=f"cached={cached_hits:,} err={errors:,}")
                    if self.config.workers == 1 or len(chunks) <= 1:
                        for ch in chunks:
                            _record_many(self._score_chunk(transport, ch, peers_by_key, cache), pbar)
                    else:
                        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                            futs = [
                                pool.submit(self._score_chunk, transport, ch, peers_by_key, cache)
                                for ch in chunks
                            ]
                            for fut in as_completed(futs):
                                _record_many(fut.result(), pbar)

        final_results = [r for r in results if r is not None]
        scores = [r.quality_score for r in final_results]
        ppls = [r.ppl for r in final_results if r.ppl is not None]
        self.last_results = final_results
        self.last_stats = {
            "model": self.config.model,
            "mode": self.config.mode,
            "total": total,
            "scored": scored_fresh,
            "cached": cached_hits,
            "errors": errors,
            "mean_score": round(sum(scores) / max(1, len(scores)), 4),
            "mean_ppl": round(sum(ppls) / max(1, len(ppls)), 4) if ppls else 0.0,
            "usage": usage_counter.snapshot(),
        }
        if self.config.details_path is not None:
            write_logp_details(final_results, self.config.details_path)
        return final_results

    def score_texts(
        self,
        texts: Sequence[str],
        *,
        record_ids: Sequence[str] | None = None,
    ) -> list[LogpResult]:
        """Score raw documents or strings directly, returning full ``LogpResult`` objects."""
        if self.config.mode != "sequence":
            raise DataError(
                "invalid_logp_config",
                "score_texts() requires mode='sequence'; pass DatasetRecords to score_batch() for conditional/ifd",
            )
        ids = list(record_ids) if record_ids is not None else [f"doc-{i}" for i in range(len(texts))]
        if len(ids) != len(texts):
            raise DataError("invalid_argument", "record_ids length must match texts length")
        items = [
            WorkItem(
                index=idx,
                record_id=str(rid),
                location=f"text:{idx}",
                primary=(prim := clip_sequence(str(txt), self.config)),
                prefix="",
                meta={},
                cache_key=self._cache_key(prim, ""),
            )
            for idx, (rid, txt) in enumerate(zip(ids, texts))
        ]
        return self._run_items(items)

    def score_batch(
        self,
        records: Sequence[DatasetRecord],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        """Score a batch of conversations and return normalized [0.0, 1.0] quality scores."""
        meta_list = list(metadata) if metadata is not None else [{} for _ in range(len(records))]
        items = []
        for idx, (rec, meta) in enumerate(zip(records, meta_list)):
            primary, prefix = self._strategy.prepare(rec, self.config)
            items.append(
                WorkItem(
                    index=idx,
                    record_id=rec.record_id,
                    location=rec.source_location,
                    primary=primary,
                    prefix=prefix,
                    meta=meta,
                    cache_key=self._cache_key(primary, prefix),
                )
            )
        return [r.quality_score for r in self._run_items(items)]


register_plugin("scorer", "openai-logp", OpenAILogpScorer)
register_plugin("scorer", "logp", OpenAILogpScorer)
register_plugin("scorer", "openai-ppl", OpenAILogpScorer)
