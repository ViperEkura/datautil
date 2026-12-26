"""OpenAI-compatible LLM-as-a-Judge quality scorer plugin for SFT conversations."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from openai import OpenAI

from datautil.common.errors import DataError
from datautil.common.jsonl_store import KeyedJsonlCache, resolve_shared_cache_dir
from datautil.common.llm_client import (
    RateLimiter,
    RetryPolicy,
    UsageCounter,
    call_with_retry,
    resolve_openai_endpoint,
)
from datautil.common.plugins import register_plugin
from datautil.common.progress import ProgressBar
from datautil.conversation._judge_helpers import (
    DEFAULT_CRITERIA_PROMPT,
    DEFAULT_JUDGE_FIELDS,
    DEFAULT_LOGPROB_SCORE_PROMPT,
    DEFAULT_SINGLE_SCORE_PROMPT,
    DETAILS_PARQUET_SCHEMA,
    JudgeResult,
    build_judge_tool_schema,
    extract_first_token_logprobs,
    extract_tool_call_payload,
    normalize_score,
    parse_criteria,
    parse_judge_response,
    parse_logprob_score,
    score_from_logprob_map,
    truncate_text,
    write_judge_details,
)
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import project_record_text, resolve_fields

__all__ = [
    "DEFAULT_CRITERIA_PROMPT",
    "DEFAULT_JUDGE_FIELDS",
    "DEFAULT_LOGPROB_SCORE_PROMPT",
    "DEFAULT_SINGLE_SCORE_PROMPT",
    "DETAILS_PARQUET_SCHEMA",
    "JudgeResult",
    "OpenAIJudgeScorer",
    "build_judge_tool_schema",
    "normalize_score",
    "parse_judge_response",
    "parse_logprob_score",
]


def _valid_judge_cache_entry(item: dict[str, Any]) -> bool:
    if item.get("error"):
        return False
    return isinstance(item.get("raw_score"), (int, float)) or isinstance(item.get("top_logprobs"), dict)


class OpenAIJudgeScorer:
    """LLM-as-a-Judge scorer supporting tool-call JSON scoring and 1-token logprob expected-value scoring.

    Registered as built-in ``scorer`` plugins ``openai-judge`` and ``llm-judge``.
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
        for path_key in ("cache_path", "details_path", "prompt_file"):
            val = out.get(path_key)
            if val is False:
                out[path_key] = None
            elif isinstance(val, str) and val.strip():
                p = Path(val.strip())
                out[path_key] = str(p if p.is_absolute() else (base_dir / p).resolve())
        if "cache_path" not in out and resume:
            out["cache_path"] = str(resolve_shared_cache_dir(cache_dir) / "judge_cache.jsonl")
        out.setdefault("progress", progress)
        return out

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        scoring_mode: str = "tool",
        prompt: str | None = None,
        prompt_file: str | None = None,
        criteria: dict[str, Any] | None = None,
        scale_min: float = 1.0,
        scale_max: float = 5.0,
        fields: Sequence[str] | None = None,
        scope: str | None = None,
        max_input_chars: int = 12000,
        include_metadata: bool = True,
        include_source: bool = False,
        include_reason: bool = True,
        send_prompt_cache_key: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
        reasoning_effort: str | None = None,
        top_logprobs: int = 10,
        min_logprob_mass: float = 0.25,
        rpm: float | None = None,
        tool_name: str = "submit_judge_score",
        tool_description: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        workers: int = 8,
        cache_path: str | None = None,
        details_path: str | None = None,
        on_error: str = "fallback",
        fallback_score: float | None = None,
        blend_heuristic_weight: float = 0.0,
        progress: bool = True,
        client: Any | None = None,
    ) -> None:
        self.model, self.base_url, self._api_key = resolve_openai_endpoint(
            model=model,
            base_url=base_url,
            api_key=api_key,
            api_key_env=api_key_env,
            has_injected_client=client is not None,
            missing_model_hint="LLM judge requires options.model or DATAUTIL_MODEL",
        )
        self.api_key_env = str(api_key_env) if api_key_env else None

        resolved_scoring_mode = str(scoring_mode).strip().lower()
        if resolved_scoring_mode not in {"tool", "logprob"}:
            raise DataError("invalid_judge_config", f"scoring_mode must be 'tool' or 'logprob', got {scoring_mode!r}")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise DataError("invalid_judge_config", "tool_name must be a nonempty string")
        if scale_max <= scale_min:
            raise DataError("invalid_judge_config", f"scale_max ({scale_max}) must be > scale_min ({scale_min})")
        if workers < 1 or max_retries < 0 or retry_backoff < 0:
            raise DataError("invalid_judge_config", "workers must be >= 1; max_retries and retry_backoff >= 0")
        if on_error not in {"fallback", "raise"}:
            raise DataError("invalid_judge_config", f"on_error must be 'fallback' or 'raise', got {on_error!r}")
        if not (0.0 <= float(blend_heuristic_weight) < 1.0):
            raise DataError("invalid_judge_config", "blend_heuristic_weight must be in [0.0, 1.0)")
        if fallback_score is not None and not (0.0 <= float(fallback_score) <= 1.0):
            raise DataError("invalid_judge_config", "fallback_score must be in [0.0, 1.0]")

        self.scoring_mode = resolved_scoring_mode
        self.tool_name = tool_name.strip()
        self.tool_description = str(tool_description).strip() if tool_description else None
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.criteria = parse_criteria(criteria)
        self.fields = resolve_fields(
            fields=fields if (fields is not None or scope is not None) else DEFAULT_JUDGE_FIELDS,
            scope=scope,
        )
        self.max_input_chars = int(max_input_chars)
        self.include_metadata = bool(include_metadata)
        self.include_source = bool(include_source)
        self.include_reason = bool(include_reason)
        self.send_prompt_cache_key = bool(send_prompt_cache_key)
        self.temperature = float(temperature)
        self.max_tokens = 1 if self.scoring_mode == "logprob" else int(max_tokens)
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort is not None else None
        self.top_logprobs = max(1, min(20, int(top_logprobs)))
        self.min_logprob_mass = float(min_logprob_mass)
        self.extra_body = dict(extra_body) if extra_body else None
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self._retry = RetryPolicy(max_retries=self.max_retries, retry_backoff=self.retry_backoff)
        self._limiter = RateLimiter(rpm)
        self.workers = int(workers)
        self.cache_path = Path(cache_path) if cache_path else None
        self.details_path = Path(details_path) if details_path else None
        self.on_error = on_error
        self.fallback_score = float(fallback_score) if fallback_score is not None else None
        self.blend_heuristic_weight = float(blend_heuristic_weight)
        self.progress = bool(progress)

        self.tool_schema: dict[str, Any] = build_judge_tool_schema(
            tool_name=self.tool_name,
            tool_description=self.tool_description,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            criteria=self.criteria or None,
            include_reason=self.include_reason,
        )

        if prompt and prompt_file:
            raise DataError("invalid_judge_config", "Specify either prompt or prompt_file, not both")
        if prompt_file:
            pfile = Path(prompt_file)
            if not pfile.exists():
                raise DataError("invalid_judge_config", f"Judge prompt_file does not exist: {pfile}")
            self.system_prompt = pfile.read_text(encoding="utf-8").strip()
        elif prompt:
            self.system_prompt = str(prompt).strip()
        else:
            self.system_prompt = self._build_default_prompt()

        rubric_payload = json.dumps(
            {
                "model": self.model,
                "scoring_mode": self.scoring_mode,
                "prompt": self.system_prompt,
                "criteria": self.criteria,
                "scale_min": None if self.scoring_mode == "logprob" else self.scale_min,
                "scale_max": None if self.scoring_mode == "logprob" else self.scale_max,
                "fields": list(self.fields),
                "tool_schema": self.tool_schema if self.scoring_mode == "tool" else None,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        self.rubric_hash = hashlib.sha256(rubric_payload.encode("utf-8")).hexdigest()[:16]
        self._injected_client = client
        self.last_results: list[JudgeResult] = []
        self.last_stats: dict[str, Any] = {}

    def _build_default_prompt(self) -> str:
        if self.scoring_mode == "logprob":
            return DEFAULT_LOGPROB_SCORE_PROMPT.format(scale_min=self.scale_min, scale_max=self.scale_max)
        if not self.criteria:
            return DEFAULT_SINGLE_SCORE_PROMPT.format(
                tool_name=self.tool_name, scale_min=self.scale_min, scale_max=self.scale_max
            )
        lines = [
            f"- {name} (weight {weight:g})" + (f": {desc}" if desc else "")
            for name, (weight, desc) in self.criteria.items()
        ]
        return DEFAULT_CRITERIA_PROMPT.format(
            tool_name=self.tool_name,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            criteria_block="\n".join(lines),
        )

    def _render_input(self, record: DatasetRecord, meta: dict[str, Any] | None) -> str:
        body = project_record_text(record, fields=self.fields) or ""
        header_parts: list[str] = []
        if self.include_metadata and meta:
            keys = ("domain", "lang", "source") if self.include_source else ("domain", "lang")
            for key in keys:
                val = meta.get(key)
                if val:
                    header_parts.append(f"{key}={val}")
        prefix = f"[metadata: {', '.join(header_parts)}]\n" if header_parts else ""
        rendered = truncate_text(prefix + body, self.max_input_chars)
        return f"{rendered}\n\nScore:" if self.scoring_mode == "logprob" else rendered

    def _cache_key(self, rendered: str) -> str:
        return hashlib.sha256(f"{self.rubric_hash}\n{rendered}".encode("utf-8")).hexdigest()

    def _call_judge(
        self, client: Any, rendered: str, location: str, usage_counter: UsageCounter | None = None
    ) -> tuple[float, dict[str, float], str, dict[str, float] | None]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": rendered},
            ],
        }
        if self.scoring_mode == "logprob":
            body["logprobs"] = True
            body["top_logprobs"] = self.top_logprobs
        else:
            body["tools"] = [self.tool_schema]
            body["tool_choice"] = {"type": "function", "function": {"name": self.tool_name}}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.send_prompt_cache_key:
            body["prompt_cache_key"] = f"judge-{self.rubric_hash}"
        if self.extra_body:
            body["extra_body"] = self.extra_body

        def _invoke() -> tuple[float, dict[str, float], str, dict[str, float] | None]:
            if usage_counter is not None:
                usage_counter.increment_requests()
            response = client.chat.completions.create(**body)
            if usage_counter is not None:
                usage_counter.record_usage(getattr(response, "usage", None))
            choice = response.choices[0]
            if self.scoring_mode == "logprob":
                token_lps = extract_first_token_logprobs(choice)
                raw, dist, reason = score_from_logprob_map(
                    token_lps,
                    scale_min=self.scale_min,
                    scale_max=self.scale_max,
                    min_prob_mass=self.min_logprob_mass,
                )
                return raw, dist, reason, token_lps
            message = choice.message
            payload = extract_tool_call_payload(message, self.tool_name)
            if not payload:
                payload = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
            raw, crit, reason = parse_judge_response(
                payload or "",
                scale_min=self.scale_min,
                scale_max=self.scale_max,
                criteria=self.criteria or None,
            )
            return raw, crit, reason, None

        return call_with_retry(
            _invoke,
            policy=self._retry,
            api_error_code="judge_api_error",
            response_error_code="judge_response",
            location=location,
            rate_limiter=self._limiter,
            retry_data_error_codes=frozenset({"judge_response"}),
        )

    def _finalize_score(self, judge_norm: float, meta: dict[str, Any] | None) -> float:
        if self.blend_heuristic_weight <= 0.0:
            return judge_norm
        heur = float(meta.get("quality_score", 0.5)) if meta else 0.5
        blended = (1.0 - self.blend_heuristic_weight) * judge_norm + self.blend_heuristic_weight * heur
        return round(max(0.0, min(1.0, blended)), 4)

    def _result_from_cache_hit(
        self, rec: DatasetRecord, meta: dict[str, Any], hit: dict[str, Any]
    ) -> JudgeResult:
        if self.scoring_mode == "logprob" and isinstance(hit.get("top_logprobs"), dict):
            raw_score, crit_scores, reason = score_from_logprob_map(
                hit["top_logprobs"],
                scale_min=self.scale_min,
                scale_max=self.scale_max,
                min_prob_mass=self.min_logprob_mass,
            )
        else:
            raw_score = float(hit["raw_score"])
            crit_scores = dict(hit.get("criteria_scores") or {})
            reason = str(hit.get("reason") or "")
        final_score = self._finalize_score(normalize_score(raw_score, self.scale_min, self.scale_max), meta)
        return JudgeResult(
            record_id=rec.record_id,
            quality_score=final_score,
            raw_score=round(raw_score, 4),
            criteria_scores=crit_scores,
            reason=reason,
            model=self.model,
            cached=True,
        )

    def score_batch(
        self,
        records: Sequence[DatasetRecord],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        """Score a batch of conversations with in-batch dedup, prefix sorting, and disk caching."""
        total = len(records)
        if total == 0:
            self.last_results = []
            self.last_stats = {"model": self.model, "total": 0, "scored": 0, "cached": 0, "errors": 0, "mean_score": 0.0}
            if self.details_path is not None:
                write_judge_details([], self.details_path)
            return []

        meta_list = list(metadata) if metadata is not None else [{} for _ in range(total)]
        disk_cache = KeyedJsonlCache(self.cache_path, validator=_valid_judge_cache_entry)
        cache = disk_cache.load()
        results: list[JudgeResult | None] = [None] * total
        peers_by_key: dict[str, list[tuple[int, DatasetRecord, dict[str, Any]]]] = defaultdict(list)
        unique_reps: list[tuple[int, DatasetRecord, dict[str, Any], str, str]] = []
        cached_hits = 0

        for idx, (rec, meta) in enumerate(zip(records, meta_list)):
            rendered = self._render_input(rec, meta)
            ckey = self._cache_key(rendered)
            hit = cache.get(ckey)
            if hit is not None:
                try:
                    results[idx] = self._result_from_cache_hit(rec, meta, hit)
                    cached_hits += 1
                    continue
                except DataError:
                    pass
            if ckey not in peers_by_key:
                unique_reps.append((idx, rec, meta, rendered, ckey))
            peers_by_key[ckey].append((idx, rec, meta))

        # Sort unique items by shared input prefix to improve server-side KV prefix cache locality
        unique_reps.sort(key=lambda item: item[3][:256])

        owned_client = self._injected_client is None
        client = (
            self._injected_client
            if not owned_client
            else OpenAI(api_key=self._api_key, base_url=self.base_url, timeout=self.timeout, max_retries=0)
        )
        usage_counter = UsageCounter()
        errors = 0
        scored_fresh = 0

        try:
            if unique_reps:
                disk_cache.open_append()

            def _score_rep(
                item: tuple[int, DatasetRecord, dict[str, Any], str, str],
            ) -> list[tuple[int, JudgeResult]]:
                idx, rec, meta, rendered, ckey = item
                peers = peers_by_key[ckey]
                try:
                    raw_score, crit_scores, reason, token_lps = self._call_judge(
                        client, rendered, rec.source_location, usage_counter
                    )
                    norm = normalize_score(raw_score, self.scale_min, self.scale_max)
                    cache_entry: dict[str, Any] = {
                        "cache_key": ckey,
                        "record_id": rec.record_id,
                        "raw_score": round(raw_score, 4),
                        "criteria_scores": crit_scores,
                        "reason": reason,
                        "model": self.model,
                    }
                    if token_lps is not None:
                        cache_entry["top_logprobs"] = token_lps
                    disk_cache.put(cache_entry)

                    out_pairs: list[tuple[int, JudgeResult]] = []
                    for pos, (p_idx, p_rec, p_meta) in enumerate(peers):
                        out_pairs.append(
                            (
                                p_idx,
                                JudgeResult(
                                    record_id=p_rec.record_id,
                                    quality_score=self._finalize_score(norm, p_meta),
                                    raw_score=round(raw_score, 4),
                                    criteria_scores=dict(crit_scores),
                                    reason=reason,
                                    model=self.model,
                                    cached=pos > 0,
                                ),
                            )
                        )
                    return out_pairs
                except DataError as exc:
                    if self.on_error == "raise":
                        raise
                    err_pairs: list[tuple[int, JudgeResult]] = []
                    for p_idx, p_rec, p_meta in peers:
                        fb = self.fallback_score if self.fallback_score is not None else float(p_meta.get("quality_score", 0.5))
                        err_pairs.append(
                            (
                                p_idx,
                                JudgeResult(
                                    record_id=p_rec.record_id,
                                    quality_score=round(max(0.0, min(1.0, fb)), 4),
                                    raw_score=None,
                                    criteria_scores={},
                                    reason="",
                                    model=self.model,
                                    cached=False,
                                    error=f"{exc.code}: {exc}",
                                ),
                            )
                        )
                    return err_pairs

            def _record_many(pairs: list[tuple[int, JudgeResult]], pbar: ProgressBar) -> None:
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

            with ProgressBar("score (openai-judge)", total=total, enabled=self.progress) as pbar:
                if cached_hits:
                    pbar.update(cached_hits, note=f"cached={cached_hits:,}")
                if self.workers == 1 or len(unique_reps) <= 1:
                    for item in unique_reps:
                        _record_many(_score_rep(item), pbar)
                else:
                    with ThreadPoolExecutor(max_workers=self.workers) as pool:
                        futures = [pool.submit(_score_rep, item) for item in unique_reps]
                        for fut in as_completed(futures):
                            _record_many(fut.result(), pbar)
        finally:
            disk_cache.close()
            if owned_client and hasattr(client, "close"):
                client.close()

        final_results = [r for r in results if r is not None]
        scores = [r.quality_score for r in final_results]
        self.last_results = final_results
        self.last_stats = {
            "model": self.model,
            "mode": self.scoring_mode,
            "total": total,
            "scored": scored_fresh,
            "cached": cached_hits,
            "errors": errors,
            "mean_score": round(sum(scores) / max(1, len(scores)), 4),
            "usage": usage_counter.snapshot(),
        }
        if self.details_path is not None:
            write_judge_details(final_results, self.details_path)
        return scores


register_plugin("scorer", "openai-judge", OpenAIJudgeScorer)
register_plugin("scorer", "llm-judge", OpenAIJudgeScorer)
