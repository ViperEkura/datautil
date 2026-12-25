"""OpenAI-compatible LLM-as-a-Judge quality scorer plugin for SFT conversations."""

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
from datautil.conversation._judge_helpers import (
    DEFAULT_CRITERIA_PROMPT,
    DEFAULT_JUDGE_FIELDS,
    DEFAULT_LOGPROB_SCORE_PROMPT,
    DEFAULT_SINGLE_SCORE_PROMPT,
    DETAILS_PARQUET_SCHEMA,
    JudgeResult,
    build_judge_tool_schema,
    extract_tool_call_payload,
    normalize_score,
    parse_criteria,
    parse_judge_response,
    parse_logprob_score,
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
            out["cache_path"] = str(cache_dir / "judge_cache.jsonl")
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
        temperature: float = 0.0,
        max_tokens: int = 256,
        reasoning_effort: str | None = None,
        top_logprobs: int = 10,
        min_logprob_mass: float = 0.25,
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
        resolved_model = model or os.environ.get("DATAUTIL_MODEL")
        if not resolved_model or not str(resolved_model).strip():
            raise DataError("missing_model", "LLM judge requires options.model or DATAUTIL_MODEL")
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
        self.temperature = float(temperature)
        self.max_tokens = 1 if self.scoring_mode == "logprob" else int(max_tokens)
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort is not None else None
        self.top_logprobs = max(1, min(20, int(top_logprobs)))
        self.min_logprob_mass = float(min_logprob_mass)
        self.extra_body = dict(extra_body) if extra_body else None
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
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
                "scale_min": self.scale_min,
                "scale_max": self.scale_max,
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
            return DEFAULT_LOGPROB_SCORE_PROMPT.format(
                scale_min=self.scale_min,
                scale_max=self.scale_max,
            )
        if not self.criteria:
            return DEFAULT_SINGLE_SCORE_PROMPT.format(
                tool_name=self.tool_name,
                scale_min=self.scale_min,
                scale_max=self.scale_max,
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
            for key in ("domain", "lang", "source"):
                val = meta.get(key)
                if val:
                    header_parts.append(f"{key}={val}")
        prefix = f"[metadata: {', '.join(header_parts)}]\n" if header_parts else ""
        rendered = truncate_text(prefix + body, self.max_input_chars)
        return f"{rendered}\n\nScore:" if self.scoring_mode == "logprob" else rendered

    def _cache_key(self, rendered: str) -> str:
        blob = f"{self.rubric_hash}\n{rendered}".encode("utf-8")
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
                    and isinstance(item.get("raw_score"), (int, float))
                    and not item.get("error")
                ):
                    loaded[item["cache_key"]] = item
        return loaded

    def _call_judge(self, client: Any, rendered: str, location: str) -> tuple[float, dict[str, float], str]:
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
        if self.extra_body:
            body["extra_body"] = self.extra_body

        attempt = 0
        while True:
            try:
                response = client.chat.completions.create(**body)
                choice = response.choices[0]
                if self.scoring_mode == "logprob":
                    return parse_logprob_score(
                        choice,
                        scale_min=self.scale_min,
                        scale_max=self.scale_max,
                        min_prob_mass=self.min_logprob_mass,
                    )
                message = choice.message
                payload = extract_tool_call_payload(message, self.tool_name)
                if not payload:
                    payload = (
                        message.get("content")
                        if isinstance(message, dict)
                        else getattr(message, "content", None)
                    )
                return parse_judge_response(
                    payload or "",
                    scale_min=self.scale_min,
                    scale_max=self.scale_max,
                    criteria=self.criteria or None,
                )
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                retriable = status is None or status in {408, 409, 429} or status >= 500
                if attempt < self.max_retries and retriable:
                    attempt += 1
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise DataError("judge_api_error", str(exc), location) from exc
            except DataError as exc:
                if exc.code == "judge_response" and attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise
            except (IndexError, TypeError, AttributeError) as exc:
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise DataError("judge_response", f"Malformed API response: {exc}", location) from exc

    def _finalize_score(self, judge_norm: float, meta: dict[str, Any] | None) -> float:
        if self.blend_heuristic_weight <= 0.0:
            return judge_norm
        heur = float(meta.get("quality_score", 0.5)) if meta else 0.5
        blended = (
            (1.0 - self.blend_heuristic_weight) * judge_norm
            + self.blend_heuristic_weight * heur
        )
        return round(max(0.0, min(1.0, blended)), 4)

    def score_batch(
        self,
        records: Sequence[DatasetRecord],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        """Score a batch of conversations and return normalized [0.0, 1.0] quality scores."""
        total = len(records)
        if total == 0:
            self.last_results = []
            self.last_stats = {
                "model": self.model,
                "total": 0,
                "scored": 0,
                "cached": 0,
                "errors": 0,
                "mean_score": 0.0,
            }
            if self.details_path is not None:
                write_judge_details([], self.details_path)
            return []

        meta_list: list[dict[str, Any]] = (
            list(metadata) if metadata is not None else [{} for _ in range(total)]
        )
        cache = self._load_cache()
        results: list[JudgeResult | None] = [None] * total
        pending: list[tuple[int, DatasetRecord, dict[str, Any], str, str]] = []
        cached_hits = 0

        for idx, (rec, meta) in enumerate(zip(records, meta_list)):
            rendered = self._render_input(rec, meta)
            ckey = self._cache_key(rendered)
            hit = cache.get(ckey)
            if hit is not None:
                raw_score = float(hit["raw_score"])
                norm = normalize_score(raw_score, self.scale_min, self.scale_max)
                final_score = self._finalize_score(norm, meta)
                results[idx] = JudgeResult(
                    record_id=rec.record_id,
                    quality_score=final_score,
                    raw_score=raw_score,
                    criteria_scores=dict(hit.get("criteria_scores") or {}),
                    reason=str(hit.get("reason") or ""),
                    model=self.model,
                    cached=True,
                )
                cached_hits += 1
            else:
                pending.append((idx, rec, meta, rendered, ckey))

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

            def _score_one(
                item: tuple[int, DatasetRecord, dict[str, Any], str, str],
            ) -> tuple[int, JudgeResult]:
                idx, rec, meta, rendered, ckey = item
                try:
                    raw_score, crit_scores, reason = self._call_judge(
                        client, rendered, rec.source_location
                    )
                    norm = normalize_score(raw_score, self.scale_min, self.scale_max)
                    final_score = self._finalize_score(norm, meta)
                    res = JudgeResult(
                        record_id=rec.record_id,
                        quality_score=final_score,
                        raw_score=round(raw_score, 4),
                        criteria_scores=crit_scores,
                        reason=reason,
                        model=self.model,
                        cached=False,
                    )
                    if cache_fh is not None:
                        entry = {
                            "cache_key": ckey,
                            "record_id": rec.record_id,
                            "raw_score": res.raw_score,
                            "criteria_scores": crit_scores,
                            "reason": reason,
                            "model": self.model,
                        }
                        with cache_lock:
                            cache_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                            cache_fh.flush()
                    return idx, res
                except DataError as exc:
                    if self.on_error == "raise":
                        raise
                    fb = (
                        self.fallback_score
                        if self.fallback_score is not None
                        else float(meta.get("quality_score", 0.5))
                    )
                    return idx, JudgeResult(
                        record_id=rec.record_id,
                        quality_score=round(max(0.0, min(1.0, fb)), 4),
                        raw_score=None,
                        criteria_scores={},
                        reason="",
                        model=self.model,
                        cached=False,
                        error=f"{exc.code}: {exc}",
                    )

            def _record(idx: int, res: JudgeResult, pbar: ProgressBar) -> None:
                nonlocal errors, scored_fresh
                results[idx] = res
                if res.error:
                    errors += 1
                else:
                    scored_fresh += 1
                pbar.update(1, note=f"cached={cached_hits:,} err={errors:,}")

            with ProgressBar("score (openai-judge)", total=total, enabled=self.progress) as pbar:
                if cached_hits:
                    pbar.update(cached_hits, note=f"cached={cached_hits:,}")
                if self.workers == 1 or len(pending) <= 1:
                    for item in pending:
                        idx, res = _score_one(item)
                        _record(idx, res, pbar)
                else:
                    with ThreadPoolExecutor(max_workers=self.workers) as pool:
                        futures = [pool.submit(_score_one, item) for item in pending]
                        for fut in as_completed(futures):
                            idx, res = fut.result()
                            _record(idx, res, pbar)
        finally:
            if cache_fh is not None:
                cache_fh.close()
            if owned_client and hasattr(client, "close"):
                client.close()

        final_results = [r for r in results if r is not None]
        scores = [r.quality_score for r in final_results]
        self.last_results = final_results
        self.last_stats = {
            "model": self.model,
            "total": total,
            "scored": scored_fresh,
            "cached": cached_hits,
            "errors": errors,
            "mean_score": round(sum(scores) / max(1, len(scores)), 4),
        }
        if self.details_path is not None:
            write_judge_details(final_results, self.details_path)
        return scores


register_plugin("scorer", "openai-judge", OpenAIJudgeScorer)
register_plugin("scorer", "llm-judge", OpenAIJudgeScorer)
