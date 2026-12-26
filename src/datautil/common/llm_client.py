"""Shared OpenAI-compatible credentials, rate limiting, usage tracking, and retry helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable, TypeVar

from openai import APIError

from datautil.common.errors import DataError

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff retry policy for OpenAI-compatible HTTP calls."""

    max_retries: int = 3
    retry_backoff: float = 1.0
    retriable_statuses: frozenset[int] = frozenset({408, 409, 429})

    def is_retriable_api_error(self, exc: APIError) -> bool:
        status = getattr(exc, "status_code", None)
        return status is None or status in self.retriable_statuses or status >= 500

    def delay_for(self, attempt: int) -> float:
        return self.retry_backoff * (2 ** max(0, attempt - 1))


class RateLimiter:
    """Thread-safe requests-per-minute (RPM) pacer."""

    def __init__(self, rpm: float | None) -> None:
        self._interval = (60.0 / rpm) if (rpm is not None and rpm > 0) else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_time - now)
            self._next_time = max(now, self._next_time) + self._interval
        if sleep_for > 0.0:
            time.sleep(sleep_for)


class UsageCounter:
    """Thread-safe token & request accumulator supporting prompt caching and reasoning tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.prompt_tokens = 0
        self.cached_prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0

    def increment_requests(self) -> int:
        with self._lock:
            self.requests += 1
            return self.requests

    def record_usage(self, usage: Any) -> None:
        if usage is None:
            return

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

        pt = int(_get(usage, "prompt_tokens") or 0)
        ct = int(_get(usage, "completion_tokens") or 0)
        tt = int(_get(usage, "total_tokens") or 0)
        if tt == 0 and (pt or ct):
            tt = pt + ct
        cached = int(_get(usage, "prompt_cache_hit_tokens") or 0)
        if cached == 0:
            p_details = _get(usage, "prompt_tokens_details")
            if p_details is not None:
                cached = int(_get(p_details, "cached_tokens") or 0)
        c_details = _get(usage, "completion_tokens_details")
        rt = int(_get(c_details, "reasoning_tokens") or 0) if c_details is not None else 0
        with self._lock:
            self.prompt_tokens += pt
            self.cached_prompt_tokens += cached
            self.completion_tokens += ct
            self.reasoning_tokens += rt
            self.total_tokens += tt

    def cache_hit_rate(self) -> float:
        with self._lock:
            return round(self.cached_prompt_tokens / self.prompt_tokens, 4) if self.prompt_tokens > 0 else 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            hit_rate = round(self.cached_prompt_tokens / self.prompt_tokens, 4) if self.prompt_tokens > 0 else 0.0
            return {
                "requests": self.requests,
                "prompt_tokens": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "prompt_cache_hit_rate": hit_rate,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
            }


def resolve_api_key(
    *,
    api_key: str | None = None,
    api_key_env: str | None = None,
    has_injected_client: bool = False,
) -> str | None:
    """Resolve an OpenAI-compatible API key from explicit value, named env var, or defaults."""
    if has_injected_client:
        return None
    if api_key is not None and str(api_key).strip():
        return str(api_key).strip()
    if api_key_env:
        val = os.environ.get(str(api_key_env), "")
        if not val:
            raise DataError("missing_api_key", f"Environment variable {api_key_env} is not set")
        return val
    return os.environ.get("DATAUTIL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"


def resolve_openai_endpoint(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    has_injected_client: bool = False,
    missing_model_hint: str = "OpenAI client requires options.model or DATAUTIL_MODEL",
) -> tuple[str, str, str | None]:
    """Resolve canonical ``(model, base_url, api_key)`` for OpenAI-compatible endpoints."""
    resolved_model = model or os.environ.get("DATAUTIL_MODEL")
    if not resolved_model or not str(resolved_model).strip():
        raise DataError("missing_model", missing_model_hint)
    resolved_url = str(
        base_url
        or os.environ.get("DATAUTIL_API_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    resolved_key = resolve_api_key(
        api_key=api_key,
        api_key_env=api_key_env,
        has_injected_client=has_injected_client,
    )
    return str(resolved_model).strip(), resolved_url, resolved_key


def call_with_retry(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    api_error_code: str,
    response_error_code: str | None = None,
    location: str = "",
    rate_limiter: RateLimiter | None = None,
    before_attempt: Callable[[], None] | None = None,
    on_api_error: Callable[[APIError], bool] | None = None,
    retry_data_error_codes: frozenset[str] = frozenset(),
) -> T:
    """Execute an OpenAI-compatible request callable with unified retry, backoff, and error mapping."""
    attempt = 0
    while True:
        if before_attempt is not None:
            before_attempt()
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            return fn()
        except APIError as exc:
            if on_api_error is not None and on_api_error(exc):
                continue
            if attempt < policy.max_retries and policy.is_retriable_api_error(exc):
                attempt += 1
                time.sleep(policy.delay_for(attempt))
                continue
            raise DataError(api_error_code, str(exc), location) from exc
        except DataError as exc:
            if exc.code in retry_data_error_codes and attempt < policy.max_retries:
                attempt += 1
                time.sleep(policy.delay_for(attempt))
                continue
            raise
        except (IndexError, TypeError, AttributeError) as exc:
            if response_error_code is None:
                raise
            if attempt < policy.max_retries:
                attempt += 1
                time.sleep(policy.delay_for(attempt))
                continue
            raise DataError(response_error_code, f"Malformed API response: {exc}", location) from exc
