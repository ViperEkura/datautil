"""OpenAI-compatible tool-calling & chat client with rate limiting, retries, and budget tracking."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import threading
import time
from typing import Any, Sequence

from openai import APIError, OpenAI

from datautil.common.errors import DataError
from datautil.conversation.synth.config import BudgetConfig, ModelEndpointConfig

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class BudgetExhaustedError(DataError):
    """Raised when configured request or token budget is reached."""


class BudgetTracker:
    """Thread-safe atomic request and token counter with hard budget cutoffs."""

    def __init__(self, budget: BudgetConfig) -> None:
        self.budget = budget
        self._lock = threading.Lock()
        self.requests = 0
        self.prompt_tokens = 0
        self.cached_prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0

    def reserve_request(self) -> None:
        with self._lock:
            if self.budget.max_requests is not None and self.requests >= self.budget.max_requests:
                raise BudgetExhaustedError(
                    "budget_exhausted",
                    f"Reached budget.max_requests={self.budget.max_requests}",
                )
            if (
                self.budget.max_total_tokens is not None
                and self.total_tokens >= self.budget.max_total_tokens
            ):
                raise BudgetExhaustedError(
                    "budget_exhausted",
                    f"Reached budget.max_total_tokens={self.budget.max_total_tokens}",
                )
            self.requests += 1

    def record_usage(self, usage: Any) -> None:
        if usage is None:
            return

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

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

    def is_exhausted(self) -> bool:
        with self._lock:
            if self.budget.max_requests is not None and self.requests >= self.budget.max_requests:
                return True
            if (
                self.budget.max_total_tokens is not None
                and self.total_tokens >= self.budget.max_total_tokens
            ):
                return True
            return False

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "requests": self.requests,
                "prompt_tokens": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
            }


class _RateLimiter:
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


@dataclass(frozen=True)
class AssistantTurn:
    """Normalized assistant turn extracted from an OpenAI chat completion."""

    content: str
    reasoning_content: str | None
    tool_calls: tuple[dict[str, Any], ...]


def _resolve_api_key(cfg: ModelEndpointConfig) -> str:
    if cfg.api_key:
        return cfg.api_key
    if cfg.api_key_env:
        val = os.environ.get(cfg.api_key_env, "")
        if not val:
            raise DataError("missing_api_key", f"Environment variable {cfg.api_key_env} is not set")
        return val
    return os.environ.get("DATAUTIL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"


def split_reasoning_and_content(
    content: str | None, reasoning_content: str | None
) -> tuple[str, str | None]:
    """Extract canonical (content, reasoning_content) from field or inline <think> tags."""
    raw_content = (content or "").strip()
    raw_reason = (reasoning_content or "").strip() if reasoning_content else ""
    if raw_reason:
        cleaned = _THINK_TAG_RE.sub("", raw_content).strip() if "<think>" in raw_content.lower() else raw_content
        return cleaned, raw_reason
    if "<think>" in raw_content.lower():
        blocks = [b.strip() for b in _THINK_TAG_RE.findall(raw_content) if b.strip()]
        if blocks:
            cleaned = _THINK_TAG_RE.sub("", raw_content).strip()
            return cleaned, "\n\n".join(blocks)
    return raw_content, None


def _parse_json_object(text: str) -> dict[str, Any]:
    candidates = [text]
    for match in _CODE_FENCE_RE.finditer(text):
        candidates.insert(0, match.group(1))
    decoder = json.JSONDecoder()
    for cand in candidates:
        s = _THINK_TAG_RE.sub("", cand).strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = 0
        while True:
            brace = s.find("{", pos)
            if brace == -1:
                break
            try:
                obj, end = decoder.raw_decode(s, brace)
                if isinstance(obj, dict):
                    return obj
                pos = end
            except json.JSONDecodeError:
                pos = brace + 1
    raise DataError("synth_response_parse", f"Could not parse JSON object from response: {text[:160]!r}")


def _extract_tool_calls(message: Any) -> list[dict[str, Any]]:
    raw_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    if not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        fn = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
        if fn is None:
            continue
        cid = (call.get("id") if isinstance(call, dict) else getattr(call, "id", None)) or f"call_{idx + 1}"
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
        args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")
        if isinstance(args, dict):
            args_str = json.dumps(args, ensure_ascii=False)
        else:
            args_str = str(args or "{}")
        if name:
            out.append({"id": str(cid), "name": str(name), "arguments": args_str})
    return out


class OpenAIToolClient:
    """Thin OpenAI SDK wrapper supporting forced tool-call filling and native chat turns."""

    def __init__(
        self,
        config: ModelEndpointConfig,
        *,
        budget: BudgetTracker,
        injected_client: Any | None = None,
    ) -> None:
        self.config = config
        self.budget = budget
        self._injected = injected_client
        self._limiter = _RateLimiter(config.rpm)
        self._api_key = None if injected_client is not None else _resolve_api_key(config)
        self._client: Any = None

    def __enter__(self) -> "OpenAIToolClient":
        self._client = (
            self._injected
            if self._injected is not None
            else OpenAI(
                api_key=self._api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
                max_retries=0,
            )
        )
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        if self._injected is None and self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None

    def _create_raw(self, body: dict[str, Any]) -> Any:
        attempt = 0
        while True:
            self.budget.reserve_request()
            self._limiter.wait()
            try:
                resp = self._client.chat.completions.create(**body)
                self.budget.record_usage(getattr(resp, "usage", None))
                return resp
            except BudgetExhaustedError:
                raise
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                retriable = status is None or status in {408, 409, 429} or status >= 500
                if attempt < self.config.max_retries and retriable:
                    attempt += 1
                    time.sleep(self.config.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise DataError("synth_api_error", str(exc)) from exc

    def call_tool(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tool_schema: dict[str, Any],
        tool_name: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Force the LLM to invoke ``tool_name`` and return parsed JSON arguments."""
        body: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature if temperature is None else float(temperature),
            "max_tokens": self.config.max_tokens if max_tokens is None else int(max_tokens),
            "messages": list(messages),
            "tools": [tool_schema],
            "tool_choice": {"type": "function", "function": {"name": tool_name}},
        }
        if self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort
        if self.config.extra_body:
            body["extra_body"] = self.config.extra_body

        parse_attempt = 0
        while True:
            resp = self._create_raw(body)
            try:
                msg = resp.choices[0].message
                calls = _extract_tool_calls(msg)
                payload: str | None = None
                for c in calls:
                    if c["name"] == tool_name:
                        payload = c["arguments"]
                        break
                if payload is None and calls:
                    payload = calls[0]["arguments"]
                if not payload:
                    payload = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
                if not payload:
                    raise DataError("synth_response_parse", f"Empty tool response for {tool_name}")
                return _parse_json_object(payload)
            except DataError as exc:
                if exc.code == "synth_response_parse" and parse_attempt < self.config.max_retries:
                    parse_attempt += 1
                    continue
                raise

    def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AssistantTurn:
        """Execute a native chat completion capturing reasoning_content/reasoning and tool_calls."""
        body: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature if temperature is None else float(temperature),
            "max_tokens": self.config.max_tokens if max_tokens is None else int(max_tokens),
            "messages": list(messages),
        }
        if tools:
            body["tools"] = list(tools)
        if self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort
        if self.config.extra_body:
            body["extra_body"] = self.config.extra_body

        resp = self._create_raw(body)
        msg = resp.choices[0].message
        if isinstance(msg, dict):
            raw_content = msg.get("content")
            raw_reason = msg.get("reasoning_content") or msg.get("reasoning")
        else:
            raw_content = getattr(msg, "content", None)
            raw_reason = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        content, reasoning = split_reasoning_and_content(raw_content, raw_reason)
        calls = tuple(_extract_tool_calls(msg))
        return AssistantTurn(content=content, reasoning_content=reasoning, tool_calls=calls)
