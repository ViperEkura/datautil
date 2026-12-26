"""OpenAI-compatible tool-calling & chat client backed by shared retry/rate-limit/usage primitives."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Sequence

from openai import OpenAI

from datautil.common.errors import DataError
from datautil.common.llm_client import (
    RateLimiter,
    RetryPolicy,
    UsageCounter,
    call_with_retry,
    resolve_api_key,
)
from datautil.conversation.synth.config import BudgetConfig, ModelEndpointConfig

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class BudgetExhaustedError(DataError):
    """Raised when configured request or token budget is reached."""


class BudgetTracker(UsageCounter):
    """Thread-safe atomic request and token counter with hard budget cutoffs."""

    def __init__(self, budget: BudgetConfig) -> None:
        super().__init__()
        self.budget = budget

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


@dataclass(frozen=True)
class AssistantTurn:
    """Normalized assistant turn extracted from an OpenAI chat completion."""

    content: str
    reasoning_content: str | None
    tool_calls: tuple[dict[str, Any], ...]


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
        args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args or "{}")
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
        self._limiter = RateLimiter(config.rpm)
        self._retry = RetryPolicy(max_retries=config.max_retries, retry_backoff=config.retry_backoff)
        self._api_key = resolve_api_key(
            api_key=config.api_key,
            api_key_env=config.api_key_env,
            has_injected_client=injected_client is not None,
        )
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
        def _invoke() -> Any:
            resp = self._client.chat.completions.create(**body)
            self.budget.record_usage(getattr(resp, "usage", None))
            return resp

        return call_with_retry(
            _invoke,
            policy=self._retry,
            api_error_code="synth_api_error",
            rate_limiter=self._limiter,
            before_attempt=self.budget.reserve_request,
        )

    def _base_body(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature if temperature is None else float(temperature),
            "max_tokens": self.config.max_tokens if max_tokens is None else int(max_tokens),
            "messages": list(messages),
        }
        if self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort
        if self.config.send_prompt_cache_key and prompt_cache_key:
            body["prompt_cache_key"] = prompt_cache_key
        if self.config.extra_body:
            body["extra_body"] = self.config.extra_body
        return body

    def call_tool(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tool_schema: dict[str, Any],
        tool_name: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        """Force the LLM to invoke ``tool_name`` and return parsed JSON arguments."""
        body = self._base_body(
            messages, temperature=temperature, max_tokens=max_tokens, prompt_cache_key=prompt_cache_key
        )
        body["tools"] = [tool_schema]
        body["tool_choice"] = {"type": "function", "function": {"name": tool_name}}

        parse_attempt = 0
        while True:
            resp = self._create_raw(body)
            try:
                msg = resp.choices[0].message
                calls = _extract_tool_calls(msg)
                payload: str | None = next((c["arguments"] for c in calls if c["name"] == tool_name), None)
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
        prompt_cache_key: str | None = None,
    ) -> AssistantTurn:
        """Execute a native chat completion capturing reasoning_content/reasoning and tool_calls."""
        body = self._base_body(
            messages, temperature=temperature, max_tokens=max_tokens, prompt_cache_key=prompt_cache_key
        )
        if tools:
            body["tools"] = list(tools)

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
