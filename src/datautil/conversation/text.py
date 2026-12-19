"""Shared text projection and normalization for conversation records."""

from __future__ import annotations

import json
import unicodedata
from enum import Enum

from datautil.common.errors import DataError
from datautil.conversation.model import DatasetRecord


class TextScope(str, Enum):
    CONVERSATION = "conversation"
    USER = "user"
    PROMPT = "prompt"
    PROMPT_NO_SYSTEM = "prompt_no_system"
    RESPONSE = "response"


def normalize_text(value: str) -> str:
    """Normalize text for exact and near-duplicate comparison."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def arguments_text(arguments: object) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)


def _scope(value: str | TextScope) -> TextScope:
    try:
        return value if isinstance(value, TextScope) else TextScope(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in TextScope)
        raise DataError(
            "invalid_argument", f"scope must be one of: {choices}"
        ) from exc


def record_text(
    record: DatasetRecord, scope: str | TextScope = TextScope.CONVERSATION
) -> str | None:
    selected = _scope(scope)
    if selected is TextScope.USER:
        messages = [
            message.content
            for message in record.conversation.messages
            if message.role == "user" and message.content.strip()
        ]
        return (
            "\n".join("user:" + content for content in messages) if messages else None
        )
    if selected in (TextScope.PROMPT, TextScope.PROMPT_NO_SYSTEM):
        messages = [
            message.content
            for message in record.conversation.messages
            if message.role != "assistant"
            and not (
                selected is TextScope.PROMPT_NO_SYSTEM and message.role == "system"
            )
            and message.content.strip()
        ]
        label = "prompt:" if selected is TextScope.PROMPT else "prompt_no_system:"
        return "\n".join(label + content for content in messages) if messages else None
    if selected is TextScope.RESPONSE:
        parts = []
        for message in record.conversation.messages:
            if message.role != "assistant":
                continue
            if message.content.strip():
                parts.append("assistant:" + message.content)
            if message.reasoning_content:
                parts.append("thinking:" + message.reasoning_content)
            for call in message.tool_calls:
                parts.append("tool:" + call.name + ":" + arguments_text(call.arguments))
        return "\n".join(parts) if parts else None
    chunks = []
    for message in record.conversation.messages:
        chunks.append(message.role + ":" + message.content)
        for call in message.tool_calls:
            chunks.append("tool:" + call.name + ":" + arguments_text(call.arguments))
    return "\n".join(chunks)


import re as _re
from typing import Sequence

_INLINE_THINK_RE = _re.compile(r"<think>(.*?)</think>", _re.DOTALL)

ATOMIC_FIELDS: frozenset[str] = frozenset(
    {
        "system",
        "user",
        "user.first",
        "user.last",
        "assistant.content",
        "assistant.thinking",
        "assistant.tool_calls",
        "tool",
    }
)

SCOPE_FIELD_PRESETS: dict[TextScope, tuple[str, ...]] = {
    TextScope.CONVERSATION: (
        "system",
        "user",
        "assistant.content",
        "assistant.tool_calls",
        "tool",
    ),
    TextScope.USER: ("user",),
    TextScope.PROMPT: ("system", "user", "tool"),
    TextScope.PROMPT_NO_SYSTEM: ("user", "tool"),
    TextScope.RESPONSE: (
        "assistant.content",
        "assistant.thinking",
        "assistant.tool_calls",
    ),
}


def resolve_fields(
    *,
    fields: Sequence[str] | None = None,
    scope: str | TextScope | None = None,
) -> tuple[str, ...]:
    """Resolve explicit field list or legacy TextScope preset into atomic fields."""
    if fields is not None and scope is not None:
        raise DataError(
            "invalid_argument", "Specify either fields or scope, not both"
        )
    if fields is not None:
        if isinstance(fields, str) or not isinstance(fields, Sequence) or not fields:
            raise DataError(
                "invalid_argument", "fields must be a nonempty list of field names"
            )
        resolved: list[str] = []
        seen: set[str] = set()
        for item in fields:
            if not isinstance(item, str) or item not in ATOMIC_FIELDS:
                raise DataError(
                    "invalid_argument",
                    f"Unsupported field {item!r}; expected one of {sorted(ATOMIC_FIELDS)}",
                )
            if item not in seen:
                seen.add(item)
                resolved.append(item)
        return tuple(resolved)
    selected = _scope(scope if scope is not None else TextScope.CONVERSATION)
    return SCOPE_FIELD_PRESETS[selected]


def _extract_assistant_parts(content: str, reasoning_content: str | None) -> tuple[str, str]:
    blocks = _INLINE_THINK_RE.findall(content) if "<think>" in content else []
    thinking = (
        reasoning_content.strip()
        if reasoning_content and reasoning_content.strip()
        else ("\n\n".join(b.strip() for b in blocks if b.strip()) if blocks else "")
    )
    visible = (
        _INLINE_THINK_RE.sub("", content).strip() if blocks else content.strip()
    )
    return visible, thinking


def project_record_text(
    record: DatasetRecord,
    fields: Sequence[str] | None = None,
    *,
    scope: str | TextScope | None = None,
) -> str | None:
    """Project a conversation into normalized text using composable atomic fields."""
    selected = set(resolve_fields(fields=fields, scope=scope))
    messages = record.conversation.messages
    user_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.role == "user" and msg.content.strip()
    ]
    first_user_idx = user_indices[0] if user_indices else -1
    last_user_idx = user_indices[-1] if user_indices else -1

    parts: list[str] = []
    for idx, msg in enumerate(messages):
        role = msg.role
        if role in {"system", "developer"}:
            if "system" in selected and msg.content.strip():
                parts.append("system:" + msg.content.strip())
        elif role == "user":
            if msg.content.strip():
                include = (
                    "user" in selected
                    or ("user.first" in selected and idx == first_user_idx)
                    or ("user.last" in selected and idx == last_user_idx)
                )
                if include:
                    parts.append("user:" + msg.content.strip())
        elif role == "tool":
            if "tool" in selected and msg.content.strip():
                parts.append("tool_result:" + msg.content.strip())
        elif role == "assistant":
            visible, thinking = _extract_assistant_parts(
                msg.content, msg.reasoning_content
            )
            if "assistant.thinking" in selected and thinking:
                parts.append("thinking:" + thinking)
            if "assistant.content" in selected and visible:
                parts.append("assistant:" + visible)
            if "assistant.tool_calls" in selected:
                for call in msg.tool_calls:
                    parts.append(
                        "tool:" + call.name + ":" + arguments_text(call.arguments)
                    )
    return "\n".join(parts) if parts else None
