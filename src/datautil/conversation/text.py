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
