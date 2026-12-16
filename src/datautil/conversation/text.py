from __future__ import annotations

import json

from datautil.conversation.model import DatasetRecord


def _arguments_text(arguments: object) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)


def _text(record: DatasetRecord, scope: str = "conversation") -> str | None:
    if scope == "user":
        messages = [
            message.content
            for message in record.conversation.messages
            if message.role == "user" and message.content.strip()
        ]
        return (
            "\n".join("user:" + content for content in messages) if messages else None
        )
    if scope == "prompt":
        messages = [
            message.content
            for message in record.conversation.messages
            if message.role != "assistant" and message.content.strip()
        ]
        return (
            "\n".join("prompt:" + content for content in messages) if messages else None
        )
    if scope == "response":
        parts = []
        for message in record.conversation.messages:
            if message.role != "assistant":
                continue
            if message.content.strip():
                parts.append("assistant:" + message.content)
            if message.thinking:
                parts.append("thinking:" + message.thinking)
            for call in message.tool_calls:
                parts.append(
                    "tool:" + call.name + ":" + _arguments_text(call.arguments)
                )
        return "\n".join(parts) if parts else None
    chunks = []
    for message in record.conversation.messages:
        chunks.append(message.role + ":" + message.content)
        for call in message.tool_calls:
            chunks.append(
                "tool:" + call.name + ":" + _arguments_text(call.arguments)
            )
    return "\n".join(chunks)
