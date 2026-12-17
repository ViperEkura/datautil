"""Declarative JSON record mappings, including ClickHouse JSONEachRow exports.

Profiles describe the shape of one logical record. They do not execute Python,
SQL, JSONPath, templates, or arbitrary expressions from YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from datautil.common.errors import DataError
from datautil.common.paths import (
    build_path_tree,
    check_no_overlap,
    get_parts,
    omit_tree,
    set_parts,
    split_path,
    unmapped_top_keys,
)
from datautil.conversation.formats import _id
from datautil.conversation.model import Conversation, DatasetRecord, Message, ToolCall

_NAME = re.compile(r"^[a-z][a-z0-9-]*$")
_CANONICAL_ROLES = {"system", "developer", "user", "assistant", "tool"}


class YamlFormatAdapter:
    record_kind = "conversation"

    @property
    def label_heading(self) -> str:
        return "Source roles" if self.layout == "messages" else "Mapped fields"

    def display_label(self, role: str) -> str:
        if self.layout == "messages":
            return self.inverse_roles.get(role, role)
        return self.fields.get(
            {"system": "system", "user": "prompt", "assistant": "completion"}.get(
                role, ""
            ),
            role,
        )

    def __init__(self, config: dict[str, Any], path: str) -> None:
        self.path = path
        if not isinstance(config, dict) or config.get("version") != 1:
            raise DataError("invalid_profile", "Profile needs version: 1", path)
        allowed_options = {
            "version",
            "name",
            "container",
            "layout",
            "fields",
            "role_map",
            "ignore_message_fields",
        }
        if unknown := set(config) - allowed_options:
            raise DataError(
                "invalid_profile", f"Unknown profile options: {sorted(unknown)}", path
            )
        self.name = config.get("name")
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise DataError(
                "invalid_profile",
                "Profile name must use lowercase letters, digits, and hyphens",
                path,
            )
        self.layout = config.get("layout")
        if self.layout not in {"messages", "pair"}:
            raise DataError("invalid_profile", "layout must be messages or pair", path)
        container = config.get("container", "jsonl")
        if container == "JSONEachRow":
            container = "jsonl"
        if container not in {"json", "jsonl"}:
            raise DataError(
                "invalid_profile", "container must be json, jsonl, or JSONEachRow", path
            )
        self.container = container
        self.storage_hint = container if "container" in config else None
        self.fields = config.get("fields")
        if not isinstance(self.fields, dict):
            raise DataError("invalid_profile", "fields must be a mapping", path)
        required = (
            {"messages", "role", "content"}
            if self.layout == "messages"
            else {"prompt", "completion"}
        )
        if not required <= self.fields.keys():
            raise DataError(
                "invalid_profile",
                f"Missing fields: {sorted(required - self.fields.keys())}",
                path,
            )
        allowed = required | (
            {"id", "tool_calls", "tool_call_id", "name", "thinking"}
            if self.layout == "messages"
            else {"id", "system", "thinking"}
        )
        if unknown := set(self.fields) - allowed:
            raise DataError(
                "invalid_profile", f"Unknown fields: {sorted(unknown)}", path
            )
        self._parts: dict[str, tuple[str, ...]] = {
            key: split_path(field_path, "invalid_profile", path)
            for key, field_path in self.fields.items()
        }
        root_field_keys = [
            key
            for key in ("id", "messages", "prompt", "completion", "system")
            if key in self.fields
        ]
        if self.layout == "pair" and "thinking" in self.fields:
            root_field_keys.append("thinking")
        root_fields = [self.fields[key] for key in root_field_keys]
        message_field_keys = (
            [
                key
                for key in (
                    "role",
                    "content",
                    "tool_calls",
                    "tool_call_id",
                    "name",
                    "thinking",
                )
                if key in self.fields
            ]
            if self.layout == "messages"
            else []
        )
        message_fields = [self.fields[key] for key in message_field_keys]
        for paths in (root_fields, message_fields):
            check_no_overlap(paths, "invalid_profile", "Overlapping field paths", path)
        role_map = config.get("role_map", {})
        if self.layout == "pair" and role_map:
            raise DataError(
                "invalid_profile", "role_map is only valid for messages layout", path
            )
        if not isinstance(role_map, dict) or any(
            not isinstance(key, str) or value not in _CANONICAL_ROLES
            for key, value in role_map.items()
        ):
            raise DataError(
                "invalid_profile",
                "role_map must map source roles to canonical roles",
                path,
            )
        if len(set(role_map.values())) != len(role_map):
            raise DataError(
                "invalid_profile",
                "role_map must be one-to-one for reversible export",
                path,
            )
        self.role_map: dict[str, str] = role_map
        self.inverse_roles = {value: key for key, value in role_map.items()}
        ignored = config.get("ignore_message_fields", [])
        if not isinstance(ignored, list) or any(
            not isinstance(item, str) for item in ignored
        ):
            raise DataError(
                "invalid_profile", "ignore_message_fields must be a list of paths", path
            )
        ignored_parts = [split_path(item, "invalid_profile", path) for item in ignored]
        self.ignored_message_fields = ignored
        self._root_omit_tree = build_path_tree(
            self._parts[key] for key in root_field_keys
        )
        self._msg_mapped_tree = build_path_tree(
            [self._parts[key] for key in message_field_keys] + ignored_parts
        )

    def matches(self, raw: Any) -> bool:
        if not isinstance(raw, dict):
            return False
        if self.layout == "pair":
            return isinstance(
                get_parts(raw, self._parts["prompt"]), str
            ) and isinstance(get_parts(raw, self._parts["completion"]), str)
        messages = get_parts(raw, self._parts["messages"])
        return (
            isinstance(messages, list)
            and bool(messages)
            and isinstance(messages[0], dict)
            and isinstance(get_parts(messages[0], self._parts["role"]), str)
        )

    def parse(self, raw: Any, location: str) -> DatasetRecord:
        if not isinstance(raw, dict):
            raise DataError("invalid_structure", "Expected a JSON object", location)
        parts = self._parts
        ident = get_parts(raw, parts["id"]) if "id" in parts else None
        record_id = str(ident) if ident is not None else _id(raw, location)
        if self.layout == "pair":
            prompt = get_parts(raw, parts["prompt"])
            completion = get_parts(raw, parts["completion"])
            system = get_parts(raw, parts["system"]) if "system" in parts else None
            thinking = (
                get_parts(raw, parts["thinking"]) if "thinking" in parts else None
            )
            if (
                not isinstance(prompt, str)
                or not isinstance(completion, str)
                or (system is not None and not isinstance(system, str))
                or (thinking is not None and not isinstance(thinking, str))
            ):
                raise DataError(
                    "invalid_structure", "Pair fields must contain text", location
                )
            messages = ([Message("system", system)] if system else []) + [
                Message("user", prompt),
                Message("assistant", completion, reasoning_content=thinking),
            ]
        else:
            source_messages = get_parts(raw, parts["messages"])
            if not isinstance(source_messages, list):
                raise DataError(
                    "invalid_structure",
                    "Configured messages path must contain an array",
                    location,
                )
            role_parts = parts["role"]
            content_parts = parts["content"]
            tool_calls_parts = parts.get("tool_calls")
            tool_call_id_parts = parts.get("tool_call_id")
            name_parts = parts.get("name")
            thinking_parts = parts.get("thinking")
            role_map = self.role_map
            msg_tree = self._msg_mapped_tree
            messages = []
            for index, source in enumerate(source_messages):
                if not isinstance(source, dict):
                    raise DataError(
                        "invalid_message",
                        f"messages[{index}] must be an object",
                        location,
                    )
                role_value = get_parts(source, role_parts)
                content = get_parts(source, content_parts)
                role = role_map.get(role_value, role_value)
                if role not in _CANONICAL_ROLES or not isinstance(content, str):
                    raise DataError(
                        "invalid_message",
                        f"messages[{index}] has invalid role or content",
                        location,
                    )
                calls = (
                    get_parts(source, tool_calls_parts, [])
                    if tool_calls_parts is not None
                    else []
                )
                if not isinstance(calls, list):
                    raise DataError(
                        "invalid_tool_call",
                        f"messages[{index}] tool_calls must be an array",
                        location,
                    )
                parsed_calls = []
                for call in calls:
                    function = call.get("function") if isinstance(call, dict) else None
                    if not isinstance(function, dict) or not (
                        isinstance(call.get("id"), str)
                        and isinstance(function.get("name"), str)
                        and (
                            isinstance(function.get("arguments"), str)
                            or isinstance(function.get("arguments"), dict)
                        )
                    ):
                        raise DataError(
                            "invalid_tool_call",
                            f"messages[{index}] has invalid tool call",
                            location,
                        )
                    parsed_calls.append(
                        ToolCall(call["id"], function["name"], function["arguments"])
                    )
                call_id = (
                    get_parts(source, tool_call_id_parts)
                    if tool_call_id_parts is not None
                    else None
                )
                name = get_parts(source, name_parts) if name_parts is not None else None
                thinking = (
                    get_parts(source, thinking_parts)
                    if thinking_parts is not None
                    else None
                )
                if call_id is not None and not isinstance(call_id, str):
                    raise DataError(
                        "invalid_tool_call",
                        f"messages[{index}] tool_call_id must be text",
                        location,
                    )
                if thinking is not None and not isinstance(thinking, str):
                    raise DataError(
                        "invalid_content",
                        f"messages[{index}] thinking must be text",
                        location,
                    )
                remaining = unmapped_top_keys(source, msg_tree)
                if remaining:
                    raise DataError(
                        "unmapped_message_fields",
                        f"messages[{index}] has unmapped fields: {remaining}",
                        location,
                    )
                messages.append(
                    Message(role, content, tuple(parsed_calls), call_id, name, thinking)
                )
        extra = omit_tree(raw, self._root_omit_tree, prune_empty=True)
        return DatasetRecord(record_id, Conversation(tuple(messages)), location, extra)

    def serialize(self, record: DatasetRecord) -> dict[str, Any]:
        output = {
            key: value
            for key, value in record.metadata.items()
            if not key.startswith("_alpaca_")
        }
        parts = self._parts
        fields = self.fields
        if "id" in parts:
            set_parts(
                output,
                parts["id"],
                record.record_id,
                path=fields["id"],
                copy_on_write=True,
            )
        messages = record.conversation.messages
        if self.layout == "pair":
            system = None
            if len(messages) == 3 and messages[0].role == "system":
                if messages[0].reasoning_content is not None:
                    raise DataError(
                        "lossy_conversion",
                        "Pair layout cannot represent thinking on a system message",
                        record.source_location,
                    )
                system = messages[0].content
                messages = messages[1:]
            if (
                len(messages) != 2
                or [item.role for item in messages] != ["user", "assistant"]
                or any(item.tool_calls or item.tool_call_id for item in messages)
                or messages[0].reasoning_content is not None
            ):
                raise DataError(
                    "lossy_conversion",
                    "Pair layout needs one user and one assistant message, without tools",
                    record.source_location,
                )
            if system is not None:
                if "system" not in parts:
                    raise DataError(
                        "lossy_conversion",
                        "Profile has no system field",
                        record.source_location,
                    )
                set_parts(
                    output,
                    parts["system"],
                    system,
                    path=fields["system"],
                    copy_on_write=True,
                )
            set_parts(
                output,
                parts["prompt"],
                messages[0].content,
                path=fields["prompt"],
                copy_on_write=True,
            )
            set_parts(
                output,
                parts["completion"],
                messages[1].content,
                path=fields["completion"],
                copy_on_write=True,
            )
            if messages[1].reasoning_content is not None:
                if "thinking" not in parts:
                    raise DataError(
                        "lossy_conversion",
                        "Profile has no thinking field",
                        record.source_location,
                    )
                set_parts(
                    output,
                    parts["thinking"],
                    messages[1].reasoning_content,
                    path=fields["thinking"],
                    copy_on_write=True,
                )
        else:
            role_parts = parts["role"]
            content_parts = parts["content"]
            role_path = fields["role"]
            content_path = fields["content"]
            inverse_roles = self.inverse_roles
            encoded = []
            for message in messages:
                item: dict[str, Any] = {}
                role = inverse_roles.get(message.role, message.role)
                set_parts(item, role_parts, role, path=role_path)
                set_parts(item, content_parts, message.content, path=content_path)
                if message.tool_calls:
                    if "tool_calls" not in parts:
                        raise DataError(
                            "lossy_conversion",
                            "Profile has no tool_calls field",
                            record.source_location,
                        )
                    set_parts(
                        item,
                        parts["tool_calls"],
                        [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                },
                            }
                            for call in message.tool_calls
                        ],
                        path=fields["tool_calls"],
                    )
                if message.tool_call_id:
                    if "tool_call_id" not in parts:
                        raise DataError(
                            "lossy_conversion",
                            "Profile has no tool_call_id field",
                            record.source_location,
                        )
                    set_parts(
                        item,
                        parts["tool_call_id"],
                        message.tool_call_id,
                        path=fields["tool_call_id"],
                    )
                if message.name:
                    if "name" not in parts:
                        raise DataError(
                            "lossy_conversion",
                            "Profile has no name field",
                            record.source_location,
                        )
                    set_parts(item, parts["name"], message.name, path=fields["name"])
                if message.reasoning_content is not None:
                    if "thinking" not in parts:
                        raise DataError(
                            "lossy_conversion",
                            "Profile has no thinking field",
                            record.source_location,
                        )
                    set_parts(
                        item,
                        parts["thinking"],
                        message.reasoning_content,
                        path=fields["thinking"],
                    )
                encoded.append(item)
            set_parts(
                output,
                parts["messages"],
                encoded,
                path=fields["messages"],
                copy_on_write=True,
            )
        return output


def load_profiles(paths: list[str]) -> list[YamlFormatAdapter]:
    profiles = []
    for path in paths:
        try:
            config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise DataError("invalid_profile", str(exc), path) from exc
        profiles.append(YamlFormatAdapter(config, path))
    names = [profile.name for profile in profiles]
    if len(names) != len(set(names)):
        raise DataError("invalid_profile", "Duplicate profile names in --format-config")
    return profiles
