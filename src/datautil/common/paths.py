"""Shared dotted-path accessors and non-mutating field-omission helpers."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from datautil.common.errors import DataError

_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


def split_path(
    path: Any,
    error_code: str = "invalid_profile",
    location: str = "",
) -> tuple[str, ...]:
    if not isinstance(path, str) or not path:
        raise DataError(error_code, f"Invalid field path {path!r}", location)
    parts = tuple(path.split("."))
    if any(not _SEGMENT.fullmatch(part) for part in parts):
        raise DataError(error_code, f"Invalid field path {path!r}", location)
    return parts


def check_no_overlap(
    paths: Iterable[str],
    error_code: str = "invalid_profile",
    message_prefix: str = "Overlapping field paths",
    location: str = "",
) -> None:
    items = list(paths)
    for index, left in enumerate(items):
        for right in items[index + 1 :]:
            if (
                left == right
                or left.startswith(right + ".")
                or right.startswith(left + ".")
            ):
                raise DataError(
                    error_code,
                    f"{message_prefix}: {left!r} and {right!r}",
                    location,
                )


def get_parts(value: Mapping[str, Any], parts: tuple[str, ...], default: Any = None) -> Any:
    current: Any = value
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_parts(
    value: dict[str, Any],
    parts: tuple[str, ...],
    content: Any,
    *,
    path: str = "",
    container_error_code: str = "invalid_profile",
    conflict_error_code: str = "metadata_conflict",
    copy_on_write: bool = False,
) -> None:
    current = value
    for part in parts[:-1]:
        child = current.get(part)
        if child is None and part not in current:
            child = {}
            current[part] = child
        elif not isinstance(child, dict):
            raise DataError(
                container_error_code,
                f"Output path {path or '.'.join(parts)!r} conflicts with existing data",
            )
        elif copy_on_write:
            child = dict(child)
            current[part] = child
        current = child
    leaf = parts[-1]
    if leaf in current and current[leaf] != content:
        raise DataError(
            conflict_error_code,
            f"Output path {path or '.'.join(parts)!r} conflicts with existing metadata",
        )
    current[leaf] = content


def build_path_tree(paths: Iterable[tuple[str, ...]]) -> dict[str, Any]:
    """Compile dotted field paths into a nested trie; None leaf means omit whole subtree."""
    root: dict[str, Any] = {}
    for parts in paths:
        node = root
        for part in parts[:-1]:
            child = node.get(part)
            if child is None and part in node:
                break
            if child is None:
                child = {}
                node[part] = child
            node = child
        else:
            node[parts[-1]] = None
    return root


def omit_tree(
    value: dict[str, Any],
    tree: dict[str, Any],
    *,
    prune_empty: bool = True,
) -> dict[str, Any]:
    """Return a shallow copy of ``value`` omitting paths in ``tree`` without deepcopy."""
    if not tree:
        return dict(value)
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key not in tree:
            result[key] = item
            continue
        sub = tree[key]
        if sub is None:
            continue
        if isinstance(item, dict):
            cleaned = omit_tree(item, sub, prune_empty=prune_empty)
            if cleaned or not prune_empty:
                result[key] = cleaned
        else:
            result[key] = item
    return result


def unmapped_top_keys(value: dict[str, Any], tree: dict[str, Any]) -> list[str]:
    """Return sorted top-level keys of ``value`` that still have unmapped content."""
    remaining: list[str] = []
    for key, item in value.items():
        if key not in tree:
            remaining.append(key)
            continue
        sub = tree[key]
        if sub is None:
            continue
        if isinstance(item, dict):
            if _has_unmapped(item, sub):
                remaining.append(key)
        else:
            remaining.append(key)
    remaining.sort()
    return remaining


def _has_unmapped(value: dict[str, Any], tree: dict[str, Any]) -> bool:
    for key, item in value.items():
        if key not in tree:
            return True
        sub = tree[key]
        if sub is None:
            continue
        if isinstance(item, dict):
            if _has_unmapped(item, sub):
                return True
        else:
            return True
    return False
