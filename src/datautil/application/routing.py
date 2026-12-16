"""CLI spellings mapped to stable application operations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from datautil.common.errors import DataError

# Canonical CLI paths used by PipelineRunner and routing helpers.
COMMAND_PATHS: Dict[str, str] = {
    # Concise top-level commands
    "check": "check",
    "convert": "convert",
    "clean": "clean",
    "dedup": "dedup",
    "decontam": "decontam",
    "sample": "sample",
    "split": "split",
    "label": "label",
    "pretrain run": "pretrain build",
    "pretrain index": "pretrain index",
    "run": "run",
    # Legacy operations kept for backward compatibility
    "formats": "format list",
    "detect": "format detect",
    "inspect": "analyze inspect",
    "validate": "analyze validate",
    "analyze": "analyze summary",
    "repetition": "analyze repetition",
    "stats": "analyze labels",
    "classify": "analyze classify",
    "dedup scan": "prepare dedup scan",
    "dedup apply": "prepare dedup apply",
}

_ALIASES: Dict[str, str] = {
    "format convert": "convert",
    "prepare clean": "clean",
    "prepare sample": "sample",
    "prepare split": "split",
    "prepare build": "pretrain run",
    "prepare pretrain-index": "pretrain index",
    "pipeline run": "run",
    "pretrain build": "pretrain run",
    "pretrain index": "pretrain index",
    "dedup scan": "dedup scan",
    "dedup apply": "dedup apply",
}

_OPERATIONS: Dict[str, str] = {
    **{path: operation for operation, path in COMMAND_PATHS.items()},
    **_ALIASES,
}

_ANALYZE_ACTIONS = frozenset(
    {"inspect", "validate", "summary", "repetition", "labels", "classify"}
)
_LEGACY_FLAT_TO_GROUPED: Dict[str, List[str]] = {
    "formats": ["format", "list"],
    "detect": ["format", "detect"],
    "inspect": ["analyze", "inspect"],
    "validate": ["analyze", "validate"],
    "repetition": ["analyze", "repetition"],
    "stats": ["analyze", "labels"],
    "classify": ["analyze", "classify"],
}


def resolve_operation(command: str) -> str:
    """Accept concise command names, grouped command paths, or legacy spellings."""
    if command in _OPERATIONS:
        return _OPERATIONS[command]
    if command in COMMAND_PATHS:
        return command
    raise DataError("invalid_command", "Unknown command: " + command)


def route_argv(argv: Sequence[str]) -> Tuple[bool, List[str]]:
    """Route CLI argv to either the primary concise parser or the legacy alias parser.

    Returns ``(is_legacy, normalized_args)``.
    """
    args = list(argv)
    if not args:
        return False, args

    name = args[0]

    # Direct primary commands
    if name in {
        "check",
        "convert",
        "clean",
        "decontam",
        "sample",
        "split",
        "label",
        "run",
    }:
        return False, args

    if name == "dedup":
        if (
            len(args) > 1
            and args[1] in {"scan", "apply"}
            and not Path(args[1]).exists()
        ):
            return True, ["prepare", "dedup", *args[1:]]
        return False, args

    if name == "pretrain":
        if len(args) > 1 and args[1] == "run":
            return False, ["pretrain", "build", *args[2:]]
        return False, args

    # Legacy grouped commands that map 1-to-1 onto primary commands
    if name == "pipeline" and len(args) > 1 and args[1] == "run":
        return False, ["run", *args[2:]]

    if name == "format" and len(args) > 1 and args[1] == "convert":
        return False, ["convert", *args[2:]]

    if name == "prepare" and len(args) > 1:
        action = args[1]
        if action in {"clean", "sample", "split"}:
            return False, [action, *args[2:]]
        if action == "build":
            return False, ["pretrain", "build", *args[2:]]
        if action == "pretrain-index":
            return False, ["pretrain", "index", *args[2:]]
        return True, args

    # Legacy flat commands mapped onto the legacy grouped parser
    if name == "analyze":
        if len(args) > 1 and args[1] in _ANALYZE_ACTIONS | {
            "-h",
            "--help",
            "score",
            "contamination",
        }:
            return True, args
        return True, ["analyze", "summary", *args[1:]]

    if name in _LEGACY_FLAT_TO_GROUPED:
        return True, _LEGACY_FLAT_TO_GROUPED[name] + args[1:]

    if name in {"format", "pipeline"}:
        return True, args

    return False, args


def normalize_argv(argv: Sequence[str]) -> List[str]:
    """Return normalized CLI arguments for backward compatibility with callers."""
    _, normalized = route_argv(argv)
    return normalized
