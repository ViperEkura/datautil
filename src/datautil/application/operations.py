"""Canonical application operations.

Each top-level CLI command maps to exactly one Operation. Sub-behaviors are
selected with options (for example ``pretrain build`` vs ``pretrain index``)
rather than additional operation names.
"""

from __future__ import annotations

from enum import Enum


class Operation(str, Enum):
    CHECK = "check"
    CONVERT = "convert"
    CLEAN = "clean"
    DEDUP = "dedup"
    DECONTAM = "decontam"
    SAMPLE = "sample"
    SPLIT = "split"
    LABEL = "label"
    PRETRAIN = "pretrain"
    RUN = "run"


# Commands that a YAML pipeline may orchestrate. Pretraining and pipelines
# themselves stay outside the conversation workflow runner.
PIPELINE_OPERATIONS = frozenset(
    {
        Operation.CHECK,
        Operation.CONVERT,
        Operation.CLEAN,
        Operation.DEDUP,
        Operation.DECONTAM,
        Operation.SAMPLE,
        Operation.SPLIT,
        Operation.LABEL,
    }
)


def resolve_operation(value: str) -> Operation:
    try:
        return Operation(value)
    except ValueError as exc:
        raise ValueError(f"Unknown command: {value}") from exc
