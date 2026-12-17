"""Command registry and execution entry point."""

from __future__ import annotations

import argparse
from typing import Any, Callable

from datautil.application.commands import (
    check,
    clean,
    convert,
    decontam,
    dedup,
    label,
    pretrain,
    run as run_command,
    sample,
    split,
)
from datautil.application.datasets import RecordFormats, load_dataset_profiles
from datautil.application.operations import Operation
from datautil.application.results import CommandResult, CommandSpec
from datautil.common.errors import DataError
from datautil.conversation.formats import use_profiles

HANDLERS = {
    Operation.CHECK: check.run,
    Operation.CONVERT: convert.run,
    Operation.CLEAN: clean.run,
    Operation.DEDUP: dedup.run,
    Operation.DECONTAM: decontam.run,
    Operation.SAMPLE: sample.run,
    Operation.SPLIT: split.run,
    Operation.LABEL: label.run,
    Operation.PRETRAIN: pretrain.run,
    Operation.RUN: run_command.run,
}


def _normalize(args: argparse.Namespace) -> None:
    if args.command == "convert" and not getattr(args, "mode", None):
        if getattr(args, "formats", False):
            args.mode = "formats"
        elif getattr(args, "detect", False):
            args.mode = "detect"
        else:
            args.mode = "convert"
    if args.command == "dedup" and not getattr(args, "action", None):
        if getattr(args, "apply", None):
            args.action = "apply"
        elif getattr(args, "scan", False):
            args.action = "scan"
        else:
            args.action = "run"
    if args.command == "label" and not getattr(args, "mode", None):
        args.mode = "stats" if getattr(args, "stats", False) else "classify"
    if args.command == "pretrain" and not getattr(args, "mode", None):
        args.mode = "build"


def execute(
    spec: CommandSpec, on_step: Callable[[CommandResult], None] | None = None
) -> CommandResult:
    try:
        operation = Operation(spec.name)
    except ValueError as exc:
        raise DataError("invalid_command", "Unknown command: " + spec.name) from exc
    args = argparse.Namespace(**dict(spec.options))
    args.command = operation.value
    _normalize(args)
    outcome = CommandResult(0, {}, {}, {})
    profiles = load_dataset_profiles(getattr(args, "format_config", []))
    formats = RecordFormats(profiles or [])
    with use_profiles(
        [profile for profile in profiles if profile.record_kind == "conversation"]
    ):
        outcome.exit_code = HANDLERS[operation](
            args, outcome, formats, profiles, on_step
        )
    for key in ("output", "train", "test"):
        value = getattr(args, key, None)
        if value and not (operation is Operation.CHECK and key == "output"):
            outcome.datasets[key] = str(value)
    if getattr(args, "report", None):
        outcome.reports["report"] = args.report
    if operation is Operation.CHECK and getattr(args, "output", None):
        outcome.reports["output"] = args.output
    return outcome
