"""Canonical report envelope shared by all commands."""

from __future__ import annotations

import json
from typing import Any, Callable

from datautil import __version__
from datautil.application.results import CommandResult
from datautil.common.hashing import file_sha256
from datautil.common.storage import output_writer

_PARAMETER_EXCLUDES = {
    "input",
    "command",
    "report",
    "output",
    "train",
    "test",
    "rules_json",
    "json",
}


def input_hash(path: str | None) -> str | None:
    if not path or path == "-":
        return None
    return file_sha256(path)


def make_report(
    args: Any,
    summary: dict[str, Any],
    *,
    mode: str | None = None,
    action: str | None = None,
) -> dict[str, Any]:
    parameters = {
        key: value
        for key, value in vars(args).items()
        if key not in _PARAMETER_EXCLUDES and value is not None
    }
    outputs = {
        key: getattr(args, key)
        for key in ("output", "train", "test")
        if getattr(args, key, None)
    }
    result: dict[str, Any] = {
        "version": __version__,
        "command": args.command,
        "input_sha256": input_hash(args.input) if hasattr(args, "input") else None,
        "parameters": parameters,
        "outputs": outputs,
    }
    selected_mode = mode if mode is not None else getattr(args, "mode", None)
    selected_action = action if action is not None else getattr(args, "action", None)
    if selected_mode is not None:
        result["mode"] = selected_mode
    if selected_action is not None:
        result["action"] = selected_action
    result.update(summary)
    if getattr(args, "report", None):
        with output_writer(args.report, "jsonl") as writer:
            writer.write(result)
    return result


def emit_report(
    args: Any,
    outcome: CommandResult,
    summary: dict[str, Any],
    *,
    to_stdout: bool = False,
    mode: str | None = None,
    action: str | None = None,
    renderer: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    report = make_report(args, summary, mode=mode, action=action)
    outcome.summary = report
    if renderer is not None:
        rendered = renderer(report)
    else:
        rendered = json.dumps(report, ensure_ascii=False, sort_keys=True)
    outcome.messages.append(("stdout" if to_stdout else "stderr", rendered))
    return report
