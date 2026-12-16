"""``split`` command: deterministic train/test splitting."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.conversation.sampling import split_file


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    result = split_file(
        args.input,
        args.train,
        args.test,
        args.source_format,
        args.test_ratio,
        args.seed,
        args.groups,
    )
    emit_report(args, outcome, result)
    return 0
