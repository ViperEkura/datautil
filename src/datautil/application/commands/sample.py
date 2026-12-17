"""``sample`` command: deterministic record sampling."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.conversation.sampling import sample_file


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    result = sample_file(
        args.input, args.output, args.source_format, args.count, args.seed
    )
    emit_report(args, outcome, result)
    return 0
