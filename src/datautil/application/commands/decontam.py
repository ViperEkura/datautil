"""``decontam`` command: remove benchmark-overlapping conversations."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.conversation.decontamination import decontaminate_file


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    result = decontaminate_file(
        args.input,
        args.output,
        args.references,
        source=args.source_format,
        window_chars=args.window,
        min_chars=args.min_reference_chars,
        max_matches=args.max_matches,
        workers=getattr(args, 'workers', 1),
    )
    emit_report(args, outcome, result)
    return 0
