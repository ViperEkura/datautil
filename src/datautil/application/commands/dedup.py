"""``dedup`` command: run, scan, or apply duplicate groups."""

from __future__ import annotations

import argparse
import tempfile
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.common.errors import DataError
from datautil.common.index import DiskIndex
from datautil.common.storage import output_writer
from datautil.conversation.dedup import dedup_apply_file, dedup_file, dedup_scan
from datautil.conversation.reader import read_records, replayable_input, source_format


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    action = getattr(args, "action", "run")
    if getattr(args, "workers", 1) < 1:
        raise DataError("invalid_argument", "workers must be positive")
    if action == "scan":
        stats: dict[str, Any] = {}
        with (
            replayable_input(args.input) as replay,
            tempfile.TemporaryDirectory(prefix="datautil-dedup-ids-") as directory,
        ):
            source = source_format(replay, args.source_format)
            index = DiskIndex(directory)
            try:
                groups = dedup_scan(
                    read_records(
                        replay, source, id_index=index, location_alias=args.input
                    ),
                    args.threshold,
                    scope=args.scope,
                    stats=stats,
                    mode=args.mode,
                    workers=args.workers,
                )
            finally:
                index.close()
        with output_writer(args.output, "jsonl") as writer:
            for group in groups:
                writer.write(group)
        summary = {
            "group_count": len(groups),
            "output": args.output,
            "threshold": args.threshold,
            "workers": args.workers,
            **stats,
        }
        emit_report(args, outcome, summary, action=action)
        return 0
    if action == "apply":
        emit_report(
            args,
            outcome,
            dedup_apply_file(args.input, args.apply, args.output, args.source_format),
            action=action,
        )
        return 0
    summary = dedup_file(
        args.input,
        args.output,
        args.source_format,
        threshold=args.threshold,
        scope=args.scope,
        groups_output=getattr(args, "groups_out", None),
        mode=args.mode,
        workers=args.workers,
    )
    emit_report(args, outcome, summary, action=action)
    return 0
