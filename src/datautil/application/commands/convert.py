"""``convert`` command: storage/record conversion, detection, and format listing."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.conversion import convert, detect
from datautil.application.datasets import RecordFormats
from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.common.storage import STORAGE_BACKENDS, storage_for


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: RecordFormats | None,
    profiles: Any,
    on_step: Any = None,
) -> int:
    codecs = formats or RecordFormats([])
    if args.mode == "formats":
        summary = {
            "storage_backends": list(STORAGE_BACKENDS),
            "formats": [
                {
                    "name": name,
                    "read": True,
                    "write": True,
                    "container": "/".join(STORAGE_BACKENDS),
                    "record_kind": codec.record_kind,
                    "layout": getattr(codec.adapter, "layout", "built-in"),
                }
                for name, codec in codecs.codecs.items()
            ],
        }
        emit_report(args, outcome, summary, to_stdout=True, mode="formats")
        return 0
    if args.mode == "detect":
        container = args.input_container
        if container == "auto" and len(args.format_config) == 1:
            container = storage_for(
                args.input, "auto", getattr(profiles[0], "storage_hint", None)
            )
        result = detect(
            args.input, codecs, container, 100 if args.sample is None else args.sample
        )
        emit_report(args, outcome, result, to_stdout=True, mode="detect")
        return 0 if result["selected"] else 1
    result = convert(
        args.input,
        args.output,
        args.source_format,
        args.target_format,
        formats=codecs,
        on_error=args.on_error,
        dry_run=args.dry_run,
        input_container=args.input_container,
        output_container=args.output_container,
    )
    emit_report(args, outcome, result, mode="convert")
    return 1 if result["dropped_count"] else 0
