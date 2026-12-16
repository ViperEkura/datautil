"""``pretrain`` command: corpus build and staged Parquet index modes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.common.errors import DataError
from datautil.pretrain.runner import run_recipe


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    if args.mode == "index":
        from datautil.pretrain.staged.run import run as run_manifest_index

        if (
            args.candidate_cap < 1
            or args.workers < 1
            or args.max_files < 0
            or args.stop_after_tasks < 0
            or not 1 <= args.shards <= 256
        ):
            raise DataError(
                "invalid_argument", "Index numeric options must be positive or zero"
            )
        index_args = argparse.Namespace(**vars(args))
        index_args.manifest = Path(args.manifest)
        index_args.output = Path(args.output)
        try:
            result = run_manifest_index(index_args)
        except RuntimeError as exc:
            raise DataError("pretrain_index", str(exc)) from exc
        rows = sum(item["rows"] for item in result["categories"].values())
        kept = sum(item["kept"] for item in result["categories"].values())
        summary = {
            "status": result["status"],
            "rows": rows,
            "kept": kept,
            "output": str(args.output),
            "status_file": str(index_args.output / "status.json"),
        }
        emit_report(args, outcome, summary, mode="index")
        return 0
    result = run_recipe(args.config)
    emit_report(args, outcome, result, mode="build")
    return 0
