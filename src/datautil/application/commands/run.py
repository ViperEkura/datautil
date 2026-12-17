"""``run`` command: execute a YAML pipeline."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.reports import make_report
from datautil.application.results import CommandResult


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    from datautil.application.pipeline import PipelineRunner

    pipeline = PipelineRunner().run(args.pipeline, on_step=on_step)
    outcome.datasets.update(pipeline.datasets)
    outcome.reports.update(pipeline.reports)
    outcome.messages.extend(pipeline.messages)
    outcome.summary = make_report(
        args,
        {"datasets": dict(pipeline.datasets), "reports": dict(pipeline.reports)},
    )
    return 0
