"""``check`` command: validate, summarize, and detect repetition."""

from __future__ import annotations

import argparse
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.conversation.check import check_dataset, parse_check_sections
from datautil.terminal import render_check


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    sections = parse_check_sections(args.only)
    result = check_dataset(
        args.input,
        source=args.source_format,
        target=args.target_format,
        sections=sections,
        sample=args.sample,
        max_errors=args.max_errors,
        output_path=args.output,
        max_dup_line_ratio=args.max_dup_line_ratio,
        max_dup_paragraph_ratio=args.max_dup_paragraph_ratio,
        max_dup_ngram_ratio=args.max_dup_ngram_ratio,
        max_tail_dup_ngram_ratio=args.max_tail_dup_ngram_ratio,
        min_compression_ratio=args.min_compression_ratio,
        max_repeated_tool_calls=args.max_repeated_tool_calls,
    )
    renderer = None if args.json else render_check
    emit_report(
        args,
        outcome,
        result,
        to_stdout=args.output is None,
        renderer=renderer,
    )
    if "validation" in result and result["validation"]["issue_count"]:
        return 1
    return 0
