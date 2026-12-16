"""Concise primary CLI parser with backward-compatible legacy command support."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Sequence

from datautil import __version__
from datautil.application.routing import route_argv
from datautil.common.storage import STORAGE_BACKENDS
from datautil.conversation.transform import BUILTIN_RULE_PRESETS


def _add_profile_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format-config",
        action="append",
        default=[],
        metavar="YAML",
        help="Load a custom record-format profile; repeatable",
    )


def _add_repetition_thresholds(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-dup-line-ratio", type=float, default=0.30)
    parser.add_argument("--max-dup-paragraph-ratio", type=float, default=0.30)
    parser.add_argument("--max-dup-ngram-ratio", type=float, default=0.25)
    parser.add_argument("--max-tail-dup-ngram-ratio", type=float, default=0.35)
    parser.add_argument("--min-compression-ratio", type=float, default=0.20)
    parser.add_argument("--max-repeated-tool-calls", type=int, default=2)


def _add_pretrain_index_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest", required=True, help="Input Parquet manifest JSON"
    )
    parser.add_argument(
        "--output", required=True, help="Persistent output directory"
    )
    parser.add_argument("--profile", choices=["astrai-100b"], required=True)
    parser.add_argument("--candidate-cap", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--stop-after-tasks", type=int, default=0)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument(
        "--stop-after-groups",
        type=int,
        default=0,
        help="Deprecated alias for --stop-after-tasks in staged runs",
    )


def _build_legacy_parser() -> argparse.ArgumentParser:
    """Parser for legacy grouped/flat aliases (format/analyze/prepare/pipeline)."""
    parser = argparse.ArgumentParser(
        prog="datautil",
        description="Legacy command group aliases (prefer top-level commands; see datautil --help)",
    )
    root = parser.add_subparsers(required=True, parser_class=argparse.ArgumentParser)

    # format list | detect
    fmt = root.add_parser("format", help="Legacy format group")
    fmt_sub = fmt.add_subparsers(required=True)

    fmt_list = fmt_sub.add_parser("list", help="List supported record formats")
    _add_profile_option(fmt_list)
    fmt_list.set_defaults(command="formats")

    fmt_detect = fmt_sub.add_parser("detect", help="Detect input structure")
    fmt_detect.add_argument("input")
    fmt_detect.add_argument("--sample", type=int, default=100)
    fmt_detect.add_argument(
        "--input-storage",
        "--input-container",
        dest="input_container",
        choices=["auto", *STORAGE_BACKENDS],
        default="auto",
    )
    _add_profile_option(fmt_detect)
    fmt_detect.set_defaults(command="detect")

    # analyze inspect | validate | summary | repetition | labels | classify
    analyze = root.add_parser("analyze", help="Legacy analyze group")
    analyze_sub = analyze.add_subparsers(required=True)

    inspect_p = analyze_sub.add_parser(
        "inspect", help="Summarize conversation records and issues"
    )
    inspect_p.add_argument("input")
    inspect_p.add_argument("--sample", type=int, default=1000)
    inspect_p.add_argument("--from", dest="source_format")
    _add_profile_option(inspect_p)
    inspect_p.set_defaults(command="inspect")

    validate_p = analyze_sub.add_parser(
        "validate", help="Validate conversation source and target compatibility"
    )
    validate_p.add_argument("input")
    validate_p.add_argument("--from", dest="source_format")
    validate_p.add_argument("--to", dest="target_format")
    validate_p.add_argument("--max-errors", type=int, default=1000, metavar="N")
    validate_p.add_argument("--report")
    _add_profile_option(validate_p)
    validate_p.set_defaults(command="validate")

    summary_p = analyze_sub.add_parser(
        "summary", help="Summarize conversations, thinking, and tool chains"
    )
    summary_p.add_argument("input")
    summary_p.add_argument("-o", "--output")
    summary_p.add_argument("--from", dest="source_format")
    summary_p.add_argument("--report")
    summary_p.add_argument("--json", action="store_true")
    _add_profile_option(summary_p)
    summary_p.set_defaults(command="analyze")

    rep_p = analyze_sub.add_parser(
        "repetition",
        help="Detect intra-sample repetition, trailing loops, truncation, and tool loops",
    )
    rep_p.add_argument("input")
    rep_p.add_argument("-o", "--output")
    rep_p.add_argument("--from", dest="source_format")
    _add_repetition_thresholds(rep_p)
    rep_p.add_argument("--report")
    _add_profile_option(rep_p)
    rep_p.set_defaults(command="repetition")

    labels_p = analyze_sub.add_parser(
        "labels", help="Summarize existing label artifacts without model calls"
    )
    labels_p.add_argument("input")
    labels_p.add_argument("--by", choices=["domain", "usage_topic"])
    labels_p.add_argument("--report")
    labels_p.set_defaults(command="stats")

    classify_p = analyze_sub.add_parser(
        "classify", help="Label conversations using an external model"
    )
    classify_p.add_argument("input")
    classify_p.add_argument("-o", "--output", required=True)
    classify_p.add_argument("--from", dest="source_format")
    sampling = classify_p.add_mutually_exclusive_group(required=True)
    sampling.add_argument("--sample", type=int)
    sampling.add_argument("--all", action="store_true")
    classify_p.add_argument("--seed", type=int, default=42)
    classify_p.add_argument("--labels", metavar="YAML")
    classify_p.add_argument("--taxonomy", dest="labels", help=argparse.SUPPRESS)
    classify_p.add_argument(
        "--type", dest="scheme", choices=["subject", "usage"], default="subject"
    )
    classify_p.add_argument(
        "--scheme", dest="scheme", choices=["subject", "usage"], help=argparse.SUPPRESS
    )
    classify_p.add_argument(
        "--base-url",
        default=os.environ.get("DATAUTIL_API_BASE_URL", "https://api.openai.com/v1"),
    )
    classify_p.add_argument("--model", default=os.environ.get("DATAUTIL_MODEL"))
    classify_p.add_argument("--api-key-env", default="DATAUTIL_API_KEY")
    classify_p.add_argument("--workers", type=int, default=1)
    classify_p.add_argument("--max-retries", type=int, default=0)
    classify_p.add_argument("--resume", action="store_true")
    classify_p.add_argument("--report")
    _add_profile_option(classify_p)
    classify_p.set_defaults(command="classify")

    # prepare dedup scan | apply
    prep = root.add_parser("prepare", help="Legacy prepare group")
    prep_sub = prep.add_subparsers(required=True)
    dedup = prep_sub.add_parser("dedup", help="Legacy dedup subcommands")
    dedup_sub = dedup.add_subparsers(required=True)

    scan_p = dedup_sub.add_parser(
        "scan", help="Write conversation duplicate candidate groups"
    )
    scan_p.add_argument("input")
    scan_p.add_argument("-o", "--output", required=True)
    scan_p.add_argument("--from", dest="source_format")
    scan_p.add_argument("--threshold", type=float, default=0.8)
    scan_p.add_argument(
        "--scope",
        choices=["conversation", "user", "prompt", "response"],
        default="conversation",
    )
    scan_p.add_argument("--report")
    _add_profile_option(scan_p)
    scan_p.set_defaults(command="dedup", dedup_command="scan")

    apply_p = dedup_sub.add_parser(
        "apply", help="Remove conversation duplicates in reviewed groups"
    )
    apply_p.add_argument("input")
    apply_p.add_argument("--groups", required=True)
    apply_p.add_argument("-o", "--output", required=True)
    apply_p.add_argument("--from", dest="source_format")
    apply_p.add_argument("--keep", choices=["first"], required=True)
    apply_p.add_argument("--report")
    _add_profile_option(apply_p)
    apply_p.set_defaults(command="dedup", dedup_command="apply")

    # pipeline --help fallback
    pipe = root.add_parser("pipeline", help="Legacy pipeline group (use 'datautil run')")
    pipe_sub = pipe.add_subparsers(required=True)
    pipe_run = pipe_sub.add_parser("run", help="Run a YAML pipeline")
    pipe_run.add_argument("pipeline")
    pipe_run.set_defaults(command="run")

    return parser


def _normalize_primary_namespace(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    cmd = args.command

    if cmd == "convert":
        if args.list_formats:
            if args.detect or args.input is not None or args.output is not None:
                parser.error(
                    "--list-formats cannot be combined with INPUT, -o/--output, or --detect"
                )
            return argparse.Namespace(
                command="formats",
                format_config=args.format_config,
            )
        if args.detect:
            if args.input is None:
                parser.error("--detect requires INPUT")
            if args.output is not None:
                parser.error("--detect cannot be combined with -o/--output")
            return argparse.Namespace(
                command="detect",
                input=args.input,
                sample=100 if args.sample is None else args.sample,
                input_container=args.input_container,
                format_config=args.format_config,
            )
        if args.sample is not None:
            parser.error("--sample is only valid with --detect")
        if args.input is None:
            parser.error("convert requires INPUT (or pass --list-formats)")
        if args.output is None:
            parser.error("convert requires -o/--output (or pass --detect)")
        return argparse.Namespace(
            command="convert",
            input=args.input,
            output=args.output,
            source_format=args.source_format,
            target_format=args.target_format,
            input_container=args.input_container,
            output_container=args.output_container,
            on_error=args.on_error,
            dry_run=args.dry_run,
            report=args.report,
            format_config=args.format_config,
        )

    if cmd == "dedup":
        if args.scan_only and args.apply_groups:
            parser.error("--scan-only cannot be combined with --apply-groups")
        if args.scan_only:
            if args.groups_out:
                parser.error("--groups-out cannot be combined with --scan-only")
            return argparse.Namespace(
                command="dedup",
                dedup_command="scan",
                input=args.input,
                output=args.output,
                source_format=args.source_format,
                threshold=args.threshold,
                scope=args.scope,
                report=args.report,
                format_config=args.format_config,
            )
        if args.apply_groups:
            if args.groups_out:
                parser.error("--groups-out cannot be combined with --apply-groups")
            return argparse.Namespace(
                command="dedup",
                dedup_command="apply",
                input=args.input,
                groups=args.apply_groups,
                output=args.output,
                source_format=args.source_format,
                keep=args.keep,
                report=args.report,
                format_config=args.format_config,
            )
        return argparse.Namespace(
            command="dedup",
            dedup_command="run",
            input=args.input,
            output=args.output,
            source_format=args.source_format,
            threshold=args.threshold,
            scope=args.scope,
            keep=args.keep,
            groups_out=args.groups_out,
            report=args.report,
            format_config=args.format_config,
        )

    if cmd == "label":
        if args.stats:
            if (
                args.output is not None
                or args.sample is not None
                or args.all
                or args.model is not None
                or args.labels is not None
                or args.resume
            ):
                parser.error(
                    "--stats cannot be combined with classification options (-o, --sample, --all, --model, --labels, --resume)"
                )
            return argparse.Namespace(
                command="stats",
                input=args.input,
                by=args.by,
                report=args.report,
            )
        if args.by is not None:
            parser.error("--by requires --stats")
        if args.output is None:
            parser.error("label requires -o/--output (or pass --stats)")
        if args.sample is None and not args.all:
            parser.error("label requires --sample N or --all (or pass --stats)")
        return argparse.Namespace(
            command="classify",
            input=args.input,
            output=args.output,
            source_format=args.source_format,
            sample=args.sample,
            all=args.all,
            seed=args.seed,
            labels=args.labels,
            scheme=args.scheme,
            base_url=args.base_url
            or os.environ.get("DATAUTIL_API_BASE_URL", "https://api.openai.com/v1"),
            model=args.model or os.environ.get("DATAUTIL_MODEL"),
            api_key_env=args.api_key_env,
            workers=args.workers,
            max_retries=args.max_retries,
            resume=args.resume,
            report=args.report,
            format_config=args.format_config,
        )

    return args


class CommandParser(argparse.ArgumentParser):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._legacy_parser: Optional[argparse.ArgumentParser] = None

    def parse_args(
        self,
        args: Optional[Sequence[str]] = None,
        namespace: Optional[argparse.Namespace] = None,
    ) -> argparse.Namespace:
        values = sys.argv[1:] if args is None else args
        is_legacy, routed = route_argv(values)
        if is_legacy:
            if self._legacy_parser is None:
                self._legacy_parser = _build_legacy_parser()
            return self._legacy_parser.parse_args(routed, namespace)
        parsed = super().parse_args(routed, namespace)
        return _normalize_primary_namespace(self, parsed)


def _parser() -> argparse.ArgumentParser:
    parser = CommandParser(
        prog="datautil",
        description="Inspect, clean, deduplicate, and prepare conversation and pretraining datasets",
        epilog="Legacy grouped commands (format/analyze/prepare/pipeline) remain supported aliases.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    root = parser.add_subparsers(required=True, parser_class=argparse.ArgumentParser)

    # 1. check
    check = root.add_parser(
        "check",
        help="Validate, summarize, and check intra-sample repetition in one pass",
        description="Run structural validation, conversation statistics, and intra-sample repetition diagnostics in one streaming pass.",
    )
    check.add_argument("input")
    check.add_argument("--from", dest="source_format")
    check.add_argument("--to", dest="target_format")
    check.add_argument(
        "--only",
        metavar="SECTIONS",
        help="Comma-separated subset of: validate,summary,repetition (default: all)",
    )
    check.add_argument(
        "--sample", type=int, metavar="N", help="Check only the first N records"
    )
    check.add_argument(
        "--max-errors",
        type=int,
        default=1000,
        metavar="N",
        help="Maximum validation issue details to retain (default 1000)",
    )
    _add_repetition_thresholds(check)
    check.add_argument(
        "-o",
        "--output",
        help="Write flagged repetition records (or per-record summary with --only summary) to JSONL",
    )
    check.add_argument(
        "--json", action="store_true", help="Print the full JSON report to stdout"
    )
    check.add_argument("--report")
    _add_profile_option(check)
    check.set_defaults(command="check")

    # 2. convert (includes --detect and --list-formats)
    convert = root.add_parser(
        "convert",
        help="Convert storage/record formats, detect structure, or list formats",
        description="Convert between JSON, JSONL, Parquet, and conversation/document record formats. Use --detect to probe a file or --list-formats to list available formats.",
    )
    convert.add_argument("input", nargs="?")
    convert.add_argument("-o", "--output")
    convert.add_argument("--from", dest="source_format")
    convert.add_argument(
        "--to",
        dest="target_format",
        help="Target record format; omit both --from and --to for storage-only conversion",
    )
    convert.add_argument(
        "--input-storage",
        "--input-container",
        dest="input_container",
        choices=["auto", *STORAGE_BACKENDS],
        default="auto",
    )
    convert.add_argument(
        "--output-storage",
        "--output-container",
        dest="output_container",
        choices=["auto", *STORAGE_BACKENDS],
        default="auto",
    )
    convert.add_argument("--on-error", choices=["fail", "skip"], default="fail")
    convert.add_argument("--dry-run", action="store_true")
    convert.add_argument(
        "--detect",
        action="store_true",
        help="Detect storage backend and record format without writing output",
    )
    convert.add_argument(
        "--sample", type=int, metavar="N", help="Sample size for --detect (default 100)"
    )
    convert.add_argument(
        "--list-formats",
        action="store_true",
        help="List supported storage backends and record formats",
    )
    convert.add_argument("--report")
    _add_profile_option(convert)
    convert.set_defaults(command="convert")

    # 3. clean
    clean = root.add_parser(
        "clean",
        help="Clean and filter conversations with YAML rules or built-in presets",
        description="Apply ordered cleaning and filtering rules (including intra-sample repetition and truncation guards) to conversations.",
    )
    clean.add_argument("input")
    clean.add_argument("-o", "--output", required=True)
    clean.add_argument("--from", dest="source_format")
    rule_source = clean.add_mutually_exclusive_group(required=True)
    rule_source.add_argument("--rules", metavar="YAML")
    rule_source.add_argument(
        "--preset",
        choices=sorted(BUILTIN_RULE_PRESETS),
        help="Use a built-in cleaning rule preset",
    )
    rule_source.add_argument("--rules-json", help=argparse.SUPPRESS)
    clean.add_argument("--report")
    _add_profile_option(clean)
    clean.set_defaults(command="clean")

    # 4. dedup
    dedup = root.add_parser(
        "dedup",
        help="Deduplicate conversations in one step (or scan/apply groups)",
        description="Find and remove exact and near-duplicate conversations in one step, or split into --scan-only and --apply-groups for review.",
    )
    dedup.add_argument("input")
    dedup.add_argument("-o", "--output", required=True)
    dedup.add_argument("--from", dest="source_format")
    dedup.add_argument("--threshold", type=float, default=0.8)
    dedup.add_argument(
        "--scope",
        choices=["conversation", "user", "prompt", "response"],
        default="conversation",
        help="Compare the full conversation, only user messages, non-assistant prompt text, or assistant response text",
    )
    dedup.add_argument("--keep", choices=["first"], default="first")
    dedup.add_argument(
        "--scan-only",
        action="store_true",
        help="Write candidate duplicate groups JSONL to OUTPUT instead of removing records",
    )
    dedup.add_argument(
        "--apply-groups",
        metavar="GROUPS",
        help="Apply a previously reviewed groups JSONL file to INPUT",
    )
    dedup.add_argument(
        "--groups-out",
        metavar="GROUPS",
        help="Also save candidate duplicate groups JSONL during one-step dedup",
    )
    dedup.add_argument("--report")
    _add_profile_option(dedup)
    dedup.set_defaults(command="dedup")

    # 5. decontam
    decontam = root.add_parser(
        "decontam",
        help="Remove conversations overlapping protected evaluation references",
        description="Screen conversations against evaluation reference files using exact, normalized, alphanumeric, and configurable window-overlap fingerprints.",
    )
    decontam.add_argument("input")
    decontam.add_argument("-o", "--output", required=True)
    decontam.add_argument("--from", dest="source_format")
    decontam.add_argument(
        "--references",
        nargs="+",
        required=True,
        metavar="PATH",
        help="Reference files or directories; one benchmark per file",
    )
    decontam.add_argument(
        "--window",
        type=int,
        default=64,
        help="Window length in characters for overlap screening (default 64, minimum 8)",
    )
    decontam.add_argument(
        "--min-reference-chars",
        type=int,
        default=8,
        help="Ignore reference strings shorter than this (default 8)",
    )
    decontam.add_argument(
        "--max-matches",
        type=int,
        default=100,
        help="Retain at most N match details in the report (default 100)",
    )
    decontam.add_argument("--report")
    _add_profile_option(decontam)
    decontam.set_defaults(command="decontam")

    # 6. sample
    sample = root.add_parser(
        "sample",
        help="Select a deterministic conversation sample",
        description="Select a reproducible conversation sample using a fixed seed.",
    )
    sample.add_argument("input")
    sample.add_argument("-o", "--output", required=True)
    sample.add_argument("--from", dest="source_format")
    sample.add_argument("--count", type=int, required=True)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--report")
    _add_profile_option(sample)
    sample.set_defaults(command="sample")

    # 6. split
    split = root.add_parser(
        "split",
        help="Split conversations into train and test datasets",
        description="Create deterministic train and test splits, optionally keeping duplicate groups in one partition.",
    )
    split.add_argument("input")
    split.add_argument("--train", required=True)
    split.add_argument("--test", required=True)
    split.add_argument("--from", dest="source_format")
    split.add_argument("--groups")
    split.add_argument("--test-ratio", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--report")
    _add_profile_option(split)
    split.set_defaults(command="split")

    # 7. label (classify + --stats)
    label = root.add_parser(
        "label",
        help="Label conversations via an external model, or summarize labels (--stats)",
        description="Assign subject or usage labels through an OpenAI-compatible API, or summarize existing label files with --stats.",
    )
    label.add_argument("input")
    label.add_argument("-o", "--output")
    label.add_argument(
        "--stats",
        action="store_true",
        help="Summarize an existing labels JSONL file without making model calls",
    )
    label.add_argument(
        "--by",
        choices=["domain", "usage_topic"],
        help="Label field for --stats; inferred when unambiguous",
    )
    label.add_argument("--from", dest="source_format")
    sampling = label.add_mutually_exclusive_group()
    sampling.add_argument("--sample", type=int)
    sampling.add_argument("--all", action="store_true")
    label.add_argument("--seed", type=int, default=42)
    label.add_argument(
        "--labels", metavar="YAML", help="Custom label names and descriptions"
    )
    label.add_argument("--taxonomy", dest="labels", help=argparse.SUPPRESS)
    label.add_argument(
        "--type",
        dest="scheme",
        choices=["subject", "usage"],
        default="subject",
        help="Label by subject or use of the assistant",
    )
    label.add_argument(
        "--scheme", dest="scheme", choices=["subject", "usage"], help=argparse.SUPPRESS
    )
    label.add_argument("--base-url", default=None)
    label.add_argument(
        "--model",
        default=None,
        help="OpenAI-compatible model ID; or set DATAUTIL_MODEL",
    )
    label.add_argument("--api-key-env", default="DATAUTIL_API_KEY")
    label.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent classification requests (default 1)",
    )
    label.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Retries on transient API errors with exponential backoff (default 0)",
    )
    label.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing classified records in OUTPUT and append incrementally",
    )
    label.add_argument("--report")
    _add_profile_option(label)
    label.set_defaults(command="label")

    # 8. pretrain (build | index)
    pretrain = root.add_parser(
        "pretrain",
        help="Build pretraining corpora or resumable Parquet dedup indexes",
        description="Pretraining corpus commands.",
    )
    pretrain_sub = pretrain.add_subparsers(required=True)

    pretrain_build = pretrain_sub.add_parser(
        "build",
        help="Map, filter, deduplicate, and mix pretraining documents from a YAML recipe",
    )
    pretrain_build.add_argument("config", metavar="YAML")
    pretrain_build.set_defaults(command="pretrain", pretrain_command="run")

    pretrain_index = pretrain_sub.add_parser(
        "index",
        help="Build a compact, resumable multi-worker Parquet keep index",
    )
    _add_pretrain_index_options(pretrain_index)
    pretrain_index.set_defaults(command="pretrain", pretrain_command="index")

    # 9. run
    run = root.add_parser(
        "run",
        help="Execute a reproducible YAML workflow",
        description="Validate and execute a multi-step YAML pipeline.",
    )
    run.add_argument("pipeline")
    run.set_defaults(command="run")

    return parser
