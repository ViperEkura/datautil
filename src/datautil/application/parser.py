"""Canonical CLI parser: ten top-level commands, no legacy aliases."""

from __future__ import annotations

import argparse

from datautil import __version__
from datautil.common.storage import STORAGE_BACKENDS
from datautil.conversation.cleaning import BUILTIN_RULE_PRESETS
from datautil.conversation.text import TextScope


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


class CommandParser(argparse.ArgumentParser):
    """Validate cross-option requirements after argparse parsing."""

    def parse_args(self, args=None, namespace=None):  # type: ignore[override]
        parsed = super().parse_args(args, namespace)
        self._validate(parsed)
        return parsed

    def _validate(self, args: argparse.Namespace) -> None:
        if args.command == "convert":
            if args.formats:
                if args.detect or args.input is not None or args.output is not None:
                    self.error(
                        "--formats cannot be combined with INPUT, -o/--output, or --detect"
                    )
                args.mode = "formats"
                return
            if args.detect:
                if args.input is None:
                    self.error("--detect requires INPUT")
                if args.output is not None:
                    self.error("--detect cannot be combined with -o/--output")
                args.mode = "detect"
                return
            if args.sample is not None:
                self.error("--sample is only valid with --detect")
            if args.input is None:
                self.error("convert requires INPUT (or pass --formats)")
            if args.output is None:
                self.error("convert requires -o/--output (or pass --detect)")
            args.mode = "convert"
            return
        if args.command == "dedup":
            if args.scan and args.apply:
                self.error("--scan cannot be combined with --apply")
            if args.apply and args.groups_out:
                self.error("--groups-out cannot be combined with --apply")
            if args.scan and args.groups_out:
                self.error("--groups-out cannot be combined with --scan")
            args.action = "apply" if args.apply else "scan" if args.scan else "run"
            return
        if args.command == "label":
            if args.stats:
                if (
                    args.output is not None
                    or args.sample is not None
                    or args.all
                    or args.model is not None
                    or args.labels is not None
                    or args.resume
                ):
                    self.error(
                        "--stats cannot be combined with classification options (-o, --sample, --all, --model, --labels, --resume)"
                    )
                args.mode = "stats"
                return
            if args.by is not None:
                self.error("--by requires --stats")
            if args.output is None:
                self.error("label requires -o/--output (or pass --stats)")
            if args.sample is None and not args.all:
                self.error("label requires --sample N or --all (or pass --stats)")
            args.mode = "classify"
            return


def build_parser() -> argparse.ArgumentParser:
    parser = CommandParser(
        prog="datautil",
        description="Inspect, clean, deduplicate, and prepare conversation and pretraining datasets",
    )
    parser.add_argument("--version", action="version", version=__version__)
    root = parser.add_subparsers(required=True, parser_class=argparse.ArgumentParser)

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
    check.add_argument("--json", action="store_true", help="Print the full JSON report to stdout")
    check.add_argument("--report")
    _add_profile_option(check)
    check.set_defaults(command="check")

    convert = root.add_parser(
        "convert",
        help="Convert storage/record formats, detect structure, or list formats",
        description="Convert between JSON, JSONL, Parquet, and conversation/document record formats. Use --detect to probe a file or --formats to list available formats.",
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
        dest="input_container",
        choices=["auto", *STORAGE_BACKENDS],
        default="auto",
    )
    convert.add_argument(
        "--output-storage",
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
        "--formats",
        action="store_true",
        help="List supported storage backends and record formats",
    )
    convert.add_argument("--report")
    _add_profile_option(convert)
    convert.set_defaults(command="convert")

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
    clean.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for rule evaluation (default 1)",
    )
    clean.add_argument("--report")
    _add_profile_option(clean)
    clean.set_defaults(command="clean")

    dedup = root.add_parser(
        "dedup",
        help="Deduplicate conversations (or scan/apply reviewed groups)",
        description="Find and remove exact or near-duplicate conversations. Use --scan to write candidate groups, or --apply to remove records from reviewed groups.",
    )
    dedup.add_argument("input")
    dedup.add_argument("-o", "--output", required=True)
    dedup.add_argument("--from", dest="source_format")
    dedup.add_argument("--threshold", type=float, default=0.8)
    dedup.add_argument(
        "--scope",
        choices=[item.value for item in TextScope],
        default=TextScope.CONVERSATION.value,
        help="Compare the full conversation, only user messages, prompt text, prompt text without system messages, or assistant responses",
    )
    dedup.add_argument("--keep", choices=["first"], default="first")
    dedup.add_argument(
        "--mode",
        choices=["auto", "exact", "near"],
        default="auto",
        help="Dedup algorithm; auto uses exact for threshold 1.0, otherwise near",
    )
    dedup.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for exact and near dedup (default 1)",
    )
    dedup.add_argument(
        "--scan",
        action="store_true",
        help="Write candidate duplicate groups JSONL to OUTPUT instead of removing records",
    )
    dedup.add_argument(
        "--apply",
        metavar="GROUPS",
        help="Apply a reviewed groups JSONL file to INPUT",
    )
    dedup.add_argument(
        "--groups-out",
        metavar="GROUPS",
        help="Also save candidate duplicate groups JSONL during a one-step run",
    )
    dedup.add_argument("--report")
    _add_profile_option(dedup)
    dedup.set_defaults(command="dedup")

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
        "--workers",
        type=int,
        default=1,
        help="Worker processes for screening (default 1)",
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
    label.add_argument(
        "--type",
        dest="scheme",
        choices=["subject", "usage"],
        default="subject",
        help="Label by subject or use of the assistant",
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
    pretrain_build.set_defaults(command="pretrain", mode="build")

    pretrain_index = pretrain_sub.add_parser(
        "index",
        help="Build a compact, resumable multi-worker Parquet keep index",
    )
    _add_pretrain_index_options(pretrain_index)
    pretrain_index.set_defaults(command="pretrain", mode="index")

    run = root.add_parser(
        "run",
        help="Execute a reproducible YAML workflow",
        description="Validate and execute a multi-step YAML pipeline.",
    )
    run.add_argument("pipeline")
    run.set_defaults(command="run")

    return parser

