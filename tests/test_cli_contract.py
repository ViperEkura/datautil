"""Canonical CLI contract: ten operations, no legacy aliases."""

import io
import json
from contextlib import redirect_stderr

from support import DatautilTestCase, write_jsonl

from datautil.application.operations import PIPELINE_OPERATIONS, Operation
from datautil.application.parser import build_parser
from datautil.cli import main
from datautil.common.storage import iter_raw


class CliContractTests(DatautilTestCase):
    def test_operation_enum_matches_top_level_commands(self):
        self.assertEqual(
            {item.value for item in Operation},
            {
                "check",
                "convert",
                "clean",
                "dedup",
                "decontam",
                "sample",
                "split",
                "label",
                "pretrain",
                "run",
            },
        )
        self.assertEqual(
            {item.value for item in PIPELINE_OPERATIONS},
            {
                "check",
                "convert",
                "clean",
                "dedup",
                "decontam",
                "sample",
                "split",
                "label",
            },
        )

    def test_legacy_commands_are_rejected(self):
        commands = [
            ["format", "list"],
            ["format", "convert", "input.jsonl", "-o", "out.jsonl"],
            ["analyze", "summary", "input.jsonl"],
            ["analyze", "validate", "input.jsonl"],
            ["prepare", "clean", "input.jsonl", "-o", "out.jsonl", "--preset", "sft-anti-repetition"],
            ["pipeline", "run", "pipeline.yaml"],
            ["formats"],
            ["detect", "input.jsonl"],
            ["validate", "input.jsonl"],
            ["analyze", "input.jsonl"],
            ["stats", "labels.jsonl"],
            ["classify", "input.jsonl", "-o", "out.jsonl", "--sample", "1"],
            ["inspect", "input.jsonl"],
            ["pretrain", "run", "recipe.yaml"],
        ]
        for argv in commands:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(argv)
                self.assertEqual(exc.exception.code, 2)

    def test_legacy_flags_are_rejected(self):
        parser = build_parser()
        arguments = [
            ["convert", "--list-formats"],
            ["dedup", "input.jsonl", "-o", "out.jsonl", "--scan-only"],
            ["dedup", "input.jsonl", "-o", "out.jsonl", "--apply-groups", "groups.jsonl"],
            ["label", "input.jsonl", "--stats", "--scheme", "subject"],
            ["label", "input.jsonl", "--stats", "--taxonomy", "labels.yaml"],
            ["pretrain", "index", "--manifest", "m.json", "--output", "o", "--profile", "astrai-100b", "--stop-after-groups", "1"],
        ]
        for argv in arguments:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    parser.parse_args(argv)
                self.assertEqual(exc.exception.code, 2)

    def test_canonical_report_counts_and_no_legacy_keys(self):
        source = self.root / "source.jsonl"
        output = self.root / "out.jsonl"
        report = self.root / "report.jsonl"
        write_jsonl(
            source,
            [{"id": "a", "messages": [{"role": "user", "content": "Hi"}]}],
        )
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "convert",
                        str(source),
                        "-o",
                        str(output),
                        "--from",
                        "openai-messages",
                        "--report",
                        str(report),
                    ]
                ),
                0,
            )
        payload = next(iter_raw(str(report)))[1]
        self.assertEqual(payload["command"], "convert")
        self.assertEqual(payload["mode"], "convert")
        for key in ("read_count", "written_count", "dropped_count", "drop_reasons"):
            self.assertIn(key, payload)
        for key in ("skipped_count",):
            self.assertNotIn(key, payload)

    def test_dedup_exact_mode_workers_and_scan_apply(self):
        source = self.root / "dups.jsonl"
        output = self.root / "unique.jsonl"
        groups = self.root / "groups.jsonl"
        apply_output = self.root / "applied.jsonl"
        write_jsonl(
            source,
            [
                {"id": "a", "messages": [{"role": "user", "content": "same"}]},
                {"id": "b", "messages": [{"role": "user", "content": "SAME"}]},
                {"id": "c", "messages": [{"role": "user", "content": "other"}]},
            ],
        )
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "dedup",
                        str(source),
                        "-o",
                        str(output),
                        "--mode",
                        "exact",
                        "--workers",
                        "2",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "dedup",
                        str(source),
                        "-o",
                        str(groups),
                        "--scan",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "dedup",
                        str(source),
                        "-o",
                        str(apply_output),
                        "--apply",
                        str(groups),
                    ]
                ),
                0,
            )
        self.assertEqual([row["id"] for _, row in iter_raw(str(output))], ["a", "c"])
        self.assertEqual(output.read_bytes(), apply_output.read_bytes())
        self.assertEqual(
            next(iter_raw(str(groups)))[1]["record_ids"], ["a", "b"]
        )
