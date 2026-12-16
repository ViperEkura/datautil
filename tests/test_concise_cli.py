"""Tests for the concise top-level CLI surface and legacy alias compatibility."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml
from support import DatautilTestCase, write_jsonl

from datautil.application.commands import execute
from datautil.application.parser import _parser
from datautil.application.results import CommandSpec
from datautil.cli import main
from datautil.common.io import iter_raw
from datautil.conversation.transform import load_preset_rules, load_rules


class ConciseCliTests(DatautilTestCase):
    def test_top_level_help_exposes_only_concise_commands(self):
        help_text = _parser().format_help()
        self.assertIn(
            "{check,convert,clean,dedup,decontam,sample,split,label,pretrain,run}",
            help_text,
        )
        for legacy in ("format ", "analyze ", "prepare ", "pipeline "):
            self.assertNotIn(f"\n    {legacy}", help_text)

    def test_check_single_pass_validation_summary_and_repetition(self):
        source = self.root / "sft.jsonl"
        flagged = self.root / "flagged.jsonl"
        # Mix valid, repetitive, and invalid rows in one file.
        lines = [
            json.dumps(
                {
                    "id": "ok-1",
                    "messages": [
                        {"role": "user", "content": "解释一下快速排序"},
                        {
                            "role": "assistant",
                            "content": "快速排序通过选择基准值划分左右分区并递归排序。",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "id": "loop-1",
                    "messages": [
                        {"role": "user", "content": "求解"},
                        {
                            "role": "assistant",
                            "content": "我们先化简方程。\n"
                            + "所以最终答案是四十二。" * 8,
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "id": "bad-role",
                    "messages": [{"role": "alien", "content": "oops"}],
                }
            ),
            "{not valid json",
        ]
        source.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Full check exits 1 because validation found issues, while still reporting summary + repetition.
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(
                main(["check", str(source), "--from", "openai-messages", "--json"]),
                1,
            )
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["command"], "check")
        self.assertEqual(report["sections"], ["validate", "summary", "repetition"])
        self.assertEqual(report["read_count"], 4)
        self.assertEqual(report["valid_count"], 2)
        self.assertEqual(report["validation"]["issue_count"], 2)
        self.assertEqual(report["summary"]["record_count"], 2)
        self.assertEqual(report["repetition"]["flagged_count"], 1)
        self.assertEqual(report["repetition"]["reason_counts"]["trailing_loop"], 1)

        # Human-readable terminal rendering without --json
        pretty = io.StringIO()
        with redirect_stdout(pretty):
            self.assertEqual(
                main(["check", str(source), "--from", "openai-messages"]), 1
            )
        rendered = pretty.getvalue()
        self.assertIn("Validation: 2/4 valid  Issues: 2", rendered)
        self.assertIn("Repetition: 1/2 flagged (50.0%)", rendered)
        self.assertIn("trailing_loop=1", rendered)

        # --sample N checks only first N records (first 2 are valid -> exit 0)
        sampled_out = io.StringIO()
        with redirect_stdout(sampled_out):
            self.assertEqual(
                main(
                    [
                        "check",
                        str(source),
                        "--from",
                        "openai-messages",
                        "--sample",
                        "2",
                        "--json",
                    ]
                ),
                0,
            )
        sampled_report = json.loads(sampled_out.getvalue())
        self.assertTrue(sampled_report["sampled"])
        self.assertEqual(sampled_report["read_count"], 2)
        self.assertEqual(sampled_report["validation"]["issue_count"], 0)
        self.assertEqual(sampled_report["repetition"]["flagged_count"], 1)

        # --only repetition -o flagged.jsonl writes flagged details and sends summary to stderr
        clean_source = self.root / "clean_valid.jsonl"
        clean_source.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(
                main(
                    [
                        "check",
                        str(clean_source),
                        "--from",
                        "openai-messages",
                        "--only",
                        "repetition",
                        "-o",
                        str(flagged),
                        "--json",
                    ]
                ),
                0,
            )
        flagged_rows = [row for _, row in iter_raw(str(flagged))]
        self.assertEqual([row["record_id"] for row in flagged_rows], ["loop-1"])
        stderr_report = json.loads(stderr.getvalue())
        self.assertNotIn("validation", stderr_report)
        self.assertNotIn("summary", stderr_report)
        self.assertEqual(stderr_report["repetition"]["flagged_count"], 1)

        # Invalid --only section returns 1
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["check", str(clean_source), "--only", "unknown"]), 1
            )

    def test_convert_list_formats_and_detect_match_legacy(self):
        source = self.root / "alpaca.jsonl"
        write_jsonl(source, [{"instruction": "Hi", "input": "", "output": "Hello"}])

        new_list, old_list = io.StringIO(), io.StringIO()
        with redirect_stdout(new_list):
            self.assertEqual(main(["convert", "--list-formats"]), 0)
        with redirect_stdout(old_list):
            self.assertEqual(main(["format", "list"]), 0)
        self.assertEqual(new_list.getvalue(), old_list.getvalue())

        new_detect, old_detect = io.StringIO(), io.StringIO()
        with redirect_stdout(new_detect):
            self.assertEqual(main(["convert", str(source), "--detect"]), 0)
        with redirect_stdout(old_detect):
            self.assertEqual(main(["format", "detect", str(source)]), 0)
        self.assertEqual(new_detect.getvalue(), old_detect.getvalue())

        # Missing -o without --detect exits 2
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["convert", str(source)])
        self.assertEqual(exc.exception.code, 2)

    def test_clean_preset_and_auto_format_inference(self):
        source = self.root / "sft.jsonl"
        cleaned = self.root / "cleaned.jsonl"
        report = self.root / "report.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": "good",
                    "messages": [
                        {"role": "user", "content": "  Hi  "},
                        {"role": "assistant", "content": "  Hello there.  "},
                    ],
                },
                {
                    "id": "loop",
                    "messages": [
                        {"role": "user", "content": "Explain"},
                        {"role": "assistant", "content": "Repeating forever. " * 10},
                    ],
                },
            ],
        )
        # Omit --from and use built-in --preset
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "clean",
                        str(source),
                        "-o",
                        str(cleaned),
                        "--preset",
                        "sft-anti-repetition",
                        "--report",
                        str(report),
                    ]
                ),
                0,
            )
        rows = [row for _, row in iter_raw(str(cleaned))]
        self.assertEqual([row["id"] for row in rows], ["good"])
        self.assertEqual(rows[0]["messages"][0]["content"], "Hi")
        summary = next(iter_raw(str(report)))[1]
        self.assertEqual(summary["preset"], "sft-anti-repetition")
        self.assertEqual(summary["dropped_count"], 1)

        # Bundled preset matches examples/sft-anti-repetition.yaml
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "sft-anti-repetition.yaml"
        )
        self.assertEqual(
            load_preset_rules("sft-anti-repetition"), load_rules(str(example))
        )

    def test_dedup_one_step_and_two_step_modes(self):
        source = self.root / "dups.jsonl"
        out_one = self.root / "unique.jsonl"
        groups_saved = self.root / "groups-saved.jsonl"
        groups_scan = self.root / "groups-scan.jsonl"
        out_two = self.root / "unique-two.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": "a",
                    "messages": [
                        {"role": "user", "content": "Same prompt"},
                        {"role": "assistant", "content": "First answer"},
                    ],
                },
                {
                    "id": "b",
                    "messages": [
                        {"role": "user", "content": "same  prompt"},
                        {"role": "assistant", "content": "Second answer"},
                    ],
                },
                {
                    "id": "c",
                    "messages": [
                        {"role": "user", "content": "Different prompt"},
                        {"role": "assistant", "content": "Third answer"},
                    ],
                },
            ],
        )

        # One-step dedup (default) with --groups-out
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "dedup",
                        str(source),
                        "-o",
                        str(out_one),
                        "--scope",
                        "user",
                        "--groups-out",
                        str(groups_saved),
                    ]
                ),
                0,
            )
        self.assertEqual(
            [row["id"] for _, row in iter_raw(str(out_one))], ["a", "c"]
        )
        self.assertEqual(
            next(iter_raw(str(groups_saved)))[1]["record_ids"], ["a", "b"]
        )

        # Two-step via --scan-only and --apply-groups
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "dedup",
                        str(source),
                        "-o",
                        str(groups_scan),
                        "--scope",
                        "user",
                        "--scan-only",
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
                        str(out_two),
                        "--apply-groups",
                        str(groups_scan),
                    ]
                ),
                0,
            )
        self.assertEqual(out_one.read_bytes(), out_two.read_bytes())

        # Conflicting flags exit 2
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(
                [
                    "dedup",
                    str(source),
                    "-o",
                    str(out_two),
                    "--scan-only",
                    "--apply-groups",
                    str(groups_scan),
                ]
            )
        self.assertEqual(exc.exception.code, 2)

    def test_label_stats_and_usage_validation(self):
        labels = self.root / "labels.jsonl"
        write_jsonl(
            labels,
            [
                {"record_id": "1", "domain": "code"},
                {"record_id": "2", "domain": "math"},
                {"record_id": "3", "domain": "code"},
            ],
        )
        new_out, old_out = io.StringIO(), io.StringIO()
        with redirect_stdout(new_out):
            self.assertEqual(main(["label", str(labels), "--stats"]), 0)
        with redirect_stdout(old_out):
            self.assertEqual(main(["analyze", "labels", str(labels)]), 0)
        self.assertEqual(new_out.getvalue(), old_out.getvalue())

        # Missing -o or --sample/--all in classify mode exits 2
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["label", str(labels), "-o", str(self.root / "out.jsonl")])
        self.assertEqual(exc.exception.code, 2)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["label", str(labels), "--by", "domain"])
        self.assertEqual(exc.exception.code, 2)

    def test_concise_pipeline_end_to_end_sft_flow(self):
        source = self.root / "raw.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": "a",
                    "messages": [
                        {"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "2+2 is 4."},
                    ],
                },
                {
                    "id": "b",
                    "messages": [
                        {"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "2+2 is 4."},
                    ],
                },
                {
                    "id": "c",
                    "messages": [
                        {"role": "user", "content": "Tell a story"},
                        {"role": "assistant", "content": "Once upon a time. " * 10},
                    ],
                },
                {
                    "id": "d",
                    "messages": [
                        {"role": "user", "content": "What is 3+3?"},
                        {"role": "assistant", "content": "3+3 is 6."},
                    ],
                },
            ],
        )
        pipeline = self.root / "sft-pipeline.yaml"
        pipeline.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "steps": [
                        {
                            "id": "audit",
                            "command": "check",
                            "input": "raw.jsonl",
                            "output": "flagged.jsonl",
                            "json": True,
                        },
                        {
                            "id": "cleaned",
                            "command": "clean",
                            "input": "raw.jsonl",
                            "output": "cleaned.jsonl",
                            "preset": "sft-anti-repetition",
                        },
                        {
                            "id": "deduped",
                            "command": "dedup",
                            "input": "@cleaned",
                            "output": "deduped.jsonl",
                            "groups_out": "groups.jsonl",
                        },
                        {
                            "id": "split",
                            "command": "split",
                            "input": "@deduped",
                            "train": "train.jsonl",
                            "test": "test.jsonl",
                            "test_ratio": 0.5,
                            "seed": 42,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        parsed = _parser().parse_args(["run", str(pipeline)])
        result = execute(CommandSpec(parsed.command, vars(parsed)))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.reports["audit"], str(self.root / "flagged.jsonl"))
        self.assertNotIn("audit", result.datasets)
        self.assertEqual(
            [row["id"] for _, row in iter_raw(str(self.root / "deduped.jsonl"))],
            ["a", "d"],
        )
        train_ids = {row["id"] for _, row in iter_raw(str(self.root / "train.jsonl"))}
        test_ids = {row["id"] for _, row in iter_raw(str(self.root / "test.jsonl"))}
        self.assertEqual(train_ids | test_ids, {"a", "d"})
        self.assertEqual(len(train_ids), 1)
        self.assertEqual(len(test_ids), 1)
