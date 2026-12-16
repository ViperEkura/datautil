"""Canonical command execution and pipeline artifact contracts."""

import io
from contextlib import redirect_stderr

import yaml
from support import DatautilTestCase, write_jsonl

from datautil.application.commands import execute
from datautil.application.parser import build_parser
from datautil.application.results import CommandSpec
from datautil.cli import main
from datautil.common.storage import iter_raw


class CommandGroupTests(DatautilTestCase):
    def test_pipeline_keeps_dataset_and_analysis_outputs_distinct(self):
        source = self.root / "source.jsonl"
        write_jsonl(
            source, [{"instruction": "  Hi  ", "input": "", "output": "  Hello  "}]
        )
        config = self.root / "pipeline.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "steps": [
                        {
                            "id": "converted",
                            "command": "convert",
                            "input": "source.jsonl",
                            "output": "converted.jsonl",
                            "from": "alpaca",
                            "to": "openai-messages",
                        },
                        {
                            "id": "cleaned",
                            "command": "clean",
                            "input": "@converted",
                            "output": "cleaned.jsonl",
                            "from": "openai-messages",
                            "rules": [{"op": "trim_content"}],
                            "report": "clean-report.jsonl",
                        },
                        {
                            "id": "summary",
                            "command": "check",
                            "only": "summary",
                            "input": "@cleaned",
                            "output": "analysis.jsonl",
                        },
                        {
                            "id": "sampled",
                            "command": "sample",
                            "input": "@cleaned",
                            "output": "sampled.jsonl",
                            "count": 1,
                        },
                        {
                            "id": "validated",
                            "command": "check",
                            "only": "validate",
                            "input": "@sampled",
                            "report": "validation.jsonl",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        parsed = build_parser().parse_args(["run", str(config)])
        result = execute(CommandSpec(parsed.command, vars(parsed)))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.reports["summary"], str(self.root / "analysis.jsonl"))
        self.assertNotIn("summary", result.datasets)
        sample = next(iter_raw(str(self.root / "sampled.jsonl")))[1]
        self.assertEqual(
            [message["content"] for message in sample["messages"]], ["Hi", "Hello"]
        )
        analysis = next(iter_raw(str(self.root / "analysis.jsonl")))[1]
        self.assertEqual(analysis["message_count"], 2)
        clean_report = next(iter_raw(str(self.root / "clean-report.jsonl")))[1]
        self.assertEqual(clean_report["command"], "clean")
        self.assertEqual(clean_report["written_count"], 1)
        validation = next(iter_raw(str(self.root / "validation.jsonl")))[1]
        self.assertEqual(validation["command"], "check")
        self.assertEqual(validation["validation"]["issue_count"], 0)

    def test_convert_report_is_canonical(self):
        source = self.root / "source.jsonl"
        output = self.root / "converted.jsonl"
        report = self.root / "report.jsonl"
        write_jsonl(source, [{"instruction": "Hi", "input": "", "output": "Hello"}])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "convert",
                        str(source),
                        "-o",
                        str(output),
                        "--from",
                        "alpaca",
                        "--to",
                        "openai-messages",
                        "--report",
                        str(report),
                    ]
                ),
                0,
            )
        payload = next(iter_raw(str(report)))[1]
        self.assertEqual(payload["command"], "convert")
        self.assertEqual(payload["read_count"], 1)
        self.assertEqual(payload["written_count"], 1)
        self.assertEqual(payload["dropped_count"], 0)

    def test_label_requires_explicit_sampling_scope(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as status:
            main(
                [
                    "label",
                    "source.jsonl",
                    "-o",
                    "labels.jsonl",
                    "--model",
                    "mock",
                ]
            )
        self.assertEqual(status.exception.code, 2)
