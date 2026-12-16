"""Tests for benchmark decontamination (exact, normalized, alnum, window overlap)."""

import json

from support import DatautilTestCase, write_jsonl

from datautil.cli import main
from datautil.common.errors import DataError
from datautil.common.storage import iter_raw


def _record(rid, user, assistant="A useful answer."):
    return {
        "id": rid,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


class ContaminationTests(DatautilTestCase):
    QUESTION = (
        "Which of the following best describes the process of photosynthesis "
        "in green plants?"
    )
    CODE = "def add(a, b):\n    return a + b\n"

    def setUp(self):
        super().setUp()
        self.refs = self.root / "refs"
        self.refs.mkdir()
        write_jsonl(
            self.refs / "MMLU.jsonl",
            [
                {"question": self.QUESTION, "choices": ["A", "B", "C", "D"]},
                {"question": "Hi"},
            ],
        )
        write_jsonl(
            self.refs / "HumanEval.jsonl",
            [{"prompt": "Write a function that adds two numbers.", "canonical_solution": self.CODE}],
        )

    def test_exact_alnum_window_and_response_removal(self):
        source = self.root / "train.jsonl"
        output = self.root / "clean.jsonl"
        report = self.root / "report.jsonl"
        write_jsonl(
            source,
            [
                _record("exact", self.QUESTION),
                _record(
                    "alnum",
                    "Which of the following best describes the process of photosynthesis in green plants",
                ),
                _record(
                    "window",
                    "Practice item: "
                    + self.QUESTION
                    + " Please answer the question carefully.",
                ),
                _record("response", "Write a Python helper", self.CODE),
                _record("clean", "How do I cook pasta al dente at home?"),
            ],
        )
        self.assertEqual(
            main(
                [
                    "decontam",
                    str(source),
                    "-o",
                    str(output),
                    "--from",
                    "openai-messages",
                    "--references",
                    str(self.refs),
                    "--report",
                    str(report),
                ]
            ),
            0,
        )
        kept = [raw for _, raw in iter_raw(str(output))]
        self.assertEqual([item["id"] for item in kept], ["clean"])
        summary = next(iter_raw(str(report)))[1]
        self.assertEqual(
            (summary["read_count"], summary["written_count"], summary["dropped_count"]),
            (5, 1, 4),
        )
        self.assertEqual(summary["benchmark_hits"]["MMLU"], 3)
        self.assertEqual(summary["benchmark_hits"]["HumanEval"], 1)
        self.assertEqual(summary["kind_counts"]["exact"], 1)
        self.assertEqual(summary["kind_counts"]["normalized"], 1)
        self.assertEqual(summary["kind_counts"]["alnum"], 1)
        self.assertEqual(summary["kind_counts"]["window"], 1)
        self.assertEqual(
            {item["benchmark"] for item in summary["references"]["files"]},
            {"MMLU", "HumanEval"},
        )
        self.assertEqual(
            {item["record_id"] for item in summary["matches"]},
            {"exact", "alnum", "window", "response"},
        )

    def test_window_length_and_min_chars_are_configurable(self):
        source = self.root / "train.jsonl"
        output = self.root / "clean.jsonl"
        write_jsonl(
            source,
            [
                _record("long", "Intro " + self.QUESTION + " Outro with extra words."),
                _record("short-ref", "Hi there, this is a greeting."),
            ],
        )
        # A window longer than the reference question no longer matches.
        self.assertEqual(
            main(
                [
                    "decontam",
                    str(source),
                    "-o",
                    str(output),
                    "--from",
                    "openai-messages",
                    "--references",
                    str(self.root / "refs" / "MMLU.jsonl"),
                    "--window",
                    "200",
                    "--min-reference-chars",
                    "40",
                ]
            ),
            0,
        )
        kept = [raw for _, raw in iter_raw(str(output))]
        self.assertEqual({item["id"] for item in kept}, {"long", "short-ref"})

    def test_invalid_reference_arguments(self):
        source = self.root / "train.jsonl"
        output = self.root / "clean.jsonl"
        write_jsonl(source, [_record("a", "hello world " * 5)])
        with self.assertRaises(DataError):
            from datautil.conversation.decontamination import build_reference_index

            build_reference_index([str(self.root / "missing.jsonl")])
        with self.assertRaises(DataError):
            from datautil.conversation.decontamination import build_reference_index

            build_reference_index([str(self.refs)], window_chars=4)
        self.assertEqual(
            main(
                [
                    "decontam",
                    str(source),
                    "-o",
                    str(output),
                    "--from",
                    "openai-messages",
                    "--references",
                    str(self.root / "missing-jsonl"),
                ]
            ),
            1,
        )
