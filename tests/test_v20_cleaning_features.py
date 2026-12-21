"""Unit tests for think-answer overlap gate, length_clip, and on_invalid=drop."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import yaml

from datautil.common.errors import DataError
from datautil.conversation.cleaning import apply_rules, validate_rules
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.reader import read_records
from datautil.conversation.recipe import run_sft_recipe
from datautil.conversation.repetition import (
    compute_think_answer_overlap,
    inspect_conversation_repetition,
)


def _make_record(thinking: str, content: str, user: str = "Explain this task clearly.") -> DatasetRecord:
    return DatasetRecord(
        record_id="r1",
        conversation=Conversation(
            messages=(
                Message(role="user", content=user),
                Message(role="assistant", content=content, reasoning_content=thinking),
            )
        ),
        source_location="mem:1",
        metadata={},
        source_format="openai-messages",
    )


class TestThinkAnswerOverlapGate(unittest.TestCase):
    def test_overlap_detects_verbatim_copy(self) -> None:
        body = (
            "The quick brown fox jumps over the lazy dog while solving the linear system "
            "and verifying every single boundary condition carefully."
        )
        ov = compute_think_answer_overlap(body, body)
        self.assertGreater(ov, 0.95)
        low = compute_think_answer_overlap(
            "Step one identify variables then check edge cases and confirm signs.",
            "The final result is forty two after simplifying the expression.",
        )
        self.assertLess(low, 0.1)

    def test_strip_code_blocks_preserves_code_reasoning(self) -> None:
        code = (
            "```python\n"
            "def quick_sort(arr):\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    mid = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quick_sort(left) + mid + quick_sort(right)\n"
            "```"
        )
        thinking = "Let us design a clean divide and conquer sort.\n" + code
        answer = code
        rec = _make_record(thinking, answer)
        rep = inspect_conversation_repetition(rec, include_think_answer_overlap=True)
        self.assertGreater(rep.think_answer_overlap, 0.8)
        self.assertEqual(rep.think_answer_overlap_nocode, 0.0)

        rules_raw = validate_rules(
            {"version": 1, "rules": [{"op": "keep_if", "conditions": {"max_think_answer_overlap": 0.35}}]},
            "raw",
        )
        rules_nocode = validate_rules(
            {
                "version": 1,
                "rules": [
                    {
                        "op": "keep_if",
                        "conditions": {
                            "max_think_answer_overlap": 0.35,
                            "strip_code_blocks": True,
                        },
                    }
                ],
            },
            "nocode",
        )
        self.assertIsNone(apply_rules(rec, rules_raw)[0])
        self.assertIsNotNone(apply_rules(rec, rules_nocode)[0])



    def test_composable_field_overlap_user_vs_assistant(self) -> None:
        prompt = "Explain why gradient clipping stabilizes transformer training across deep layers."
        rec = _make_record(
            thinking="Outline the explanation concisely.",
            content=prompt,
            user=prompt,
        )
        rules = validate_rules(
            {
                "version": 1,
                "rules": [
                    {
                        "op": "keep_if",
                        "conditions": {
                            "field_overlap": {
                                "left_fields": ["user"],
                                "right_fields": ["assistant.content"],
                                "max_overlap": 0.40,
                            }
                        },
                    }
                ],
            },
            "composable_ov",
        )
        self.assertIsNone(apply_rules(rec, rules)[0])


class TestOnInvalidAndLengthClip(unittest.TestCase):
    def test_reader_on_invalid_drop_vs_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed.jsonl"
            lines = [
                json.dumps({"id": "ok1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}),
                "{corrupt json line",
                json.dumps({"id": "empty_turn", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]}),
                json.dumps({"id": "ok2", "messages": [{"role": "user", "content": "bye"}, {"role": "assistant", "content": "see you"}]}),
            ]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with self.assertRaises(DataError):
                list(read_records(str(p), format_name="openai-messages", on_invalid="raise"))

            counts: dict[str, int] = {}
            recs = list(
                read_records(
                    str(p),
                    format_name="openai-messages",
                    on_invalid="drop",
                    invalid_counts=counts,
                )
            )
            self.assertEqual(len(recs), 2)
            self.assertEqual(sum(counts.values()), 2)

    def test_recipe_length_clip_log_sigma_and_on_invalid_drop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.jsonl"
            rows = []
            # 20 normal thinking records (~200 chars each)
            for i in range(20):
                rows.append(
                    json.dumps(
                        {
                            "id": f"norm_{i}",
                            "messages": [
                                {"role": "user", "content": f"Solve reasoning task number {i} step by step."},
                                {
                                    "role": "assistant",
                                    "reasoning_content": (f"Step {i}: analyze constraints carefully. " * 5).strip(),
                                    "content": f"The verified answer for task {i} is ready.",
                                },
                            ],
                        }
                    )
                )
            # 1 extreme long-tail thinking outlier (2200 chars)
            rows.append(
                json.dumps(
                    {
                        "id": "outlier_long",
                        "messages": [
                            {"role": "user", "content": "Solve reasoning task outlier long step by step."},
                            {
                                "role": "assistant",
                                "reasoning_content": ("Detailed intermediate check number one. " * 55).strip(),
                                "content": "Final outlier answer.",
                            },
                        ],
                    }
                )
            )
            # 1 no-thinking record (must be preserved when only_nonempty=True)
            rows.append(
                json.dumps(
                    {
                        "id": "no_think_row",
                        "messages": [
                            {"role": "user", "content": "What is the capital of France?"},
                            {"role": "assistant", "content": "The capital of France is Paris."},
                        ],
                    }
                )
            )
            # 1 invalid empty-turn record (must be dropped by on_invalid: drop)
            rows.append(
                json.dumps(
                    {
                        "id": "bad_empty",
                        "messages": [
                            {"role": "user", "content": "Broken row"},
                            {"role": "assistant", "content": ""},
                        ],
                    }
                )
            )
            src.write_text("\n".join(rows) + "\n", encoding="utf-8")

            recipe_path = root / "recipe.yaml"
            recipe_cfg = {
                "version": 1,
                "mode": "sft-recipe",
                "run_name": "test-v20-features",
                "output_dir": str(root / "out"),
                "on_invalid": "drop",
                "workers": 1,
                "progress": False,
                "resume": False,
                "sources": [
                    {
                        "name": "s1",
                        "path": str(src),
                        "format": "openai",
                        "domain": "general",
                        "lang": "en",
                    }
                ],
                "clean": {
                    "rules": {"max_think_answer_overlap": 0.4},
                    "length_clip": {
                        "fields": ["assistant.thinking"],
                        "method": "log_sigma",
                        "z_low": 2.0,
                        "z_high": 2.0,
                        "min_group_size": 10,
                        "group_by": ["domain", "lang"],
                        "only_nonempty": True,
                    },
                },
                "export": {"format": "jsonl", "num_shards": 1, "shuffle": False},
            }
            recipe_path.write_text(yaml.safe_dump(recipe_cfg), encoding="utf-8")

            manifest = run_sft_recipe(recipe_path)
            self.assertEqual(manifest["invalid_drops"], 1)
            self.assertEqual(manifest["length_clip_dropped"], 1)
            self.assertEqual(manifest["summary"]["total_records"], 21)
            self.assertEqual(len(manifest["length_clip_report"]), 1)
            report_md = Path(manifest["audit_report_path"]).read_text(encoding="utf-8")
            self.assertIn("## Length Outlier Clipping", report_md)
            self.assertIn("## Invalid Record Drops by Reason", report_md)


if __name__ == "__main__":
    unittest.main()
