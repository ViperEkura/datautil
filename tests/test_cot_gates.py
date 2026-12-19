"""Tests for CoT rumination gates, special-token leak detection, and sidecar metadata."""

from __future__ import annotations

from pathlib import Path
import unittest

from support import DatautilTestCase

import pyarrow as pa
import pyarrow.parquet as pq

from datautil.conversation.cleaning import (
    apply_rules,
    load_preset_rules,
    validate_rules,
)
from datautil.conversation.metadata import (
    extract_record_metadata,
    merge_external_scores,
    read_metadata_parquet,
    write_metadata_parquet,
)
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.repetition import inspect_conversation_repetition


def _rec(rid: str, user: str, assistant: str, thinking: str | None = None) -> DatasetRecord:
    return DatasetRecord(
        record_id=rid,
        source_location="test:1",
        conversation=Conversation(
            messages=[
                Message(role="user", content=user),
                Message(role="assistant", content=assistant, reasoning_content=thinking),
            ]
        ),
    )


class CoTGatesAndMetadataTests(DatautilTestCase):
    def test_thinking_to_answer_ratio_and_short_prompt_gate(self):
        bloated = _rec(
            "r1",
            user="Hi",
            assistant="Hello!",
            thinking="Let me carefully analyze this greeting in extreme detail. " * 20,
        )
        rep = inspect_conversation_repetition(bloated)
        self.assertEqual(rep.user_chars, 2)
        self.assertIsNotNone(rep.thinking_to_answer_ratio)
        self.assertGreater(rep.thinking_to_answer_ratio, 100.0)

        rules = validate_rules(
            {
                "version": 1,
                "rules": [
                    {
                        "op": "keep_if",
                        "conditions": {
                            "short_prompt_max_chars": 20,
                            "max_short_prompt_thinking_chars": 0,
                        },
                    }
                ],
            }
        )
        self.assertIsNone(apply_rules(bloated, rules)[0])

        clean = _rec("r2", user="Hi", assistant="Hello!", thinking=None)
        self.assertIsNotNone(apply_rules(clean, rules)[0])

    def test_special_token_leak_gate(self):
        leaked = _rec(
            "r3",
            user="Explain gravity.",
            assistant="Gravity pulls masses together.<|im_end|>Extra text.",
        )
        rep = inspect_conversation_repetition(leaked)
        self.assertEqual(rep.special_token_leaks, 1)

        preset = load_preset_rules("sft-reasoning-clean")
        self.assertIsNone(apply_rules(leaked, preset)[0])

    def test_thinking_rumination_gate(self):
        loop_think = "Wait let me double check this step again carefully. " * 15
        rum = _rec(
            "r4",
            user="What is 2 + 2?",
            assistant="The answer is 4.",
            thinking=loop_think,
        )
        rep = inspect_conversation_repetition(rum)
        self.assertGreater(rep.thinking_dup_ngram_ratio, 0.5)
        preset = load_preset_rules("sft-reasoning-clean")
        self.assertIsNone(apply_rules(rum, preset)[0])

    def test_metadata_parquet_roundtrip_and_external_scores(self):
        records = [
            _rec("m1", "Solve 3x + 7 = 22", "x = 5", "Subtract 7 to get 3x = 15, divide by 3."),
            _rec("m2", "Summarize the article", "Here is a concise summary of the key points."),
        ]
        rows = [
            extract_record_metadata(r, source="unit", domain="math", lang="en")
            for r in records
        ]
        meta_path = self.root / "meta.parquet"
        written = write_metadata_parquet(rows, meta_path)
        self.assertEqual(written, 2)

        loaded = read_metadata_parquet(meta_path)
        self.assertEqual(len(loaded), 2)
        self.assertTrue(loaded[0]["has_thinking"])
        self.assertFalse(loaded[1]["has_thinking"])
        self.assertGreater(loaded[0]["token_len"], 0)

        ext_path = self.root / "ext_scores.parquet"
        pq.write_table(
            pa.table({"record_id": ["m1"], "quality_score": [0.99]}),
            ext_path,
        )
        merged = merge_external_scores(loaded, ext_path)
        by_id = {r["record_id"]: r["quality_score"] for r in merged}
        self.assertAlmostEqual(by_id["m1"], 0.99, places=4)


if __name__ == "__main__":
    unittest.main()
