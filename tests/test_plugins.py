"""Tests for the datautil plugin registry, dotted-path loading, and pipeline hooks."""

from __future__ import annotations

import unittest
import numpy as np
import yaml

from support import DatautilTestCase, write_jsonl

from datautil.common.errors import DataError
from datautil.common.plugins import list_plugins, load_plugin, register_plugin
from datautil.conversation.dedup_policy import run_dedup_policy, validate_dedup_policy
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.recipe import run_sft_recipe


class DottedEmbedder:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def encode(self, texts):
        vecs = []
        for t in texts:
            if "mars" in t:
                vecs.append([self.scale, 0.0])
            else:
                vecs.append([0.0, self.scale])
        return np.asarray(vecs, dtype=np.float32)


class DottedScorer:
    def __init__(self, bonus: float = 0.0) -> None:
        self.bonus = bonus

    def score_batch(self, records, metadata):
        return [
            (0.95 + self.bonus) if "preferred" in r.record_id else 0.2
            for r in records
        ]


class PluginSystemTests(DatautilTestCase):
    def test_builtin_and_registered_plugins(self):
        self.assertIn("bge-m3", list_plugins("embedding"))
        register_plugin("embedding", "unit-test-embed", DottedEmbedder)
        emb = load_plugin("embedding", "unit-test-embed", scale=2.0)
        vecs = emb.encode(["hello mars", "hello moon"])
        self.assertEqual(vecs.shape, (2, 2))
        self.assertAlmostEqual(float(vecs[0, 0]), 2.0)

    def test_dotted_path_embedding_in_dedup_policy(self):
        records = [
            DatasetRecord(
                record_id="r1",
                source_location="t:1",
                conversation=Conversation(
                    messages=[
                        Message(role="user", content="Tell me about mars."),
                        Message(role="assistant", content="Mars is red."),
                    ]
                ),
            ),
            DatasetRecord(
                record_id="r2",
                source_location="t:2",
                conversation=Conversation(
                    messages=[
                        Message(role="user", content="Facts about mars planet."),
                        Message(role="assistant", content="Mars is the fourth planet."),
                    ]
                ),
            ),
        ]
        meta = [
            {"domain": "qa", "quality_score": 0.3},
            {"domain": "qa", "quality_score": 0.9},
        ]
        policy = validate_dedup_policy(
            {
                "resolver": "quality_score",
                "stages": [
                    {
                        "name": "sem_plugin",
                        "type": "semantic",
                        "fields": ["user"],
                        "backend": "test_plugins:DottedEmbedder",
                        "backend_options": {"scale": 1.0},
                        "threshold": 0.95,
                    }
                ],
            }
        )
        res = run_dedup_policy(records, meta, policy)
        self.assertEqual(res.kept_indices, [1])

    def test_dotted_path_scorer_in_sft_recipe(self):
        raw = self.root / "raw.jsonl"
        write_jsonl(
            raw,
            [
                {
                    "id": "dup_low",
                    "messages": [
                        {"role": "user", "content": "Explain photosynthesis clearly."},
                        {"role": "assistant", "content": "Plants make food from sunlight."},
                    ],
                },
                {
                    "id": "dup_preferred",
                    "messages": [
                        {"role": "user", "content": "Explain photosynthesis clearly."},
                        {"role": "assistant", "content": "Photosynthesis converts light energy into chemical energy."},
                    ],
                },
            ],
        )
        recipe_path = self.root / "recipe.yaml"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-recipe",
                    "output_dir": str(self.root / "out"),
                    "sources": [
                        {"name": "bio", "path": str(raw), "format": "openai", "domain": "qa", "lang": "en"}
                    ],
                    "annotate": {
                        "scorer": {
                            "backend": "test_plugins:DottedScorer",
                            "options": {"bonus": 0.04},
                        }
                    },
                    "dedup": {
                        "resolver": "quality_score",
                        "stages": [{"name": "u", "type": "exact", "fields": ["user"]}],
                    },
                    "export": {"format": "jsonl", "num_shards": 1},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        manifest = run_sft_recipe(recipe_path)
        self.assertEqual(manifest["summary"]["total_records"], 1)
        out_line = (self.root / "out" / "data" / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("chemical energy", out_line)

    def test_unknown_plugin_raises_data_error(self):
        with self.assertRaises(DataError) as ctx:
            load_plugin("embedding", "nonexistent-plugin-xyz")
        self.assertEqual(ctx.exception.code, "unknown_plugin")


if __name__ == "__main__":
    unittest.main()
