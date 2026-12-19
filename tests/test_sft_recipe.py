"""End-to-end tests for multi-source SFT recipes, token-budget mixing, caching, and CLI integration."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest

import pyarrow.parquet as pq
import yaml

from support import DatautilTestCase, write_jsonl

from datautil.cli import main
from datautil.common.errors import DataError
from datautil.conversation.recipe import run_sft_recipe


class SftRecipeTests(DatautilTestCase):
    def _build_fixture(self) -> Path:
        raw_dir = self.root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        math_path = raw_dir / "math.jsonl"
        qa_dir = raw_dir / "qa_shards"
        qa_dir.mkdir(parents=True, exist_ok=True)
        eval_ref = raw_dir / "eval_ref.jsonl"

        write_jsonl(
            math_path,
            [
                {
                    "id": "m1",
                    "messages": [
                        {"role": "user", "content": "Solve the linear equation 3x + 7 = 22 step by step."},
                        {
                            "role": "assistant",
                            "reasoning_content": "Subtract 7 from both sides: 3x = 15. Divide by 3: x = 5.",
                            "content": "The solution is x = 5.",
                        },
                    ],
                },
                {
                    "id": "m2_dup",
                    "messages": [
                        {"role": "user", "content": "Solve the linear equation 3x + 7 = 22 step by step."},
                        {
                            "role": "assistant",
                            "reasoning_content": "Repeat repeat repeat repeat repeat. " * 20,
                            "content": "x = 5",
                        },
                    ],
                },
                {
                    "id": "m3",
                    "messages": [
                        {"role": "user", "content": "Compute the derivative of f(x) = x^3 + 2x."},
                        {
                            "role": "assistant",
                            "reasoning_content": "Apply power rule: d/dx(x^3)=3x^2 and d/dx(2x)=2.",
                            "content": "f'(x) = 3x^2 + 2.",
                        },
                    ],
                },
                {
                    "id": "m4_contaminated",
                    "messages": [
                        {
                            "role": "user",
                            "content": "This exact benchmark question appears verbatim in our evaluation reference set for testing contamination.",
                        },
                        {"role": "assistant", "content": "Answer A."},
                    ],
                },
            ],
        )

        write_jsonl(
            qa_dir / "shard_0000.jsonl",
            [
                {
                    "id": "q1",
                    "messages": [
                        {"role": "user", "content": "Explain why the sky appears blue during the day."},
                        {
                            "role": "assistant",
                            "content": "Rayleigh scattering scatters shorter blue wavelengths more strongly than red light.",
                        },
                    ],
                },
                {
                    "id": "q2_bloated_greeting",
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {
                            "role": "assistant",
                            "reasoning_content": "The user said hi so I should think very carefully about how to respond politely.",
                            "content": "Hello!",
                        },
                    ],
                },
            ],
        )
        write_jsonl(
            qa_dir / "shard_0001.jsonl",
            [
                {
                    "id": "q3",
                    "messages": [
                        {"role": "user", "content": "What causes ocean tides on Earth?"},
                        {
                            "role": "assistant",
                            "content": "Ocean tides are primarily driven by the gravitational pull of the Moon and the Sun.",
                        },
                    ],
                },
            ],
        )

        write_jsonl(
            eval_ref,
            [
                {
                    "question": "This exact benchmark question appears verbatim in our evaluation reference set for testing contamination."
                }
            ],
        )

        recipe = {
            "version": 1,
            "mode": "sft-recipe",
            "run_name": "unit-sft-v18",
            "output_dir": str(self.root / "out"),
            "seed": 42,
            "resume": True,
            "sources": [
                {
                    "name": "math_en",
                    "path": str(math_path),
                    "format": "openai",
                    "domain": "math",
                    "lang": "en",
                    "priority": 10,
                },
                {
                    "name": "qa_en",
                    "path": str(qa_dir),
                    "format": "openai",
                    "domain": "general_qa",
                    "lang": "en",
                    "priority": 8,
                },
            ],
            "clean": {
                "preset": "sft-reasoning-clean",
                "rules": {
                    "short_prompt_max_chars": 15,
                    "max_short_prompt_thinking_chars": 0,
                },
                "domain_overrides": {
                    "math": {
                        "max_thinking_to_answer_ratio": 20.0,
                        "max_short_prompt_thinking_chars": 8000,
                    }
                },
            },
            "dedup": {
                "resolver": "quality_score",
                "stages": [
                    {"name": "u_exact", "type": "exact", "fields": ["user"], "min_chars": 10},
                    {
                        "name": "r_exact",
                        "type": "exact",
                        "fields": ["assistant.thinking", "assistant.content"],
                        "min_chars": 20,
                    },
                ],
            },
            "decontam": {
                "enabled": True,
                "fields": ["user"],
                "ngram_size": 8,
                "references": [str(eval_ref)],
            },
            "mix": {
                "total_tokens": 500,
                "max_epoch": 1.0,
                "backfill": False,
                "selection": "quality_top",
                "targets": {
                    "math": {"en": 0.5},
                    "general_qa": {"en": 0.5},
                },
            },
            "export": {
                "format": "parquet",
                "num_shards": 2,
                "shuffle": True,
                "val_ratio": 0.25,
            },
            "contract": {
                "fail_on_violation": True,
                "max_special_token_leaks": 0,
                "max_unclosed_thinking_rate": 0.0,
            },
        }
        recipe_path = self.root / "sft_recipe.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
        return recipe_path

    def test_end_to_end_cli_and_resume_cache(self):
        recipe_path = self._build_fixture()

        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["run", str(recipe_path)])
        self.assertEqual(code, 0)

        manifest_path = self.root / "out" / "manifest.json"
        audit_path = self.root / "out" / "audit_report.md"
        meta_path = self.root / "out" / "metadata.parquet"
        self.assertTrue(manifest_path.exists())
        self.assertTrue(audit_path.exists())
        self.assertTrue(meta_path.exists())

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(manifest["reused_upstream_cache"])
        # m2_dup (rumination) and q2_bloated_greeting (short prompt thinking) dropped in clean
        self.assertEqual(manifest["clean_dropped"], 2)
        # m4_contaminated dropped in decontam
        self.assertEqual(manifest["decontam_hits"], 1)
        # Remaining 4 clean records (m1, m3, q1, q3) exported across train + val
        self.assertEqual(manifest["summary"]["total_records"], 4)
        self.assertEqual(len(manifest["train_files"]), 2)
        self.assertEqual(len(manifest["val_files"]), 1)

        total_rows = sum(
            pq.read_table(p).num_rows
            for p in manifest["train_files"] + manifest["val_files"]
        )
        self.assertEqual(total_rows, 4)

        # Modify only mix budget and re-run: should hit upstream cache!
        cfg = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        cfg["mix"]["total_tokens"] = 100
        recipe_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest2 = run_sft_recipe(recipe_path)
        self.assertTrue(manifest2["reused_upstream_cache"])

    def test_contract_violation_fails_fast(self):
        recipe_path = self._build_fixture()
        cfg = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        cfg["contract"]["min_domain_fill_rate"] = 0.99
        cfg["mix"]["total_tokens"] = 1_000_000
        recipe_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        with self.assertRaises(DataError) as ctx:
            run_sft_recipe(recipe_path)
        self.assertEqual(ctx.exception.code, "contract_violation")


if __name__ == "__main__":
    unittest.main()
