"""Tests for the built-in OpenAI-compatible LLM-as-a-Judge scorer plugin."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openai import APIError
import pyarrow.parquet as pq
import yaml

from support import DatautilTestCase, write_jsonl

from datautil.common.errors import DataError
from datautil.common.plugins import list_plugins, load_plugin
from datautil.conversation.judge import (
    OpenAIJudgeScorer,
    build_judge_tool_schema,
    normalize_score,
    parse_judge_response,
)
from datautil.conversation.metadata import merge_external_scores
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.recipe import run_sft_recipe


def _make_record(rid: str, user: str, assistant: str, thinking: str | None = None) -> DatasetRecord:
    return DatasetRecord(
        record_id=rid,
        source_location=f"test.jsonl:{rid}",
        conversation=Conversation(
            messages=[
                Message(role="user", content=user),
                Message(role="assistant", content=assistant, reasoning_content=thinking),
            ]
        ),
    )


def _mock_completion(text: str | None = None, tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=tool_calls))]
    )


def _mock_tool_call(name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


class FakeOpenAIClient:
    def __init__(self, responder) -> None:
        self.calls: list[dict] = []
        self._responder = responder
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        result = self._responder(kwargs)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, SimpleNamespace):
            return result
        return _mock_completion(result)

    def close(self) -> None:
        pass


class JudgeParserTests(DatautilTestCase):
    def test_parse_single_score_variants(self):
        raw, crit, reason = parse_judge_response('{"score": 4.5, "reason": "Clear and accurate"}')
        self.assertAlmostEqual(raw, 4.5)
        self.assertEqual(crit, {})
        self.assertEqual(reason, "Clear and accurate")
        self.assertAlmostEqual(normalize_score(raw, 1.0, 5.0), 0.875)

        raw2, _, reason2 = parse_judge_response(
            '<think>Let me evaluate carefully.</think>\n```json\n{"score": "4/5", "reason": "Solid"}\n```'
        )
        self.assertAlmostEqual(raw2, 4.0)
        self.assertEqual(reason2, "Solid")

        raw3, _, _ = parse_judge_response("Score: 3.5")
        self.assertAlmostEqual(raw3, 3.5)

        raw4, _, _ = parse_judge_response("5")
        self.assertAlmostEqual(raw4, 5.0)

    def test_parse_criteria_nested_and_flat(self):
        criteria = {"accuracy": (0.6, "Factual"), "clarity": (0.4, "Readable")}
        raw, per, reason = parse_judge_response(
            '{"scores": {"accuracy": 5, "clarity": 3}, "reason": "Accurate but dense"}',
            criteria=criteria,
        )
        self.assertAlmostEqual(raw, 4.2)
        self.assertEqual(per, {"accuracy": 5.0, "clarity": 3.0})
        self.assertEqual(reason, "Accurate but dense")

        raw_flat, per_flat, _ = parse_judge_response(
            '{"accuracy": 4, "clarity": 2, "explanation": "Short"}',
            criteria=criteria,
        )
        self.assertAlmostEqual(raw_flat, 3.2)
        self.assertEqual(per_flat, {"accuracy": 4.0, "clarity": 2.0})

    def test_parse_rejects_invalid_and_out_of_range(self):
        for bad in ('{"score": 9}', '{"score": true}', '{"score": 0}', "no number here"):
            with self.assertRaises(DataError) as ctx:
                parse_judge_response(bad, scale_min=1.0, scale_max=5.0)
            self.assertEqual(ctx.exception.code, "judge_response")

        with self.assertRaises(DataError):
            parse_judge_response(
                '{"scores": {"accuracy": 5}}',
                criteria={"accuracy": (0.5, ""), "clarity": (0.5, "")},
            )


class OpenAIJudgeScorerTests(DatautilTestCase):
    def test_plugin_registered_and_validation(self):
        avail = list_plugins("scorer")
        self.assertIn("openai-judge", avail)
        self.assertIn("llm-judge", avail)

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(DataError) as ctx:
                load_plugin("scorer", "openai-judge")
            self.assertEqual(ctx.exception.code, "missing_model")

            # Unconfigured API key defaults to EMPTY without extra flags
            local_scorer = load_plugin(
                "scorer",
                "llm-judge",
                model="qwen2.5-72b",
                base_url="http://localhost:8000/v1",
            )
            self.assertIsInstance(local_scorer, OpenAIJudgeScorer)
            self.assertEqual(local_scorer._api_key, "EMPTY")

            # Explicit api_key_env fails fast if missing
            with self.assertRaises(DataError) as ctx2:
                load_plugin("scorer", "openai-judge", model="gpt-4o-mini", api_key_env="CUSTOM_JUDGE_KEY")
            self.assertEqual(ctx2.exception.code, "missing_api_key")

            # Direct api_key option works
            direct = load_plugin("scorer", "openai-judge", model="gpt-4o-mini", api_key="sk-direct")
            self.assertEqual(direct._api_key, "sk-direct")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-oai", "OPENAI_BASE_URL": "http://oai.local/v1"}, clear=True):
            env_scorer = load_plugin("scorer", "openai-judge", model="gpt-4o-mini")
            self.assertEqual(env_scorer._api_key, "sk-oai")
            self.assertEqual(env_scorer.base_url, "http://oai.local/v1")

    def test_concurrent_scoring_criteria_cache_and_details_parquet(self):
        records = [
            _make_record("r1", "What is 2+2?", "4, because adding two and two yields four."),
            _make_record("r2", "Explain gravity", "Stuff falls."),
            _make_record("r3", "Write Python fib", "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"),
        ]
        meta = [
            {"record_id": "r1", "domain": "math", "lang": "en", "quality_score": 0.6},
            {"record_id": "r2", "domain": "science", "lang": "en", "quality_score": 0.5},
            {"record_id": "r3", "domain": "code", "lang": "en", "quality_score": 0.8},
        ]

        def responder(body):
            user_text = body["messages"][1]["content"]
            if "2+2" in user_text:
                return '{"scores": {"accuracy": 5, "clarity": 5}, "reason": "Perfect"}'
            if "gravity" in user_text:
                return '{"scores": {"accuracy": 3, "clarity": 1}, "reason": "Too brief"}'
            return '{"scores": {"accuracy": 5, "clarity": 4}, "reason": "Good code"}'

        client = FakeOpenAIClient(responder)
        cache_path = self.root / "judge_cache.jsonl"
        details_parquet = self.root / "judge_details.parquet"

        scorer = OpenAIJudgeScorer(
            model="judge-v1",
            criteria={"accuracy": {"weight": 0.5, "description": "Correct"}, "clarity": 0.5},
            workers=3,
            cache_path=str(cache_path),
            details_path=str(details_parquet),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            progress=False,
            client=client,
        )
        scores = scorer.score_batch(records, meta)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(
            client.calls[0]["tool_choice"],
            {"type": "function", "function": {"name": "submit_judge_score"}},
        )
        self.assertEqual(client.calls[0]["tools"][0]["function"]["name"], "submit_judge_score")
        self.assertEqual(
            client.calls[0]["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        # r1: avg=5 -> 1.0; r2: avg=2 -> 0.25; r3: avg=4.5 -> 0.875
        self.assertEqual(scores, [1.0, 0.25, 0.875])
        self.assertEqual(scorer.last_stats["scored"], 3)
        self.assertEqual(scorer.last_stats["cached"], 0)
        self.assertTrue(details_parquet.exists())

        # Parquet details are directly reusable with merge_external_scores
        merged = merge_external_scores(meta, details_parquet)
        self.assertAlmostEqual(merged[0]["quality_score"], 1.0, places=4)
        self.assertAlmostEqual(merged[1]["quality_score"], 0.25, places=4)
        table = pq.read_table(details_parquet)
        self.assertEqual(table["reason"].to_pylist(), ["Perfect", "Too brief", "Good code"])

        # Second run reuses disk cache with zero API calls
        client2 = FakeOpenAIClient(responder)
        scorer2 = OpenAIJudgeScorer(
            model="judge-v1",
            criteria={"accuracy": {"weight": 0.5, "description": "Correct"}, "clarity": 0.5},
            workers=2,
            cache_path=str(cache_path),
            progress=False,
            client=client2,
        )
        scores2 = scorer2.score_batch(records, meta)
        self.assertEqual(scores2, scores)
        self.assertEqual(len(client2.calls), 0)
        self.assertEqual(scorer2.last_stats["cached"], 3)

    def test_retries_and_fallback_and_blending(self):
        records = [
            _make_record("ok_after_retry", "Q1", "A1"),
            _make_record("always_bad", "Q2", "A2"),
        ]
        meta = [
            {"record_id": "ok_after_retry", "quality_score": 0.5},
            {"record_id": "always_bad", "quality_score": 0.42},
        ]
        attempts = {"Q1": 0, "Q2": 0}

        def responder(body):
            txt = body["messages"][1]["content"]
            if "Q1" in txt:
                attempts["Q1"] += 1
                if attempts["Q1"] == 1:
                    return "garbled output"
                return '{"score": 5, "reason": "recovered"}'
            attempts["Q2"] += 1
            err = APIError("rate limit", request=None, body=None)
            err.status_code = 429
            return err

        client = FakeOpenAIClient(responder)
        details_jsonl = self.root / "details.jsonl"
        scorer = OpenAIJudgeScorer(
            model="judge-v1",
            workers=1,
            max_retries=2,
            retry_backoff=0.0,
            on_error="fallback",
            blend_heuristic_weight=0.2,
            details_path=str(details_jsonl),
            progress=False,
            client=client,
        )
        scores = scorer.score_batch(records, meta)
        # Q1 recovered on attempt 2: judge_norm=1.0 blended 0.8*1.0 + 0.2*0.5 = 0.9
        self.assertAlmostEqual(scores[0], 0.9)
        # Q2 failed after 1 + 2 retries -> falls back to metadata quality_score 0.42
        self.assertAlmostEqual(scores[1], 0.42)
        self.assertEqual(attempts["Q1"], 2)
        self.assertEqual(attempts["Q2"], 3)
        self.assertEqual(scorer.last_stats["errors"], 1)

        detail_rows = [
            json.loads(line)
            for line in details_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertIn("judge_api_error", detail_rows[1]["error"])

        # Strict mode raises DataError
        strict_scorer = OpenAIJudgeScorer(
            model="judge-v1",
            workers=1,
            max_retries=0,
            on_error="raise",
            progress=False,
            client=FakeOpenAIClient(responder),
        )
        with self.assertRaises(DataError) as ctx:
            strict_scorer.score_batch([records[1]], [meta[1]])
        self.assertEqual(ctx.exception.code, "judge_api_error")

    def test_sft_recipe_integration_with_openai_judge(self):
        raw = self.root / "raw.jsonl"
        write_jsonl(
            raw,
            [
                {
                    "id": "weak_answer",
                    "messages": [
                        {"role": "user", "content": "Explain binary search with complexity."},
                        {"role": "assistant", "content": "Split list in half."},
                    ],
                },
                {
                    "id": "strong_answer",
                    "messages": [
                        {"role": "user", "content": "Explain binary search with complexity."},
                        {
                            "role": "assistant",
                            "content": "Binary search halves a sorted array each step, giving O(log n) time and O(1) space.",
                        },
                    ],
                },
            ],
        )
        prompt_file = self.root / "judge_prompt.txt"
        prompt_file.write_text(
            'Rate helpfulness from 1 to 5. Return {"score": <1-5>, "reason": "..."}.',
            encoding="utf-8",
        )
        recipe_path = self.root / "recipe.yaml"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-recipe",
                    "run_name": "judge-test",
                    "output_dir": "out",
                    "progress": False,
                    "sources": [
                        {
                            "name": "algo",
                            "path": "raw.jsonl",
                            "format": "openai",
                            "domain": "code",
                            "lang": "en",
                        }
                    ],
                    "annotate": {
                        "scorer": {
                            "backend": "openai-judge",
                            "options": {
                                "model": "judge-test-model",
                                "base_url": "http://localhost:8000/v1",
                                "prompt_file": "judge_prompt.txt",
                                "workers": 2,
                                "details_path": "out/judge_scores.parquet",
                            },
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

        def fake_responder(body):
            txt = body["messages"][1]["content"]
            if "O(log n)" in txt:
                return '{"score": 5, "reason": "Complete and accurate"}'
            return '{"score": 2, "reason": "Missing complexity"}'

        fake_client = FakeOpenAIClient(fake_responder)
        with patch("datautil.conversation.judge.OpenAI", return_value=fake_client):
            manifest = run_sft_recipe(recipe_path)

        self.assertEqual(manifest["summary"]["total_records"], 1)
        self.assertEqual(manifest["scorer_stats"]["model"], "judge-test-model")
        self.assertEqual(manifest["scorer_stats"]["scored"], 2)
        self.assertTrue((self.root / "out" / "judge_scores.parquet").exists())
        self.assertTrue((self.root / "out" / ".cache" / "judge_cache.jsonl").exists())
        train_text = (self.root / "out" / "data" / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("O(log n)", train_text)
        audit_md = (self.root / "out" / "audit_report.md").read_text(encoding="utf-8")
        self.assertIn("## Scorer Summary", audit_md)
        self.assertIn("judge-test-model", audit_md)

    def test_tool_calling_output_mode_single_and_criteria(self):
        single_schema = build_judge_tool_schema(scale_min=1, scale_max=5)
        self.assertEqual(single_schema["type"], "function")
        self.assertEqual(single_schema["function"]["name"], "submit_judge_score")
        self.assertIn("score", single_schema["function"]["parameters"]["properties"])

        crit_schema = build_judge_tool_schema(
            tool_name="grade_sample",
            scale_min=1,
            scale_max=10,
            criteria={"accuracy": (0.6, "Correct"), "clarity": (0.4, "Clear")},
        )
        self.assertEqual(crit_schema["function"]["name"], "grade_sample")
        scores_prop = crit_schema["function"]["parameters"]["properties"]["scores"]
        self.assertEqual(sorted(scores_prop["required"]), ["accuracy", "clarity"])
        self.assertEqual(scores_prop["properties"]["accuracy"]["maximum"], 10)

        records = [
            _make_record("t1", "Explain quicksort", "Quicksort partitions around a pivot in O(n log n) average time."),
            _make_record("t2", "Explain mergesort", "Mergesort divides and merges sorted halves in O(n log n) time."),
        ]

        def responder(body):
            self.assertIn("tools", body)
            self.assertEqual(
                body["tool_choice"],
                {"type": "function", "function": {"name": "grade_sample"}},
            )
            self.assertNotIn("response_format", body)
            txt = body["messages"][1]["content"]
            if "quicksort" in txt:
                return _mock_completion(
                    text=None,
                    tool_calls=[
                        _mock_tool_call(
                            "grade_sample",
                            '{"scores": {"accuracy": 9, "clarity": 9}, "reason": "Great"}',
                        )
                    ],
                )
            # Server ignoring tool_choice and replying in content still parses cleanly
            return _mock_completion(
                text='{"scores": {"accuracy": 7, "clarity": 5}, "reason": "Fallback content"}',
                tool_calls=[],
            )

        client = FakeOpenAIClient(responder)
        scorer = OpenAIJudgeScorer(
            model="judge-tool-v1",
            tool_name="grade_sample",
            scale_min=1,
            scale_max=10,
            criteria={"accuracy": 0.5, "clarity": 0.5},
            workers=1,
            progress=False,
            client=client,
        )
        self.assertIn("grade_sample", scorer.system_prompt)
        scores = scorer.score_batch(records)
        # t1: avg=9 on [1,10] -> 8/9 = 0.8889; t2: avg=6 on [1,10] -> 5/9 = 0.5556
        self.assertAlmostEqual(scores[0], 0.8889, places=4)
        self.assertAlmostEqual(scores[1], 0.5556, places=4)
        self.assertEqual(scorer.last_results[0].reason, "Great")
        self.assertEqual(scorer.last_results[1].reason, "Fallback content")

        with self.assertRaises(DataError) as ctx:
            OpenAIJudgeScorer(model="m", tool_name="  ", client=client)
        self.assertEqual(ctx.exception.code, "invalid_judge_config")


if __name__ == "__main__":
    unittest.main()

