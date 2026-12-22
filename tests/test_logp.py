"""Tests for the OpenAI-compatible /v1/completions logp, PPL, and IFD scorer plugin."""

from __future__ import annotations

import json
import math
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
from datautil.conversation.logp import (
    OpenAILogpScorer,
    compute_ppl,
    extract_choice_logprobs,
    split_sliding_windows,
    summarize_logprobs,
    transform_logp_score,
)
from datautil.conversation.metadata import merge_external_scores
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.recipe import run_sft_recipe


def _make_record(rid: str, user: str, assistant: str) -> DatasetRecord:
    return DatasetRecord(
        record_id=rid,
        source_location=f"test.jsonl:{rid}",
        conversation=Conversation(
            messages=[
                Message(role="user", content=user),
                Message(role="assistant", content=assistant),
            ]
        ),
    )


def _char_level_choice(
    text: str,
    *,
    per_token_lp: float,
    index: int = 0,
    include_offsets: bool = True,
    trailing_tokens: int = 0,
) -> SimpleNamespace:
    """Build a mock OpenAI completion choice with 1 token per word."""
    words: list[tuple[int, str]] = []
    pos = 0
    for part in text.split(" "):
        if part:
            words.append((pos, part))
        pos += len(part) + 1
    if not words:
        words = [(0, text)]
    token_lps: list[float | None] = [None] + [per_token_lp] * max(0, len(words) - 1)
    offsets = [w[0] for w in words]
    for _ in range(trailing_tokens):
        token_lps.append(-9.9)
        offsets.append(len(text))
    lp_obj = SimpleNamespace(
        token_logprobs=token_lps,
        text_offset=offsets if include_offsets else None,
    )
    return SimpleNamespace(index=index, logprobs=lp_obj)


class FakeCompletionsClient:
    def __init__(self, responder) -> None:
        self.calls: list[dict] = []
        self._responder = responder
        self.completions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        result = self._responder(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self) -> None:
        pass


class LogpHelpersTests(DatautilTestCase):
    def test_extract_summarize_and_sliding_windows(self):
        ch = _char_level_choice("alpha beta gamma delta", per_token_lp=-1.0, trailing_tokens=1)
        lps, offs = extract_choice_logprobs(ch, drop_trailing=1)
        self.assertEqual(lps, [None, -1.0, -1.0, -1.0])
        self.assertEqual(len(offs), 4)

        total, count = summarize_logprobs(lps, offs, start_char_offset=0)
        self.assertAlmostEqual(total, -3.0)
        self.assertEqual(count, 3)

        # Slice starting at "gamma" (offset 11)
        sub_total, sub_count = summarize_logprobs(lps, offs, start_char_offset=11)
        self.assertAlmostEqual(sub_total, -2.0)
        self.assertEqual(sub_count, 2)

        windows = split_sliding_windows("abcdefghij", window_chars=4, stride_chars=2)
        self.assertEqual(windows, [("abcd", 0), ("cdef", 2), ("efgh", 2), ("ghij", 2)])

    def test_score_plugins(self):
        self.assertAlmostEqual(
            transform_logp_score(mean_nll=1.0, ppl=math.e, ifd=None, score_plugin="low_ppl"),
            0.5,
        )
        self.assertAlmostEqual(
            transform_logp_score(mean_nll=1.0, ppl=math.e, ifd=None, score_plugin="high_ppl"),
            0.5,
        )
        self.assertEqual(
            transform_logp_score(mean_nll=4.0, ppl=54.6, ifd=None, score_plugin="low_ppl", max_ppl=20.0),
            0.0,
        )
        # band_ppl peaks at target_ppl
        at_target = transform_logp_score(
            mean_nll=math.log(10.0), ppl=10.0, ifd=None, score_plugin="band_ppl", target_ppl=10.0
        )
        away = transform_logp_score(
            mean_nll=math.log(50.0), ppl=50.0, ifd=None, score_plugin="band_ppl", target_ppl=10.0
        )
        self.assertAlmostEqual(at_target, 1.0)
        self.assertLess(away, at_target)
        # IFD > max_ifd penalized to 0.0
        self.assertAlmostEqual(
            transform_logp_score(mean_nll=1.0, ppl=2.7, ifd=0.75, score_plugin="ifd", max_ifd=1.0),
            0.75,
        )
        self.assertEqual(
            transform_logp_score(mean_nll=1.0, ppl=2.7, ifd=1.25, score_plugin="ifd", max_ifd=1.0),
            0.0,
        )


class OpenAILogpScorerTests(DatautilTestCase):
    def test_plugin_registration_and_credentials(self):
        avail = list_plugins("scorer")
        for name in ("openai-logp", "logp", "openai-ppl"):
            self.assertIn(name, avail)

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(DataError) as ctx:
                load_plugin("scorer", "openai-logp")
            self.assertEqual(ctx.exception.code, "missing_model")

            local = load_plugin("scorer", "logp", model="small-lm", base_url="http://localhost:8000/v1")
            self.assertIsInstance(local, OpenAILogpScorer)
            self.assertEqual(local._api_key, "EMPTY")

            with self.assertRaises(DataError) as ctx2:
                load_plugin("scorer", "openai-ppl", model="small-lm", api_key_env="MISSING_LOGP_KEY")
            self.assertEqual(ctx2.exception.code, "missing_api_key")

            direct = load_plugin("scorer", "openai-logp", model="small-lm", api_key="sk-123")
            self.assertEqual(direct._api_key, "sk-123")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-oai", "OPENAI_BASE_URL": "http://vllm/v1"}, clear=True):
            env_sc = load_plugin("scorer", "openai-logp", model="small-lm")
            self.assertEqual(env_sc._api_key, "sk-oai")
            self.assertEqual(env_sc.base_url, "http://vllm/v1")

    def test_sequence_batched_cache_and_parquet_export(self):
        texts = [
            "one two three four",
            "alpha beta gamma delta",
            "red green blue yellow",
        ]

        def responder(body):
            prompts = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
            self.assertTrue(body["echo"])
            self.assertEqual(body["logprobs"], 1)
            choices = []
            for idx, p in enumerate(prompts):
                lp = -0.5 if "one" in p else (-2.0 if "alpha" in p else -1.0)
                choices.append(_char_level_choice(p, per_token_lp=lp, index=idx))
            return SimpleNamespace(choices=choices)

        client = FakeCompletionsClient(responder)
        cache_path = self.root / "logp_cache.jsonl"
        details_parquet = self.root / "logp_details.parquet"
        scorer = OpenAILogpScorer(
            model="astrai-small-1b",
            mode="sequence",
            batch_size=2,
            workers=1,
            cache_path=str(cache_path),
            details_path=str(details_parquet),
            progress=False,
            client=client,
        )
        results = scorer.score_texts(texts, record_ids=["d1", "d2", "d3"])
        # 3 texts with batch_size=2 -> 2 batched API calls
        self.assertEqual(len(client.calls), 2)
        self.assertAlmostEqual(results[0].mean_nll, 0.5, places=4)
        self.assertAlmostEqual(results[0].ppl, compute_ppl(0.5), places=3)
        self.assertAlmostEqual(results[1].mean_nll, 2.0, places=4)
        self.assertGreater(results[0].quality_score, results[2].quality_score)
        self.assertGreater(results[2].quality_score, results[1].quality_score)

        # Parquet details compatible with merge_external_scores
        merged = merge_external_scores(
            [{"record_id": "d1", "quality_score": 0.1}, {"record_id": "d2", "quality_score": 0.1}],
            details_parquet,
        )
        self.assertAlmostEqual(merged[0]["quality_score"], results[0].quality_score, places=4)
        table = pq.read_table(details_parquet)
        self.assertEqual(table["token_count"].to_pylist(), [3, 3, 3])

        # Second run hits disk cache with zero API calls
        client2 = FakeCompletionsClient(responder)
        scorer2 = OpenAILogpScorer(
            model="astrai-small-1b",
            mode="sequence",
            cache_path=str(cache_path),
            progress=False,
            client=client2,
        )
        results2 = scorer2.score_texts(texts, record_ids=["d1", "d2", "d3"])
        self.assertEqual(len(client2.calls), 0)
        self.assertEqual(scorer2.last_stats["cached"], 3)
        self.assertEqual([r.quality_score for r in results2], [r.quality_score for r in results])

    def test_conditional_and_ifd_modes_and_prefix_fallback(self):
        rec = _make_record("c1", "Explain gravity simply", "Gravity pulls masses toward each other")

        # Conditional with text_offset (1 API call)
        def cond_responder(body):
            p = body["prompt"]
            return SimpleNamespace(choices=[_char_level_choice(p, per_token_lp=-1.5, include_offsets=True)])

        c_client = FakeCompletionsClient(cond_responder)
        cond_scorer = OpenAILogpScorer(
            model="small-lm",
            mode="conditional",
            workers=1,
            progress=False,
            client=c_client,
        )
        cond_scores = cond_scorer.score_batch([rec])
        self.assertEqual(len(c_client.calls), 1)
        self.assertAlmostEqual(cond_scorer.last_results[0].mean_nll, 1.5, places=4)
        self.assertAlmostEqual(cond_scores[0], 1.0 / 2.5, places=4)

        # Conditional without text_offset falls back to prefix subtraction (2 API calls)
        def no_offset_responder(body):
            p = body["prompt"]
            return SimpleNamespace(choices=[_char_level_choice(p, per_token_lp=-1.5, include_offsets=False)])

        no_off_client = FakeCompletionsClient(no_offset_responder)
        cond_no_off = OpenAILogpScorer(
            model="small-lm",
            mode="conditional",
            workers=1,
            progress=False,
            client=no_off_client,
        )
        cond_no_off.score_batch([rec])
        self.assertEqual(len(no_off_client.calls), 2)
        self.assertAlmostEqual(cond_no_off.last_results[0].mean_nll, 1.5, places=4)

        # IFD mode: cond mean_nll=1.0 (ppl=e), uncond mean_nll=2.0 (ppl=e^2) -> IFD = e^-1 ~= 0.3679
        def ifd_responder(body):
            p = body["prompt"]
            lp = -1.0 if "Explain gravity" in p else -2.0
            return SimpleNamespace(choices=[_char_level_choice(p, per_token_lp=lp, include_offsets=True)])

        ifd_client = FakeCompletionsClient(ifd_responder)
        ifd_scorer = OpenAILogpScorer(
            model="small-lm",
            mode="ifd",
            workers=1,
            progress=False,
            client=ifd_client,
        )
        ifd_scores = ifd_scorer.score_batch([rec])
        expected_ifd = math.exp(1.0) / math.exp(2.0)
        self.assertAlmostEqual(ifd_scorer.last_results[0].ifd, expected_ifd, places=3)
        self.assertAlmostEqual(ifd_scores[0], expected_ifd, places=3)

    def test_max_tokens_zero_fallback_sliding_window_and_errors(self):
        # Server rejects max_tokens=0 with 400 -> auto switches to max_tokens=1 and strips trailing token
        def strict_server(body):
            if body["max_tokens"] == 0:
                err = APIError("max_tokens must be >= 1", request=None, body=None)
                err.status_code = 400
                return err
            prompts = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
            return SimpleNamespace(
                choices=[
                    _char_level_choice(p, per_token_lp=-0.8, index=i, trailing_tokens=1)
                    for i, p in enumerate(prompts)
                ]
            )

        client = FakeCompletionsClient(strict_server)
        scorer = OpenAILogpScorer(
            model="strict-lm",
            mode="sequence",
            window_chars=24,
            stride_chars=12,
            workers=1,
            progress=False,
            client=client,
        )
        long_text = "word01 word02 word03 word04 word05 word06 word07 word08"
        res = scorer.score_texts([long_text], record_ids=["long1"])
        # First call tried max_tokens=0 (400), then retried with max_tokens=1
        self.assertEqual(client.calls[0]["max_tokens"], 0)
        self.assertEqual(client.calls[1]["max_tokens"], 1)
        self.assertAlmostEqual(res[0].mean_nll, 0.8, places=4)

        # Fallback vs raise on persistent 429
        def failing_server(_body):
            err = APIError("rate limit", request=None, body=None)
            err.status_code = 429
            return err

        fb_scorer = OpenAILogpScorer(
            model="strict-lm",
            max_retries=1,
            retry_backoff=0.0,
            on_error="fallback",
            progress=False,
            client=FakeCompletionsClient(failing_server),
        )
        rec = _make_record("e1", "Hi", "Hello there")
        fb_scores = fb_scorer.score_batch([rec], [{"record_id": "e1", "quality_score": 0.37}])
        self.assertAlmostEqual(fb_scores[0], 0.37)
        self.assertEqual(fb_scorer.last_stats["errors"], 1)

        strict_scorer = OpenAILogpScorer(
            model="strict-lm",
            max_retries=0,
            on_error="raise",
            progress=False,
            client=FakeCompletionsClient(failing_server),
        )
        with self.assertRaises(DataError) as ctx:
            strict_scorer.score_batch([rec])
        self.assertEqual(ctx.exception.code, "logp_api_error")

    def test_sft_recipe_integration_with_openai_logp(self):
        raw = self.root / "raw.jsonl"
        write_jsonl(
            raw,
            [
                {
                    "id": "noisy",
                    "messages": [
                        {"role": "user", "content": "Explain binary search clearly."},
                        {"role": "assistant", "content": "garbled noisy answer text here"},
                    ],
                },
                {
                    "id": "clean",
                    "messages": [
                        {"role": "user", "content": "Explain binary search clearly."},
                        {"role": "assistant", "content": "clean fluent explanation of binary search"},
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
                    "run_name": "logp-test",
                    "output_dir": "out",
                    "progress": False,
                    "sources": [
                        {"name": "algo", "path": "raw.jsonl", "format": "openai", "domain": "code", "lang": "en"}
                    ],
                    "annotate": {
                        "scorer": {
                            "backend": "openai-logp",
                            "options": {
                                "model": "astrai-small-1b",
                                "base_url": "http://localhost:8000/v1",
                                "mode": "conditional",
                                "details_path": "out/logp_scores.parquet",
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
            p = body["prompt"]
            lp = -0.3 if "clean fluent" in p else -3.5
            return SimpleNamespace(choices=[_char_level_choice(p, per_token_lp=lp)])

        fake_client = FakeCompletionsClient(fake_responder)
        with patch("datautil.conversation.logp.OpenAI", return_value=fake_client):
            manifest = run_sft_recipe(recipe_path)

        self.assertEqual(manifest["summary"]["total_records"], 1)
        self.assertEqual(manifest["scorer_stats"]["model"], "astrai-small-1b")
        self.assertEqual(manifest["scorer_stats"]["mode"], "conditional")
        self.assertGreater(manifest["scorer_stats"]["mean_ppl"], 1.0)
        self.assertTrue((self.root / "out" / "logp_scores.parquet").exists())
        self.assertTrue((self.root / "out" / ".cache" / "logp_cache.jsonl").exists())
        train_text = (self.root / "out" / "data" / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("clean fluent", train_text)
        audit_md = (self.root / "out" / "audit_report.md").read_text(encoding="utf-8")
        self.assertIn("## Scorer Summary", audit_md)
        self.assertIn("Mean PPL", audit_md)

    def test_custom_score_plugin_script_dotted_and_callable(self):
        plugin_dir = self.root / "plugins"
        plugin_dir.mkdir(parents=True, exist_ok=True)
        script = plugin_dir / "my_score.py"
        script.write_text(
            "def score(m):\n"
            "    return 0.91 if m['domain'] == 'math' and m['ppl'] < 10 else 0.11\n"
            "\n"
            "def prefer_high_nll(m):\n"
            "    return min(1.0, m['mean_nll'] / 4.0)\n",
            encoding="utf-8",
        )

        recs = [
            _make_record("m1", "Solve x+1=2", "x equals one clearly"),
            _make_record("g1", "Say hi", "hello world there"),
        ]
        meta = [
            {"record_id": "m1", "domain": "math", "lang": "en", "quality_score": 0.5},
            {"record_id": "g1", "domain": "chat", "lang": "en", "quality_score": 0.5},
        ]

        def responder(body):
            prompts = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
            return SimpleNamespace(
                choices=[
                    _char_level_choice(p, per_token_lp=(-0.5 if "Solve" in p else -2.0), index=i)
                    for i, p in enumerate(prompts)
                ]
            )

        cache_path = self.root / "custom_cache.jsonl"
        client1 = FakeCompletionsClient(responder)
        # 1) Standalone script path defaulting to `score` function
        scorer1 = OpenAILogpScorer(
            model="small-lm",
            score_plugin=str(script),
            cache_path=str(cache_path),
            progress=False,
            client=client1,
        )
        scores1 = scorer1.score_batch(recs, meta)
        self.assertEqual(scores1, [0.91, 0.11])
        self.assertEqual(len(client1.calls), 1)

        # 2) Swap to a different function in script -> 0 new API calls (reuses raw logp cache!)
        client2 = FakeCompletionsClient(responder)
        scorer2 = OpenAILogpScorer(
            model="small-lm",
            score_plugin=f"{script}:prefer_high_nll",
            cache_path=str(cache_path),
            progress=False,
            client=client2,
        )
        scores2 = scorer2.score_batch(recs, meta)
        self.assertEqual(len(client2.calls), 0)
        self.assertAlmostEqual(scores2[0], 0.5 / 4.0, places=4)
        self.assertAlmostEqual(scores2[1], 2.0 / 4.0, places=4)

        # 3) Direct Python callable & dotted module path
        scorer3 = OpenAILogpScorer(
            model="small-lm",
            score_plugin=lambda m: 0.77 if m["token_count"] > 0 else 0.0,
            cache_path=str(cache_path),
            progress=False,
            client=FakeCompletionsClient(responder),
        )
        self.assertEqual(scorer3.score_batch(recs, meta), [0.77, 0.77])

        scorer4 = OpenAILogpScorer(
            model="small-lm",
            score_plugin="test_logp:dotted_custom_rule",
            cache_path=str(cache_path),
            progress=False,
            client=FakeCompletionsClient(responder),
        )
        self.assertEqual(scorer4.score_batch(recs, meta), [0.88, 0.22])

        # 4) Relative .py script path in sft-recipe YAML resolves against recipe directory
        raw = self.root / "recipe_raw.jsonl"
        write_jsonl(
            raw,
            [
                {
                    "id": "a",
                    "messages": [
                        {"role": "user", "content": "Same prompt for plugin test"},
                        {"role": "assistant", "content": "low nll answer"},
                    ],
                },
                {
                    "id": "b",
                    "messages": [
                        {"role": "user", "content": "Same prompt for plugin test"},
                        {"role": "assistant", "content": "high nll answer"},
                    ],
                },
            ],
        )
        recipe_path = self.root / "plugin_recipe.yaml"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-recipe",
                    "output_dir": "plugin_out",
                    "progress": False,
                    "sources": [{"name": "s", "path": "recipe_raw.jsonl", "format": "openai", "domain": "qa", "lang": "en"}],
                    "annotate": {
                        "scorer": {
                            "backend": "openai-logp",
                            "options": {
                                "model": "small-lm",
                                "base_url": "http://localhost:8000/v1",
                                "score_plugin": "plugins/my_score.py:prefer_high_nll",
                            },
                        }
                    },
                    "dedup": {"resolver": "quality_score", "stages": [{"name": "u", "type": "exact", "fields": ["user"]}]},
                    "export": {"format": "jsonl", "num_shards": 1},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        def recipe_resp(body):
            prompts = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
            return SimpleNamespace(
                choices=[
                    _char_level_choice(p, per_token_lp=(-3.0 if "high nll" in p else -0.4), index=i)
                    for i, p in enumerate(prompts)
                ]
            )

        with patch("datautil.conversation.logp.OpenAI", return_value=FakeCompletionsClient(recipe_resp)):
            manifest = run_sft_recipe(recipe_path)
        self.assertEqual(manifest["summary"]["total_records"], 1)
        out_txt = (self.root / "plugin_out" / "data" / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("high nll answer", out_txt)

        # Missing script raises invalid_logp_config
        with self.assertRaises(DataError) as ctx:
            OpenAILogpScorer(model="small-lm", score_plugin=str(plugin_dir / "missing.py"), client=client1)
        self.assertEqual(ctx.exception.code, "invalid_logp_config")

    def test_batched_conditional_ifd_inflight_dedup_and_cache_error_handling(self):
        # Built-in score_plugin entries are discoverable via unified registry
        self.assertTrue({"low_ppl", "high_ppl", "band_ppl", "ifd"}.issubset(set(list_plugins("score_plugin"))))

        recs = [
            _make_record("r1", "Q one", "Answer one clear"),
            _make_record("r2", "Q two", "Answer two clear"),
            _make_record("r3", "Q three", "Answer three clear"),
        ]

        def batch_responder(body):
            prompts = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
            return SimpleNamespace(
                choices=[
                    _char_level_choice(p, per_token_lp=(-1.0 if "Q " in p else -2.0), index=i)
                    for i, p in enumerate(prompts)
                ]
            )

        # Conditional mode batches all 3 records into 1 API call
        c_client = FakeCompletionsClient(batch_responder)
        cond_sc = OpenAILogpScorer(
            model="small-lm", mode="conditional", batch_size=4, workers=1, progress=False, client=c_client
        )
        cond_scores = cond_sc.score_batch(recs)
        self.assertEqual(len(c_client.calls), 1)
        self.assertEqual(len(cond_scores), 3)
        self.assertAlmostEqual(cond_scores[0], 0.5, places=4)

        # IFD mode batches all 3 records into 2 API calls (full batch + response batch)
        i_client = FakeCompletionsClient(batch_responder)
        ifd_sc = OpenAILogpScorer(
            model="small-lm", mode="ifd", batch_size=4, workers=1, progress=False, client=i_client
        )
        ifd_scores = ifd_sc.score_batch(recs)
        self.assertEqual(len(i_client.calls), 2)
        expected_ifd = math.exp(1.0) / math.exp(2.0)
        for sc in ifd_scores:
            self.assertAlmostEqual(sc, expected_ifd, places=3)

        # In-flight deduplication: 2 identical records with different domain metadata trigger only 1 prompt
        dup_recs = [
            _make_record("d1", "Same Q", "Same answer text"),
            _make_record("d2", "Same Q", "Same answer text"),
            _make_record("d3", "Other Q", "Other answer text"),
        ]
        dup_meta = [
            {"record_id": "d1", "domain": "math", "quality_score": 0.4},
            {"record_id": "d2", "domain": "chat", "quality_score": 0.4},
            {"record_id": "d3", "domain": "math", "quality_score": 0.4},
        ]
        cache_path = self.root / "dedup_cache.jsonl"
        d_client = FakeCompletionsClient(batch_responder)
        d_sc = OpenAILogpScorer(
            model="small-lm",
            mode="sequence",
            batch_size=8,
            workers=1,
            cache_path=str(cache_path),
            score_plugin=lambda m: 0.9 if m["domain"] == "math" else 0.3,
            progress=False,
            client=d_client,
        )
        d_scores = d_sc.score_batch(dup_recs, dup_meta)
        self.assertEqual(d_scores, [0.9, 0.3, 0.9])
        self.assertEqual(len(d_client.calls), 1)
        # Only 2 unique prompts sent, and only 2 cache lines written
        self.assertEqual(len(d_client.calls[0]["prompt"]), 2)
        cache_lines = [ln for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(cache_lines), 2)

        # Cache hit path respects on_error="fallback" and on_error="raise" when score_plugin fails
        def flaky_plugin(m):
            if m["record_id"] == "d2":
                raise RuntimeError("boom on cached item")
            return 0.8

        fb_cached = OpenAILogpScorer(
            model="small-lm",
            mode="sequence",
            cache_path=str(cache_path),
            score_plugin=flaky_plugin,
            on_error="fallback",
            progress=False,
            client=FakeCompletionsClient(batch_responder),
        )
        fb_res = fb_cached.score_batch(dup_recs, dup_meta)
        self.assertEqual(fb_res, [0.8, 0.4, 0.8])
        self.assertEqual(fb_cached.last_stats["errors"], 1)

        strict_cached = OpenAILogpScorer(
            model="small-lm",
            mode="sequence",
            cache_path=str(cache_path),
            score_plugin=flaky_plugin,
            on_error="raise",
            progress=False,
            client=FakeCompletionsClient(batch_responder),
        )
        with self.assertRaises(DataError) as err_ctx:
            strict_cached.score_batch(dup_recs, dup_meta)
        self.assertEqual(err_ctx.exception.code, "score_plugin_error")

        # Unified common.plugins loader can also load standalone .py scorer plugins directly
        scorer_script = self.root / "standalone_scorer.py"
        scorer_script.write_text(
            "class MiniScorer:\n"
            "    def __init__(self, val=0.66):\n"
            "        self.val = val\n"
            "    def score_batch(self, records, metadata=None):\n"
            "        return [self.val for _ in records]\n",
            encoding="utf-8",
        )
        mini = load_plugin("scorer", f"{scorer_script}:MiniScorer", val=0.73)
        self.assertEqual(mini.score_batch(recs), [0.73, 0.73, 0.73])


def dotted_custom_rule(metrics: dict) -> float:
    return 0.88 if metrics["domain"] == "math" else 0.22


if __name__ == "__main__":
    unittest.main()


