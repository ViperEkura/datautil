"""Tests for cache hit rate improvements, prefix alignment, and cost-saving optimizations."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from datautil.common.jsonl_store import AppendOnlyJsonlLog, resolve_shared_cache_dir
from datautil.common.llm_client import UsageCounter
from datautil.conversation.cascade_scorer import CascadeScorer
from datautil.conversation.classification import OpenAICompatibleClassifier
from datautil.conversation.judge import OpenAIJudgeScorer
from datautil.conversation.logp import OpenAILogpScorer
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.recipe import run_sft_recipe
from datautil.conversation.synth import (
    BudgetConfig,
    BudgetTracker,
    EvolInstructStrategy,
    FillerConfig,
    InteractiveToolFiller,
    ModelEndpointConfig,
    OpenAIToolClient,
    SeedItem,
    SeedPool,
    TaskSpec,
    ToolFillFiller,
    run_sft_synth,
)
from datautil.conversation.synth.config import VerifierSpec


def _rec(rid: str, user: str, assistant: str) -> DatasetRecord:
    return DatasetRecord(
        record_id=rid,
        conversation=Conversation(
            messages=(Message(role="user", content=user), Message(role="assistant", content=assistant))
        ),
        source_location=f"mem:{rid}",
        metadata={},
    )


def _tool_resp(tool_name: str, payload: dict, *, pt: int = 100, cached: int = 80, ct: int = 40):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_meta",
                            function=SimpleNamespace(name=tool_name, arguments=json.dumps(payload, ensure_ascii=False)),
                        )
                    ],
                )
            )
        ],
        usage={
            "prompt_tokens": pt,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    )


def _chat_resp(content: str, *, reasoning: str | None = None, tool_calls: list[dict] | None = None):
    tc_objs = (
        [
            SimpleNamespace(
                id=c["id"],
                function=SimpleNamespace(name=c["name"], arguments=c["arguments"]),
            )
            for c in tool_calls
        ]
        if tool_calls
        else None
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=tc_objs)
            )
        ],
        usage={"prompt_tokens": 50, "prompt_cache_hit_tokens": 40, "completion_tokens": 20, "total_tokens": 70},
    )


class _FakeClient:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))
        self.completions = SimpleNamespace(create=self._create_comp)

    def _create_chat(self, **kwargs):
        self.calls.append(kwargs)
        return self._fn(kwargs, len(self.calls))

    def _create_comp(self, **kwargs):
        self.calls.append(kwargs)
        return self._fn(kwargs, len(self.calls))


class TestCacheAndCostOptimizations(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_buffered_jsonl_log_usage_hit_rate_and_shared_cache_dir(self) -> None:
        log_path = self.root / "buf.jsonl"
        with AppendOnlyJsonlLog(log_path, flush_every=10, flush_interval=60.0) as log:
            for i in range(5):
                log.append({"i": i})
        items = list(AppendOnlyJsonlLog(log_path).iter_items())
        self.assertEqual([x["i"] for x in items], [0, 1, 2, 3, 4])

        uc = UsageCounter()
        uc.record_usage({"prompt_tokens": 200, "prompt_cache_hit_tokens": 150, "completion_tokens": 50})
        self.assertAlmostEqual(uc.cache_hit_rate(), 0.75)
        self.assertAlmostEqual(uc.snapshot()["prompt_cache_hit_rate"], 0.75)

        shared = self.root / "global_cache"
        with patch.dict(os.environ, {"DATAUTIL_CACHE_DIR": str(shared)}):
            self.assertEqual(resolve_shared_cache_dir(self.root / "local"), shared.resolve())

    def test_judge_in_batch_dedup_source_agnostic_cache_reason_toggle_and_logprob_replay(self) -> None:
        cache_file = self.root / "judge_cache.jsonl"
        fake = _FakeClient(lambda _kw, _i: _tool_resp("submit_judge_score", {"score": 4.0}))
        scorer = OpenAIJudgeScorer(
            model="judge-m",
            include_source=False,
            include_reason=False,
            cache_path=str(cache_file),
            workers=1,
            progress=False,
            client=fake,
        )
        # Verify reason is omitted when include_reason=False
        props = scorer.tool_schema["function"]["parameters"]["properties"]
        self.assertNotIn("reason", props)

        # 3 identical records with different `source` + 1 unique -> only 2 API calls!
        recs = [
            _rec("r1", "What is 2+2?", "4"),
            _rec("r2", "What is 2+2?", "4"),
            _rec("r3", "What is 2+2?", "4"),
            _rec("r4", "What is 3+3?", "6"),
        ]
        metas = [
            {"domain": "math", "lang": "en", "source": "src_a"},
            {"domain": "math", "lang": "en", "source": "src_b"},
            {"domain": "math", "lang": "en", "source": "src_c"},
            {"domain": "math", "lang": "en", "source": "src_a"},
        ]
        scores = scorer.score_batch(recs, metas)
        self.assertEqual(len(scores), 4)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(scorer.last_stats["scored"], 2)
        self.assertEqual(scorer.last_stats["cached"], 2)

        # Second run with renamed source hits disk cache with 0 API calls
        fake2 = _FakeClient(lambda _kw, _i: _tool_resp("submit_judge_score", {"score": 1.0}))
        scorer2 = OpenAIJudgeScorer(
            model="judge-m",
            include_source=False,
            include_reason=False,
            cache_path=str(cache_file),
            workers=1,
            progress=False,
            client=fake2,
        )
        scores2 = scorer2.score_batch([_rec("r9", "What is 2+2?", "4")], [{"domain": "math", "lang": "en", "source": "renamed"}])
        self.assertEqual(scores2, [scores[0]])
        self.assertEqual(len(fake2.calls), 0)

        # Logprob cache stores top_logprobs and replays locally when min_logprob_mass changes
        lp_cache = self.root / "judge_lp.jsonl"
        lp_choice = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    logprobs=SimpleNamespace(
                        content=[
                            SimpleNamespace(
                                top_logprobs=[
                                    SimpleNamespace(token="5", logprob=-0.22314355),  # ~0.8
                                    SimpleNamespace(token="4", logprob=-2.30258509),  # ~0.1
                                ]
                            )
                        ]
                    )
                )
            ],
            usage={"prompt_tokens": 50, "completion_tokens": 1, "total_tokens": 51},
        )
        fake_lp = _FakeClient(lambda _kw, _i: lp_choice)
        s_lp1 = OpenAIJudgeScorer(
            model="lp-m",
            scoring_mode="logprob",
            prompt="Rate 1-5",
            min_logprob_mass=0.25,
            cache_path=str(lp_cache),
            workers=1,
            progress=False,
            client=fake_lp,
        )
        out1 = s_lp1.score_batch([_rec("l1", "Q", "A")])
        self.assertEqual(len(fake_lp.calls), 1)

        fake_lp2 = _FakeClient(lambda _kw, _i: lp_choice)
        s_lp2 = OpenAIJudgeScorer(
            model="lp-m",
            scoring_mode="logprob",
            prompt="Rate 1-5",
            min_logprob_mass=0.5,
            cache_path=str(lp_cache),
            workers=1,
            progress=False,
            client=fake_lp2,
        )
        out2 = s_lp2.score_batch([_rec("l1", "Q", "A")])
        self.assertEqual(out2, out1)
        self.assertEqual(len(fake_lp2.calls), 0)

    def test_cascade_scorer_escalates_only_uncertain_band(self) -> None:
        class _StubScorer:
            def __init__(self, vals):
                self.vals = vals
                self.seen: list[str] = []
                self.last_stats = {"model": "stub", "scored": 0, "cached": 0, "errors": 0}

            def score_batch(self, records, metadata=None):
                self.seen = [r.record_id for r in records]
                self.last_stats["scored"] = len(records)
                return self.vals[: len(records)]

        coarse = _StubScorer([0.1, 0.55, 0.92, 0.40])
        fine = _StubScorer([0.88, 0.22])
        cascade = CascadeScorer(coarse=coarse, fine=fine, uncertain_low=0.35, uncertain_high=0.75)
        recs = [_rec(f"id{i}", f"q{i}", f"a{i}") for i in range(4)]
        out = cascade.score_batch(recs)
        self.assertEqual(fine.seen, ["id1", "id3"])
        self.assertEqual(out, [0.1, 0.88, 0.92, 0.22])
        self.assertEqual(cascade.last_stats["escalated"], 2)
        self.assertEqual(cascade.last_stats["escalation_rate"], 0.5)

    def test_logp_short_long_split_length_bucketing_and_ifd_response_dedup(self) -> None:
        def comp_handler(kwargs, _idx):
            prompts = kwargs["prompt"] if isinstance(kwargs["prompt"], list) else [kwargs["prompt"]]
            choices = []
            for idx, p in enumerate(prompts):
                toks = p.split() or ["x"]
                offs = []
                pos = 0
                for t in toks:
                    offs.append(pos)
                    pos += len(t) + 1
                choices.append(
                    SimpleNamespace(
                        index=idx,
                        logprobs=SimpleNamespace(
                            token_logprobs=[None] + [-0.5] * (len(toks) - 1),
                            text_offset=offs,
                        ),
                    )
                )
            return SimpleNamespace(choices=choices, usage={"prompt_tokens": 20 * len(prompts), "total_tokens": 20 * len(prompts)})

        # 1) window_chars=40 with 3 short items (varying lengths) + 1 long item
        fake = _FakeClient(comp_handler)
        scorer = OpenAILogpScorer(
            model="ppl-m",
            mode="sequence",
            window_chars=40,
            stride_chars=20,
            batch_size=8,
            workers=1,
            progress=False,
            client=fake,
        )
        res = scorer.score_texts(
            [
                "medium length text here",  # len 23
                "short",                     # len 5
                "this is a slightly longer short text",  # len 36
                "long " * 15,                # len 75 > 40 -> sliding window
            ]
        )
        self.assertEqual(len(res), 4)
        # First call must batch all 3 short texts sorted by length!
        first_batch = fake.calls[0]["prompt"]
        self.assertIsInstance(first_batch, list)
        self.assertEqual([len(x) for x in first_batch], sorted(len(x) for x in first_batch))
        self.assertEqual(len(first_batch), 3)
        self.assertGreater(scorer.last_stats["usage"]["requests"], 0)

        # 2) IFD deduplicates identical response texts within a batch
        fake_ifd = _FakeClient(comp_handler)
        ifd_scorer = OpenAILogpScorer(
            model="ppl-m",
            mode="ifd",
            batch_size=8,
            workers=1,
            progress=False,
            client=fake_ifd,
        )
        recs = [
            _rec("i1", "Question one?", "Identical shared answer text"),
            _rec("i2", "Question two?", "Identical shared answer text"),
            _rec("i3", "Question three?", "Identical shared answer text"),
        ]
        ifd_scorer.score_batch(recs)
        # Call 1 = 3 conditional prompts; Call 2 = only 1 deduplicated unconditional response!
        self.assertEqual(len(fake_ifd.calls), 2)
        self.assertIsInstance(fake_ifd.calls[1]["prompt"], str)

    def test_classifier_batch_dedup_and_disk_cache(self) -> None:
        cache_path = self.root / "clf_cache.jsonl"
        fake = _FakeClient(lambda _kw, _i: _chat_resp("code"))
        clf = OpenAICompatibleClassifier("http://fake/v1", "clf-m", "EMPTY", cache_path=cache_path)
        clf.client = fake
        recs = [
            _rec("c1", "Write Python binary search", "def bs(): pass"),
            _rec("c2", "Write Python binary search", "def bs(): pass"),
            _rec("c3", "Sort a list in Go", "sort.Ints(a)"),
        ]
        with clf:
            labels = clf.classify_batch(recs, {"code": "coding", "math": "math"})
        self.assertEqual(labels, ["code", "code", "code"])
        self.assertEqual(len(fake.calls), 2)

        # New classifier instance reloads disk cache -> 0 API calls
        fake2 = _FakeClient(lambda _kw, _i: _chat_resp("math"))
        clf2 = OpenAICompatibleClassifier("http://fake/v1", "clf-m", "EMPTY", cache_path=cache_path)
        clf2.client = fake2
        with clf2:
            labels2 = clf2.classify_batch(recs, {"code": "coding", "math": "math"})
        self.assertEqual(labels2, ["code", "code", "code"])
        self.assertEqual(len(fake2.calls), 0)

    def test_sft_recipe_runs_scorer_after_dedup_and_reuses_clean_and_pool_caches(self) -> None:
        src_path = self.root / "raw.jsonl"
        src_path.write_text(
            "\n".join(
                json.dumps(r, ensure_ascii=False)
                for r in [
                    {"id": "1", "messages": [{"role": "user", "content": "Dup Q"}, {"role": "assistant", "content": "Dup A"}]},
                    {"id": "2", "messages": [{"role": "user", "content": "Dup Q"}, {"role": "assistant", "content": "Dup A"}]},
                    {"id": "3", "messages": [{"role": "user", "content": "Dup Q"}, {"role": "assistant", "content": "Dup A"}]},
                    {"id": "4", "messages": [{"role": "user", "content": "Unique Q"}, {"role": "assistant", "content": "Unique A"}]},
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        scorer_script = self.root / "count_scorer.py"
        counter_file = self.root / "scored_count.txt"
        scorer_script.write_text(
            "from pathlib import Path\n"
            "class CountingScorer:\n"
            f"    def score_batch(self, records, metadata=None):\n"
            f"        Path({str(counter_file)!r}).write_text(str(len(records)), encoding='utf-8')\n"
            f"        return [0.9 for _ in records]\n",
            encoding="utf-8",
        )
        out_dir = self.root / "recipe_out"
        recipe_path = self.root / "recipe.yaml"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-recipe",
                    "output_dir": str(out_dir),
                    "resume": True,
                    "progress": False,
                    "sources": [{"name": "s1", "path": str(src_path), "format": "openai-messages", "domain": "code", "lang": "en"}],
                    "dedup": {"resolver": "first", "stages": [{"type": "exact", "scope": "conversation"}]},
                    "annotate": {"scorer": {"backend": "./count_scorer.py:CountingScorer"}},
                    "export": {"format": "jsonl", "shuffle": False},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        m1 = run_sft_recipe(recipe_path)
        self.assertFalse(m1["reused_upstream_cache"])
        # 4 raw records -> exact dedup drops 2 -> scorer MUST only see 2 surviving records!
        self.assertEqual(int(counter_file.read_text(encoding="utf-8")), 2)
        self.assertEqual(m1["summary"]["total_records"], 2)

        # Second run hits pool cache & streams selected rows cleanly
        m2 = run_sft_recipe(recipe_path)
        self.assertTrue(m2["reused_upstream_cache"])
        exported = [json.loads(ln) for ln in Path(m2["train_files"][0]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(exported), 2)

    def test_synth_prefix_alignment_incremental_output_dual_fingerprint_and_last_turn_repair(self) -> None:
        tool_a = {"type": "function", "function": {"name": "alpha", "description": "A", "parameters": {"type": "object", "properties": {}}}}
        tool_b = {"type": "function", "function": {"name": "beta", "description": "B", "parameters": {"type": "object", "properties": {}}}}

        # 1) Verify ToolFillFiller static-first prefix equality (even with reversed tool order) + incremental merge
        fake_tf = _FakeClient(
            lambda _kw, _i: _tool_resp(
                "submit_sft_sample",
                {
                    # Incremental output: omit tools & user prompt!
                    "messages": [
                        {"role": "assistant", "reasoning_content": "Step by step.", "content": "Final answer."}
                    ]
                },
            )
        )
        cfg_model = ModelEndpointConfig(model="t-m", base_url="http://fake/v1", send_prompt_cache_key=True)
        budget = BudgetTracker(BudgetConfig(target_samples=10))
        filler = ToolFillFiller(FillerConfig(mode="tool_fill", require_thinking=True, incremental_output=True))
        shared_doc = "Shared technical documentation passage " * 20
        t1 = TaskSpec(task_id="t1", strategy="doc_to_qa", user_prompt="Question 1?", tools=(tool_b, tool_a), metadata={"source_text": shared_doc})
        t2 = TaskSpec(task_id="t2", strategy="doc_to_qa", user_prompt="Question 2?", tools=(tool_a, tool_b), metadata={"source_text": shared_doc})
        with OpenAIToolClient(cfg_model, budget=budget, injected_client=fake_tf) as client:
            s1 = filler.fill(t1, client, client, (), random.Random(1))
            s2 = filler.fill(t2, client, client, (), random.Random(2))

        # Incremental output reconstructed complete [user, assistant] trajectory
        self.assertEqual([m["role"] for m in s1.messages], ["user", "assistant"])
        self.assertEqual(s1.messages[0]["content"], "Question 1?")
        self.assertEqual([t["function"]["name"] for t in s1.tools], ["alpha", "beta"])
        # Byte-identical system prompt, prompt_cache_key, and user prefix up to "Task prompt:"!
        c1, c2 = fake_tf.calls[0], fake_tf.calls[1]
        self.assertEqual(c1["messages"][0]["content"], c2["messages"][0]["content"])
        self.assertEqual(c1["prompt_cache_key"], c2["prompt_cache_key"])
        pref1 = c1["messages"][1]["content"].split("Task prompt:")[0]
        pref2 = c2["messages"][1]["content"].split("Task prompt:")[0]
        self.assertEqual(pref1, pref2)
        self.assertIn("Provided tools:", pref1)
        self.assertIn("Grounded source passage:", pref1)

        # 2) Verify InteractiveToolFiller last-turn repair does NOT re-execute prior tool calls!
        exec_script = self.root / "exec_tool.py"
        exec_count_file = self.root / "exec_count.txt"
        exec_script.write_text(
            "from pathlib import Path\n"
            "def execute(name, args):\n"
            f"    p = Path({str(exec_count_file)!r})\n"
            "    n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "    p.write_text(str(n))\n"
            "    return {'val': 42}\n",
            encoding="utf-8",
        )

        def interactive_handler(_kw, idx):
            if idx == 1:
                return _chat_resp(
                    "", reasoning="Call alpha first.", tool_calls=[{"id": "c1", "name": "alpha", "arguments": "{}"}]
                )
            if idx == 2:
                # Fails HygieneVerifier (AI cliche)
                return _chat_resp("As an AI language model, the value is 42.", reasoning="Done.")
            # Attempt 2 last-turn repair succeeds without re-running alpha!
            return _chat_resp("The value is 42.", reasoning="Fixed cleanly.")

        fake_int = _FakeClient(interactive_handler)
        int_filler = InteractiveToolFiller(
            FillerConfig(
                mode="interactive",
                require_thinking=True,
                allow_tool_calls=True,
                tool_executor=f"{exec_script}:execute",
                repair_last_turn_only=True,
                max_retries=2,
                verifiers=(VerifierSpec(name="hygiene", options={"forbid_ai_breakout": True}),),
            )
        )
        with OpenAIToolClient(cfg_model, budget=budget, injected_client=fake_int) as client:
            repaired = int_filler.fill(t1, client, client, (), random.Random(1))
        self.assertEqual(int(exec_count_file.read_text()), 1)  # Tool only ran ONCE, not re-run on retry!
        self.assertEqual(repaired.messages[-1]["content"], "The value is 42.")

        # 3) Verify EvolInstructStrategy(keep_intermediate=True) keeps all rounds
        fake_evol = _FakeClient(
            lambda _kw, i: _tool_resp("submit_task_batch", {"tasks": [{"user_prompt": f"Evolved round {i}"}]})
        )
        pool = SeedPool(items=(SeedItem(seed_id="s1", source="s", kind="prompts", domain="code", lang="en", prompt="Base"),))
        evol = EvolInstructStrategy(rounds=2, keep_intermediate=True, with_tools=False)
        with OpenAIToolClient(cfg_model, budget=budget, injected_client=fake_evol) as client:
            tasks = evol.propose(pool, client, random.Random(42), 1)
        self.assertEqual([t.evol_depth for t in tasks], [1, 2])

        # 4) Verify dual fingerprints reuse Stage 1 tasks across Filler changes + Stage 1 prompt dedup
        seed_file = self.root / "seeds.jsonl"
        seed_file.write_text(json.dumps({"prompt": "Seed A"}) + "\n", encoding="utf-8")
        out_dir = self.root / "synth_dual"
        recipe_base = {
            "version": 1,
            "mode": "sft-synth",
            "output_dir": str(out_dir),
            "resume": True,
            "progress": False,
            "seeds": [{"path": str(seed_file), "kind": "prompts"}],
            "models": {"prompt_model": {"model": "pm", "workers": 1}, "teacher_model": {"model": "tm1", "workers": 1}},
            "strategy": {"name": "self_instruct", "options": {"proposals_per_call": 3}},
            "filler": {"mode": "tool_fill", "require_thinking": True, "allow_tool_calls": False},
            "budget": {"target_samples": 2},
            "export": {"format": "jsonl"},
        }
        r1_path = self.root / "synth1.yaml"
        r1_path.write_text(yaml.safe_dump(recipe_base, sort_keys=False), encoding="utf-8")

        p1 = _FakeClient(
            lambda _kw, _i: _tool_resp(
                "submit_task_batch",
                {
                    "tasks": [
                        {"user_prompt": "Duplicate task"},
                        {"user_prompt": "  duplicate   task  "},  # Should be deduped!
                        {"user_prompt": "Second distinct task"},
                    ]
                },
            )
        )
        t_cli1 = _FakeClient(
            lambda _kw, i: _tool_resp(
                "submit_sft_sample",
                {"messages": [{"role": "assistant", "reasoning_content": "Think", "content": f"Ans {i}"}]},
            )
        )
        m_synth1 = run_sft_synth(r1_path, prompt_client=p1, teacher_client=t_cli1, simulator_client=p1)
        self.assertEqual(m_synth1["tasks_deduped"], 1)
        self.assertEqual(m_synth1["samples_generated"], 2)
        self.assertEqual(len(p1.calls), 1)
        self.assertEqual(len(t_cli1.calls), 2)

        # Change teacher_model + add verifier -> samples_fp changes, tasks_fp stays IDENTICAL -> 0 prompt_model calls!
        recipe_v2 = dict(recipe_base)
        recipe_v2["models"] = {"prompt_model": {"model": "pm", "workers": 1}, "teacher_model": {"model": "tm2", "workers": 1}}
        recipe_v2["filler"] = {
            "mode": "tool_fill",
            "require_thinking": True,
            "allow_tool_calls": False,
            "verifiers": [{"name": "hygiene"}],
        }
        r2_path = self.root / "synth2.yaml"
        r2_path.write_text(yaml.safe_dump(recipe_v2, sort_keys=False), encoding="utf-8")
        p2 = _FakeClient(lambda _kw, _i: (_ for _ in ()).throw(AssertionError("prompt_model must NOT be called!")))
        t_cli2 = _FakeClient(
            lambda _kw, i: _tool_resp(
                "submit_sft_sample",
                {"messages": [{"role": "assistant", "reasoning_content": "Think v2", "content": f"Clean ans {i}"}]},
            )
        )
        m_synth2 = run_sft_synth(r2_path, prompt_client=p2, teacher_client=t_cli2, simulator_client=p2)
        self.assertEqual(m_synth2["tasks_fingerprint"], m_synth1["tasks_fingerprint"])
        self.assertNotEqual(m_synth2["fingerprint"], m_synth1["fingerprint"])
        self.assertEqual(m_synth2["tasks_resumed"], 2)
        self.assertEqual(len(p2.calls), 0)
        self.assertEqual(len(t_cli2.calls), 2)

    def test_judge_long_prefix_clustering_and_mode_strategy(self) -> None:
        shared_head = "System rubric boilerplate " * 15  # > 350 chars (beyond old 256-char cut)
        prefix_a = shared_head + "TOPIC_ALPHA "
        prefix_b = shared_head + "TOPIC_BETA "
        recs = [
            _rec("j1", prefix_b + "Q1", "A1"),
            _rec("j2", prefix_a + "Q2", "A2"),
            _rec("j3", prefix_b + "Q3", "A3"),
            _rec("j4", prefix_a + "Q4", "A4"),
        ]
        seen_prompts: list[str] = []

        def _handler(kwargs, _idx):
            seen_prompts.append(kwargs["messages"][1]["content"])
            return _tool_resp("submit_judge_score", {"score": 4, "reason": "ok"})

        fake_tool = _FakeClient(_handler)
        tool_scorer = OpenAIJudgeScorer(
            model="j-m", scoring_mode="tool", workers=1, progress=False, client=fake_tool
        )
        scores = tool_scorer.score_batch(recs)
        self.assertEqual(len(scores), 4)
        tags = ["A" if "TOPIC_ALPHA" in p else "B" for p in seen_prompts]
        # Must cluster all TOPIC_ALPHA together and all TOPIC_BETA together!
        self.assertEqual(tags, ["A", "A", "B", "B"])

        # Verify logprob strategy configures max_tokens=1, appends Score:, and differs in rubric_hash
        fake_lp = _FakeClient(
            lambda _kw, _i: SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        logprobs=SimpleNamespace(
                            content=[SimpleNamespace(top_logprobs=[SimpleNamespace(token="5", logprob=-0.05)])]
                        )
                    )
                ],
                usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            )
        )
        lp_scorer = OpenAIJudgeScorer(
            model="j-m", scoring_mode="logprob", workers=1, progress=False, client=fake_lp
        )
        self.assertEqual(lp_scorer.max_tokens, 1)
        self.assertNotEqual(tool_scorer.rubric_hash, lp_scorer.rubric_hash)
        lp_scores = lp_scorer.score_batch([recs[0]])
        self.assertEqual(lp_scores, [1.0])
        self.assertTrue(fake_lp.calls[0]["messages"][1]["content"].endswith("\n\nScore:"))

    def test_logp_conditional_clusters_shared_q_prefixes(self) -> None:
        def comp_handler(kwargs, _idx):
            prompts = kwargs["prompt"] if isinstance(kwargs["prompt"], list) else [kwargs["prompt"]]
            choices = []
            for idx, p in enumerate(prompts):
                toks = p.split() or ["x"]
                offs, pos = [], 0
                for t in toks:
                    offs.append(pos)
                    pos += len(t) + 1
                choices.append(
                    SimpleNamespace(
                        index=idx,
                        logprobs=SimpleNamespace(
                            token_logprobs=[None] + [-0.5] * (len(toks) - 1),
                            text_offset=offs,
                        ),
                    )
                )
            return SimpleNamespace(choices=choices, usage={"prompt_tokens": 10, "total_tokens": 10})

        fake = _FakeClient(comp_handler)
        scorer = OpenAILogpScorer(
            model="ppl-m", mode="conditional", batch_size=2, workers=1, progress=False, client=fake
        )
        # Interleaved Q prefixes with wildly different answer lengths
        recs = [
            _rec("r1", "Shared Prompt Alpha", "tiny"),
            _rec("r2", "Shared Prompt Beta", "mid answer text"),
            _rec("r3", "Shared Prompt Alpha", "very long answer text " * 10),
            _rec("r4", "Shared Prompt Beta", "short"),
        ]
        scores = scorer.score_batch(recs)
        self.assertEqual(len(scores), 4)
        self.assertEqual(len(fake.calls), 2)
        b0 = fake.calls[0]["prompt"]
        b1 = fake.calls[1]["prompt"]
        self.assertTrue(all("Shared Prompt Alpha" in p for p in b0))
        self.assertTrue(all("Shared Prompt Beta" in p for p in b1))
        # Within the same prefix batch, shorter answer precedes longer answer
        self.assertLess(len(b0[0]), len(b0[1]))
        self.assertLess(len(b1[0]), len(b1[1]))

    def test_synth_task_prefix_key_and_base_filler_tool_group_reuse(self) -> None:
        from datautil.conversation.synth.runner import _task_prefix_key

        long_prefix = "Doc section " * 60  # > 512 chars
        t_doc1 = TaskSpec(task_id="d1", strategy="doc_to_qa", user_prompt="Q1", metadata={"source_text": long_prefix + "END_1"})
        t_doc2 = TaskSpec(task_id="d2", strategy="doc_to_qa", user_prompt="Q2", metadata={"source_text": long_prefix + "END_2"})
        self.assertNotEqual(_task_prefix_key(t_doc1)[2], _task_prefix_key(t_doc2)[2])

        t_u1 = TaskSpec(task_id="u1", strategy="seed_passthrough", user_prompt="Common instruction prefix: task A")
        t_u2 = TaskSpec(task_id="u2", strategy="seed_passthrough", user_prompt="Common instruction prefix: task B")
        self.assertTrue(_task_prefix_key(t_u1)[3].startswith("Common instruction prefix:"))
        self.assertTrue(_task_prefix_key(t_u2)[3].startswith("Common instruction prefix:"))

        tool_pool = [
            {"type": "function", "function": {"name": f"tool_{i}", "description": f"D{i}", "parameters": {"type": "object", "properties": {}}}}
            for i in range(6)
        ]
        cfg = FillerConfig(allow_tool_calls=True, tool_group_reuse=2)
        for filler in (ToolFillFiller(cfg), InteractiveToolFiller(cfg)):
            rng = random.Random(7)
            g1 = filler._resolve_tools(t_u1, tool_pool, rng)
            g2 = filler._resolve_tools(t_u2, tool_pool, rng)
            self.assertEqual(g1, g2)
            self.assertGreater(len(g1), 0)


if __name__ == "__main__":
    unittest.main()
