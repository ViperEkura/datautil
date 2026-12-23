"""Unit and integration tests for mode: sft-synth (seed-based OpenAI SFT synthesis)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from datautil.cli import main as cli_main
from datautil.common.errors import DataError
from datautil.conversation.formats import OpenAIMessagesAdapter
from datautil.conversation.reader import read_records
from datautil.conversation.recipe import run_sft_recipe
from datautil.conversation.synth import (
    load_seed_pool,
    load_synth_recipe,
    parse_synth_config,
    run_sft_synth,
    validate_generated_sample,
)


def _make_tool_response(tool_name: str, payload: dict, *, prompt_tokens: int = 40, completion_tokens: int = 60):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_meta_1",
                            function=SimpleNamespace(
                                name=tool_name,
                                arguments=json.dumps(payload, ensure_ascii=False),
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _make_chat_response(
    content: str | None = "",
    *,
    reasoning_content: str | None = None,
    tool_calls: list[dict] | None = None,
    prompt_tokens: int = 30,
    completion_tokens: int = 50,
):
    tc_objs = None
    if tool_calls:
        tc_objs = [
            SimpleNamespace(
                id=c["id"],
                function=SimpleNamespace(name=c["name"], arguments=c["arguments"]),
            )
            for c in tool_calls
        ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    reasoning_content=reasoning_content,
                    tool_calls=tc_objs,
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class _ScriptedOpenAIClient:
    """Fake OpenAI client whose chat.completions.create invokes a user callback and records calls."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs, len(self.calls))


_CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calc",
        "description": "Evaluate a math expression.",
        "parameters": {
            "type": "object",
            "properties": {"expr": {"type": "string"}},
            "required": ["expr"],
        },
    },
}


class TestSftSynth(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_seed_fixtures(self) -> tuple[Path, Path, Path, Path]:
        conv_path = self.root / "seed_conv.jsonl"
        conv_path.write_text(
            "\n".join(
                json.dumps(row, ensure_ascii=False)
                for row in [
                    {
                        "id": "c1",
                        "messages": [
                            {"role": "user", "content": "Explain how binary search handles duplicates."},
                            {"role": "assistant", "content": "Use lower_bound and upper_bound variants."},
                        ],
                    },
                    {
                        "id": "c2",
                        "messages": [
                            {"role": "user", "content": "Compute 12 * 13 using a calculator tool."},
                            {"role": "assistant", "content": "The product is 156."},
                        ],
                        "tools": [_CALC_TOOL],
                    },
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        doc_path = self.root / "doc.md"
        doc_path.write_text("Section 1: " + ("Alpha beta gamma delta. " * 25) + "\nSection 2: Final summary.", encoding="utf-8")

        personas_path = self.root / "personas.jsonl"
        personas_path.write_text(
            "\n".join(
                json.dumps({"persona": p}, ensure_ascii=False)
                for p in ["a distributed systems engineer", "a quantitative researcher"]
            )
            + "\n",
            encoding="utf-8",
        )

        tools_path = self.root / "tools.json"
        tools_path.write_text(json.dumps([_CALC_TOOL], ensure_ascii=False), encoding="utf-8")
        return conv_path, doc_path, personas_path, tools_path

    def test_example_recipe_parses_strictly_and_invalid_keys_fail(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cfg = load_synth_recipe(repo_root / "examples" / "sft-synth-recipe.yaml")
        self.assertEqual(cfg.run_name, "agent_cot_synth_v1")
        self.assertEqual(len(cfg.strategies), 4)
        self.assertEqual(cfg.filler.mode, "tool_fill")
        self.assertTrue(cfg.filler.require_thinking)
        self.assertTrue(cfg.filler.allow_tool_calls)

        with self.assertRaises(DataError):
            parse_synth_config(
                {"version": 1, "mode": "sft-synth", "output_dir": "./out", "unknown_field": True},
                self.root,
            )

        with self.assertRaises(DataError):
            parse_synth_config(
                {
                    "version": 1,
                    "mode": "sft-synth",
                    "output_dir": "./out",
                    "seeds": [{"path": "x.jsonl", "kind": "conversations"}],
                    "models": {"prompt_model": {"model": "m"}},
                    "filler": {"mode": "unsupported"},
                    "budget": {"target_samples": 1},
                },
                self.root,
            )

    def test_seed_pool_loading_and_document_chunking(self) -> None:
        conv_path, doc_path, personas_path, tools_path = self._write_seed_fixtures()
        prompts_path = self.root / "prompts.txt"
        prompts_path.write_text("First prompt\n\nSecond prompt\n", encoding="utf-8")

        cfg = parse_synth_config(
            {
                "version": 1,
                "mode": "sft-synth",
                "output_dir": str(self.root / "out"),
                "seeds": [
                    {"name": "conv", "path": str(conv_path), "kind": "conversations"},
                    {"name": "prm", "path": str(prompts_path), "kind": "prompts"},
                    {"name": "doc", "path": str(doc_path), "kind": "documents", "chunk_chars": 180, "overlap_chars": 30},
                ],
                "personas": str(personas_path),
                "models": {"prompt_model": {"model": "test-model"}},
                "filler": {"tool_pool": str(tools_path)},
                "budget": {"target_samples": 2},
            },
            self.root,
        )
        pool = load_seed_pool(cfg.seeds, personas_path=cfg.personas_path, tool_pool_path=cfg.filler.tool_pool)
        self.assertEqual(len(pool.by_kind("conversations")), 2)
        self.assertEqual(len(pool.by_kind("prompts")), 2)
        self.assertGreaterEqual(len(pool.by_kind("documents")), 3)
        self.assertEqual(len(pool.personas), 2)
        self.assertEqual(len(pool.tool_pool), 1)

    def test_validate_generated_sample_checks_thinking_and_tool_integrity(self) -> None:
        bad_msgs = [
            {"role": "user", "content": "Compute 2+2"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": "{bad_json"}}
                ],
            },
            {"role": "tool", "tool_call_id": "wrong_id", "name": "calc", "content": "4"},
            {"role": "assistant", "content": "Answer is 4"},
        ]
        errs = validate_generated_sample(bad_msgs, [_CALC_TOOL], require_thinking=True, allow_tool_calls=True)
        self.assertTrue(any("invalid JSON" in e for e in errs))
        self.assertTrue(any("does not match" in e for e in errs))
        self.assertTrue(any("require_thinking" in e for e in errs))

        good_msgs = [
            {"role": "user", "content": "Compute 2+2"},
            {
                "role": "assistant",
                "reasoning_content": "I should call calc.",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": "{\"expr\": \"2+2\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "calc", "content": "{\"result\": 4}"},
            {"role": "assistant", "reasoning_content": "Tool returned 4.", "content": "The answer is 4."},
        ]
        self.assertEqual(
            validate_generated_sample(good_msgs, [_CALC_TOOL], require_thinking=True, allow_tool_calls=True), []
        )

    def test_weighted_mix_and_tool_fill_with_retry_and_downstream_validation(self) -> None:
        conv_path, doc_path, personas_path, tools_path = self._write_seed_fixtures()
        recipe_path = self.root / "synth_mix.yaml"
        out_dir = self.root / "out_mix"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-synth",
                    "run_name": "mix_test",
                    "output_dir": str(out_dir),
                    "seed": 7,
                    "resume": True,
                    "seeds": [
                        {"name": "conv", "path": str(conv_path), "kind": "conversations", "domain": "coding", "lang": "en"},
                        {"name": "docs", "path": str(doc_path), "kind": "documents", "chunk_chars": 240, "overlap_chars": 20, "domain": "kb", "lang": "en"},
                    ],
                    "personas": str(personas_path),
                    "models": {
                        "prompt_model": {"model": "prompt-m", "workers": 1},
                        "teacher_model": {"model": "teacher-m", "workers": 2},
                    },
                    "strategy": {
                        "mix": [
                            {"name": "self_instruct", "weight": 0.25, "options": {"proposals_per_call": 2, "with_tools": True}},
                            {"name": "evol_instruct", "weight": 0.25, "options": {"rounds": 2, "with_tools": True}},
                            {"name": "persona_instruct", "weight": 0.25, "options": {"proposals_per_call": 2, "with_tools": True}},
                            {"name": "doc_to_qa", "weight": 0.25, "options": {"questions_per_chunk": 2}},
                        ]
                    },
                    "filler": {
                        "mode": "tool_fill",
                        "require_thinking": True,
                        "thinking_format": "reasoning_content",
                        "allow_tool_calls": True,
                        "tool_pool": str(tools_path),
                        "max_retries": 2,
                    },
                    "budget": {"target_samples": 6, "max_requests": 50},
                    "export": {"format": "parquet", "num_shards": 2, "include_lineage": True},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        def prompt_handler(kwargs, call_idx):
            # Verify forced tool calling
            self.assertEqual(kwargs["tool_choice"], {"type": "function", "function": {"name": "submit_task_batch"}})
            return _make_tool_response(
                "submit_task_batch",
                {
                    "tasks": [
                        {
                            "user_prompt": f"Solve structured problem #{call_idx} using calc.",
                            "tools": [_CALC_TOOL],
                            "difficulty": "hard",
                        }
                    ]
                },
            )

        bad_once = {"done": False}

        def teacher_handler(kwargs, call_idx):
            self.assertEqual(kwargs["tool_choice"], {"type": "function", "function": {"name": "submit_sft_sample"}})
            if not bad_once["done"]:
                bad_once["done"] = True
                # First call intentionally omits reasoning_content and mismatches tool_call_id -> triggers retry
                return _make_tool_response(
                    "submit_sft_sample",
                    {
                        "tools": [_CALC_TOOL],
                        "messages": [
                            {"role": "user", "content": "Bad attempt"},
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": "{\"expr\": \"1+1\"}"}}],
                            },
                            {"role": "tool", "tool_call_id": "mismatch", "name": "calc", "content": "2"},
                            {"role": "assistant", "content": "2"},
                        ],
                    },
                )
            return _make_tool_response(
                "submit_sft_sample",
                {
                    "tools": [_CALC_TOOL],
                    "messages": [
                        {"role": "user", "content": f"Solve structured problem #{call_idx} using calc."},
                        {
                            "role": "assistant",
                            "reasoning_content": "Let me call calc to compute the exact value.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"call_{call_idx}",
                                    "type": "function",
                                    "function": {"name": "calc", "arguments": json.dumps({"expr": f"{call_idx}*10"})},
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": f"call_{call_idx}",
                            "name": "calc",
                            "content": json.dumps({"result": call_idx * 10}),
                        },
                        {
                            "role": "assistant",
                            "reasoning_content": "The calculator returned the exact result.",
                            "content": f"The computed result is {call_idx * 10}.",
                        },
                    ],
                },
            )

        p_client = _ScriptedOpenAIClient(prompt_handler)
        t_client = _ScriptedOpenAIClient(teacher_handler)
        manifest = run_sft_synth(recipe_path, prompt_client=p_client, teacher_client=t_client, simulator_client=p_client)

        self.assertEqual(manifest["stop_reason"], "target_reached")
        self.assertEqual(manifest["samples_generated"], 6)
        self.assertEqual(manifest["thinking_samples"], 6)
        self.assertEqual(manifest["tool_call_samples"], 6)
        self.assertEqual(len(manifest["train_files"]), 2)
        self.assertTrue(Path(manifest["manifest_path"]).exists())
        self.assertTrue(Path(manifest["synth_report_path"]).exists())
        # Confirm retry occurred (at least 7 teacher calls for 6 samples)
        self.assertGreaterEqual(len(t_client.calls), 7)

        # Verify exported Parquet shards pass OpenAIMessagesAdapter & `datautil check --only validate`
        total_records = 0
        for shard in manifest["train_files"]:
            rc = cli_main(["check", shard, "--only", "validate", "--from", "openai-messages"])
            self.assertEqual(rc, 0)
            recs = list(read_records(shard, format_name="openai-messages"))
            total_records += len(recs)
            for rec in recs:
                self.assertIn("_lineage", rec.metadata)
                self.assertTrue(any(m.reasoning_content for m in rec.conversation.messages))
                self.assertTrue(any(m.tool_calls for m in rec.conversation.messages))
        self.assertEqual(total_records, 6)

        # Verify exported Parquet feeds seamlessly into downstream `mode: sft-recipe`
        downstream_yaml = self.root / "downstream_recipe.yaml"
        downstream_out = self.root / "downstream_out"
        downstream_yaml.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-recipe",
                    "output_dir": str(downstream_out),
                    "sources": [{"name": "synth", "path": manifest["train_files"][0], "format": "openai-messages"}],
                    "val_split": {"ratio": 0.0},
                    "export": {"format": "jsonl"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        downstream_manifest = run_sft_recipe(downstream_yaml)
        self.assertEqual(downstream_manifest["total_raw"], 3)
        self.assertEqual(downstream_manifest["invalid_drops"], 0)
        self.assertEqual(len(downstream_manifest["train_files"]), 1)

        # Verify idempotent resume=True makes 0 new API calls
        p_client_2 = _ScriptedOpenAIClient(prompt_handler)
        t_client_2 = _ScriptedOpenAIClient(teacher_handler)
        resumed = run_sft_synth(recipe_path, prompt_client=p_client_2, teacher_client=t_client_2, simulator_client=p_client_2)
        self.assertEqual(resumed["samples_generated"], 6)
        self.assertEqual(resumed["samples_resumed"], 6)
        self.assertEqual(len(p_client_2.calls), 0)
        self.assertEqual(len(t_client_2.calls), 0)

    def test_interactive_filler_with_simulator_and_local_tool_executor(self) -> None:
        conv_path, _, _, tools_path = self._write_seed_fixtures()

        # 1) Interactive mode with LLM simulator (forced submit_tool_output)
        recipe_sim = self.root / "interactive_sim.yaml"
        recipe_sim.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-synth",
                    "output_dir": str(self.root / "out_sim"),
                    "seeds": [{"path": str(conv_path), "kind": "conversations"}],
                    "models": {
                        "prompt_model": {"model": "pm", "workers": 1},
                        "teacher_model": {"model": "tm", "workers": 1},
                        "simulator_model": {"model": "sm", "workers": 1},
                    },
                    "strategy": {"name": "self_instruct", "options": {"proposals_per_call": 1, "with_tools": True}},
                    "filler": {
                        "mode": "interactive",
                        "require_thinking": True,
                        "thinking_format": "reasoning_content",
                        "allow_tool_calls": True,
                        "tool_pool": str(tools_path),
                        "max_tool_rounds": 3,
                    },
                    "budget": {"target_samples": 1},
                    "export": {"format": "jsonl"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        p_client = _ScriptedOpenAIClient(
            lambda _kw, _i: _make_tool_response(
                "submit_task_batch",
                {"tasks": [{"user_prompt": "What is 21 * 2?", "tools": [_CALC_TOOL]}]},
            )
        )

        def teacher_interactive(kwargs, idx):
            # Ensure reasoning_content is not leaked back into API input messages
            for m in kwargs["messages"]:
                self.assertNotIn("reasoning_content", m)
            if idx == 1:
                return _make_chat_response(
                    content="<think>Need to multiply 21 by 2.</think>",
                    tool_calls=[{"id": "tc_1", "name": "calc", "arguments": "{\"expr\": \"21*2\"}"}],
                )
            return _make_chat_response(
                content="The answer is 42.",
                reasoning_content="The tool returned 42.",
            )

        def sim_handler(kwargs, _idx):
            self.assertEqual(kwargs["tool_choice"], {"type": "function", "function": {"name": "submit_tool_output"}})
            return _make_tool_response("submit_tool_output", {"output": "{\"result\": 42}", "is_error": False})

        t_client = _ScriptedOpenAIClient(teacher_interactive)
        s_client = _ScriptedOpenAIClient(sim_handler)
        manifest = run_sft_synth(recipe_sim, prompt_client=p_client, teacher_client=t_client, simulator_client=s_client)
        self.assertEqual(manifest["samples_generated"], 1)
        self.assertEqual(len(s_client.calls), 1)
        rows = [json.loads(line) for line in Path(manifest["train_files"][0]).read_text(encoding="utf-8").splitlines()]
        roles = [m["role"] for m in rows[0]["messages"]]
        self.assertEqual(roles[-4:], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(rows[0]["messages"][-3]["reasoning_content"], "Need to multiply 21 by 2.")
        self.assertEqual(rows[0]["messages"][-2]["content"], "{\"result\": 42}")

        # 2) Interactive mode with custom Python tool_executor script (0 simulator calls)
        exec_script = self.root / "local_exec.py"
        exec_script.write_text(
            "def execute(name, args):\n"
            "    if name == 'calc':\n"
            "        return {'result': 99, 'expr': args.get('expr')}\n"
            "    return {'error': 'unknown'}\n",
            encoding="utf-8",
        )
        recipe_exec = self.root / "interactive_exec.yaml"
        recipe_exec.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-synth",
                    "output_dir": str(self.root / "out_exec"),
                    "seeds": [{"path": str(conv_path), "kind": "conversations"}],
                    "models": {"prompt_model": {"model": "pm", "workers": 1}},
                    "strategy": {"name": "self_instruct", "options": {"proposals_per_call": 1, "with_tools": True}},
                    "filler": {
                        "mode": "interactive",
                        "require_thinking": True,
                        "thinking_format": "inline_think",
                        "allow_tool_calls": True,
                        "tool_pool": str(tools_path),
                        "tool_executor": "./local_exec.py:execute",
                    },
                    "budget": {"target_samples": 1},
                    "export": {"format": "jsonl"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        t_client2 = _ScriptedOpenAIClient(teacher_interactive)
        s_client2 = _ScriptedOpenAIClient(sim_handler)
        m2 = run_sft_synth(recipe_exec, prompt_client=p_client, teacher_client=t_client2, simulator_client=s_client2)
        self.assertEqual(m2["samples_generated"], 1)
        self.assertEqual(len(s_client2.calls), 0)
        row2 = json.loads(Path(m2["train_files"][0]).read_text(encoding="utf-8").strip())
        self.assertIn("99", row2["messages"][-2]["content"])
        self.assertIn("<think>", row2["messages"][-1]["content"])

    def test_budget_hard_cutoff_custom_strategy_plugin_and_cli_run(self) -> None:
        conv_path, _, _, _ = self._write_seed_fixtures()
        plugin_script = self.root / "custom_strat.py"
        plugin_script.write_text(
            "from datautil.conversation.synth.strategies import TaskSpec\n"
            "class MyCustomStrategy:\n"
            "    name = 'my_custom'\n"
            "    def __init__(self, prefix='Custom'):\n"
            "        self.prefix = prefix\n"
            "    def propose(self, pool, client, rng, count):\n"
            "        return [TaskSpec(task_id=f'ct_{i}', strategy=self.name, user_prompt=f'{self.prefix} Q{i}') for i in range(count)]\n",
            encoding="utf-8",
        )
        recipe_path = self.root / "custom_budget.yaml"
        out_dir = self.root / "out_custom"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "mode": "sft-synth",
                    "output_dir": str(out_dir),
                    "seeds": [{"path": str(conv_path), "kind": "conversations"}],
                    "models": {"prompt_model": {"model": "local-vllm", "workers": 1}},
                    "strategy": {"name": "./custom_strat.py:MyCustomStrategy", "options": {"prefix": "Special"}},
                    "filler": {"mode": "tool_fill", "require_thinking": True, "allow_tool_calls": False},
                    "budget": {"target_samples": 5, "max_requests": 2},
                    "export": {"format": "jsonl"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        def fake_openai_ctor(**_kwargs):
            return _ScriptedOpenAIClient(
                lambda _kw, i: _make_tool_response(
                    "submit_sft_sample",
                    {
                        "messages": [
                            {"role": "user", "content": f"Special Q{i}"},
                            {"role": "assistant", "reasoning_content": "Thinking cleanly.", "content": f"Answer {i}"},
                        ]
                    },
                )
            )

        with patch("datautil.conversation.synth.client.OpenAI", side_effect=fake_openai_ctor):
            rc = cli_main(["run", str(recipe_path)])
        self.assertEqual(rc, 0)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        # Hard max_requests=2 cap stopped cleanly after 2 samples out of target 5
        self.assertEqual(manifest["stop_reason"], "budget_exhausted")
        self.assertEqual(manifest["samples_generated"], 2)
        self.assertEqual(manifest["usage"]["requests"], 2)
        self.assertEqual(manifest["strategy_counts"], {"my_custom": 2})

        # Validate JSONL output with OpenAIMessagesAdapter
        adapter = OpenAIMessagesAdapter()
        lines = [json.loads(ln) for ln in Path(manifest["train_files"][0]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 2)
        for idx, row in enumerate(lines):
            rec = adapter.parse(row, f"line:{idx}")
            self.assertEqual(rec.conversation.messages[-1].reasoning_content, "Thinking cleanly.")


if __name__ == "__main__":
    unittest.main()
