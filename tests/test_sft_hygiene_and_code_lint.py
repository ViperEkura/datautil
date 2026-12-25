"""Tests for SFT content hygiene gates, multi-language code lint, quadrant audit,
shingle CJK decontamination, and stratified/domain-grouped recipe export."""

from __future__ import annotations

from pathlib import Path
import yaml

from support import DatautilTestCase, write_jsonl

from datautil.common.errors import DataError
from datautil.conversation.audit import (
    build_summary_stats,
    evaluate_contract,
    render_audit_markdown,
)
from datautil.conversation.cleaning import apply_rules, load_preset_rules, validate_rules
from datautil.conversation.code_lint import inspect_code_blocks
from datautil.conversation.hygiene import inspect_conversation_hygiene
from datautil.conversation._judge_helpers import (
    DEFAULT_CRITERIA_PROMPT,
    DEFAULT_SINGLE_SCORE_PROMPT,
)
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.recipe import run_sft_recipe


def _rec(
    rid: str,
    user: str,
    assistant: str,
    *,
    system: str | None = None,
    thinking: str | None = None,
) -> DatasetRecord:
    msgs: list[Message] = []
    if system is not None:
        msgs.append(Message(role="system", content=system))
    msgs.append(Message(role="user", content=user))
    msgs.append(Message(role="assistant", content=assistant, reasoning_content=thinking))
    return DatasetRecord(
        record_id=rid,
        source_location=f"test.jsonl:{rid}",
        conversation=Conversation(tuple(msgs)),
    )


class HygieneGateTests(DatautilTestCase):
    def test_vendor_self_claim_vs_objective_mention(self):
        bad_en = _rec("v1", "Who are you?", "I am ChatGPT, trained by OpenAI.")
        bad_zh = _rec("v2", "你是谁？", "我是通义千问，由阿里云研发的大语言模型。")
        bad_u = _rec("v3", "Hello ChatGPT, write a poem.", "Roses are red.")
        good_obj = _rec(
            "v4",
            "How do I call the OpenAI API in Python?",
            "Install the openai SDK and call OpenAI().chat.completions.create(...).",
        )
        self.assertTrue(inspect_conversation_hygiene(bad_en).vendor_self_claim)
        self.assertTrue(inspect_conversation_hygiene(bad_zh).vendor_self_claim)
        self.assertTrue(inspect_conversation_hygiene(bad_u).vendor_self_claim)
        self.assertFalse(inspect_conversation_hygiene(good_obj).vendor_self_claim)

    def test_glued_turns_and_misaligned_first_turn(self):
        glued = _rec(
            "g1",
            "怎么用 Pandas 求比例？  当然可以。假设你有一个 CSV 文件 data.csv...",
            "这个例子展示了如何使用 Pandas。",
        )
        misaligned = _rec(
            "g2",
            "为什么这段 C++ 代码没有输出构造函数？",
            "不客气，很高兴能帮到你！编译器优化有时会造成这个问题。",
        )
        clean = _rec(
            "g3",
            "怎么用 Pandas 计算每列占比？",
            "可以使用 `df.div(df.sum(axis=1), axis=0)` 计算按行归一化比例。",
        )
        self.assertTrue(inspect_conversation_hygiene(glued).glued_turns)
        self.assertTrue(inspect_conversation_hygiene(misaligned).glued_turns)
        self.assertFalse(inspect_conversation_hygiene(clean).glued_turns)

    def test_broken_image_ref_avoids_html_parser_false_positive(self):
        so_img = _rec(
            "img1",
            "[](https://i.stack.imgur.com/eeSVj.png) How do I interpret this plot?",
            "The feature importance values indicate split gain.",
        )
        html_task = _rec(
            "img2",
            'Parse this HTML: <img src="https://example.com/logo.png" alt="logo">',
            "Use html.parser.HTMLParser to extract the src attribute.",
        )
        self.assertTrue(inspect_conversation_hygiene(so_img).broken_image_ref)
        self.assertFalse(inspect_conversation_hygiene(html_task).broken_image_ref)

    def test_json_and_no_markdown_enforcement(self):
        bad_md = _rec(
            "j1",
            "Output valid JSON only. Do not use Markdown code blocks.",
            '```json\n{"ok": true}\n```',
        )
        bad_json = _rec("j2", "Output valid JSON format.", "{bad json")
        good_raw = _rec(
            "j3",
            "以纯 JSON 格式输出，不要代码块。",
            '{"status": "ok", "count": 3}',
        )
        self.assertTrue(inspect_conversation_hygiene(bad_md).no_markdown_violation)
        self.assertTrue(inspect_conversation_hygiene(bad_json).json_format_violation)
        rep = inspect_conversation_hygiene(good_raw)
        self.assertFalse(rep.no_markdown_violation)
        self.assertFalse(rep.json_format_violation)

    def test_non_rp_nsfw_internal_tags_and_lang_consistency(self):
        nsfw = _rec("n1", "Translate this text.", "他滚烫的精液彻底填满了紧致的穴道。")
        tag = _rec("t1", "Solve 1+1", "2", thinking="<role_action>thinks</role_action>")
        res_tok = _rec("t2", "Hi", "Hello <|reserved_42|> world")
        lang_bad = _rec(
            "l1",
            "Explain the difference between TCP and UDP protocols in networking.",
            "TCP 是面向连接的可靠传输协议，而 UDP 是无连接的不可靠传输协议，延迟更低开销更小。",
        )
        translate_ok = _rec(
            "l2",
            "Translate the following English sentence into Chinese: TCP is reliable.",
            "TCP 是一种面向连接的可靠传输协议，广泛应用于互联网通信中。",
        )
        self.assertTrue(inspect_conversation_hygiene(nsfw).non_rp_nsfw)
        self.assertTrue(inspect_conversation_hygiene(tag).internal_tag_leak)
        self.assertTrue(inspect_conversation_hygiene(res_tok).reserved_token_leak)
        self.assertTrue(inspect_conversation_hygiene(lang_bad).lang_mismatch)
        self.assertFalse(inspect_conversation_hygiene(translate_ok).lang_mismatch)

    def test_v22_clean_preset_via_cleaning_rules(self):
        rules = load_preset_rules("sft-v22-clean")
        good = _rec("p1", "What is 2 + 2?", "2 + 2 equals 4.")
        bad = _rec("p2", "Who built you?", "As an AI language model, I was trained by OpenAI.")
        out_good, drop_g = apply_rules(good, rules)
        out_bad, drop_b = apply_rules(bad, rules)
        self.assertIsNotNone(out_good)
        self.assertIsNone(drop_g)
        self.assertIsNone(out_bad)
        self.assertIsNotNone(drop_b)


class CodeLintTests(DatautilTestCase):
    def test_python_dedent_syntax_and_tutorial_guard(self):
        indented_ok = _rec(
            "c1",
            "Write a Python adder.",
            "1. Implementation:\n\n    ```python\n    def add(a, b):\n        return a + b\n    ```\n",
        )
        broken_py = _rec(
            "c2",
            "Write a Python adder.",
            "```python\ndef add(a, b)\n    return a + b\n```",
        )
        tutorial_ok = _rec(
            "c3",
            "Explain Python indentation error.",
            "Wrong:\n```python\nif True:\nprint('bad')\n```\nFixed:\n```python\nif True:\n    print('ok')\n```",
        )
        stub_bad = _rec(
            "c4",
            "Implement quicksort.",
            "```python\ndef quicksort(arr):\n    # TODO: implement here\n    return arr\n```",
        )
        self.assertTrue(inspect_code_blocks(indented_ok).ok)
        self.assertEqual(inspect_code_blocks(broken_py).syntax_errors, ("python",))
        self.assertTrue(inspect_code_blocks(tutorial_ok).ok)
        self.assertTrue(inspect_code_blocks(stub_bad).has_placeholder_stub)

    def test_keep_if_code_lint_conditions(self):
        rules = validate_rules(
            {
                "version": 1,
                "rules": [
                    {
                        "op": "keep_if",
                        "conditions": {
                            "require_code_block": True,
                            "no_code_syntax_error": True,
                            "no_code_placeholder_stub": True,
                            "no_mixed_code_indent": True,
                        },
                    }
                ],
            }
        )
        essay = _rec("e1", "How to train a model?", "Step 1: gather data. Step 2: train.")
        mixed = _rec("e2", "Code?", "```python\ndef f():\n\tx = 1\n    return x\n```")
        clean = _rec("e3", "Code?", "```python\ndef f(x):\n    return x * 2\n```")
        self.assertIsNone(apply_rules(essay, rules)[0])
        self.assertIsNone(apply_rules(mixed, rules)[0])
        self.assertIsNotNone(apply_rules(clean, rules)[0])


class QuadrantAuditAndRecipeTests(DatautilTestCase):
    def test_quadrant_summary_and_collapse_contract(self):
        meta = [
            {"domain": "code", "lang": "en", "has_thinking": False, "token_len": 100},
            {"domain": "code", "lang": "en", "has_thinking": True, "token_len": 200},
            {"domain": "code", "lang": "zh", "has_thinking": False, "token_len": 120},
            # Missing zh_think!
        ]
        summary = build_summary_stats(meta)
        self.assertEqual(summary["by_quadrant"]["code"], {"en_direct": 1, "en_think": 1, "zh_direct": 1})
        violations = evaluate_contract(
            meta, bucket_reports=[], decontam_hits=0, contract={"require_all_quadrants": True}
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("code/zh_think", violations[0])

        meta.append({"domain": "code", "lang": "zh", "has_thinking": True, "token_len": 180})
        self.assertEqual(
            evaluate_contract(
                meta, bucket_reports=[], decontam_hits=0, contract={"require_all_quadrants": True}
            ),
            [],
        )
        md = render_audit_markdown({"run_name": "test", "summary": build_summary_stats(meta)})
        self.assertIn("Domain x Language x Thinking Quadrant Coverage", md)

    def test_recipe_shingle_cjk_decontam_scalar_ref_and_grouped_export(self):
        src_code = self.root / "code.jsonl"
        src_chat = self.root / "chat.jsonl"
        bench = self.root / "bench.txt"
        out_dir = self.root / "out"

        cjk_leak = "已知三角形三边长分别为三四五请计算该直角三角形的面积与内切圆半径并给出详细推导步骤与几何解释说明"
        write_jsonl(
            src_code,
            [
                {
                    "id": "c_ok_1",
                    "messages": [
                        {"role": "user", "content": "Write Python factorial"},
                        {"role": "assistant", "content": "```python\ndef fact(n):\n    return 1 if n <= 1 else n * fact(n - 1)\n```"},
                    ],
                },
                {
                    "id": "c_ok_2",
                    "messages": [
                        {"role": "user", "content": "Write Python fib"},
                        {"role": "assistant", "content": "```python\ndef fib(n):\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n```"},
                    ],
                },
                {
                    "id": "c_bad_syntax",
                    "messages": [
                        {"role": "user", "content": "Broken python"},
                        {"role": "assistant", "content": "```python\ndef oops(x\n    return x\n```"},
                    ],
                },
            ],
        )
        write_jsonl(
            src_chat,
            [
                {
                    "id": "ch_leak",
                    "messages": [
                        {"role": "user", "content": cjk_leak},
                        {"role": "assistant", "content": "面积为6，内切圆半径为1。"},
                    ],
                },
                {
                    "id": "ch_ok_1",
                    "messages": [
                        {"role": "user", "content": "解释一下光合作用的基本过程。"},
                        {"role": "assistant", "content": "光合作用将光能转化为化学能，把二氧化碳和水合成为有机物并释放氧气。"},
                    ],
                },
                {
                    "id": "ch_ok_2",
                    "messages": [
                        {"role": "user", "content": "简述水的三态变化。"},
                        {"role": "assistant", "content": "水在温度和压强变化下可在固态冰、液态水和气态水蒸气之间相互转化。"},
                    ],
                },
            ],
        )
        # Include JSON scalar lines (regression for non-dict json.loads bug) + CJK benchmark line
        bench.write_text(f"42\n[1, 2, 3]\n\"scalar\"\n{cjk_leak}\n", encoding="utf-8")

        recipe_path = self.root / "recipe.yaml"
        recipe_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "run_name": "v22-unit",
                    "output_dir": str(out_dir),
                    "progress": False,
                    "sources": [
                        {"name": "code_src", "path": str(src_code), "domain": "code", "lang": "en"},
                        {"name": "chat_src", "path": str(src_chat), "domain": "chat", "lang": "zh"},
                    ],
                    "clean": {
                        "preset": "sft-v22-clean",
                        "domain_overrides": {
                            "code": {
                                "require_code_block": True,
                                "no_code_syntax_error": True,
                            }
                        },
                    },
                    "decontam": {
                        "enabled": True,
                        "mode": "both",
                        "window_chars": 32,
                        "references": [str(bench)],
                    },
                    "export": {
                        "format": "parquet",
                        "val_ratio": 0.5,
                        "stratified_val": True,
                        "group_by_domain": True,
                    },
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        manifest = run_sft_recipe(recipe_path)
        self.assertEqual(manifest["clean_dropped"], 1)  # c_bad_syntax
        self.assertEqual(manifest["decontam_hits"], 1)  # ch_leak caught by CJK shingle!
        self.assertEqual(manifest["summary"]["total_records"], 4)
        self.assertTrue((out_dir / "data" / "code" / "train.parquet").exists())
        self.assertTrue((out_dir / "data" / "chat" / "train.parquet").exists())
        self.assertTrue((out_dir / "data" / "val.parquet").exists())

    def test_judge_default_prompts_include_fairness_guidance(self):
        for prompt in (DEFAULT_SINGLE_SCORE_PROMPT, DEFAULT_CRITERIA_PROMPT):
            self.assertIn("irrelevant to the user's request", prompt)
            self.assertIn("truncation markers", prompt)
