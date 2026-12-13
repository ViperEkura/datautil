"""Tests for intra-sample repetition detection, SFT cleaning rules, and pretrain quality checks."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from support import DatautilTestCase, write_jsonl

from datautil.application.commands import execute
from datautil.application.parser import _parser
from datautil.application.results import CommandSpec
from datautil.cli import main
from datautil.common.errors import DataError
from datautil.common.io import iter_raw
from datautil.common.repetition import (
    detect_trailing_loop,
    has_unclosed_code_fence,
    measure_text_repetition,
)
from datautil.conversation.transform import load_rules, validate_rules
from datautil.pretrain.model import DocumentRecord
from datautil.pretrain.quality import document_quality_issues, validate_document_quality


class RepetitionTests(DatautilTestCase):
    def test_clean_chinese_english_and_code_are_not_flagged(self):
        zh = (
            "深度学习模型在有监督微调阶段需要高质量且多样化的对话数据。\n"
            "如果训练样本中包含大量截断回复或循环复读，模型在推理阶段往往难以正常停止。\n"
            "因此我们在清洗阶段同时关注文本长度、结构完整性与内部重复率。"
        )
        en = (
            "Supervised fine-tuning requires diverse, complete assistant responses. "
            "When truncated completions enter the dataset, the model underestimates "
            "the end-of-sequence token probability and falls into degeneration loops."
        )
        code = (
            "Here is a clean Python example:\n\n"
            "```python\n"
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n"
            "```\n\n"
            "Let me know if you want unit tests."
        )
        for sample in (zh, en, code):
            metrics = measure_text_repetition(sample)
            self.assertFalse(metrics.trailing_loop.detected, sample)
            self.assertFalse(metrics.unclosed_code_fence, sample)
            self.assertLessEqual(metrics.duplicate_line_ratio, 0.05, sample)
            self.assertLessEqual(metrics.duplicate_ngram_ratio, 0.05, sample)

    def test_markdown_and_latex_delimiters_do_not_inflate_dup_ratios(self):
        structured = (
            "### 1. 定义\n"
            "基因表达是指基因指导合成功能性产物的过程。\n\n"
            "---\n\n"
            "### 2. 数学推导\n\n"
            "$$\n"
            "x_1 + x_2 = 10\n"
            "$$\n\n"
            "---\n\n"
            "### 3. 进一步化简\n\n"
            "$$\n"
            "y = 2x + 3\n"
            "$$\n\n"
            "---\n\n"
            "### 4. 结论\n"
            "综合上述步骤可得最终解析解。\n"
        )
        metrics = measure_text_repetition(structured)
        self.assertEqual(metrics.duplicate_line_ratio, 0.0)
        self.assertEqual(metrics.duplicate_paragraph_ratio, 0.0)

    def test_trailing_loop_detects_exact_and_mid_period_cutoff(self):
        zh_loop = (
            "前面是一段正常的分析内容，我们先检查输入参数是否正确。\n"
            + "等等，让我再仔细检查一下这个步骤是否正确。" * 5
            + "等等，让我再仔细"
        )
        loop = detect_trailing_loop(zh_loop)
        self.assertTrue(loop.detected)
        self.assertGreaterEqual(loop.repeats, 5)
        self.assertGreater(loop.period, 10)

        en_loop = (
            "First, inspect the configuration file.\n"
            + "Therefore we must verify the output again. " * 4
            + "Therefore we must"
        )
        en_result = detect_trailing_loop(en_loop)
        self.assertTrue(en_result.detected)
        self.assertGreaterEqual(en_result.repeats, 4)

        char_spam = "Normal prefix text here. " + "哈哈" * 30
        self.assertTrue(detect_trailing_loop(char_spam).detected)

    def test_tail_ngram_catches_counter_incrementing_loop_at_end(self):
        normal_intro = "\n".join(
            f"Paragraph {i}: Here we discuss topic number {i} with distinct details about system design."
            for i in range(25)
        )
        numbered_tail = "\n".join(
            f"步骤{i}：我们需要再次确认当前配置是否满足生产环境的所有校验要求并重新检查输出结果。"
            for i in range(1, 20)
        )
        metrics = measure_text_repetition(normal_intro + "\n" + numbered_tail)
        self.assertGreater(metrics.tail_duplicate_ngram_ratio, 0.5)

    def test_unclosed_code_fence_detection(self):
        self.assertFalse(has_unclosed_code_fence("```python\nprint(1)\n```\n"))
        self.assertTrue(has_unclosed_code_fence("```python\nprint(1)\n"))
        self.assertFalse(has_unclosed_code_fence("~~~~\n```nested\n~~~~\n"))
        self.assertTrue(has_unclosed_code_fence("```json\n{\"a\": 1}\n```\n```bash\nls"))

    def test_compression_ratio_detects_low_entropy_text(self):
        repetitive = ("alpha beta gamma delta epsilon zeta eta theta\n") * 25
        metrics = measure_text_repetition(repetitive)
        self.assertIsNotNone(metrics.compression_ratio)
        self.assertLess(metrics.compression_ratio, 0.2)
        self.assertGreater(metrics.duplicate_line_ratio, 0.9)
        self.assertGreater(metrics.duplicate_ngram_ratio, 0.8)

        short = "Too short for compression ratio."
        self.assertIsNone(measure_text_repetition(short).compression_ratio)

    def test_analyze_repetition_cli_flags_sft_issues_and_writes_details(self):
        source = self.root / "sft.jsonl"
        flagged = self.root / "flagged.jsonl"
        report = self.root / "report.jsonl"
        call = lambda ident, args="{}": {
            "id": ident,
            "type": "function",
            "function": {"name": "search", "arguments": args},
        }
        write_jsonl(
            source,
            [
                {
                    "id": "clean-1",
                    "messages": [
                        {"role": "user", "content": "解释一下快速排序"},
                        {
                            "role": "assistant",
                            "content": "好的，下面我来为你详细解答关于这个算法的核心原理：快速排序通过基准值将数组划分成左右两部分并递归排序。",
                        },
                    ],
                },
                {
                    "id": "clean-2",
                    "messages": [
                        {"role": "user", "content": "解释一下归并排序"},
                        {
                            "role": "assistant",
                            "content": "好的，下面我来为你详细解答关于这个算法的核心原理：归并排序采用分治策略将序列拆分后再有序合并。",
                        },
                    ],
                },
                {
                    "id": "tail-loop",
                    "messages": [
                        {"role": "user", "content": "求解方程"},
                        {
                            "role": "assistant",
                            "content": "我们先把方程化简。\n"
                            + "所以最终的答案是四十二。" * 8,
                        },
                    ],
                },
                {
                    "id": "thinking-loop",
                    "messages": [
                        {"role": "user", "content": "证明题"},
                        {
                            "role": "assistant",
                            "reasoning_content": "先看条件一。"
                            + "等等，我再重新核对一遍这个推导过程。" * 6,
                            "content": "证毕。",
                        },
                    ],
                },
                {
                    "id": "malformed-think",
                    "messages": [
                        {"role": "user", "content": "写个推理"},
                        {
                            "role": "assistant",
                            "content": "<think>思考到一半被截断了",
                        },
                    ],
                },
                {
                    "id": "unclosed-fence",
                    "messages": [
                        {"role": "user", "content": "写代码"},
                        {
                            "role": "assistant",
                            "content": "实现如下：\n```python\ndef solve():\n    return 42",
                        },
                    ],
                },
                {
                    "id": "tool-loop",
                    "messages": [
                        {"role": "user", "content": "查一下状态"},
                        {"role": "assistant", "content": "", "tool_calls": [call("c1")]},
                        {"role": "tool", "tool_call_id": "c1", "content": "err"},
                        {"role": "assistant", "content": "", "tool_calls": [call("c2")]},
                        {"role": "tool", "tool_call_id": "c2", "content": "err"},
                        {"role": "assistant", "content": "", "tool_calls": [call("c3")]},
                        {"role": "tool", "tool_call_id": "c3", "content": "err"},
                        {"role": "assistant", "content": "失败了"},
                    ],
                },
            ],
        )

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(
                main(["analyze", "repetition", str(source), "--from", "openai-messages"]),
                0,
            )
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["command"], "repetition")
        self.assertEqual(summary["record_count"], 7)
        self.assertEqual(summary["flagged_count"], 5)
        self.assertEqual(summary["reason_counts"]["trailing_loop"], 2)
        self.assertEqual(summary["reason_counts"]["malformed_thinking"], 1)
        self.assertEqual(summary["reason_counts"]["unclosed_code_fence"], 1)
        self.assertEqual(summary["reason_counts"]["repeated_tool_calls"], 1)
        # Prefix concentration picks up the repeated 2 records starting with "好的，我来为你详细解释"
        self.assertTrue(
            any(
                item["prefix"].startswith("好的，下面我来为你详细解答")
                and item["count"] == 2
                for item in summary["top_assistant_prefixes"]
            )
        )

        # Writing -o outputs flagged details and prints summary to stderr
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(
                main(
                    [
                        "analyze",
                        "repetition",
                        str(source),
                        "--from",
                        "openai-messages",
                        "-o",
                        str(flagged),
                        "--report",
                        str(report),
                    ]
                ),
                0,
            )
        rows = [row for _, row in iter_raw(str(flagged))]
        self.assertEqual(
            [row["record_id"] for row in rows],
            [
                "tail-loop",
                "thinking-loop",
                "malformed-think",
                "unclosed-fence",
                "tool-loop",
            ],
        )
        by_id = {row["record_id"]: row for row in rows}
        self.assertEqual(by_id["thinking-loop"]["trailing_loop_source"], "thinking")
        self.assertEqual(by_id["tool-loop"]["max_repeated_tool_calls"], 3)
        self.assertEqual(next(iter_raw(str(report)))[1]["flagged_count"], 5)

        # Invalid thresholds fail cleanly with exit code 1
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "analyze",
                        "repetition",
                        str(source),
                        "--min-compression-ratio",
                        "0",
                    ]
                ),
                1,
            )

    def test_prepare_clean_filters_sft_repetition_and_truncation_on_parquet_and_jsonl(self):
        source = self.root / "sft.parquet"
        cleaned = self.root / "cleaned.parquet"
        report = self.root / "clean-report.jsonl"
        pq.write_table(
            pa.table(
                {
                    "id": ["ok", "loop", "unclosed", "long-think"],
                    "messages": [
                        [
                            {"role": "user", "content": "Hello"},
                            {
                                "role": "assistant",
                                "content": "Here is a concise, complete answer.",
                                "reasoning_content": "Brief thought.",
                            },
                        ],
                        [
                            {"role": "user", "content": "Explain"},
                            {
                                "role": "assistant",
                                "content": "Repeat me please. " * 10,
                                "reasoning_content": None,
                            },
                        ],
                        [
                            {"role": "user", "content": "Code"},
                            {
                                "role": "assistant",
                                "content": "```python\nx = 1",
                                "reasoning_content": None,
                            },
                        ],
                        [
                            {"role": "user", "content": "Think"},
                            {
                                "role": "assistant",
                                "content": "Done.",
                                "reasoning_content": "A" * 120,
                            },
                        ],
                    ],
                }
            ),
            source,
        )
        rules_path = self.root / "rules.yaml"
        rules_path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "rules": [
                        {
                            "op": "keep_if",
                            "conditions": {
                                "no_trailing_loop": True,
                                "no_unclosed_code_fence": True,
                                "no_malformed_thinking": True,
                                "max_dup_ngram_ratio": 0.25,
                                "max_thinking_chars": 100,
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "prepare",
                        "clean",
                        str(source),
                        "-o",
                        str(cleaned),
                        "--from",
                        "openai-messages",
                        "--rules",
                        str(rules_path),
                        "--report",
                        str(report),
                    ]
                ),
                0,
            )
        kept = [row for _, row in iter_raw(str(cleaned))]
        self.assertEqual([row["id"] for row in kept], ["ok"])
        summary = next(iter_raw(str(report)))[1]
        self.assertEqual(summary["written_count"], 1)
        self.assertEqual(summary["dropped_count"], 3)

        # Ensure bundled example rule file validates cleanly
        example_rules = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "sft-anti-repetition.yaml"
        )
        self.assertGreaterEqual(len(load_rules(str(example_rules))), 3)

        # Invalid rule condition values raise DataError
        with self.assertRaises(DataError):
            validate_rules(
                {"version": 1, "rules": [{"op": "keep_if", "conditions": {"no_trailing_loop": "yes"}}]}
            )
        with self.assertRaises(DataError):
            validate_rules(
                {"version": 1, "rules": [{"op": "keep_if", "conditions": {"max_dup_ngram_ratio": 1.5}}]}
            )
        with self.assertRaises(DataError):
            validate_rules(
                {"version": 1, "rules": [{"op": "keep_if", "conditions": {"min_compression_ratio": 0}}]}
            )

    def test_pipeline_supports_analyze_repetition_and_clean(self):
        source = self.root / "input.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": "good",
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello, how can I help you today?"},
                    ],
                },
                {
                    "id": "bad",
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "这是一句不断重复的话。" * 10},
                    ],
                },
            ],
        )
        config = self.root / "pipeline.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "steps": [
                        {
                            "id": "rep_check",
                            "command": "analyze repetition",
                            "input": "input.jsonl",
                            "from": "openai-messages",
                            "output": "flagged.jsonl",
                        },
                        {
                            "id": "cleaned",
                            "command": "prepare clean",
                            "input": "input.jsonl",
                            "output": "cleaned.jsonl",
                            "from": "openai-messages",
                            "rules": [
                                {
                                    "op": "keep_if",
                                    "conditions": {"no_trailing_loop": True},
                                }
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        parsed = _parser().parse_args(["pipeline", "run", str(config)])
        result = execute(CommandSpec(parsed.command, vars(parsed)))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(
            result.reports["rep_check"], str(self.root / "flagged.jsonl")
        )
        self.assertNotIn("rep_check", result.datasets)
        self.assertEqual(result.datasets["cleaned"], str(self.root / "cleaned.jsonl"))
        cleaned_rows = [row for _, row in iter_raw(str(self.root / "cleaned.jsonl"))]
        self.assertEqual([row["id"] for row in cleaned_rows], ["good"])

    def test_pretrain_document_quality_repetition_works_for_chinese_without_en_preset(self):
        cfg = validate_document_quality(
            {
                "min_chars": 20,
                "repetition": {
                    "max_dup_line_ratio": 0.30,
                    "max_dup_ngram_ratio": 0.25,
                    "min_compression_ratio": 0.20,
                    "no_trailing_loop": True,
                },
            },
            "test",
        )
        good_doc = DocumentRecord(
            "zh-good",
            "大语言模型在预训练阶段需要过滤内部高度重复的网页与日志，以减少生成退化。",
            "mem:1",
            {"language": "zh"},
        )
        self.assertEqual(document_quality_issues(good_doc, cfg), [])

        bad_doc = DocumentRecord(
            "zh-bad",
            "这是一个重复的测试句子用于验证文档内部的复读过滤规则。\n" * 12,
            "mem:2",
            {"language": "zh"},
        )
        issues = document_quality_issues(bad_doc, cfg)
        rules = {item["rule"] for item in issues}
        self.assertIn("repetition.duplicate_line_ratio", rules)
        self.assertIn("repetition.duplicate_ngram_ratio", rules)
        self.assertIn("repetition.trailing_loop", rules)

        with self.assertRaises(DataError):
            validate_document_quality({"repetition": {"unknown_key": 0.5}}, "test")
        with self.assertRaises(DataError):
            validate_document_quality({"repetition": {"no_trailing_loop": 1}}, "test")
