"""Tests for composable field projection, quality-aware resolvers, and multi-stage dedup policies."""

from __future__ import annotations

import unittest
import numpy as np

from support import DatautilTestCase

from datautil.conversation.dedup_policy import run_dedup_policy, validate_dedup_policy
from datautil.conversation.model import Conversation, DatasetRecord, Message, ToolCall
from datautil.conversation.text import project_record_text


def _rec(
    rid: str,
    user: str,
    assistant: str,
    *,
    system: str | None = None,
    thinking: str | None = None,
    tool_calls: list[ToolCall] | None = None,
) -> DatasetRecord:
    msgs: list[Message] = []
    if system:
        msgs.append(Message(role="system", content=system))
    msgs.append(Message(role="user", content=user))
    msgs.append(
        Message(
            role="assistant",
            content=assistant,
            reasoning_content=thinking,
            tool_calls=tool_calls or [],
        )
    )
    return DatasetRecord(
        record_id=rid,
        source_location="test:1",
        conversation=Conversation(messages=msgs),
    )


class _DummyEmbedder:
    def encode(self, texts):
        vecs = []
        for t in texts:
            if "gravity" in t:
                vecs.append([1.0, 0.0, 0.0])
            elif "quantum" in t:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


class DedupPolicyTests(DatautilTestCase):
    def test_composable_field_projection(self):
        rec = _rec(
            "p1",
            user="Compute 2+2",
            assistant="4",
            system="You are helpful.",
            thinking="Add two and two to get four.",
            tool_calls=[ToolCall(id="call_1", name="calc", arguments={"expr": "2+2"})],
        )
        t_think_only = project_record_text(rec, fields=["assistant.thinking"])
        self.assertEqual(t_think_only, "thinking:Add two and two to get four.")

        t_joint = project_record_text(
            rec, fields=["assistant.thinking", "assistant.content"]
        )
        self.assertIn("thinking:Add two and two to get four.", t_joint)
        self.assertIn("assistant:4", t_joint)
        self.assertNotIn("system:", t_joint)

        t_tools = project_record_text(rec, fields=["user", "assistant.tool_calls"])
        self.assertIn("user:Compute 2+2", t_tools)
        self.assertIn('tool:calc:{"expr": "2+2"}', t_tools)

    def test_quality_resolver_keeps_best_record(self):
        records = [
            _rec("low", "What is the capital of France?", "Paris", thinking="Long rambling thought."),
            _rec("high", "What is the capital of France?", "Paris.", thinking="Paris is France's capital."),
        ]
        meta = [
            {"domain": "qa", "quality_score": 0.4, "priority": 1, "thinking_chars": 200},
            {"domain": "qa", "quality_score": 0.95, "priority": 1, "thinking_chars": 26},
        ]
        policy = validate_dedup_policy(
            {
                "resolver": "quality_score",
                "stages": [
                    {"name": "u_exact", "type": "exact", "fields": ["user"], "min_chars": 5}
                ],
            }
        )
        res = run_dedup_policy(records, meta, policy)
        self.assertEqual(res.kept_indices, [1])
        self.assertEqual(res.dropped_by_stage["u_exact"], 1)

    def test_domain_skip_and_min_chars_protect_math_and_long_reading(self):
        records = [
            _rec("m1", "Solve x+1=6", "5", thinking="Subtract 1 from 6 to get 5."),
            _rec("m2", "Solve y+2=7", "5", thinking="Subtract 2 from 7 to get 5."),
            _rec("lr1", "Read the following passage carefully: " + "A" * 100 + " Q1?", "Ans1"),
            _rec("lr2", "Read the following passage carefully: " + "A" * 100 + " Q2?", "Ans2"),
            _rec("lr3", "Read the following passage carefully: " + "A" * 100 + " Q3?", "Ans3"),
        ]
        meta = [
            {"domain": "math", "quality_score": 0.9},
            {"domain": "math", "quality_score": 0.9},
            {"domain": "long_reading", "quality_score": 0.9},
            {"domain": "long_reading", "quality_score": 0.9},
            {"domain": "long_reading", "quality_score": 0.9},
        ]
        policy = validate_dedup_policy(
            {
                "resolver": "quality_score",
                "stages": [
                    {
                        "name": "resp_exact",
                        "type": "exact",
                        "fields": ["assistant.thinking", "assistant.content"],
                        "min_chars": 60,
                    },
                    {
                        "name": "tpl_cap",
                        "type": "template_cap",
                        "fields": ["user.first"],
                        "prefix_chars": 40,
                        "max_per_template": 1,
                        "skip_domains": ["long_reading"],
                    },
                ],
            }
        )
        res = run_dedup_policy(records, meta, policy)
        self.assertEqual(res.total_kept, 5)

    def test_thinking_only_dedup_and_semantic_cluster_cap(self):
        records = [
            _rec("t1", "Explain gravity in simple terms", "Gravity attracts mass.", thinking="Same template reasoning chain."),
            _rec("t2", "What is gravity?", "Gravity pulls objects together.", thinking="Different reasoning about gravity."),
            _rec("t3", "How does gravity work?", "Mass curves spacetime.", thinking="Spacetime curvature explanation."),
            _rec("t4", "Explain quantum tunneling", "Particles cross barriers.", thinking="Wavefunction decay across barrier."),
        ]
        meta = [
            {"domain": "qa", "quality_score": 0.7},
            {"domain": "qa", "quality_score": 0.95},
            {"domain": "qa", "quality_score": 0.85},
            {"domain": "qa", "quality_score": 0.9},
        ]
        policy = validate_dedup_policy(
            {
                "resolver": "quality_score",
                "stages": [
                    {
                        "name": "sem",
                        "type": "semantic",
                        "fields": ["user.first"],
                        "threshold": 0.95,
                    }
                ],
            }
        )
        res = run_dedup_policy(records, meta, policy, embedding_backend=_DummyEmbedder())
        # Among the 3 gravity records, quality_score=0.95 (idx 1) wins; quantum (idx 3) is kept.
        self.assertEqual(res.kept_indices, [1, 3])


if __name__ == "__main__":
    unittest.main()
