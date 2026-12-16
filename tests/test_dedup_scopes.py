"""Tests for prompt and response dedup scopes."""

from support import DatautilTestCase, write_jsonl

from datautil.conversation.dedup import dedup_scan
from datautil.conversation.reader import read_records


def _record(rid, messages):
    return {"id": rid, "messages": messages}


class PromptResponseScopeTests(DatautilTestCase):
    def test_prompt_and_response_scopes(self):
        path = self.root / "records.jsonl"
        write_jsonl(
            path,
            [
                _record(
                    "a",
                    [
                        {"role": "user", "content": "Explain gradient descent in detail"},
                        {
                            "role": "assistant",
                            "content": "Gradient descent follows the negative gradient of the loss.",
                        },
                    ],
                ),
                _record(
                    "b",
                    [
                        {"role": "user", "content": "Explain gradient descent in detail"},
                        {
                            "role": "assistant",
                            "content": "It is an iterative optimization algorithm used for training neural networks.",
                        },
                    ],
                ),
                _record(
                    "c",
                    [
                        {"role": "user", "content": "What is the capital city of Australia?"},
                        {
                            "role": "assistant",
                            "content": "Gradient descent follows the negative gradient of the loss.",
                        },
                    ],
                ),
            ],
        )
        records = list(read_records(str(path)))
        prompt_groups = dedup_scan(records, 1.0, scope="prompt")
        self.assertEqual(
            {tuple(group["record_ids"]) for group in prompt_groups}, {("a", "b")}
        )
        response_groups = dedup_scan(records, 1.0, scope="response")
        self.assertEqual(
            {tuple(group["record_ids"]) for group in response_groups}, {("a", "c")}
        )
        conversation_groups = dedup_scan(records, 1.0, scope="conversation")
        self.assertEqual(conversation_groups, [])

    def test_response_scope_ignores_non_assistant_text(self):
        path = self.root / "records.jsonl"
        write_jsonl(
            path,
            [
                _record(
                    "a",
                    [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": "Question one about algorithms"},
                        {"role": "assistant", "content": "Answer alpha with details."},
                    ],
                ),
                _record(
                    "b",
                    [
                        {"role": "user", "content": "Question two about databases"},
                        {"role": "assistant", "content": "Answer alpha with details."},
                    ],
                ),
            ],
        )
        records = list(read_records(str(path)))
        groups = dedup_scan(records, 1.0, scope="response")
        self.assertEqual(
            {tuple(group["record_ids"]) for group in groups}, {("a", "b")}
        )
        self.assertEqual(dedup_scan(records, 1.0, scope="prompt"), [])

    def test_prompt_no_system_ignores_system_persona(self):
        path = self.root / "records.jsonl"
        write_jsonl(
            path,
            [
                _record(
                    "a",
                    [
                        {"role": "system", "content": "You are Johnson the roleplayer."},
                        {"role": "user", "content": "Describe the task."},
                        {"role": "assistant", "content": "Alpha."},
                    ],
                ),
                _record(
                    "b",
                    [
                        {"role": "system", "content": "You are the Agent policy."},
                        {"role": "user", "content": "Describe the task."},
                        {"role": "assistant", "content": "Beta."},
                    ],
                ),
            ],
        )
        records = list(read_records(str(path)))
        self.assertEqual(dedup_scan(records, 1.0, scope="prompt"), [])
        groups = dedup_scan(records, 1.0, scope="prompt_no_system")
        self.assertEqual(
            {tuple(group["record_ids"]) for group in groups}, {("a", "b")}
        )
