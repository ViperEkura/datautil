"""Tests for JSON-object tool arguments preserved through conversation operations."""

from support import DatautilTestCase, write_jsonl

from datautil.cli import main
from datautil.common.storage import iter_raw
from datautil.conversation.dedup import dedup_scan
from datautil.conversation.reader import read_records


class ToolArgumentObjectTests(DatautilTestCase):
    def test_object_arguments_round_trip_and_dedup(self):
        source = self.root / "source.jsonl"
        output = self.root / "clean.jsonl"
        cleaned = self.root / "cleaned.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": "obj",
                    "messages": [
                        {"role": "user", "content": "What is the weather in Paris?"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": {"city": "Paris", "unit": "c"},
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "20C"},
                        {"role": "assistant", "content": "It is 20C in Paris."},
                    ],
                }
            ],
        )
        self.assertEqual(main(["convert", str(source), "-o", str(output), "--from", "openai-messages", "--to", "openai-messages"]), 0)
        raw = next(iter_raw(str(output)))[1]
        arguments = raw["messages"][1]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(arguments, {"city": "Paris", "unit": "c"})
        self.assertEqual(main(["clean", str(source), "-o", str(cleaned), "--from", "openai-messages", "--preset", "sft-anti-repetition"]), 0)
        self.assertEqual(
            next(iter_raw(str(cleaned)))[1]["messages"][1]["tool_calls"][0]["function"]["arguments"],
            {"city": "Paris", "unit": "c"},
        )
        records = list(read_records(str(source)))
        self.assertEqual(dedup_scan(records, 1.0, scope="response"), [])
        self.assertEqual(dedup_scan(records, 1.0, scope="conversation"), [])
