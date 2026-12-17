import io
import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

from support import DatautilTestCase, write_jsonl

from datautil.cli import main
from datautil.common.storage import iter_raw
from datautil.conversation.reader import read_records
from datautil.conversation.sampling import sample_records


class StreamingTests(DatautilTestCase):
    def test_sample_preserves_seeded_selection_on_many_records(self):
        source = self.root / "source.jsonl"
        output = self.root / "sample.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": f"r{index:05d}",
                    "messages": [{"role": "user", "content": str(index)}],
                }
                for index in range(3000)
            ],
        )
        expected = [
            record.record_id
            for record in sample_records(list(read_records(str(source))), 37, 42)
        ]
        self.assertEqual(
            main(
                [
                    "sample",
                    str(source),
                    "-o",
                    str(output),
                    "--count",
                    "37",
                    "--seed",
                    "42",
                ]
            ),
            0,
        )
        self.assertEqual([item["id"] for _, item in iter_raw(str(output))], expected)

    def test_split_keeps_overlapping_groups_together_and_is_repeatable(self):
        source = self.root / "source.jsonl"
        groups = self.root / "groups.jsonl"
        train = self.root / "train.jsonl"
        test = self.root / "test.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": f"r{index:04d}",
                    "messages": [{"role": "user", "content": str(index)}],
                }
                for index in range(1200)
            ],
        )
        write_jsonl(
            groups,
            [
                {"group_id": "first", "record_ids": ["r0001", "r0002"], "pairs": []},
                {"group_id": "second", "record_ids": ["r0002", "r0003"], "pairs": []},
            ],
        )
        command = [
            "split",
            str(source),
            "--train",
            str(train),
            "--test",
            str(test),
            "--groups",
            str(groups),
            "--test-ratio",
            "0.2",
            "--seed",
            "42",
        ]
        self.assertEqual(main(command), 0)
        first_train = [row["id"] for _, row in iter_raw(str(train))]
        first_test = [row["id"] for _, row in iter_raw(str(test))]
        self.assertEqual(len(first_train) + len(first_test), 1200)
        self.assertTrue(
            {"r0001", "r0002", "r0003"} <= set(first_train)
            or {"r0001", "r0002", "r0003"} <= set(first_test)
        )
        self.assertEqual(main(command), 0)
        self.assertEqual([row["id"] for _, row in iter_raw(str(train))], first_train)
        self.assertEqual([row["id"] for _, row in iter_raw(str(test))], first_test)

    def test_dedup_apply_reads_groups_from_disk_and_limits_report_details(self):
        source = self.root / "source.jsonl"
        groups = self.root / "groups.jsonl"
        output = self.root / "unique.jsonl"
        report = self.root / "report.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": f"r{index:04d}",
                    "messages": [{"role": "user", "content": str(index)}],
                }
                for index in range(1200)
            ],
        )
        write_jsonl(
            groups,
            [
                {
                    "group_id": "all",
                    "record_ids": [f"r{index:04d}" for index in range(1200)],
                    "pairs": [],
                }
            ],
        )
        self.assertEqual(
            main(
                [
                    "dedup",
                    str(source),
                    "-o",
                    str(output),
                    "--apply",
                    str(groups),
                    "--keep",
                    "first",
                    "--report",
                    str(report),
                ]
            ),
            0,
        )
        self.assertEqual([row["id"] for _, row in iter_raw(str(output))], ["r0000"])
        summary = next(iter_raw(str(report)))[1]
        self.assertEqual(summary["dropped_count"], 1199)
        self.assertEqual(len(summary["decisions"]), 1000)
        self.assertTrue(summary["decisions_truncated"])

    def test_duplicate_ids_fail_before_outputs_are_written(self):
        source = self.root / "source.jsonl"
        output = self.root / "sample.jsonl"
        write_jsonl(
            source,
            [
                {"id": "same", "messages": [{"role": "user", "content": "one"}]},
                {"id": "same", "messages": [{"role": "user", "content": "two"}]},
            ],
        )
        self.assertEqual(
            main(["sample", str(source), "-o", str(output), "--count", "1"]), 1
        )
        self.assertFalse(output.exists())

    def test_validate_reports_later_rows_and_caps_issue_details(self):
        source = self.root / "source.jsonl"
        valid = {"id": "same", "messages": [{"role": "user", "content": "valid"}]}
        other = {
            "id": "other",
            "messages": [{"role": "user", "content": "still valid"}],
        }
        source.write_text(
            "\n".join(
                [
                    json.dumps(valid),
                    "{broken json",
                    json.dumps(valid),
                    json.dumps(
                        {
                            "id": "bad-role",
                            "messages": [{"role": "alien", "content": "x"}],
                        }
                    ),
                    json.dumps(other),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        captured = io.StringIO()
        with redirect_stdout(captured):
            status = main(
                [
                    "check",
                    str(source),
                    "--only",
                    "validate",
                    "--from",
                    "openai-messages",
                    "--max-errors",
                    "2",
                    "--json",
                ]
            )
        summary = json.loads(captured.getvalue())
        validation = summary["validation"]
        self.assertEqual(status, 1)
        self.assertEqual(
            (
                summary["read_count"],
                validation["issue_count"],
                len(validation["issues"]),
            ),
            (5, 3, 2),
        )
        self.assertEqual(
            [item["code"] for item in validation["issues"]],
            ["invalid_json", "duplicate_record_id"],
        )
        self.assertTrue(validation["issues_truncated"])

    def test_stdin_records_without_ids_remain_deterministic(self):
        payload = (
            json.dumps({"messages": [{"role": "user", "content": "same input"}]}) + "\n"
        ).encode()
        outputs = [self.root / "first.jsonl", self.root / "second.jsonl"]
        for output in outputs:
            with patch.object(
                sys, "stdin", io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8")
            ):
                self.assertEqual(
                    main(
                        [
                            "sample",
                            "-",
                            "-o",
                            str(output),
                            "--from",
                            "openai-messages",
                            "--count",
                            "1",
                            "--seed",
                            "42",
                        ]
                    ),
                    0,
                )
        self.assertEqual(
            [item for _, item in iter_raw(str(outputs[0]))],
            [item for _, item in iter_raw(str(outputs[1]))],
        )

    def test_disk_index_spills_cleanly_past_memory_limit(self):
        from datautil.common.index import DiskIndex

        with DiskIndex(str(self.root), memory_limit=4) as idx:
            for i in range(3):
                self.assertTrue(idx.add_unique(f"id-{i}", f"file:{i}"))
            # Still in memory mode, no SQLite file yet.
            self.assertFalse((self.root / "index.sqlite3").exists())
            self.assertFalse(idx.add_unique("id-1", "file:dup"))
            self.assertEqual(idx.first_location("id-1"), "file:1")

            # Reaching memory_limit spills cleanly to SQLite.
            self.assertTrue(idx.add_unique("id-3", "file:3"))
            self.assertTrue((self.root / "index.sqlite3").exists())
            self.assertTrue(idx.add_unique("id-4", "file:4"))
            self.assertFalse(idx.add_unique("id-0", "file:dup0"))
            self.assertFalse(idx.add_unique("id-4", "file:dup4"))
            self.assertEqual(idx.first_location("id-0"), "file:0")
            self.assertEqual(idx.first_location("id-4"), "file:4")

    def test_dedup_scan_exact_and_token_spill_equivalence(self):
        import datautil.conversation.dedup as conv_dedup

        source = self.root / "spill.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": f"r{i}",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Prompt text number {i % 5} with enough words for shingles.",
                        },
                        {
                            "role": "assistant",
                            "content": f"Answer text number {i % 5} with distinct content.",
                        },
                    ],
                }
                for i in range(12)
            ],
        )
        records = list(read_records(str(source)))
        for threshold in (0.8, 1.0):
            in_mem = conv_dedup.dedup_scan(records, threshold=threshold)
            with (
                patch.object(conv_dedup, "_EXACT_CACHE_MAX_ITEMS", 2),
                patch.object(conv_dedup, "_TOKEN_CACHE_MAX_ITEMS", 2),
            ):
                spilled = conv_dedup.dedup_scan(records, threshold=threshold)
            self.assertEqual(spilled, in_mem)

    def test_split_memory_fast_path_matches_sqlite_spill(self):
        from datautil.conversation.sampling import GroupIndex, split_file

        source = self.root / "split_src.jsonl"
        groups = self.root / "split_groups.jsonl"
        write_jsonl(
            source,
            [
                {
                    "id": f"r{i:04d}",
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                }
                for i in range(60)
            ],
        )
        write_jsonl(
            groups,
            [
                {"group_id": "g1", "record_ids": ["r0001", "r0002", "r0003"], "pairs": []},
                {"group_id": "g2", "record_ids": ["r0010", "r0011"], "pairs": []},
            ],
        )
        t1, e1 = self.root / "tr_mem.jsonl", self.root / "te_mem.jsonl"
        t2, e2 = self.root / "tr_sql.jsonl", self.root / "te_sql.jsonl"
        split_file(str(source), str(t1), str(e1), "openai-messages", 0.2, 42, str(groups))

        orig_init = GroupIndex.__init__
        with patch.object(
            GroupIndex,
            "__init__",
            lambda self_idx, directory: orig_init(self_idx, directory, memory_limit=10),
        ):
            split_file(
                str(source), str(t2), str(e2), "openai-messages", 0.2, 42, str(groups)
            )
        self.assertEqual(t1.read_bytes(), t2.read_bytes())
        self.assertEqual(e1.read_bytes(), e2.read_bytes())

