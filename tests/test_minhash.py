"""Signature and complete dedup artifacts must match the previous algorithms."""

import io
import json
import random
import sqlite3
import zlib
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasketch import MinHash
from support import DatautilTestCase

from datautil.common.minhash import MinHashEncoder
from datautil.conversation.dedup import dedup_scan
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.pretrain.dedup import DocumentDedupIndex
from datautil.pretrain.manifest_pipeline import run


class ScalarMinHashEncoder:
    """Reference: the old conversation/recipe signature loop, without reuse."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def compute(self, features):
        sketch = MinHash(**self.kwargs)
        for feature in features:
            sketch.update(feature.encode("utf-8"))
        return sketch


class PreviousStagedEncoder:
    """Reference: the existing staged path already used clear/update_batch."""

    def __init__(self, **kwargs):
        self.sketch = MinHash(**kwargs)

    def compute(self, features):
        self.sketch.clear()
        values = list(features)
        for start in range(0, len(values), 1024):
            self.sketch.update_batch(
                value.encode() for value in values[start : start + 1024]
            )
        return self.sketch


def conversation_workload(count=160):
    randomizer = random.Random(42)
    records = []
    for index in range(count):
        text = "".join(randomizer.choices("abcdefghijklmnopqrstuvwxyz ", k=1200))
        messages = (Message("user", text), Message("assistant", "An answer."))
        records.append(DatasetRecord(str(index), Conversation(messages), "fixture"))
        if index % 10 == 0:
            records.append(
                DatasetRecord(f"exact-{index}", Conversation(messages), "fixture")
            )
            records.append(
                DatasetRecord(
                    f"near-{index}",
                    Conversation((Message("user", text + " extra words"), messages[1])),
                    "fixture",
                )
            )
    return records


def document_workload(count=120):
    return [
        (record.conversation.messages[0].content, "document", record.record_id)
        for record in conversation_workload(count)
    ]


def document_results(rows, threshold=0.8):
    with sqlite3.connect(":memory:") as connection:
        index = DocumentDedupIndex(connection, threshold=threshold)
        matches = [index.check_or_add(*row) for row in rows]
        return (
            matches,
            (index.candidate_count, index.exact_count, index.near_count),
            list(connection.iterdump()),
        )


class MinHashTests(DatautilTestCase):
    def test_signatures_match_scalar_at_batch_boundaries_and_reset(self):
        for options in (
            {"seed": 1, "scheme": "affine32"},
            {"seed": 42, "scheme": "legacy", "hashfunc": zlib.crc32},
        ):
            encoder = MinHashEncoder(**options)
            reference = ScalarMinHashEncoder(**options)
            borrowed = None
            for size in (0, 1, 1023, 1024, 1025, 4099, 0, 3):
                features = [f"片段-é-{index}" for index in range(size)] + [
                    "repeat"
                ] * size
                expected = reference.compute(features)
                actual = encoder.compute(iter(features))
                np.testing.assert_array_equal(actual.hashvalues, expected.hashvalues)
                self.assertEqual(actual.hashvalues.dtype, expected.hashvalues.dtype)
                self.assertEqual(actual.seed, expected.seed)
                self.assertEqual(actual.scheme, expected.scheme)
                if borrowed is not None:
                    self.assertIs(actual, borrowed)
                borrowed = actual
            saved = encoder.compute(["first"]).digest()
            encoder.compute(["second"])
            np.testing.assert_array_equal(
                saved, reference.compute(["first"]).hashvalues
            )

    def test_batch_size_is_bounded_and_input_is_consumed_once(self):
        encoder = MinHashEncoder(batch_size=7)
        features = (str(index) for index in range(25))
        with patch.object(
            encoder._sketch, "update_batch", wraps=encoder._sketch.update_batch
        ) as update:
            encoder.compute(features)
        self.assertEqual(
            [len(call.args[0]) for call in update.call_args_list], [7, 7, 7, 4]
        )
        self.assertEqual(list(features), [])
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                MinHashEncoder(batch_size=invalid)

    def test_conversation_groups_and_counts_match_previous_loop(self):
        records = conversation_workload(25)
        records.append(
            DatasetRecord(
                "no-user",
                Conversation((Message("assistant", "Only an answer"),)),
                "fixture",
            )
        )
        for scope in ("conversation", "user"):
            for threshold in (0.7, 0.99, 1.0):
                actual_stats, expected_stats = {}, {}
                actual = dedup_scan(records, threshold, scope=scope, stats=actual_stats)
                with patch(
                    "datautil.conversation.dedup.MinHashEncoder", ScalarMinHashEncoder
                ):
                    expected = dedup_scan(
                        records, threshold, scope=scope, stats=expected_stats
                    )
                self.assertEqual(actual, expected)
                self.assertEqual(actual_stats, expected_stats)

    def test_document_matches_and_sqlite_buckets_match_previous_loop(self):
        rows = document_workload(25)
        rows += [
            ("", "paragraph", "empty"),
            ("Ａ", "paragraph", "short"),
            ("a", "paragraph", "folded"),
        ]
        for threshold in (0.8, 1.0):
            actual = document_results(rows, threshold)
            with patch("datautil.pretrain.dedup.MinHashEncoder", ScalarMinHashEncoder):
                expected = document_results(rows, threshold)
            self.assertEqual(actual, expected)

    def test_staged_signatures_keep_indices_and_audit_bytes_match(self):
        prose = " ".join(
            f"section{i} explains mechanism{i} with detailed examples."
            for i in range(40)
        )
        code = "\n".join(f"value_{i} = argument_{i} + {i}" for i in range(40))
        entries = [
            ("web2_en", [prose, prose.upper(), prose + " One addition."]),
            ("code2_py", [code, code + "\n# another comment", code + "\nanswer = 42"]),
            ("math2", [prose + " The answer: 42.", prose + " The answer: 43."]),
        ]
        files = []
        for index, (category, texts) in enumerate(entries):
            path = self.root / f"source-{index}.parquet"
            pq.write_table(pa.table({"content": texts}), path, row_group_size=2)
            files.append(
                {
                    "category": category,
                    "output_file": path.name,
                    "bytes": path.stat().st_size,
                }
            )
        manifest = self.root / "manifest.json"
        manifest.write_text(
            json.dumps({"status": "downloaded", "files": files}), encoding="utf-8"
        )

        def execute(name):
            return run(
                SimpleNamespace(
                    profile="astrai-100b",
                    manifest=manifest,
                    output=self.root / name,
                    workers=1,
                    shards=4,
                    candidate_cap=2000,
                    max_files=0,
                    stop_after_tasks=0,
                )
            )

        with redirect_stdout(io.StringIO()):
            actual = execute("current")
            with patch(
                "datautil.pretrain.manifest_pipeline.MinHashEncoder",
                PreviousStagedEncoder,
            ):
                expected = execute("reference")
        self.assertEqual(actual, expected)

        def artifacts(name):
            root = self.root / name
            return {
                str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
                and (
                    path.suffix in {".bin", ".u64"}
                    or path.name.endswith("samples.json")
                )
            }

        self.assertEqual(artifacts("current"), artifacts("reference"))
