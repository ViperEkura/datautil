"""Bounded verification text batches and exact uint64 signature lookup."""

from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from support import DatautilTestCase

from datautil.pretrain import manifest_pipeline as pipeline
from datautil.pretrain.manifest_index import extract, normalize, verify_pair


class VerificationTests(DatautilTestCase):
    def fixture(self, rows):
        path = self.root / "rows.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        plan = {
            "raw_root": str(self.root),
            "output": str(self.root),
            "ranks": [0],
            "files": [
                {
                    "category": "web2_en",
                    "output_file": path.name,
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                }
            ],
        }
        return plan

    def test_signature_lookup_preserves_uint64_precision(self):
        file_id = 1 << 22
        docs = [(file_id << 32) + value for value in (0, 1, 2, 5)]
        values = np.zeros(len(docs), dtype=pipeline.SIGNATURE)
        values["doc"] = docs
        for index in range(len(docs)):
            values[index]["signature"] = index
        path = (
            pipeline.job_path(str(self.root), "signatures", file_id) / "signatures.bin"
        )
        path.parent.mkdir(parents=True)
        values.tofile(path)
        with pipeline.TextReader({"output": str(self.root)}) as reader:
            for index, doc in enumerate(docs):
                np.testing.assert_array_equal(
                    reader.signature(doc), values[index]["signature"]
                )
            with self.assertRaisesRegex(RuntimeError, "no committed signature"):
                reader.signature(docs[-1] - 1)
        # Explicit close releases the mmap on Windows as well.
        path.unlink()

    def test_row_groups_are_read_once_and_texts_are_cached(self):
        rows = [{"content": f"  record {index}\n text  "} for index in range(8)]
        plan = self.fixture(rows)
        visits = []
        original = pq.ParquetFile.read_row_group

        def read(parquet, group, **kwargs):
            visits.append(group)
            return original(parquet, group, **kwargs)

        with (
            patch.object(pq.ParquetFile, "read_row_group", read),
            pipeline.TextReader(plan) as reader,
        ):
            requested = [7, 0, 4, 2, 1, 5, 3, 6, 0]
            with reader.text_batch(requested) as batch:
                for doc in requested:
                    self.assertEqual(batch.text(doc), f"record {doc} text")
            self.assertEqual(visits, [0, 1, 2, 3])
            with reader.text_batch(requested) as batch:
                self.assertEqual(batch.text(0), "record 0 text")
            self.assertEqual(visits, [0, 1, 2, 3])
            self.assertLessEqual(reader.document_bytes, reader.cache_bytes)

    def test_spilled_batch_survives_cache_eviction_and_closes_on_failure(self):
        rows = [{"content": "中文 " + str(index) + "x" * 100} for index in range(8)]
        plan = self.fixture(rows)
        with pipeline.TextReader(plan, cache_bytes=100, batch_bytes=1) as reader:
            with self.assertRaisesRegex(ValueError, "stop"):
                with reader.text_batch(range(8)) as batch:
                    spill = batch.spill
                    self.assertIsNotNone(spill)
                    self.assertLessEqual(batch.memory_bytes, 1)
                    self.assertLessEqual(reader.document_bytes, 100)
                    for doc in range(8):
                        self.assertEqual(batch.text(doc), rows[doc]["content"])
                    raise ValueError("stop")
            self.assertTrue(spill.closed)
            self.assertEqual(reader.text(0), rows[0]["content"])

    def test_verification_preserves_pair_order_counts_and_audit_sampling(self):
        rows = [
            {
                "content": " ".join(
                    f"section{i} provides explanation and example{i}" for i in range(40)
                )
                + f" tail {index % 3}"
            }
            for index in range(22)
        ]
        plan = self.fixture(rows)
        pairs = np.array(
            [(lose, keep) for lose in range(1, 22) for keep in range(lose)],
            dtype=pipeline.PAIR,
        )
        signatures = {
            index: np.full(128, index % 2, dtype="uint32") for index in range(22)
        }

        def signature(reader, doc):
            return signatures[int(doc)]

        expected_heaps = defaultdict(list)
        expected_stats = Counter(candidates=len(pairs), verified=0)
        expected_edges = []
        for pair in pairs:
            lose, keep = int(pair["lose"]), int(pair["keep"])
            agreement = float(
                np.count_nonzero(signatures[lose] == signatures[keep]) / 128
            )
            left, right = [normalize(extract(rows[doc]), False) for doc in (lose, keep)]
            matched, score, reason = (
                verify_pair(left, right, "web2_en")
                if agreement >= 0.5
                else (False, 0.0, "minhash_prefilter")
            )
            expected_stats[reason] += 1
            if matched:
                expected_edges.append((lose, keep, score))
            pipeline.sample_add(
                expected_heaps,
                "web2_en",
                {
                    "lose": lose,
                    "keep": keep,
                    "score": score,
                    "estimated_jaccard": agreement,
                    "reason": reason,
                    "matched": matched,
                    "source_excerpt": left[:400],
                    "kept_excerpt": right[:400],
                },
            )
        expected_audit = [entry[3] for entry in expected_heaps["web2_en"]]
        for size in (1, 7, 512):
            stats = Counter(candidates=len(pairs), verified=0)
            heaps = defaultdict(list)
            with (
                patch.object(pipeline.TextReader, "signature", signature),
                pipeline.TextReader(plan, cache_bytes=100, batch_bytes=100) as reader,
            ):
                actual = list(
                    pipeline.verify_candidates(
                        plan, pairs, reader, stats, heaps, batch_size=size
                    )
                )
            self.assertEqual(actual, expected_edges)
            self.assertEqual(stats, expected_stats)
            self.assertEqual(
                sorted(
                    (entry[3] for entry in heaps["web2_en"]),
                    key=lambda item: item["sample_key"],
                ),
                sorted(expected_audit, key=lambda item: item["sample_key"]),
            )

    def test_verify_candidates_defers_prefilter_audit_row_group_reads(self):
        rows = [{"content": f"unique document {index} " * 10} for index in range(160)]
        path = self.root / "rgs.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
        plan = {
            "raw_root": str(self.root),
            "output": str(self.root),
            "ranks": [0],
            "files": [
                {
                    "category": "web2_en",
                    "output_file": path.name,
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                }
            ],
        }
        pairs = np.array([(index, 0) for index in range(1, 151)], dtype=pipeline.PAIR)
        signatures = {0: np.zeros(128, dtype=np.uint32)}
        for index in range(1, 151):
            signatures[index] = np.full(128, index, dtype=np.uint32)

        decoded_groups = []
        original = pq.ParquetFile.read_row_group

        def tracked(parquet, group, **kwargs):
            decoded_groups.append(group)
            return original(parquet, group, **kwargs)

        stats = Counter(candidates=len(pairs), verified=0)
        heaps = defaultdict(list)
        with (
            patch.object(pq.ParquetFile, "read_row_group", tracked),
            patch.object(
                pipeline.TextReader, "signature", lambda _self, doc: signatures[int(doc)]
            ),
            pipeline.TextReader(plan) as reader,
        ):
            edges = list(
                pipeline.verify_candidates(plan, pairs, reader, stats, heaps, batch_size=10)
            )
        self.assertEqual(edges, [])
        self.assertEqual(stats["minhash_prefilter"], 150)
        self.assertEqual(len(heaps["web2_en"]), 100)
        self.assertEqual(len(decoded_groups), 101)
        self.assertTrue(all(entry[3]["source_excerpt"] for entry in heaps["web2_en"]))
