"""Bounded verification text batches and exact uint64 signature lookup."""

from collections import Counter, defaultdict
import json
import shutil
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

    def test_extracted_verify_matches_direct_parquet_byte_for_byte(self):
        prose_en = " ".join(
            f"section{i} explains architecture{i} and detail{i} clearly."
            for i in range(45)
        )
        prose_zh = "".join(
            f"这是第{i}段关于系统架构设计与性能优化的详细中文说明内容。"
            for i in range(25)
        )
        code_base = "\n".join(f"item_{i} = value_{i} + {i}" for i in range(60))
        math_base = prose_en + " Compute $x + y = 10$."

        en_rows = [
            {"content": prose_en},
            {"content": prose_en + " minor extra"},
            {"content": ""},
            {"content": "too short"},
            {"content": prose_en[:200]},
            {"content": " ".join(f"different{i} topic{i} payload{i} item{i}" for i in range(45))},
        ]
        # Add 125 extra rows to trigger >100 prefilter + length audit evictions across 2 shards
        for idx in range(125):
            if idx % 3 == 0:
                en_rows.append({"content": prose_en[: 120 + (idx % 40)]})
            else:
                en_rows.append({"content": prose_en + f" suffix variant {idx}"})

        zh_rows = [
            {"content": prose_zh},
            {"content": prose_zh + "补充说明"},
            {"content": "".join(f"完全不同的第{i}段测试数据内容示例说明文字。" for i in range(25))},
        ]
        code_rows = [
            {"content": code_base + "\n# first comment\n"},
            {"content": code_base + "\n# second comment\n"},
            {"content": code_base + "\nanswer = 99\n"},
        ]
        math_rows = [
            {"content": math_base + " Final answer: 42."},
            {"content": math_base + " Final answer: 42. Checked."},
            {"content": math_base + " Final answer: 43."},
        ]

        datasets = [
            ("web2_en", "en.parquet", en_rows),
            ("web2_zh", "zh.parquet", zh_rows),
            ("code2_py", "code.parquet", code_rows),
            ("math2", "math.parquet", math_rows),
        ]
        raw_root = self.root / "raw"
        raw_root.mkdir()
        file_entries = []
        for cat, name, rows in datasets:
            path = raw_root / name
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
            pf = pq.ParquetFile(path)
            rg_count = pf.num_row_groups
            pf.close()
            file_entries.append(
                {
                    "category": cat,
                    "output_file": name,
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                    "rows": len(rows),
                    "row_groups": rg_count,
                }
            )

        def build_stage_root(name):
            out = self.root / name
            out.mkdir()
            plan = {
                "schema": "4",
                "pipeline_code_sha256": pipeline.code_identity(),
                "raw_root": str(raw_root),
                "shards": 2,
                "ranks": [0, 1, 2, 3],
                "selected": [0, 1, 2, 3],
                "files": file_entries,
            }
            pipeline.atomic_json(out / "plan.json", plan)
            # Write signatures: make prefilter fail on odd rows >= 6 in web2_en, pass on others.
            for fid, (_, _, rows) in enumerate(datasets):
                sigs = np.zeros(len(rows), dtype=pipeline.SIGNATURE)
                for row in range(len(rows)):
                    sigs[row]["doc"] = (fid << 32) | row
                    if fid == 0 and row >= 6 and row % 2 == 1:
                        sigs[row]["signature"] = row
                    else:
                        sigs[row]["signature"] = 7
                sig_dir = pipeline.job_path(out, "signatures", fid)
                sig_dir.mkdir(parents=True)
                sigs.tofile(sig_dir / "signatures.bin")
            # Build candidate pairs across 2 verify shards.
            shard_pairs = [[], []]
            for row in range(1, len(en_rows)):
                shard_pairs[row % 2].append(((0 << 32) | row, (0 << 32) | 0))
            for fid, (_, _, rows) in enumerate(datasets[1:], start=1):
                for row in range(1, len(rows)):
                    shard_pairs[row % 2].append(((fid << 32) | row, (fid << 32) | 0))
            for bucket in range(2):
                cand_dir = pipeline.job_path(out, "candidates", bucket)
                cand_dir.mkdir(parents=True)
                for target_shard in range(2):
                    subset = shard_pairs[target_shard] if bucket == 0 else []
                    arr = np.array(subset, dtype=pipeline.PAIR)
                    arr.tofile(cand_dir / f"part-{target_shard:04d}.bin")
            return out

        pipeline.plan_at.cache_clear()
        direct_out = build_stage_root("direct")
        extracted_out = build_stage_root("extracted")

        direct_stats = [pipeline.verify_shard((str(direct_out), s)) for s in range(2)]

        for s in range(2):
            pipeline.verify_plan_shard((str(extracted_out), s))

        extract_reads = []
        original_rg = pq.ParquetFile.read_row_group
        current_fid = [-1]

        def track_extract(parquet, group, **kwargs):
            extract_reads.append((current_fid[0], group))
            return original_rg(parquet, group, **kwargs)

        with patch.object(pq.ParquetFile, "read_row_group", track_extract):
            for fid in range(4):
                current_fid[0] = fid
                pipeline.extract_verify_file((str(extracted_out), fid))
        # Every (file_id, row_group) decoded at most once during single-pass extraction.
        self.assertEqual(len(extract_reads), len(set(extract_reads)))

        verify_reads = []

        def track_verify(parquet, group, **kwargs):
            verify_reads.append(group)
            return original_rg(parquet, group, **kwargs)

        with patch.object(pq.ParquetFile, "read_row_group", track_verify):
            extracted_stats = [
                pipeline.verify_shard((str(extracted_out), s)) for s in range(2)
            ]
        # Zero Parquet reads during verify_shard when extracted texts exist.
        self.assertEqual(verify_reads, [])

        for s in range(2):
            self.assertEqual(extracted_stats[s], direct_stats[s])
            d_edges = sorted((direct_out / "verify" / f"{s:04d}" / "edges").glob("*.bin"))
            e_edges = sorted((extracted_out / "verify" / f"{s:04d}" / "edges").glob("*.bin"))
            self.assertEqual([p.name for p in e_edges], [p.name for p in d_edges])
            for dp, ep in zip(d_edges, e_edges):
                self.assertEqual(ep.read_bytes(), dp.read_bytes())
            d_samples = json.loads(
                (direct_out / "verify" / f"{s:04d}" / "samples.json").read_text()
            )
            e_samples = json.loads(
                (extracted_out / "verify" / f"{s:04d}" / "samples.json").read_text()
            )
            self.assertEqual(set(e_samples), set(d_samples))
            for cat in d_samples:
                self.assertEqual(
                    sorted(e_samples[cat], key=lambda item: item["sample_key"]),
                    sorted(d_samples[cat], key=lambda item: item["sample_key"]),
                )

    def test_extracted_reader_cache_eviction_spill_and_cleanup(self):
        rows = [{"content": ""}] + [
            {"content": f"中文测试文档 {index} " + "x" * 100} for index in range(1, 8)
        ]
        path = self.root / "extract_src.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
        out = self.root / "extract_out"
        out.mkdir()
        plan = {
            "schema": "4",
            "pipeline_code_sha256": pipeline.code_identity(),
            "raw_root": str(self.root),
            "output": str(out),
            "shards": 1,
            "ranks": [0],
            "selected": [0],
            "files": [
                {
                    "category": "web2_zh",
                    "output_file": path.name,
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                    "rows": len(rows),
                    "row_groups": 3,
                }
            ],
        }
        pipeline.plan_at.cache_clear()
        pipeline.atomic_json(out / "plan.json", plan)
        plan_dir = pipeline.job_path(out, "verify_plan", 0)
        plan_dir.mkdir(parents=True)
        needed = np.arange(len(rows), dtype=pipeline.U64)
        pipeline.write_array(plan_dir / "needed_docs.bin", needed)
        pipeline.write_array(
            plan_dir / "needed_offsets.bin", np.array([0, len(rows)], dtype=pipeline.U64)
        )
        pipeline.extract_verify_file((str(out), 0))

        with pipeline.ExtractedTextReader(plan, cache_bytes=100, batch_bytes=1) as reader:
            lengths = reader.char_lengths_array(needed)
            self.assertEqual(lengths.tolist(), [len(r["content"]) for r in rows])
            with self.assertRaisesRegex(RuntimeError, "no extracted text"):
                reader.char_lengths_array(np.array([99], dtype=pipeline.U64))
            with self.assertRaisesRegex(ValueError, "stop"):
                with reader.text_batch(range(len(rows))) as batch:
                    spill = batch.spill
                    self.assertIsNotNone(spill)
                    self.assertLessEqual(batch.memory_bytes, 1)
                    self.assertLessEqual(reader.document_bytes, 100)
                    for doc in range(len(rows)):
                        self.assertEqual(batch.text(doc), rows[doc]["content"])
                    raise ValueError("stop")
            self.assertTrue(spill.closed)
            self.assertEqual(reader.text(0), "")
            self.assertEqual(reader.text(3), rows[3]["content"])
        # Verify mmaps and streams are closed cleanly (Windows-safe unlink).
        shutil.rmtree(out / "verify_extract")
