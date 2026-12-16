"""sketch stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import shutil
import zlib
from collections import Counter, OrderedDict, defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datautil.common.minhash import MinHashEncoder
from datautil.pretrain.index import (
    content_features,
    extract,
    extract_single_text,
    is_single_text_column,
    near_group,
    normalize,
)
from datautil.pretrain.staged.jobs import ShardedBinWriter, begin_job, finish_job, job_path, read_array
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.prepare import columns_for, validate_source
from datautil.pretrain.staged.types import BUCKET, MASK32, PAIR, SIGNATURE, U64, _TRIU_CACHE

def signature_for(features, sketch):
    return sketch.compute(features).hashvalues.astype("<u4")


def signature_file(task):
    output, file_id = task
    plan = plan_at(output)
    item = plan["files"][file_id]
    temporary = begin_job(output, "signatures", file_id)
    try:
        stats = Counter(rows=0, skipped_short=0)
        category = item["category"]
        if near_group(category) is None:
            return finish_job(output, "signatures", file_id, temporary, dict(stats))
        accepted = read_array(job_path(output, "exact_keep", file_id) / "rows.u64", U64)
        parquet = pq.ParquetFile(validate_source(plan, file_id))
        columns = columns_for(parquet)
        single_text = is_single_text_column(columns)
        is_code = category.startswith("code")
        file_prefix = file_id << 32
        sketch = MinHashEncoder(
            num_perm=128, seed=42, hashfunc=zlib.crc32, scheme="legacy"
        )
        offset = 0
        with (temporary / "signatures.bin").open("wb") as stream:
            for group in range(parquet.num_row_groups):
                count = parquet.metadata.row_group(group).num_rows
                selected = accepted[
                    np.searchsorted(accepted, offset) : np.searchsorted(
                        accepted, offset + count
                    )
                ]
                if not len(selected):
                    offset += count
                    continue
                table = parquet.read_row_group(
                    group, columns=columns, use_threads=False
                )
                col0 = table.column(0) if single_text else None
                for start in range(0, len(selected), 512):
                    row_nums = selected[start : start + 512]
                    indices = pa.array((row_nums - offset).astype(np.int64))
                    records = np.empty(len(row_nums), dtype=SIGNATURE)
                    used = 0
                    if single_text:
                        values = col0.take(indices).to_pylist()
                        for row_num, raw_val in zip(row_nums.tolist(), values):
                            text = normalize(extract_single_text(raw_val), is_code)
                            features = content_features(text, category)
                            if len(features) < 20:
                                stats["skipped_short"] += 1
                                continue
                            records[used]["doc"] = file_prefix | row_num
                            records[used]["signature"] = signature_for(features, sketch)
                            used += 1
                    else:
                        rows = table.take(indices).to_pylist()
                        for row_num, row in zip(row_nums.tolist(), rows):
                            text = normalize(extract(row), is_code)
                            features = content_features(text, category)
                            if len(features) < 20:
                                stats["skipped_short"] += 1
                                continue
                            records[used]["doc"] = file_prefix | row_num
                            records[used]["signature"] = signature_for(features, sketch)
                            used += 1
                    if used:
                        records[:used].tofile(stream)
                        stats["rows"] += used
                del table, col0
                offset += count
        parquet.close()
        validate_source(plan, file_id)
        return finish_job(output, "signatures", file_id, temporary, dict(stats))
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def band_keys(signatures, band, domain):
    keys = np.full(
        len(signatures), np.uint64(14695981039346656037 ^ (domain << 16) ^ band)
    )
    with np.errstate(over="ignore"):
        for column in range(band * 8, (band + 1) * 8):
            keys ^= signatures[:, column].astype(np.uint64)
            keys *= np.uint64(1099511628211)
        keys ^= keys >> 33
        keys *= np.uint64(0xFF51AFD7ED558CCD)
        keys ^= keys >> 33
    return keys


def bucket_file(task):
    output, file_id = task
    plan = plan_at(output)
    temporary = begin_job(output, "buckets", file_id)
    try:
        source = job_path(output, "signatures", file_id) / "signatures.bin"
        stats = {"rows": 0, "bucket_records": 0}
        if not source.exists() or not source.stat().st_size:
            return finish_job(output, "buckets", file_id, temporary, stats)
        values = np.memmap(source, dtype=SIGNATURE, mode="r")
        try:
            domain = plan["domains"][near_group(plan["files"][file_id]["category"])]
            shards = plan["shards"]
            with ShardedBinWriter(temporary, shards, BUCKET) as writer:
                for start in range(0, len(values), 65536):
                    block = values[start : start + 65536]
                    sigs = block["signature"]
                    docs = block["doc"]
                    for band in range(16):
                        keys = band_keys(sigs, band, domain)
                        records = np.empty(len(block), dtype=BUCKET)
                        (
                            records["domain"],
                            records["band"],
                            records["key"],
                            records["doc"],
                        ) = (domain, band, keys, docs)
                        writer.write(records, keys % shards)
            stats.update(rows=len(values), bucket_records=len(values) * 16)
        finally:
            values._mmap.close()
        return finish_job(output, "buckets", file_id, temporary, stats)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def reduce_buckets(task):
    output, shard = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "buckets", file_id) / f"part-{shard:04d}.bin", BUCKET
        )
        for file_id in plan["selected"]
    ]
    records = np.concatenate(arrays)
    del arrays
    temporary = begin_job(output, "candidates", shard)
    try:
        stats = Counter(
            bucket_records=len(records),
            candidate_pairs=0,
            large_buckets=0,
            dense_buckets=0,
        )
        if not len(records):
            return finish_job(output, "candidates", shard, temporary, dict(stats))
        order = np.lexsort(
            (records["doc"], records["key"], records["band"], records["domain"])
        )
        records = records[order]
        same = (
            (records["domain"][1:] == records["domain"][:-1])
            & (records["band"][1:] == records["band"][:-1])
            & (records["key"][1:] == records["key"][:-1])
        )
        bounds = np.r_[0, np.flatnonzero(~same) + 1, len(records)]
        ranks = np.array(plan["ranks"], dtype=np.uint32)
        shards = plan["shards"]
        candidate_cap = plan["candidate_cap"]
        all_docs = records["doc"]

        keep_chunks = []
        lose_chunks = []
        buffered_pairs = 0

        with ShardedBinWriter(temporary, shards, PAIR) as writer:

            def flush_pairs():
                nonlocal buffered_pairs
                if not buffered_pairs:
                    return
                keep_arr = (
                    keep_chunks[0]
                    if len(keep_chunks) == 1
                    else np.concatenate(keep_chunks)
                )
                lose_arr = (
                    lose_chunks[0]
                    if len(lose_chunks) == 1
                    else np.concatenate(lose_chunks)
                )
                pairs = np.empty(len(lose_arr), dtype=PAIR)
                pairs["keep"], pairs["lose"] = keep_arr, lose_arr
                # Split large source files across workers, keeping nearby rows together.
                parts = (
                    (lose_arr & MASK32) // 1024 + (lose_arr >> 32) * 0x9E37
                ) % shards
                writer.write(pairs, parts)
                stats["candidate_pairs"] += len(pairs)
                keep_chunks.clear()
                lose_chunks.clear()
                buffered_pairs = 0

            def emit(keep, lose):
                nonlocal buffered_pairs
                keep_chunks.append(keep)
                lose_chunks.append(lose)
                buffered_pairs += len(lose)
                if buffered_pairs >= 65536:
                    flush_pairs()

            lengths = bounds[1:] - bounds[:-1]
            # Vectorized fast path for all size-2 buckets (avoids Python loop & np.unique).
            size2_idx = np.flatnonzero(lengths == 2)
            if len(size2_idx):
                starts2 = bounds[size2_idx]
                d0 = all_docs[starts2]
                d1 = all_docs[starts2 + 1]
                distinct = d0 != d1
                if np.any(distinct):
                    d0 = d0[distinct]
                    d1 = d1[distinct]
                    r0 = ranks[d0 >> 32]
                    r1 = ranks[d1 >> 32]
                    swap = (r1 < r0) | ((r1 == r0) & (d1 < d0))
                    emit(np.where(swap, d1, d0), np.where(swap, d0, d1))

            multi_idx = np.flatnonzero(lengths > 2)
            for idx in multi_idx.tolist():
                start = int(bounds[idx])
                end = int(bounds[idx + 1])
                docs = np.unique(all_docs[start:end])
                size = len(docs)
                if size < 2:
                    continue
                docs = docs[np.lexsort((docs, ranks[docs >> 32]))]
                if size <= 32:
                    a, b = _TRIU_CACHE[size]
                    emit(docs[a], docs[b])
                else:
                    # Large buckets use several ranked anchors; unmatched members remain.
                    # This bounds quadratic work and never authorizes deletion by itself.
                    stats["large_buckets"] += 1
                    stats["dense_buckets"] += size > candidate_cap
                    for anchor in range(min(8, size - 1)):
                        for block in range(anchor + 1, size, 262144):
                            lose = docs[block : block + 262144]
                            emit(np.full(len(lose), docs[anchor], dtype=U64), lose)
            flush_pairs()
        return finish_job(output, "candidates", shard, temporary, dict(stats))
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

