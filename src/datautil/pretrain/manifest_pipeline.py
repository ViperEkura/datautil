"""Parallel, resumable exact and content-verified near deduplication."""

import argparse
import hashlib
import heapq
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datautil.common.minhash import MinHashEncoder
from datautil.pretrain.manifest_index import (
    CTRL,
    FALLBACK_FIELDS,
    SCHEMA_VERSION,
    TEXT_FIELDS,
    _verify_features,
    atomic_json,
    content_features,
    extract,
    extract_single_text,
    is_single_text_column,
    math_key,
    near_group,
    normalize,
    ordered_files,
    processing_order,
    uncached_code_tokens,
    verify_pair,
)

EXACT = np.dtype([("h0", "<u8"), ("h1", "<u8"), ("doc", "<u8")])
SIGNATURE = np.dtype([("doc", "<u8"), ("signature", "<u4", (128,))])
BUCKET = np.dtype([("domain", "<u2"), ("band", "<u2"), ("key", "<u8"), ("doc", "<u8")])
PAIR = np.dtype([("lose", "<u8"), ("keep", "<u8")])
PASSING = np.dtype([("lose", "<u8"), ("keep", "<u8"), ("agreement", "<f4")])
EXTRACT_INDEX = np.dtype(
    [
        ("row", "<u4"),
        ("offset", "<u8"),
        ("comp_len", "<u4"),
        ("raw_len", "<u4"),
        ("char_len", "<u4"),
    ]
)
EDGE = np.dtype([("lose", "<u8"), ("keep", "<u8"), ("score", "<f4")])
U64 = np.dtype("<u8")
MASK32 = (1 << 32) - 1
STAGES = (
    "prepare",
    "exact",
    "exact_keep",
    "signatures",
    "buckets",
    "candidates",
    "verify_plan",
    "verify_extract",
    "verify",
)
_TRIU_CACHE = {size: np.triu_indices(size, k=1) for size in range(2, 33)}
_AUDIT_PERSON = b"dedup-audit-v4"
_VERIFY_CACHE_MAX_ITEMS = 2048


@lru_cache(maxsize=4)
def plan_at(output):
    plan = json.loads((Path(output) / "plan.json").read_text(encoding="utf-8"))
    if plan["pipeline_code_sha256"] != code_identity():
        raise RuntimeError(
            "Dedup code changed after this output was created; use a fresh output"
        )
    return plan


def code_identity():
    from datautil.common import minhash
    from datautil.pretrain import manifest_index

    return hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(manifest_index.__file__).read_bytes()
        + Path(minhash.__file__).read_bytes()
    ).hexdigest()


def job_path(output, stage, job):
    return Path(output) / stage / f"{job:04d}"


def completed(output, stage, job):
    path = job_path(output, stage, job)
    marker = path / "complete.json"
    if not marker.exists():
        return False
    metadata = json.loads(marker.read_text())
    for name, size in metadata["outputs"].items():
        child = path / name
        if not child.is_file() or child.stat().st_size != size:
            raise RuntimeError(f"Incomplete committed stage output: {child}")
    return True


def begin_job(output, stage, job):
    parent = Path(output) / stage
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".tmp-{job:04d}-", dir=parent))


def finish_job(output, stage, job, temporary, stats):
    outputs = {}
    for path in temporary.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
            outputs[str(path.relative_to(temporary))] = path.stat().st_size
    atomic_json(temporary / "complete.json", {"outputs": outputs, "stats": stats})
    target = job_path(output, stage, job)
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite committed stage output: {target}")
    temporary.replace(target)
    return stats


def read_array(path, dtype):
    if not path.exists():
        return np.empty(0, dtype=dtype)
    if path.stat().st_size % dtype.itemsize:
        raise RuntimeError(f"Truncated binary stage output: {path}")
    return np.fromfile(path, dtype=dtype)


def write_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        values.tofile(stream)


def append_parts(path, values, parts):
    if not len(values):
        return
    order = np.argsort(parts, kind="stable")
    parts, values = parts[order], values[order]
    boundaries = np.r_[0, np.flatnonzero(parts[1:] != parts[:-1]) + 1, len(parts)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        with (path / f"part-{int(parts[start]):04d}.bin").open("ab") as stream:
            values[start:end].tofile(stream)


class ShardedBinWriter:
    """Buffer partitioned numpy records per shard to avoid per-batch open/close churn."""

    def __init__(self, directory, shards, dtype, flush_bytes=262144):
        self.directory = Path(directory)
        self.shards = shards
        self.itemsize = np.dtype(dtype).itemsize
        self.flush_items = max(1, flush_bytes // self.itemsize)
        self._buffers = [[] for _ in range(shards)]
        self._counts = [0] * shards

    def write(self, values, parts):
        if not len(values):
            return
        order = np.argsort(parts, kind="stable")
        sorted_parts = parts[order]
        sorted_values = values[order]
        change = np.flatnonzero(sorted_parts[1:] != sorted_parts[:-1]) + 1
        starts = np.empty(len(change) + 1, dtype=np.intp)
        ends = np.empty(len(change) + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = change
        ends[:-1] = change
        ends[-1] = len(sorted_parts)
        buffers = self._buffers
        counts = self._counts
        flush_items = self.flush_items
        for start, end in zip(starts.tolist(), ends.tolist()):
            part = int(sorted_parts[start])
            chunk = sorted_values[start:end]
            buffers[part].append(chunk)
            counts[part] += len(chunk)
            if counts[part] >= flush_items:
                self._flush_part(part)

    def _flush_part(self, part):
        chunks = self._buffers[part]
        if not chunks:
            return
        with (self.directory / f"part-{part:04d}.bin").open("ab") as stream:
            for chunk in chunks:
                chunk.tofile(stream)
        chunks.clear()
        self._counts[part] = 0

    def close(self):
        for part in range(self.shards):
            if self._buffers[part]:
                self._flush_part(part)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def columns_for(parquet):
    columns = [
        name
        for name in parquet.schema_arrow.names
        if name in TEXT_FIELDS or name in FALLBACK_FIELDS or name == "messages"
    ]
    if not columns:
        raise RuntimeError("Parquet has no recognized training text fields")
    return columns


def validate_source(plan, file_id):
    item = plan["files"][file_id]
    source = Path(plan["raw_root"]) / item["output_file"]
    metadata = source.stat()
    if metadata.st_size != item["bytes"] or metadata.st_mtime_ns != item["mtime_ns"]:
        raise RuntimeError(f"Input changed during deduplication: {source}")
    return source


def prepare_file(task):
    output, file_id = task
    plan = plan_at(output)
    item = plan["files"][file_id]
    parquet = pq.ParquetFile(validate_source(plan, file_id))
    columns = columns_for(parquet)
    single_text = is_single_text_column(columns)
    temporary = begin_job(output, "prepare", file_id)
    try:
        stats = Counter(rows=0, valid=0, filtered=0)
        is_code = item["category"].startswith("code")
        min_len = 30 if is_code else 50
        file_prefix = file_id << 32
        shards = plan["shards"]
        ctrl_search = CTRL.search
        unpack_u64x2 = struct.Struct("<QQ").unpack
        blake2b = hashlib.blake2b
        with ShardedBinWriter(temporary, shards, EXACT) as writer:
            for batch in parquet.iter_batches(
                batch_size=2048, columns=columns, use_threads=False
            ):
                records = []
                append_rec = records.append
                row_num = stats["rows"]
                filtered = 0
                if single_text:
                    raw_items = batch.column(0).to_pylist()
                    for raw_val in raw_items:
                        text = normalize(extract_single_text(raw_val), is_code)
                        if len(text) < min_len or ctrl_search(text) or "\ufffd" in text:
                            filtered += 1
                        else:
                            h0, h1 = unpack_u64x2(
                                blake2b(text.encode(), digest_size=16).digest()
                            )
                            append_rec((h0, h1, file_prefix | row_num))
                        row_num += 1
                else:
                    for row in batch.to_pylist():
                        text = normalize(extract(row), is_code)
                        if len(text) < min_len or ctrl_search(text) or "\ufffd" in text:
                            filtered += 1
                        else:
                            h0, h1 = unpack_u64x2(
                                blake2b(text.encode(), digest_size=16).digest()
                            )
                            append_rec((h0, h1, file_prefix | row_num))
                        row_num += 1
                stats["rows"] = row_num
                stats["filtered"] += filtered
                if records:
                    values = np.array(records, dtype=EXACT)
                    stats["valid"] += len(values)
                    writer.write(values, values["h0"] % shards)
        parquet.close()
        if stats["rows"] != item["rows"]:
            raise RuntimeError(f"Parquet row count changed: file {file_id}")
        validate_source(plan, file_id)
        return finish_job(output, "prepare", file_id, temporary, dict(stats))
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def reduce_exact(task):
    output, shard = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "prepare", file_id) / f"part-{shard:04d}.bin", EXACT
        )
        for file_id in plan["selected"]
    ]
    records = np.concatenate(arrays) if arrays else np.empty(0, dtype=EXACT)
    del arrays
    temporary = begin_job(output, "exact", shard)
    try:
        stats = {"rows": len(records), "kept": 0, "exact": 0}
        if len(records):
            ranks = np.array(plan["ranks"], dtype=np.uint32)
            order = np.lexsort(
                (
                    records["doc"],
                    ranks[records["doc"] >> 32],
                    records["h1"],
                    records["h0"],
                )
            )
            records = records[order]
            first = np.r_[
                True,
                (records["h0"][1:] != records["h0"][:-1])
                | (records["h1"][1:] != records["h1"][:-1]),
            ]
            starts = np.maximum.accumulate(np.where(first, np.arange(len(records)), 0))
            duplicates = np.empty(int((~first).sum()), dtype=PAIR)
            duplicates["lose"] = records["doc"][~first]
            duplicates["keep"] = records["doc"][starts[~first]]
            write_array(temporary / "duplicates.bin", duplicates)
            docs = np.sort(records["doc"][first])
            ids = docs >> 32
            boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(docs)]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                write_array(
                    temporary / "keep" / f"{int(ids[start]):04d}.u64",
                    (docs[start:end] & MASK32).astype(U64),
                )
            stats.update(kept=len(docs), exact=len(duplicates))
        return finish_job(output, "exact", shard, temporary, stats)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def gather_exact_keep(task):
    output, file_id = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "exact", shard) / "keep" / f"{file_id:04d}.u64", U64
        )
        for shard in range(plan["shards"])
    ]
    rows = np.sort(np.concatenate(arrays))
    if len(rows) and (
        rows[-1] >= plan["files"][file_id]["rows"] or np.any(rows[1:] == rows[:-1])
    ):
        raise RuntimeError(f"Invalid exact keep rows for file {file_id}")
    temporary = begin_job(output, "exact_keep", file_id)
    try:
        write_array(temporary / "rows.u64", rows)
        return finish_job(output, "exact_keep", file_id, temporary, {"kept": len(rows)})
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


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


class _TextBatch:
    """Keep a bounded text working set, spilling oversized batches to disk."""

    def __init__(self, memory_bytes):
        self.limit = memory_bytes
        self.memory_bytes = 0
        self.values = {}
        self.spill = None

    def add(self, doc, text):
        size = sys.getsizeof(text)
        if self.memory_bytes + size <= self.limit:
            self.values[doc] = text
            self.memory_bytes += size
        else:
            if self.spill is None:
                self.spill = tempfile.TemporaryFile(mode="w+b")
            encoded = text.encode("utf-8")
            offset = self.spill.seek(0, os.SEEK_END)
            self.spill.write(encoded)
            self.values[doc] = (offset, len(encoded))

    def text(self, doc):
        value = self.values[int(doc)]
        if isinstance(value, str):
            return value
        offset, length = value
        self.spill.seek(offset)
        return self.spill.read(length).decode("utf-8")

    def close(self):
        if self.spill is not None:
            self.spill.close()
        self.values.clear()


class TextReader:
    def __init__(self, plan, cache_bytes=64 * 1024**2, batch_bytes=64 * 1024**2):
        if cache_bytes < 0 or batch_bytes < 0:
            raise ValueError("Text memory budgets must be nonnegative")
        self.plan = plan
        self.parquets = {}
        self.documents = OrderedDict()
        self.document_bytes = 0
        self.cache_bytes = cache_bytes
        self.batch_bytes = batch_bytes
        self.signatures = {}

    def _signature_map(self, file_id):
        values = self.signatures.get(file_id)
        if values is None:
            path = (
                job_path(self.plan["output"], "signatures", file_id) / "signatures.bin"
            )
            values = np.memmap(path, dtype=SIGNATURE, mode="r")
            self.signatures[file_id] = values
        return values

    def signature(self, doc):
        doc = int(doc)
        file_id = doc >> 32
        values = self._signature_map(file_id)
        position = int(np.searchsorted(values["doc"], np.uint64(doc)))
        if position >= len(values) or int(values[position]["doc"]) != doc:
            raise RuntimeError(f"Candidate has no committed signature: {doc}")
        return values[position]["signature"]

    def signatures_array(self, docs):
        """Vectorized signature lookup for a uint64 array of doc IDs."""
        docs_u64 = np.asarray(docs, dtype=np.uint64)
        out = np.empty((len(docs_u64), 128), dtype=np.uint32)
        if not len(docs_u64):
            return out
        file_ids = docs_u64 >> np.uint64(32)
        order = np.argsort(file_ids, kind="stable")
        sorted_fids = file_ids[order]
        boundaries = np.r_[
            0, np.flatnonzero(sorted_fids[1:] != sorted_fids[:-1]) + 1, len(docs_u64)
        ]
        for start, end in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
            file_id = int(sorted_fids[start])
            idx = order[start:end]
            target = docs_u64[idx]
            values = self._signature_map(file_id)
            positions = np.searchsorted(values["doc"], target)
            if np.any(positions >= len(values)) or np.any(
                values["doc"][positions] != target
            ):
                bad = int(
                    target[
                        np.flatnonzero(
                            (positions >= len(values))
                            | (values["doc"][np.minimum(positions, len(values) - 1)] != target)
                        )[0]
                    ]
                )
                raise RuntimeError(f"Candidate has no committed signature: {bad}")
            out[idx] = values["signature"][positions]
        return out

    def _location(self, doc):
        file_id, row = doc >> 32, doc & MASK32
        if file_id not in self.parquets:
            parquet = pq.ParquetFile(validate_source(self.plan, file_id))
            offsets = np.r_[
                0,
                np.cumsum(
                    [
                        parquet.metadata.row_group(i).num_rows
                        for i in range(parquet.num_row_groups)
                    ]
                ),
            ]
            columns = columns_for(parquet)
            self.parquets[file_id] = (
                parquet,
                offsets,
                columns,
                is_single_text_column(columns),
            )
        parquet, offsets, _, _ = self.parquets[file_id]
        if row >= offsets[-1]:
            raise RuntimeError(f"Candidate row outside input: {doc}")
        group = int(np.searchsorted(offsets, row, side="right") - 1)
        return file_id, group, row - int(offsets[group])

    def _remember(self, doc, text):
        size = sys.getsizeof(text)
        if size > self.cache_bytes:
            return
        self.documents[doc] = text
        self.document_bytes += size
        while self.documents and (
            len(self.documents) > 8192 or self.document_bytes > self.cache_bytes
        ):
            _, old_text = self.documents.popitem(last=False)
            self.document_bytes -= sys.getsizeof(old_text)

    @contextmanager
    def text_batch(self, docs):
        batch = _TextBatch(self.batch_bytes)
        try:
            groups = defaultdict(list)
            for doc in sorted({int(value) for value in docs}):
                if doc in self.documents:
                    self.documents.move_to_end(doc)
                    batch.add(doc, self.documents[doc])
                else:
                    file_id, group, row = self._location(doc)
                    groups[file_id, group].append((doc, row))
            for (file_id, group), entries in sorted(groups.items()):
                parquet, _, columns, single_text = self.parquets[file_id]
                table = parquet.read_row_group(
                    group, columns=columns, use_threads=False
                )
                is_code = self.plan["files"][file_id]["category"].startswith("code")
                col0 = table.column(0) if single_text else None
                for start in range(0, len(entries), 64):
                    selected = entries[start : start + 64]
                    indices = pa.array([row for _, row in selected], type=pa.int64())
                    if single_text:
                        raw_values = col0.take(indices).to_pylist()
                        for (doc, _), raw_val in zip(selected, raw_values):
                            text = normalize(extract_single_text(raw_val), is_code)
                            batch.add(doc, text)
                            self._remember(doc, text)
                    else:
                        raw = table.take(indices).to_pylist()
                        for (doc, _), record in zip(selected, raw):
                            text = normalize(extract(record), is_code)
                            batch.add(doc, text)
                            self._remember(doc, text)
                del table, col0
            yield batch
        finally:
            batch.close()

    def text(self, doc):
        with self.text_batch([doc]) as batch:
            return batch.text(doc)

    def close(self):
        for parquet, _, _, _ in self.parquets.values():
            parquet.close()
        for values in self.signatures.values():
            values._mmap.close()
        self.parquets.clear()
        self.signatures.clear()
        self.documents.clear()
        self.document_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


_ORIG_SIGNATURE = TextReader.signature
_HAS_PREAD = hasattr(os, "pread")


class ExtractedTextReader:
    """Bounded random-access reader over single-pass zstd-compressed extracted texts."""

    def __init__(
        self,
        plan,
        cache_bytes=64 * 1024**2,
        batch_bytes=64 * 1024**2,
        max_items=65536,
    ):
        if cache_bytes < 0 or batch_bytes < 0:
            raise ValueError("Text memory budgets must be nonnegative")
        self.plan = plan
        self.indices = {}
        self.streams = {}
        self.documents = OrderedDict()
        self.document_bytes = 0
        self.cache_bytes = cache_bytes
        self.batch_bytes = batch_bytes
        self.max_items = max_items

    def _index_map(self, file_id):
        values = self.indices.get(file_id)
        if values is None:
            path = (
                job_path(self.plan["output"], "verify_extract", file_id) / "index.bin"
            )
            size = path.stat().st_size
            if size == 0:
                values = np.empty(0, dtype=EXTRACT_INDEX)
            else:
                if size % EXTRACT_INDEX.itemsize:
                    raise RuntimeError(f"Truncated binary stage output: {path}")
                values = np.memmap(path, dtype=EXTRACT_INDEX, mode="r")
            self.indices[file_id] = values
        return values

    def _docs_stream(self, file_id):
        entry = self.streams.get(file_id)
        if entry is None:
            path = (
                job_path(self.plan["output"], "verify_extract", file_id) / "docs.bin"
            )
            stream = path.open("rb")
            entry = (stream, stream.fileno())
            self.streams[file_id] = entry
        return entry

    def _lookup_rows(self, file_id, rows_u32):
        values = self._index_map(file_id)
        positions = np.searchsorted(values["row"], rows_u32)
        if np.any(positions >= len(values)) or np.any(
            values["row"][positions] != rows_u32
        ):
            bad_pos = int(
                np.flatnonzero(
                    (positions >= len(values))
                    | (
                        values["row"][np.minimum(positions, max(0, len(values) - 1))]
                        != rows_u32
                    )
                )[0]
            )
            bad_doc = (int(file_id) << 32) | int(rows_u32[bad_pos])
            raise RuntimeError(f"Candidate has no extracted text: {bad_doc}")
        return values, positions

    def char_lengths_array(self, docs):
        """Vectorized lookup of normalized character lengths for uint64 doc IDs."""
        docs_u64 = np.asarray(docs, dtype=np.uint64)
        out = np.empty(len(docs_u64), dtype=np.uint32)
        if not len(docs_u64):
            return out
        file_ids = docs_u64 >> np.uint64(32)
        order = np.argsort(file_ids, kind="stable")
        sorted_fids = file_ids[order]
        boundaries = np.r_[
            0, np.flatnonzero(sorted_fids[1:] != sorted_fids[:-1]) + 1, len(docs_u64)
        ]
        for start, end in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
            file_id = int(sorted_fids[start])
            idx = order[start:end]
            rows = (docs_u64[idx] & np.uint64(MASK32)).astype(np.uint32)
            values, positions = self._lookup_rows(file_id, rows)
            out[idx] = values["char_len"][positions]
        return out

    def _remember(self, doc, text):
        size = sys.getsizeof(text)
        if size > self.cache_bytes:
            return
        self.documents[doc] = text
        self.document_bytes += size
        while self.documents and (
            len(self.documents) > self.max_items
            or self.document_bytes > self.cache_bytes
        ):
            _, old_text = self.documents.popitem(last=False)
            self.document_bytes -= sys.getsizeof(old_text)

    @contextmanager
    def text_batch(self, docs):
        batch = _TextBatch(self.batch_bytes)
        try:
            by_file = defaultdict(list)
            for doc in sorted({int(value) for value in docs}):
                if doc in self.documents:
                    self.documents.move_to_end(doc)
                    batch.add(doc, self.documents[doc])
                else:
                    by_file[doc >> 32].append((doc, doc & MASK32))
            for file_id, entries in sorted(by_file.items()):
                rows = np.fromiter(
                    (row for _, row in entries), dtype=np.uint32, count=len(entries)
                )
                values, positions = self._lookup_rows(file_id, rows)
                offsets = values["offset"][positions].tolist()
                comp_lens = values["comp_len"][positions].tolist()
                raw_lens = values["raw_len"][positions].tolist()
                stream, fd = self._docs_stream(file_id)
                for (doc, _), offset, comp_len, raw_len in zip(
                    entries, offsets, comp_lens, raw_lens
                ):
                    if raw_len == 0:
                        text = ""
                    else:
                        if _HAS_PREAD:
                            blob = os.pread(fd, comp_len, offset)
                        else:
                            stream.seek(offset)
                            blob = stream.read(comp_len)
                        if len(blob) != comp_len:
                            raise RuntimeError(
                                f"Truncated extracted text payload for candidate: {doc}"
                            )
                        text = (
                            pa.decompress(
                                blob, decompressed_size=raw_len, codec="zstd"
                            )
                            .to_pybytes()
                            .decode("utf-8")
                        )
                    batch.add(doc, text)
                    self._remember(doc, text)
            yield batch
        finally:
            batch.close()

    def text(self, doc):
        with self.text_batch([doc]) as batch:
            return batch.text(doc)

    def close(self):
        for stream, _ in self.streams.values():
            stream.close()
        for values in self.indices.values():
            if isinstance(values, np.memmap):
                values._mmap.close()
        self.streams.clear()
        self.indices.clear()
        self.documents.clear()
        self.document_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _sample_key(lose, keep):
    return int.from_bytes(
        hashlib.blake2b(
            struct.pack("<QQ", lose, keep),
            digest_size=8,
            person=_AUDIT_PERSON,
        ).digest(),
        "little",
    )


def sample_add(heaps, category, record, *, key=None):
    if key is None:
        key = _sample_key(record["lose"], record["keep"])
    record["sample_key"] = key
    entry = (-key, record["lose"], record["keep"], record)
    heap = heaps[category]
    if len(heap) < 100:
        heapq.heappush(heap, entry)
    elif entry[:3] > heap[0][:3]:
        heapq.heapreplace(heap, entry)


def _lru_put(cache, key, value, limit=_VERIFY_CACHE_MAX_ITEMS):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def verify_candidates(plan, pairs, reader, stats, heaps, batch_size=512):
    """Fetch each needed row group once per bounded batch; preserve pair order.

    Pairs rejected by MinHash agreement do not trigger row-group reads during
    the main loop; only the <=100 surviving audit samples per category have
    their excerpts populated in a single deferred batch at the end.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not len(pairs):
        return

    ranks = plan["ranks"]
    files = plan["files"]
    use_vec_sig = (
        type(reader).signature is _ORIG_SIGNATURE
        and "signature" not in reader.__dict__
    )

    # Bounded doc-ID-keyed caches avoid hashing huge strings and re-lexing anchors.
    feature_cache = OrderedDict()
    code_cache = OrderedDict()
    math_cache = OrderedDict()

    def get_features(doc, text, category):
        key = (doc, category)
        cached = feature_cache.get(key)
        if cached is not None:
            feature_cache.move_to_end(key)
            return cached
        feats = _verify_features(text, category)
        _lru_put(feature_cache, key, feats)
        return feats

    def get_code_tokens(doc, text, category):
        key = (doc, category)
        if key in code_cache:
            code_cache.move_to_end(key)
            return code_cache[key]
        tokens = uncached_code_tokens(text, category)
        _lru_put(code_cache, key, tokens, limit=512)
        return tokens

    def get_math_key(doc, text):
        cached = math_cache.get(doc)
        if cached is not None:
            math_cache.move_to_end(doc)
            return cached
        mk = math_key(text)
        _lru_put(math_cache, doc, mk, limit=1024)
        return mk

    def process_passing(passing, extra_audit_records=None):
        if not passing and not extra_audit_records:
            return
        needed = set()
        keep_counts = Counter()
        for lose, keep, _, _, _ in passing:
            needed.add(lose)
            needed.add(keep)
            keep_counts[keep] += 1
        if extra_audit_records:
            for record in extra_audit_records:
                needed.add(record["lose"])
                needed.add(record["keep"])
        with reader.text_batch(needed) as texts:
            if extra_audit_records:
                for record in extra_audit_records:
                    record["source_excerpt"] = texts.text(record["lose"])[:400]
                    record["kept_excerpt"] = texts.text(record["keep"])[:400]
            for lose, keep, category, agreement, skey in passing:
                left, right = texts.text(lose), texts.text(keep)
                if not left or not right:
                    matched, score, reason = False, 0.0, "empty"
                else:
                    minimum_ratio = 0.8 if category.startswith("web") else 0.9
                    ll, lr = len(left), len(right)
                    if (
                        (ll if ll < lr else lr) / (lr if ll < lr else ll)
                    ) < minimum_ratio:
                        matched, score, reason = False, 0.0, "length"
                    else:
                        lf = get_features(lose, left, category)
                        rf = get_features(keep, right, category)
                        extra = {}
                        if category.startswith("code") and (
                            keep_counts[keep] >= 2 or (keep, category) in code_cache
                        ):
                            extra["right_code_tokens"] = (
                                lambda k=keep, r=right, c=category: get_code_tokens(
                                    k, r, c
                                )
                            )
                        elif category.startswith("math") and (
                            keep_counts[keep] >= 2 or keep in math_cache
                        ):
                            extra["right_math_key"] = (
                                lambda k=keep, r=right: get_math_key(k, r)
                            )
                        matched, score, reason = verify_pair(
                            left,
                            right,
                            category,
                            left_features=lf,
                            right_features=rf,
                            **extra,
                        )
                stats[reason] += 1
                heap = heaps[category]
                if len(heap) < 100 or (-skey, lose, keep) > heap[0][:3]:
                    sample_add(
                        heaps,
                        category,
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
                        key=skey,
                    )
                if matched:
                    yield lose, keep, score

    # Pass 1 (memory-only): evaluate signatures & simulate exact Top-100 audit cutoffs
    # so evicted prefilter pairs never decode Parquet and surviving audit reads coalesce.
    all_passing = []
    # Track exact Top-100 keys across ALL pairs (both <0.5 and >=0.5) per category.
    sim_heaps = defaultdict(list)
    for cat, heap in heaps.items():
        sim_heaps[cat] = [(entry[0], entry[1], entry[2]) for entry in heap]
        heapq.heapify(sim_heaps[cat])
    scan_chunk = max(batch_size, 4096)
    for start in range(0, len(pairs), scan_chunk):
        chunk = pairs[start : start + scan_chunk]
        if use_vec_sig:
            sig_lose = reader.signatures_array(chunk["lose"])
            sig_keep = reader.signatures_array(chunk["keep"])
            agreements = (
                np.count_nonzero(sig_lose == sig_keep, axis=1) / 128.0
            ).tolist()
        else:
            agreements = None

        lose_list = chunk["lose"].tolist()
        keep_list = chunk["keep"].tolist()
        for idx, (lose, keep) in enumerate(zip(lose_list, keep_list)):
            file_id, kept_file = lose >> 32, keep >> 32
            category = files[file_id]["category"]
            if near_group(category) != near_group(files[kept_file]["category"]):
                raise RuntimeError("Candidate crossed domain/language boundary")
            if (ranks[kept_file], keep & MASK32) >= (ranks[file_id], lose & MASK32):
                raise RuntimeError("Candidate crossed representative priority order")
            if agreements is not None:
                agreement = agreements[idx]
            else:
                agreement = (
                    int(
                        np.count_nonzero(
                            reader.signature(lose) == reader.signature(keep)
                        )
                    )
                    / 128
                )
            skey = _sample_key(lose, keep)
            sim_entry = (-skey, lose, keep)
            sim_heap = sim_heaps[category]
            admitted = len(sim_heap) < 100 or sim_entry > sim_heap[0]
            if admitted:
                if len(sim_heap) < 100:
                    heapq.heappush(sim_heap, sim_entry)
                else:
                    heapq.heapreplace(sim_heap, sim_entry)
            if agreement < 0.5:
                stats["minhash_prefilter"] += 1
                if admitted:
                    sample_add(
                        heaps,
                        category,
                        {
                            "lose": lose,
                            "keep": keep,
                            "score": 0.0,
                            "estimated_jaccard": agreement,
                            "reason": "minhash_prefilter",
                            "matched": False,
                            "source_excerpt": None,
                            "kept_excerpt": None,
                        },
                        key=skey,
                    )
                continue
            all_passing.append((lose, keep, category, agreement, skey))

    # Keep only prefilter audit records that survive the full shard's Top-100 cutoff.
    final_keys_by_cat = {
        cat: {(entry[1], entry[2]) for entry in heap}
        for cat, heap in sim_heaps.items()
    }
    surviving_audit = []
    for cat, heap in heaps.items():
        keep_set = final_keys_by_cat.get(cat, set())
        for entry in heap:
            record = entry[3]
            if (
                record["source_excerpt"] is None
                and (record["lose"], record["keep"]) in keep_set
            ):
                surviving_audit.append(record)

    if not all_passing:
        if surviving_audit:
            yield from process_passing([], surviving_audit)
        return

    for start in range(0, len(all_passing), batch_size):
        batch = all_passing[start : start + batch_size]
        # Piggyback all surviving prefilter audit records into the single/first batch
        # so any shared row groups are decoded at most once.
        piggyback = surviving_audit if start == 0 else None
        yield from process_passing(batch, piggyback)


def verify_plan_shard(task):
    """Evaluate MinHash prefilter per shard and emit needed doc IDs for single-pass extraction."""
    output, shard = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "candidates", bucket) / f"part-{shard:04d}.bin", PAIR
        )
        for bucket in range(plan["shards"])
    ]
    pairs = np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=PAIR)
    del arrays
    temporary = begin_job(output, "verify_plan", shard)
    try:
        files = plan["files"]
        num_files = len(files)
        ranks_u32 = np.array(plan["ranks"], dtype=np.uint32)
        groups = {}
        file_group = np.empty(num_files, dtype=np.int32)
        for idx, item in enumerate(files):
            grp = near_group(item["category"])
            file_group[idx] = -1 if grp is None else groups.setdefault(grp, len(groups))
        file_cats = [item["category"] for item in files]

        stats = {
            "candidates": len(pairs),
            "prefilter": 0,
            "passing": 0,
            "needed_docs": 0,
        }
        if not len(pairs):
            write_array(temporary / "passing.bin", np.empty(0, dtype=PASSING))
            write_array(temporary / "needed_docs.bin", np.empty(0, dtype=U64))
            write_array(
                temporary / "needed_offsets.bin", np.zeros(num_files + 1, dtype=U64)
            )
            atomic_json(temporary / "prefilter_audit.json", [])
            return finish_job(output, "verify_plan", shard, temporary, stats)

        passing_chunks = []
        prefilter_heaps = defaultdict(list)
        prefilter_count = 0
        scan_chunk = 200_000
        with TextReader(
            {**plan, "output": output},
            cache_bytes=0,
            batch_bytes=0,
        ) as reader:
            for start in range(0, len(pairs), scan_chunk):
                chunk = pairs[start : start + scan_chunk]
                lose_u64 = chunk["lose"]
                keep_u64 = chunk["keep"]
                lose_fids = (lose_u64 >> np.uint64(32)).astype(np.int64)
                keep_fids = (keep_u64 >> np.uint64(32)).astype(np.int64)
                lg = file_group[lose_fids]
                kg = file_group[keep_fids]
                if np.any((lg < 0) | (lg != kg)):
                    raise RuntimeError("Candidate crossed domain/language boundary")
                lr = ranks_u32[lose_fids]
                kr = ranks_u32[keep_fids]
                if np.any(
                    (kr > lr)
                    | (
                        (kr == lr)
                        & ((keep_u64 & np.uint64(MASK32)) >= (lose_u64 & np.uint64(MASK32)))
                    )
                ):
                    raise RuntimeError("Candidate crossed representative priority order")

                sig_lose = reader.signatures_array(lose_u64)
                sig_keep = reader.signatures_array(keep_u64)
                agreements = (
                    np.count_nonzero(sig_lose == sig_keep, axis=1) / 128.0
                ).astype(np.float32)
                pass_mask = agreements >= 0.5
                if np.any(pass_mask):
                    part = np.empty(int(pass_mask.sum()), dtype=PASSING)
                    part["lose"] = lose_u64[pass_mask]
                    part["keep"] = keep_u64[pass_mask]
                    part["agreement"] = agreements[pass_mask]
                    passing_chunks.append(part)
                fail_idx = np.flatnonzero(~pass_mask)
                if len(fail_idx):
                    prefilter_count += len(fail_idx)
                    fail_lose = lose_u64[fail_idx].tolist()
                    fail_keep = keep_u64[fail_idx].tolist()
                    fail_fids = lose_fids[fail_idx].tolist()
                    fail_agr = agreements[fail_idx].tolist()
                    for lose, keep, fid, agr in zip(
                        fail_lose, fail_keep, fail_fids, fail_agr
                    ):
                        cat = file_cats[fid]
                        skey = _sample_key(lose, keep)
                        entry = (-skey, lose, keep, float(agr))
                        heap = prefilter_heaps[cat]
                        if len(heap) < 100:
                            heapq.heappush(heap, entry)
                        elif entry[:3] > heap[0][:3]:
                            heapq.heapreplace(heap, entry)

        passing = (
            np.concatenate(passing_chunks)
            if len(passing_chunks) > 1
            else (passing_chunks[0] if passing_chunks else np.empty(0, dtype=PASSING))
        )
        del passing_chunks

        prefilter_audit = []
        audit_docs = []
        for cat in sorted(prefilter_heaps):
            for neg_key, lose, keep, agr in prefilter_heaps[cat]:
                prefilter_audit.append(
                    {
                        "category": cat,
                        "lose": lose,
                        "keep": keep,
                        "estimated_jaccard": agr,
                        "sample_key": -neg_key,
                    }
                )
                audit_docs.append(lose)
                audit_docs.append(keep)

        doc_parts = []
        if len(passing):
            doc_parts.append(passing["lose"])
            doc_parts.append(passing["keep"])
        if audit_docs:
            doc_parts.append(np.array(audit_docs, dtype=U64))
        needed_docs = (
            np.unique(np.concatenate(doc_parts))
            if doc_parts
            else np.empty(0, dtype=U64)
        )
        if len(needed_docs):
            needed_fids = needed_docs >> np.uint64(32)
            needed_offsets = np.searchsorted(
                needed_fids,
                np.arange(num_files + 1, dtype=np.uint64),
                side="left",
            ).astype(U64)
        else:
            needed_offsets = np.zeros(num_files + 1, dtype=U64)

        stats["prefilter"] = prefilter_count
        stats["passing"] = len(passing)
        stats["needed_docs"] = len(needed_docs)
        write_array(temporary / "passing.bin", passing)
        write_array(temporary / "needed_docs.bin", needed_docs)
        write_array(temporary / "needed_offsets.bin", needed_offsets)
        atomic_json(temporary / "prefilter_audit.json", prefilter_audit)
        return finish_job(output, "verify_plan", shard, temporary, stats)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def extract_verify_file(task):
    """Read each source Parquet file at most once to extract normalized candidate texts."""
    output, file_id = task
    plan = plan_at(output)
    shards = plan["shards"]
    temporary = begin_job(output, "verify_extract", file_id)
    try:
        row_chunks = []
        for shard in range(shards):
            plan_dir = job_path(output, "verify_plan", shard)
            offsets = np.frombuffer(
                (plan_dir / "needed_offsets.bin").read_bytes(), dtype=U64
            )
            start, end = int(offsets[file_id]), int(offsets[file_id + 1])
            if end > start:
                with (plan_dir / "needed_docs.bin").open("rb") as stream:
                    stream.seek(start * 8)
                    docs = np.frombuffer(stream.read((end - start) * 8), dtype=U64)
                row_chunks.append((docs & np.uint64(MASK32)).astype(np.uint32))

        if not row_chunks:
            write_array(temporary / "index.bin", np.empty(0, dtype=EXTRACT_INDEX))
            (temporary / "docs.bin").write_bytes(b"")
            return finish_job(
                output,
                "verify_extract",
                file_id,
                temporary,
                {"docs": 0, "row_groups": 0, "raw_bytes": 0, "comp_bytes": 0},
            )

        rows = np.unique(np.concatenate(row_chunks))
        del row_chunks
        source = validate_source(plan, file_id)
        parquet = pq.ParquetFile(source)
        try:
            total_rows = parquet.metadata.num_rows
            if int(rows[-1]) >= total_rows:
                bad_doc = (int(file_id) << 32) | int(rows[-1])
                raise RuntimeError(f"Candidate row outside input: {bad_doc}")
            columns = columns_for(parquet)
            single_text = is_single_text_column(columns)
            is_code = plan["files"][file_id]["category"].startswith("code")

            index_arr = np.empty(len(rows), dtype=EXTRACT_INDEX)
            out_pos = 0
            byte_offset = 0
            raw_bytes = 0
            rgs_decoded = 0
            rg_start = 0
            row_cursor = 0
            n_rows = len(rows)

            with (temporary / "docs.bin").open("wb", buffering=1024 * 1024) as docs_out:
                for group in range(parquet.num_row_groups):
                    rg_rows = parquet.metadata.row_group(group).num_rows
                    rg_end = rg_start + rg_rows
                    if row_cursor < n_rows and int(rows[row_cursor]) < rg_end:
                        next_cursor = int(
                            np.searchsorted(rows, rg_end, side="left")
                        )
                        target_rows = rows[row_cursor:next_cursor]
                        row_cursor = next_cursor
                        table = parquet.read_row_group(
                            group, columns=columns, use_threads=False
                        )
                        rgs_decoded += 1
                        col0 = table.column(0) if single_text else None
                        local_all = (target_rows - rg_start).astype(
                            np.int64, copy=False
                        )
                        for chunk_start in range(0, len(target_rows), 4096):
                            chunk_end = chunk_start + 4096
                            chunk_rows = target_rows[chunk_start:chunk_end]
                            idx_arr = pa.array(
                                local_all[chunk_start:chunk_end], type=pa.int64()
                            )
                            if single_text:
                                raw_values = col0.take(idx_arr).to_pylist()
                                texts = [
                                    normalize(extract_single_text(val), is_code)
                                    for val in raw_values
                                ]
                            else:
                                raw_records = table.take(idx_arr).to_pylist()
                                texts = [
                                    normalize(extract(rec), is_code)
                                    for rec in raw_records
                                ]
                            for row_id, text in zip(chunk_rows.tolist(), texts):
                                raw = text.encode("utf-8")
                                raw_len = len(raw)
                                if raw_len:
                                    comp = pa.compress(
                                        raw, codec="zstd", asbytes=True
                                    )
                                    docs_out.write(comp)
                                    comp_len = len(comp)
                                else:
                                    comp_len = 0
                                index_arr[out_pos] = (
                                    row_id,
                                    byte_offset,
                                    comp_len,
                                    raw_len,
                                    len(text),
                                )
                                out_pos += 1
                                byte_offset += comp_len
                                raw_bytes += raw_len
                        del table, col0
                    rg_start = rg_end
                    if row_cursor >= n_rows:
                        break
        finally:
            parquet.close()

        validate_source(plan, file_id)
        write_array(temporary / "index.bin", index_arr)
        return finish_job(
            output,
            "verify_extract",
            file_id,
            temporary,
            {
                "docs": int(out_pos),
                "row_groups": rgs_decoded,
                "raw_bytes": raw_bytes,
                "comp_bytes": byte_offset,
            },
        )
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _verify_extracted_shard(output, shard, plan, temporary):
    """Verify shard pairs against single-pass extracted texts with zero-I/O length prefilter."""
    plan_dir = job_path(output, "verify_plan", shard)
    plan_stats = json.loads((plan_dir / "complete.json").read_text())["stats"]
    passing = read_array(plan_dir / "passing.bin", PASSING)
    prefilter_audit = json.loads((plan_dir / "prefilter_audit.json").read_text())

    files = plan["files"]
    file_cats = [item["category"] for item in files]
    file_min_ratios = np.array(
        [0.8 if cat.startswith("web") else 0.9 for cat in file_cats],
        dtype=np.float64,
    )

    stats = Counter(candidates=plan_stats["candidates"], verified=0)
    if plan_stats["prefilter"]:
        stats["minhash_prefilter"] += plan_stats["prefilter"]
    heaps = defaultdict(list)
    deferred_heaps = defaultdict(list)

    def push_deferred(category, skey, lose, keep, agreement, reason):
        entry = (-skey, lose, keep, agreement, reason)
        heap = deferred_heaps[category]
        if len(heap) < 100:
            heapq.heappush(heap, entry)
        elif entry[:3] > heap[0][:3]:
            heapq.heapreplace(heap, entry)

    for rec in prefilter_audit:
        push_deferred(
            rec["category"],
            rec["sample_key"],
            rec["lose"],
            rec["keep"],
            rec["estimated_jaccard"],
            "minhash_prefilter",
        )

    buffers = defaultdict(list)

    def flush(file_id):
        values = np.array(buffers[file_id], dtype=EDGE)
        with (temporary / "edges" / f"{file_id:04d}.bin").open("ab") as stream:
            values.tofile(stream)
        buffers[file_id].clear()

    feature_cache = OrderedDict()
    code_cache = OrderedDict()
    math_cache = OrderedDict()

    def get_features(doc, text, category):
        key = (doc, category)
        cached = feature_cache.get(key)
        if cached is not None:
            feature_cache.move_to_end(key)
            return cached
        feats = _verify_features(text, category)
        _lru_put(feature_cache, key, feats, limit=4096)
        return feats

    def get_code_tokens(doc, text, category):
        key = (doc, category)
        if key in code_cache:
            code_cache.move_to_end(key)
            return code_cache[key]
        tokens = uncached_code_tokens(text, category)
        _lru_put(code_cache, key, tokens, limit=512)
        return tokens

    def get_math_key(doc, text):
        cached = math_cache.get(doc)
        if cached is not None:
            math_cache.move_to_end(doc)
            return cached
        mk = math_key(text)
        _lru_put(math_cache, doc, mk, limit=1024)
        return mk

    with ExtractedTextReader(
        {**plan, "output": output},
        cache_bytes=256 * 1024**2,
        batch_bytes=128 * 1024**2,
    ) as reader:
        if len(passing):
            lose_u64 = passing["lose"]
            keep_u64 = passing["keep"]
            lose_fids = (lose_u64 >> np.uint64(32)).astype(np.int64)
            len_l = reader.char_lengths_array(lose_u64)
            len_r = reader.char_lengths_array(keep_u64)
            empty_mask = (len_l == 0) | (len_r == 0)
            len_min = np.minimum(len_l, len_r).astype(np.float64)
            len_max = np.maximum(len_l, len_r).astype(np.float64)
            safe_max = np.where(empty_mask, 1.0, len_max)
            length_mask = (~empty_mask) & (
                (len_min / safe_max) < file_min_ratios[lose_fids]
            )
            empty_count = int(empty_mask.sum())
            length_count = int(length_mask.sum())
            if empty_count:
                stats["empty"] += empty_count
            if length_count:
                stats["length"] += length_count
            fast_reject = empty_mask | length_mask
            if np.any(fast_reject):
                rej_idx = np.flatnonzero(fast_reject)
                rej_lose = lose_u64[rej_idx].tolist()
                rej_keep = keep_u64[rej_idx].tolist()
                rej_fids = lose_fids[rej_idx].tolist()
                rej_agr = passing["agreement"][rej_idx].tolist()
                rej_empty = empty_mask[rej_idx].tolist()
                for lose, keep, fid, agr, is_empty in zip(
                    rej_lose, rej_keep, rej_fids, rej_agr, rej_empty
                ):
                    cat = file_cats[fid]
                    skey = _sample_key(lose, keep)
                    push_deferred(
                        cat,
                        skey,
                        lose,
                        keep,
                        float(agr),
                        "empty" if is_empty else "length",
                    )
            active = passing[~fast_reject]
        else:
            active = passing

        batch_size = 4096
        for start in range(0, len(active), batch_size):
            batch = active[start : start + batch_size]
            batch_lose = batch["lose"].tolist()
            batch_keep = batch["keep"].tolist()
            batch_agr = batch["agreement"].tolist()
            needed = set(batch_lose) | set(batch_keep)
            keep_counts = Counter(batch_keep)
            lose_counts = Counter(batch_lose)
            with reader.text_batch(needed) as texts:
                for lose, keep, agr in zip(batch_lose, batch_keep, batch_agr):
                    file_id = lose >> 32
                    category = file_cats[file_id]
                    left, right = texts.text(lose), texts.text(keep)
                    lf = get_features(lose, left, category)
                    rf = get_features(keep, right, category)
                    extra = {}
                    if category.startswith("code") and (
                        keep_counts[keep] >= 2 or (keep, category) in code_cache
                    ):
                        extra["right_code_tokens"] = (
                            lambda k=keep, r=right, c=category: get_code_tokens(
                                k, r, c
                            )
                        )
                    elif category.startswith("math"):
                        if lose_counts[lose] >= 2 or lose in math_cache:
                            extra["left_math_key"] = (
                                lambda l_id=lose, l_txt=left: get_math_key(l_id, l_txt)
                            )
                        if keep_counts[keep] >= 2 or keep in math_cache:
                            extra["right_math_key"] = (
                                lambda k=keep, r=right: get_math_key(k, r)
                            )
                    matched, score, reason = verify_pair(
                        left,
                        right,
                        category,
                        left_features=lf,
                        right_features=rf,
                        **extra,
                    )
                    stats[reason] += 1
                    skey = _sample_key(lose, keep)
                    heap = heaps[category]
                    if len(heap) < 100 or (-skey, lose, keep) > heap[0][:3]:
                        sample_add(
                            heaps,
                            category,
                            {
                                "lose": lose,
                                "keep": keep,
                                "score": score,
                                "estimated_jaccard": float(agr),
                                "reason": reason,
                                "matched": matched,
                                "source_excerpt": left[:400],
                                "kept_excerpt": right[:400],
                            },
                            key=skey,
                        )
                    if matched:
                        buffers[file_id].append((lose, keep, score))
                        if len(buffers[file_id]) >= 8192:
                            flush(file_id)

        # Populate excerpts only for deferred (prefilter/empty/length) records that beat final Top-100.
        surviving_deferred = []
        deferred_docs = set()
        for category, def_heap in deferred_heaps.items():
            cur_heap = heaps[category]
            for neg_key, lose, keep, agr, reason in def_heap:
                if len(cur_heap) < 100 or (neg_key, lose, keep) > cur_heap[0][:3]:
                    surviving_deferred.append(
                        (category, -neg_key, lose, keep, agr, reason)
                    )
                    deferred_docs.add(lose)
                    deferred_docs.add(keep)
        if surviving_deferred:
            with reader.text_batch(deferred_docs) as texts:
                for category, skey, lose, keep, agr, reason in surviving_deferred:
                    sample_add(
                        heaps,
                        category,
                        {
                            "lose": lose,
                            "keep": keep,
                            "score": 0.0,
                            "estimated_jaccard": float(agr),
                            "reason": reason,
                            "matched": False,
                            "source_excerpt": texts.text(lose)[:400],
                            "kept_excerpt": texts.text(keep)[:400],
                        },
                        key=skey,
                    )

    for file_id, buffer in buffers.items():
        if buffer:
            flush(file_id)
    atomic_json(
        temporary / "samples.json",
        {category: [entry[3] for entry in heap] for category, heap in heaps.items()},
    )
    return finish_job(output, "verify", shard, temporary, dict(stats))


def verify_shard(task):
    output, shard = task
    plan = plan_at(output)
    temporary = begin_job(output, "verify", shard)
    try:
        (temporary / "edges").mkdir()
        if completed(output, "verify_plan", shard):
            return _verify_extracted_shard(output, shard, plan, temporary)
        arrays = [
            read_array(
                job_path(output, "candidates", bucket) / f"part-{shard:04d}.bin", PAIR
            )
            for bucket in range(plan["shards"])
        ]
        pairs = np.unique(np.concatenate(arrays))
        del arrays
        stats = Counter(candidates=len(pairs), verified=0)
        heaps = defaultdict(list)
        buffers = defaultdict(list)

        def flush(file_id):
            values = np.array(buffers[file_id], dtype=EDGE)
            with (temporary / "edges" / f"{file_id:04d}.bin").open("ab") as stream:
                values.tofile(stream)
            buffers[file_id].clear()

        with TextReader(
            {**plan, "output": output},
            cache_bytes=256 * 1024**2,
            batch_bytes=128 * 1024**2,
        ) as reader:
            for lose, keep, score in verify_candidates(
                plan, pairs, reader, stats, heaps, batch_size=2048
            ):
                file_id = lose >> 32
                buffers[file_id].append((lose, keep, score))
                if len(buffers[file_id]) >= 8192:
                    flush(file_id)
        for file_id, buffer in buffers.items():
            if buffer:
                flush(file_id)
        atomic_json(
            temporary / "samples.json",
            {
                category: [entry[3] for entry in heap]
                for category, heap in heaps.items()
            },
        )
        return finish_job(output, "verify", shard, temporary, dict(stats))
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def resolve_edges(keep_flags, offsets, edges, ranks):
    """Delete only when the directly verified representative is still retained."""
    if not len(edges):
        return np.empty(0, dtype=EDGE)
    edges = edges[
        np.lexsort(
            (edges["keep"], np.asarray(ranks)[edges["keep"] >> 32], edges["lose"])
        )
    ]
    bounds = np.r_[
        0, np.flatnonzero(edges["lose"][1:] != edges["lose"][:-1]) + 1, len(edges)
    ]
    removed = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        lose = int(edges[start]["lose"])
        position = int(offsets[lose >> 32]) + (lose & MASK32)
        if not keep_flags[position]:
            continue
        for edge in edges[start:end]:
            keep = int(edge["keep"])
            kept_position = int(offsets[keep >> 32]) + (keep & MASK32)
            if keep_flags[kept_position]:
                keep_flags[position] = False
                removed.append((lose, keep, float(edge["score"])))
                break
    return np.array(removed, dtype=EDGE)


def export_final(output):
    plan = plan_at(output)
    for file_id in plan["selected"]:
        validate_source(plan, file_id)
    marker = Path(output) / "final.done.json"
    if marker.exists():
        expected = json.loads(marker.read_text())["outputs"]
        for name, size in expected.items():
            path = Path(output) / name
            if not path.exists() or path.stat().st_size != size:
                raise RuntimeError(f"Incomplete final output: {path}")
        return
    offsets = np.r_[
        0, np.cumsum([item["rows"] for item in plan["files"]], dtype=np.uint64)
    ]
    flags = np.zeros(int(offsets[-1]), dtype=bool)
    exact_rows = {}
    for file_id in plan["selected"]:
        rows = read_array(job_path(output, "exact_keep", file_id) / "rows.u64", U64)
        exact_rows[file_id] = rows
        flags[(offsets[file_id] + rows).astype(np.int64)] = True
    outputs, removed_arrays = {}, []
    final_samples = defaultdict(list)
    audit = Path(output) / "audit"
    audit.mkdir(exist_ok=True)
    keep_dir = Path(output) / "keep"
    keep_dir.mkdir(exist_ok=True)
    for file_id in plan["selected"]:
        category = plan["files"][file_id]["category"]
        edges = np.concatenate(
            [
                read_array(
                    job_path(output, "verify", shard) / "edges" / f"{file_id:04d}.bin",
                    EDGE,
                )
                for shard in range(plan["shards"])
            ]
        )
        removed = resolve_edges(flags, offsets, edges, plan["ranks"])
        removed_arrays.append(removed)
        target = audit / f"near-{file_id:04d}.bin"
        write_array(target, removed)
        outputs[str(target.relative_to(output))] = target.stat().st_size
        for edge in removed:
            sample_add(
                final_samples,
                category,
                {
                    "lose": int(edge["lose"]),
                    "keep": int(edge["keep"]),
                    "score": float(edge["score"]),
                    "reason": "near_removed",
                },
            )
        rows = exact_rows.pop(file_id)
        rows = rows[flags[(offsets[file_id] + rows).astype(np.int64)]]
        target = keep_dir / f"{file_id:04d}.u64"
        write_array(target, rows)
        outputs[str(target.relative_to(output))] = target.stat().st_size
    aliases = (
        np.concatenate(removed_arrays) if removed_arrays else np.empty(0, dtype=EDGE)
    )
    aliases = aliases[np.argsort(aliases["lose"])]
    for shard in range(plan["shards"]):
        pairs = read_array(job_path(output, "exact", shard) / "duplicates.bin", PAIR)
        if len(aliases) and len(pairs):
            locations = np.searchsorted(aliases["lose"], pairs["keep"])
            valid = locations < len(aliases)
            matches = np.flatnonzero(valid)
            matches = matches[
                aliases["lose"][locations[matches]] == pairs["keep"][matches]
            ]
            pairs["keep"][matches] = aliases["keep"][locations[matches]]
        target = audit / f"exact-{shard:04d}.bin"
        write_array(target, pairs)
        outputs[str(target.relative_to(output))] = target.stat().st_size
    atomic_json(
        audit / "near_samples.json",
        {
            category: [entry[3] for entry in heap]
            for category, heap in final_samples.items()
        },
    )
    candidate_samples = defaultdict(dict)
    for shard in range(plan["shards"]):
        path = job_path(output, "verify", shard) / "samples.json"
        for category, records in json.loads(path.read_text()).items():
            for record in records:
                candidate_samples[category][(record["lose"], record["keep"])] = record
    atomic_json(
        audit / "candidate_samples.json",
        {
            category: sorted(records.values(), key=lambda record: record["sample_key"])[
                :100
            ]
            for category, records in candidate_samples.items()
        },
    )
    for name in outputs:
        with (Path(output) / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    atomic_json(marker, {"outputs": outputs})


def summary(output, stage, complete=False):
    plan = plan_at(output)
    categories, entries = {}, []
    for file_id, item in enumerate(plan["files"]):
        prep_path = job_path(output, "prepare", file_id) / "complete.json"
        stats = json.loads(prep_path.read_text())["stats"] if prep_path.exists() else {}
        rows, filtered, valid = (
            stats.get("rows", 0),
            stats.get("filtered", 0),
            stats.get("valid", 0),
        )
        exact_keep = job_path(output, "exact_keep", file_id) / "rows.u64"
        exact_kept = exact_keep.stat().st_size // 8 if exact_keep.exists() else valid
        final_keep = Path(output) / "keep" / f"{file_id:04d}.u64"
        kept = final_keep.stat().st_size // 8 if final_keep.exists() else exact_kept
        totals = categories.setdefault(item["category"], Counter())
        totals.update(
            rows=rows,
            kept=kept,
            exact=valid - exact_kept,
            near=exact_kept - kept,
            filtered=filtered,
        )
        entries.append(
            {
                "file_id": file_id,
                "category": item["category"],
                "source": item["output_file"],
                "source_bytes": item["bytes"],
                "rows": rows,
                "kept": kept,
                "completed_row_groups": item["row_groups"] if rows else 0,
                "keep_index": f"keep/{file_id:04d}.u64"
                if final_keep.exists()
                else None,
            }
        )
    return {
        "status": "complete" if complete else "partial",
        "stage": stage,
        "algorithm": "global blake2b-128 exact; 128-permutation MinHash/LSH candidates with full-content Jaccard and code/math verification; L3 exact-only",
        "schema": SCHEMA_VERSION,
        "config_id": plan["config_id"],
        "index_format": "little-endian uint64 source row numbers, zero based",
        "audit_format": {"exact": PAIR.descr, "near": EDGE.descr},
        "categories": categories,
        "files": entries,
    }


class StageStop(Exception):
    pass


def stage_jobs(output, stage, function, jobs, workers, budget, pool=None):
    started = time.perf_counter()
    pending_jobs = [(output, job) for job in jobs if not completed(output, stage, job)]
    total, done = len(jobs), len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(f"stage={stage} completed={done}/{total} resume=skip", flush=True)
        return
    tasks = iter(pending_jobs)
    owned_pool = False
    if pool is None and workers > 1 and len(pending_jobs) > 1:
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(pending_jobs)), mp_context=get_context("spawn")
        )
        owned_pool = True
    try:
        futures = {}
        if pool is not None:
            max_inflight = (
                min(workers * 2, budget["limit"] - budget["done"])
                if budget["limit"]
                else workers * 2
            )
            for _ in range(max(1, max_inflight)):
                task = next(tasks, None)
                if task is None:
                    break
                futures[pool.submit(function, task)] = task
        while futures or pool is None:
            if pool is None:
                task = next(tasks, None)
                if task is None:
                    break
                completed_batch = [(task, function(task))]
            else:
                ready, _ = wait(futures, return_when=FIRST_COMPLETED)
                completed_batch = []
                for future in ready:
                    task = futures.pop(future)
                    completed_batch.append((task, future.result()))
            for task, result in completed_batch:
                done += 1
                budget["done"] += 1
                print(
                    f"stage={stage} task={task[1]} completed={done}/{total} stats={json.dumps(result)}",
                    flush=True,
                )
                if done % 10 == 0 or done == total:
                    atomic_json(Path(output) / "status.json", summary(output, stage))
                if budget["limit"] and budget["done"] >= budget["limit"]:
                    for pending in futures:
                        pending.cancel()
                    raise StageStop(stage)
                if pool is not None:
                    following = next(tasks, None)
                    if following is not None:
                        futures[pool.submit(function, following)] = following
    finally:
        if owned_pool and pool is not None:
            pool.shutdown(cancel_futures=True)
        timings_path = Path(output) / "stage_timings.json"
        timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
        previous = timings.get(stage, {})
        elapsed = time.perf_counter() - started
        timings[stage] = {
            "last_wall_seconds": elapsed,
            "total_wall_seconds": previous.get("total_wall_seconds", 0) + elapsed,
            "workers": workers,
            "completed_jobs": sum(completed(output, stage, job) for job in jobs),
            "total_jobs": total,
        }
        atomic_json(timings_path, timings)


def make_plan(args):
    manifest_path = args.manifest.resolve()
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("status") != "downloaded":
        raise RuntimeError("Input manifest is not marked downloaded")
    files = ordered_files(manifest)
    if not files:
        raise RuntimeError("Input manifest has no files")
    for item in files:
        source = (manifest_path.parent / item["output_file"]).resolve()
        if (
            not source.is_relative_to(manifest_path.parent)
            or not source.is_file()
            or source.stat().st_size != item["bytes"]
        ):
            raise RuntimeError(
                f"Missing, size mismatch, or source escapes manifest: {source}"
            )
        metadata = pq.ParquetFile(source).metadata
        item["rows"], item["row_groups"] = metadata.num_rows, metadata.num_row_groups
        item["mtime_ns"] = source.stat().st_mtime_ns
        if metadata.num_rows >= 1 << 32:
            raise RuntimeError(
                "A source file exceeds the 32-bit document row identifier"
            )
    order = processing_order(files)
    selected = [file_id for file_id, _ in order[: args.max_files or None]]
    ranks = [0] * len(files)
    for rank, (file_id, _) in enumerate(order):
        ranks[file_id] = rank
    domains = {
        name: i
        for i, name in enumerate(
            sorted(
                {
                    near_group(item["category"])
                    for item in files
                    if near_group(item["category"]) is not None
                }
            )
        )
    }
    shards = getattr(args, "shards", 64)
    if shards < 1 or shards > 256:
        raise RuntimeError("shards must be between 1 and 256")
    plan = {
        "schema": SCHEMA_VERSION,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "pipeline_code_sha256": code_identity(),
        "raw_root": str(manifest_path.parent),
        "files": files,
        "selected": selected,
        "ranks": ranks,
        "domains": domains,
        "shards": shards,
        "candidate_cap": args.candidate_cap,
        "datasketch_version": version("datasketch"),
        "pygments_version": version("Pygments"),
        "minhash_permutations": 128,
        "minhash_scheme": "legacy",
        "feature_hash": "crc32-candidate-only",
        "minhash_seed": 42,
        "bands": 16,
        "hashes_per_band": 8,
        "verification_shard_policy": "1024-row blocks mixed with source file id",
        "verification": {
            "web": 0.9,
            "code": 0.95,
            "math": 0.95,
            "code_guard": "identical lexical tokens excluding comments/whitespace",
            "math_guard": "identical number/formula sequence",
            "min_distinct_features": 20,
            "minhash_prefilter_min_agreement": 0.5,
            "large_bucket_policy": "all pairs up to 32 members; eight priority anchors above 32; unmatched records retained",
        },
    }
    plan["config_id"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True).encode()
    ).hexdigest()
    return plan


@contextmanager
def output_lock(path):
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                if not path.stat().st_size:
                    stream.write(b"0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another dedup process owns this output directory"
            ) from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def run(args):
    if args.profile != "astrai-100b":
        raise RuntimeError("Unsupported deduplication profile")
    output = str(args.output.resolve())
    plan = make_plan(args)
    root = Path(output)
    plan_path = root / "plan.json"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "run.lock"
    with output_lock(lock):
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise RuntimeError(
                    "Output belongs to a different manifest or dedup configuration"
                )
        elif any(path.name not in {"run.log", "run.lock"} for path in root.iterdir()):
            raise RuntimeError(
                "Output has dedup results but no matching plan.json; use a new output directory"
            )
        else:
            atomic_json(plan_path, plan)
        plan_at.cache_clear()
        budget = {
            "done": 0,
            "limit": getattr(args, "stop_after_tasks", 0)
            or getattr(args, "stop_after_groups", 0),
        }
        workers = args.workers
        atomic_json(root / "status.json", summary(output, "prepare"))
        shared_pool = (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
            if workers > 1
            else None
        )
        try:
            stage_jobs(
                output,
                "prepare",
                prepare_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "exact",
                reduce_exact,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "exact_keep",
                gather_exact_keep,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "signatures",
                signature_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "buckets",
                bucket_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "candidates",
                reduce_buckets,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify_plan",
                verify_plan_shard,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify_extract",
                extract_verify_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify",
                verify_shard,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            started = time.perf_counter()
            export_final(output)
            timings_path = root / "stage_timings.json"
            timings = json.loads(timings_path.read_text())
            timings["final"] = {"last_wall_seconds": time.perf_counter() - started}
            atomic_json(timings_path, timings)
            complete = len(plan["selected"]) == len(plan["files"])
            result = summary(output, "finished", complete)
            atomic_json(root / "status.json", result)
            if complete:
                atomic_json(root / "manifest.json", result)
            return result
        except StageStop as exc:
            result = summary(output, str(exc))
            atomic_json(root / "status.json", result)
            return result
        finally:
            if shared_pool is not None:
                shared_pool.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["astrai-100b"], required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--candidate-cap", type=int, default=2000)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--stop-after-tasks", type=int, default=0)
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.candidate_cap < 1
        or args.max_files < 0
        or args.stop_after_tasks < 0
    ):
        parser.error("invalid numeric options")
    run(args)


if __name__ == "__main__":
    main()
