"""extract stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import heapq
import json
import shutil
from collections import Counter, OrderedDict, defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datautil.pretrain.index import (
    _verify_features,
    atomic_json,
    extract,
    extract_single_text,
    is_single_text_column,
    math_key,
    normalize,
    uncached_code_tokens,
    verify_pair,
)
from datautil.pretrain.staged.jobs import begin_job, completed, finish_job, job_path, read_array, write_array
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.prepare import columns_for, validate_source
from datautil.pretrain.staged.text import ExtractedTextReader, TextReader
from datautil.pretrain.staged.types import EDGE, EXTRACT_INDEX, MASK32, PAIR, PASSING, U64
from datautil.pretrain.staged.verify import _lru_put, _sample_key, sample_add, verify_candidates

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

