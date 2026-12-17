"""verify stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import hashlib
import heapq
import shutil
import struct
from collections import Counter, OrderedDict, defaultdict
import numpy as np
from datautil.pretrain.index import (
    _verify_features,
    atomic_json,
    math_key,
    near_group,
    uncached_code_tokens,
    verify_pair,
)
from datautil.pretrain.staged.jobs import begin_job, finish_job, job_path, read_array, write_array
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.text import TextReader, _ORIG_SIGNATURE
from datautil.pretrain.staged.types import MASK32, PAIR, PASSING, U64, _AUDIT_PERSON, _VERIFY_CACHE_MAX_ITEMS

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

