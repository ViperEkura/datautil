"""Multiprocessing worker helpers for near-duplicate conversation scanning."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from typing import Any, Callable, Iterable, Iterator

import xxhash
from datasketch import MinHash

from datautil.common.minhash import MinHashEncoder
from datautil.conversation.text import normalize_text

DEDUP_HASHFUNC = xxhash.xxh32_intdigest
_WORKER_ENCODER: MinHashEncoder | None = None


def shingles(normalized: str, width: int = 5) -> set[str]:
    n = len(normalized)
    if n <= width:
        return {normalized}
    return {normalized[index : index + width] for index in range(n - width + 1)}


def _init_near_worker() -> None:
    global _WORKER_ENCODER
    _WORKER_ENCODER = MinHashEncoder(num_perm=128, seed=1, hashfunc=DEDUP_HASHFUNC)


def _near_worker_batch(
    batch: list[tuple[int, str | None]]
) -> list[tuple[int, bytes | None, str | None, frozenset[str] | None, Any]]:
    enc = _WORKER_ENCODER
    if enc is None:
        enc = MinHashEncoder(num_perm=128, seed=1, hashfunc=DEDUP_HASHFUNC)
    out = []
    for idx, raw_text in batch:
        if raw_text is None:
            out.append((idx, None, None, None, None))
            continue
        value = normalize_text(raw_text)
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        tokens = frozenset(shingles(value))
        sig_hv = enc.compute(tokens).hashvalues.copy()
        out.append((idx, digest, value, tokens, sig_hv))
    return out


def iter_prepared_near(
    records: Iterable[Any],
    extract_text: Callable[[Any], str | None],
    record_ids: list[str],
    parent: list[int],
    workers: int,
    use_parallel: bool = True,
) -> Iterator[tuple[int, bytes | None, str | None, frozenset[str] | None, Any]]:
    if workers <= 1 or not use_parallel:
        for idx, rec in enumerate(records):
            record_ids.append(rec.record_id)
            parent.append(idx)
            rt = extract_text(rec)
            if rt is None:
                yield idx, None, None, None, None
            else:
                val = normalize_text(rt)
                yield idx, hashlib.sha256(val.encode("utf-8")).digest(), val, None, None
        return

    ctx = (
        mp.get_context("fork")
        if os.name == "posix" and "fork" in mp.get_all_start_methods()
        else mp.get_context()
    )
    batch_size = 64
    max_inflight = workers * 2
    with ctx.Pool(processes=workers, initializer=_init_near_worker) as pool:
        pending = []
        cur_batch: list[tuple[int, str | None]] = []
        for index, record in enumerate(records):
            record_ids.append(record.record_id)
            parent.append(index)
            cur_batch.append((index, extract_text(record)))
            if len(cur_batch) >= batch_size:
                pending.append(pool.apply_async(_near_worker_batch, (cur_batch,)))
                cur_batch = []
                if len(pending) >= max_inflight:
                    for idx, dg, val, toks, hv in pending.pop(0).get():
                        sig = (
                            MinHash(num_perm=128, seed=1, hashvalues=hv, scheme="affine32")
                            if hv is not None
                            else None
                        )
                        yield idx, dg, val, toks, sig
        if cur_batch:
            pending.append(pool.apply_async(_near_worker_batch, (cur_batch,)))
        while pending:
            for idx, dg, val, toks, hv in pending.pop(0).get():
                sig = (
                    MinHash(num_perm=128, seed=1, hashvalues=hv, scheme="affine32")
                    if hv is not None
                    else None
                )
                yield idx, dg, val, toks, sig
