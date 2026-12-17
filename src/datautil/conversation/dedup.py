from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections import OrderedDict, defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Iterable

from datautil.common.errors import DataError
from datautil.common.index import DiskIndex
from datautil.common.storage import storage_for, iter_raw, output_writer
from datautil.common.minhash import MinHashEncoder
from datautil.conversation._dedup_workers import (
    DEDUP_HASHFUNC,
    iter_prepared_near,
)
from datautil.conversation.formats import ADAPTERS
from datautil.conversation.model import DatasetRecord
from datautil.conversation.reader import read_records, replayable_input, source_format
from datautil.conversation.text import TextScope, normalize_text, record_text

_TOKEN_CACHE_MAX_ITEMS = 16384
_TOKEN_CACHE_MAX_SHINGLES = 8_000_000
_EXACT_CACHE_MAX_ITEMS = 100_000
_EXACT_CACHE_MAX_BYTES = 32 * 1024 * 1024


def _shingles(normalized: str, width: int = 5) -> set[str]:
    n = len(normalized)
    if n <= width:
        return {normalized}
    return {normalized[index : index + width] for index in range(n - width + 1)}



def _scope(value: str) -> TextScope:
    try:
        return TextScope(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in TextScope)
        raise DataError("invalid_argument", f"scope must be one of: {choices}") from exc


def _exact_scan(
    records: Iterable[DatasetRecord],
    scope: TextScope,
    stats: dict[str, Any] | None,
    workers: int,
) -> list[dict[str, Any]]:
    """Exact SHA-256 deduplication without MinHash or SQLite shingle caches."""
    from concurrent.futures import ThreadPoolExecutor

    record_ids: list[str] = []
    first_by_digest: dict[bytes, int] = {}
    duplicates: list[tuple[int, int]] = []
    unscannable = 0

    def batch_items() -> Iterable[tuple[str, str | None]]:
        if workers <= 1:
            for record in records:
                yield record.record_id, record_text(record, scope)
            return
        batch: list[DatasetRecord] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for record in records:
                batch.append(record)
                if len(batch) >= 2048:
                    for item, text in zip(
                        batch, pool.map(lambda value: record_text(value, scope), batch)
                    ):
                        yield item.record_id, text
                    batch = []
            if batch:
                for item, text in zip(
                    batch, pool.map(lambda value: record_text(value, scope), batch)
                ):
                    yield item.record_id, text

    for record_id, raw_text in batch_items():
        index = len(record_ids)
        record_ids.append(record_id)
        if raw_text is None:
            unscannable += 1
            continue
        value = normalize_text(raw_text)
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        representative = first_by_digest.get(digest)
        if representative is None:
            first_by_digest[digest] = index
        else:
            duplicates.append((representative, index))

    matches: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for representative, index in duplicates:
        matches[representative].append((representative, index))
    groups: list[dict[str, Any]] = []
    for representative in sorted(matches):
        members = [representative] + [index for _, index in matches[representative]]
        pairs = [
            {
                "a": record_ids[representative],
                "b": record_ids[index],
                "similarity": 1.0,
                "match": "exact",
            }
            for _, index in matches[representative]
        ]
        groups.append(
            {
                "group_id": f"g{len(groups) + 1}",
                "record_ids": [record_ids[index] for index in members],
                "pairs": pairs,
            }
        )
    if stats is not None:
        stats.update(
            {
                "read_count": len(record_ids),
                "scope": scope.value,
                "algorithm": "exact-sha256",
                "datasketch_version": version("datasketch"),
                "shingle_size": 0,
                "num_perm": 0,
                "lsh_bands": 0,
                "lsh_rows": 0,
                "normalization": "NFKC+casefold+whitespace",
                "unscannable_count": unscannable,
                "lsh_candidate_count": 0,
                "exact_pair_count": len(duplicates),
                "near_pair_count": 0,
            }
        )
    return groups


def dedup_scan(
    records: Iterable[DatasetRecord],
    threshold: float = 0.8,
    *,
    scope: str = "conversation",
    stats: dict[str, Any] | None = None,
    mode: str = "auto",
    workers: int = 1,
) -> list[dict[str, Any]]:
    from datasketch import MinHashLSH

    if not 0 < threshold <= 1:
        raise DataError("invalid_argument", "threshold must be between 0 and 1")
    if mode not in {"auto", "exact", "near"}:
        raise DataError("invalid_argument", "mode must be auto, exact, or near")
    if workers < 1:
        raise DataError("invalid_argument", "workers must be positive")
    selected_scope = _scope(scope)
    if mode == "exact" or (mode == "auto" and threshold >= 1.0):
        return _exact_scan(records, selected_scope, stats, workers)
    unscannable = 0
    lsh = None
    if threshold < 1:
        try:
            lsh = MinHashLSH(threshold=threshold, num_perm=128)
        except ValueError as exc:
            if "bands are too small" not in str(exc):
                raise DataError("invalid_argument", str(exc)) from exc
            lsh = MinHashLSH(threshold=threshold, num_perm=128, params=(2, 64))
    encoder = MinHashEncoder(num_perm=128, seed=1, hashfunc=DEDUP_HASHFUNC) if lsh is not None else None
    record_ids: list[str] = []
    parent: list[int] = []
    matches: dict[tuple[int, int], tuple[float, str]] = {}
    candidate_count = 0

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    with tempfile.TemporaryDirectory(prefix="datautil-dedup-") as directory:
        connection: sqlite3.Connection | None = None
        exact_mem: dict[bytes, list[tuple[int, str]]] | None = {}
        exact_mem_count = 0
        exact_mem_bytes = 0
        token_key_mem: dict[str, int] | None = {} if lsh is None else None

        def ensure_db() -> sqlite3.Connection:
            nonlocal connection
            if connection is None:
                connection = sqlite3.connect(
                    str(Path(directory) / "candidates.sqlite3")
                )
                connection.execute("PRAGMA journal_mode=OFF")
                connection.execute("PRAGMA synchronous=OFF")
                connection.execute("PRAGMA temp_store=MEMORY")
                connection.execute("PRAGMA locking_mode=EXCLUSIVE")
                connection.execute("PRAGMA cache_size=-32768")
                connection.execute(
                    "CREATE TABLE representatives (position INTEGER PRIMARY KEY, digest BLOB NOT NULL, normalized TEXT NOT NULL, tokens TEXT)"
                )
                connection.execute(
                    "CREATE INDEX representatives_digest ON representatives (digest)"
                )
                if lsh is None:
                    connection.execute(
                        "CREATE INDEX representatives_tokens ON representatives (tokens)"
                    )
                connection.execute(
                    "CREATE TABLE spilled_tokens (position INTEGER PRIMARY KEY, tokens TEXT NOT NULL)"
                )
            return connection

        def spill_exact_mem() -> None:
            nonlocal exact_mem, exact_mem_count, exact_mem_bytes, token_key_mem
            if exact_mem is None:
                return
            conn = ensure_db()
            rows: list[tuple[int, bytes, str, str | None]] = []
            if token_key_mem is not None:
                pos_to_tk = {pos: tk for tk, pos in token_key_mem.items()}
                for digest_key, entries in exact_mem.items():
                    for pos, norm_val in entries:
                        rows.append((pos, digest_key, norm_val, pos_to_tk.get(pos)))
                token_key_mem = None
            else:
                for digest_key, entries in exact_mem.items():
                    for pos, norm_val in entries:
                        rows.append((pos, digest_key, norm_val, None))
            if rows:
                conn.executemany(
                    "INSERT INTO representatives VALUES (?, ?, ?, ?)", rows
                )
            exact_mem = None
            exact_mem_count = 0
            exact_mem_bytes = 0

        try:
            token_cache: OrderedDict[int, frozenset[str]] = OrderedDict()
            cached_shingles = 0
            spilled: set[int] = set()

            def cache_put(
                position: int,
                token_set: frozenset[str],
                *,
                already_stored: bool = False,
            ) -> None:
                nonlocal cached_shingles
                token_cache[position] = token_set
                token_cache.move_to_end(position)
                cached_shingles += len(token_set)
                while len(token_cache) > _TOKEN_CACHE_MAX_ITEMS or (
                    cached_shingles > _TOKEN_CACHE_MAX_SHINGLES
                    and len(token_cache) > 1
                ):
                    evicted_pos, evicted_tokens = token_cache.popitem(last=False)
                    cached_shingles -= len(evicted_tokens)
                    if evicted_pos not in spilled:
                        conn = ensure_db()
                        conn.execute(
                            "INSERT OR REPLACE INTO spilled_tokens VALUES (?, ?)",
                            (
                                evicted_pos,
                                json.dumps(
                                    list(evicted_tokens),
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ),
                            ),
                        )
                        spilled.add(evicted_pos)
                if already_stored:
                    spilled.add(position)

            def cache_get(position: int) -> frozenset[str]:
                cached = token_cache.get(position)
                if cached is not None:
                    token_cache.move_to_end(position)
                    return cached
                raw_tokens = ensure_db().execute(
                    "SELECT tokens FROM spilled_tokens WHERE position=?",
                    (position,),
                ).fetchone()[0]
                loaded = frozenset(json.loads(raw_tokens))
                cache_put(position, loaded, already_stored=True)
                return loaded

            prepared = iter_prepared_near(
                records, lambda rec: record_text(rec, selected_scope),
                record_ids, parent, workers, use_parallel=(lsh is not None),
            )

            for index, digest, value, pre_tokens, pre_sig in prepared:
                if value is None or digest is None:
                    unscannable += 1
                    continue
                representative: int | None = None
                if exact_mem is not None:
                    bucket = exact_mem.get(digest)
                    if bucket is not None:
                        for pos, norm_val in bucket:
                            if norm_val == value:
                                representative = pos
                                break
                else:
                    found = ensure_db().execute(
                        "SELECT position FROM representatives WHERE digest=? AND normalized=? LIMIT 1",
                        (digest, value),
                    ).fetchone()
                    if found is not None:
                        representative = found[0]
                if representative is not None:
                    parent[root(index)] = root(representative)
                    matches[(representative, index)] = (1.0, "exact")
                    continue
                tokens = pre_tokens if pre_tokens is not None else _shingles(value)
                if lsh is None:
                    token_key = json.dumps(
                        sorted(tokens), ensure_ascii=False, separators=(",", ":")
                    )
                    if exact_mem is not None and token_key_mem is not None:
                        other = token_key_mem.get(token_key)
                        if other is not None:
                            parent[root(index)] = root(other)
                            matches[(other, index)] = (1.0, "near")
                        else:
                            token_key_mem[token_key] = index
                        exact_mem.setdefault(digest, []).append((index, value))
                        exact_mem_count += 1
                        exact_mem_bytes += len(value) + len(token_key)
                        if (
                            exact_mem_count >= _EXACT_CACHE_MAX_ITEMS
                            or exact_mem_bytes >= _EXACT_CACHE_MAX_BYTES
                        ):
                            spill_exact_mem()
                    else:
                        conn = ensure_db()
                        found = conn.execute(
                            "SELECT position FROM representatives WHERE tokens=? LIMIT 1",
                            (token_key,),
                        ).fetchone()
                        if found is not None:
                            other = found[0]
                            parent[root(index)] = root(other)
                            matches[(other, index)] = (1.0, "near")
                        conn.execute(
                            "INSERT INTO representatives VALUES (?, ?, ?, ?)",
                            (index, digest, value, token_key),
                        )
                else:
                    signature = pre_sig if pre_sig is not None else encoder.compute(tokens)
                    candidates = sorted(lsh.query(signature))
                    candidate_count += len(candidates)
                    n_tokens = len(tokens)
                    has_spilled = bool(spilled)
                    for other in candidates:
                        candidate_tokens = (
                            cache_get(other) if has_spilled else token_cache[other]
                        )
                        n_other = len(candidate_tokens)
                        if not n_tokens and not n_other:
                            score = 1.0
                        else:
                            # Quick cardinality upper bound before computing intersection.
                            lo = n_tokens if n_tokens < n_other else n_other
                            hi = n_other if n_tokens < n_other else n_tokens
                            if hi and (lo / hi) < threshold:
                                continue
                            inter = len(tokens & candidate_tokens)
                            union = n_tokens + n_other - inter
                            score = inter / union if union else 1.0
                        if score >= threshold:
                            parent[root(index)] = root(other)
                            matches[(other, index)] = (round(score, 4), "near")
                    lsh.insert(index, signature)
                    if exact_mem is not None:
                        exact_mem.setdefault(digest, []).append((index, value))
                        exact_mem_count += 1
                        exact_mem_bytes += len(value)
                        if (
                            exact_mem_count >= _EXACT_CACHE_MAX_ITEMS
                            or exact_mem_bytes >= _EXACT_CACHE_MAX_BYTES
                        ):
                            spill_exact_mem()
                    else:
                        ensure_db().execute(
                            "INSERT INTO representatives VALUES (?, ?, ?, NULL)",
                            (index, digest, value),
                        )
                    cache_put(index, tokens)
        finally:
            if connection is not None:
                connection.close()
    groups: dict[int, list[int]] = defaultdict(list)
    matched_indexes = {index for pair in matches for index in pair}
    for index in sorted(matched_indexes):
        groups[root(index)].append(index)
    matched_pairs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (left, right), (score, match) in sorted(matches.items()):
        matched_pairs[root(left)].append(
            {
                "a": record_ids[left],
                "b": record_ids[right],
                "similarity": score,
                "match": match,
            }
        )
    result = []
    for members in sorted(groups.values(), key=lambda items: items[0]):
        if len(members) > 1:
            result.append(
                {
                    "group_id": f"g{len(result) + 1}",
                    "record_ids": [record_ids[i] for i in members],
                    "pairs": matched_pairs[root(members[0])],
                }
            )
    if stats is not None:
        algorithm = (
            "exact-sha256+datasketch-minhash-lsh+jaccard"
            if lsh
            else "exact-sha256+exact-shingle-jaccard"
        )
        stats.update(
            {
                "read_count": len(record_ids),
                "scope": selected_scope.value,
                "algorithm": algorithm,
                "datasketch_version": version("datasketch"),
                "shingle_size": 5,
                "num_perm": 128,
                "lsh_bands": lsh.b if lsh else 0,
                "lsh_rows": lsh.r if lsh else 0,
                "normalization": "NFKC+casefold+whitespace",
                "unscannable_count": unscannable,
                "lsh_candidate_count": candidate_count,
                "exact_pair_count": sum(
                    match == "exact" for _, match in matches.values()
                ),
                "near_pair_count": sum(
                    match == "near" for _, match in matches.values()
                ),
            }
        )
    return result


def load_groups(path: str) -> list[dict[str, Any]]:
    return [item for _, item in iter_raw(path)]


def dedup_apply(
    records: list[DatasetRecord], groups: list[dict[str, Any]]
) -> tuple[list[DatasetRecord], list[dict[str, str]]]:
    order = {record.record_id: index for index, record in enumerate(records)}
    remove: set[str] = set()
    decisions = []
    for group in groups:
        ids = group.get("record_ids", [])
        if len(ids) < 2 or any(item not in order for item in ids):
            raise DataError(
                "invalid_groups", "Group references unknown or too few records"
            )
        keep = min(ids, key=lambda item: order[item])
        for item in ids:
            if item != keep:
                remove.add(item)
                decisions.append({"removed": item, "kept": keep})
    return [record for record in records if record.record_id not in remove], decisions


def dedup_apply_file(
    path: str,
    groups_path: str,
    output: str,
    requested: str | None,
    *,
    location_alias: str | None = None,
) -> dict[str, object]:
    alias = path if location_alias is None else location_alias
    with (
        replayable_input(path) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-apply-") as directory,
    ):
        source = source_format(replay, requested)
        index = DiskIndex(directory)
        try:
            index.conn.execute(
                "CREATE TABLE positions (position INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL)"
            )
            index.conn.execute("CREATE TABLE removed (id TEXT PRIMARY KEY)")
            index.conn.execute(
                "CREATE TABLE decisions (position INTEGER PRIMARY KEY, removed TEXT, kept TEXT)"
            )
            total = 0
            pos_batch: list[tuple[int, str]] = []
            for total, record in enumerate(
                read_records(replay, source, id_index=index, location_alias=alias), 1
            ):
                pos_batch.append((total, record.record_id))
                if len(pos_batch) >= 4096:
                    index.conn.executemany(
                        "INSERT INTO positions VALUES (?, ?)", pos_batch
                    )
                    pos_batch.clear()
            if pos_batch:
                index.conn.executemany("INSERT INTO positions VALUES (?, ?)", pos_batch)
                pos_batch.clear()

            decision_count = 0
            removed_batch: list[tuple[str]] = []
            decision_batch: list[tuple[int, str, str]] = []
            for location, group in iter_raw(groups_path):
                if not isinstance(group, dict) or not isinstance(
                    group.get("record_ids"), list
                ):
                    raise DataError(
                        "invalid_groups", "Group needs a record_ids array", location
                    )
                ids = group["record_ids"]
                if len(ids) < 2 or any(not isinstance(item, str) for item in ids):
                    raise DataError(
                        "invalid_groups",
                        "Group references unknown or too few records",
                        location,
                    )
                positions = [
                    index.conn.execute(
                        "SELECT position FROM positions WHERE id=?", (item,)
                    ).fetchone()
                    for item in ids
                ]
                if any(row is None for row in positions):
                    raise DataError(
                        "invalid_groups",
                        "Group references unknown or too few records",
                        location,
                    )
                kept = ids[min(range(len(ids)), key=lambda item: positions[item][0])]
                for item in ids:
                    if item != kept:
                        removed_batch.append((item,))
                        decision_count += 1
                        if decision_count <= 1000:
                            decision_batch.append((decision_count, item, kept))
                if len(removed_batch) >= 4096:
                    index.conn.executemany(
                        "INSERT OR IGNORE INTO removed VALUES (?)", removed_batch
                    )
                    removed_batch.clear()
            if removed_batch:
                index.conn.executemany(
                    "INSERT OR IGNORE INTO removed VALUES (?)", removed_batch
                )
            if decision_batch:
                index.conn.executemany(
                    "INSERT INTO decisions VALUES (?, ?, ?)", decision_batch
                )

            written = 0
            adapter = ADAPTERS[source]
            cursor = index.conn.execute(
                "SELECT p.position, p.id, (r.id IS NOT NULL) "
                "FROM positions p LEFT JOIN removed r ON r.id = p.id "
                "ORDER BY p.position"
            )
            with output_writer(
                output,
                storage_for(output, "auto", getattr(adapter, "storage_hint", None)),
            ) as writer:
                position = 0
                for position, record in enumerate(
                    read_records(
                        replay, source, check_duplicate_ids=False, location_alias=alias
                    ),
                    1,
                ):
                    row = cursor.fetchone()
                    if row is None or row[0] != position or row[1] != record.record_id:
                        raise DataError(
                            "input_changed",
                            "Input changed between selection and output passes",
                        )
                    if not row[2]:
                        writer.write(adapter.serialize(record))
                        written += 1
                if position != total:
                    raise DataError(
                        "input_changed",
                        "Input changed between selection and output passes",
                    )
            decisions = [
                {"removed": item, "kept": kept}
                for item, kept in index.conn.execute(
                    "SELECT removed, kept FROM decisions ORDER BY position"
                )
            ]
            return {
                "read_count": total,
                "written_count": written,
                "dropped_count": total - written,
                "drop_reasons": {"duplicate": total - written},
                "decision_count": decision_count,
                "decisions": decisions,
                "decisions_truncated": decision_count > len(decisions),
            }
        finally:
            index.close()


def dedup_file(
    path: str,
    output: str,
    requested: str | None = None,
    *,
    threshold: float = 0.8,
    scope: str = "conversation",
    groups_output: str | None = None,
    mode: str = "auto",
    workers: int = 1,
) -> dict[str, Any]:
    """Scan duplicate groups and immediately write deduplicated records in two passes."""
    scan_stats: dict[str, Any] = {}
    with (
        replayable_input(path) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-dedup-") as directory,
    ):
        source = source_format(replay, requested)
        index = DiskIndex(directory)
        try:
            groups = dedup_scan(
                read_records(replay, source, id_index=index, location_alias=path),
                threshold,
                scope=scope,
                stats=scan_stats,
                mode=mode,
                workers=workers,
            )
        finally:
            index.close()
        if groups_output:
            with output_writer(groups_output, "jsonl") as writer:
                for group in groups:
                    writer.write(group)

        removed_ids: set[str] = set()
        decisions: list[dict[str, str]] = []
        decision_count = 0
        for group in groups:
            ids = group["record_ids"]
            kept = ids[0]
            for item in ids[1:]:
                removed_ids.add(item)
                decision_count += 1
                if decision_count <= 1000:
                    decisions.append({"removed": item, "kept": kept})

        total = scan_stats["read_count"]
        adapter = ADAPTERS[source]
        written = 0
        seen = 0
        with output_writer(
            output,
            storage_for(output, "auto", getattr(adapter, "storage_hint", None)),
        ) as writer:
            for seen, record in enumerate(
                read_records(
                    replay, source, check_duplicate_ids=False, location_alias=path
                ),
                1,
            ):
                if record.record_id not in removed_ids:
                    writer.write(adapter.serialize(record))
                    written += 1
            if seen != total:
                raise DataError(
                    "input_changed",
                    "Input changed between selection and output passes",
                )
    summary: dict[str, Any] = {
        "group_count": len(groups),
        "threshold": threshold,
        "output": output,
        **scan_stats,
        "written_count": written,
        "dropped_count": total - written,
        "drop_reasons": {"duplicate": total - written},
        "decision_count": decision_count,
        "decisions": decisions,
        "decisions_truncated": decision_count > len(decisions),
    }
    if groups_output:
        summary["groups_output"] = groups_output
    return summary
