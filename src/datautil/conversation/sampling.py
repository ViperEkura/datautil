from __future__ import annotations

import hashlib
import random
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from typing import Any

from datautil.common.errors import DataError
from datautil.common.index import DiskIndex
from datautil.common.storage import storage_for, iter_raw, output_writer
from datautil.conversation.formats import ADAPTERS
from datautil.conversation.model import DatasetRecord
from datautil.conversation.reader import read_records, replayable_input, source_format


def sample_records(
    records: list[DatasetRecord], count: int, seed: int = 42
) -> list[DatasetRecord]:
    if count < 0:
        raise DataError("invalid_argument", "count must be non-negative")
    randomizer = random.Random(seed)
    chosen = set(randomizer.sample(range(len(records)), min(count, len(records))))
    return [record for index, record in enumerate(records) if index in chosen]


def split_records(
    records: list[DatasetRecord],
    ratio: float = 0.1,
    seed: int = 42,
    groups: list[dict[str, Any]] | None = None,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    if not 0 < ratio < 1:
        raise DataError("invalid_argument", "test ratio must be between 0 and 1")
    ids = {record.record_id for record in records}
    parent = {item: item for item in ids}

    def root(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for group in groups or []:
        members = group.get("record_ids", [])
        if any(item not in ids for item in members):
            raise DataError("invalid_groups", "Group references an unknown record")
        for item in members[1:]:
            parent[root(item)] = root(members[0])
    blocks: dict[str, list[str]] = defaultdict(list)
    for record in records:
        blocks[root(record.record_id)].append(record.record_id)
    chunks = list(blocks.values())
    random.Random(seed).shuffle(chunks)
    target = (
        max(1, min(len(records) - 1, round(len(records) * ratio)))
        if len(records) >= 2
        else 0
    )
    test_ids: set[str] = set()
    for chunk in chunks:
        if len(test_ids) < target and abs(len(test_ids) + len(chunk) - target) <= abs(
            len(test_ids) - target
        ):
            test_ids.update(chunk)
    return (
        [record for record in records if record.record_id not in test_ids],
        [record for record in records if record.record_id in test_ids],
    )


class GroupIndex(DiskIndex):
    def __init__(self, directory: str, *, memory_limit: int = 200_000) -> None:
        super().__init__(directory, memory_limit=memory_limit)
        self._parent: dict[str, str] = {}
        self._split_tables_ready = False

    def ensure_split_tables(self) -> None:
        if self._split_tables_ready:
            return
        self.flush_to_disk()
        self.conn.execute(
            "CREATE TABLE parent (id TEXT PRIMARY KEY, parent TEXT NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE records (position INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, component TEXT NOT NULL)"
        )
        self._split_tables_ready = True

    def find(self, item: str) -> str:
        parent = self._parent
        if item not in parent:
            parent[item] = item
            return item
        root = item
        while parent[root] != root:
            root = parent[root]
        current = item
        while parent[current] != root:
            nxt = parent[current]
            parent[current] = root
            current = nxt
        return root

    def load_groups(self, path: str) -> None:
        for location, group in iter_raw(path):
            if not isinstance(group, dict) or not isinstance(
                group.get("record_ids"), list
            ):
                raise DataError(
                    "invalid_groups", "Group needs a record_ids array", location
                )
            ids = group["record_ids"]
            if not ids:
                continue
            if any(not isinstance(item, str) for item in ids):
                raise DataError(
                    "invalid_groups", "Group record IDs must be strings", location
                )
            first = self.find(ids[0])
            for item in ids[1:]:
                other = self.find(item)
                if other != first:
                    self._parent[other] = first

    def component(self, record_id: str) -> str:
        return self.find(record_id) if record_id in self._parent else record_id

    def check_group_ids(self) -> None:
        if not self._parent:
            return
        if self._seen is not None:
            seen = self._seen
            for item in self._parent:
                if item not in seen:
                    raise DataError(
                        "invalid_groups", f"Group references unknown record {item!r}"
                    )
            return
        self.ensure_split_tables()
        self.conn.executemany(
            "INSERT INTO parent VALUES (?, ?)", self._parent.items()
        )
        unknown = self.conn.execute(
            "SELECT parent.id FROM parent LEFT JOIN seen ON seen.id=parent.id WHERE seen.id IS NULL LIMIT 1"
        ).fetchone()
        if unknown:
            raise DataError(
                "invalid_groups", f"Group references unknown record {unknown[0]!r}"
            )


def sample_file(
    path: str, output: str, requested: str | None, count: int, seed: int
) -> dict[str, int]:
    if count < 0:
        raise DataError("invalid_argument", "count must be non-negative")
    with (
        replayable_input(path) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-sample-") as directory,
    ):
        source = source_format(replay, requested)
        index = DiskIndex(directory)
        try:
            total = sum(
                1
                for _ in read_records(
                    replay, source, id_index=index, location_alias=path
                )
            )
        finally:
            index.close()
        selected_count = min(count, total)
        selected = (
            set(random.Random(seed).sample(range(total), selected_count))
            if selected_count < total
            else None
        )
        seen = 0
        adapter = ADAPTERS[source]
        input_container = storage_for(
            replay, "auto", getattr(adapter, "storage_hint", None)
        )
        with output_writer(
            output,
            storage_for(output, "auto", getattr(adapter, "storage_hint", None)),
        ) as writer:
            for seen, (location, raw) in enumerate(
                iter_raw(replay, input_container),
                1,
            ):
                if selected is None or seen - 1 in selected:
                    if path == "-" and location.startswith(replay):
                        location = path + location[len(replay) :]
                    writer.write(adapter.serialize(adapter.parse(raw, location)))
            if seen != total:
                raise DataError(
                    "input_changed", "Input changed between selection and output passes"
                )
        return {
            "read_count": total,
            "written_count": selected_count,
            "dropped_count": total - selected_count,
            "drop_reasons": {"unsampled": total - selected_count},
            "seed": seed,
        }


def split_file(
    path: str,
    train_path: str,
    test_path: str,
    requested: str | None,
    ratio: float,
    seed: int,
    groups_path: str | None,
) -> dict[str, int]:
    if not 0 < ratio < 1:
        raise DataError("invalid_argument", "test ratio must be between 0 and 1")
    if train_path == test_path:
        raise DataError("invalid_argument", "Train and test output paths must differ")
    with (
        replayable_input(path) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-split-") as directory,
    ):
        source = source_format(replay, requested)
        index = GroupIndex(directory)
        try:
            if groups_path:
                index.load_groups(groups_path)
            total = 0
            mem_records: list[tuple[int, str, str]] | None = []
            rec_batch: list[tuple[int, str, str]] = []
            mem_limit = index._memory_limit
            for total, record in enumerate(
                read_records(replay, source, id_index=index, location_alias=path), 1
            ):
                entry = (total, record.record_id, index.component(record.record_id))
                if mem_records is not None:
                    mem_records.append(entry)
                    if len(mem_records) >= mem_limit:
                        index.ensure_split_tables()
                        index.conn.executemany(
                            "INSERT INTO records VALUES (?, ?, ?)", mem_records
                        )
                        mem_records = None
                else:
                    rec_batch.append(entry)
                    if len(rec_batch) >= 4096:
                        index.conn.executemany(
                            "INSERT INTO records VALUES (?, ?, ?)", rec_batch
                        )
                        rec_batch.clear()
            if rec_batch:
                index.conn.executemany(
                    "INSERT INTO records VALUES (?, ?, ?)", rec_batch
                )
                rec_batch.clear()
            index.check_group_ids()

            target = max(1, min(total - 1, round(total * ratio))) if total >= 2 else 0
            train_count = test_count = 0
            adapter = ADAPTERS[source]

            if mem_records is not None:
                comp_info: dict[str, list[int]] = {}
                for pos, _rid, comp in mem_records:
                    item = comp_info.get(comp)
                    if item is None:
                        comp_info[comp] = [pos, 1]
                    else:
                        item[1] += 1
                blake2b = hashlib.blake2b
                prefix = f"{seed}:"
                ranked = [
                    (
                        blake2b(f"{prefix}{first_pos}".encode(), digest_size=16).digest(),
                        first_pos,
                        comp,
                        size,
                    )
                    for comp, (first_pos, size) in comp_info.items()
                ]
                ranked.sort()
                selected_comps: set[str] = set()
                selected_count = 0
                for _score, _first_pos, comp, size in ranked:
                    if selected_count < target and abs(
                        selected_count + size - target
                    ) <= abs(selected_count - target):
                        selected_comps.add(comp)
                        selected_count += size

                with ExitStack() as stack:
                    hint = getattr(adapter, "storage_hint", None)
                    train = stack.enter_context(
                        output_writer(
                            train_path, storage_for(train_path, "auto", hint)
                        )
                    )
                    test = stack.enter_context(
                        output_writer(test_path, storage_for(test_path, "auto", hint))
                    )
                    for position, record in enumerate(
                        read_records(
                            replay,
                            source,
                            check_duplicate_ids=False,
                            location_alias=path,
                        ),
                        1,
                    ):
                        if position > total:
                            raise DataError(
                                "input_changed",
                                "Input changed between selection and output passes",
                            )
                        exp_pos, exp_id, comp = mem_records[position - 1]
                        if exp_pos != position or exp_id != record.record_id:
                            raise DataError(
                                "input_changed",
                                "Input changed between selection and output passes",
                            )
                        if comp in selected_comps:
                            test.write(adapter.serialize(record))
                            test_count += 1
                        else:
                            train.write(adapter.serialize(record))
                            train_count += 1
            else:
                index.conn.execute(
                    "CREATE TABLE components (id TEXT PRIMARY KEY, first_position INTEGER, size INTEGER, score BLOB)"
                )
                index.conn.create_function(
                    "selection_score",
                    1,
                    lambda position: hashlib.blake2b(
                        f"{seed}:{position}".encode(), digest_size=16
                    ).digest(),
                )
                index.conn.execute(
                    "INSERT INTO components SELECT component, MIN(position), COUNT(*), selection_score(MIN(position)) FROM records GROUP BY component"
                )
                index.conn.execute("CREATE TABLE selected (id TEXT PRIMARY KEY)")
                selected_count = 0
                selected_batch: list[tuple[str]] = []
                for component, size in index.conn.execute(
                    "SELECT id, size FROM components ORDER BY score, first_position"
                ):
                    if selected_count < target and abs(
                        selected_count + size - target
                    ) <= abs(selected_count - target):
                        selected_batch.append((component,))
                        selected_count += size
                if selected_batch:
                    index.conn.executemany(
                        "INSERT INTO selected VALUES (?)", selected_batch
                    )
                cursor = index.conn.execute(
                    "SELECT r.position, r.id, (s.id IS NOT NULL) "
                    "FROM records r LEFT JOIN selected s ON s.id = r.component "
                    "ORDER BY r.position"
                )
                with ExitStack() as stack:
                    hint = getattr(adapter, "storage_hint", None)
                    train = stack.enter_context(
                        output_writer(
                            train_path, storage_for(train_path, "auto", hint)
                        )
                    )
                    test = stack.enter_context(
                        output_writer(test_path, storage_for(test_path, "auto", hint))
                    )
                    for position, record in enumerate(
                        read_records(
                            replay,
                            source,
                            check_duplicate_ids=False,
                            location_alias=path,
                        ),
                        1,
                    ):
                        row = cursor.fetchone()
                        if row is None or row[0] != position or row[1] != record.record_id:
                            raise DataError(
                                "input_changed",
                                "Input changed between selection and output passes",
                            )
                        if row[2]:
                            test.write(adapter.serialize(record))
                            test_count += 1
                        else:
                            train.write(adapter.serialize(record))
                            train_count += 1
            if train_count + test_count != total:
                raise DataError(
                    "input_changed", "Input changed between selection and output passes"
                )
            return {
                "read_count": total,
                "written_count": train_count + test_count,
                "dropped_count": total - train_count - test_count,
                "drop_reasons": {},
                "train_count": train_count,
                "test_count": test_count,
                "seed": seed,
            }
        finally:
            index.close()
