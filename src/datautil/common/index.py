from __future__ import annotations

import sqlite3
from pathlib import Path

_DEFAULT_MEMORY_LIMIT = 200_000


class DiskIndex:
    """Bounded-memory unique ID index that spills seamlessly to SQLite for large datasets."""

    def __init__(
        self,
        directory: str,
        *,
        cache_kib: int = 32768,
        memory_limit: int = _DEFAULT_MEMORY_LIMIT,
    ) -> None:
        self._directory = directory
        self._cache_kib = cache_kib
        self._memory_limit = memory_limit
        self._conn: sqlite3.Connection | None = None
        self._seen: dict[str, str | None] | None = {} if memory_limit > 0 else None
        if self._seen is None:
            _ = self.conn

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(Path(self._directory) / "index.sqlite3"))
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA locking_mode=EXCLUSIVE")
            conn.execute(f"PRAGMA cache_size=-{self._cache_kib}")
            conn.execute(
                "CREATE TABLE seen (id TEXT PRIMARY KEY, first_location TEXT)"
            )
            self._conn = conn
        return self._conn

    def flush_to_disk(self) -> None:
        if self._seen is None:
            return
        conn = self.conn
        if self._seen:
            conn.executemany("INSERT INTO seen VALUES (?, ?)", self._seen.items())
        self._seen = None

    def add_unique(self, record_id: str, location: str | None = None) -> bool:
        seen = self._seen
        if seen is not None:
            if record_id in seen:
                return False
            seen[record_id] = location
            if len(seen) >= self._memory_limit:
                self.flush_to_disk()
            return True
        try:
            self.conn.execute("INSERT INTO seen VALUES (?, ?)", (record_id, location))
            return True
        except sqlite3.IntegrityError:
            return False

    def first_location(self, record_id: str) -> str | None:
        seen = self._seen
        if seen is not None:
            return seen.get(record_id)
        row = self.conn.execute(
            "SELECT first_location FROM seen WHERE id=?", (record_id,)
        ).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        if self._seen is not None:
            self._seen.clear()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "DiskIndex":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()
