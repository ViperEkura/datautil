"""Thread-safe append-only JSONL log and keyed disk cache primitives."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, TextIO


def resolve_shared_cache_dir(default_dir: Path) -> Path:
    """Return ``DATAUTIL_CACHE_DIR`` when configured so caches reuse across runs, else ``default_dir``."""
    raw = os.environ.get("DATAUTIL_CACHE_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return default_dir


class AppendOnlyJsonlLog:
    """Thread-safe append-only JSONL file with buffered flush and corrupted-line tolerance on read."""

    def __init__(
        self,
        path: Path | None,
        *,
        flush_every: int = 16,
        flush_interval: float = 0.5,
    ) -> None:
        self.path = path
        self.flush_every = max(1, int(flush_every))
        self.flush_interval = max(0.0, float(flush_interval))
        self._lock = threading.Lock()
        self._fp: TextIO | None = None
        self._pending_writes = 0
        self._last_flush = 0.0

    def clear(self) -> None:
        if self.path is not None and self.path.exists():
            self.path.unlink()

    def iter_items(self) -> Iterator[dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8", newline="\n") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj

    def open_append(self) -> None:
        if self.path is None or self._fp is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a", encoding="utf-8", newline="\n")
        self._pending_writes = 0
        self._last_flush = time.monotonic()

    def append(self, obj: dict[str, Any]) -> None:
        if self._fp is None:
            return
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with self._lock:
            if self._fp is None:
                return
            self._fp.write(line)
            self._pending_writes += 1
            now = time.monotonic()
            if self._pending_writes >= self.flush_every or (
                self.flush_interval > 0.0 and (now - self._last_flush) >= self.flush_interval
            ):
                self._fp.flush()
                self._pending_writes = 0
                self._last_flush = now

    def flush(self) -> None:
        with self._lock:
            if self._fp is not None and self._pending_writes > 0:
                self._fp.flush()
                self._pending_writes = 0
                self._last_flush = time.monotonic()

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.flush()
                self._fp.close()
                self._fp = None
                self._pending_writes = 0

    def __enter__(self) -> "AppendOnlyJsonlLog":
        self.open_append()
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        self.close()


class KeyedJsonlCache:
    """Thread-safe append-only JSONL key-value cache backed by ``AppendOnlyJsonlLog``."""

    def __init__(
        self,
        path: Path | None,
        *,
        key_field: str = "cache_key",
        validator: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self.path = path
        self.key_field = key_field
        self._validator = validator
        self._log = AppendOnlyJsonlLog(path)
        self.entries: dict[str, dict[str, Any]] = {}

    def load(self) -> dict[str, dict[str, Any]]:
        loaded: dict[str, dict[str, Any]] = {}
        for item in self._log.iter_items():
            key = item.get(self.key_field)
            if not isinstance(key, str) or not key:
                continue
            if self._validator is not None and not self._validator(item):
                continue
            loaded[key] = item
        self.entries = loaded
        return loaded

    def open_append(self) -> None:
        self._log.open_append()

    def put(self, entry: dict[str, Any]) -> None:
        self._log.append(entry)

    def close(self) -> None:
        self._log.close()

    def __enter__(self) -> "KeyedJsonlCache":
        self.load()
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        self.close()
