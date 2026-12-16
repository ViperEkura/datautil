"""Benchmark decontamination for conversation datasets.

Protected evaluation references are indexed by three SHA-256 fingerprints (raw,
NFKC+casefold normalized, alphanumeric-only) and by configurable fixed-width
shingles over the alphanumeric form. Training messages that match any
fingerprint are removed and reported. This is surface-overlap protection; it
does not catch paraphrases or translated copies.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from datautil.common.errors import DataError
from datautil.common.hashing import file_sha256
from datautil.common.storage import storage_for, output_writer
from datautil.conversation.formats import ADAPTERS
from datautil.conversation.model import DatasetRecord
from datautil.conversation.reader import read_records, replayable_input, source_format
from datautil.conversation.text import normalize_text

REFERENCE_SUFFIXES = frozenset({".json", ".jsonl", ".ndjson", ".parquet", ".txt"})
_HASH_BASE = 0x9E3779B185EBCA87
_MASK = (1 << 64) - 1
_EXCERPT_CHARS = 160


def _alnum(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in normalized if char.isalnum())


def _sha256(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).digest()


def _window_hashes(text: str, width: int) -> Iterator[int]:
    """Yield rolling 64-bit hashes for every ``width``-character window."""
    length = len(text)
    if length < width:
        return
    first = 0
    for index in range(width):
        first = (first * _HASH_BASE + (ord(text[index]) + 1)) & _MASK
    yield first
    power = pow(_HASH_BASE, width - 1, 1 << 64)
    current = first
    for index in range(width, length):
        outgoing = ord(text[index - width]) + 1
        incoming = ord(text[index]) + 1
        current = ((current - outgoing * power) * _HASH_BASE + incoming) & _MASK
        yield current


def _iter_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_strings(item)


def _read_reference_texts(path: Path) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    line = line.strip()
                    if line:
                        yield line
        except OSError as exc:
            raise DataError("invalid_reference", str(exc), str(path)) from exc
        return
    if suffix in {".jsonl", ".ndjson"}:
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for number, line in enumerate(stream, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise DataError(
                            "invalid_reference",
                            f"Malformed JSON on line {number}: {exc}",
                            str(path),
                        ) from exc
                    yield from _iter_strings(value)
        except OSError as exc:
            raise DataError("invalid_reference", str(exc), str(path)) from exc
        return
    if suffix == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataError("invalid_reference", str(exc), str(path)) from exc
        yield from _iter_strings(value)
        return
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise DataError(
                "invalid_reference",
                "Reading Parquet references needs pyarrow",
                str(path),
            ) from exc
        try:
            table = parquet.read_table(str(path))
        except Exception as exc:  # pyarrow raises several error types
            raise DataError("invalid_reference", str(exc), str(path)) from exc
        for batch in table.to_batches():
            for row in batch.to_pylist():
                yield from _iter_strings(row)
        return
    raise DataError(
        "invalid_reference",
        f"Unsupported reference file suffix {suffix!r}",
        str(path),
    )


def collect_reference_files(references: Sequence[str]) -> list[tuple[str, Path]]:
    """Expand reference paths into ``(benchmark, path)`` pairs in stable order."""
    collected: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for raw in references:
        path = Path(raw)
        if not path.exists():
            raise DataError("invalid_argument", f"Reference path does not exist: {raw}")
        if path.is_dir():
            files = sorted(
                item
                for item in path.rglob("*")
                if item.is_file()
                and item.suffix.lower() in REFERENCE_SUFFIXES
                and not item.name.startswith((".", "_"))
            )
            if not files:
                raise DataError(
                    "invalid_argument",
                    f"Reference directory has no supported files: {raw}",
                )
            for item in files:
                resolved = item.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                benchmark = item.relative_to(path).with_suffix("").as_posix()
                collected.append((benchmark, item))
        else:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            collected.append((path.stem, path))
    return collected


@dataclass
class ReferenceIndex:
    window_chars: int
    min_chars: int
    hashes: dict[bytes, str] = field(default_factory=dict)
    windows: dict[int, str] = field(default_factory=dict)
    files: list[dict[str, Any]] = field(default_factory=list)
    benchmarks: list[str] = field(default_factory=list)

    def add_text(self, benchmark: str, text: str) -> None:
        text = text.strip()
        if len(text) < self.min_chars:
            return
        for value in (text, normalize_text(text), _alnum(text)):
            self.hashes.setdefault(_sha256(value), benchmark)
        alnum = _alnum(text)
        if len(alnum) >= self.window_chars:
            for window_hash in _window_hashes(alnum, self.window_chars):
                self.windows.setdefault(window_hash, benchmark)

    def match(self, text: str) -> tuple[str, str] | None:
        """Return ``(benchmark, kind)`` for the first matching fingerprint."""
        if not text.strip():
            return None
        raw = _sha256(text)
        benchmark = self.hashes.get(raw)
        if benchmark is not None:
            return benchmark, "exact"
        normalized = normalize_text(text)
        benchmark = self.hashes.get(_sha256(normalized))
        if benchmark is not None:
            return benchmark, "normalized"
        alnum = _alnum(normalized)
        benchmark = self.hashes.get(_sha256(alnum))
        if benchmark is not None:
            return benchmark, "alnum"
        if len(alnum) >= self.window_chars:
            for window_hash in _window_hashes(alnum, self.window_chars):
                benchmark = self.windows.get(window_hash)
                if benchmark is not None:
                    return benchmark, "window"
        return None


def build_reference_index(
    references: Sequence[str],
    *,
    window_chars: int = 64,
    min_chars: int = 8,
) -> ReferenceIndex:
    if type(window_chars) is not int or window_chars < 8:
        raise DataError("invalid_argument", "window must be an integer >= 8")
    if type(min_chars) is not int or min_chars < 1:
        raise DataError("invalid_argument", "min-reference-chars must be >= 1")
    if not references:
        raise DataError("invalid_argument", "At least one reference path is required")
    index = ReferenceIndex(window_chars=window_chars, min_chars=min_chars)
    for benchmark, path in collect_reference_files(references):
        if benchmark in index.benchmarks:
            raise DataError(
                "invalid_argument",
                f"Duplicate benchmark name {benchmark!r}; rename reference files",
                str(path),
            )
        index.benchmarks.append(benchmark)
        text_count = 0
        for text in _read_reference_texts(path):
            if len(text.strip()) < min_chars:
                continue
            text_count += 1
            index.add_text(benchmark, text)
        index.files.append(
            {
                "benchmark": benchmark,
                "path": str(path),
                "sha256": file_sha256(str(path)),
                "text_count": text_count,
            }
        )
    if not index.hashes and not index.windows:
        raise DataError(
            "invalid_argument",
            "Reference files produced no usable text; lower --min-reference-chars",
        )
    return index


def _segments(record: DatasetRecord) -> Iterator[tuple[int, str, str, str]]:
    for index, message in enumerate(record.conversation.messages):
        if message.content:
            yield index, message.role, "content", message.content
        if message.reasoning_content:
            yield index, message.role, "thinking", message.reasoning_content
        for call_index, call in enumerate(message.tool_calls):
            arguments = call.arguments
            if not arguments:
                continue
            if not isinstance(arguments, str):
                arguments = json.dumps(
                    arguments, ensure_ascii=False, sort_keys=True
                )
            yield (
                index,
                message.role,
                f"tool_call[{call_index}]",
                arguments,
            )


def scan_record(
    record: DatasetRecord, index: ReferenceIndex
) -> list[dict[str, Any]]:
    """Return one hit per matching message segment."""
    hits: list[dict[str, Any]] = []
    for message_index, role, part, text in _segments(record):
        matched = index.match(text)
        if matched is None:
            continue
        benchmark, kind = matched
        excerpt = " ".join(text.split())[:_EXCERPT_CHARS]
        hits.append(
            {
                "record_id": record.record_id,
                "benchmark": benchmark,
                "kind": kind,
                "message_index": message_index,
                "role": role,
                "part": part,
                "excerpt": excerpt,
            }
        )
    return hits


def decontaminate_file(
    input_path: str,
    output_path: str,
    references: Sequence[str],
    *,
    source: str | None = None,
    window_chars: int = 64,
    min_chars: int = 8,
    max_matches: int = 100,
) -> dict[str, Any]:
    """Remove records whose messages overlap protected references."""
    if type(max_matches) is not int or max_matches < 0:
        raise DataError("invalid_argument", "max-matches must be a nonnegative integer")
    index = build_reference_index(
        references, window_chars=window_chars, min_chars=min_chars
    )
    benchmark_hits: dict[str, int] = {name: 0 for name in index.benchmarks}
    kind_counts = {"exact": 0, "normalized": 0, "alnum": 0, "window": 0}
    matches: list[dict[str, Any]] = []
    match_count = 0
    read_count = 0
    written_count = 0
    removed_count = 0

    with replayable_input(input_path) as replay:
        resolved = source_format(replay, source)
        adapter = ADAPTERS[resolved]
        container = storage_for(
            output_path, "auto", getattr(adapter, "storage_hint", None)
        )
        with output_writer(output_path, container) as writer:
            for record in read_records(
                replay, resolved, location_alias=input_path
            ):
                read_count += 1
                hits = scan_record(record, index)
                if hits:
                    removed_count += 1
                    for hit in hits:
                        match_count += 1
                        benchmark_hits[hit["benchmark"]] = (
                            benchmark_hits.get(hit["benchmark"], 0) + 1
                        )
                        kind_counts[hit["kind"]] += 1
                        if len(matches) < max_matches:
                            matches.append(hit)
                    continue
                writer.write(adapter.serialize(record))
                written_count += 1

    return {
        "output": output_path,
        "references": {
            "window_chars": window_chars,
            "min_chars": min_chars,
            "files": index.files,
            "hash_count": len(index.hashes),
            "window_count": len(index.windows),
        },
        "read_count": read_count,
        "written_count": written_count,
        "dropped_count": removed_count,
        "drop_reasons": {"contamination": removed_count},
        "benchmark_hits": benchmark_hits,
        "kind_counts": kind_counts,
        "match_count": match_count,
        "matches": matches,
        "matches_truncated": match_count > len(matches),
    }
