"""text stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import os
import os
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict
from contextlib import contextmanager
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datautil.pretrain.index import (
    extract,
    extract_single_text,
    is_single_text_column,
    normalize,
)
from datautil.pretrain.staged.jobs import job_path
from datautil.pretrain.staged.prepare import columns_for, validate_source
from datautil.pretrain.staged.types import EXTRACT_INDEX, MASK32, SIGNATURE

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


_ORIG_SIGNATURE = TextReader.signature

_HAS_PREAD = hasattr(os, "pread")

