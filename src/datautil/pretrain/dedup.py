"""Disk-backed exact and MinHash candidate indexes for document text."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
import zlib
from collections import OrderedDict
from dataclasses import dataclass

from datasketch import MinHashLSH

from datautil.common.errors import DataError
from datautil.common.minhash import MinHashEncoder

_TOKEN_CACHE_MAX_ITEMS = 8192
_TOKEN_CACHE_MAX_SHINGLES = 1_500_000
_FMT_NL = b"\x01"
_FMT_JSON = b"\x02"


def _encode_tokens(sorted_tokens: list[str], has_newline: bool) -> bytes:
    if not has_newline:
        return _FMT_NL + "\n".join(sorted_tokens).encode("utf-8")
    return _FMT_JSON + json.dumps(
        sorted_tokens, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _decode_tokens(payload: bytes) -> frozenset[str]:
    raw = zlib.decompress(payload)
    if raw[:1] == _FMT_NL:
        text = raw[1:].decode("utf-8")
        return frozenset(text.split("\n")) if text else frozenset()
    if raw[:1] == _FMT_JSON:
        return frozenset(json.loads(raw[1:]))
    return frozenset(json.loads(raw))


@dataclass(frozen=True)
class Match:
    kept_id: str
    similarity: float
    kind: str


class DocumentDedupIndex:
    def __init__(
        self,
        connection: sqlite3.Connection,
        threshold: float = 0.8,
        shingle_size: int = 5,
        max_candidates: int = 10000,
        normalization: str = "nfkc",
    ) -> None:
        if not 0 < threshold <= 1 or shingle_size < 1 or max_candidates < 1:
            raise DataError(
                "invalid_dedup",
                "threshold must be in (0, 1], and shingle_size/max_candidates must be positive",
            )
        if normalization not in {"nfkc", "nfkc_casefold", "none"}:
            raise DataError(
                "invalid_dedup", "normalization must be nfkc, nfkc_casefold, or none"
            )
        self.connection = connection
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.max_candidates = max_candidates
        self.normalization = normalization
        if threshold < 1:
            try:
                layout = MinHashLSH(threshold=threshold, num_perm=128)
                self.bands, self.rows = layout.b, layout.r
            except ValueError as exc:
                raise DataError("invalid_dedup", str(exc)) from exc
            placeholders = ",".join(["(?,?)"] * self.bands)
            self._bucket_query = (
                "SELECT DISTINCT entry_id FROM dedup_buckets "
                f"WHERE scope=? AND (band, signature) IN (VALUES {placeholders}) "
                f"LIMIT {self.max_candidates + 1}"
            )
        else:
            self.bands = self.rows = 0
            self._bucket_query = ""
        self.encoder = MinHashEncoder(num_perm=128, seed=1) if threshold < 1 else None
        connection.execute(
            "CREATE TABLE dedup_entries (entry_id INTEGER PRIMARY KEY, scope TEXT NOT NULL, "
            "owner_id TEXT NOT NULL, digest BLOB NOT NULL, normalized_bytes INTEGER NOT NULL, "
            "token_digest BLOB, tokens BLOB)"
        )
        connection.execute("CREATE INDEX dedup_exact ON dedup_entries (scope, digest)")
        if threshold == 1:
            connection.execute(
                "CREATE INDEX dedup_tokens ON dedup_entries (scope, token_digest)"
            )
        else:
            connection.execute(
                "CREATE TABLE dedup_buckets (scope TEXT NOT NULL, band INTEGER NOT NULL, "
                "signature BLOB NOT NULL, entry_id INTEGER NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX dedup_bucket_lookup ON dedup_buckets (scope, band, signature)"
            )
            connection.execute(
                "CREATE INDEX dedup_bucket_entry ON dedup_buckets (entry_id)"
            )
        self.candidate_count = 0
        self.exact_count = 0
        self.near_count = 0
        self._token_cache: OrderedDict[int, tuple[str, frozenset[str]]] = OrderedDict()
        self._cached_shingles = 0
        self._pending_entry_ids: list[int] | None = None

    def begin_record(self) -> None:
        self._pending_entry_ids = []

    def finish_record(self, keep: bool) -> None:
        pending = self._pending_entry_ids
        self._pending_entry_ids = None
        if not keep and pending:
            placeholders = ",".join(["?"] * len(pending))
            self.connection.execute(
                f"DELETE FROM dedup_entries WHERE entry_id IN ({placeholders})",
                pending,
            )
            if self.threshold < 1:
                self.connection.execute(
                    f"DELETE FROM dedup_buckets WHERE entry_id IN ({placeholders})",
                    pending,
                )
            for entry_id in pending:
                removed = self._token_cache.pop(entry_id, None)
                if removed is not None:
                    self._cached_shingles -= len(removed[1])

    def _cache_put(self, entry_id: int, owner_id: str, tokens: frozenset[str]) -> None:
        existing = self._token_cache.pop(entry_id, None)
        if existing is not None:
            self._cached_shingles -= len(existing[1])
        self._token_cache[entry_id] = (owner_id, tokens)
        self._cached_shingles += len(tokens)
        while len(self._token_cache) > _TOKEN_CACHE_MAX_ITEMS or (
            self._cached_shingles > _TOKEN_CACHE_MAX_SHINGLES
            and len(self._token_cache) > 1
        ):
            _, (_, evicted) = self._token_cache.popitem(last=False)
            self._cached_shingles -= len(evicted)

    def _load_candidates(
        self, candidate_ids: list[int]
    ) -> dict[int, tuple[str, frozenset[str]]]:
        result: dict[int, tuple[str, frozenset[str]]] = {}
        missing: list[int] = []
        cache = self._token_cache
        for entry_id in candidate_ids:
            cached = cache.get(entry_id)
            if cached is not None:
                cache.move_to_end(entry_id)
                result[entry_id] = cached
            else:
                missing.append(entry_id)
        if missing:
            for start in range(0, len(missing), 500):
                chunk = missing[start : start + 500]
                placeholders = ",".join(["?"] * len(chunk))
                for entry_id, owner_id, raw_tokens in self.connection.execute(
                    f"SELECT entry_id, owner_id, tokens FROM dedup_entries WHERE entry_id IN ({placeholders})",
                    chunk,
                ):
                    loaded = _decode_tokens(raw_tokens)
                    item = (owner_id, loaded)
                    result[entry_id] = item
                    self._cache_put(entry_id, owner_id, loaded)
        return result

    def normalize(self, text: str) -> str:
        if self.normalization == "none":
            return text
        value = unicodedata.normalize("NFKC", text)
        if self.normalization == "nfkc_casefold":
            value = value.casefold()
        return " ".join(value.split())

    def _tokens(self, text: str) -> set[str]:
        size = self.shingle_size
        n = len(text)
        if n <= size:
            return {text}
        return {text[index : index + size] for index in range(n - size + 1)}

    def check_or_add(self, text: str, scope: str, owner_id: str) -> Match | None:
        normalized = self.normalize(text)
        normalized_bytes = normalized.encode("utf-8")
        digest = hashlib.sha256(normalized_bytes).digest()
        row = self.connection.execute(
            "SELECT owner_id FROM dedup_entries WHERE scope=? AND digest=? "
            "AND normalized_bytes=? LIMIT 1",
            (scope, digest, len(normalized_bytes)),
        ).fetchone()
        if row is not None:
            self.exact_count += 1
            return Match(row[0], 1.0, "exact")
        tokens = self._tokens(normalized)
        has_nl = self.normalization == "none" and "\n" in normalized
        if self.threshold == 1:
            encoded_tokens = _encode_tokens(sorted(tokens), has_nl)
            token_digest = hashlib.sha256(encoded_tokens).digest()
            row = self.connection.execute(
                "SELECT owner_id FROM dedup_entries WHERE scope=? AND token_digest=? LIMIT 1",
                (scope, token_digest),
            ).fetchone()
            if row is not None:
                self.near_count += 1
                return Match(row[0], 1.0, "near")
            cursor = self.connection.execute(
                "INSERT INTO dedup_entries (scope, owner_id, digest, normalized_bytes, "
                "token_digest, tokens) VALUES (?, ?, ?, ?, ?, NULL)",
                (scope, owner_id, digest, len(normalized_bytes), token_digest),
            )
            if self._pending_entry_ids is not None:
                self._pending_entry_ids.append(cursor.lastrowid)
            return None

        token_frozen = frozenset(tokens)
        signature = self.encoder.compute(token_frozen)
        hv = signature.hashvalues
        rows = self.rows
        bands = self.bands
        segments = [
            hv[band * rows : (band + 1) * rows].tobytes() for band in range(bands)
        ]
        params: list[object] = [scope]
        for band, segment in enumerate(segments):
            params.append(band)
            params.append(segment)
        found_ids = [
            entry_id
            for (entry_id,) in self.connection.execute(self._bucket_query, params)
        ]
        if len(found_ids) > self.max_candidates:
            raise DataError(
                "dedup_candidate_limit",
                f"More than {self.max_candidates} candidates for {owner_id!r}; increase max_candidates",
            )
        self.candidate_count += len(found_ids)
        if found_ids:
            found_ids.sort()
            loaded = self._load_candidates(found_ids)
            n_tokens = len(token_frozen)
            threshold = self.threshold
            for entry_id in found_ids:
                cand_owner, other = loaded[entry_id]
                n_other = len(other)
                if not n_tokens and not n_other:
                    similarity = 1.0
                else:
                    lo = n_tokens if n_tokens < n_other else n_other
                    hi = n_other if n_tokens < n_other else n_tokens
                    if hi and (lo / hi) < threshold:
                        continue
                    inter = len(token_frozen & other)
                    union = n_tokens + n_other - inter
                    similarity = inter / union if union else 1.0
                if similarity >= threshold:
                    self.near_count += 1
                    return Match(cand_owner, round(similarity, 4), "near")

        encoded_tokens = _encode_tokens(sorted(token_frozen), has_nl)
        cursor = self.connection.execute(
            "INSERT INTO dedup_entries (scope, owner_id, digest, normalized_bytes, "
            "token_digest, tokens) VALUES (?, ?, ?, ?, NULL, ?)",
            (
                scope,
                owner_id,
                digest,
                len(normalized_bytes),
                zlib.compress(encoded_tokens, level=1),
            ),
        )
        entry_id = cursor.lastrowid
        if self._pending_entry_ids is not None:
            self._pending_entry_ids.append(entry_id)
        self.connection.executemany(
            "INSERT INTO dedup_buckets VALUES (?, ?, ?, ?)",
            [(scope, band, segment, entry_id) for band, segment in enumerate(segments)],
        )
        self._cache_put(entry_id, owner_id, token_frozen)
        return None
