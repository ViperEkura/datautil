"""Bounded MinHash updates with one reusable sketch per worker or index."""

from hashlib import sha1 as _sha1
from itertools import islice
import struct
from typing import Callable, Dict, Iterable, Optional
import zlib

import xxhash

from datasketch import MinHash
import numpy as np

_MERSENNE_PRIME = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)
_SHIFT61 = np.uint64(61)
_U32_MASK = 0xFFFFFFFF
_U32_16 = np.uint32(16)
_U32_13 = np.uint32(13)
_U32_C1 = np.uint32(0x85EBCA6B)
_U32_C2 = np.uint32(0xC2B2AE35)
_UNPACK_U32 = struct.Struct("<I").unpack_from
_INTERNAL_CHUNK = 512
_MAX_HASH_CACHE = 131072


def _fast_sha1_hash32(data: bytes) -> int:
    return _UNPACK_U32(_sha1(data).digest())[0]


def _fmix32_scalar(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _U32_MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _U32_MASK
    h ^= h >> 16
    return h


def _fast_sha1_fmix32(text: str) -> int:
    return _fmix32_scalar(_UNPACK_U32(_sha1(text.encode("utf-8")).digest())[0])


class MinHashEncoder:
    """Compute signatures without regenerating permutations for each record.

    Instances are local to one scan, index, or worker; they are not thread safe.
    ``compute`` returns borrowed mutable state, valid until the next call. Use
    ``digest`` or ``copy`` on the returned sketch when retaining a signature.
    """

    def __init__(
        self,
        *,
        num_perm: int = 128,
        seed: int = 1,
        scheme: str = "affine32",
        hashfunc: Optional[Callable[[bytes], int]] = None,
        batch_size: int = 1024,
        cache_hashes: Optional[bool] = None,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self._sketch = MinHash(
            num_perm=num_perm, seed=seed, scheme=scheme, hashfunc=hashfunc
        )
        self._scheme = scheme
        self._num_perm = num_perm
        self._custom_hashfunc = hashfunc
        self._is_default_sha1 = hashfunc is None
        self._is_crc32 = hashfunc is zlib.crc32
        self._is_xxh32 = hashfunc is xxhash.xxh32_intdigest
        self._cache_hashes = (
            (scheme == "affine32" and hashfunc is None)
            if cache_hashes is None
            else cache_hashes
        )
        self._hash_cache: Dict[str, int] = {}
        self._cache_full = False
        self._chunk = min(batch_size, _INTERNAL_CHUNK)
        self._buf_u64: Optional[np.ndarray] = None
        self._tmp_u64: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._buf_u32: Optional[np.ndarray] = None

    def _vectorized_fmix_u32(self, strings: list[str]) -> np.ndarray:
        if self._is_default_sha1:
            raw = b"".join(_sha1(s.encode("utf-8")).digest()[:4] for s in strings)
            hv = np.frombuffer(raw, dtype="<u4").copy()
        elif self._is_xxh32:
            hv = np.fromiter(
                map(xxhash.xxh32_intdigest, map(str.encode, strings)),
                dtype=np.uint32,
                count=len(strings),
            )
        else:
            hv = np.fromiter(
                map(zlib.crc32, map(str.encode, strings)),
                dtype=np.uint32,
                count=len(strings),
            )
        hv ^= hv >> _U32_16
        hv *= _U32_C1
        hv ^= hv >> _U32_13
        hv *= _U32_C2
        hv ^= hv >> _U32_16
        return hv

    def _fmix_hashes_u32(self, strings: list[str]) -> np.ndarray:
        n = len(strings)
        if not self._cache_hashes:
            return self._vectorized_fmix_u32(strings).reshape(-1, 1)

        cache = self._hash_cache
        # Fast C-level lookup path when all strings are already cached.
        try:
            return np.fromiter(
                map(cache.__getitem__, strings), dtype=np.uint32, count=n
            ).reshape(-1, 1)
        except KeyError:
            pass

        missing = [s for s in strings if s not in cache]
        n_miss = len(missing)
        if n_miss <= 16:
            hash_one = (
                _fast_sha1_fmix32
                if self._is_default_sha1
                else (lambda s: _fmix32_scalar(zlib.crc32(s.encode("utf-8"))))
            )
            if not self._cache_full:
                room = _MAX_HASH_CACHE - len(cache)
                if n_miss <= room:
                    for s in missing:
                        cache[s] = hash_one(s)
                    if len(cache) >= _MAX_HASH_CACHE:
                        self._cache_full = True
                    return np.fromiter(
                        map(cache.__getitem__, strings), dtype=np.uint32, count=n
                    ).reshape(-1, 1)
                for s in missing[:room]:
                    cache[s] = hash_one(s)
                self._cache_full = True
                local = {s: hash_one(s) for s in missing[room:]}
            else:
                local = {s: hash_one(s) for s in missing}
        else:
            hv_list = self._vectorized_fmix_u32(missing).tolist()
            if not self._cache_full:
                room = _MAX_HASH_CACHE - len(cache)
                if n_miss <= room:
                    cache.update(zip(missing, hv_list))
                    if len(cache) >= _MAX_HASH_CACHE:
                        self._cache_full = True
                    return np.fromiter(
                        map(cache.__getitem__, strings), dtype=np.uint32, count=n
                    ).reshape(-1, 1)
                cache.update(zip(missing[:room], hv_list[:room]))
                self._cache_full = True
                local = dict(zip(missing[room:], hv_list[room:]))
            else:
                local = dict(zip(missing, hv_list))

        cache_get = cache.get
        return np.fromiter(
            (v if (v := cache_get(s)) is not None else local[s] for s in strings),
            dtype=np.uint32,
            count=n,
        ).reshape(-1, 1)

    def _compute_legacy_fast(self, features: Iterable[str]) -> MinHash:
        sketch = self._sketch
        sketch.clear()
        if self._buf_u64 is None:
            self._buf_u64 = np.empty((self._chunk, self._num_perm), dtype=np.uint64)
            self._tmp_u64 = np.empty((self._chunk, self._num_perm), dtype=np.uint64)
            self._mask = np.empty((self._chunk, self._num_perm), dtype=np.bool_)
        a, b = sketch.permutations
        hv_min = sketch.hashvalues
        buf = self._buf_u64
        tmp = self._tmp_u64
        mask = self._mask
        chunk = self._chunk
        iterator = iter(features)
        with np.errstate(over="ignore"):
            while True:
                strings = list(islice(iterator, chunk))
                n = len(strings)
                if not n:
                    return sketch
                if self._is_crc32:
                    hv = np.fromiter(
                        map(zlib.crc32, map(str.encode, strings)),
                        dtype=np.uint64,
                        count=n,
                    ).reshape(-1, 1)
                else:
                    hv = np.fromiter(
                        map(_fast_sha1_hash32, map(str.encode, strings)),
                        dtype=np.uint64,
                        count=n,
                    ).reshape(-1, 1)
                b_view = buf[:n]
                t_view = tmp[:n]
                m_view = mask[:n]
                np.multiply(hv, a, out=b_view)
                np.add(b_view, b, out=b_view)
                np.bitwise_and(b_view, _MERSENNE_PRIME, out=t_view)
                np.right_shift(b_view, _SHIFT61, out=b_view)
                np.add(b_view, t_view, out=b_view)
                np.greater_equal(b_view, _MERSENNE_PRIME, out=m_view)
                np.subtract(b_view, _MERSENNE_PRIME, out=b_view, where=m_view)
                np.bitwise_and(b_view, _MAX_HASH, out=b_view)
                np.minimum(hv_min, b_view.min(axis=0), out=hv_min)

    def _compute_affine32_fast(self, features: Iterable[str]) -> MinHash:
        sketch = self._sketch
        sketch.clear()
        if self._buf_u32 is None:
            self._buf_u32 = np.empty((self._chunk, self._num_perm), dtype=np.uint32)
        a, b = sketch.permutations
        hv_min = sketch.hashvalues
        buf = self._buf_u32
        chunk = self._chunk
        iterator = iter(features)
        with np.errstate(over="ignore"):
            while True:
                strings = list(islice(iterator, chunk))
                n = len(strings)
                if not n:
                    return sketch
                hv = self._fmix_hashes_u32(strings)
                v = buf[:n]
                np.multiply(hv, a, out=v)
                np.add(v, b, out=v)
                np.minimum(hv_min, v.min(axis=0), out=hv_min)

    def compute(self, features: Iterable[str]) -> MinHash:
        # Preserve mocked/wrapped update_batch calls (e.g. unit tests) and non-CPU paths.
        if (
            "update_batch" not in self._sketch.__dict__
            and getattr(self._sketch, "_gpu_mode", "disable") == "disable"
            and (self._is_default_sha1 or self._is_crc32 or self._is_xxh32)
        ):
            if self._scheme == "legacy":
                return self._compute_legacy_fast(features)
            if self._scheme == "affine32":
                return self._compute_affine32_fast(features)

        self._sketch.clear()
        iterator = iter(features)
        encode = str.encode
        batch_size = self.batch_size
        while True:
            batch = list(map(encode, islice(iterator, batch_size)))
            if not batch:
                return self._sketch
            self._sketch.update_batch(batch)
