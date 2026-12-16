"""Shared dtypes and constants for the staged pretraining dedup pipeline."""

from __future__ import annotations

import os
import numpy as np

EXACT = np.dtype([("h0", "<u8"), ("h1", "<u8"), ("doc", "<u8")])

SIGNATURE = np.dtype([("doc", "<u8"), ("signature", "<u4", (128,))])

BUCKET = np.dtype([("domain", "<u2"), ("band", "<u2"), ("key", "<u8"), ("doc", "<u8")])

PAIR = np.dtype([("lose", "<u8"), ("keep", "<u8")])

PASSING = np.dtype([("lose", "<u8"), ("keep", "<u8"), ("agreement", "<f4")])

EXTRACT_INDEX = np.dtype(
    [
        ("row", "<u4"),
        ("offset", "<u8"),
        ("comp_len", "<u4"),
        ("raw_len", "<u4"),
        ("char_len", "<u4"),
    ]
)

EDGE = np.dtype([("lose", "<u8"), ("keep", "<u8"), ("score", "<f4")])

U64 = np.dtype("<u8")

MASK32 = (1 << 32) - 1

STAGES = (
    "prepare",
    "exact",
    "exact_keep",
    "signatures",
    "buckets",
    "candidates",
    "verify_plan",
    "verify_extract",
    "verify",
)

_TRIU_CACHE = {size: np.triu_indices(size, k=1) for size in range(2, 33)}

_AUDIT_PERSON = b"dedup-audit-v4"

_VERIFY_CACHE_MAX_ITEMS = 2048

