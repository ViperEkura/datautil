"""Cluster resolution policies for quality-aware deduplication."""

from __future__ import annotations

from typing import Any, Sequence

from datautil.common.errors import DataError

VALID_RESOLVERS: frozenset[str] = frozenset(
    {"first", "source_priority", "quality_score"}
)


def validate_resolver(name: str) -> str:
    if not isinstance(name, str) or name not in VALID_RESOLVERS:
        raise DataError(
            "invalid_argument",
            f"resolver must be one of {sorted(VALID_RESOLVERS)}, got {name!r}",
        )
    return name


def _rank_key(
    index: int,
    meta: dict[str, Any],
    resolver: str,
) -> tuple[Any, ...]:
    priority = float(meta.get("priority", 0.0))
    quality = float(meta.get("quality_score", 0.0))
    thinking_chars = int(meta.get("thinking_chars", 0))
    if resolver == "first":
        return (-index,)
    if resolver == "source_priority":
        return (priority, quality, -index)
    # quality_score: prefer higher quality, then higher source priority, then cleaner/more compact CoT
    return (quality, priority, -thinking_chars, -index)


def resolve_clusters(
    clusters: Sequence[Sequence[int]],
    *,
    metadata: Sequence[dict[str, Any]],
    resolver: str = "first",
    max_keep: int = 1,
) -> set[int]:
    """Return record indices to drop after keeping up to ``max_keep`` items per cluster."""
    validate_resolver(resolver)
    if max_keep < 1:
        raise DataError("invalid_argument", "max_keep must be >= 1")
    dropped: set[int] = set()
    for cluster in clusters:
        if len(cluster) <= max_keep:
            continue
        ranked = sorted(
            cluster,
            key=lambda idx: _rank_key(idx, metadata[idx], resolver),
            reverse=True,
        )
        dropped.update(ranked[max_keep:])
    return dropped
