"""Declarative multi-stage conversation deduplication with composable field projection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import yaml

from datautil.common.errors import DataError
from datautil.common.plugins import load_plugin
from datautil.common.minhash import MinHashEncoder
from datautil.conversation.dedup_resolve import resolve_clusters, validate_resolver
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import normalize_text, project_record_text, resolve_fields

VALID_STAGE_TYPES: frozenset[str] = frozenset(
    {"exact", "prefix", "template_cap", "minhash", "semantic"}
)


class EmbeddingBackend(Protocol):
    """Optional embedding backend protocol for semantic dedup and density pruning."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""


@dataclass(frozen=True)
class DedupPolicyResult:
    kept_indices: list[int]
    dropped_by_stage: dict[str, int]
    drop_reasons: dict[int, str]
    total_input: int
    total_kept: int


def validate_dedup_policy(raw: Any, source: str = "dedup") -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise DataError("invalid_dedup_policy", "Dedup policy must be a mapping", source)
    resolver = validate_resolver(raw.get("resolver", "first"))
    stages_raw = raw.get("stages", [])
    if not isinstance(stages_raw, list):
        raise DataError("invalid_dedup_policy", "dedup.stages must be a list", source)

    stages: list[dict[str, Any]] = []
    for idx, stage in enumerate(stages_raw):
        loc = f"{source}:stages[{idx}]"
        if not isinstance(stage, dict):
            raise DataError("invalid_dedup_policy", "Stage must be a mapping", loc)
        stype = stage.get("type")
        if not isinstance(stype, str) or stype not in VALID_STAGE_TYPES:
            raise DataError(
                "invalid_dedup_policy",
                f"Unsupported stage type {stype!r}; expected one of {sorted(VALID_STAGE_TYPES)}",
                loc,
            )
        if not stage.get("enabled", True):
            continue
        fields = resolve_fields(fields=stage.get("fields"), scope=stage.get("scope"))
        skip_domains = set(stage.get("skip_domains") or ())
        only_domains = set(stage.get("only_domains") or ())
        min_chars = int(stage.get("min_chars", 0))
        if min_chars < 0:
            raise DataError("invalid_dedup_policy", "min_chars must be >= 0", loc)
        parsed: dict[str, Any] = {
            "name": str(stage.get("name") or f"{idx}_{stype}"),
            "type": stype,
            "fields": fields,
            "min_chars": min_chars,
            "skip_domains": skip_domains,
            "only_domains": only_domains,
            "resolver": validate_resolver(stage.get("resolver", resolver)),
        }
        if stype == "prefix":
            parsed["prefix_chars"] = int(stage.get("prefix_chars", 180))
        elif stype == "template_cap":
            parsed["prefix_chars"] = int(stage.get("prefix_chars", 240))
            parsed["max_per_template"] = int(stage.get("max_per_template", 20))
        elif stype == "minhash":
            parsed["threshold"] = float(stage.get("threshold", 0.85))
            parsed["num_perm"] = int(stage.get("num_perm", 128))
            parsed["shingle_size"] = int(stage.get("shingle_size", 5))
            parsed["cluster_cap"] = int(stage.get("cluster_cap", 1))
        elif stype == "semantic":
            parsed["threshold"] = float(stage.get("threshold", 0.92))
            parsed["backend"] = str(stage.get("backend", "bge-m3"))
            parsed["backend_options"] = dict(stage.get("backend_options") or {})
            parsed["cluster_cap"] = stage.get("cluster_cap")
        stages.append(parsed)

    return {"resolver": resolver, "stages": stages}


def load_dedup_policy(path: str | Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError("invalid_dedup_policy", str(exc), str(path)) from exc
    return validate_dedup_policy(raw, str(path))


def _eligible_indices(
    active: list[int],
    metadata: Sequence[dict[str, Any]],
    stage: dict[str, Any],
) -> list[int]:
    skip = stage["skip_domains"]
    only = stage["only_domains"]
    if not skip and not only:
        return active
    out: list[int] = []
    for idx in active:
        dom = str(metadata[idx].get("domain", ""))
        if skip and dom in skip:
            continue
        if only and dom not in only:
            continue
        out.append(idx)
    return out


def _project_normalized(
    records: Sequence[DatasetRecord],
    indices: Sequence[int],
    fields: tuple[str, ...],
    min_chars: int,
) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for idx in indices:
        raw = project_record_text(records[idx], fields=fields)
        if not raw:
            continue
        norm = normalize_text(raw)
        if len(norm) < min_chars:
            continue
        out.append((idx, norm))
    return out


def _char_shingles(text: str, width: int) -> set[str]:
    if len(text) <= width:
        return {text}
    return {text[i : i + width] for i in range(len(text) - width + 1)}


def _union_find_clusters(
    indices: Sequence[int],
    edges: Sequence[tuple[int, int]],
) -> list[list[int]]:
    parent = {i: i for i in indices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    groups: dict[int, list[int]] = defaultdict(list)
    for i in indices:
        groups[find(i)].append(i)
    return [grp for grp in groups.values() if len(grp) > 1]


def _run_minhash_stage(
    projected: list[tuple[int, str]],
    *,
    threshold: float,
    num_perm: int,
    shingle_size: int,
) -> list[list[int]]:
    if len(projected) < 2:
        return []
    encoder = MinHashEncoder(num_perm=num_perm, seed=1)
    # Choose bands/rows close to threshold
    bands = max(1, min(num_perm, int(round(num_perm * (1.0 - threshold * 0.5)))))
    while bands > 1 and num_perm % bands != 0:
        bands -= 1
    rows = num_perm // bands

    digests: dict[int, np.ndarray] = {}
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for idx, norm in projected:
        mh = encoder.compute(_char_shingles(norm, shingle_size))
        hv = mh.hashvalues.copy()
        digests[idx] = hv
        for b in range(bands):
            key = (b, hv[b * rows : (b + 1) * rows].tobytes())
            buckets[key].append(idx)

    edges: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Cap quadratic fanout within a single LSH bucket
        anchor = members[0]
        for other in members[1:]:
            pair = (anchor, other) if anchor < other else (other, anchor)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            sim = float(np.mean(digests[pair[0]] == digests[pair[1]]))
            if sim >= threshold:
                edges.append(pair)

    return _union_find_clusters([idx for idx, _ in projected], edges)


def _run_semantic_clusters(
    projected: list[tuple[int, str]],
    *,
    threshold: float,
    embedding_backend: EmbeddingBackend | None,
) -> list[list[int]]:
    if len(projected) < 2:
        return []
    if embedding_backend is None:
        raise DataError(
            "missing_optional_dependency",
            "Semantic dedup requires an EmbeddingBackend plugin (install optional [semantic] extras).",
        )
    texts = [t for _, t in projected]
    idxs = [i for i, _ in projected]
    embs = np.asarray(embedding_backend.encode(texts), dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-12)

    edges: list[tuple[int, int]] = []
    block = 512
    n = len(idxs)
    for start in range(0, n, block):
        end = min(n, start + block)
        sims = embs[start:end] @ embs.T
        rows_i, cols_j = np.where(sims >= threshold)
        for r, c in zip(rows_i.tolist(), cols_j.tolist()):
            gi = start + r
            if c > gi:
                edges.append((idxs[gi], idxs[c]))
    return _union_find_clusters(idxs, edges)


def run_dedup_policy(
    records: Sequence[DatasetRecord],
    metadata: Sequence[dict[str, Any]],
    policy: dict[str, Any],
    *,
    embedding_backend: EmbeddingBackend | None = None,
) -> DedupPolicyResult:
    """Execute a validated multi-stage deduplication policy over records."""
    n = len(records)
    if len(metadata) != n:
        raise DataError(
            "invalid_argument", "metadata length must match records length"
        )
    active = list(range(n))
    dropped_by_stage: dict[str, int] = {}
    drop_reasons: dict[int, str] = {}

    for stage in policy["stages"]:
        eligible = _eligible_indices(active, metadata, stage)
        projected = _project_normalized(
            records, eligible, stage["fields"], stage["min_chars"]
        )
        stype = stage["type"]
        resolver = stage["resolver"]
        stage_dropped: set[int] = set()

        if stype == "exact":
            buckets: dict[bytes, list[int]] = defaultdict(list)
            for idx, norm in projected:
                buckets[hashlib.sha256(norm.encode("utf-8")).digest()].append(idx)
            stage_dropped = resolve_clusters(
                [b for b in buckets.values() if len(b) > 1],
                metadata=metadata,
                resolver=resolver,
                max_keep=1,
            )
        elif stype == "prefix":
            pchars = stage["prefix_chars"]
            buckets = defaultdict(list)
            for idx, norm in projected:
                buckets[hashlib.sha256(norm[:pchars].encode("utf-8")).digest()].append(idx)
            stage_dropped = resolve_clusters(
                [b for b in buckets.values() if len(b) > 1],
                metadata=metadata,
                resolver=resolver,
                max_keep=1,
            )
        elif stype == "template_cap":
            pchars = stage["prefix_chars"]
            cap = stage["max_per_template"]
            buckets = defaultdict(list)
            for idx, norm in projected:
                buckets[hashlib.sha256(norm[:pchars].encode("utf-8")).digest()].append(idx)
            stage_dropped = resolve_clusters(
                [b for b in buckets.values() if len(b) > cap],
                metadata=metadata,
                resolver=resolver,
                max_keep=cap,
            )
        elif stype == "minhash":
            clusters = _run_minhash_stage(
                projected,
                threshold=stage["threshold"],
                num_perm=stage["num_perm"],
                shingle_size=stage["shingle_size"],
            )
            stage_dropped = resolve_clusters(
                clusters,
                metadata=metadata,
                resolver=resolver,
                max_keep=stage["cluster_cap"],
            )
        elif stype == "semantic":
            backend = embedding_backend
            if backend is None:
                backend = load_plugin(
                    "embedding",
                    stage["backend"],
                    **stage.get("backend_options", {}),
                )
            clusters = _run_semantic_clusters(
                projected,
                threshold=stage["threshold"],
                embedding_backend=backend,
            )
            stage_dropped = resolve_clusters(
                clusters,
                metadata=metadata,
                resolver=resolver,
                max_keep=1,
            )
            cc = stage.get("cluster_cap")
            if isinstance(cc, dict):
                rem = [(idx, txt) for idx, txt in projected if idx not in stage_dropped]
                dense_clusters = _run_semantic_clusters(
                    rem,
                    threshold=float(cc.get("density_threshold", 0.84)),
                    embedding_backend=backend,
                )
                stage_dropped |= resolve_clusters(
                    dense_clusters,
                    metadata=metadata,
                    resolver=resolver,
                    max_keep=int(cc.get("max_per_cluster", 15)),
                )

        sname = stage["name"]
        dropped_by_stage[sname] = len(stage_dropped)
        for idx in stage_dropped:
            drop_reasons[idx] = f"dedup:{sname}"
        if stage_dropped:
            active = [idx for idx in active if idx not in stage_dropped]

    return DedupPolicyResult(
        kept_indices=active,
        dropped_by_stage=dropped_by_stage,
        drop_reasons=drop_reasons,
        total_input=n,
        total_kept=len(active),
    )
