"""Token-budget stratified mixer for multi-source SFT datasets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import Any, Sequence

from datautil.common.errors import DataError

VALID_SELECTIONS: frozenset[str] = frozenset(
    {"quality_top", "stratified_random", "length_balanced"}
)


@dataclass(frozen=True)
class BucketReport:
    domain: str
    lang: str
    target_tokens: int
    actual_tokens: int
    available_tokens: int
    selected_count: int
    available_count: int
    fill_rate: float


@dataclass(frozen=True)
class MixResult:
    selected_indices: list[int]
    total_tokens: int
    buckets: list[BucketReport]


def _order_bucket(
    indices: list[int],
    metadata: Sequence[dict[str, Any]],
    selection: str,
    rng: random.Random,
) -> list[int]:
    if selection == "quality_top":
        return sorted(
            indices,
            key=lambda i: (
                float(metadata[i].get("quality_score", 0.0)),
                float(metadata[i].get("priority", 0.0)),
                -i,
            ),
            reverse=True,
        )
    if selection == "length_balanced":
        ordered = sorted(indices, key=lambda i: int(metadata[i].get("token_len", 1)))
        # Interleave short/medium/long quartiles deterministically
        n = len(ordered)
        if n <= 4:
            return ordered
        q = max(1, n // 4)
        chunks = [ordered[k : k + q] for k in range(0, n, q)]
        interleaved: list[int] = []
        max_len = max(len(c) for c in chunks)
        for pos in range(max_len):
            for chunk in chunks:
                if pos < len(chunk):
                    interleaved.append(chunk[pos])
        return interleaved
    shuffled = list(indices)
    rng.shuffle(shuffled)
    return shuffled


def mix_by_token_budget(
    metadata: Sequence[dict[str, Any]],
    *,
    total_tokens: int,
    targets: dict[str, dict[str, float]],
    selection: str = "quality_top",
    max_epoch: float = 1.0,
    backfill: bool = False,
    seed: int = 42,
) -> MixResult:
    """Select record indices matching per-(domain, lang) token budgets."""
    if total_tokens <= 0:
        raise DataError("invalid_mix_config", "mix.total_tokens must be > 0")
    if selection not in VALID_SELECTIONS:
        raise DataError(
            "invalid_mix_config",
            f"mix.selection must be one of {sorted(VALID_SELECTIONS)}",
        )
    if max_epoch <= 0 or max_epoch > 1.0:
        raise DataError(
            "invalid_mix_config",
            "mix.max_epoch must be in (0, 1.0] (oversampling > 1.0 is disallowed)",
        )

    rng = random.Random(seed)
    by_bucket: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(metadata):
        by_bucket[(str(row.get("domain", "")), str(row.get("lang", "")))].append(idx)

    # Normalize target weights if they sum > 0
    flat_targets: list[tuple[str, str, float]] = []
    weight_sum = 0.0
    for domain, lang_map in targets.items():
        if not isinstance(lang_map, dict):
            raise DataError(
                "invalid_mix_config",
                f"mix.targets[{domain!r}] must map lang -> weight",
            )
        for lang, w in lang_map.items():
            wf = float(w)
            if wf < 0:
                raise DataError("invalid_mix_config", "mix weights must be >= 0")
            flat_targets.append((domain, lang, wf))
            weight_sum += wf
    if weight_sum <= 0:
        raise DataError("invalid_mix_config", "Sum of mix.targets weights must be > 0")

    selected: list[int] = []
    selected_set: set[int] = set()
    reports: list[BucketReport] = []
    running_total = 0

    for domain, lang, weight in flat_targets:
        budget = int(round(total_tokens * (weight / weight_sum)))
        pool = by_bucket.get((domain, lang), [])
        avail_tokens = sum(int(metadata[i].get("token_len", 1)) for i in pool)
        ordered = _order_bucket(pool, metadata, selection, rng)

        picked_tokens = 0
        picked_count = 0
        for idx in ordered:
            tlen = max(1, int(metadata[idx].get("token_len", 1)))
            if picked_count > 0 and picked_tokens + tlen > budget:
                continue
            selected.append(idx)
            selected_set.add(idx)
            picked_tokens += tlen
            picked_count += 1
            if picked_tokens >= budget:
                break

        running_total += picked_tokens
        fill = (picked_tokens / budget) if budget > 0 else 1.0
        reports.append(
            BucketReport(
                domain=domain,
                lang=lang,
                target_tokens=budget,
                actual_tokens=picked_tokens,
                available_tokens=avail_tokens,
                selected_count=picked_count,
                available_count=len(pool),
                fill_rate=round(fill, 4),
            )
        )

    if backfill and running_total < total_tokens:
        remaining = [i for i in range(len(metadata)) if i not in selected_set]
        for idx in _order_bucket(remaining, metadata, selection, rng):
            tlen = max(1, int(metadata[idx].get("token_len", 1)))
            if running_total + tlen > total_tokens and selected:
                continue
            selected.append(idx)
            selected_set.add(idx)
            running_total += tlen
            if running_total >= total_tokens:
                break

    return MixResult(
        selected_indices=selected,
        total_tokens=running_total,
        buckets=reports,
    )
