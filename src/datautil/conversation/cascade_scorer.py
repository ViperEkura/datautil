"""Two-stage cascade scorer plugin: cheap coarse scoring + selective fine scoring on uncertain band."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from datautil.common.errors import DataError
from datautil.common.plugins import register_plugin, resolve_plugin_factory, resolve_script_spec_path
from datautil.conversation.model import DatasetRecord


def _instantiate_scorer(
    spec: dict[str, Any],
    *,
    base_dir: Path | None = None,
    cache_dir: Path | None = None,
    resume: bool = True,
    progress: bool = True,
) -> Any:
    if not isinstance(spec, dict) or not spec.get("backend"):
        raise DataError("invalid_cascade_config", "Cascade stage requires a mapping with 'backend'")
    backend = str(spec["backend"])
    opts = dict(spec.get("options") or {})
    if base_dir is not None:
        backend = resolve_script_spec_path(backend, base_dir)
    factory = resolve_plugin_factory("scorer", backend)
    if base_dir is not None and cache_dir is not None:
        prep = getattr(factory, "prepare_recipe_options", None)
        if callable(prep):
            opts = prep(opts, base_dir=base_dir, cache_dir=cache_dir, resume=resume, progress=progress)
    return factory(**opts) if callable(factory) else factory


class CascadeScorer:
    """Run a fast ``coarse`` scorer over all samples and escalate only the uncertain band to ``fine``.

    Registered as built-in ``scorer`` plugin ``cascade``.
    """

    @classmethod
    def prepare_recipe_options(
        cls,
        options: dict[str, Any],
        *,
        base_dir: Path,
        cache_dir: Path,
        resume: bool,
        progress: bool,
    ) -> dict[str, Any]:
        out = dict(options)
        out["_base_dir"] = str(base_dir)
        out["_cache_dir"] = str(cache_dir)
        out["_resume"] = resume
        out.setdefault("progress", progress)
        return out

    def __init__(
        self,
        *,
        coarse: dict[str, Any] | Any,
        fine: dict[str, Any] | Any,
        uncertain_low: float = 0.35,
        uncertain_high: float = 0.75,
        progress: bool = True,
        _base_dir: str | None = None,
        _cache_dir: str | None = None,
        _resume: bool = True,
    ) -> None:
        self.uncertain_low = float(uncertain_low)
        self.uncertain_high = float(uncertain_high)
        if not (0.0 <= self.uncertain_low <= self.uncertain_high <= 1.0):
            raise DataError(
                "invalid_cascade_config",
                f"Expected 0.0 <= uncertain_low ({self.uncertain_low}) <= uncertain_high ({self.uncertain_high}) <= 1.0",
            )
        base_dir = Path(_base_dir) if _base_dir else None
        cache_dir = Path(_cache_dir) if _cache_dir else None
        self.coarse = (
            _instantiate_scorer(coarse, base_dir=base_dir, cache_dir=cache_dir, resume=_resume, progress=progress)
            if isinstance(coarse, dict)
            else coarse
        )
        self.fine = (
            _instantiate_scorer(fine, base_dir=base_dir, cache_dir=cache_dir, resume=_resume, progress=progress)
            if isinstance(fine, dict)
            else fine
        )
        self.last_stats: dict[str, Any] = {}

    def score_batch(
        self,
        records: Sequence[DatasetRecord],
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> list[float]:
        total = len(records)
        if total == 0:
            self.last_stats = {"model": "cascade", "total": 0, "scored": 0, "cached": 0, "errors": 0, "escalated": 0}
            return []
        meta_list = list(metadata) if metadata is not None else [{} for _ in range(total)]
        coarse_scores = [float(s) for s in self.coarse.score_batch(records, meta_list)]
        if len(coarse_scores) != total:
            raise DataError("invalid_plugin_output", f"Coarse scorer returned {len(coarse_scores)} scores for {total}")

        escalated_idx = [
            i for i, sc in enumerate(coarse_scores) if self.uncertain_low <= sc <= self.uncertain_high
        ]
        final_scores = list(coarse_scores)
        if escalated_idx:
            sub_recs = [records[i] for i in escalated_idx]
            sub_meta = [meta_list[i] for i in escalated_idx]
            fine_scores = [float(s) for s in self.fine.score_batch(sub_recs, sub_meta)]
            if len(fine_scores) != len(escalated_idx):
                raise DataError(
                    "invalid_plugin_output",
                    f"Fine scorer returned {len(fine_scores)} scores for {len(escalated_idx)}",
                )
            for idx, fsc in zip(escalated_idx, fine_scores):
                final_scores[idx] = fsc

        c_stats = getattr(self.coarse, "last_stats", {}) or {}
        f_stats = getattr(self.fine, "last_stats", {}) or {}
        self.last_stats = {
            "model": f"{c_stats.get('model', 'coarse')}->{f_stats.get('model', 'fine')}",
            "mode": "cascade",
            "total": total,
            "scored": int(c_stats.get("scored", 0)) + int(f_stats.get("scored", 0)),
            "cached": int(c_stats.get("cached", 0)) + int(f_stats.get("cached", 0)),
            "errors": int(c_stats.get("errors", 0)) + int(f_stats.get("errors", 0)),
            "escalated": len(escalated_idx),
            "escalation_rate": round(len(escalated_idx) / total, 4),
            "mean_score": round(sum(final_scores) / total, 4),
            "coarse_stats": c_stats,
            "fine_stats": f_stats,
        }
        return final_scores


register_plugin("scorer", "cascade", CascadeScorer)
