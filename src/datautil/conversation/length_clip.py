"""Distribution-based length outlier clipping over composable conversation fields."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from datautil.common.errors import DataError
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import project_record_text, resolve_fields


def apply_length_clip(
    records: list[DatasetRecord],
    metadata: list[dict[str, Any]],
    clip_cfg: dict[str, Any] | list[dict[str, Any]] | None,
) -> tuple[list[DatasetRecord], list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Filter per-group length outliers using log-sigma or quantile bounds."""
    if not clip_cfg:
        return records, metadata, 0, []
    specs = clip_cfg if isinstance(clip_cfg, list) else [clip_cfg]
    cur_recs = records
    cur_meta = metadata
    total_dropped = 0
    report: list[dict[str, Any]] = []

    for spec in specs:
        if not isinstance(spec, dict):
            raise DataError("invalid_sft_recipe", "clean.length_clip entries must be mappings")
        raw_fields = spec.get("fields")
        if raw_fields is None:
            raw_fields = [str(spec.get("field", "assistant.thinking"))]
        fields = resolve_fields(fields=raw_fields)
        field_label = "+".join(fields)
        method = str(spec.get("method", "log_sigma"))
        if method not in {"log_sigma", "quantile"}:
            raise DataError(
                "invalid_sft_recipe",
                f"Unsupported length_clip method {method!r}; expected 'log_sigma' or 'quantile'",
            )
        z_low = float(spec.get("z_low", 2.0))
        z_high = float(spec.get("z_high", 2.0))
        q_low = float(spec.get("q_low", 0.02))
        q_high = float(spec.get("q_high", 0.98))
        min_chars = spec.get("min_chars")
        max_chars = spec.get("max_chars")
        min_group = max(2, int(spec.get("min_group_size", 50)))
        group_by = list(spec.get("group_by") or ["domain", "lang"])
        only_nonempty = bool(spec.get("only_nonempty", True))

        lengths: list[int] = [
            len(project_record_text(r, fields=fields) or "") for r in cur_recs
        ]
        groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for idx, meta in enumerate(cur_meta):
            if only_nonempty and lengths[idx] == 0:
                continue
            gkey = tuple(str(meta.get(k, "unknown")) for k in group_by)
            groups[gkey].append(idx)

        drop_indices: set[int] = set()
        for gkey, idxs in sorted(groups.items()):
            vals = [lengths[i] for i in idxs]
            n = len(vals)
            if n < min_group:
                continue
            mean_v = sum(vals) / n
            std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / n)
            if method == "log_sigma":
                logs = [math.log(max(1, v)) for v in vals]
                mu = sum(logs) / n
                sd = math.sqrt(sum((x - mu) ** 2 for x in logs) / n)
                lo = int(math.floor(math.exp(mu - z_low * sd)))
                hi = int(math.ceil(math.exp(mu + z_high * sd)))
            else:
                sv = sorted(vals)
                lo = int(sv[min(n - 1, max(0, int(q_low * n)))])
                hi = int(sv[min(n - 1, max(0, int(q_high * n)))])
            if min_chars is not None:
                lo = max(int(min_chars), lo)
            if max_chars is not None:
                hi = min(int(max_chars), hi)

            g_drop = 0
            for i in idxs:
                lv = lengths[i]
                if lv < lo or lv > hi:
                    drop_indices.add(i)
                    g_drop += 1
            report.append(
                {
                    "field": field_label,
                    "fields": list(fields),
                    "group": "/".join(gkey),
                    "method": method,
                    "count": n,
                    "kept": n - g_drop,
                    "dropped": g_drop,
                    "mean": round(mean_v, 1),
                    "std": round(std_v, 1),
                    "lo": lo,
                    "hi": hi,
                }
            )

        if drop_indices:
            cur_recs = [r for i, r in enumerate(cur_recs) if i not in drop_indices]
            cur_meta = [m for i, m in enumerate(cur_meta) if i not in drop_indices]
            total_dropped += len(drop_indices)

    return cur_recs, cur_meta, total_dropped, report
