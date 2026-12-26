"""Data contract validation and audit artifact generation for SFT builds."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

from datautil.common.errors import DataError


def evaluate_contract(
    selected_metadata: Sequence[dict[str, Any]],
    *,
    bucket_reports: Sequence[dict[str, Any]],
    decontam_hits: int,
    contract: dict[str, Any],
) -> list[str]:
    """Return a list of contract violation messages (empty if all checks pass)."""
    violations: list[str] = []
    total = len(selected_metadata)

    if "max_special_token_leaks" in contract:
        leaks = sum(int(r.get("special_token_leaks", 0)) for r in selected_metadata)
        if leaks > int(contract["max_special_token_leaks"]):
            violations.append(
                f"special_token_leaks={leaks} exceeds max_special_token_leaks={contract['max_special_token_leaks']}"
            )

    if "max_unclosed_thinking_rate" in contract and total > 0:
        bad = sum(1 for r in selected_metadata if r.get("malformed_thinking"))
        rate = bad / total
        if rate > float(contract["max_unclosed_thinking_rate"]):
            violations.append(
                f"unclosed_thinking_rate={rate:.4f} exceeds {contract['max_unclosed_thinking_rate']}"
            )

    if "max_decontam_hit_rate" in contract and total > 0:
        rate = decontam_hits / max(1, total + decontam_hits)
        if rate > float(contract["max_decontam_hit_rate"]):
            violations.append(
                f"decontam_hit_rate={rate:.4f} exceeds {contract['max_decontam_hit_rate']}"
            )

    if "min_domain_fill_rate" in contract:
        min_fill = float(contract["min_domain_fill_rate"])
        for b in bucket_reports:
            if b["target_tokens"] > 0 and b["fill_rate"] < min_fill:
                violations.append(
                    f"bucket {b['domain']}/{b['lang']} fill_rate={b['fill_rate']:.2%} < {min_fill:.2%}"
                )

    require_all_quads = bool(contract.get("require_all_quadrants", False))
    min_quad = int(contract["min_quadrant_records"]) if "min_quadrant_records" in contract else (1 if require_all_quads else 0)
    if min_quad > 0 and total > 0:
        quad_langs = tuple(contract.get("quadrant_langs") or ("en", "zh"))
        quad_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in selected_metadata:
            dom = str(r.get("domain", "unknown"))
            lang = str(r.get("lang", "unknown"))
            mode = "think" if r.get("has_thinking") else "direct"
            quad_counts[dom][f"{lang}_{mode}"] += 1
        for dom in sorted(quad_counts):
            for lang in quad_langs:
                for mode in ("direct", "think"):
                    qkey = f"{lang}_{mode}"
                    cnt = quad_counts[dom].get(qkey, 0)
                    if cnt < min_quad:
                        violations.append(
                            f"quadrant {dom}/{qkey} records={cnt} < min_quadrant_records={min_quad}"
                        )

    return violations


def build_summary_stats(selected_metadata: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total_records = len(selected_metadata)
    total_tokens = sum(int(r.get("token_len", 0)) for r in selected_metadata)
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "tokens": 0})
    by_quadrant: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_lang: dict[str, int] = defaultdict(int)
    thinking_tokens = 0
    for r in selected_metadata:
        tlen = int(r.get("token_len", 0))
        dom = str(r.get("domain", "unknown"))
        lang = str(r.get("lang", "unknown"))
        mode = "think" if r.get("has_thinking") else "direct"
        by_domain[dom]["records"] += 1
        by_domain[dom]["tokens"] += tlen
        by_quadrant[dom][f"{lang}_{mode}"] += 1
        by_lang[lang] += tlen
        if r.get("has_thinking"):
            thinking_tokens += tlen
    return {
        "total_records": total_records,
        "total_tokens": total_tokens,
        "thinking_tokens": thinking_tokens,
        "thinking_token_ratio": round(thinking_tokens / max(1, total_tokens), 4),
        "tokens_by_lang": dict(sorted(by_lang.items())),
        "by_domain": {k: dict(v) for k, v in sorted(by_domain.items())},
        "by_quadrant": {k: dict(sorted(v.items())) for k, v in sorted(by_quadrant.items())},
    }


def render_audit_markdown(manifest: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# SFT Dataset Audit Report: {manifest.get('run_name', 'unnamed')}",
        "",
        "## Overview",
        f"- **Selected records**: `{manifest['summary']['total_records']:,}`",
        f"- **Selected tokens**: `{manifest['summary']['total_tokens']:,}`",
        f"- **Thinking token share**: `{manifest['summary']['thinking_token_ratio']:.2%}`",
        f"- **Decontamination drops**: `{manifest.get('decontam_hits', 0):,}`",
        f"- **Invalid records dropped**: `{manifest.get('invalid_drops', 0):,}`",
        f"- **Length-clip drops**: `{manifest.get('length_clip_dropped', 0):,}`",
        f"- **Contract status**: `{'PASS' if not manifest.get('violations') else 'FAIL'}`",
        "",
    ]
    if manifest.get("invalid_drop_reasons"):
        lines.append("## Invalid Record Drops by Reason")
        lines.append("| Reason | Dropped |")
        lines.append("|---|---:|")
        for code, count in sorted(manifest["invalid_drop_reasons"].items()):
            lines.append(f"| `{code}` | {count:,} |")
        lines.append("")

    if manifest.get("length_clip_report"):
        lines.append("## Length Outlier Clipping")
        lines.append("| Field | Group | Method | Mean +/- Std | Bounds | Kept | Dropped |")
        lines.append("|---|---|---|---:|---|---:|---:|")
        for row in manifest["length_clip_report"]:
            lines.append(
                f"| `{row['field']}` | `{row['group']}` | `{row['method']}` | "
                f"{row['mean']:.1f} +/- {row['std']:.1f} | `[{row['lo']}, {row['hi']}]` | "
                f"{row['kept']:,} | {row['dropped']:,} |"
            )
        lines.append("")

    if manifest.get("scorer_stats"):
        ss = manifest["scorer_stats"]
        lines.append("## Scorer Summary")
        lines.append(f"- **Model**: `{ss.get('model', 'unknown')}`")
        if ss.get("mode"):
            lines.append(f"- **Mode**: `{ss['mode']}`")
        lines.append(
            f"- **Scored / Cached / Errors**: `{ss.get('scored', 0):,}` / `{ss.get('cached', 0):,}` / `{ss.get('errors', 0):,}`"
        )
        lines.append(f"- **Mean score**: `{float(ss.get('mean_score', 0.0)):.4f}`")
        if "mean_ppl" in ss:
            lines.append(f"- **Mean PPL**: `{float(ss.get('mean_ppl', 0.0)):.4f}`")
        if "escalated" in ss:
            lines.append(
                f"- **Cascade escalated**: `{int(ss['escalated']):,}` ({float(ss.get('escalation_rate', 0.0)):.1%})"
            )
        usage = ss.get("usage")
        if isinstance(usage, dict) and usage.get("prompt_tokens", 0) > 0:
            lines.append(
                f"- **Prompt tokens / Cached**: `{usage['prompt_tokens']:,}` / "
                f"`{usage.get('cached_prompt_tokens', 0):,}` ({float(usage.get('prompt_cache_hit_rate', 0.0)):.1%})"
            )
        lines.append("")

    if manifest.get("dedup_drops"):
        lines.append("## Deduplication Drops by Stage")
        lines.append("| Stage | Dropped |")
        lines.append("|---|---:|")
        for stage, count in manifest["dedup_drops"].items():
            lines.append(f"| `{stage}` | {count:,} |")
        lines.append("")

    if manifest.get("buckets"):
        lines.append("## Token-Budget Mix Fill Rates")
        lines.append("| Domain | Lang | Target Tokens | Actual Tokens | Fill Rate | Records |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for b in manifest["buckets"]:
            lines.append(
                f"| `{b['domain']}` | `{b['lang']}` | {b['target_tokens']:,} | {b['actual_tokens']:,} | {b['fill_rate']:.1%} | {b['selected_count']:,} |"
            )
        lines.append("")

    by_quad = manifest.get("summary", {}).get("by_quadrant") or {}
    if by_quad:
        lines.append("## Domain x Language x Thinking Quadrant Coverage")
        lines.append("| Domain | EN Direct | EN Think | ZH Direct | ZH Think |")
        lines.append("|---|---:|---:|---:|---:|")
        for dom, q in sorted(by_quad.items()):
            lines.append(
                f"| `{dom}` | {q.get('en_direct', 0):,} | {q.get('en_think', 0):,} | "
                f"{q.get('zh_direct', 0):,} | {q.get('zh_think', 0):,} |"
            )
        lines.append("")

    if manifest.get("violations"):
        lines.append("## Contract Violations")
        for v in manifest["violations"]:
            lines.append(f"- {v}")
        lines.append("")

    return "\n".join(lines) + "\n"


def write_audit_artifacts(
    manifest: dict[str, Any],
    *,
    manifest_path: str | Path,
    report_path: str | Path | None = None,
) -> None:
    mpath = Path(manifest_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if report_path is not None:
        rpath = Path(report_path)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(render_audit_markdown(manifest), encoding="utf-8")
