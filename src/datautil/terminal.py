"""Plain ASCII charts for conversation analysis in a terminal."""

from __future__ import annotations

from typing import Any

_BAR_WIDTH = 20


def _row(label: str, count: int, total: int) -> str:
    share = count / total if total else 0.0
    filled = min(_BAR_WIDTH, int(share * _BAR_WIDTH + 0.5))
    bar = "#" * filled + "." * (_BAR_WIDTH - filled)
    return f"  {label:<12} [{bar}] {share:6.1%} ({count:,})"


def _distribution(title: str, counts: dict[str, int], total: int) -> list[str]:
    lines = [f"{title} (of {total:,})"]
    lines.extend(_row(label, count, total) for label, count in counts.items() if count)
    return lines


def render_analysis(summary: dict[str, Any]) -> str:
    """Render aggregate counts as percentage bars with explicit denominators."""
    records = summary["record_count"]
    messages = summary["message_count_total"]
    if not records:
        return f"Format: {summary['source_format'] or 'unknown'}\nConversations: 0  No records to display"
    lines = [
        f"Format: {summary['source_format'] or 'unknown'}",
        f"Conversations: {records:,}  Messages: {messages:,}  Average: {summary['average_messages_per_record']:.1f} messages/conversation",
        "",
        *_distribution(
            summary["source_label_heading"], summary["source_label_counts"], messages
        ),
        "",
        *_distribution(
            "Messages per conversation", summary["message_count_distribution"], records
        ),
        "",
        *_distribution(
            "Text characters per conversation",
            summary["content_chars_distribution"],
            records,
        ),
        "",
    ]
    coverage = []
    if summary["thinking_observed_records"]:
        coverage.append(_row("thinking", summary["thinking_observed_records"], records))
    if summary["tool_records"]:
        coverage.append(_row("tool use", summary["tool_records"], records))
    if coverage:
        lines.extend(["Coverage (of conversations)", *coverage, ""])
    if summary["thinking_observed_records"]:
        lines.extend(
            _distribution(
                "Thinking characters per conversation",
                summary["thinking_chars_distribution"],
                records,
            )
        )
        lines.append("")
    if summary["tool_records"]:
        lines.extend(
            _distribution(
                "Longest tool chain in rounds",
                summary["tool_chain_bucket_distribution"],
                records,
            )
        )
        lines.extend(
            [
                "",
                f"Tool calls: {summary['tool_call_count']:,}  Unanswered: {summary['unanswered_tool_calls']:,}",
            ]
        )
    if summary["malformed_thinking_messages"]:
        lines.append(f"Malformed thinking: {summary['malformed_thinking_messages']:,}")
    return "\n".join(lines).rstrip()


def render_check(report: dict[str, Any]) -> str:
    """Render a compact multi-section terminal report for `datautil check`."""
    sections: list[str] = []

    validation = report.get("validation")
    if validation is not None:
        header = (
            f"Validation: {validation['valid_count']:,}/{validation['read_count']:,} valid"
            f"  Issues: {validation['issue_count']:,}"
        )
        if report.get("sampled"):
            header += f"  (sampled first {report['sample_limit']:,})"
        val_lines = [header]
        for issue in validation["issues"][:5]:
            val_lines.append(
                f"  - [{issue['code']}] {issue['location']}: {issue['message']}"
            )
        if validation["issue_count"] > 5:
            val_lines.append(
                f"  ... ({validation['issue_count'] - 5:,} more; pass --json for details)"
            )
        sections.append("\n".join(val_lines))

    summary = report.get("summary")
    if summary is not None:
        sections.append(render_analysis(summary))

    repetition = report.get("repetition")
    if repetition is not None:
        rep_lines = [
            f"Repetition: {repetition['flagged_count']:,}/{repetition['record_count']:,}"
            f" flagged ({repetition['flagged_rate']:.1%})"
        ]
        if repetition["reason_counts"]:
            reasons = ", ".join(
                f"{key}={value:,}"
                for key, value in sorted(
                    repetition["reason_counts"].items(), key=lambda kv: (-kv[1], kv[0])
                )
            )
            rep_lines.append(f"  Reasons: {reasons}")
        if repetition["top_assistant_prefixes"]:
            top = repetition["top_assistant_prefixes"][0]
            rep_lines.append(
                f"  Top opening ({top['share']:.1%}, {top['count']:,}): {top['prefix']!r}"
            )
        sections.append("\n".join(rep_lines))

    return "\n\n".join(sections).rstrip()

