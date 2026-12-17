"""``clean`` command: apply typed cleaning rules."""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any

from datautil.application.reports import emit_report
from datautil.application.results import CommandResult
from datautil.common.errors import DataError
from datautil.conversation.cleaning import (
    load_preset_rules,
    load_rules,
    transform_dataset,
    validate_rules,
)


def run(
    args: argparse.Namespace,
    outcome: CommandResult,
    formats: Any,
    profiles: Any,
    on_step: Any = None,
) -> int:
    try:
        document = json.loads(args.rules_json) if args.rules_json else None
    except json.JSONDecodeError as exc:
        raise DataError("invalid_rules", str(exc)) from exc
    preset = getattr(args, "preset", None)
    if preset:
        rules = load_preset_rules(preset)
    elif document is not None:
        rules = validate_rules(document, "pipeline")
    else:
        rules = load_rules(args.rules)
    result = transform_dataset(args.input, args.output, args.source_format, rules, workers=getattr(args, 'workers', 1))
    result["rule_count"] = len(rules)
    result["rules_sha256"] = hashlib.sha256(
        json.dumps(rules, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    if preset:
        result["preset"] = preset
    emit_report(args, outcome, result)
    return 0
