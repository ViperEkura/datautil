from __future__ import annotations

import copy
import multiprocessing as mp
import os
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from datautil.common.errors import DataError
from datautil.common.index import DiskIndex
from datautil.common.storage import storage_for, iter_raw, output_writer
from datautil.conversation.code_lint import (
    CODE_LINT_BOOL_KEYS,
    evaluate_code_lint_conditions,
)
from datautil.conversation.formats import ADAPTERS, validate_record
from datautil.conversation.hygiene import (
    HYGIENE_BOOL_KEYS,
    V22_CLEAN_PRESET_RULES,
    evaluate_hygiene_conditions,
)
from datautil.conversation.model import Conversation, DatasetRecord, Message
from datautil.conversation.repetition import compute_think_answer_overlap
from datautil.conversation.text import project_record_text, resolve_fields
from datautil.conversation.reader import (
    replayable_input,
    source_format as resolve_source_format,
)
from datautil.conversation.repetition import inspect_conversation_repetition

_ROLES = {"system", "developer", "user", "assistant", "tool"}
_RATIO_FILTER_KEYS = {
    "max_dup_line_ratio",
    "max_dup_paragraph_ratio",
    "max_dup_ngram_ratio",
    "max_tail_dup_ngram_ratio",
    "min_compression_ratio",
    "max_thinking_dup_ngram_ratio",
    "max_think_answer_overlap",
}
_POSITIVE_FLOAT_FILTER_KEYS = {
    "max_thinking_to_answer_ratio",
}
_REP_BOOL_FILTER_KEYS = {
    "no_trailing_loop",
    "no_malformed_thinking",
    "no_unclosed_code_fence",
    "no_special_token_leak",
    "strip_code_blocks",
}
_BOOL_FILTER_KEYS = _REP_BOOL_FILTER_KEYS | HYGIENE_BOOL_KEYS | CODE_LINT_BOOL_KEYS
_INT_FILTER_KEYS = {
    "min_messages",
    "max_messages",
    "min_chars",
    "max_chars",
    "max_assistant_chars",
    "max_thinking_chars",
    "max_repeated_tool_calls",
    "short_prompt_max_chars",
    "max_short_prompt_thinking_chars",
}
_REPETITION_FILTER_KEYS = (
    _RATIO_FILTER_KEYS
    | _POSITIVE_FLOAT_FILTER_KEYS
    | _REP_BOOL_FILTER_KEYS
    | {
        "max_assistant_chars",
        "max_thinking_chars",
        "max_repeated_tool_calls",
        "short_prompt_max_chars",
        "max_short_prompt_thinking_chars",
        "field_overlap",
    }
)
_FILTER_KEYS = (
    _INT_FILTER_KEYS
    | _RATIO_FILTER_KEYS
    | _POSITIVE_FLOAT_FILTER_KEYS
    | _BOOL_FILTER_KEYS
    | {"roles_all", "roles_any", "field_overlap"}
)

BUILTIN_RULE_PRESETS: dict[str, list[dict[str, Any]]] = {
    "sft-anti-repetition": [
        {"op": "trim_content", "roles": ["user", "assistant"]},
        {"op": "drop_empty_messages"},
        {
            "op": "keep_if",
            "conditions": {
                "no_trailing_loop": True,
                "no_malformed_thinking": True,
                "no_unclosed_code_fence": True,
            },
        },
        {
            "op": "keep_if",
            "conditions": {
                "max_dup_line_ratio": 0.30,
                "max_dup_paragraph_ratio": 0.30,
                "max_dup_ngram_ratio": 0.25,
                "max_tail_dup_ngram_ratio": 0.35,
                "min_compression_ratio": 0.20,
            },
        },
        {
            "op": "keep_if",
            "conditions": {
                "max_repeated_tool_calls": 2,
            },
        },
    ],
    "sft-reasoning-clean": [
        {"op": "trim_content", "roles": ["user", "assistant"]},
        {"op": "drop_empty_messages"},
        {
            "op": "keep_if",
            "conditions": {
                "no_trailing_loop": True,
                "no_malformed_thinking": True,
                "no_unclosed_code_fence": True,
                "no_special_token_leak": True,
            },
        },
        {
            "op": "keep_if",
            "conditions": {
                "max_dup_line_ratio": 0.30,
                "max_dup_paragraph_ratio": 0.30,
                "max_dup_ngram_ratio": 0.25,
                "max_tail_dup_ngram_ratio": 0.35,
                "min_compression_ratio": 0.20,
                "max_thinking_dup_ngram_ratio": 0.20,
                "max_thinking_to_answer_ratio": 12.0,
                "max_thinking_chars": 16000,
                "max_repeated_tool_calls": 2,
            },
        },
    ],
    "sft-v22-clean": V22_CLEAN_PRESET_RULES,
}


def load_preset_rules(name: str) -> list[dict[str, Any]]:
    if name not in BUILTIN_RULE_PRESETS:
        raise DataError(
            "invalid_rules",
            f"Unknown cleaning preset {name!r}; expected one of {sorted(BUILTIN_RULE_PRESETS)}",
        )
    return copy.deepcopy(BUILTIN_RULE_PRESETS[name])


def load_rules(path: str) -> list[dict[str, Any]]:
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError("invalid_rules", str(exc), path) from exc
    return validate_rules(document, path)


def validate_rules(document: Any, source: str = "rules") -> list[dict[str, Any]]:
    if (
        not isinstance(document, dict)
        or type(document.get("version")) is not int
        or document["version"] != 1
        or not isinstance(document.get("rules"), list)
    ):
        raise DataError(
            "invalid_rules", "Rules need version: 1 and a rules list", source
        )
    if set(document) - {"version", "rules"}:
        raise DataError("invalid_rules", "Unknown top-level rule options", source)
    rules = document["rules"]
    for index, rule in enumerate(rules):
        location = f"{source}:rules[{index}]"
        if (
            not isinstance(rule, dict)
            or not isinstance(rule.get("op"), str)
            or rule["op"]
            not in {
                "trim_content",
                "collapse_whitespace",
                "replace_text",
                "drop_empty_messages",
                "keep_if",
            }
        ):
            raise DataError("invalid_rules", "Unknown rule operation", location)
        operation = rule["op"]
        allowed = {"op", "roles"}
        if operation == "replace_text":
            allowed |= {"old", "new"}
            if (
                not isinstance(rule.get("old"), str)
                or not rule["old"]
                or not isinstance(rule.get("new"), str)
            ):
                raise DataError(
                    "invalid_rules",
                    "replace_text needs nonempty old and string new",
                    location,
                )
        elif operation == "keep_if":
            allowed |= {"conditions"}
            conditions = rule.get("conditions")
            if (
                not isinstance(conditions, dict)
                or not conditions
                or set(conditions) - _FILTER_KEYS
            ):
                raise DataError(
                    "invalid_rules", "keep_if needs supported conditions", location
                )
            for key, value in conditions.items():
                if key == "field_overlap":
                    specs = value if isinstance(value, list) else [value]
                    if not specs or any(not isinstance(s, dict) for s in specs):
                        raise DataError(
                            "invalid_rules",
                            "field_overlap must be a mapping or nonempty list of mappings",
                            location,
                        )
                    for s in specs:
                        resolve_fields(fields=s.get("left_fields"))
                        resolve_fields(fields=s.get("right_fields"))
                        max_ov = s.get("max_overlap")
                        if not isinstance(max_ov, (int, float)) or isinstance(max_ov, bool) or not 0.0 <= float(max_ov) <= 1.0:
                            raise DataError(
                                "invalid_rules",
                                "field_overlap.max_overlap must be a float between 0 and 1",
                                location,
                            )
                    continue
                if key in {"roles_all", "roles_any"}:
                    if (
                        not isinstance(value, list)
                        or not value
                        or any(
                            not isinstance(item, str) or item not in _ROLES
                            for item in value
                        )
                    ):
                        raise DataError(
                            "invalid_rules", f"{key} must be a list of roles", location
                        )
                elif key in _BOOL_FILTER_KEYS:
                    if type(value) is not bool:
                        raise DataError(
                            "invalid_rules", f"{key} must be a boolean", location
                        )
                elif key in _RATIO_FILTER_KEYS:
                    if (
                        type(value) not in {int, float}
                        or (key == "min_compression_ratio" and not (0 < value <= 1))
                        or (key != "min_compression_ratio" and not (0 <= value <= 1))
                    ):
                        raise DataError(
                            "invalid_rules",
                            f"{key} must be a number in [0, 1]",
                            location,
                        )
                elif key in _POSITIVE_FLOAT_FILTER_KEYS:
                    if type(value) not in {int, float} or value <= 0:
                        raise DataError(
                            "invalid_rules",
                            f"{key} must be a positive number",
                            location,
                        )
                elif key == "max_repeated_tool_calls":
                    if type(value) is not int or value < 1:
                        raise DataError(
                            "invalid_rules",
                            f"{key} must be a positive integer",
                            location,
                        )
                elif not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise DataError(
                        "invalid_rules",
                        f"{key} must be a nonnegative integer",
                        location,
                    )
        if set(rule) - allowed:
            raise DataError(
                "invalid_rules",
                f"Unknown options: {sorted(set(rule) - allowed)}",
                location,
            )
        if operation in {"drop_empty_messages", "keep_if"} and "roles" in rule:
            raise DataError(
                "invalid_rules", "roles is not used by this operation", location
            )
        if "roles" in rule and (
            not isinstance(rule["roles"], list)
            or not rule["roles"]
            or any(
                not isinstance(role, str) or role not in _ROLES
                for role in rule["roles"]
            )
        ):
            raise DataError(
                "invalid_rules",
                "roles must be a nonempty list of canonical roles",
                location,
            )
    return rules


def _repetition_flags(condition_keys: set[str]) -> dict[str, bool]:
    return {
        "include_lines": bool(
            condition_keys & {"max_dup_line_ratio", "max_dup_paragraph_ratio"}
        ),
        "include_ngrams": bool(
            condition_keys & {"max_dup_ngram_ratio", "max_thinking_dup_ngram_ratio"}
        ),
        "include_tail_ngrams": "max_tail_dup_ngram_ratio" in condition_keys,
        "include_compression": "min_compression_ratio" in condition_keys,
        "include_trailing_loop": "no_trailing_loop" in condition_keys,
        "include_code_fence": "no_unclosed_code_fence" in condition_keys,
        "include_think_answer_overlap": "max_think_answer_overlap" in condition_keys,
    }


def _keep(
    record: DatasetRecord,
    conditions: dict[str, Any],
    *,
    cached_rep: Any = None,
    rep_flags: dict[str, bool] | None = None,
) -> tuple[bool, Any]:
    messages = record.conversation.messages
    count = len(messages)
    chars = sum(len(message.content) for message in messages)
    roles = {message.role for message in messages}
    basic_ok = (
        ("min_messages" not in conditions or count >= conditions["min_messages"])
        and ("max_messages" not in conditions or count <= conditions["max_messages"])
        and ("min_chars" not in conditions or chars >= conditions["min_chars"])
        and ("max_chars" not in conditions or chars <= conditions["max_chars"])
        and ("roles_all" not in conditions or set(conditions["roles_all"]) <= roles)
        and (
            "roles_any" not in conditions or bool(set(conditions["roles_any"]) & roles)
        )
    )
    if not basic_ok:
        return False, cached_rep
    if conditions.keys() & HYGIENE_BOOL_KEYS:
        if not evaluate_hygiene_conditions(record, conditions):
            return False, cached_rep
    if conditions.keys() & CODE_LINT_BOOL_KEYS:
        if not evaluate_code_lint_conditions(record, conditions):
            return False, cached_rep
    if not (conditions.keys() & _REPETITION_FILTER_KEYS):
        return True, cached_rep
    rep = cached_rep
    if rep is None:
        flags = (
            rep_flags
            if rep_flags is not None
            else _repetition_flags(set(conditions.keys()))
        )
        rep = inspect_conversation_repetition(record, **flags)
    if conditions.get("no_malformed_thinking") and rep.malformed_thinking:
        return False, rep
    if conditions.get("no_unclosed_code_fence") and rep.has_unclosed_code_fence:
        return False, rep
    if conditions.get("no_trailing_loop") and rep.has_trailing_loop:
        return False, rep
    if (
        "max_repeated_tool_calls" in conditions
        and rep.max_repeated_tool_calls > conditions["max_repeated_tool_calls"]
    ):
        return False, rep
    if (
        "max_assistant_chars" in conditions
        and rep.assistant_chars > conditions["max_assistant_chars"]
    ):
        return False, rep
    if (
        "max_thinking_chars" in conditions
        and rep.thinking_chars > conditions["max_thinking_chars"]
    ):
        return False, rep
    if (
        "max_dup_line_ratio" in conditions
        and rep.max_dup_line_ratio > conditions["max_dup_line_ratio"]
    ):
        return False, rep
    if (
        "max_dup_paragraph_ratio" in conditions
        and rep.max_dup_paragraph_ratio > conditions["max_dup_paragraph_ratio"]
    ):
        return False, rep
    if (
        "max_dup_ngram_ratio" in conditions
        and rep.max_dup_ngram_ratio > conditions["max_dup_ngram_ratio"]
    ):
        return False, rep
    if (
        "max_tail_dup_ngram_ratio" in conditions
        and rep.max_tail_dup_ngram_ratio > conditions["max_tail_dup_ngram_ratio"]
    ):
        return False, rep
    if (
        "min_compression_ratio" in conditions
        and rep.min_compression_ratio is not None
        and rep.min_compression_ratio < conditions["min_compression_ratio"]
    ):
        return False, rep
    if conditions.get("no_special_token_leak") and rep.special_token_leaks > 0:
        return False, rep
    if (
        "max_thinking_dup_ngram_ratio" in conditions
        and rep.thinking_dup_ngram_ratio > conditions["max_thinking_dup_ngram_ratio"]
    ):
        return False, rep
    if "field_overlap" in conditions:
        ov_specs = (
            conditions["field_overlap"]
            if isinstance(conditions["field_overlap"], list)
            else [conditions["field_overlap"]]
        )
        for s in ov_specs:
            l_fields = resolve_fields(fields=s["left_fields"])
            r_fields = resolve_fields(fields=s["right_fields"])
            left_txt = project_record_text(record, fields=l_fields)
            right_txt = project_record_text(record, fields=r_fields)
            if left_txt and right_txt:
                ov_val = compute_think_answer_overlap(
                    left_txt,
                    right_txt,
                    strip_code_blocks=bool(s.get("strip_code_blocks", False)),
                )
                if ov_val > float(s["max_overlap"]):
                    return False, rep
    if "max_think_answer_overlap" in conditions:
        overlap = (
            rep.think_answer_overlap_nocode
            if conditions.get("strip_code_blocks")
            else rep.think_answer_overlap
        )
        if overlap > conditions["max_think_answer_overlap"]:
            return False, rep
    if (
        "max_thinking_to_answer_ratio" in conditions
        and rep.thinking_to_answer_ratio is not None
        and rep.thinking_to_answer_ratio > conditions["max_thinking_to_answer_ratio"]
    ):
        return False, rep
    if "max_short_prompt_thinking_chars" in conditions:
        short_limit = conditions.get("short_prompt_max_chars", 25)
        if (
            0 < rep.user_chars <= short_limit
            and rep.thinking_chars > conditions["max_short_prompt_thinking_chars"]
        ):
            return False, rep
    return True, rep


def _compute_run_rep_flags(rules: list[dict[str, Any]]) -> list[dict[str, bool] | None]:
    """Precompute union of repetition flags across contiguous keep_if runs."""
    result: list[dict[str, bool] | None] = [None] * len(rules)
    i = 0
    n = len(rules)
    while i < n:
        if rules[i]["op"] != "keep_if":
            i += 1
            continue
        j = i
        keys: set[str] = set()
        while j < n and rules[j]["op"] == "keep_if":
            keys.update(rules[j]["conditions"].keys())
            j += 1
        if keys & _REPETITION_FILTER_KEYS:
            flags = _repetition_flags(keys)
            for k in range(i, j):
                result[k] = flags
        i = j
    return result


def apply_rules(
    record: DatasetRecord,
    rules: list[dict[str, Any]],
    *,
    _rep_flags_by_rule: list[dict[str, bool] | None] | None = None,
) -> tuple[DatasetRecord | None, int | None]:
    current = record
    cached_rep: Any = None
    run_flags = (
        _rep_flags_by_rule
        if _rep_flags_by_rule is not None
        else _compute_run_rep_flags(rules)
    )
    for index, rule in enumerate(rules):
        operation = rule["op"]
        if operation == "keep_if":
            keep, cached_rep = _keep(
                current,
                rule["conditions"],
                cached_rep=cached_rep,
                rep_flags=run_flags[index],
            )
            if not keep:
                return None, index
            continue
        messages = []
        changed = False
        allowed_roles = rule.get("roles")
        for message in current.conversation.messages:
            if operation == "drop_empty_messages":
                if (
                    not message.content
                    and not message.tool_calls
                    and not message.reasoning_content
                ):
                    changed = True
                    continue
                messages.append(message)
                continue
            if allowed_roles is not None and message.role not in allowed_roles:
                messages.append(message)
                continue
            old_content = message.content
            if operation == "trim_content":
                content = old_content.strip()
            elif operation == "collapse_whitespace":
                content = " ".join(old_content.split())
            else:
                content = old_content.replace(rule["old"], rule["new"])
            if content != old_content:
                changed = True
                messages.append(
                    Message(
                        message.role,
                        content,
                        message.tool_calls,
                        message.tool_call_id,
                        message.name,
                        message.reasoning_content,
                    )
                )
            else:
                messages.append(message)
        if changed:
            cached_rep = None
            current = DatasetRecord(
                current.record_id,
                Conversation(tuple(messages)),
                current.source_location,
                current.metadata,
                current.source_format,
            )
    return current, None



_FORK_CLEAN_STATE: tuple[Any, list[dict[str, Any]], Any] | None = None


def _fork_clean_batch(
    batch: list[tuple[str, Any]]
) -> list[tuple[str, str, int | None, Any]]:
    state = _FORK_CLEAN_STATE
    assert state is not None
    adapter, rules, run_flags = state
    out: list[tuple[str, str, int | None, Any]] = []
    for location, raw in batch:
        record = adapter.parse(raw, location)
        transformed, drop_index = apply_rules(
            record, rules, _rep_flags_by_rule=run_flags
        )
        if transformed is None:
            out.append((record.record_id, location, drop_index, None))
            continue
        validate_record(transformed)
        out.append((record.record_id, location, None, adapter.serialize(transformed)))
    return out


def transform_dataset(
    input_path: str,
    output_path: str,
    source_format: str | None,
    rules: list[dict[str, Any]],
    *,
    workers: int = 1,
) -> dict[str, Any]:
    if type(workers) is not int or workers < 1:
        raise DataError("invalid_argument", "workers must be a positive integer")
    use_fork = (
        workers > 1 and os.name == "posix" and "fork" in mp.get_all_start_methods()
    )
    with (
        replayable_input(input_path) as replay,
        tempfile.TemporaryDirectory(prefix="datautil-transform-") as directory,
        DiskIndex(directory) as index,
    ):
        resolved_format = resolve_source_format(replay, source_format)
        adapter = ADAPTERS[resolved_format]
        input_container = storage_for(
            replay, "auto", getattr(adapter, "storage_hint", None)
        )
        output_container = storage_for(
            output_path, "auto", getattr(adapter, "storage_hint", None)
        )
        read_count = written_count = 0
        dropped: Counter[int] = Counter()
        run_flags = _compute_run_rep_flags(rules)
        with output_writer(output_path, output_container) as writer:
            if not use_fork:
                for location, raw in iter_raw(replay, input_container):
                    if input_path == "-" and location.startswith(replay):
                        location = input_path + location[len(replay) :]
                    read_count += 1
                    record = adapter.parse(raw, location)
                    if not index.add_unique(record.record_id):
                        raise DataError(
                            "duplicate_record_id",
                            f"Duplicate record ID {record.record_id!r}",
                            location,
                        )
                    transformed, drop_index = apply_rules(
                        record, rules, _rep_flags_by_rule=run_flags
                    )
                    if transformed is None:
                        dropped[drop_index] += 1
                        continue
                    validate_record(transformed)
                    writer.write(adapter.serialize(transformed))
                    written_count += 1
            else:
                global _FORK_CLEAN_STATE
                _FORK_CLEAN_STATE = (adapter, rules, run_flags)
                batch_size = 128
                max_inflight = workers * 2
                try:
                    ctx = mp.get_context("fork")
                    with ctx.Pool(processes=workers) as pool:
                        pending = []
                        cur_batch: list[tuple[str, Any]] = []

                        def _drain_one() -> None:
                            nonlocal written_count
                            for rec_id, loc, drop_idx, serialized in pending.pop(0).get():
                                if not index.add_unique(rec_id):
                                    raise DataError(
                                        "duplicate_record_id",
                                        f"Duplicate record ID {rec_id!r}",
                                        loc,
                                    )
                                if drop_idx is not None:
                                    dropped[drop_idx] += 1
                                    continue
                                writer.write(serialized)
                                written_count += 1

                        for location, raw in iter_raw(replay, input_container):
                            if input_path == "-" and location.startswith(replay):
                                location = input_path + location[len(replay) :]
                            read_count += 1
                            cur_batch.append((location, raw))
                            if len(cur_batch) >= batch_size:
                                pending.append(
                                    pool.apply_async(_fork_clean_batch, (cur_batch,))
                                )
                                cur_batch = []
                                if len(pending) >= max_inflight:
                                    _drain_one()
                        if cur_batch:
                            pending.append(
                                pool.apply_async(_fork_clean_batch, (cur_batch,))
                            )
                        while pending:
                            _drain_one()
                finally:
                    _FORK_CLEAN_STATE = None
    return {
        "read_count": read_count,
        "written_count": written_count,
        "dropped_count": read_count - written_count,
        "drop_reasons": {str(index): count for index, count in dropped.items()},
    }
