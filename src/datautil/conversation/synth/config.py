"""Strict YAML configuration loading and validation for ``mode: sft-synth`` recipes."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from datautil.common.errors import DataError
from datautil.common.plugins import resolve_script_spec_path

VALID_SEED_KINDS: frozenset[str] = frozenset({"conversations", "prompts", "documents"})
VALID_FILLER_MODES: frozenset[str] = frozenset({"tool_fill", "interactive"})
VALID_THINKING_FORMATS: frozenset[str] = frozenset({"reasoning_content", "inline_think"})
VALID_EXPORT_FORMATS: frozenset[str] = frozenset({"parquet", "jsonl"})

_TOP_KEYS = frozenset(
    {
        "version",
        "mode",
        "run_name",
        "output_dir",
        "seed",
        "resume",
        "progress",
        "seeds",
        "personas",
        "models",
        "strategy",
        "filler",
        "budget",
        "export",
    }
)
_SEED_KEYS = frozenset({"name", "path", "kind", "format", "domain", "lang", "chunk_chars", "overlap_chars", "max_items"})
_MODEL_KEYS = frozenset(
    {
        "model",
        "base_url",
        "api_key",
        "api_key_env",
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "workers",
        "rpm",
        "timeout",
        "max_retries",
        "retry_backoff",
        "send_prompt_cache_key",
        "extra_body",
    }
)
_FILLER_KEYS = frozenset(
    {
        "mode",
        "require_thinking",
        "forbid_thinking",
        "thinking_format",
        "allow_tool_calls",
        "max_turns",
        "multi_turn",
        "max_tool_rounds",
        "max_source_chars",
        "tool_pool",
        "tool_executor",
        "system_prompt",
        "max_retries",
        "incremental_output",
        "tool_group_reuse",
        "repair_last_turn_only",
        "plugin",
        "options",
        "verifiers",
    }
)
_BUDGET_KEYS = frozenset({"target_samples", "max_requests", "max_total_tokens"})
_EXPORT_KEYS = frozenset({"format", "num_shards", "include_lineage", "shuffle"})


def _resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _check_unknown(mapping: dict[str, Any], allowed: frozenset[str], loc: str) -> None:
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise DataError("invalid_synth_config", f"Unknown keys in {loc}: {extra}", loc)


@dataclass(frozen=True)
class SeedSourceConfig:
    name: str
    path: Path
    kind: str = "conversations"
    format_name: str | None = None
    domain: str = "general"
    lang: str = "auto"
    chunk_chars: int = 2000
    overlap_chars: int = 200
    max_items: int | None = None


@dataclass(frozen=True)
class ModelEndpointConfig:
    model: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.7
    max_tokens: int = 2048
    reasoning_effort: str | None = None
    workers: int = 8
    rpm: float | None = None
    timeout: float = 120.0
    max_retries: int = 3
    retry_backoff: float = 1.0
    send_prompt_cache_key: bool = False
    extra_body: dict[str, Any] | None = None


@dataclass(frozen=True)
class StrategySpec:
    name: str
    weight: float
    options: dict[str, Any]


@dataclass(frozen=True)
class VerifierSpec:
    name: str
    options: dict[str, Any]


@dataclass(frozen=True)
class FillerConfig:
    mode: str = "tool_fill"
    require_thinking: bool = True
    forbid_thinking: bool = False
    thinking_format: str = "reasoning_content"
    allow_tool_calls: bool = True
    max_turns: int = 4
    multi_turn: bool = False
    max_tool_rounds: int = 5
    max_source_chars: int = 8000
    tool_pool: Path | None = None
    tool_executor: str | None = None
    system_prompt: str | None = None
    max_retries: int = 2
    incremental_output: bool = True
    tool_group_reuse: int = 16
    repair_last_turn_only: bool = True
    plugin: str | None = None
    options: dict[str, Any] | None = None
    verifiers: tuple[VerifierSpec, ...] = ()


@dataclass(frozen=True)
class BudgetConfig:
    target_samples: int
    max_requests: int | None = None
    max_total_tokens: int | None = None


@dataclass(frozen=True)
class ExportConfig:
    format: str = "parquet"
    num_shards: int = 1
    include_lineage: bool = True
    shuffle: bool = False


@dataclass(frozen=True)
class SynthConfig:
    run_name: str
    output_dir: Path
    base_dir: Path
    seed: int
    resume: bool
    progress: bool
    seeds: tuple[SeedSourceConfig, ...]
    personas_path: Path | None
    prompt_model: ModelEndpointConfig
    teacher_model: ModelEndpointConfig
    simulator_model: ModelEndpointConfig
    strategies: tuple[StrategySpec, ...]
    filler: FillerConfig
    budget: BudgetConfig
    export: ExportConfig
    fingerprint: str
    tasks_fingerprint: str = ""
    samples_fingerprint: str = ""


def _parse_model(raw: Any, loc: str) -> ModelEndpointConfig:
    if not isinstance(raw, dict):
        raise DataError("invalid_synth_config", f"{loc} must be a mapping", loc)
    _check_unknown(raw, _MODEL_KEYS, loc)
    model = raw.get("model") or os.environ.get("DATAUTIL_MODEL")
    if not isinstance(model, str) or not model.strip():
        raise DataError("invalid_synth_config", f"{loc}.model or DATAUTIL_MODEL is required", loc)
    base_url = str(
        raw.get("base_url")
        or os.environ.get("DATAUTIL_API_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    workers = int(raw.get("workers", 8))
    max_tokens = int(raw.get("max_tokens", 2048))
    max_retries = int(raw.get("max_retries", 3))
    rpm = float(raw["rpm"]) if raw.get("rpm") is not None else None
    if workers < 1 or max_tokens < 1 or max_retries < 0:
        raise DataError("invalid_synth_config", f"{loc}: workers/max_tokens must be >= 1; max_retries >= 0", loc)
    if rpm is not None and rpm <= 0:
        raise DataError("invalid_synth_config", f"{loc}.rpm must be > 0", loc)
    return ModelEndpointConfig(
        model=model.strip(),
        base_url=base_url,
        api_key=str(raw["api_key"]).strip() if raw.get("api_key") else None,
        api_key_env=str(raw["api_key_env"]).strip() if raw.get("api_key_env") else None,
        temperature=float(raw.get("temperature", 0.7)),
        max_tokens=max_tokens,
        reasoning_effort=(
            str(raw["reasoning_effort"]).strip() if raw.get("reasoning_effort") is not None else None
        ),
        workers=workers,
        rpm=rpm,
        timeout=float(raw.get("timeout", 120.0)),
        max_retries=max_retries,
        retry_backoff=float(raw.get("retry_backoff", 1.0)),
        send_prompt_cache_key=bool(raw.get("send_prompt_cache_key", False)),
        extra_body=dict(raw["extra_body"]) if isinstance(raw.get("extra_body"), dict) else None,
    )


def _parse_verifiers(raw: Any, base_dir: Path) -> tuple[VerifierSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise DataError("invalid_synth_config", "filler.verifiers must be a list", "filler.verifiers")
    parsed: list[VerifierSpec] = []
    for idx, entry in enumerate(raw):
        loc = f"filler.verifiers[{idx}]"
        if isinstance(entry, str) and entry.strip():
            parsed.append(VerifierSpec(name=resolve_script_spec_path(entry.strip(), base_dir), options={}))
        elif isinstance(entry, dict):
            _check_unknown(entry, frozenset({"name", "options"}), loc)
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise DataError("invalid_synth_config", f"{loc}.name must be a nonempty string", loc)
            opts = dict(entry.get("options") or {})
            parsed.append(VerifierSpec(name=resolve_script_spec_path(name.strip(), base_dir), options=opts))
        else:
            raise DataError("invalid_synth_config", f"{loc} must be a verifier name or mapping", loc)
    return tuple(parsed)


def _parse_strategies(raw: Any, base_dir: Path) -> tuple[StrategySpec, ...]:
    if not isinstance(raw, dict):
        raise DataError("invalid_synth_config", "strategy must be a mapping", "strategy")
    if "mix" in raw:
        _check_unknown(raw, frozenset({"mix"}), "strategy")
        entries = raw["mix"]
        if not isinstance(entries, list) or not entries:
            raise DataError("invalid_synth_config", "strategy.mix must be a nonempty list", "strategy.mix")
    else:
        _check_unknown(raw, frozenset({"name", "options"}), "strategy")
        if not raw.get("name"):
            raise DataError("invalid_synth_config", "strategy requires name or mix", "strategy")
        entries = [{"name": raw["name"], "weight": 1.0, "options": raw.get("options") or {}}]

    parsed: list[StrategySpec] = []
    total_w = 0.0
    for idx, entry in enumerate(entries):
        loc = f"strategy.mix[{idx}]"
        if not isinstance(entry, dict):
            raise DataError("invalid_synth_config", f"{loc} must be a mapping", loc)
        _check_unknown(entry, frozenset({"name", "weight", "options"}), loc)
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DataError("invalid_synth_config", f"{loc}.name must be a nonempty string", loc)
        weight = float(entry.get("weight", 1.0))
        if weight <= 0:
            raise DataError("invalid_synth_config", f"{loc}.weight must be > 0", loc)
        opts = dict(entry.get("options") or {})
        resolved_name = resolve_script_spec_path(name.strip(), base_dir)
        parsed.append(StrategySpec(name=resolved_name, weight=weight, options=opts))
        total_w += weight
    if total_w <= 0:
        raise DataError("invalid_synth_config", "Sum of strategy weights must be > 0", "strategy")
    return tuple(parsed)


def parse_synth_config(raw: Any, base_dir: Path, source: str = "sft-synth") -> SynthConfig:
    if not isinstance(raw, dict):
        raise DataError("invalid_synth_config", "Synth recipe must be a YAML mapping", source)
    _check_unknown(raw, _TOP_KEYS, source)
    if raw.get("version") != 1:
        raise DataError("invalid_synth_config", "Synth recipe requires version: 1", source)
    if raw.get("mode") != "sft-synth":
        raise DataError("invalid_synth_config", "Synth recipe requires mode: sft-synth", source)
    if not isinstance(raw.get("output_dir"), str) or not raw["output_dir"].strip():
        raise DataError("invalid_synth_config", "Synth recipe requires nonempty output_dir", source)

    seeds_raw = raw.get("seeds")
    if not isinstance(seeds_raw, list) or not seeds_raw:
        raise DataError("invalid_synth_config", "Synth recipe requires nonempty seeds list", source)
    seeds: list[SeedSourceConfig] = []
    for idx, s in enumerate(seeds_raw):
        loc = f"seeds[{idx}]"
        if not isinstance(s, dict):
            raise DataError("invalid_synth_config", f"{loc} must be a mapping", loc)
        _check_unknown(s, _SEED_KEYS, loc)
        kind = str(s.get("kind", "conversations")).strip().lower()
        if kind not in VALID_SEED_KINDS:
            raise DataError("invalid_synth_config", f"{loc}.kind must be one of {sorted(VALID_SEED_KINDS)}", loc)
        if not isinstance(s.get("path"), str) or not s["path"].strip():
            raise DataError("invalid_synth_config", f"{loc}.path is required", loc)
        fmt = s.get("format")
        if fmt == "openai":
            fmt = "openai-messages"
        chunk_chars = int(s.get("chunk_chars", 2000))
        overlap_chars = int(s.get("overlap_chars", 200))
        if chunk_chars < 1 or overlap_chars < 0 or overlap_chars >= chunk_chars:
            raise DataError("invalid_synth_config", f"{loc}: invalid chunk_chars/overlap_chars", loc)
        seeds.append(
            SeedSourceConfig(
                name=str(s.get("name") or f"seed_{idx}"),
                path=_resolve_path(base_dir, s["path"]),
                kind=kind,
                format_name=str(fmt) if fmt else None,
                domain=str(s.get("domain", "general")),
                lang=str(s.get("lang", "auto")),
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
                max_items=int(s["max_items"]) if s.get("max_items") is not None else None,
            )
        )

    personas_path: Path | None = None
    if raw.get("personas") is not None:
        p_cfg = raw["personas"]
        if isinstance(p_cfg, str):
            personas_path = _resolve_path(base_dir, p_cfg)
        elif isinstance(p_cfg, dict) and isinstance(p_cfg.get("path"), str):
            _check_unknown(p_cfg, frozenset({"path"}), "personas")
            personas_path = _resolve_path(base_dir, p_cfg["path"])
        else:
            raise DataError("invalid_synth_config", "personas must be a path string or {path: ...}", "personas")

    models_raw = raw.get("models")
    if not isinstance(models_raw, dict):
        raise DataError("invalid_synth_config", "models mapping is required", "models")
    _check_unknown(models_raw, frozenset({"prompt_model", "teacher_model", "simulator_model"}), "models")
    if "prompt_model" not in models_raw and "teacher_model" not in models_raw:
        raise DataError("invalid_synth_config", "models.prompt_model or models.teacher_model is required", "models")
    if "prompt_model" in models_raw:
        prompt_model = _parse_model(models_raw["prompt_model"], "models.prompt_model")
        teacher_model = (
            _parse_model(models_raw["teacher_model"], "models.teacher_model")
            if "teacher_model" in models_raw
            else prompt_model
        )
    else:
        teacher_model = _parse_model(models_raw["teacher_model"], "models.teacher_model")
        prompt_model = teacher_model
    simulator_model = (
        _parse_model(models_raw["simulator_model"], "models.simulator_model")
        if "simulator_model" in models_raw
        else prompt_model
    )

    strategies = _parse_strategies(raw.get("strategy") or {"name": "self_instruct"}, base_dir)

    filler_raw = dict(raw.get("filler") or {})
    _check_unknown(filler_raw, _FILLER_KEYS, "filler")
    f_mode = str(filler_raw.get("mode", "tool_fill")).strip().lower()
    if f_mode not in VALID_FILLER_MODES:
        raise DataError("invalid_synth_config", f"filler.mode must be one of {sorted(VALID_FILLER_MODES)}", "filler")
    think_fmt = str(filler_raw.get("thinking_format", "reasoning_content")).strip().lower()
    if think_fmt not in VALID_THINKING_FORMATS:
        raise DataError("invalid_synth_config", f"filler.thinking_format must be one of {sorted(VALID_THINKING_FORMATS)}", "filler")
    require_thinking = bool(filler_raw.get("require_thinking", True))
    forbid_thinking = bool(filler_raw.get("forbid_thinking", False))
    if require_thinking and forbid_thinking:
        raise DataError("invalid_synth_config", "filler cannot set both require_thinking=true and forbid_thinking=true", "filler")
    tool_pool = _resolve_path(base_dir, str(filler_raw["tool_pool"])) if filler_raw.get("tool_pool") else None
    tool_exec = (
        resolve_script_spec_path(str(filler_raw["tool_executor"]), base_dir)
        if filler_raw.get("tool_executor")
        else None
    )
    filler_plugin = (
        resolve_script_spec_path(str(filler_raw["plugin"]), base_dir)
        if filler_raw.get("plugin")
        else None
    )
    verifiers = _parse_verifiers(filler_raw.get("verifiers"), base_dir)
    filler = FillerConfig(
        mode=f_mode,
        require_thinking=require_thinking,
        forbid_thinking=forbid_thinking,
        thinking_format=think_fmt,
        allow_tool_calls=bool(filler_raw.get("allow_tool_calls", True)),
        max_turns=max(1, int(filler_raw.get("max_turns", 4))),
        multi_turn=bool(filler_raw.get("multi_turn", False)),
        max_tool_rounds=max(1, int(filler_raw.get("max_tool_rounds", 5))),
        max_source_chars=max(200, int(filler_raw.get("max_source_chars", 8000))),
        tool_pool=tool_pool,
        tool_executor=tool_exec,
        system_prompt=str(filler_raw["system_prompt"]) if filler_raw.get("system_prompt") else None,
        max_retries=max(0, int(filler_raw.get("max_retries", 2))),
        incremental_output=bool(filler_raw.get("incremental_output", True)),
        tool_group_reuse=max(1, int(filler_raw.get("tool_group_reuse", 16))),
        repair_last_turn_only=bool(filler_raw.get("repair_last_turn_only", True)),
        plugin=filler_plugin,
        options=dict(filler_raw["options"]) if isinstance(filler_raw.get("options"), dict) else None,
        verifiers=verifiers,
    )

    budget_raw = raw.get("budget")
    if not isinstance(budget_raw, dict):
        raise DataError("invalid_synth_config", "budget mapping is required", "budget")
    _check_unknown(budget_raw, _BUDGET_KEYS, "budget")
    target_samples = int(budget_raw.get("target_samples", 0))
    if target_samples < 1:
        raise DataError("invalid_synth_config", "budget.target_samples must be >= 1", "budget")
    max_requests = int(budget_raw["max_requests"]) if budget_raw.get("max_requests") is not None else None
    max_tokens_budget = int(budget_raw["max_total_tokens"]) if budget_raw.get("max_total_tokens") is not None else None
    if (max_requests is not None and max_requests < 1) or (max_tokens_budget is not None and max_tokens_budget < 1):
        raise DataError("invalid_synth_config", "budget max_requests/max_total_tokens must be >= 1", "budget")
    budget = BudgetConfig(
        target_samples=target_samples,
        max_requests=max_requests,
        max_total_tokens=max_tokens_budget,
    )

    export_raw = dict(raw.get("export") or {})
    _check_unknown(export_raw, _EXPORT_KEYS, "export")
    exp_fmt = str(export_raw.get("format", "parquet")).strip().lower()
    if exp_fmt not in VALID_EXPORT_FORMATS:
        raise DataError("invalid_synth_config", f"export.format must be one of {sorted(VALID_EXPORT_FORMATS)}", "export")
    export = ExportConfig(
        format=exp_fmt,
        num_shards=max(1, int(export_raw.get("num_shards", 1))),
        include_lineage=bool(export_raw.get("include_lineage", True)),
        shuffle=bool(export_raw.get("shuffle", False)),
    )

    out_dir = _resolve_path(base_dir, raw["output_dir"])
    run_name = str(raw.get("run_name") or out_dir.name)
    tasks_fp_payload = json.dumps(
        {
            "seeds": [(s.name, str(s.path), s.kind, s.domain, s.lang) for s in seeds],
            "personas": str(personas_path) if personas_path else None,
            "prompt_model": prompt_model.model,
            "strategies": [(st.name, st.weight, st.options) for st in strategies],
            "seed": int(raw.get("seed", 42)),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    tasks_fp = hashlib.sha256(tasks_fp_payload.encode("utf-8")).hexdigest()[:16]
    samples_fp_payload = json.dumps(
        {
            "tasks_fp": tasks_fp,
            "teacher_model": teacher_model.model,
            "simulator_model": simulator_model.model,
            "filler": (
                filler.mode,
                filler.require_thinking,
                filler.forbid_thinking,
                filler.allow_tool_calls,
                filler.thinking_format,
                filler.multi_turn,
                filler.max_turns,
                [(v.name, v.options) for v in filler.verifiers],
            ),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    samples_fp = hashlib.sha256(samples_fp_payload.encode("utf-8")).hexdigest()[:16]
    return SynthConfig(
        run_name=run_name,
        output_dir=out_dir,
        base_dir=base_dir,
        seed=int(raw.get("seed", 42)),
        resume=bool(raw.get("resume", True)),
        progress=bool(raw.get("progress", True)),
        seeds=tuple(seeds),
        personas_path=personas_path,
        prompt_model=prompt_model,
        teacher_model=teacher_model,
        simulator_model=simulator_model,
        strategies=strategies,
        filler=filler,
        budget=budget,
        export=export,
        fingerprint=samples_fp,
        tasks_fingerprint=tasks_fp,
        samples_fingerprint=samples_fp,
    )


def load_synth_recipe(path: str | Path) -> SynthConfig:
    recipe_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError("invalid_synth_config", str(exc), str(recipe_path)) from exc
    return parse_synth_config(raw, recipe_path.parent, str(recipe_path))
