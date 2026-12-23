from __future__ import annotations

import io
import json
from contextlib import redirect_stderr
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from datautil.application.commands import execute
from datautil.application.operations import PIPELINE_OPERATIONS, Operation
from datautil.application.parser import build_parser
from datautil.application.results import CommandResult, CommandSpec
from datautil.common.errors import DataError

_PATH_KEYS = frozenset(
    {
        "input",
        "output",
        "train",
        "test",
        "groups",
        "groups_out",
        "apply",
        "report",
        "labels",
        "rules",
        "references",
    }
)


@dataclass
class OperationResult:
    datasets: dict[str, str] = field(default_factory=dict)
    reports: dict[str, str] = field(default_factory=dict)
    messages: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class PlannedStep:
    identifier: str
    operation: str
    spec: CommandSpec
    datasets: dict[str, str]
    reports: dict[str, str]


def _resolve_path(base: Path, raw: str) -> str:
    return str(base / raw) if not Path(raw).is_absolute() else str(raw)


class PipelineRunner:
    """Validate and execute a reproducible sequence of canonical CLI operations.

    All steps, dataset references, and command arguments are statically
    validated before step 1 begins so configuration errors fail immediately.
    """

    def plan(self, config_path: str) -> list[PlannedStep]:
        try:
            config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise DataError("invalid_pipeline", str(exc), config_path) from exc
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("steps"), list)
            or config.get("version", 1) != 1
        ):
            raise DataError("invalid_pipeline", "Pipeline needs a steps list")

        parser = build_parser()
        base = Path(config_path).resolve().parent
        used: set[str] = set()
        known_datasets: dict[str, str] = {}
        planned: list[PlannedStep] = []

        for step in config["steps"]:
            if (
                not isinstance(step, dict)
                or not isinstance(step.get("id"), str)
                or not isinstance(step.get("command"), str)
            ):
                raise DataError("invalid_pipeline", "Each step needs id and command")
            identifier = step["id"]
            if identifier in used:
                raise DataError("invalid_pipeline", f"Duplicate step ID {identifier}")
            used.add(identifier)
            command = step["command"]
            try:
                operation = Operation(command)
            except ValueError as exc:
                raise DataError(
                    "invalid_pipeline", f"Unsupported pipeline command {command}"
                ) from exc
            if operation not in PIPELINE_OPERATIONS:
                raise DataError(
                    "invalid_pipeline", f"Unsupported pipeline command {command}"
                )
            args = [operation.value]
            for key, value in step.items():
                if key in {"id", "command"}:
                    continue
                if isinstance(value, str) and value.startswith("@"):
                    reference = value[1:]
                    if reference not in known_datasets:
                        raise DataError(
                            "invalid_pipeline",
                            f"Unknown dataset reference @{reference}",
                        )
                    value = known_datasets[reference]
                elif (
                    key in _PATH_KEYS
                    and isinstance(value, str)
                    and value != "-"
                    and not Path(value).is_absolute()
                ):
                    value = str(base / value)
                elif key == "references" and isinstance(value, list):
                    value = [
                        item if Path(str(item)).is_absolute() else str(base / str(item))
                        for item in value
                    ]
                elif key == "format_config" and isinstance(value, list):
                    value = [_resolve_path(base, item) for item in value]
                elif (
                    key == "format_config"
                    and isinstance(value, str)
                    and not Path(value).is_absolute()
                ):
                    value = str(base / value)
                if key in {"id", "command"}:
                    continue
                flag = "--" + key.replace("_", "-")
                if key == "input":
                    args.append(str(value))
                elif (
                    key == "rules" and operation is Operation.CLEAN and isinstance(value, list)
                ):
                    args.extend(
                        ["--rules-json", json.dumps({"version": 1, "rules": value})]
                    )
                elif isinstance(value, bool):
                    if value:
                        args.append(flag)
                elif isinstance(value, list):
                    for item in value:
                        args.extend([flag, str(item)])
                elif value is not None:
                    args.extend([flag, str(value)])

            error_stream = io.StringIO()
            try:
                with redirect_stderr(error_stream):
                    parsed = parser.parse_args(args)
            except SystemExit as exc:
                detail = (
                    error_stream.getvalue().strip()
                    or f"Invalid arguments for step {identifier}"
                )
                raise DataError("invalid_pipeline", detail) from exc

            step_datasets: dict[str, str] = {}
            step_reports: dict[str, str] = {}
            if operation is Operation.CHECK and "output" in step:
                step_reports[identifier] = _resolve_path(base, step["output"])
            elif "output" in step:
                step_datasets[identifier] = _resolve_path(base, step["output"])
            elif "train" in step:
                step_datasets[identifier + ".train"] = _resolve_path(base, step["train"])
                step_datasets[identifier + ".test"] = _resolve_path(base, step["test"])
            if "groups_out" in step:
                step_datasets[identifier + ".groups"] = _resolve_path(
                    base, step["groups_out"]
                )
            if "report" in step:
                step_reports[identifier] = _resolve_path(base, step["report"])

            known_datasets.update(step_datasets)
            planned.append(
                PlannedStep(
                    identifier=identifier,
                    operation=operation.value,
                    spec=CommandSpec(parsed.command, vars(parsed)),
                    datasets=step_datasets,
                    reports=step_reports,
                )
            )
        return planned

    def run(
        self, config_path: str, on_step: Callable[[CommandResult], None] | None = None
    ) -> OperationResult:
        try:
            raw_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            raw_cfg = None
        if isinstance(raw_cfg, dict) and raw_cfg.get("mode") == "sft-recipe":
            from datautil.conversation.recipe import run_sft_recipe

            manifest = run_sft_recipe(config_path)
            result = OperationResult()
            if manifest.get("train_files"):
                result.datasets["train"] = manifest["train_files"][0]
            if manifest.get("val_files"):
                result.datasets["val"] = manifest["val_files"][0]
            result.reports["manifest"] = manifest["manifest_path"]
            result.reports["audit_report"] = manifest["audit_report_path"]
            return result
        if isinstance(raw_cfg, dict) and raw_cfg.get("mode") == "sft-synth":
            from datautil.conversation.synth import run_sft_synth

            manifest = run_sft_synth(config_path)
            result = OperationResult()
            if manifest.get("train_files"):
                result.datasets["train"] = manifest["train_files"][0]
            result.reports["manifest"] = manifest["manifest_path"]
            result.reports["synth_report"] = manifest["synth_report_path"]
            return result
        planned_steps = self.plan(config_path)
        result = OperationResult()
        for step in planned_steps:
            command_result = execute(step.spec)
            if on_step is None:
                result.messages.extend(command_result.messages)
            else:
                on_step(command_result)
            status = command_result.exit_code
            if status != 0:
                raise DataError(
                    "pipeline_step_failed",
                    f"Step {step.identifier} exited with {status}",
                )
            result.datasets.update(step.datasets)
            result.reports.update(step.reports)
        return result
