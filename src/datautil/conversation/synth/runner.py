"""End-to-end two-stage OpenAI-compatible SFT synthesis runner (mode: sft-synth)."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

from datautil.common.errors import DataError
from datautil.common.plugins import load_plugin
from datautil.common.progress import ProgressBar
from datautil.common.storage import output_writer
from datautil.conversation.synth._filler_schema import canonical_tools_json
from datautil.conversation.synth.checkpoint import SynthCheckpoint
from datautil.conversation.synth.client import BudgetExhaustedError, BudgetTracker, OpenAIToolClient
from datautil.conversation.synth.config import StrategySpec, SynthConfig, load_synth_recipe
from datautil.conversation.synth.fillers import GeneratedSample, TrajectoryFiller, register_builtin_fillers
from datautil.conversation.synth.seeds import SeedPool, load_seed_pool
from datautil.conversation.synth.strategies import TaskSpec, TaskStrategy, register_builtin_strategies
from datautil.conversation.synth.verifiers import register_builtin_verifiers
from datautil.conversation.text import normalize_text


def _prompt_dedup_key(task: TaskSpec) -> str:
    norm = normalize_text(task.user_prompt)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _task_prefix_key(task: TaskSpec) -> tuple[str, str, str, str]:
    """Group tasks by shared KV prefix components: (system_prompt, canonical_tools, source_sig, user_prefix)."""
    src = str(task.metadata.get("source_text") or "")
    src_sig = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16] if src else ""
    return (
        task.system_prompt or "",
        canonical_tools_json(task.tools),
        src_sig,
        task.user_prompt[:256],
    )


def _load_strategy(spec: StrategySpec) -> TaskStrategy:
    return load_plugin("synth_strategy", spec.name, **spec.options)


def _load_filler(config: SynthConfig) -> TrajectoryFiller:
    if config.filler.plugin:
        opts = dict(config.filler.options or {})
        try:
            return load_plugin("synth_filler", config.filler.plugin, config=config.filler, **opts)
        except TypeError:
            return load_plugin("synth_filler", config.filler.plugin, **opts)
    return load_plugin(
        "synth_filler",
        config.filler.mode,
        config=config.filler,
        prompt_model_name=config.prompt_model.model,
    )


def _normalize_parquet_synth_row(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize synthesized OpenAI rows for Arrow-safe Parquet while preserving tool_calls list schema."""
    out: dict[str, Any] = {"id": str(item.get("id", ""))}
    raw_msgs = item.get("messages") or []
    norm_msgs: list[dict[str, Any]] = []
    for m in raw_msgs:
        calls = m.get("tool_calls")
        norm_calls = (
            [
                {
                    "id": str(c["id"]),
                    "type": "function",
                    "function": {
                        "name": str(c["function"]["name"]),
                        "arguments": str(c["function"]["arguments"]),
                    },
                }
                for c in calls
            ]
            if calls
            else None
        )
        norm_msgs.append(
            {
                "role": str(m.get("role", "")),
                "content": str(m.get("content", "") or ""),
                "reasoning_content": str(m["reasoning_content"]) if m.get("reasoning_content") else None,
                "tool_calls": norm_calls,
                "tool_call_id": str(m["tool_call_id"]) if m.get("tool_call_id") is not None else None,
                "name": str(m["name"]) if m.get("name") is not None else None,
            }
        )
    out["messages"] = norm_msgs
    if "tools" in item and item["tools"] is not None:
        out["tools"] = (
            item["tools"] if isinstance(item["tools"], str) else json.dumps(item["tools"], ensure_ascii=False)
        )
    if "_lineage" in item and item["_lineage"] is not None:
        out["_lineage"] = dict(item["_lineage"])
    return out


def _write_sharded_synth(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    fmt: str,
    num_shards: int,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".parquet" if fmt == "parquet" else ".jsonl"
    shards = max(1, min(num_shards, max(1, len(rows))))
    written: list[str] = []
    for s in range(shards):
        chunk = rows[s::shards]
        fname = f"train-{s:05d}-of-{shards:05d}{ext}" if shards > 1 else f"train{ext}"
        fpath = out_dir / fname
        with output_writer(str(fpath)) as writer:
            for row in chunk:
                writer.write(_normalize_parquet_synth_row(row) if fmt == "parquet" else row)
        written.append(str(fpath))
    return written


def _classify_failure_reason(exc: DataError) -> str:
    msg = str(exc)
    for prefix in ("hygiene:", "code_lint:", "constraints:", "thinking_bounds:", "tool_schema:"):
        if prefix in msg:
            return prefix[:-1]
    return exc.code or "fill_error"


def _render_report(manifest: dict[str, Any]) -> str:
    usage = manifest["usage"]
    hit_rate = float(usage.get("prompt_cache_hit_rate", 0.0))
    lines = [
        f"# SFT Synthesis Report — {manifest['run_name']}",
        "",
        f"- **Stop reason**: `{manifest['stop_reason']}`",
        f"- **Target samples**: `{manifest['target_samples']}`",
        f"- **Generated samples**: `{manifest['samples_generated']}` (resumed: `{manifest['samples_resumed']}`)",
        f"- **Tasks proposed**: `{manifest['tasks_proposed']}` (resumed: `{manifest['tasks_resumed']}`, deduped: `{manifest.get('tasks_deduped', 0)}`)",
        f"- **Proposal errors**: `{manifest['proposal_errors']}` | **Fill failures**: `{manifest['fill_failures']}`",
        f"- **Thinking samples**: `{manifest['thinking_samples']}` | **Tool-call samples**: `{manifest['tool_call_samples']}`",
        (
            f"- **Requests**: `{usage['requests']}` | **Prompt tokens**: `{usage['prompt_tokens']}` "
            f"(cached: `{usage.get('cached_prompt_tokens', 0)}`, {hit_rate:.1%}) | "
            f"**Completion tokens**: `{usage['completion_tokens']}` "
            f"(reasoning: `{usage.get('reasoning_tokens', 0)}`) | **Total tokens**: `{usage['total_tokens']}`"
        ),
        f"- **Elapsed**: `{manifest['elapsed_sec']}s`",
        "",
        "## Strategy Breakdown",
        "",
        "| Strategy | Generated Samples |",
        "| --- | ---: |",
    ]
    for strat, cnt in sorted(manifest["strategy_counts"].items()):
        lines.append(f"| `{strat}` | {cnt} |")
    if manifest.get("failure_reasons"):
        lines.extend(["", "## Failure / Verifier Rejection Breakdown", "", "| Reason | Count |", "| --- | ---: |"])
        for reason, cnt in sorted(manifest["failure_reasons"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{reason}` | {cnt} |")
    lines.extend(["", "## Output Files", ""])
    for path in manifest["train_files"]:
        lines.append(f"- `{path}`")
    lines.append("")
    return "\n".join(lines)


class SynthRunner:
    """Orchestrates seed loading, weighted strategy proposal, trajectory filling, checkpointing, and export."""

    def __init__(
        self,
        config: SynthConfig,
        *,
        prompt_client: Any | None = None,
        teacher_client: Any | None = None,
        simulator_client: Any | None = None,
    ) -> None:
        self.config = config
        self._injected_prompt = prompt_client
        self._injected_teacher = teacher_client
        self._injected_simulator = simulator_client

    def run(self) -> dict[str, Any]:
        t0 = time.monotonic()
        register_builtin_strategies()
        register_builtin_fillers()
        register_builtin_verifiers()

        cfg = self.config
        pool: SeedPool = load_seed_pool(
            cfg.seeds, personas_path=cfg.personas_path, tool_pool_path=cfg.filler.tool_pool
        )
        strategies = [_load_strategy(spec) for spec in cfg.strategies]
        weights = [spec.weight for spec in cfg.strategies]
        filler = _load_filler(cfg)

        cache_dir = cfg.output_dir / ".cache"
        checkpoint = SynthCheckpoint(
            cache_dir,
            cfg.fingerprint,
            tasks_fingerprint=cfg.tasks_fingerprint or cfg.fingerprint,
        )
        if not cfg.resume:
            checkpoint.clear()

        existing_tasks = checkpoint.load_tasks() if cfg.resume else []
        existing_samples = checkpoint.load_samples() if cfg.resume else []
        failed_task_ids = checkpoint.load_failed_task_ids() if cfg.resume else set()
        completed_task_ids = {s.task_id for s in existing_samples} | failed_task_ids
        pending_tasks = [t for t in existing_tasks if t.task_id not in completed_task_ids]
        seen_prompt_keys: set[str] = {_prompt_dedup_key(t) for t in existing_tasks}
        consumed_seeds = {sid for t in existing_tasks for sid in t.seed_ids}
        for strat in strategies:
            marker = getattr(strat, "mark_consumed_seeds", None)
            if callable(marker) and consumed_seeds:
                marker(consumed_seeds)

        samples: list[GeneratedSample] = list(existing_samples)
        tasks_resumed = len(existing_tasks)
        samples_resumed = len(existing_samples)
        tasks_proposed_new = 0
        tasks_deduped = 0
        proposal_errors = 0
        fill_failures = 0
        failure_reasons: Counter[str] = Counter()
        stop_reason = "target_reached"

        rng = random.Random(cfg.seed)
        budget = BudgetTracker(cfg.budget)
        target = cfg.budget.target_samples

        def _accept_proposed(proposed: list[TaskSpec]) -> int:
            nonlocal tasks_proposed_new, tasks_deduped
            added = 0
            for task in proposed:
                pkey = _prompt_dedup_key(task)
                if pkey in seen_prompt_keys:
                    tasks_deduped += 1
                    continue
                seen_prompt_keys.add(pkey)
                checkpoint.append_task(task)
                pending_tasks.append(task)
                tasks_proposed_new += 1
                added += 1
            return added

        if len(samples) < target:
            p_client = OpenAIToolClient(cfg.prompt_model, budget=budget, injected_client=self._injected_prompt)
            t_client = OpenAIToolClient(cfg.teacher_model, budget=budget, injected_client=self._injected_teacher)
            s_client = OpenAIToolClient(cfg.simulator_model, budget=budget, injected_client=self._injected_simulator)

            max_consecutive_errors = max(6, target * 2)
            consecutive_errors = 0

            with (
                checkpoint,
                p_client,
                t_client,
                s_client,
                ProgressBar("sft-synth", total=target, enabled=cfg.progress) as pbar,
            ):
                if samples:
                    pbar.update(min(len(samples), target), note=f"resumed={len(samples):,}")
                while len(samples) < target and not budget.is_exhausted():
                    remaining = target - len(samples)
                    empty_proposal_rounds = 0

                    # Stage 1: Propose tasks when pending queue is shorter than remaining samples
                    while len(pending_tasks) < remaining and not budget.is_exhausted():
                        deficit = remaining - len(pending_tasks)
                        all_local = all(not getattr(st, "requires_prompt_model", True) for st in strategies)
                        n_workers = 1 if all_local else min(cfg.prompt_model.workers, max(1, deficit))
                        if n_workers <= 1:
                            strat = rng.choices(strategies, weights=weights, k=1)[0]
                            child_rng = random.Random(rng.randrange(1 << 30))
                            try:
                                proposed = strat.propose(pool, p_client, child_rng, deficit)
                                added = _accept_proposed(proposed)
                                if added > 0:
                                    consecutive_errors = 0
                                    empty_proposal_rounds = 0
                                else:
                                    empty_proposal_rounds += 1
                                    if all_local:
                                        stop_reason = "seeds_exhausted"
                                        break
                                    if not proposed:
                                        proposal_errors += 1
                                        consecutive_errors += 1
                            except BudgetExhaustedError:
                                stop_reason = "budget_exhausted"
                                break
                            except DataError:
                                proposal_errors += 1
                                consecutive_errors += 1
                        else:
                            per_call = max(1, (deficit + n_workers - 1) // n_workers)
                            jobs = [
                                (rng.choices(strategies, weights=weights, k=1)[0], random.Random(rng.randrange(1 << 30)))
                                for _ in range(n_workers)
                            ]
                            # Group same-strategy calls consecutively for prompt_model KV cache locality
                            jobs.sort(key=lambda pair: str(getattr(pair[0], "name", "")))
                            hit_budget = False
                            batch_added = 0
                            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                                futs = [ex.submit(st.propose, pool, p_client, crng, per_call) for st, crng in jobs]
                                for fut in as_completed(futs):
                                    try:
                                        proposed = fut.result()
                                        added = _accept_proposed(proposed)
                                        batch_added += added
                                        if added > 0:
                                            consecutive_errors = 0
                                    except BudgetExhaustedError:
                                        hit_budget = True
                                        stop_reason = "budget_exhausted"
                                        for pending_f in futs:
                                            pending_f.cancel()
                                    except DataError:
                                        proposal_errors += 1
                                        consecutive_errors += 1
                            if batch_added == 0 and not hit_budget:
                                empty_proposal_rounds += 1
                            else:
                                empty_proposal_rounds = 0
                            if hit_budget:
                                break
                        if consecutive_errors >= max_consecutive_errors:
                            stop_reason = "max_consecutive_errors"
                            break
                        if empty_proposal_rounds >= max(2, len(strategies) * 2):
                            stop_reason = "seeds_exhausted"
                            break

                    if not pending_tasks or stop_reason in {"max_consecutive_errors", "budget_exhausted"}:
                        break

                    # Stage 2: Cluster pending tasks by shared KV prefix so same-doc / same-tools tasks run consecutively
                    pending_tasks.sort(key=_task_prefix_key)
                    wave_size = min(len(pending_tasks), target - len(samples))
                    wave = pending_tasks[:wave_size]
                    pending_tasks = pending_tasks[wave_size:]

                    f_workers = min(cfg.teacher_model.workers, len(wave))
                    if f_workers <= 1:
                        for task in wave:
                            if len(samples) >= target or budget.is_exhausted():
                                break
                            child_rng = random.Random(rng.randrange(1 << 30))
                            try:
                                sample = filler.fill(task, t_client, s_client, pool.tool_pool, child_rng)
                                checkpoint.append_sample(sample)
                                samples.append(sample)
                                consecutive_errors = 0
                                pbar.update(1, note=f"ok={len(samples):,} fail={fill_failures:,}")
                            except BudgetExhaustedError:
                                stop_reason = "budget_exhausted"
                                break
                            except DataError as exc:
                                fill_failures += 1
                                consecutive_errors += 1
                                failure_reasons[_classify_failure_reason(exc)] += 1
                                checkpoint.append_failed_task(task.task_id, str(exc))
                    else:
                        max_in_flight = max(f_workers, f_workers * 4)
                        wave_iter = iter(wave)
                        in_flight: dict[Any, TaskSpec] = {}
                        stop_submitting = False
                        with ThreadPoolExecutor(max_workers=f_workers) as ex:
                            while True:
                                while not stop_submitting and len(in_flight) < max_in_flight:
                                    if len(samples) >= target or budget.is_exhausted():
                                        stop_submitting = True
                                        break
                                    next_task = next(wave_iter, None)
                                    if next_task is None:
                                        stop_submitting = True
                                        break
                                    crng = random.Random(rng.randrange(1 << 30))
                                    fut = ex.submit(filler.fill, next_task, t_client, s_client, pool.tool_pool, crng)
                                    in_flight[fut] = next_task
                                if not in_flight:
                                    break
                                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                                for fut in done:
                                    task = in_flight.pop(fut)
                                    try:
                                        sample = fut.result()
                                        if len(samples) < target:
                                            checkpoint.append_sample(sample)
                                            samples.append(sample)
                                            pbar.update(1, note=f"ok={len(samples):,} fail={fill_failures:,}")
                                        consecutive_errors = 0
                                    except BudgetExhaustedError:
                                        stop_reason = "budget_exhausted"
                                        stop_submitting = True
                                        for pending_f in in_flight:
                                            pending_f.cancel()
                                    except DataError as exc:
                                        fill_failures += 1
                                        consecutive_errors += 1
                                        failure_reasons[_classify_failure_reason(exc)] += 1
                                        checkpoint.append_failed_task(task.task_id, str(exc))
                                    if consecutive_errors >= max_consecutive_errors:
                                        stop_submitting = True
                                        for pending_f in in_flight:
                                            pending_f.cancel()

                    if consecutive_errors >= max_consecutive_errors:
                        stop_reason = "max_consecutive_errors"
                        break
                    if stop_reason == "seeds_exhausted" and not pending_tasks:
                        break

            if len(samples) < target and budget.is_exhausted():
                stop_reason = "budget_exhausted"

        final_samples = samples[:target]
        rows = [s.to_record(include_lineage=cfg.export.include_lineage) for s in final_samples]
        if cfg.export.shuffle and len(rows) > 1:
            rng.shuffle(rows)

        data_dir = cfg.output_dir / "data"
        train_files = _write_sharded_synth(
            rows, data_dir, fmt=cfg.export.format, num_shards=cfg.export.num_shards
        )

        strategy_counts = Counter(str(s.lineage.get("strategy", "unknown")) for s in final_samples)
        thinking_count = sum(
            1
            for s in final_samples
            if any(
                m.get("role") == "assistant"
                and (m.get("reasoning_content") or "<think>" in str(m.get("content", "")).lower())
                for m in s.messages
            )
        )
        tool_call_count = sum(
            1
            for s in final_samples
            if any(m.get("role") == "assistant" and m.get("tool_calls") for m in s.messages)
        )

        manifest_path = cfg.output_dir / "manifest.json"
        report_path = cfg.output_dir / "synth_report.md"
        manifest: dict[str, Any] = {
            "version": 1,
            "mode": "sft-synth",
            "run_name": cfg.run_name,
            "fingerprint": cfg.fingerprint,
            "tasks_fingerprint": cfg.tasks_fingerprint or cfg.fingerprint,
            "stop_reason": stop_reason,
            "target_samples": target,
            "seeds_loaded": len(pool.items),
            "personas_loaded": len(pool.personas),
            "tools_loaded": len(pool.tool_pool),
            "tasks_resumed": tasks_resumed,
            "tasks_proposed": tasks_resumed + tasks_proposed_new,
            "tasks_deduped": tasks_deduped,
            "samples_resumed": samples_resumed,
            "samples_generated": len(final_samples),
            "thinking_samples": thinking_count,
            "tool_call_samples": tool_call_count,
            "proposal_errors": proposal_errors,
            "fill_failures": fill_failures,
            "failure_reasons": dict(failure_reasons),
            "strategy_counts": dict(strategy_counts),
            "usage": budget.snapshot(),
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "train_files": train_files,
            "manifest_path": str(manifest_path),
            "synth_report_path": str(report_path),
        }
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report_path.write_text(_render_report(manifest), encoding="utf-8")
        return manifest


def run_sft_synth(
    recipe_path: str | Path,
    *,
    resume: bool | None = None,
    prompt_client: Any | None = None,
    teacher_client: Any | None = None,
    simulator_client: Any | None = None,
) -> dict[str, Any]:
    """Load an sft-synth YAML recipe and run the synthesis pipeline."""
    cfg = load_synth_recipe(recipe_path)
    if resume is not None and resume != cfg.resume:
        from dataclasses import replace

        cfg = replace(cfg, resume=resume)
    return SynthRunner(
        cfg,
        prompt_client=prompt_client,
        teacher_client=teacher_client,
        simulator_client=simulator_client,
    ).run()
