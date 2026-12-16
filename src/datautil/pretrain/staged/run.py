"""run stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from datautil.pretrain.index import (
    atomic_json,
)
from datautil.pretrain.staged.exact import gather_exact_keep, reduce_exact
from datautil.pretrain.staged.export import export_final
from datautil.pretrain.staged.extract import extract_verify_file, verify_shard
from datautil.pretrain.staged.jobs import StageStop, stage_jobs, summary
from datautil.pretrain.staged.plan import make_plan, output_lock, plan_at
from datautil.pretrain.staged.prepare import prepare_file
from datautil.pretrain.staged.sketch import bucket_file, reduce_buckets, signature_file
from datautil.pretrain.staged.verify import verify_plan_shard

def run(args):
    if args.profile != "astrai-100b":
        raise RuntimeError("Unsupported deduplication profile")
    output = str(args.output.resolve())
    plan = make_plan(args)
    root = Path(output)
    plan_path = root / "plan.json"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "run.lock"
    with output_lock(lock):
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise RuntimeError(
                    "Output belongs to a different manifest or dedup configuration"
                )
        elif any(path.name not in {"run.log", "run.lock"} for path in root.iterdir()):
            raise RuntimeError(
                "Output has dedup results but no matching plan.json; use a new output directory"
            )
        else:
            atomic_json(plan_path, plan)
        plan_at.cache_clear()
        budget = {
            "done": 0,
            "limit": getattr(args, "stop_after_tasks", 0)
            or getattr(args, "stop_after_groups", 0),
        }
        workers = args.workers
        atomic_json(root / "status.json", summary(output, "prepare"))
        shared_pool = (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
            if workers > 1
            else None
        )
        try:
            stage_jobs(
                output,
                "prepare",
                prepare_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "exact",
                reduce_exact,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "exact_keep",
                gather_exact_keep,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "signatures",
                signature_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "buckets",
                bucket_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "candidates",
                reduce_buckets,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify_plan",
                verify_plan_shard,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify_extract",
                extract_verify_file,
                plan["selected"],
                workers,
                budget,
                pool=shared_pool,
            )
            stage_jobs(
                output,
                "verify",
                verify_shard,
                list(range(plan["shards"])),
                workers,
                budget,
                pool=shared_pool,
            )
            started = time.perf_counter()
            export_final(output)
            timings_path = root / "stage_timings.json"
            timings = json.loads(timings_path.read_text())
            timings["final"] = {"last_wall_seconds": time.perf_counter() - started}
            atomic_json(timings_path, timings)
            complete = len(plan["selected"]) == len(plan["files"])
            result = summary(output, "finished", complete)
            atomic_json(root / "status.json", result)
            if complete:
                atomic_json(root / "manifest.json", result)
            return result
        except StageStop as exc:
            result = summary(output, str(exc))
            atomic_json(root / "status.json", result)
            return result
        finally:
            if shared_pool is not None:
                shared_pool.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["astrai-100b"], required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--candidate-cap", type=int, default=2000)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--stop-after-tasks", type=int, default=0)
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.candidate_cap < 1
        or args.max_files < 0
        or args.stop_after_tasks < 0
    ):
        parser.error("invalid numeric options")
    run(args)

