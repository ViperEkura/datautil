"""jobs stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from datautil.pretrain.index import (
    SCHEMA_VERSION,
    atomic_json,
)
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.types import EDGE, PAIR

def job_path(output, stage, job):
    return Path(output) / stage / f"{job:04d}"


def completed(output, stage, job):
    path = job_path(output, stage, job)
    marker = path / "complete.json"
    if not marker.exists():
        return False
    metadata = json.loads(marker.read_text())
    for name, size in metadata["outputs"].items():
        child = path / name
        if not child.is_file() or child.stat().st_size != size:
            raise RuntimeError(f"Incomplete committed stage output: {child}")
    return True


def begin_job(output, stage, job):
    parent = Path(output) / stage
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".tmp-{job:04d}-", dir=parent))


def finish_job(output, stage, job, temporary, stats):
    outputs = {}
    for path in temporary.rglob("*"):
        if path.is_file():
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
            outputs[str(path.relative_to(temporary))] = path.stat().st_size
    atomic_json(temporary / "complete.json", {"outputs": outputs, "stats": stats})
    target = job_path(output, stage, job)
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite committed stage output: {target}")
    temporary.replace(target)
    return stats


def read_array(path, dtype):
    if not path.exists():
        return np.empty(0, dtype=dtype)
    if path.stat().st_size % dtype.itemsize:
        raise RuntimeError(f"Truncated binary stage output: {path}")
    return np.fromfile(path, dtype=dtype)


def write_array(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        values.tofile(stream)


def append_parts(path, values, parts):
    if not len(values):
        return
    order = np.argsort(parts, kind="stable")
    parts, values = parts[order], values[order]
    boundaries = np.r_[0, np.flatnonzero(parts[1:] != parts[:-1]) + 1, len(parts)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        with (path / f"part-{int(parts[start]):04d}.bin").open("ab") as stream:
            values[start:end].tofile(stream)


class ShardedBinWriter:
    """Buffer partitioned numpy records per shard to avoid per-batch open/close churn."""

    def __init__(self, directory, shards, dtype, flush_bytes=262144):
        self.directory = Path(directory)
        self.shards = shards
        self.itemsize = np.dtype(dtype).itemsize
        self.flush_items = max(1, flush_bytes // self.itemsize)
        self._buffers = [[] for _ in range(shards)]
        self._counts = [0] * shards

    def write(self, values, parts):
        if not len(values):
            return
        order = np.argsort(parts, kind="stable")
        sorted_parts = parts[order]
        sorted_values = values[order]
        change = np.flatnonzero(sorted_parts[1:] != sorted_parts[:-1]) + 1
        starts = np.empty(len(change) + 1, dtype=np.intp)
        ends = np.empty(len(change) + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = change
        ends[:-1] = change
        ends[-1] = len(sorted_parts)
        buffers = self._buffers
        counts = self._counts
        flush_items = self.flush_items
        for start, end in zip(starts.tolist(), ends.tolist()):
            part = int(sorted_parts[start])
            chunk = sorted_values[start:end]
            buffers[part].append(chunk)
            counts[part] += len(chunk)
            if counts[part] >= flush_items:
                self._flush_part(part)

    def _flush_part(self, part):
        chunks = self._buffers[part]
        if not chunks:
            return
        with (self.directory / f"part-{part:04d}.bin").open("ab") as stream:
            for chunk in chunks:
                chunk.tofile(stream)
        chunks.clear()
        self._counts[part] = 0

    def close(self):
        for part in range(self.shards):
            if self._buffers[part]:
                self._flush_part(part)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def summary(output, stage, complete=False):
    plan = plan_at(output)
    categories, entries = {}, []
    for file_id, item in enumerate(plan["files"]):
        prep_path = job_path(output, "prepare", file_id) / "complete.json"
        stats = json.loads(prep_path.read_text())["stats"] if prep_path.exists() else {}
        rows, filtered, valid = (
            stats.get("rows", 0),
            stats.get("filtered", 0),
            stats.get("valid", 0),
        )
        exact_keep = job_path(output, "exact_keep", file_id) / "rows.u64"
        exact_kept = exact_keep.stat().st_size // 8 if exact_keep.exists() else valid
        final_keep = Path(output) / "keep" / f"{file_id:04d}.u64"
        kept = final_keep.stat().st_size // 8 if final_keep.exists() else exact_kept
        totals = categories.setdefault(item["category"], Counter())
        totals.update(
            rows=rows,
            kept=kept,
            exact=valid - exact_kept,
            near=exact_kept - kept,
            filtered=filtered,
        )
        entries.append(
            {
                "file_id": file_id,
                "category": item["category"],
                "source": item["output_file"],
                "source_bytes": item["bytes"],
                "rows": rows,
                "kept": kept,
                "completed_row_groups": item["row_groups"] if rows else 0,
                "keep_index": f"keep/{file_id:04d}.u64"
                if final_keep.exists()
                else None,
            }
        )
    return {
        "status": "complete" if complete else "partial",
        "stage": stage,
        "algorithm": "global blake2b-128 exact; 128-permutation MinHash/LSH candidates with full-content Jaccard and code/math verification; L3 exact-only",
        "schema": SCHEMA_VERSION,
        "config_id": plan["config_id"],
        "index_format": "little-endian uint64 source row numbers, zero based",
        "audit_format": {"exact": PAIR.descr, "near": EDGE.descr},
        "categories": categories,
        "files": entries,
    }


class StageStop(Exception):
    pass


def stage_jobs(output, stage, function, jobs, workers, budget, pool=None):
    started = time.perf_counter()
    pending_jobs = [(output, job) for job in jobs if not completed(output, stage, job)]
    total, done = len(jobs), len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(f"stage={stage} completed={done}/{total} resume=skip", flush=True)
        return
    tasks = iter(pending_jobs)
    owned_pool = False
    if pool is None and workers > 1 and len(pending_jobs) > 1:
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(pending_jobs)), mp_context=get_context("spawn")
        )
        owned_pool = True
    try:
        futures = {}
        if pool is not None:
            max_inflight = (
                min(workers * 2, budget["limit"] - budget["done"])
                if budget["limit"]
                else workers * 2
            )
            for _ in range(max(1, max_inflight)):
                task = next(tasks, None)
                if task is None:
                    break
                futures[pool.submit(function, task)] = task
        while futures or pool is None:
            if pool is None:
                task = next(tasks, None)
                if task is None:
                    break
                completed_batch = [(task, function(task))]
            else:
                ready, _ = wait(futures, return_when=FIRST_COMPLETED)
                completed_batch = []
                for future in ready:
                    task = futures.pop(future)
                    completed_batch.append((task, future.result()))
            for task, result in completed_batch:
                done += 1
                budget["done"] += 1
                print(
                    f"stage={stage} task={task[1]} completed={done}/{total} stats={json.dumps(result)}",
                    flush=True,
                )
                if done % 10 == 0 or done == total:
                    atomic_json(Path(output) / "status.json", summary(output, stage))
                if budget["limit"] and budget["done"] >= budget["limit"]:
                    for pending in futures:
                        pending.cancel()
                    raise StageStop(stage)
                if pool is not None:
                    following = next(tasks, None)
                    if following is not None:
                        futures[pool.submit(function, following)] = following
    finally:
        if owned_pool and pool is not None:
            pool.shutdown(cancel_futures=True)
        timings_path = Path(output) / "stage_timings.json"
        timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
        previous = timings.get(stage, {})
        elapsed = time.perf_counter() - started
        timings[stage] = {
            "last_wall_seconds": elapsed,
            "total_wall_seconds": previous.get("total_wall_seconds", 0) + elapsed,
            "workers": workers,
            "completed_jobs": sum(completed(output, stage, job) for job in jobs),
            "total_jobs": total,
        }
        atomic_json(timings_path, timings)

