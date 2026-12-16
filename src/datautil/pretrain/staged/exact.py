"""exact stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import shutil
import numpy as np
from datautil.pretrain.staged.jobs import begin_job, finish_job, job_path, read_array, write_array
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.types import EXACT, MASK32, PAIR, U64

def reduce_exact(task):
    output, shard = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "prepare", file_id) / f"part-{shard:04d}.bin", EXACT
        )
        for file_id in plan["selected"]
    ]
    records = np.concatenate(arrays) if arrays else np.empty(0, dtype=EXACT)
    del arrays
    temporary = begin_job(output, "exact", shard)
    try:
        stats = {"rows": len(records), "kept": 0, "exact": 0}
        if len(records):
            ranks = np.array(plan["ranks"], dtype=np.uint32)
            order = np.lexsort(
                (
                    records["doc"],
                    ranks[records["doc"] >> 32],
                    records["h1"],
                    records["h0"],
                )
            )
            records = records[order]
            first = np.r_[
                True,
                (records["h0"][1:] != records["h0"][:-1])
                | (records["h1"][1:] != records["h1"][:-1]),
            ]
            starts = np.maximum.accumulate(np.where(first, np.arange(len(records)), 0))
            duplicates = np.empty(int((~first).sum()), dtype=PAIR)
            duplicates["lose"] = records["doc"][~first]
            duplicates["keep"] = records["doc"][starts[~first]]
            write_array(temporary / "duplicates.bin", duplicates)
            docs = np.sort(records["doc"][first])
            ids = docs >> 32
            boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(docs)]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                write_array(
                    temporary / "keep" / f"{int(ids[start]):04d}.u64",
                    (docs[start:end] & MASK32).astype(U64),
                )
            stats.update(kept=len(docs), exact=len(duplicates))
        return finish_job(output, "exact", shard, temporary, stats)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def gather_exact_keep(task):
    output, file_id = task
    plan = plan_at(output)
    arrays = [
        read_array(
            job_path(output, "exact", shard) / "keep" / f"{file_id:04d}.u64", U64
        )
        for shard in range(plan["shards"])
    ]
    rows = np.sort(np.concatenate(arrays))
    if len(rows) and (
        rows[-1] >= plan["files"][file_id]["rows"] or np.any(rows[1:] == rows[:-1])
    ):
        raise RuntimeError(f"Invalid exact keep rows for file {file_id}")
    temporary = begin_job(output, "exact_keep", file_id)
    try:
        write_array(temporary / "rows.u64", rows)
        return finish_job(output, "exact_keep", file_id, temporary, {"kept": len(rows)})
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

