"""export stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import json
import os
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import numpy as np
from datautil.pretrain.index import (
    atomic_json,
)
from datautil.pretrain.staged.jobs import job_path, read_array, write_array
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.prepare import validate_source
from datautil.pretrain.staged.types import EDGE, MASK32, PAIR, U64
from datautil.pretrain.staged.verify import sample_add

def resolve_edges(keep_flags, offsets, edges, ranks):
    """Delete only when the directly verified representative is still retained."""
    if not len(edges):
        return np.empty(0, dtype=EDGE)
    edges = edges[
        np.lexsort(
            (edges["keep"], np.asarray(ranks)[edges["keep"] >> 32], edges["lose"])
        )
    ]
    bounds = np.r_[
        0, np.flatnonzero(edges["lose"][1:] != edges["lose"][:-1]) + 1, len(edges)
    ]
    removed = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        lose = int(edges[start]["lose"])
        position = int(offsets[lose >> 32]) + (lose & MASK32)
        if not keep_flags[position]:
            continue
        for edge in edges[start:end]:
            keep = int(edge["keep"])
            kept_position = int(offsets[keep >> 32]) + (keep & MASK32)
            if keep_flags[kept_position]:
                keep_flags[position] = False
                removed.append((lose, keep, float(edge["score"])))
                break
    return np.array(removed, dtype=EDGE)


def export_final(output):
    plan = plan_at(output)
    for file_id in plan["selected"]:
        validate_source(plan, file_id)
    marker = Path(output) / "final.done.json"
    if marker.exists():
        expected = json.loads(marker.read_text())["outputs"]
        for name, size in expected.items():
            path = Path(output) / name
            if not path.exists() or path.stat().st_size != size:
                raise RuntimeError(f"Incomplete final output: {path}")
        return
    offsets = np.r_[
        0, np.cumsum([item["rows"] for item in plan["files"]], dtype=np.uint64)
    ]
    flags = np.zeros(int(offsets[-1]), dtype=bool)
    exact_rows = {}
    for file_id in plan["selected"]:
        rows = read_array(job_path(output, "exact_keep", file_id) / "rows.u64", U64)
        exact_rows[file_id] = rows
        flags[(offsets[file_id] + rows).astype(np.int64)] = True
    outputs, removed_arrays = {}, []
    final_samples = defaultdict(list)
    audit = Path(output) / "audit"
    audit.mkdir(exist_ok=True)
    keep_dir = Path(output) / "keep"
    keep_dir.mkdir(exist_ok=True)
    for file_id in plan["selected"]:
        category = plan["files"][file_id]["category"]
        edges = np.concatenate(
            [
                read_array(
                    job_path(output, "verify", shard) / "edges" / f"{file_id:04d}.bin",
                    EDGE,
                )
                for shard in range(plan["shards"])
            ]
        )
        removed = resolve_edges(flags, offsets, edges, plan["ranks"])
        removed_arrays.append(removed)
        target = audit / f"near-{file_id:04d}.bin"
        write_array(target, removed)
        outputs[str(target.relative_to(output))] = target.stat().st_size
        for edge in removed:
            sample_add(
                final_samples,
                category,
                {
                    "lose": int(edge["lose"]),
                    "keep": int(edge["keep"]),
                    "score": float(edge["score"]),
                    "reason": "near_removed",
                },
            )
        rows = exact_rows.pop(file_id)
        rows = rows[flags[(offsets[file_id] + rows).astype(np.int64)]]
        target = keep_dir / f"{file_id:04d}.u64"
        write_array(target, rows)
        outputs[str(target.relative_to(output))] = target.stat().st_size
    aliases = (
        np.concatenate(removed_arrays) if removed_arrays else np.empty(0, dtype=EDGE)
    )
    aliases = aliases[np.argsort(aliases["lose"])]
    for shard in range(plan["shards"]):
        pairs = read_array(job_path(output, "exact", shard) / "duplicates.bin", PAIR)
        if len(aliases) and len(pairs):
            locations = np.searchsorted(aliases["lose"], pairs["keep"])
            valid = locations < len(aliases)
            matches = np.flatnonzero(valid)
            matches = matches[
                aliases["lose"][locations[matches]] == pairs["keep"][matches]
            ]
            pairs["keep"][matches] = aliases["keep"][locations[matches]]
        target = audit / f"exact-{shard:04d}.bin"
        write_array(target, pairs)
        outputs[str(target.relative_to(output))] = target.stat().st_size
    atomic_json(
        audit / "near_samples.json",
        {
            category: [entry[3] for entry in heap]
            for category, heap in final_samples.items()
        },
    )
    candidate_samples = defaultdict(dict)
    for shard in range(plan["shards"]):
        path = job_path(output, "verify", shard) / "samples.json"
        for category, records in json.loads(path.read_text()).items():
            for record in records:
                candidate_samples[category][(record["lose"], record["keep"])] = record
    atomic_json(
        audit / "candidate_samples.json",
        {
            category: sorted(records.values(), key=lambda record: record["sample_key"])[
                :100
            ]
            for category, records in candidate_samples.items()
        },
    )
    for name in outputs:
        with (Path(output) / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    atomic_json(marker, {"outputs": outputs})

