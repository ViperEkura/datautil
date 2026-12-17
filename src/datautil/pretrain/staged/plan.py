"""plan stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import pyarrow.parquet as pq
from datautil.pretrain.index import (
    SCHEMA_VERSION,
    near_group,
    ordered_files,
    processing_order,
)

@lru_cache(maxsize=4)
def plan_at(output):
    plan = json.loads((Path(output) / "plan.json").read_text(encoding="utf-8"))
    if plan["pipeline_code_sha256"] != code_identity():
        raise RuntimeError(
            "Dedup code changed after this output was created; use a fresh output"
        )
    return plan


def code_identity():
    from datautil.common import minhash
    from datautil.pretrain import index

    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    digest.update(Path(index.__file__).read_bytes())
    digest.update(Path(minhash.__file__).read_bytes())
    return digest.hexdigest()


def make_plan(args):
    manifest_path = args.manifest.resolve()
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("status") != "downloaded":
        raise RuntimeError("Input manifest is not marked downloaded")
    files = ordered_files(manifest)
    if not files:
        raise RuntimeError("Input manifest has no files")
    for item in files:
        source = (manifest_path.parent / item["output_file"]).resolve()
        if (
            not source.is_relative_to(manifest_path.parent)
            or not source.is_file()
            or source.stat().st_size != item["bytes"]
        ):
            raise RuntimeError(
                f"Missing, size mismatch, or source escapes manifest: {source}"
            )
        metadata = pq.ParquetFile(source).metadata
        item["rows"], item["row_groups"] = metadata.num_rows, metadata.num_row_groups
        item["mtime_ns"] = source.stat().st_mtime_ns
        if metadata.num_rows >= 1 << 32:
            raise RuntimeError(
                "A source file exceeds the 32-bit document row identifier"
            )
    order = processing_order(files)
    selected = [file_id for file_id, _ in order[: args.max_files or None]]
    ranks = [0] * len(files)
    for rank, (file_id, _) in enumerate(order):
        ranks[file_id] = rank
    domains = {
        name: i
        for i, name in enumerate(
            sorted(
                {
                    near_group(item["category"])
                    for item in files
                    if near_group(item["category"]) is not None
                }
            )
        )
    }
    shards = getattr(args, "shards", 64)
    if shards < 1 or shards > 256:
        raise RuntimeError("shards must be between 1 and 256")
    plan = {
        "schema": SCHEMA_VERSION,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "pipeline_code_sha256": code_identity(),
        "raw_root": str(manifest_path.parent),
        "files": files,
        "selected": selected,
        "ranks": ranks,
        "domains": domains,
        "shards": shards,
        "candidate_cap": args.candidate_cap,
        "datasketch_version": version("datasketch"),
        "pygments_version": version("Pygments"),
        "minhash_permutations": 128,
        "minhash_scheme": "legacy",
        "feature_hash": "crc32-candidate-only",
        "minhash_seed": 42,
        "bands": 16,
        "hashes_per_band": 8,
        "verification_shard_policy": "1024-row blocks mixed with source file id",
        "verification": {
            "web": 0.9,
            "code": 0.95,
            "math": 0.95,
            "code_guard": "identical lexical tokens excluding comments/whitespace",
            "math_guard": "identical number/formula sequence",
            "min_distinct_features": 20,
            "minhash_prefilter_min_agreement": 0.5,
            "large_bucket_policy": "all pairs up to 32 members; eight priority anchors above 32; unmatched records retained",
        },
    }
    plan["config_id"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True).encode()
    ).hexdigest()
    return plan


@contextmanager
def output_lock(path):
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                if not path.stat().st_size:
                    stream.write(b"0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another dedup process owns this output directory"
            ) from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)

