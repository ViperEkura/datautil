"""Compare verification artifacts on existing candidates without changing stages.

The reference is a saved manifest_pipeline.py from the previous commit. Source
Parquet and signature files are read only. Trial outputs use temporary folders.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from datautil.pretrain import manifest_pipeline as current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=14)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    if args.limit < 1 or args.rounds < 1:
        parser.error("limit and rounds must be positive")
    spec = importlib.util.spec_from_file_location(
        "previous_verification", args.reference
    )
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    sample = json.loads(args.sample.read_text())
    root = Path(sample["root"])
    plan = json.loads((root / "plan.json").read_text())
    candidates = sample["pairs"]
    if args.balanced:
        groups = {}
        for pair in candidates:
            category = plan["files"][pair[0] >> 32]["category"]
            groups.setdefault(category, []).append(pair)
        candidates = [
            pairs[index]
            for index in range(max(map(len, groups.values())))
            for pairs in groups.values()
            if index < len(pairs)
        ]
    pairs = np.unique(
        np.array([tuple(pair) for pair in candidates[: args.limit]], dtype=current.PAIR)
    )
    original_parquet = pq.ParquetFile

    def trial(module):
        metrics = Counter()
        visits = Counter()

        class MeteredParquet:
            def __init__(self, source, *positional, **keywords):
                self.source = str(source)
                self.inner = original_parquet(source, *positional, **keywords)

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def read_row_group(self, group, *positional, **keywords):
                table = self.inner.read_row_group(group, *positional, **keywords)
                metrics["decoded_bytes"] += table.nbytes
                visits[self.source, group] += 1
                return table

        reads = 0

        def candidate_array(path, dtype):
            nonlocal reads
            reads += 1
            return pairs if reads == 1 else np.empty(0, dtype=current.PAIR)

        with tempfile.TemporaryDirectory(prefix="datautil-verify-bench-") as temporary:
            target = Path(temporary) / "trial"
            target.mkdir()
            with (
                patch.object(module, "plan_at", return_value=plan),
                patch.object(module, "read_array", side_effect=candidate_array),
                patch.object(module, "begin_job", return_value=target),
                patch.object(
                    module,
                    "finish_job",
                    side_effect=lambda output, stage, job, path, stats: stats,
                ),
                patch.object(module.pq, "ParquetFile", MeteredParquet),
            ):
                tick = time.perf_counter()
                stats = module.verify_shard((str(root), 0))
                elapsed = time.perf_counter() - tick
            artifacts = {
                str(path.relative_to(target)): path.read_bytes()
                for path in target.rglob("*")
                if path.is_file()
            }
        gc.collect()
        return (
            elapsed,
            stats,
            artifacts,
            {
                **metrics,
                "row_group_reads": sum(visits.values()),
                "unique_row_groups": len(visits),
            },
        )

    samples = {"previous": [], "current": []}
    expected = None
    metrics = {}
    for iteration in range(args.rounds):
        methods = [("previous", previous), ("current", current)]
        for label, module in methods if iteration % 2 == 0 else methods[::-1]:
            elapsed, stats, artifacts, counts = trial(module)
            if expected is None:
                expected = stats, artifacts
            assert (stats, artifacts) == expected, (
                f"Verification artifacts differ: {label}"
            )
            samples[label].append(elapsed)
            metrics[label] = counts
            print(
                json.dumps(
                    {
                        "round": iteration,
                        "implementation": label,
                        "seconds": elapsed,
                        **counts,
                    }
                ),
                flush=True,
            )
    medians = {label: statistics.median(values) for label, values in samples.items()}
    report = {
        "pairs": len(pairs),
        "categories": dict(
            Counter(
                plan["files"][int(pair["lose"]) >> 32]["category"] for pair in pairs
            )
        ),
        "rounds": args.rounds,
        "method": "same process; alternate A/B; median; parsed candidate pairs; includes signature lookup, row-group decoding, verification, and audit writing; excludes candidate-file loading and stage commit",
        "samples_seconds": samples,
        "median_seconds": medians,
        "speedup": medians["previous"] / medians["current"],
        "metrics": metrics,
        "equal_stats_and_artifact_bytes": True,
        "stats": expected[0],
        "artifact_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in expected[1].items()
        },
    }
    print("RESULT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
