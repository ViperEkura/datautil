"""Compare previous and shared encoders in one process, alternating A/B order.

Run from the repository root: python tests/benchmark_minhash.py --rounds 4
These synthetic CPU workloads are not production throughput estimates.
"""

import argparse
import json
import platform
import statistics
import time
import zlib
from importlib.metadata import version
from unittest.mock import patch

from test_minhash import (
    PreviousStagedEncoder,
    ScalarMinHashEncoder,
    conversation_workload,
    document_results,
    document_workload,
)

from datautil.common.minhash import MinHashEncoder
from datautil.conversation.dedup import dedup_scan
from datautil.pretrain.manifest_pipeline import signature_for


def measure(name, previous, current, rounds):
    expected = previous()
    assert current() == expected, name
    samples = {"previous": [], "current": []}
    methods = [("previous", previous), ("current", current)]
    for iteration in range(rounds):
        for label, function in methods if iteration % 2 == 0 else methods[::-1]:
            started = time.perf_counter()
            result = function()
            samples[label].append(time.perf_counter() - started)
            assert result == expected, name
    medians = {label: statistics.median(values) for label, values in samples.items()}
    return {
        "workload": name,
        "equal_results": True,
        "samples_seconds": samples,
        "median_seconds": medians,
        "speedup": medians["previous"] / medians["current"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--records", type=int, default=160)
    args = parser.parse_args()
    if args.rounds < 2 or args.records < 1:
        parser.error("rounds must be at least 2 and records must be positive")
    records = conversation_workload(args.records)
    documents = document_workload(args.records)
    features = [[f"document-{i}-feature-{j}" for j in range(2048)] for i in range(32)]

    def conversation_previous():
        with patch("datautil.conversation.dedup.MinHashEncoder", ScalarMinHashEncoder):
            return dedup_scan(records)

    def documents_previous():
        with patch("datautil.pretrain.dedup.MinHashEncoder", ScalarMinHashEncoder):
            return document_results(documents)

    def staged(encoder_type):
        encoder = encoder_type(
            num_perm=128, seed=42, hashfunc=zlib.crc32, scheme="legacy"
        )
        return b"".join(signature_for(values, encoder).tobytes() for values in features)

    report = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "datasketch": version("datasketch"),
            "numpy": version("numpy"),
            "device": "CPU",
            "num_perm": 128,
            "batch_size": 1024,
            "rounds": args.rounds,
            "method": "same process; alternate A/B order; median; exact output equality",
        },
        "conversation_records": len(records),
        "document_records": len(documents),
        "staged_documents": 32,
        "staged_features_per_document": 2048,
        "results": [
            measure(
                "conversation_scan",
                conversation_previous,
                lambda: dedup_scan(records),
                args.rounds,
            ),
            measure(
                "document_index",
                documents_previous,
                lambda: document_results(documents),
                args.rounds,
            ),
            measure(
                "staged_signatures",
                lambda: staged(PreviousStagedEncoder),
                lambda: staged(MinHashEncoder),
                args.rounds,
            ),
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
