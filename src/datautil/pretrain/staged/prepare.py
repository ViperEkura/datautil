"""prepare stage for the staged pretraining dedup pipeline."""

from __future__ import annotations

import hashlib
import shutil
import struct
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from datautil.pretrain.index import (
    CTRL,
    FALLBACK_FIELDS,
    TEXT_FIELDS,
    extract,
    extract_single_text,
    is_single_text_column,
    normalize,
)
from datautil.pretrain.staged.jobs import ShardedBinWriter, begin_job, finish_job
from datautil.pretrain.staged.plan import plan_at
from datautil.pretrain.staged.types import EXACT

def columns_for(parquet):
    columns = [
        name
        for name in parquet.schema_arrow.names
        if name in TEXT_FIELDS or name in FALLBACK_FIELDS or name == "messages"
    ]
    if not columns:
        raise RuntimeError("Parquet has no recognized training text fields")
    return columns


def validate_source(plan, file_id):
    item = plan["files"][file_id]
    source = Path(plan["raw_root"]) / item["output_file"]
    metadata = source.stat()
    if metadata.st_size != item["bytes"] or metadata.st_mtime_ns != item["mtime_ns"]:
        raise RuntimeError(f"Input changed during deduplication: {source}")
    return source


def prepare_file(task):
    output, file_id = task
    plan = plan_at(output)
    item = plan["files"][file_id]
    parquet = pq.ParquetFile(validate_source(plan, file_id))
    columns = columns_for(parquet)
    single_text = is_single_text_column(columns)
    temporary = begin_job(output, "prepare", file_id)
    try:
        stats = Counter(rows=0, valid=0, filtered=0)
        is_code = item["category"].startswith("code")
        min_len = 30 if is_code else 50
        file_prefix = file_id << 32
        shards = plan["shards"]
        ctrl_search = CTRL.search
        unpack_u64x2 = struct.Struct("<QQ").unpack
        blake2b = hashlib.blake2b
        with ShardedBinWriter(temporary, shards, EXACT) as writer:
            for batch in parquet.iter_batches(
                batch_size=2048, columns=columns, use_threads=False
            ):
                records = []
                append_rec = records.append
                row_num = stats["rows"]
                filtered = 0
                if single_text:
                    raw_items = batch.column(0).to_pylist()
                    for raw_val in raw_items:
                        text = normalize(extract_single_text(raw_val), is_code)
                        if len(text) < min_len or ctrl_search(text) or "\ufffd" in text:
                            filtered += 1
                        else:
                            h0, h1 = unpack_u64x2(
                                blake2b(text.encode(), digest_size=16).digest()
                            )
                            append_rec((h0, h1, file_prefix | row_num))
                        row_num += 1
                else:
                    for row in batch.to_pylist():
                        text = normalize(extract(row), is_code)
                        if len(text) < min_len or ctrl_search(text) or "\ufffd" in text:
                            filtered += 1
                        else:
                            h0, h1 = unpack_u64x2(
                                blake2b(text.encode(), digest_size=16).digest()
                            )
                            append_rec((h0, h1, file_prefix | row_num))
                        row_num += 1
                stats["rows"] = row_num
                stats["filtered"] += filtered
                if records:
                    values = np.array(records, dtype=EXACT)
                    stats["valid"] += len(values)
                    writer.write(values, values["h0"] % shards)
        parquet.close()
        if stats["rows"] != item["rows"]:
            raise RuntimeError(f"Parquet row count changed: file {file_id}")
        validate_source(plan, file_id)
        return finish_job(output, "prepare", file_id, temporary, dict(stats))
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

