"""Staged pretraining deduplication pipeline package."""

from datautil.pretrain.index import atomic_json
from datautil.pretrain.staged.exact import gather_exact_keep, reduce_exact
from datautil.pretrain.staged.export import export_final, resolve_edges
from datautil.pretrain.staged.extract import (
    _verify_extracted_shard,
    extract_verify_file,
    verify_shard,
)
from datautil.pretrain.staged.jobs import (
    ShardedBinWriter,
    StageStop,
    append_parts,
    begin_job,
    completed,
    finish_job,
    job_path,
    read_array,
    stage_jobs,
    summary,
    write_array,
)
from datautil.pretrain.staged.plan import (
    code_identity,
    make_plan,
    output_lock,
    plan_at,
)
from datautil.pretrain.staged.prepare import columns_for, prepare_file, validate_source
from datautil.pretrain.staged.run import main, run
from datautil.pretrain.staged.sketch import (
    band_keys,
    bucket_file,
    reduce_buckets,
    signature_file,
    signature_for,
)
from datautil.pretrain.staged.text import (
    ExtractedTextReader,
    TextReader,
    _TextBatch,
)
from datautil.pretrain.staged.types import (
    BUCKET,
    EDGE,
    EXACT,
    EXTRACT_INDEX,
    MASK32,
    PAIR,
    PASSING,
    SIGNATURE,
    STAGES,
    U64,
)
from datautil.pretrain.staged.verify import (
    _lru_put,
    _sample_key,
    sample_add,
    verify_candidates,
    verify_plan_shard,
)
