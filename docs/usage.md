# datautil usage guide

This guide covers the current CLI. Run examples from the repository root and replace the input filenames with your own datasets. The repository does not include datasets.

## Install

Python 3.10 or newer is required. In the development checkout on 5090x8:

```bash
cd ~/kxq/datautil
source .venv/bin/activate
python -m pip install -e .
datautil --version
datautil --help
```

Use `python -m pip install .` in a new environment. The current distribution name is `datautil-llm-dev`; the installed command is `datautil`.

## Commands

| Command | Purpose |
|---|---|
| `check` | Single-pass validation, conversation summary, and intra-sample repetition diagnostics (`--only`, `--sample`, `--to`, `--json`, `-o`) |
| `convert` | Convert JSON/JSONL/Parquet storage and record formats (`--detect`, `--list-formats`) |
| `clean` | Apply YAML cleaning/filtering rules (`--rules`) or built-in presets (`--preset sft-anti-repetition`) |
| `dedup` | One-step conversation deduplication (or `--scan-only` / `--apply-groups` for review); `--scope` covers conversation, user, prompt, or response text |
| `decontam` | Remove conversations overlapping protected evaluation references (`--references`, `--window`, `--min-reference-chars`) |
| `sample` | Deterministic seeded conversation sampling |
| `split` | Train/test split with optional `--groups` leakage protection |
| `label` | External OpenAI-compatible model labeling, or `--stats` over existing label files |
| `pretrain` | Pretraining corpus workflows (`pretrain build`, `pretrain index`) |
| `run` | Execute a multi-step YAML pipeline |

OpenAI tool calls may carry `function.arguments` either as a JSON object or as a JSON object string; object arguments are preserved through conversion, cleaning, and deduplication output.

Use `datautil COMMAND --help` for parameters. All previous grouped commands (`format list|detect|convert`, `analyze inspect|validate|summary|repetition|labels|classify`, `prepare clean|dedup|sample|split|build|pretrain-index`, `pipeline run`) and older flat spellings (`formats`, `detect`, `inspect`, `validate`, `analyze`, `stats`, `classify`, `pretrain run`) remain supported aliases for backward compatibility.

## Check, detect, and validate

```bash
datautil convert --list-formats
datautil convert openai.jsonl --detect
datautil check openai.jsonl --sample 1000
datautil check openai.jsonl --from openai-messages --to sharegpt --json
datautil check openai.jsonl --only repetition -o /tmp/flagged.jsonl
```

`check` scans the dataset in a single streaming pass to validate structure and duplicate IDs, compute conversation statistics, and flag intra-sample repetition, trailing loops, malformed `<think>` blocks, unclosed code fences, and consecutive tool loops. Pass `--only validate,summary,repetition` to run a subset, `--sample N` to check only the first `N` records, and `--to FORMAT` to check target compatibility. Legacy `analyze inspect`, `analyze validate`, `analyze summary`, and `analyze repetition` remain available.

Validation continues after malformed JSONL rows and detects duplicate record IDs across the file. It retains 1,000 issue details by default; `--max-errors N` changes that limit while `issue_count` keeps the full count. A duplicate ID issue includes the first occurrence's location. A malformed JSON array may still stop the scan because its record boundary cannot always be recovered.

## Convert formats

Storage and record structure are separate choices. `--input-storage` and `--output-storage` accept `auto`, `json`, `jsonl`, or `parquet`. Filenames choose the backend by default. `--from` and `--to` select a record mapping such as `sharegpt`, `openai-messages`, `alpaca`, `document`, or a YAML profile. The older `--input-container` and `--output-container` flags remain aliases.

Omit both record-format flags to retain raw records, including unknown schemas:

```bash
datautil format convert input.jsonl -o output.parquet
datautil format convert input.parquet -o output.jsonl
datautil format convert source.data -o target.data --input-storage jsonl --output-storage parquet
```

Use record-format flags when parsing, validating, or remapping the structure:

```bash
datautil format convert sharegpt.jsonl -o /tmp/sharegpt-openai.jsonl --from sharegpt --to openai-messages
datautil format convert alpaca.jsonl -o /tmp/alpaca-openai.jsonl --from alpaca --to openai-messages
```

Built-in record formats are `openai-messages`, `sharegpt`, `alpaca`, and `document`. All can be combined with any of the three storage backends. Omitting `--to` while specifying `--from` retains that record format after validation. Conversion fails when the destination cannot represent source fields; document and conversation records require an explicit semantic mapping to cross their model boundary. `.jsonl` and `.ndjson` select JSONL, `.json` selects a JSON array, and `.parquet` selects Parquet. Binary Parquet input and output also work with `-` and an explicit storage flag.

Parquet output retains native columns and writes a collision-safe shape helper column identified by file metadata. This preserves absent versus null fields, empty objects, and nested optional fields when read by datautil. The writer stages bounded Arrow IPC batches on disk, merges the complete field schema, and checks for value changes before publishing output. Inconsistent typed fields and unrepresentable values fail explicitly. Allow temporary space proportional to the dataset. Native timestamps can remain in Parquet; exporting them to JSON without an explicit value conversion is rejected. `--dry-run` also checks backend representability without replacing the requested output. File output uses atomic replacement.

Document profiles use the same `--format-config` option:

```yaml
version: 1
name: web-document
layout: document
fields:
  id: doc_id
  text: page.body
  metadata:
    url: page.url
```

```bash
datautil format convert web.jsonl -o documents.parquet \
  --format-config examples/custom-document.yaml --from web-document --to document
```

Profiles describe records independently of storage. New profiles omit `container`. Existing profiles containing it retain their legacy text hint; an explicit storage option or a `.parquet` filename takes precedence.

Use `--format-config` for custom record layouts. The ClickHouse example reads an exported `JSONEachRow` file; it does not connect to a database:

```bash
datautil analyze validate clickhouse-inference.jsonl \
  --format-config examples/clickhouse-inference.yaml \
  --from clickhouse-inference --to openai-messages

datautil format convert clickhouse-inference.jsonl -o /tmp/clickhouse-openai.jsonl \
  --format-config examples/clickhouse-inference.yaml \
  --from clickhouse-inference --to openai-messages
```

`examples/custom-chat.yaml` demonstrates nested message fields and role mapping. `--format-config` maps fields; it does not define data quality rules.

## Prepare pretraining documents

`datautil prepare build RECIPE.yaml` composes document field mappings with JSON, JSONL, or Parquet storage. A JSONL physical line, JSON array entry, or Parquet row is one complete document, including embedded paragraph newlines.

```yaml
version: 1
sources:
  - name: web
    input: web.jsonl
    storage: jsonl
    weight: 3
    fields:
      id: doc_id
      text: page.body
      metadata:
        url: url
  - name: books
    input: books.parquet
    storage: parquet
    weight: 1
    fields:
      id: book_id
      text: text
mix:
  count: 100000
  seed: 42
quality:
  min_chars: 100
dedup:
  document: {threshold: 0.8, shingle_size: 5, max_candidates: 10000}
  paragraph: {threshold: 1.0, min_chars: 80}
output: pretrain.parquet
output_storage: parquet
report: pretrain-report.jsonl
decisions: pretrain-decisions.jsonl
```

Paths are relative to the recipe. `storage` selects each input backend and `output_storage` selects the output backend; both can be inferred from the filename. The old source `format: jsonl|parquet` key remains a storage alias and cannot be combined with `storage`. `fields.text` is required; `fields.id` defaults to `id`. Dotted paths map nested objects, and `fields.metadata` renames selected source fields. Other columns are preserved in metadata by default; set `fields.preserve_extra: false` to keep only mapped metadata. An absent ID is derived from the source name and row location. IDs must be unique across all sources. All outputs use the same logical `id`, `text`, and `metadata` fields. Older Parquet outputs containing `metadata_json` remain readable.

The `mix.count` unit is **documents**. Weights determine target shares after filtering and deduplication. If a source runs out, its unused quota is redistributed; if all sources run out, the report records a shortfall. The seed makes selection and output order repeatable. Source order determines which copy is kept when a duplicate appears in more than one source. The report includes source fingerprints, available and selected counts, and realized shares.

`dedup.document` and `dedup.paragraph` can be omitted independently. Exact matches use normalized text hashes; near matches use on-disk MinHash LSH buckets and exact Jaccard verification. `threshold: 1` compares exact character-shingle sets without LSH. LSH can miss near duplicates. Paragraphs are split at blank lines; removing one changes that document's text. Short paragraphs below `min_chars` are left intact. The optional `decisions` file records quality rejections, duplicate documents, and removed paragraphs. A query exceeding `max_candidates` fails explicitly. Processing uses temporary SQLite files containing document text and indexes, so allow disk space comparable to the corpus.

The default `normalization: nfkc` folds Unicode compatibility forms and whitespace while preserving letter case, which matters for code. Set `normalization: nfkc_casefold` for case-insensitive matching or `normalization: none` for exact Unicode text comparison. Each dedup stage can choose its own setting.

Quality checks are opt-in. `min_chars` and `max_chars` work for all languages. `quality.presets: [gopher, c4]` enables an initial, documented subset of English Gopher/C4 heuristics and requires `quality.language: en`; these checks are not a byte-for-byte recreation of the original pipelines. The decisions file records measured values and thresholds for rejected documents. After paragraph deduplication changes a document, quality checks run again. A document that then fails is dropped, its dedup index entries are rolled back, and the report increments `quality_rejected_after_dedup`. Do not apply the English presets to code or multilingual corpora without adapting the rules.

The repository example is [`examples/pretrain.yaml`](../examples/pretrain.yaml); change its input and output paths before running it. This command does not tokenize or pack sequences for a training framework.

## Analyze conversations

```bash
datautil analyze summary openai-tools.jsonl
datautil analyze summary openai-tools.jsonl --json
datautil analyze summary openai-tools.jsonl -o /tmp/analysis.jsonl --report /tmp/analysis-summary.jsonl
```

By default, `analyze summary` prints ASCII percentage charts. Role percentages use the number of messages as their denominator; thinking and tool-use coverage use the number of conversations. `-o` writes one row per conversation, `--report` saves the summary, and `--json` prints the summary as JSON. Text length is the sum of all message `content` character counts in a conversation.

To diagnose and clean intra-sample repetition, trailing loops, malformed `<think>` blocks, unclosed Markdown code fences, and consecutive repeated tool calls in SFT datasets:

```bash
datautil check sft.jsonl
datautil check sft.parquet --only repetition -o /tmp/flagged.jsonl
datautil clean sft.jsonl -o /tmp/cleaned.jsonl --preset sft-anti-repetition
```

For pretraining recipes (`pretrain build`), add an opt-in `quality.repetition` block (works for Chinese, English, and code without requiring `quality.language: en`) using `max_dup_line_ratio`, `max_dup_paragraph_ratio`, `max_dup_ngram_ratio`, `max_tail_dup_ngram_ratio`, `min_compression_ratio`, `no_trailing_loop`, and `no_unclosed_code_fence`.

## Deduplicate conversations

```bash
# One-step deduplication (optionally save groups for audit or split)
datautil dedup openai.jsonl -o /tmp/unique.jsonl --scope conversation --groups-out /tmp/groups.jsonl

# Two-step review workflow
datautil dedup openai.jsonl -o /tmp/groups.jsonl --scope conversation --scan-only
datautil dedup openai.jsonl --apply-groups /tmp/groups.jsonl -o /tmp/unique.jsonl
```

The default `--scope conversation` compares complete conversations. `--scope user` compares only user messages, so the same prompt with different answers can enter one group. `--scope prompt` compares non-assistant prompt text (system/user/tool content), and `--scope response` compares assistant responses including thinking and tool calls. Running `dedup` once per scope enforces prompt-level and response-level uniqueness separately. Scanning finds normalized exact matches first, then uses MinHash LSH to propose near matches and exact Jaccard similarity to confirm them. LSH can still miss near duplicates. Legacy `dedup scan` / `dedup apply` and `prepare dedup scan` / `apply` remain supported.

## Decontaminate against evaluation references

```bash
datautil decontam train.jsonl -o clean.jsonl --references eval_refs/
datautil decontam train.jsonl -o clean.jsonl --references eval_refs/MMLU.jsonl eval_refs/HumanEval.jsonl \
  --window 64 --min-reference-chars 8 --report decontam-report.jsonl
```

Each reference file is one benchmark; when a directory is given, relative paths without suffixes become benchmark names, and files whose names start with `.` or `_` are ignored (so a manifest or README can live next to the data). JSON, JSONL, Parquet, and plain-text references are supported, and every string value inside a record is indexed. References are fingerprinted by raw, NFKC+casefold normalized, and alphanumeric-only SHA-256, plus overlapping windows of `--window` alphanumeric characters (default 64). Every message content, thinking field, and tool-call argument is checked; a record with any hit is removed. The report records reference file SHA-256 values, hash/window counts, per-benchmark and per-kind hit counts, and up to `--max-matches` match details. Short reference strings below `--min-reference-chars` are skipped. This is surface overlap only; paraphrases and translations are not caught.

## Label and summarize domains

Existing labels can be summarized without calling a model:

```bash
datautil label labels.jsonl --stats --by domain
datautil label labels.jsonl --stats --by usage_topic
```

In the JSON output, `domains` or `usage_topics` contains counts and `shares` contains proportions.

To label your own data, configure an endpoint compatible with OpenAI `/chat/completions`:

```bash
export DATAUTIL_API_KEY='your-key'
export DATAUTIL_API_BASE_URL='https://your-provider.example/v1'

datautil label input.jsonl --from openai-messages --type subject \
  --sample 1000 --seed 42 --model YOUR_MODEL -o labels.jsonl
datautil label labels.jsonl --stats --by domain
```

`label` requires `--sample N` or `--all` (unless `--stats` is passed). It uses the OpenAI Python SDK to send selected conversations to the configured Chat Completions endpoint and may incur provider charges. `--type subject` assigns a domain; `--type usage` assigns a use category. Pass `--labels` to load custom labels from YAML.

Classification defaults to one request at a time with no retries. Pass `--workers N` for concurrent requests in deterministic input order, `--max-retries N` for exponential backoff on transient API errors, and `--resume` to reuse existing labels in `OUTPUT` and append incrementally. Its report retains at most 1,000 failure details; `issue_count` gives the full count and `issues_truncated` indicates whether details were capped.

## Clean, sample, split, and run a pipeline

```bash
datautil clean openai.jsonl -o /tmp/cleaned.jsonl --rules examples/clean-rules.yaml
datautil clean openai.jsonl -o /tmp/cleaned.jsonl --preset sft-anti-repetition
datautil sample openai.jsonl -o /tmp/sample.jsonl --count 5 --seed 42
datautil split openai.jsonl \
  --train /tmp/train.jsonl --test /tmp/test.jsonl --test-ratio 0.1 --seed 42
```

`clean` applies YAML cleaning and filtering rules (`--rules`) or a built-in preset (`--preset`) in order, inferring `--from` automatically when omitted. `sample` and `split` use a seed for reproducibility. `split --groups /tmp/groups.jsonl` keeps each candidate group in one partition.

For large files, selection uses temporary SQLite indexes rather than retaining every conversation in memory. Ensure the system temporary directory has free space. `sample` keeps the previous seeded selection order; `split` remains deterministic but its assignments can differ from older versions that shuffled all records in memory. `dedup` also streams its output and caps the `decisions` list in its report at 1,000 entries. `removed_count` counts unique records removed; `decision_count` counts all group decisions.

`run` executes pipeline YAML. `@step_id` refers to an earlier step's output (and `@step_id.groups` refers to a `dedup` step's `groups_out`). `examples/prepare-pipeline.yaml` shows the configuration shape; replace its `source.jsonl` path with your input before running it:

```bash
datautil run path/to/pipeline.yaml
```

## Reports and exit codes

Read-only results from `format detect`, `analyze inspect`, `analyze validate`, and `analyze labels` go to standard output. Commands that write files normally send their summaries to standard error. `--report` writes one JSONL summary with the input fingerprint, parameters, counts, issues, and output paths. Exit codes are `0` for success, `1` for a data or operation error, `2` for a CLI argument error, and `3` for an I/O error.
