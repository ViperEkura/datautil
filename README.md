# datautil

CLI for inspecting and preparing conversation and pretraining datasets. The command is `datautil`; the current wheel distribution name is `datautil-llm-dev`.

## Install

```bash
python -m pip install .
datautil --help
```

Python 3.10+ is required.
The wheel includes the `application`, `common`, `conversation`, and `pretrain` packages under `src/datautil`. Build from a clean checkout so generated `build/` contents cannot enter the wheel.

See the [usage guide](docs/usage.md) for command examples, the [design document](docs/design.md) for architecture and planned changes, and [CONTRIBUTING.md](CONTRIBUTING.md) for development conventions.

## Commands

```text
datautil
├── check INPUT [--only validate,summary,repetition] [--sample N] [--json] [-o FLAGGED.jsonl]
├── convert [INPUT] [-o OUTPUT] [--from FORMAT] [--to FORMAT] [--detect] [--list-formats]
├── clean INPUT -o OUTPUT (--rules RULES.yaml | --preset sft-anti-repetition) [--from FORMAT]
├── dedup INPUT -o OUTPUT [--threshold 0.8] [--scope conversation|user|prompt|response] [--scan-only | --apply-groups GROUPS]
├── decontam INPUT -o OUTPUT --references PATH [PATH ...] [--window 64] [--min-reference-chars 8]
├── sample INPUT -o OUTPUT --count N [--seed 42]
├── split INPUT --train TRAIN --test TEST [--groups GROUPS.jsonl]
├── label INPUT (--sample N | --all) -o LABELS.jsonl | --stats [--by domain|usage_topic]
├── pretrain
│   ├── build RECIPE.yaml
│   └── index --manifest MANIFEST.json --output DIR --profile astrai-100b
└── run PIPELINE.yaml
```

Run `datautil COMMAND --help` for options. Legacy grouped commands (`format`, `analyze`, `prepare`, `pipeline`) remain supported aliases for existing scripts and pipelines.
JSON, JSONL, and Parquet are storage backends; OpenAI messages, ShareGPT,
Alpaca, and document are record formats. YAML profiles map custom record
layouts. Select storage with `--input-storage` / `--output-storage`, or
let filenames choose it. Select record structure independently with
`--from` / `--to`.

```bash
# Single-pass health check (validation + summary + intra-sample repetition).
datautil check sft.jsonl

# Change storage while retaining the original fields.
datautil convert input.jsonl -o output.parquet

# Change both storage and conversation structure.
datautil convert input.parquet -o output.jsonl --from sharegpt --to openai-messages

# Clean intra-sample loops/truncation with the built-in preset, then deduplicate in one step.
datautil clean sft.jsonl -o clean.jsonl --preset sft-anti-repetition
datautil dedup clean.jsonl -o unique.jsonl --scope conversation

# Map document fields while changing storage.
datautil convert web.jsonl -o documents.parquet \
  --from web-document --to document --format-config examples/custom-document.yaml

# Run a document cleaning, deduplication, and mixing recipe.
datautil pretrain build examples/pretrain.yaml
```

Omitting both `--from` and `--to` performs raw storage conversion.
A selected record adapter parses and validates records before export;
incompatible record structures fail explicitly. Most analysis and
preparation actions currently operate on conversations across all three
backends. `prepare build` handles documents, using YAML field mappings,
quality checks, document/paragraph deduplication, and document-count mixing.
Edit example paths before running them. See the [usage guide](docs/usage.md)
for recipes and backend details.

Classification uses the OpenAI Python SDK to call an external OpenAI-compatible `/chat/completions` endpoint. `--model` is the model ID served by that endpoint (for example, the name supplied by your provider), not a model bundled with `datautil`. Set `DATAUTIL_API_KEY`; set `DATAUTIL_MODEL` to omit `--model` on each run. `DATAUTIL_API_BASE_URL` selects a compatible endpoint. Only `analyze classify` makes model calls and incurs provider costs. The command requires `--sample N` or `--all`. By default, `--type subject` assigns exactly one primary subject label per conversation:

| Label | Scope |
|---|---|
| `code` | Programming and software engineering |
| `math` | Mathematics, statistics, and formal reasoning |
| `science` | Natural sciences and research |
| `technology` | Hardware, networks, devices, and non-programming IT |
| `health` | Medicine, health, and clinical care |
| `law` | Legal questions and compliance |
| `finance` | Personal finance, accounting, and investing |
| `business` | Management, marketing, and commerce |
| `humanities` | History, philosophy, religion, and arts |
| `social_science` | Politics, economics, psychology, and society |
| `education` | Teaching and learning methods |
| `writing` | Writing, editing, translation, and creative text |
| `general` | Everyday assistance without a specialized subject |
| `other` | Insufficient context, equally mixed subjects, or no match |

For subject-specific tutoring or writing, use the subject label (`code`, `health`, etc.). Use `education` or `writing` when the activity itself is the focus. [`examples/subject-labels.yaml`](examples/subject-labels.yaml) is an optional YAML file listing each label and its meaning. You do not need to pass a file for the built-in labels. To change them, copy and edit the file, then pass it with `--labels`:

```yaml
code: Programming and software engineering
math: Mathematics
other: Everything else
```

`--type usage` labels the purpose of each conversation:

| Label | Purpose |
|---|---|
| `writing` | Write or edit text |
| `advice` | Give tailored guidance |
| `technical` | Help with code, math, or data |
| `media` | Create or examine media |
| `information` | Find factual information |
| `personal` | Chat, reflect, or role-play |
| `other` | Unclear or none of these |

The labels appear under `usage_topic`; `datautil analyze labels usage-labels.jsonl` infers that field automatically. [`examples/usage-labels.yaml`](examples/usage-labels.yaml) contains the editable label list; it is optional. Use `--by` if a file contains both label fields or is empty. A coding tutorial can be `code` under `--type subject` and `advice` under `--type usage`.

## Conversation statistics

`datautil analyze summary INPUT` prints ASCII percentage charts to stdout. It shows labels from the input format: OpenAI message roles, ShareGPT `human`/`gpt`, Alpaca `instruction`/`output`, or field paths and roles from a YAML profile. Roles and mapped fields use total messages as the denominator; conversation length, text length, thinking, and tool use use total conversations. Thinking and tool sections appear only when those features are observed; empty datasets show no charts. Add `-o analysis.jsonl` to write one row per complete conversation; the charts then go to stderr. Use `--json` to print the complete machine-readable summary, or `--report summary.jsonl` to save it independently of the terminal view. JSON keeps canonical `role_counts` alongside `source_label_counts` and `source_format`.

Histogram intervals are computed from each dataset using the Freedman–Diaconis rule (interquartile range and sample size). A zero interquartile range uses Sturges' rule; zero is shown separately for text and tool-chain lengths. Terminal charts cap nonzero intervals at 12, and the JSON summary records each interval and the method used. Since intervals depend on the dataset, compare their numeric boundaries before comparing charts from different datasets.

The same command reads assistant `reasoning_content` fields and complete `<think>...</think>` blocks. When both occur in one message, the field takes precedence to avoid double counting. It reports thinking presence, Unicode character count, source, malformed tags, and tool-call metrics.

Tool-chain length is the number of consecutive assistant tool-call **rounds** before a final assistant answer or a new user turn; tool result messages do not end the chain. Multiple calls issued in one assistant message count as one round and contribute to `max_parallel_calls`. The report includes per-chain and per-record maximum length distributions, total calls, and calls without a matching tool result.

For OpenAI messages, `reasoning_content` is preserved on conversion to the same format. A custom message or pair profile can map a source field with `fields.thinking`; exporting to a format without a thinking field fails rather than dropping it. Inline `<think>` blocks remain part of `content` during conversion.

Pipeline YAML lists steps in order. Use `@step_id` as the input for a previous step's output:

```yaml
steps:
  - id: converted
    command: format convert
    input: source.jsonl
    output: converted.jsonl
    from: sharegpt
    to: openai-messages
  - id: candidates
    command: prepare dedup scan
    input: "@converted"
    output: groups.jsonl
    threshold: 0.8
  - id: split
    command: prepare split
    input: "@converted"
    from: openai-messages
    groups: groups.jsonl
    train: train.jsonl
    test: test.jsonl
```

`prepare dedup scan` first finds exact matches of normalized text with SHA-256, then uses `datasketch` MinHash LSH to find near-match candidates, which are checked with exact 5-character-shingle Jaccard similarity. At `--threshold 1`, exact shingle sets are compared directly. `--scope conversation` (default) compares the whole conversation, including roles, text, tool names, and arguments; `--scope user` compares only user messages. Records without usable user text remain singletons in user scope and are counted in the report. Review candidate groups before `prepare dedup apply`; `pairs[].match` identifies `exact` or `near` edges. LSH may miss near matches, and rescanning can change groups because its candidate index differs from earlier versions. Older group files still work with `prepare dedup apply` and `prepare split --groups`, which keeps each group wholly in one partition. The output format follows its filename extension: `.jsonl` and `.ndjson` are line-delimited; `.json` is an array. Conversion fails by default if the destination cannot represent the source data.

`--scope prompt` compares non-assistant prompt text and `--scope response` compares assistant responses (content, thinking, and tool calls). Running `dedup` once per scope enforces prompt-level and response-level uniqueness separately.

`decontam` screens conversations against protected evaluation references. Each reference file is one benchmark (a directory keeps relative paths as benchmark names). References are indexed by raw, NFKC+casefold normalized, and alphanumeric-only SHA-256 plus overlapping windows of `--window` alphanumeric characters (default 64, minimum 8); a record is removed when any user/assistant content, thinking, or tool-call argument matches. The report lists reference file hashes, per-benchmark and per-kind counts, and sample matches. Matching is surface overlap only: paraphrases and translations are not caught. Short reference strings below `--min-reference-chars` are ignored to limit false positives.

For large inputs, `prepare sample`, `prepare split`, `analyze classify`, and `prepare dedup apply` stream records and use temporary SQLite indexes where needed. `prepare dedup scan` stores normalized text and shingles on disk, but its MinHash LSH index and matched groups still grow with input size. These commands need temporary disk space. A fixed seed gives repeatable results; `prepare split` assignments can differ from versions that shuffled all records in memory. `prepare dedup apply` includes at most 1,000 decisions in its summary and sets `decisions_truncated` when more were made.

`analyze validate` continues after malformed JSONL rows, reports duplicate record IDs, and retains at most 1,000 issue details by default. Use `--max-errors N` to change the detail limit; `issue_count` always counts all detected issues. The limit controls reporting, not how many rows are checked.

## Custom format profiles

ClickHouse's `JSONEachRow` describes the **file container** (one JSON object per line). The columns inside each row are dataset-specific. A YAML profile maps those columns to a conversation record; it does not connect to ClickHouse or run SQL. See [`examples/clickhouse-inference.yaml`](examples/clickhouse-inference.yaml):

```yaml
version: 1
name: clickhouse-inference
layout: pair
fields:
  id: request_id
  system: request.system_prompt
  prompt: request.prompt
  completion: response.text
```

For a ClickHouse export saved as `inference.json` despite containing one object per line:

```bash
datautil format convert inference.json -o conversations.jsonl --input-storage jsonl \
  --format-config examples/clickhouse-inference.yaml \
  --from clickhouse-inference --to openai-messages
```

Use `layout: messages` for a nested message array. Map `fields.messages` from the root; `role`, `content`, and optional tool fields are paths relative to each message. `role_map` maps source role names to canonical roles and must be one-to-one. See [`examples/custom-chat.yaml`](examples/custom-chat.yaml). Use `--format-config` repeatedly to load multiple profiles, including a custom output format:

```bash
datautil format convert conversations.jsonl -o custom.jsonl \
  --format-config examples/custom-chat.yaml \
  --from openai-messages --to custom-chat
```

Only dotted object-key paths are supported, such as `request.prompt`; arrays and expressions are not evaluated. Top-level unmapped fields are preserved as metadata. Unmapped fields within a message cause an error unless explicitly listed under `ignore_message_fields` in the profile. Tool calls require `tool_calls` and `tool_call_id` mappings; otherwise conversion fails rather than dropping them.

## Parquet keep indexes

`prepare pretrain-index` builds a resumable Parquet keep index from an input manifest. Select a supported policy with `--profile`; use `--workers` for parallel jobs and `--shards` for disk partitions. Stages cover input hashing, global exact reduction, exact keep indexes, MinHash signatures, LSH buckets, candidate generation, full-content verification, and final representative selection. SQLite is not used in this command's hot path.

MinHash/LSH produces candidates. Removal requires full-content Jaccard verification and preservation of code tokens and mathematical numbers/formulas according to the policy. Code lexing uses Pygments; uncertain lexing keeps the sample. Large buckets compare several priority representatives, so recall is approximate and unmatched records remain. Final removal requires a direct verified relationship to a retained representative, preventing deletion through transitive chains.

Each stage commits independent binary shards and a completion marker. Relaunch with identical input and policy to resume; worker count may change. `--stop-after-tasks` limits newly committed job units for a pilot. `--stop-after-groups` is a deprecated alias and now counts stage jobs. Old SQLite-based outputs cannot be reused: choose a fresh directory. Input files remain unchanged; `keep/*.u64` stores retained zero-based source row numbers. `audit/` contains deletion pairs and deterministic hash-priority samples across the full stream, with field layouts in the output manifest.

## Configurable processing

`datautil clean` applies a versioned YAML rule list (`--rules`) or a built-in preset (`--preset sft-anti-repetition`) in order; `--from` is inferred automatically when omitted. Supported operations are `trim_content`, `collapse_whitespace`, `replace_text`, `drop_empty_messages`, and `keep_if`. `keep_if` combines `min_messages`, `max_messages`, `min_chars`, `max_chars`, `max_assistant_chars`, `max_thinking_chars`, `roles_all`, `roles_any`, and intra-sample repetition/truncation guards (`max_dup_line_ratio`, `max_dup_paragraph_ratio`, `max_dup_ngram_ratio`, `max_tail_dup_ngram_ratio`, `min_compression_ratio`, `no_trailing_loop`, `no_malformed_thinking`, `no_unclosed_code_fence`, `max_repeated_tool_calls`) with AND. Records failing a condition are dropped and counted by rule; remaining records are validated before output. See [`examples/clean-rules.yaml`](examples/clean-rules.yaml) and [`examples/sft-anti-repetition.yaml`](examples/sft-anti-repetition.yaml). Run `datautil check INPUT` for a single-pass validation, summary, and repetition report before filtering.

For a complete workflow, [`examples/prepare-pipeline.yaml`](examples/prepare-pipeline.yaml) places rules inline before a deterministic sample step:

```bash
datautil run examples/prepare-pipeline.yaml
```

Pipeline paths resolve relative to the YAML file, and `@step_id` refers to an earlier output (`@step_id.groups` references `groups_out` from a `dedup` step). A clean step can use `preset: sft-anti-repetition`, inline `rules: [...]`, or `rules: path/to/rules.yaml`. Only built-in operations are allowed; YAML cannot invoke arbitrary code or shell commands.

Reports are JSONL files with one summary object. Exit codes: 0 success, 1 data/operation error, 2 CLI argument error, 3 I/O error.
Read-only summaries from `convert --list-formats`, `convert --detect`, `label --stats`, and legacy `analyze inspect`/`validate`/`repetition` print JSON to stdout. `check` (without `-o`) and legacy `analyze summary` print readable terminal views by default and JSON with `--json`. Commands that write a dataset or per-record artifact print their summary to stderr.
