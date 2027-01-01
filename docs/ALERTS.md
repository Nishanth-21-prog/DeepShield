# DeepShield — Alerts: Core, SQLite Store, Streaming Integration, and CLI

This document describes the alert layers built over the frozen-model
inference stack: the pure Phase 7.2 alert core (`src/alerts/model.py`,
`conversion.py`, `severity.py`), the Phase 7.3 SQLite alert store
(`src/alerts/storage/`), and the Phase 7.4 streaming integration +
command-line tool (`src/alerts/streaming.py`, `src/alerts/cli.py`).
For the inference pipeline itself (CSV format, output schemas,
interpretation) see [`docs/INFERENCE.md`](INFERENCE.md); this document
does not restate it.

> **Historical evaluation caveat:** Baseline models used the test split
> on 2026-12-08; subsequent LightGBM model selection was validation-only.
> The final LightGBM evaluation is reported with this historical context
> (see `README.md`). This document makes no performance claims.

## 1. Architecture and responsibilities

```
unlabeled CSV ──► iter_detect_csv (Phase 6.4, src/inference/)
                      │  one bounded chunk at a time
                      ▼
              alerts_from_batch (Phase 7.2, src/alerts/conversion.py)
                      │  BENIGN suppressed/counted; attack → SecurityAlert
                      ▼
              AlertStore.add_batch_result (Phase 7.3, src/alerts/storage/)
                      │  one SQLite transaction per chunk
                      ▼
              SQLite alerts.db ◄── list / get / count (Phase 7.4 CLI)
```

The Phase 7.4 composition itself lives in `src/alerts/streaming.py`
(`iter_persist_alert_batches`, `process_csv_to_alerts`) and is driven
by the `ingest` subcommand of `src/alerts/cli.py`. The Phase 6
inference CLI (`src/inference/cli.py`) is a separate, unchanged tool
for displaying/exporting detections; it has no alert or database
behaviour. Management commands (`init`/`list`/`get`/`count`) open
only the store — they never load LightGBM, a model checkpoint,
preprocessing parameters, or the inference streaming stack. (The
lightweight `src.inference.predictor` *module* may be imported via
the `src.inference` package `__init__`, pulled in by the CLI's config
constants; no model is loaded.)

| Component | Responsibility |
|---|---|
| `src/alerts/model.py` | `SecurityAlert`: frozen, strictly validated record of one attack-class prediction (never BENIGN, never carries raw features, flow timestamps, or response actions), with strict `to_dict`/`from_dict` serialization. |
| `src/alerts/severity.py` | Severity policy `uniform-medium-v1`: every valid attack class is `MEDIUM`. Confidence is not an input to this module. |
| `src/alerts/conversion.py` | Pure `DetectionResult` → `SecurityAlert` conversion: BENIGN suppression, schema cross-checks, `BatchAlertResult` accounting (all-or-nothing per batch). |
| `src/alerts/storage/` | SQLite persistence: strict new-vs-existing database classification and schema verification, `0600` creation, transactional bounded insertion with alert-ID duplicate counting, bounded parameterized retrieval re-validated through the Phase 7.2 contract. |
| `src/alerts/streaming.py` | Integration boundary: per chunk, convert then persist via the two layers above; per-batch and whole-run count reporting; caller-owned detector/transformer/store lifecycle. |
| `src/alerts/cli.py` | `deep-shield-alerts` composition root: `ingest` (CSV → alerts), `init`, `list`, `get`, `count`. Path preflight before model load; projected-field output only. |

Plain `import src.alerts` is lazy (names resolve via `__getattr__`):
importing the package loads no submodule, no inference stack, and no
LightGBM. Importing a streaming name loads the streaming module (and
the Phase 6 streaming stack it composes), but still not LightGBM —
the model runtime is reached only through `FrozenDetector.load()`.

## 2. Alert lifecycle and end-to-end flow

1. **Detect.** `iter_detect_csv` streams the unlabeled CSV one chunk
   at a time through the frozen transformer and detector, yielding
   `(first_row_index, tuple[DetectionResult, ...])`. The whole file
   and all outputs are never accumulated in memory.
2. **Convert.** For each chunk, `alerts_from_batch` cross-checks
   every detection against the canonical schema and converts
   attack-class predictions to `SecurityAlert` objects. Each alert
   copies the detection's predicted class, full probability vector,
   uncalibrated confidence, and model provenance
   (experiment / best iteration / checkpoint SHA-256) verbatim, and
   records the zero-based `source_row_index` in the source CSV
   (`first_row_index + offset`). BENIGN predictions produce no alert
   (see §3).
3. **Persist.** `AlertStore.add_batch_result` re-validates every
   alert (serialization round-trip), then inserts the chunk in a
   single SQLite transaction. Duplicate `alert_id` values are
   skipped and counted; the first stored row always wins.
4. **Report.** Only after the transaction commits does the streaming
   layer yield a per-batch `BatchPersistResult` (counts only — never
   alerts or payloads). `process_csv_to_alerts` aggregates these
   into a `StreamSummary`, returned **only** when every chunk
   committed.
5. **Inspect.** `list`/`get`/`count` read the store back through the
   same Phase 7.2 validation: projected columns are cross-checked
   against the authoritative stored payload on every read, and any
   corrupt record aborts the read — records are never skipped.

## 3. BENIGN suppression and severity

- **BENIGN predictions never become alerts.** Suppression happens at
  conversion (decision D7-1): single conversion returns `None`, batch
  conversion counts them as `benign_suppressed`, the alert-ID factory
  is never invoked for them, and `SecurityAlert` itself refuses a
  BENIGN class name. Nothing BENIGN-shaped can reach the store
  through this pipeline.
- **Severity is uniform `MEDIUM`** under policy `uniform-medium-v1`
  (decision D7-2). It is an alert-management classification assigned
  by policy, not a model output and not derived from confidence —
  the severity function does not even accept a confidence. A future
  policy change requires a new policy version and a recorded decision.
- **`confidence_uncalibrated`** is the frozen booster's
  predicted-class probability, copied verbatim. It is **not
  calibrated**: do not read `0.8` as "80% certain", and do not
  threshold it as if it were. `attack_probability = 1 −
  benign_probability` is a derived complement, likewise uncalibrated.
- **`created_at`** is the alert-*processing* time (UTC), not a
  flow/event timestamp — no such timestamp exists at this layer.
- An alert records an **attack-class prediction**, which is a model
  output, not a confirmed attack. Alerts carry no status/triage
  workflow and no blocking, mitigation, or automated-action
  capability.

## 4. Source IDs: meaning and requirements

Every ingestion run carries **one operator-supplied `source_id`**
(`--source-id` on the CLI; a required keyword in the streaming
library), stored verbatim on every alert of that run.

- It is an **operator-defined grouping label** for provenance and
  querying (e.g. `import-2027-01-01-batch-a`, `lab-export-7`): use it
  to find/reconcile all alerts from one ingestion run.
- It is **not a flow fingerprint** (it does not identify individual
  flows), **not a per-record identity**, and **not a deduplication
  key** (deduplication is by `alert_id` only — see §5).
- Rules (enforced by the Phase 7.2 core validator, required at the
  streaming/storage boundary): a non-blank string of at most 128
  characters with no control characters. It is stored exactly as
  supplied (no stripping or normalization is invented). Validation
  happens before any row is processed or written.
- The pure Phase 7.2 core permits `source_id=None` for in-memory
  conversion; the storage boundary does not. The streaming layer
  therefore requires it always, so a run cannot fail late at the
  first insert.

## 5. Alert-ID duplicates and re-ingestion semantics

`alert_id` is a random UUID4 (canonical lowercase hex, no dashes)
generated per alert at conversion, and is the store's primary key.
Three distinct duplicate situations must not be conflated:

| Situation | Handling |
|---|---|
| Same `alert_id` submitted again (vs. the database, or earlier in the same insertion transaction) | Skipped and **counted** as a duplicate; the first stored row wins and is never overwritten. The batch/run continues and reports the count. |
| Duplicate `alert_id` values **within one conversion batch** (only possible via a faulty alert-ID factory) | Rejected by Phase 7.2 conversion with an error; that whole chunk is not inserted. |
| The same CSV ingested again with **freshly generated UUIDs** (the default) | Detected as new alerts and inserted again under the supplied `source_id`. **Re-ingestion is not idempotent by default.** |

There is deliberately no flow-level fingerprint and no
content-derived alert ID in these phases: identical flows ingested
twice produce two distinct alerts. Operators who need re-runs to
deduplicate must supply a deterministic `alert_id_factory` through
the streaming library (an internal seam, not a CLI flag); no such
factory ships in the CLI.

## 6. Streaming library (programmatic use)

```python
from pathlib import Path

from src.alerts.storage import AlertStore
from src.alerts.streaming import process_csv_to_alerts
from src.inference import FrozenDetector, RawRecordTransformer

detector = FrozenDetector.load()              # fail-closed, pinned identity
transformer = RawRecordTransformer.load()     # fail-closed, pinned params hash

with AlertStore("alerts.db") as store:        # caller-owned lifecycle
    summary = process_csv_to_alerts(
        Path("sample_flows.csv"),
        detector=detector,
        transformer=transformer,
        store=store,
        source_id="import-2027-01-01-a",
        chunk_size=10_000,
        top_k=3,
    )
print(summary.total_rows, summary.inserted_count, summary.duplicate_count)
```

- `process_csv_to_alerts` returns a `StreamSummary` only on complete
  success; on any failure the original exception propagates and no
  summary is produced. Use `iter_persist_alert_batches(detection_batches,
  *, schema, store, source_id, ...)` directly when per-batch
  progress is needed: it yields a `BatchPersistResult` per committed
  chunk, validates arguments eagerly at call time, stays lazy until
  first advanced, and closes the upstream iterator when supported.
- The detector, transformer, and store are supplied and owned by the
  caller; the streaming layer loads, opens, and closes none of them.
- Trusted-caller boundary (inherited from Phase 7.2 audit M-3):
  provenance is copied from the supplied `DetectionResult` objects.
  The CSV entry point accepts only a real `FrozenDetector` /
  `RawRecordTransformer` pair; the batch entry point assumes a
  trusted in-process caller feeds it detector-produced batches.

## 7. Transactions, partial ingestion, and recovery

Atomicity is **per chunk**, aligned across inference, conversion,
and storage:

- `iter_detect_csv`: a failing chunk is not yielded; earlier chunks
  remain caller-owned; iteration ends (no skip/repair/resume).
- `alerts_from_batch`: any invalid detection fails the whole chunk
  before the store is called.
- `AlertStore`: every alert is validated and serialized **before**
  the transaction begins; the chunk inserts in one
  `BEGIN IMMEDIATE … COMMIT`, rolling back entirely on error.

Consequently, **a failed ingestion can leave previously committed
batches in the database** — by design, mirroring the inference CLI's
partial-output behaviour. The failing chunk contributes nothing.
On failure the CLI exits `1`, prints `PARTIAL INGESTION` with
the committed counts (rows, batches, inserted/duplicates,
BENIGN-suppressed), and prints no success summary.

**Recovery guidance.** There is no resume, checkpoint, or automatic
retry. Before deciding whether to rerun, reconcile what is already
stored: query by `--source-id` (and the `created_at` window) with
`list`/`count`, and inspect `source_row_index` ranges. Remember
§5: rerunning the whole CSV with fresh alert IDs **inserts the
already-committed rows again as new alerts** — choose a new
`source_id` for a deliberate re-import, or accept the duplication
explicitly. Fix the cause first (malformed row, locked database,
incompatible store); the failing chunk and its rows are identifiable
from the error's row ordinal.

## 8. Memory and batch-size limits

Defaults and hard ceilings are derived from the existing Phase 6/7.2/7.3
configuration — the streaming layer introduces no new constants:

| Bound | Value | Notes |
|---|---|---|
| Default chunk size | 10,000 rows | `--chunk-size` / `chunk_size` |
| Effective chunk maximum | 50,000 rows | Minimum of the Phase 6 batch cap, Phase 7.2 alert cap, Phase 7.3 store cap, and the transformer's cap |
| Conversion batch | ≤ 50,000 detections | Checked before conversion |
| Store insertion batch | ≤ 50,000 alerts; ≤ 64 KiB serialized payload per alert | Checked before the transaction |
| Query pagination | limit 1–1,000 (default 100); offset ≤ 1,000,000 | `AlertQuery` |

At any moment the pipeline retains at most one CSV chunk's records,
one transformed matrix, one detection tuple, one alert batch, and
scalar counters — alerts and detections are never accumulated across
chunks, and result objects carry counts only. A detector/transformer
built with a smaller internal cap rejects oversized chunks
fail-closed (unchanged Phase 6 behaviour).

## 9. Database creation, compatibility, and permissions

All database handling is delegated to `AlertStore`; the CLI adds no
schema logic of its own.

- **New database** (genuinely empty file): the store creates the
  schema (version 1, application identifier `ALRT`, one `alerts`
  table + four indexes) inside a transaction and verifies it
  completely before committing.
- **Existing database**: adopted only if its complete schema —
  versions, table/index definitions including CHECK constraints,
  and `integrity_check` — matches exactly. Anything else
  (unrelated SQLite file, different schema version, extra/missing
  objects, corruption) is refused with an integrity error, **left
  byte-identical**: never modified, adopted, deleted, replaced, or
  migrated. There is no `--force` and no migration path.
- **Permissions**: newly created database files are `0600`
  (owner-only); opening an existing database never changes its
  permissions. Journal mode is `DELETE` with `synchronous=FULL`.
  Database files (`.db/.sqlite/.sqlite3` and journals) are covered
  by the project's `.gitignore`.
- **Path restrictions**: suffix must be `.db`, `.sqlite`, or
  `.sqlite3`; the parent directory must exist; symlinks are refused;
  an existing non-regular path is refused. `:memory:` databases are
  available to library/test callers but are rejected by the CLI
  (meaningless across process invocations).
- **Concurrency**: one store instance serializes its operations;
  separate processes contend via SQLite locking with a bounded busy
  timeout (library-configurable; the CLI uses the store default).
  A lock failure rolls back the current chunk (see §7).
- `init` performs the same open-and-verify/create as any other
  command, without inference: it is the explicit way to provision a
  store or prove compatibility before a long ingestion.

## 10. CLI reference (`deep-shield-alerts`)

```bash
# Stream an unlabeled CSV into alerts (progress + summary on stderr)
.venv/bin/python -m src.alerts.cli ingest --input sample_flows.csv \
    --db alerts.db --source-id import-2027-01-01-a \
    --chunk-size 10000 --top-k 3

# Initialize/verify a store without inference
.venv/bin/python -m src.alerts.cli init --db alerts.db

# List / get / count stored alerts (existing database required)
.venv/bin/python -m src.alerts.cli list --db alerts.db --source-id run-1 \
    --class Bot --limit 100 --offset 0
.venv/bin/python -m src.alerts.cli get --db alerts.db --alert-id <32-hex-id>
.venv/bin/python -m src.alerts.cli count --db alerts.db --severity medium
```

**`ingest`** — `--input PATH` (required; existing regular file with
exactly the 65 retained or 78 raw features, see
[`INFERENCE.md`](INFERENCE.md) §3), `--db PATH` (required; created if
absent), `--source-id ID` (required, §4), `--chunk-size N`
(default 10,000), `--top-k K` (default 3). Preflight (input/database
paths, source-id, and the lower/global chunk/top-k bounds) runs
**before** any model artifact is loaded; the `top_k` class-count
bound and the `chunk_size` transformer-cap bound are validated
immediately after loading and before the store is opened, so
neither hash failures nor bound failures create a database.
Per-batch progress and the final summary go to **stderr**; stdout
stays empty (no per-row detections). There is deliberately no flag
to change model artifacts, hashes, thresholds, or timeouts.

**`init`** — `--db PATH`: creates a new store (`0600`) or verifies
an existing compatible one, preserving its contents. Incompatible
databases are refused unchanged.

**`list`** — `--db PATH` plus optional `--source-id`, `--severity
medium` (the only v1 severity), `--class NAME` (exact, case-sensitive),
`--after ISO` (inclusive) / `--before ISO` (exclusive) as UTC
datetimes ending in `Z` or `+00:00`, `--limit` (default 100),
`--offset` (default 0). Results follow the store's stable order
(`created_at`, then `alert_id`). An empty result prints nothing and
exits `0`. If any record in the result set is corrupt, the whole
listing fails with an integrity error and prints nothing.

**`get`** — `--db PATH --alert-id HEX` (canonical lowercase UUID4
hex, 32 chars, no dashes). A malformed ID and a well-formed but
absent ID are distinguished: both exit `1`, with different messages.

**`count`** — `--db PATH` plus the `list` filters (no pagination);
prints the matching count as a plain integer.

**Exit codes:** `0` success; `1` runtime/data/database failure
(message on stderr, no traceback); `2` command-line usage error
(argparse). `list`/`get`/`count` require the database file to
already exist — they exit `1` instead of creating one. `init`
creates a new store or verifies an existing compatible one.

**Displayed fields and privacy.** `list`/`get` print one projected
line per alert: `alert_id`, `created_at`, `source_id`, predicted
class (name and index), `severity`, `confidence_uncalibrated`,
`benign_probability`, `attack_probability`, `source_row_index`,
`model_experiment`, `best_iteration`, `checkpoint_sha256`. They
never print the stored JSON payload, the full probability vector,
top-k lists, or raw CSV record contents; there is no payload-export
option. (Inherited caveat: Phase 6 CSV-parse errors name the column
and offending cell — pre-existing inference behaviour, unchanged
here.) Store error messages never contain payloads, record contents,
or file paths.

## 11. Testing

All alert suites run entirely on synthetic fixtures in temporary
directories — no real checkpoint, parameters, datasets, or project
database is touched:

```bash
.venv/bin/python -m pytest -q tests/test_alerts_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_store_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_streaming_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_cli_synthetic.py
```

## 12. Limitations and deferred capabilities

- **Offline CSV files only:** no live traffic capture, serving API,
  dashboard, triage/status workflow, or blocking/prevention actions.
- **No idempotent re-ingestion by default** (§5): no flow
  fingerprinting, content-derived IDs, resume/checkpointing, or
  automatic retry. One `source_id` labels a whole run; multi-source
  files need multiple runs.
- **Uniform severity only:** every alert is `MEDIUM`; there are no
  thresholds, calibration, cost-sensitive policies, or per-class
  severities.
- **Management is read-only:** no delete/update/export in this CLI
  (detection export remains the inference CLI's CSV/JSONL output;
  there is no alert JSON export), no read-only store mode, and no
  timeout/force/migration options.
- **Inherited model/dataset limitations** (`docs/LIMITATIONS_AND_FUTURE_SCOPE.md`):
  single 2017 lab dataset, weak XSS/Web-Attack classes, ultra-rare
  classes with minimal support. Alert counts inherit every such
  limitation; an alert is a prediction, not a confirmed attack.
- A fresh clone cannot run real `ingest` (the frozen checkpoint,
  parameters, and metadata are Git-ignored local artifacts — see
  `README.md`), but `init`/`list`/`get`/`count` work on any existing
  compatible store without model artifacts.
