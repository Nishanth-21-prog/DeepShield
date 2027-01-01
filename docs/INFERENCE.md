# DeepShield — Offline Inference on Unlabeled CSV

This document describes how to run the frozen DeepShield model over your
own **unlabeled** network-flow CSV files with the `src/inference/`
package (Phases 6.2–6.5): a fail-closed frozen-model loader, the
training-identical raw-record preprocessing, and a bounded-memory CSV
streaming reader, composed by a small command-line demonstration tool.

> **Historical evaluation caveat:** Baseline models used the test split
> on 2026-12-08; subsequent LightGBM model selection was validation-only.
> The final LightGBM evaluation is reported with this historical context
> (see `README.md`). This document makes no performance claims; for
> verified numbers see `README.md` §Verified results and
> `docs/METHODOLOGY.md`.

## 1. Architecture and responsibilities

```
unlabeled CSV ──► iter_detect_csv (csv_streaming.py)
                      │  one bounded chunk at a time
                      ▼
              RawRecordTransformer.transform_batch (preprocessing.py)
                      │  float32 (n, 65), canonical feature order
                      ▼
              FrozenDetector.detect_preprocessed_batch (predictor.py)
                      │
                      ▼
              DetectionResult batches ──► CLI stdout / CSV / JSONL export
```

| Component | Responsibility |
|---|---|
| `src/inference/model.py` + `config.py` | Load and verify the frozen booster (`lightgbm_unweighted_run2`): LightGBM version, training-config identity and SHA-256, recorded best iteration, checkpoint basename and SHA-256 (verified *before* the booster is loaded), tree/feature/class counts, and booster feature-name cross-check — all against constants pinned in `config.py`. Any mismatch refuses to load. |
| `src/inference/predictor.py` | `FrozenDetector`: validates already-preprocessed inputs (shape, finiteness, numeric types, batch caps), predicts with the frozen best iteration, validates probability rows (finite, in [0, 1], row-sum tolerance), and returns structured `DetectionResult`s with provenance. |
| `src/inference/preprocessing.py` | `RawRecordTransformer`: reproduces the training pipeline's frozen transformations for named raw records — by-name float conversion, invalid-negative handling, duplicate-pair verification, dropped-column removal, train-median imputation, robust scaling. Parameter SHA-256 is verified before the parameter file is parsed; nothing is refitted. |
| `src/inference/csv_streaming.py` | `iter_detect_csv`: streams an unlabeled CSV one bounded chunk at a time through transformer → detector, yielding `(first_row_index, tuple[DetectionResult, ...])`. The whole file and all outputs are never accumulated in memory. |
| `src/inference/cli.py` | Demonstration composition root: preflight checks, pinned production loads, streamed human-readable display and/or CSV/JSONL export, summary counters, exit codes. No checkpoint/path override flags exist. |
| `src/visualizer/` | A **separate**, earlier inference stack (`FrozenModelPredictor` + integrity verification) used only by the MATRIX terminal visualizer over the validation split. It does not use `src/inference/` and is unchanged by it; both stacks verify the same frozen checkpoint independently. |

## 2. Prerequisites

- Follow `README.md` §Environment and installation to create `.venv`
  (target CPython 3.14.10 on Linux x86_64; split-lock install). The
  inference package itself depends only on the existing locked stack
  (NumPy, pandas — loaded transitively by the metadata loader — and
  `lightgbm==4.7.0`); the CLI adds no new dependencies.
- The frozen checkpoint, its training config, the validation-metrics
  record, the preprocessing metadata, and the preprocessing parameters
  must exist at their pinned locations under
  `data/processed/deepshield_work/` (see `src/inference/config.py`).
  They are Git-ignored local artifacts (see `README.md` §Data and model
  artifact availability); a fresh clone cannot run real inference. If any
  pinned artifact is missing or its hash differs, loading fails closed
  with an error before any prediction.

## 3. Preparing a compatible CSV

The input must be an **unlabeled** CSV whose header is *exactly* one of:

- **65 retained features** — the names in canonical order in the
  preprocessing metadata's `features` list; or
- **78 raw features** — the 65 retained names plus the 8 removed
  constant features and the 5 removed duplicate-dropped names recorded
  in the same metadata (`removed_constant_features`,
  `removed_duplicate_features`).

Rules enforced by the streaming reader (fail-closed, before any
prediction):

- Column **order** may differ from canonical — values are taken by name.
- Names must match **exactly**: no whitespace stripping, no case
  folding, no duplicates, no missing/extra/partial columns.
- A `Label` column is rejected as an extra column. Labels are never
  required, read, or used for inference — labelled files must have the
  label column removed first (on a copy you are authorised to use; do
  not use the project's protected test split as demonstration input).
- Values are parsed as numbers per record. Empty or whitespace-only
  fields and `nan` are treated as **missing**; `inf`/`-inf` become
  missing (training-pipeline parity); missing values are imputed with
  the frozen training medians. Negative values in the 11
  invalid-negative features are likewise treated as missing
  (`Init_Win_*` sentinel negatives are preserved, as in training).
  Non-numeric fields, wrong field counts, blank lines, and
  duplicate-pair mismatches (in 78-column input) abort the current
  chunk with an error identifying the data row.

A header-only CSV (header, zero data rows) is valid: the CLI exits `0`,
reports zero processed rows, and makes no predictions.

## 4. Running the CLI

```bash
# Human-readable detections to stdout
.venv/bin/python -m src.inference.cli --input sample_flows.csv

# Streamed CSV export (progress + summary on stderr)
.venv/bin/python -m src.inference.cli --input sample_flows.csv \
    --output results.csv --chunk-size 10000 --top-k 3

# Streamed JSONL export
.venv/bin/python -m src.inference.cli --input sample_flows.csv \
    --output results.jsonl --format jsonl
```

Options: `--input PATH` (required), `--output PATH` (optional; stdout
if omitted), `--chunk-size N` (default 10000, hard ceiling 50000 and
bounded by the transformer's cap), `--top-k K` (default 3, at most the
15 classes), `--format {csv,jsonl}` (default `csv`, only relevant with
`--output`). There is deliberately no flag to change model artifacts,
hashes, or thresholds.

Output safety: an existing `--output` file is **never** overwritten or
truncated (the run refuses before loading the model), `--output` must
not be the same file as `--input`, and the output file is created only
after the input header has been validated, using exclusive creation.

Exit codes: `0` success; `1` runtime/data/model failure (message on
stderr); `2` command-line usage error (argparse).

## 5. Output formats

### Human-readable (stdout mode)

One line per detection, e.g.:

```
row 0: DDoS (class 2, attack-class prediction) confidence_uncalibrated=0.8 benign_probability=0.1 attack_probability=0.9 top_k: DDoS=0.8, BENIGN=0.1, Bot=0.1
```

followed by a summary: total processed rows, BENIGN-prediction and
attack-prediction counts, per-class prediction counts, and frozen-model
provenance (experiment, best iteration, checkpoint SHA-256).

### CSV export

Deterministic header (top-k columns depend on `--top-k`):

```
row_index, predicted_class, predicted_class_index, is_benign,
is_attack_prediction, confidence_uncalibrated, benign_probability,
attack_probability, top1_class, top1_probability, …, topK_probability,
model_experiment, best_iteration, checkpoint_sha256
```

(`is_benign`/`is_attack_prediction` are `true`/`false`.) A header-only
input produces a file containing just this header.

### JSONL export

One JSON object per detection: `DetectionResult.to_dict()` — fields
`schema_version`, `predicted_class_index`, `predicted_class_name`,
`is_benign_prediction`, `is_attack_prediction`, `confidence`,
`benign_probability`, `attack_probability`, `probabilities` (all 15
classes), `top_predictions`, `model_experiment`, `best_iteration`,
`checkpoint_sha256` — plus the added `row_index`.

## 6. Interpreting the output

- **Predicted class** is the frozen model's argmax class for that row.
- **BENIGN prediction** means the predicted class is `BENIGN`;
  **attack-class prediction** means it is any of the other 14 classes.
  These are model predictions only — an attack-class prediction is not
  a confirmed attack, and a BENIGN prediction is not proof of safety.
- **`confidence_uncalibrated`** (JSONL: `confidence`) is the predicted
  class's booster probability. It is **not calibrated**: do not read
  `0.8` as "80% certain" in any calibrated sense, and do not threshold
  it as if it were. `benign_probability` is the `BENIGN` class
  probability; `attack_probability = 1 − benign_probability` is a
  derived complement, likewise uncalibrated.
- **Top-k** lists the highest-probability classes for that row.
- **Provenance** columns identify the exact frozen model that produced
  every row (`lightgbm_unweighted_run2`, best iteration 200, checkpoint
  SHA-256 pinned in `src/inference/config.py`).

## 7. Programmatic usage

```python
from pathlib import Path

from src.inference import FrozenDetector, RawRecordTransformer, iter_detect_csv

detector = FrozenDetector.load()               # fail-closed, pinned identity
transformer = RawRecordTransformer.load()      # fail-closed, pinned params hash

for first_row_index, batch in iter_detect_csv(
    Path("sample_flows.csv"), detector=detector, transformer=transformer
):
    for offset, result in enumerate(batch):
        print(first_row_index + offset, result.predicted_class_name,
              result.is_attack_prediction, result.confidence)  # uncalibrated
```

Processing is chunk-atomic: if a chunk fails, earlier batches already
yielded remain valid, the failing chunk yields nothing, the exception
propagates, and the iterator ends. Consumers requiring a complete
result must discard a partially consumed stream after any error.

## 8. Partial-output behaviour

Exports are written incrementally, batch by batch. If processing fails
mid-file (malformed row, inference error), the CLI exits `1`, prints
`PARTIAL OUTPUT` to stderr stating how many completed rows were written
and that processing did not complete, preserves those rows in the output
file, and prints **no** success summary. A partial file must never be
treated as a complete result set.

## 9. Limitations and deferred capabilities

- Offline CSV files only: no live packet capture, feature-extraction
  parity with live traffic, serving API, dashboard, or
  blocking/prevention actions of any kind. Persisting alerts from
  these detections is available through the separate Phase 7.4
  `deep-shield-alerts ingest` command (see [`docs/ALERTS.md`](ALERTS.md));
  that command is independent of this CLI, which remains unchanged
  and performs no storage.
- No probability calibration, no decision thresholds or cost-sensitive
  policy, no explainability/SHAP — raw frozen-model probabilities only.
- A detector constructed with a smaller internal batch cap than
  `--chunk-size` will reject oversized chunks (fail-closed); use the
  defaults unless you have verified compatible caps.
- Results inherit every dataset/model limitation in
  `docs/LIMITATIONS_AND_FUTURE_SCOPE.md` (single 2017 lab dataset, weak
  XSS/Web-Attack classes, ultra-rare classes with minimal support).
- The MATRIX visualizer remains a separate, validation-only stack; it
  was not migrated onto this package in this phase.
