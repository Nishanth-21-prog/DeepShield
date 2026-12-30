# DeepShield — System Architecture

## 1. Introduction

DeepShield is an offline, multiclass network intrusion detection research
prototype built on the CIC-IDS2017 dataset. It classifies pre-extracted
network-flow records into benign traffic (`BENIGN`) or one of 14 attack
categories, compares several model families under leakage-safe evaluation,
freezes one validation-selected LightGBM model, evaluates that model once
on the test split under guarded controls, and provides a terminal
visualizer for offline validation inference over the frozen model.

DeepShield is **not a deployed real-time NIDS**. The current system has no
live packet capture, no inference API or web interface, no database, and
no monitoring/alerting infrastructure. All data processing and evaluation
operate on stored CSV artifacts produced by staged Python scripts on a
single workstation. Components that would be required for deployment are
discussed only as future direction (§13).

The frozen selected model throughout this document is
**`lightgbm_unweighted_run2`** (native LightGBM, unweighted, best
iteration 200). Nothing in this document proposes modifying, retraining,
or regenerating that checkpoint.

## 2. Architectural overview

The architecture is a **staged, file-based pipeline** rather than a
running service. Each stage is a standalone script (or small package)
that reads validated artifacts from well-known paths, writes new
artifacts, and exits. There is no end-to-end orchestrator, scheduler, or
shared runtime; the stages are executed manually in a fixed order
(§12). The principal integration mechanism between stages is the
filesystem plus one explicit data contract —
`preprocessing_metadata.json` — which every downstream consumer
re-validates (feature count and order, verified flag, row counts, label
mapping) before reading data.

Major components:

1. **Ingestion and cleaning** — chunk-based reading of the eight raw
   CIC-IDS2017 CSVs, header/label normalisation, infinity handling, and
   exact-count validation (`src/preprocessing/clean_dataset.py`).
2. **Analysis and auditing** — sixteen mostly one-off investigation and
   validation scripts that produced the committed audit reports
   (`src/analysis/`).
3. **Conflict removal and splitting** — removal of label-conflicting
   records, then a deterministic group-aware stratified split with an
   independent on-disk validator (§4).
4. **Feature preprocessing** — working-copy transforms and train-only
   median/IQR fitting producing the 65-feature datasets and the metadata
   contract (§5).
5. **Class weighting** — capped square-root inverse-frequency weights
   (cap-20 and cap-5) computed from training labels only (§5).
6. **Model development** — three experiment families: classical
   baselines, a ResMLP, and LightGBM (§6).
7. **Model selection and freezing** — a documented human/process
   decision over saved validation metrics, not automated code (§7).
8. **Final evaluation** — a guarded, one-time evaluator for the frozen
   LightGBM model (§8), plus an earlier one-shot baseline evaluator.
9. **MATRIX visualizer** — a Textual/Rich terminal UI performing
   integrity-verified, validation-only offline inference (§9).

```mermaid
flowchart TD
    subgraph COMMITTED["Committed in Git"]
        REPORTS["reports/ saved metrics and audits"]
        BASEART["models/baselines/ tracked artifacts"]
        TESTS["tests/ synthetic suites"]
    end
    subgraph LOCAL["Local working tree - Git-ignored (data/processed/)"]
        RAW["Raw CIC-IDS2017 CSVs"]
        CF["conflict-free dataset"]
        SPL["splits/ train val test"]
        WORK["deepshield_work/ working copies"]
        PRE["preprocessed/ 65 features + metadata"]
        OUT["model_outputs/ experiment artifacts"]
    end
    RAW --> CF --> SPL
    SPL -.->|"manual undocumented provisioning"| WORK
    WORK --> PRE
    PRE --> OUT
    OUT -->|"saved metrics copies"| REPORTS
    OUT --> SEL["Documented selection - validation only"]
    SEL --> FROZEN["Frozen: lightgbm_unweighted_run2<br/>SHA-256 pinned"]
    FROZEN --> FEVAL["Guarded final evaluator"]
    FROZEN --> VIS["MATRIX visualizer - validation only"]
    FEVAL --> REPORTS
    BASEART --> REPORTS
```

## 3. Dataset ingestion and cleaning

**Sources:** `src/preprocessing/clean_dataset.py`,
`src/preprocessing/remove_conflicting_records.py`;
audit record: `reports/final_dataset_audit.md`.

Ingestion reads the eight `MachineLearningCSV` files (2,830,743 records,
79 columns: 78 features + `Label`) in **50,000-row chunks** — the whole
raw corpus is never loaded at once. Header names and labels are stripped
of surrounding whitespace (the raw files contain a duplicated
`Fwd Header Length` header, disambiguated by pandas), and infinite values
in `Flow Bytes/s`/`Flow Packets/s` are converted to missing values
(4,376 values in total verified by the audit).

Chunks stream to a temporary file; only after exact expected record,
column, and missing-value count checks all pass is the temporary file
promoted to `data/processed/cleaned_dataset.csv` (on failure the temp
file is removed and any existing output is left untouched).

Conflict identification then finds exact feature vectors carrying
different labels — supervision no classifier can satisfy consistently.
**698 conflict groups (7,020 records)** were verified and removed,
producing `data/processed/conflict_free_dataset.csv`
(**2,823,723 records**, 0 remaining conflicts). Same-label duplicates
(94,781 groups) were deliberately retained; the split in §4 neutralises
the resulting leakage risk instead.

## 4. Dataset splitting

**Sources:** `src/preprocessing/split_dataset.py`,
`src/analysis/validate_splits.py`; report: `reports/splits/split_report.md`.

The conflict-free data are split **once**, deterministically
(**seed 42**), into a **group-aware stratified 70/15/15** split. Every
exact feature vector (all members of a duplicate group) is assigned to a
single split, so memorised duplicates cannot inflate evaluation scores.
Per class, the assignment is optimised from **16 starts** — greedy
initialisation (deterministic order first, then shuffled within
duplicate-size tiers) followed by local search (≤500 iterations)
against relative-deviation targets — and the best start is kept; the
optimiser is re-run and assignment hashes compared. Ultra-rare classes
use fixed targets (e.g. Heartbleed 7/2/2).

| Split | Records |
|---|---:|
| Train | 1,976,604 |
| Validation | 423,560 |
| Test | 423,559 |

Split files are written to temporary names, validated independently on
disk (record/label conservation, zero cross-split feature leakage,
deterministic reproducibility — all PASSED), and only then promoted to
`data/processed/splits/{train,val,test}.csv` with
`split_assignments.npz` (assignment SHA-256 recorded in the split
report).

## 5. Feature preprocessing

**Source:** `src/preprocessing/` (`treat_invalid_values.py`,
`normalize_attack_labels.py`, `fit_preprocessing.py`,
`calculate_class_weights.py`).

Later stages operate on **working copies** in
`data/processed/deepshield_work/` (see §12 on how they get there):

- **Negative-value handling:** negative values in 11 timing/header/rate
  features are converted to missing values in the working copies, so
  train-only median imputation handles them. The `Init_Win_*` features
  are preserved unchanged (their −1 values are plausible TCP
  initial-window sentinels; no indicator feature is created).
- **Label normalisation:** the three Web Attack labels containing the
  Unicode replacement character `�` are renamed with `-`
  (display normalisation only — classes are not merged).
- **Train-only fitting:** `fit_preprocessing.py` computes, per retained
  feature, the training median (missing values imputed with it) and the
  training IQR (zero IQR → scale 1.0), transforms every split with those
  frozen parameters, and drops the **8 constant features** and the
  duplicate second-columns of the **5 identical pairs**. Output is
  staged and renamed into place only after row-count, finiteness, and
  class-set checks pass, yielding the final **65-feature** datasets.
- **Central data contract:** `preprocessing_metadata.json`
  (`verified=true`, exact feature order, label mapping, expected row
  counts, removals) is the interface every consumer — LightGBM loader,
  ResMLP loader, baselines, both evaluators, and the visualizer —
  re-validates before reading data. No preprocessing statistic is ever
  refit downstream.
- **Class weights:** capped square-root inverse-frequency weights
  `min(√(N/n_c), cap)` normalised to sample-weighted mean 1, computed
  from training labels only and written as verified cap-20 and cap-5
  artifacts (with cap↔destination pairing guards so the two artifact
  sets cannot be cross-loaded). SMOTE and oversampling are not used.

## 6. Model development architecture

All families consume the same 65-feature representation and validated
metadata, but each is an independent script/package with its own output
conventions (§12). Full experimental detail is in
[`METHODOLOGY.md`](METHODOLOGY.md) §7.

### A. Classical baselines — `src/models/baselines/`

DummyClassifier (majority class, full training labels) and, on a
reproducible stratified **100,000-record** training sample,
RandomForest/SGD/MLP each in unweighted and cap-20-weighted variants
(scikit-learn `class_weight` for RF/SGD; `CrossEntropyLoss(weight=…)`
for the PyTorch MLP). Artifacts are written to the tracked
`models/baselines/` directory and validation reports to
`reports/baseline_results/` (best: weighted Random Forest, validation
macro-F1 81.8278%). These scripts create directories with `exist_ok`
semantics; they do not implement the LightGBM write-once safeguards.

### B. ResMLP — `src/models/deepshield/`

PyTorch Residual MLP (65→256, two residual blocks, 256→128→15;
317,455 parameters) trained on the **full** training split
(1,976,604 rows) with cap-20 weighted cross-entropy, AdamW,
ReduceLROnPlateau and early stopping on validation macro-F1; the loader
refuses `test.csv`. Its only recorded full run reached best validation
macro-F1 34.17% with a severe PortScan failure (diagnosed, not fixed).
The ResMLP was **evaluated but not selected**; its outputs live only in
Git-ignored `model_outputs/resmlp/`.

### C. LightGBM — `src/models/lightgbm/`

Native LightGBM (`lgb.train`, not the sklearn wrapper) with a frozen
configuration dataclass (`config.py`): multiclass GBDT, learning rate
0.05, 31 leaves, `min_data_in_leaf` 100, seed 42 deterministic. Three
full-training experiments differ only in weighting (none; cap-20; cap-5).
The loader (`dataset.py`) is NumPy-only, reads CSVs in 50,000-row
chunks into float32 matrices, validates everything against the metadata
contract, and refuses any `test.csv` path. Training (`train.py`) is
**block-wise**: 25 rounds, full-validation evaluation, best-booster
snapshot when a block is strictly best, patience 100 rounds on
validation macro-F1 (min-delta 0.001), history flushed per block.
Outputs are **write-once**: preflight refuses existing experiment/report
directories and protected paths before loading data, so completed runs
cannot be overwritten; a rerun requires a new experiment name. Metric
copies land in `reports/lightgbm_results/<experiment>/`; full outputs
stay in Git-ignored `model_outputs/lightgbm/<experiment>/`.

```mermaid
flowchart LR
    subgraph INPUT["Validated inputs"]
        PRE["preprocessed/ 65 features"]
        META["preprocessing_metadata.json"]
        CW["cap-20 / cap-5 weights"]
        SAMP["100k baseline sample"]
    end
    subgraph FAMILIES["Experiment families"]
        B1["Baselines: Dummy RF SGD MLP"]
        B2["ResMLP - full split"]
        B3["LightGBM x3 - full split, block-wise"]
    end
    PRE --> B1
    PRE --> B2
    PRE --> B3
    META --> B1
    META --> B2
    META --> B3
    CW --> B1
    CW --> B2
    CW --> B3
    SAMP --> B1
    B1 --> VAL["Validation metrics per family"]
    B2 --> VAL
    B3 --> VAL
    VAL --> SEL["Documented selection - validation only"]
```

## 7. Model selection and freezing

Model selection was a **documented human/process decision over saved
validation metrics**, not an automated selector in code. The record
(`docs/LIGHTGBM_MODEL_SELECTION.md`) compares the three LightGBM
experiments on identical splits/features/hyperparameters under an
equal-cost comparison of missed attacks and false alarms, and freezes:

- **Selected model:** `lightgbm_unweighted_run2`, **best iteration 200**
  (3,000 trees), validation accuracy 99.9141%, macro-F1 84.8530%,
  robust-12 macro-F1 91.0663%, log loss 0.002812.
- **Frozen identity:** checkpoint
  `…/lightgbm_unweighted_run2/checkpoints/best_model.txt`,
  SHA-256 `c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140`;
  configuration SHA-256
  `9a1c6ddfedc0340aae80ea6f682b8c6f134a65f76e176d8834c1fdfc6ba15d99`.
  Historical experiments' hashes are recorded in the selection record.
- **Freeze policy:** do not retrain, overwrite, replace, or modify the
  checkpoint/configuration or its outputs; Experiments 2–3 remain
  historical comparisons; the caveat that a substantially higher
  missed-attack cost ratio (breakeven ≈1.6:1) would require a new
  recorded decision is preserved in the selection record.

## 8. Final evaluation architecture

**Source:** `src/evaluation/final_lightgbm_test_evaluation.py`;
results: `reports/final_evaluation/lightgbm_unweighted_run2/`.

The frozen model was evaluated **once** through a guarded evaluator:

1. **Explicit approval flag** `--execute-final-test-evaluation` —
   the CLI refuses without it and loads nothing.
2. **Preflight, before any test row is read:** checkpoint and config
   SHA-256, metadata contract, expected best iteration (200) and tree
   count (3,000).
3. **State machine:** the output directory is claimed write-once and a
   `STARTED` state persisted (atomic JSON, directory fsync, lock file);
   only `STARTED → INTERRUPTED | COMPLETED` transitions exist, and
   `COMPLETED` is terminal. Any existing state blocks reruns.
4. **Streaming inference:** test rows are processed in **50,000-row
   chunks** with shape/finiteness/row-count validation; metrics
   accumulate without loading the full matrix.
5. **Integrity verification:** reports are written atomically, read
   back, and verified against the streaming result before the
   `COMPLETED` transition. `evaluation_state.json` is the authoritative
   completion record (`evaluation_summary.json` intentionally retains
   its pre-transition value).

Verified final result (executed 2026-12-12, state `COMPLETED`):
423,559 rows, 338 errors, accuracy 99.9202%, macro-F1 89.6623%,
robust macro-F1 92.1705%, log loss 0.002540.

> Baseline models used the test split on 2026-12-08; subsequent
> LightGBM model selection was validation-only. The final LightGBM
> evaluation is therefore reported as the one-time evaluation of the
> already-frozen candidate — the test split is not described as wholly
> untouched.

(Separate, earlier architecture: `src/evaluation/final_test_evaluation.py`
evaluated the seven baseline artifacts on the test split on 2026-12-08;
it has none of the LightGBM guard features above.)

## 9. MATRIX visualizer architecture

**Source:** `src/visualizer/` (Textual/Rich terminal UI, v2.5.0).

The visualizer is an **offline terminal interface over the frozen model
and the validation split only** — it performs no live packet inspection
or traffic monitoring, accepts no user-supplied data, and persists
nothing (session counters and summaries are in-memory only).

- **Integrity verification (`integrity.py`, `config.py`):** before any
  inference, the pinned checkpoint/config SHA-256, metadata contract,
  best iteration and tree count are verified (reusing the final
  evaluator's approved functions); class names and feature order come
  from `preprocessing_metadata.json`, never duplicated constants.
- **Validation-only loading (`data_loader.py`):** the resolved data
  path must be exactly the permitted `val.csv`; symlinks, renames, and
  any `test.csv` are refused. Rows stream in bounded chunks.
- **Inference (`inference.py`):** `FrozenModelPredictor` wraps the one
  verified booster, validates probability shape/finiteness/range/row
  sums fail-closed, and reports predicted-class confidence (explicitly
  **not calibrated**; no SHAP/contribution analysis).
- **Validation engine (`validation_engine.py`):** replays the
  validation split in chunks through the predictor, accumulating a
  confusion matrix and per-class metrics with progress/cancellation.
- **Intelligence screens (`intelligence.py`, `screens/`):** aggregate
  derived views only — class metrics, attack-miss analysis
  (attacks predicted BENIGN), benign-false-alarm analysis, and the
  confusion matrix — over boot/dashboard screens.
- **Matrix rain (`matrix_rain.py`, `theme.py`):** decorative,
  deterministic digital-rain background on the Textual rendering
  lifecycle; visual only, disableable with `--no-rain`.

```mermaid
flowchart TD
    subgraph GE["Guarded final evaluation (once, completed)"]
        FLAG["Approval flag required"] --> PRE["Preflight: SHA + metadata + iteration/tree checks"]
        PRE --> CLAIM["Claim output dir, persist STARTED"]
        CLAIM --> STREAM["Stream test in 50k chunks, accumulate metrics"]
        STREAM --> VERIFY["Atomic reports + read-back verification"]
        VERIFY --> DONE["Transition to COMPLETED (terminal)"]
    end
    subgraph VIS["MATRIX visualizer (repeatable, validation only)"]
        BOOT["Boot screen"] --> INTEG["Verify frozen checkpoint/config hashes"]
        INTEG --> PRED["FrozenModelPredictor (single booster)"]
        PRED --> ENG["ValidationEngine over val.csv chunks"]
        ENG --> SCREENS["Dashboard + intelligence screens (aggregate, in-memory)"]
    end
    FROZEN["Frozen lightgbm_unweighted_run2"] --> STREAM
    FROZEN --> INTEG
    DONE --> REP["reports/final_evaluation/lightgbm_unweighted_run2/"]
```

### Related offline inference (`src/inference/`, Phases 6.2–6.5)

Separate from the visualizer stack above, `src/inference/` provides the
reusable frozen-inference library and CLI used for offline inference
over arbitrary *unlabeled* CSV files: fail-closed loading of the same
frozen `lightgbm_unweighted_run2` checkpoint/config (`model.py`,
`predictor.py`), train-frozen raw-record preprocessing
(`preprocessing.py`), and a bounded-memory CSV streamer
(`csv_streaming.py`) whose batches the CLI (`cli.py`) renders or exports
(CSV/JSONL). The two stacks are deliberately independent — the
visualizer remains pinned to the validation split with its own
verification code, while `src/inference/` rejects labelled inputs (a
`Label` column is an error) and verifies the preprocessing-parameter
hash in addition to the checkpoint/config hashes. See
`docs/INFERENCE.md`.

## 10. Artifact and storage architecture

| Location | Contents | Tracked in Git? |
|---|---|---|
| `data/raw/CIC-IDS2017/…` | Eight raw CSVs | No (ignored) |
| `data/processed/cleaned_dataset.csv`, `…/conflict_free_dataset.csv` | Cleaned and conflict-free corpora | No (ignored) |
| `data/processed/splits/` | Split CSVs + `split_assignments.npz` | No (ignored); report in `reports/splits/` |
| `data/processed/deepshield_work/{train,val,test}.csv` | Working copies for Priority-2/3 transforms | No (ignored) |
| `data/processed/deepshield_work/preprocessed/` | 65-feature splits + `preprocessing_metadata.json` | No (ignored) |
| `data/processed/deepshield_work/class_weights{,_cap5}/` | Weight artifacts + metadata | No (ignored) |
| `data/processed/deepshield_work/baseline_samples/` | 100k training sample | No (ignored) |
| `data/processed/deepshield_work/model_outputs/resmlp/` | ResMLP checkpoints/metrics/reports | No (ignored) |
| `data/processed/deepshield_work/model_outputs/lightgbm/<exp>/` | Full LightGBM outputs incl. frozen checkpoint | No (ignored); metric copies in `reports/lightgbm_results/` |
| `models/baselines/` | Baseline `.joblib`/`.pt` artifacts | **Yes** |
| `reports/final_evaluation/lightgbm_unweighted_run2/` | Final metrics, confusion matrices, `evaluation_state.json` | **Yes** |
| `reports/**`, `docs/**`, `HISTORICAL_PRESERVATION_MANIFEST.csv` | Portable evidence and integrity anchors | **Yes** |

Consequently **a fresh clone contains neither the datasets nor the
frozen LightGBM checkpoint** — it contains the code, baseline artifacts,
and the committed reports needed to audit the results, but cannot rerun
training, final evaluation, or the visualizer without the author's local
`data/processed/` tree (and there is no download script).

## 11. Module responsibilities

| Directory | Responsibility |
|---|---|
| `src/preprocessing/` | Staged pipeline scripts: cleaning, conflict removal, splitting, invalid-value/label transforms, train-only fit, class weights |
| `src/analysis/` | One-off audits and independent validators (duplicates, conflicts, missing/negative values, final dataset audit, split validation) |
| `src/models/baselines/` | Dummy/RF/SGD/MLP baselines and the 100k sample builder |
| `src/models/deepshield/` | ResMLP architecture, dataset, config, training (evaluated, not selected) |
| `src/models/lightgbm/` | Selected-model package: config, validated loading, metrics, block-wise training |
| `src/evaluation/` | Baseline final evaluator (2026-12-08) and guarded LightGBM final evaluator |
| `src/visualizer/` | MATRIX terminal UI: CLI, app/screens, integrity, inference, validation engine, intelligence views, rain/theme |
| `src/inference/` | Frozen-model inference library + CLI: pinned-hash model/parameter loading, raw-record preprocessing, bounded unlabeled-CSV streaming, CSV/JSONL export (see `docs/INFERENCE.md`) |
| `tests/` | Synthetic suites (temp data only): LightGBM training/final-evaluation safeguards, preprocessing pipeline/provisioning, frozen inference/CSV streaming/CLI, visualizer UI/rain/validation |
| `reports/` | Committed evidence: dataset/split audits, baseline and LightGBM validation results, final evaluations, dependency audit |
| `docs/` | `METHODOLOGY.md`, `LIGHTGBM_MODEL.md`, `LIGHTGBM_MODEL_SELECTION.md`, `LIMITATIONS_AND_FUTURE_SCOPE.md`, this document; `DEEPSHIELD_CURRENT_STATUS.md` is a dated (2026-12-09) historical snapshot |

Dependencies are limited to NumPy/pandas/scikit-learn (data and
metrics), PyTorch (ResMLP/MLP paths), LightGBM (selected model and
visualizer inference), Textual/Rich (visualizer), and joblib (baseline
artifacts), installed via a split lock into a fresh `.venv`:
CPU-only PyTorch first from the PyTorch CPU index
(`requirements/torch-cpu.txt`), then 32 exact PyPI pins in
`requirements.lock.txt` (Phase 3B-proven to reproduce the reference
runtime/dev closure on CPython 3.14.10 / Linux x86_64; see
`README.md` §Environment). Legacy delta-only manifests are preserved
for the existing development `.venv`.

## 12. Architectural limitations

- **No end-to-end orchestrator.** `run_pipeline.py` orchestrates only
  the safe provisioning stage; there is no Makefile,
  `pyproject.toml`, or full-pipeline runner in tracked files, the
  remaining stages are executed manually in the documented order, and
  `fit_preprocessing.py` additionally assumes it is launched from the
  repository root (relative base path).
- **Provisioning limited to the safe subset.**
  `provision_working_copies.py` copies the approved train/validation
  splits and split reports into `deepshield_work/` (dry-run by
  default; hash-verified staging; no-clobber promotion), orchestrated
  by `run_pipeline.py`. Protected artifacts remain excluded and no
  tracked script creates
  `deepshield_work/source_conflict_free_dataset.csv` (required by
  `normalize_attack_labels.py`), so the downstream provisioning steps
  remain manual/blocked as shown in the diagrams. See
  `docs/METHODOLOGY.md` §5 for the workflow, its safety assumptions,
  manual recovery after interrupted promotion, and limitations.
- **Contract-by-convention.** The metadata JSON is an enforced
  interface, but module boundaries are otherwise filesystem paths plus
  duplicated constants (feature/class counts, hashes) across loaders,
  evaluators, and the visualizer config.
- **Per-pipeline safeguards, not platform guarantees.** Write-once
  outputs, test-refusal, and SHA/state-machine protections exist only
  in the LightGBM training/final-evaluation path; baselines and ResMLP
  overwrite fixed locations, and nothing (no CI) enforces the rules
  globally.
- **No service infrastructure.** There is no CI, model registry, API,
  database, deployment packaging, or monitoring — by design scope, not
  oversight to be read as present.
- **Artifact portability limits.** Datasets and the frozen checkpoint
  are Git-ignored local artifacts with no download/provisioning
  script, so the dataset/model pipeline is not reproducible from a
  clone. The software environment itself is reproducible via the
  split lock (`requirements/torch-cpu.txt` + `requirements.lock.txt`,
  Phase 3B-proven on CPython 3.14.10 / Linux x86_64).

## 13. Future architecture direction

The following are **proposed, not implemented**, and deliberately do not
appear as components in the current-architecture diagrams above:

- **Real-time packet capture** with live CICFlowMeter-equivalent feature
  extraction and a verified feature-parity check against the offline
  65-feature contract.
- **Inference API and web interface** (the currently empty `backend/`/
  `frontend/` directories) serving the frozen model behind authentication,
  rate limiting, and audit logging.
- **Model registry and packaging** — immutable artifact storage,
  `pyproject.toml` packaging, CI running the synthetic suites. (The
  dependency lockfile itself was adopted in Phase 4; see §11.)
- **Calibration and explainability** — calibrated probabilities and
  per-flow feature contributions to support false-positive investigation.
- **Drift monitoring and alerting** — input/output distribution tracking,
  performance decay alarms, and human-review queues.
- **Sentinel AI integration** — a future system-level integration direction
  with no current implementation, interface, or dependency in this
  repository; its contracts (inputs, latency, ownership) remain to be
  designed.

Until such components are built and validated, DeepShield's architecture
remains what this document describes: a staged, offline, file-based
research pipeline ending in a frozen model, a guarded one-time
evaluation, and a validation-only terminal visualizer.
