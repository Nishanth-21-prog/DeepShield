# DeepShield

DeepShield is an academic network intrusion detection study that classifies
CIC-IDS2017 flow records into benign traffic (`BENIGN`) or one of 14 attack
categories. The project implements a leakage-safe preprocessing pipeline,
compares classical baselines, a residual MLP, and three LightGBM
experiments, freezes one validation-selected model, evaluates it once on
the test split, and provides an offline terminal visualizer over
that frozen model.

DeepShield is a completed **offline research prototype**. It is not a
deployed or real-time intrusion detection system: there is no live traffic
capture, serving API, or web dashboard in the current implementation.

## Project status

- **Selected model (frozen):** `lightgbm_unweighted_run2` — a native
  LightGBM multiclass gradient-boosting model (best iteration 200,
  3,000 trees).
- **Final evaluation state:** `COMPLETED`, executed 2026-12-12.
- **Visualizer:** MATRIX terminal UI (v2.5.0), validation-split offline
  inference over the frozen model only.
- **Deep-learning experiment:** a ResMLP was implemented and evaluated but
  performed poorly (best validation macro-F1 34.17%) and was not selected;
  see the methodology document.

> **Evaluation caveat:** Baseline models used the test split on
> 2026-12-08; subsequent LightGBM model selection was validation-only. The
> final LightGBM evaluation is reported with this historical context.

## Verified results

### Selected LightGBM experiment (validation)

| Metric | Value |
|---|---:|
| Accuracy | 99.9141% |
| Macro-F1 | 84.8530% |
| Robust 12-class macro-F1 | 91.0663% |
| Log loss | 0.002812 |
| Best iteration | 200 |

Robust macro-F1 excludes the three classes with fewer than 10 validation
samples (Heartbleed n=2, Sql Injection n=3, Infiltration n=6), whose
per-class scores are statistically unstable.

### Final one-time test evaluation (frozen model)

| Metric | Value |
|---|---:|
| State | `COMPLETED` |
| Execution date | 2026-12-12 |
| Rows evaluated | 423,559 |
| Errors | 338 |
| Accuracy | 99.9202% |
| Macro-F1 | 89.6623% |
| Robust macro-F1 (support ≥ 10) | 92.1705% |
| Log loss | 0.002540 |

> **Evaluation caveat:** Baseline models used the test split on
> 2026-12-08; subsequent LightGBM model selection was validation-only. The
> final LightGBM evaluation is reported with this historical context.

### Weak classes (final test)

| Class | Support | F1 |
|---|---:|---:|
| Web Attack - XSS | 98 | 0.487 |
| Web Attack - Sql Injection | 3 | 0.500 |
| Web Attack - Brute Force | 226 | 0.770 |
| Bot | 295 | 0.827 |
| Infiltration | 5 | 0.889 |

The dominant confusion is XSS ↔ Web Attack-Brute Force. Rare classes
(Heartbleed, Sql Injection, Infiltration) have too little support for
reliable per-class claims. Full per-class results are in the final
evaluation reports linked below.

## Dataset and preprocessing

- **Source:** CIC-IDS2017 `MachineLearningCSV` — 8 files,
  **2,830,743 records × 79 columns** (78 features + `Label`), 15 labels.
- **Cleaning/conflict removal:** **2,823,723 conflict-free records**
  (698 exact label-conflict groups removed; same-label duplicates
  retained).
- **Split:** deterministic **group-aware stratified 70/15/15** split
  (seed 42) — identical feature vectors never cross splits — giving
  train 1,976,604 / validation 423,560 / test 423,559 records.
- **Preprocessing:** invalid negatives (except preserved
  `Init_Win_bytes_*` sentinels) converted to missing, Web Attack label
  `�` characters normalised, then **train-only** median imputation and
  robust median/IQR scaling, with 8 constant and 5 duplicate features
  removed — leaving **65 final features**. No statistic is fitted on
  validation or test data.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full methodology.

## Model experiments and selection

Experiments progressed from a majority-class DummyClassifier and
classical baselines (Random Forest, SGD, PyTorch MLP — trained on a
100,000-record sample; best validation macro-F1: weighted Random Forest,
81.8278%), through a ResMLP experiment whose PortScan failure was
diagnosed but not fixed, to three full-train LightGBM experiments
(unweighted; cap-20 class weights; cap-5 class weights). Class weights
are capped square-root inverse-frequency weights computed from training
labels only; SMOTE and oversampling were not used.

Selection among the LightGBM experiments used **validation data alone**
under an equal-cost comparison of missed attacks (attacks → BENIGN) and
false alarms (BENIGN → attacks): the unweighted experiment had the
lowest combined burden (230 vs 270/268), fewest total errors (364), and
best robust-12 macro-F1 and log loss. This is not claimed optimal for
every cost ratio — if a missed attack costs substantially more than a
false alarm (breakeven ≈1.6:1), the decision would need explicit
reconsideration. The selected checkpoint and configuration are frozen
and must not be retrained or overwritten. Rationale, comparison table,
and artifact hashes are in
[`docs/LIGHTGBM_MODEL_SELECTION.md`](docs/LIGHTGBM_MODEL_SELECTION.md);
pipeline details are in [`docs/LIGHTGBM_MODEL.md`](docs/LIGHTGBM_MODEL.md).

## Implemented vs planned features

| Implemented | Planned / not implemented |
|---|---|
| Staged cleaning, conflict removal, group-aware splitting, train-only preprocessing | Live traffic capture / real-time detection |
| Dummy, Random Forest, SGD, MLP baselines | Serving API or web stack (no FastAPI/React/MariaDB code exists; `backend/` and `frontend/` are empty) |
| ResMLP experiment (evaluated, not selected) | Probability calibration, explainability (e.g. SHAP), monitoring/drift detection |
| Three LightGBM experiments, validation-based selection, frozen model | External-dataset validation, cost-sensitive decision policy |
| Guarded one-time final evaluation (`COMPLETED`) | **Sentinel AI integration** (future scope only — no implementation or interface exists in this repository) |
| Frozen-model inference library + offline CSV CLI (`src/inference/`, Phases 6.2–6.5): fail-closed model/parameter verification, training-identical raw preprocessing, bounded-memory streaming over unlabeled CSVs, CSV/JSONL export | Live capture, serving API, alerting/blocking, calibration, cost-sensitive thresholds (see `docs/INFERENCE.md`) |
| Alert core + SQLite store + streaming integration/CLI (`src/alerts/`, Phases 7.2–7.4): BENIGN-suppressed, uniform-MEDIUM alerts persisted per chunk to a local SQLite store; `deep-shield-alerts ingest/init/list/get/count` | Live capture, serving API, alert triage/actions, idempotent re-ingestion, flow fingerprinting (see `docs/ALERTS.md`) |
| MATRIX offline terminal visualizer (validation inference, integrity checks, aggregate intelligence views) | Deployment packaging (`pyproject.toml` not yet; dependency lock adopted) |

## Repository structure

```
src/
  preprocessing/   staged cleaning, transforms, split, class weights
  analysis/        dataset audits and independent validators
  models/
    baselines/     Dummy, Random Forest, SGD, MLP
    deepshield/    ResMLP (evaluated, not selected)
    lightgbm/      selected-model training pipeline
  evaluation/      baseline final evaluation; guarded LightGBM final evaluator
  inference/       frozen-model inference library + CLI (Phases 6.2–6.5)
  alerts/          alert core (7.2) + SQLite store (7.3) + streaming integration & alert CLI (7.4)
  visualizer/      MATRIX terminal visualizer (frozen-model, validation-only)
tests/             synthetic test suites (temporary data only)
reports/           saved metrics, split/dataset audits, final evaluations
docs/              project documentation (see Documentation index)
models/baselines/  tracked baseline artifacts (.joblib / .pt)
notebooks/         initial dataset exploration notebook
```

`backend/`, `frontend/`, and `experiments/` are empty directories and
contain no implementation.

## Environment and installation

Target environment: **CPython 3.14.10 on Linux x86_64** (see
`.python-version`). The software environment is reproducible from a
fresh clone via a **split lock** (adopted Phase 4, proven in a clean
environment in Phase 3B on 2026-12-26: all 33 runtime/dev package
versions reproduced exactly, `pip check` clean, 249 synthetic tests
passed, MATRIX smoke checks passed):

```bash
/usr/bin/python3.14 -m venv .venv

# Step 1: Install CPU-only PyTorch independently (CPU index only, alone).
.venv/bin/pip install -r requirements/torch-cpu.txt

# Step 2: Install the locked runtime/development dependencies from PyPI.
.venv/bin/pip install --index-url https://pypi.org/simple -r requirements.lock.txt

# Step 3: Verify dependency integrity.
.venv/bin/pip check
```

- Step 1 must come first and alone: `requirements/torch-cpu.txt` pins
  `torch==2.15.0+cpu` from the PyTorch CPU index and must never be
  resolved from generic PyPI (which would select a CUDA build with
  nvidia-*/triton packages).
- `requirements.lock.txt` contains 32 exact runtime/development pins
  (including pytest) and intentionally excludes PyTorch. Together with
  step 1 it reproduces the 33-package runtime/dev closure of the
  reference environment. Installing the lock from PyPI (step 2) also
  restores reference transitive versions such as `MarkupSafe==3.0.4`.
- `pip` itself is not pinned by the lock.
- `requirements/notebook.txt` (matplotlib/seaborn/ipykernel) is
  optional exploration tooling and is **not** covered by this lock.
- If you already have the project `.venv`, verify it (`pip check`, and
  compare `pip freeze` against the lock + `torch==2.15.0+cpu`) rather
  than reinstalling unnecessarily.

> **Environment reproducibility ≠ pipeline reproducibility.** The lock
> reproduces the software dependency environment only. It does not
> make the dataset/model pipeline reproducible from a clone: datasets
> and the frozen checkpoint remain Git-ignored with no download or
> provisioning script (see *Data and model artifact availability*
> below), and the final evaluation remains frozen and `COMPLETED`.

The legacy delta-only manifests (`requirements-lightgbm.txt`,
`requirements-visualizer.txt`, `requirements-dev.txt`) are preserved
unchanged for the existing `.venv`. See
[`reports/maintenance/dependency_audit.md`](reports/maintenance/dependency_audit.md)
(historical snapshot, dated 2026-12-19) for audited versions and
upgrade risks.

## Running the MATRIX Visualizer

The visualizer is an offline terminal interface over the frozen model
and the **validation split only**; it verifies the checkpoint and
configuration by SHA-256 before inference and cannot read the test split.

```bash
.venv/bin/python -m src.visualizer.cli            # full experience (Kitty recommended)
.venv/bin/python -m src.visualizer.cli --no-rain  # reduced-motion/plain fallback
.venv/bin/python -m src.visualizer.cli --version
```

It requires the local data/model artifacts described below; it will fail
closed with a clear error if they are absent.

## Running offline inference on an unlabeled CSV

The `src/inference/` package (see [`docs/INFERENCE.md`](docs/INFERENCE.md))
runs the same frozen model over your own unlabeled flow CSV — exactly the
65 retained or 78 raw features, no `Label` column — streaming one bounded
chunk at a time:

```bash
.venv/bin/python -m src.inference.cli --input sample_flows.csv
.venv/bin/python -m src.inference.cli --input sample_flows.csv \
    --output results.csv --chunk-size 10000 --top-k 3
.venv/bin/python -m src.inference.cli --input sample_flows.csv \
    --output results.jsonl --format jsonl
```

Model and preprocessing-parameter identities are verified against pinned
hashes at load (fail-closed); existing output files are never overwritten.
Displayed/exported confidence is the **uncalibrated** predicted-class
probability. See [`docs/INFERENCE.md`](docs/INFERENCE.md) for CSV
preparation, output schemas, partial-output behaviour, and limitations.

## Testing

Synthetic test suites live in `tests/` and run entirely on temporary
synthetic data — they never access the real test split or the frozen
checkpoint. Example (see `docs/LIGHTGBM_MODEL.md` §7 for the full list):

```bash
.venv/bin/python -m unittest tests.test_lightgbm_synthetic -v
.venv/bin/python -m pytest -q tests/test_inference_synthetic.py
.venv/bin/python -m pytest -q tests/test_raw_preprocessing_synthetic.py
.venv/bin/python -m pytest -q tests/test_csv_streaming_synthetic.py
.venv/bin/python -m pytest -q tests/test_inference_cli_synthetic.py
.venv/bin/python -m pytest -q tests/test_alerts_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_store_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_streaming_synthetic.py
.venv/bin/python -m pytest -q tests/test_alert_cli_synthetic.py
```

The suites are written in `unittest` style; `requirements-dev.txt` pins
`pytest==9.2.0` for running them under pytest in the project `.venv`.

## Data and model artifact availability

Datasets and trained artifacts are **Git-ignored and unavailable in a
fresh clone**: `data/raw/` and `data/processed/` (including the
preprocessed splits, preprocessing metadata, class weights, and every
LightGBM experiment output) are not tracked, and there is no download
script. The frozen checkpoint therefore exists only in the author's
working tree at
`data/processed/deepshield_work/model_outputs/lightgbm/lightgbm_unweighted_run2/checkpoints/best_model.txt`
(SHA-256 `c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140`).
Tracked model artifacts are limited to the baseline files under
`models/baselines/`. Saved reports under `reports/` — including the
LightGBM validation and final-evaluation metrics quoted above — are
committed and are the portable record of results.

Training and final-evaluation entry points are approval-gated and
write-once; they are documented for reference in
[`docs/LIGHTGBM_MODEL.md`](docs/LIGHTGBM_MODEL.md) §8–§9 and
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §9, not as rerun instructions.

## Limitations and future scope

Current limitations (see `docs/METHODOLOGY.md` §12 for details):

- Weak XSS / Web Attack detection and a persistent XSS ↔ Web Brute Force
  confusion in all LightGBM experiments.
- Ultra-rare classes (Heartbleed: 7 train records; Sql Injection: 15;
  Infiltration: 25) cannot support reliable per-class generalisation claims.
- Results cover one 2017 lab dataset, one split, and one seed; no
  external-dataset or live-network validation.
- Offline CSV evaluation only — no live capture, feature-extraction parity
  check, calibration, explainability, or false-positive triage workflow.
- The ResMLP PortScan failure is diagnosed but unexplained and unfixed.
- Software-environment reproducibility is locked and clean-environment
  proven (above), but dataset/model pipeline reproducibility remains
  bounded by Git-ignored data/artifacts and undocumented provisioning
  steps.

Future scope (not implemented): cost-sensitive decision policies,
calibration, explainability and false-positive investigation tooling,
rare-class data collection, external validation, deployment packaging,
real-time detection, and Sentinel AI integration.

## Documentation index

| Document | Contents |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Research methodology, preprocessing, experiments, selection, final evaluation |
| [`docs/LIGHTGBM_MODEL.md`](docs/LIGHTGBM_MODEL.md) | LightGBM pipeline, configuration, outputs, experiment history |
| [`docs/LIGHTGBM_MODEL_SELECTION.md`](docs/LIGHTGBM_MODEL_SELECTION.md) | Validation comparison, equal-cost rationale, freeze policy, hashes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System architecture, components, data flow, and artifact storage |
| [`docs/INFERENCE.md`](docs/INFERENCE.md) | Frozen inference library + CLI: compatible CSVs, usage, output schemas, interpretation, limitations |
| [`docs/ALERTS.md`](docs/ALERTS.md) | Alert core + SQLite store + streaming integration/CLI: source-ID and duplicate semantics, per-chunk transactions and partial ingestion, database rules, CLI reference, limitations |
| [`docs/LIMITATIONS_AND_FUTURE_SCOPE.md`](docs/LIMITATIONS_AND_FUTURE_SCOPE.md) | Limitations, evaluation caveats, and proposed future work |
| [`docs/DEEPSHIELD_CURRENT_STATUS.md`](docs/DEEPSHIELD_CURRENT_STATUS.md) | **Historical snapshot dated 2026-12-09** (ResMLP era; superseded by the documents above) |
| [`reports/final_evaluation/lightgbm_unweighted_run2/`](reports/final_evaluation/lightgbm_unweighted_run2/) | Final test metrics, per-class tables, authoritative `COMPLETED` state |
| [`reports/final_evaluation/final_test_report.md`](reports/final_evaluation/final_test_report.md) | Earlier baseline test results (2026-12-08) |
| [`reports/baseline_results/baseline_comparison.md`](reports/baseline_results/baseline_comparison.md) | Baseline validation comparison |
| [`reports/splits/split_report.md`](reports/splits/split_report.md) | Leakage-safe split report |
| [`reports/final_dataset_audit.md`](reports/final_dataset_audit.md) | Final dataset quality audit |
| [`reports/dataset_research.md`](reports/dataset_research.md), [`reports/class_imbalance_strategy.md`](reports/class_imbalance_strategy.md) | Early exploration and imbalance strategy (historical) |
| [`reports/maintenance/dependency_audit.md`](reports/maintenance/dependency_audit.md) | Dependency audit and environment notes (dated 2026-12-19; historical snapshot; superseded on lockfile/pytest status by `requirements.lock.txt` and Phase 4) |

## Author

Nishanth T.
