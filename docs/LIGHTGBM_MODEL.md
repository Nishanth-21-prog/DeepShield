# DeepShield — LightGBM Multiclass Model

**Status: implementation complete; model training NOT yet performed.**
The code in `src/models/lightgbm/` is finished and synthetic-tested.
No LightGBM model has been trained on the real dataset, no real
validation evaluation has been run, and the test split has never been
accessed by this pipeline. Training requires separate explicit approval
(see "Running experiments later").

This file is new documentation. It does not replace
`docs/DEEPSHIELD_CURRENT_STATUS.md` or any historical report.

## 1. Architecture and configuration

Native LightGBM (`lgb.train`) multiclass GBDT — not the sklearn wrapper —
so sample weights, block-wise early stopping, and best-model snapshotting
are under exact project control.

Configuration lives in one frozen dataclass
(`src/models/lightgbm/config.py`, `LightGBMConfig`); presets:

- `unweighted_config()` → **Experiment 1** (`lightgbm_unweighted`)
- `weighted_config()` → **Experiment 2** (`lightgbm_weighted`)

Approved initial preset:

| Parameter | Value | Notes |
|---|---|---|
| objective / num_class | `multiclass` / 15 | |
| metric | `multi_logloss` | secondary (monitoring) metric |
| boosting_type | `gbdt` | histogram-based |
| learning_rate | 0.05 | |
| num_leaves / max_depth | 31 / -1 | leaf-wise; complexity via `num_leaves` + `min_data_in_leaf` |
| max_bin | 127 | uint8 binning |
| feature_fraction | 0.8 | per tree |
| bagging_fraction / bagging_freq | 0.8 / 1 | |
| lambda_l1 / lambda_l2 | 0 / 1 | |
| min_data_in_leaf | 100 | forbids pure tiny-class leaves at this scale |
| num_threads | 4 | leaves headroom on the shared 4-core machine |
| seed (+ data/feature/bagging seeds) | 42 | `deterministic=true` when `deterministic=True` (correct LightGBM 4.7.0 parameter name; verified accepted with no unknown-parameter warning) |
| max_boost_rounds | 500 | hard cap |
| eval_block_rounds | 25 | validation evaluated every block |
| early-stopping patience | 100 rounds (4 blocks) | on validation macro-F1 |
| early-stopping min_delta | 0.001 | improvement must exceed this to reset patience |

Invalid combinations (e.g. rounds not a multiple of the block size,
fractions outside (0, 1], unsafe experiment names) raise `ValueError` at
config construction.

## 2. Dataset loading

`src/models/lightgbm/dataset.py` is NumPy-only (no torch import):

1. `load_and_validate_metadata()` enforces the finalized contract from
   `data/processed/deepshield_work/preprocessed/preprocessing_metadata.json`:
   `verified=true`, exactly 65 features, target `Label`, a consistent
   15-class `label_mapping`/`inverse_label_mapping`, and exact expected
   row counts (train 1,976,604; val 423,560).
2. `load_split_arrays()` reads CSVs in 50,000-row chunks into a single
   preallocated **float32** feature matrix and **int64** label vector
   (string labels encoded via the metadata mapping). It checks the exact
   header order (`features + ["Label"]`), finiteness, no unknown labels,
   exact row count, and presence of all 15 classes. **No preprocessing is
   ever refitted** — the finalized train-only median/IQR pipeline outputs
   are consumed as-is.
3. The test split is refused by resolved path *and* by filename
   (`test.csv`) before any content is read.

Only these files are ever used for training-phase work (later, on approval):
`…/preprocessed/train.csv`, `…/preprocessed/val.csv`.

**Memory:** float32 train ≈ 490 MiB, val ≈ 105 MiB, int64 labels ≈ 18 MiB.
LightGBM additionally bins features to uint8 (train ≈ 123 MiB, val ≈ 26 MiB)
and allocates per-round gradients/hessians (order 0.2–0.5 GiB) and
histograms (~2 MiB per dense histogram set). Chunked CSV reading avoids
any float64 copy of the full dataset. `Dataset(..., free_raw_data=False)`
is required for block continuation (verified LightGBM 4.7.0 behaviour),
so the raw float32 train matrix stays referenced by the Dataset — this is
included in the budget above and remains well within 15 GiB.

## 3. Class-weight handling

- **Experiment 1:** unweighted (`sample_weight=None`).
- **Experiment 2:** the existing verified capped square-root
  inverse-frequency weights from
  `data/processed/deepshield_work/class_weights/class_weights.npz`
  (normalized max ≈ 10.559, BENIGN ≈ 0.589, sample-weighted mean 1).
  `load_class_weights()` validates shape (15,), finiteness, positivity,
  class indices 0–14, and label order against the preprocessing metadata,
  and cross-checks per-class counts plus raw/normalized weights (and the
  sample-weighted mean of 1) against `class_weights_metadata.json` before
  expanding to per-sample weights. Weights apply to **training only**;
  validation is always scored unweighted.
- No SMOTE, oversampling, aggressive inverse-frequency weighting, or
  class removal anywhere. All 15 classes are always retained.

## 4. Metrics and model-selection strategy

`src/models/lightgbm/metrics.py` computes, always with fixed labels
0–14 and `zero_division=0` (a never-predicted class appears with 0.0
precision/recall/F1 rather than being dropped):

accuracy · macro precision/recall/**F1 (primary)** · weighted
precision/recall/F1 · multiclass log loss · per-class precision, recall,
F1, support · raw and row-normalized 15×15 confusion matrices.

Consistency is enforced (confusion total and support sum must equal the
sample count). `evaluate_in_chunks()` predicts in 50,000-row chunks so
peak memory stays bounded on the full validation set.

**Early stopping (macro-F1, block-wise — not LightGBM's built-in):**
train 25 rounds → evaluate full validation set in chunks → log loss is
computed from the block-end probabilities and the full metric suite is
recorded. No `valid_sets` are passed to LightGBM during training:
LightGBM would otherwise evaluate the validation set after *every*
round, which is quadratic overhead that the block design avoids. The
absolute-best block (strict macro-F1 improvement) is snapshotted;
patience (100 rounds = 4 blocks) resets only on improvements of at
least 0.001 over the patience-best. LightGBM's built-in early stopping
monitors log loss and is deliberately **not** used for stopping.
Verified 4.7.0 quirks handled: block continuation needs
`free_raw_data=False`; `save_model(num_iteration=…)` truncation was
observed not to reduce multiclass tree counts, so the best booster is
snapshotted at the moment its block becomes best.

**Block-training limitations (methodological, accepted):**
(1) *Granularity* — the optimum inside a 25-round block is unreachable;
best-iteration resolution is one block (±24 rounds, first checkpoint at
round 25). (2) *Not monolithic-equivalent* — each block segment re-seeds
LightGBM's RNGs from the same configuration, so block-wise training is a
valid reproducible procedure in its own right but is **not** numerically
identical to a single uninterrupted 500-round run. Comparisons must be
made between identically block-trained runs (Experiments 1 vs 2).

Caveat recorded in every run report: Heartbleed (val support 2),
Sql Injection (3) and Infiltration (6) make macro-F1 partly noise-driven;
judge experiments on the full per-class table, not macro-F1 alone.
Reference: Random Forest best validation macro-F1 **81.8278%** — trained
on a 100,000-row sample, whereas LightGBM experiments use the full
1,976,604 rows; comparisons must state training rows.

## 5. Outputs and write-once protection (when training runs)

Per approved experiment, under
`data/processed/deepshield_work/model_outputs/lightgbm/<experiment>/`:

```
configs/training_config.json
checkpoints/best_model.txt        # snapshot at best macro-F1 block
checkpoints/final_model.txt
metrics/training_history.csv      # per-block logloss + metrics
metrics/best_validation_metrics.json
metrics/best_per_class_metrics.csv
metrics/best_confusion_matrix.csv (+ normalized)
reports/training_report.md
```

Lightweight copies also go to `reports/lightgbm_results/<experiment>/`.
`prepare_experiment_output_dir()` **refuses to start if the directory
already exists** — completed experiments can never be overwritten; a
rerun requires a new `experiment_name`. Both the experiment and reports
destinations are pre-flight checked (fresh + outside every protected
historical directory, by resolved path) **before any dataset is loaded**.
`training_history.csv` is flushed to disk after every completed block,
so an interrupted run retains the history of its finished blocks.
Nothing is created on import.

## 6. Dependency

`requirements-lightgbm.txt` pins the single new package:

```
lightgbm==4.7.0
```

Install into the existing venv only (wheel verified compatible with
Python 3.14; LightGBM's `py3-none-manylinux` wheel loads its native
library via ctypes):

```
.venv/bin/pip install --no-deps -r requirements-lightgbm.txt
```

`--no-deps` guarantees no existing dependency (numpy 2.5.5, scipy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.1, torch 2.15.0+cpu) is changed.
`HISTORICAL_PRESERVATION_MANIFEST.csv` (repo root) anchors all historical
artifacts; the LightGBM work was verified not to alter any listed file.

## 7. Synthetic tests

`tests/test_lightgbm_synthetic.py` (stdlib `unittest`, synthetic data only):

```
.venv/bin/python -m unittest tests.test_lightgbm_synthetic -v
```

Covers config defaults/validation, LightGBM acceptance of the
`deterministic` parameter (subprocess check for unknown-parameter
warnings), label encoding, metadata validation, chunked synthetic-CSV
loading, `test.csv` refusal, class-weight loading/ordering and full
metadata-consistency (counts, raw/normalized weights), known-value
metric checks (including a never-predicted class), chunked-vs-full
prediction equivalence, early-stopping tracker semantics plus an
integration test (best checkpoint ≠ final booster when the best block
precedes the last, saved predictions reproduce the best booster),
per-block history persistence under simulated interruption, CLI
refusal before any data loading, reports-directory preflight,
protected-path refusal, determinism, weighted/unweighted synthetic
training, and output-directory write-once protection.

## 8. Running experiments later (NOT approved yet)

Only after separate explicit training approval:

```
# Experiment 1 — unweighted
.venv/bin/python -m src.models.lightgbm.train --experiment unweighted --execute-real-training

# Experiment 2 — capped square-root class weights
.venv/bin/python -m src.models.lightgbm.train --experiment weighted --execute-real-training
```

Without `--execute-real-training` the CLI refuses and loads nothing.
Expectation management: each run trains up to 500 rounds × 15 trees with
a full chunked validation evaluation every 25 rounds (no per-round
internal validation evaluation — see §4). The per-block log prints
seconds/block (25 training rounds + one chunked evaluation); the
evaluation portion grows mildly as trees accumulate, so a block-1
projection is indicative rather than exact and should be revisited
after a few blocks before committing to the full run.

## 9. Final evaluation (future, approval-gated)

Final test-set evaluation is out of scope for this phase. It may happen
only after a model and configuration are explicitly frozen and approved
for final assessment, must be documented as such (the test split was
historically used once for baseline evaluation), and must never be used
for tuning. No code in this package reads the test split.

## 10. Implementation status

- ✅ Implementation complete (config, dataset, metrics, training logic, CLI guard, docs, synthetic tests).
- ⏳ Training approval: pending. No real-data training or validation evaluation has been performed.
