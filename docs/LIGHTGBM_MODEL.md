# DeepShield — LightGBM Multiclass Model

**Status: implementation complete; selected model frozen; final
untouched-test evaluation completed once.**
The code in `src/models/lightgbm/` is finished and synthetic-tested
(the LightGBM *training* pipeline still never reads the test split).
One initial unweighted run (Experiment 1, `lightgbm_unweighted`) was
started on the real train/validation data and was **interrupted at
iteration 200** of a planned 500 (see "Experiment 1 status" below). It
is **not** a completed experiment and **not** a proven early-stopping
optimum: no final model, best-validation summary, per-class report,
or training report was produced for it. Its checkpoint
(`checkpoints/best_model.txt`, 3,000 trees) and per-block history
(`metrics/training_history.csv`) are preserved untouched. A separate
fresh run under a new experiment name completed Experiment 1 as
`lightgbm_unweighted_run2`, which remains the **selected (frozen)
model** (see "Model selection record" below). Experiments 2
(`lightgbm_weighted_run1`) and 3 (`lightgbm_weighted_cap5_run1`) remain
historical comparisons.

The frozen selected model subsequently underwent its one-time final
untouched-test evaluation via the guarded evaluator in
`src/evaluation/final_lightgbm_test_evaluation.py`: evaluation state
**COMPLETED**, **423,559 test rows evaluated, 338 errors** (see §9).
That evaluation was performed once, after model selection, and was
not used for tuning or selection. Any further real-data training
requires separate explicit approval (see "Running experiments
later").

This file is new documentation. It does not replace
`docs/DEEPSHIELD_CURRENT_STATUS.md` or any historical report.

## Experiment 1 status (interrupted run — read before rerunning)

The initial unweighted run wrote only its first three artifacts under
`data/processed/deepshield_work/model_outputs/lightgbm/lightgbm_unweighted/`:
`configs/training_config.json`, `metrics/training_history.csv`
(per-block validation results through iteration 200), and
`checkpoints/best_model.txt` (snapshot at iteration 200; 3,000 trees =
200 × 15 classes). Its best recorded validation macro-F1 was
**0.8485303 (≈84.8530%) at iteration 200**, with patience counter 1 of
4 — training had neither reached the 500-round cap nor triggered
early stopping when it was interrupted. There is no final model, no
best-validation metrics file, no per-class/confusion output, and no
training report for this run; at the time of interruption
`reports/lightgbm_results/` had not yet been created (it was created
later by the completed fresh runs). These artifacts are preserved
as-is and must not be overwritten, resumed into, or represented as a
completed model evaluation. Completing Experiment 1 required a
separate fresh run under a new `experiment_name` (see §8) — done as
`lightgbm_unweighted_run2`, the selected model — and the write-once
preflight deliberately refuses to reuse the interrupted run's
directory.

Runs must be launched from the project root using the project
interpreter — `.venv/bin/python -m src.models.lightgbm.train …` — or
an activated `.venv` (`python -m src.models.lightgbm.train …`).
CODE-OSS workspace configuration (`.vscode/settings.json`) selects
`${workspaceFolder}/.venv/bin/python` with terminal environment
activation enabled.

## 1. Architecture and configuration

Native LightGBM (`lgb.train`) multiclass GBDT — not the sklearn wrapper —
so sample weights, block-wise early stopping, and best-model snapshotting
are under exact project control.

Configuration lives in one frozen dataclass
(`src/models/lightgbm/config.py`, `LightGBMConfig`); presets:

- `unweighted_config()` → **Experiment 1** (`lightgbm_unweighted`)
- `weighted_config()` → **Experiment 2** (`lightgbm_weighted`, raw cap 20)
- `weighted_cap5_config()` → **Experiment 3** (`lightgbm_weighted_cap5_run1`, raw cap 5)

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
- **Experiment 3:** the same strategy with raw cap 5, from the separate
  verified artifacts in
  `data/processed/deepshield_work/class_weights_cap5/class_weights_cap5.npz`
  (normalized max ≈ 2.942, BENIGN ≈ 0.656, sample-weighted mean 1),
  generated by `calculate_class_weights.py --raw-cap 5` (training labels
  only). The loader additionally verifies the declared raw cap against
  `expected_raw_weight_cap` whenever one is supplied — unconditionally,
  even if general metadata validation is disabled — so cap-5 and cap-20
  artifacts can never be cross-loaded. Cap-20 artifacts are unchanged.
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

`requirements-lightgbm.txt` is a **delta-only** file: it pins the single
new package and does **not** by itself recreate the complete
environment.

```
lightgbm==4.7.0
```

Install into the existing venv only (wheel verified compatible with
Python 3.14; LightGBM's `py3-none-manylinux` wheel loads its native
library via ctypes):

```
.venv/bin/pip install --no-deps -r requirements-lightgbm.txt
```

`--no-deps` guarantees no existing dependency is changed. The
pre-existing packages that must already be present in `.venv`
(verified on Python 3.14.10; `pip check` passes) are: numpy 2.5.5,
pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0,
threadpoolctl 3.8.0, and narwhals 2.29.0 (plus torch 2.15.0+cpu for
other project code, not used by this package).

For a **fresh** environment, do not use the delta-only install above:
install CPU-only PyTorch first from `requirements/torch-cpu.txt`,
then the adopted lock `requirements.lock.txt` from PyPI (see
`README.md` §Environment). This split-lock procedure was proven in a
clean CPython 3.14.10 environment in Phase 3B (2026-12-26: 33/33
runtime/dev versions reproduced, 249 synthetic tests passed). The
delta-only explanation above is retained as the historical record of
how the packages were originally added to the existing `.venv`.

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
training, and output-directory write-once protection. The guarded
final evaluator (§9) has its own synthetic suite in
`tests/test_lightgbm_final_evaluation.py` (temporary data only; the
real test split and frozen checkpoint are never accessed by tests).

## 8. Running experiments later (historical commands; NOT approved for rerun)

The commands below record how the three completed validation
experiments were run. They are **not** a standing approval to rerun
anything: the selected model is frozen (§9, §10), Experiments 2 and 3
are historical comparisons, and the write-once preflight refuses
every existing experiment/reports directory. Any new training would
require separate explicit approval and a new `--experiment-name`.

Only after such approval, launched from the
project root with `.venv/bin/python` (or an activated `.venv`). The
interrupted Experiment 1 directory (`lightgbm_unweighted/`) is
preserved and write-once protected, so the completion run used a
new `--experiment-name`; omitting the option keeps the preset default
names (`lightgbm_unweighted` / `lightgbm_weighted`), which the
preflight refuses while those directories exist:

```
# Experiment 1 completion — fresh unweighted run under a new name (completed as lightgbm_unweighted_run2)
.venv/bin/python -m src.models.lightgbm.train --experiment unweighted --experiment-name lightgbm_unweighted_run2 --execute-real-training

# Experiment 2 — capped square-root class weights (raw cap 20) (completed as lightgbm_weighted_run1)
.venv/bin/python -m src.models.lightgbm.train --experiment weighted --experiment-name lightgbm_weighted_run1 --execute-real-training

# Experiment 3 — capped square-root class weights (raw cap 5) (completed as lightgbm_weighted_cap5_run1)
# (weight generation is separate:)
# .venv/bin/python -m src.preprocessing.calculate_class_weights --raw-cap 5
# .venv/bin/python -m src.models.lightgbm.train --experiment weighted_cap5 --execute-real-training
```

Without `--execute-real-training` the CLI refuses and loads nothing,
with or without `--experiment-name`. There is no resume mode: an
interrupted run is never continued in place.
Expectation management: each run trains up to 500 rounds × 15 trees with
a full chunked validation evaluation every 25 rounds (no per-round
internal validation evaluation — see §4). The per-block log prints
seconds/block (25 training rounds + one chunked evaluation); the
evaluation portion grows mildly as trees accumulate, so a block-1
projection is indicative rather than exact and should be revisited
after a few blocks before committing to the full run.

## 9. Final evaluation (completed once, approval-gated)

Final test-set evaluation was performed **once**, after
`lightgbm_unweighted_run2` had been selected on validation evidence
and frozen, via the guarded one-time evaluator in
`src/evaluation/final_lightgbm_test_evaluation.py`
(`--execute-final-test-evaluation`). It was not used for tuning or
for model selection, and the write-once state machine refuses any
rerun. Results (in `reports/final_evaluation/lightgbm_unweighted_run2/`):

- Evaluation state: **COMPLETED** — **423,559 test rows evaluated,
  338 errors** (accuracy 0.999202, macro-F1 0.896623, log loss
  0.002540; see `final_metrics.json` for the full suite).
- `evaluation_state.json` is the **authoritative** completion
  record. `evaluation_summary.json` permanently retains its
  pre-transition value `REPORTS_VERIFIED_PENDING_COMPLETION`
  (written before the COMPLETED transition, by design); readers must
  not treat that field as the final status, and the historical
  report files must not be rewritten to “fix” it.

The LightGBM *training* code in `src/models/lightgbm/` still never
reads the test split; the only test access was this single guarded
final evaluation of the frozen checkpoint. (The test split was
historically also used once for baseline evaluation, before this
pipeline.)

## 10. Implementation status

- ✅ Implementation complete (config, dataset, metrics, training logic, CLI guard incl. `--experiment-name` override, docs, synthetic tests).
- ⏸️ Experiment 1 (initial run): **interrupted at iteration 200/500** (best recorded validation macro-F1 ≈84.8530% at iteration 200; checkpoint + history preserved untouched). Not completed, not a proven early-stopping optimum, and not a completed model evaluation. It was completed by a separate fresh run, `lightgbm_unweighted_run2` (see §8).
- ✅ Selected model frozen: `lightgbm_unweighted_run2`. Experiments 2 and 3 remain historical comparisons.
- ✅ Final untouched-test evaluation completed once (state `COMPLETED`; 423,559 rows, 338 errors — see §9). The training pipeline itself never accesses the test split. Further training or re-evaluation would require separate explicit approval and new write-once destinations.

## Model selection record

Three completed validation experiments (`lightgbm_unweighted_run2`,
`lightgbm_weighted_run1`, `lightgbm_weighted_cap5_run1`) have since been
compared and Experiment 1 (`lightgbm_unweighted_run2`) frozen as the
validation-selected candidate. Experiments 2 and 3 are preserved as
historical comparisons. See `docs/LIGHTGBM_MODEL_SELECTION.md` for the
decision, comparison table, rationale, freeze policy, and artifact hashes.
The selected model has since undergone its one-time final
untouched-test evaluation (COMPLETED; §9); those results post-date
selection and did not influence it.

**Cap-provenance note (historical reports — do not rewrite).** The
saved Experiment 1 (`lightgbm_unweighted_run2`) and Experiment 2
(`lightgbm_weighted_run1`) configs/metrics predate the
`class_weight_raw_cap` / class-weight-path provenance fields, so
those fields are absent there; Experiment 3
(`lightgbm_weighted_cap5_run1`), saved after the fields were added,
records raw cap 5.0 and the cap-5 artifact paths. Weighting identity
is nevertheless unambiguous: Experiment 1 is unweighted
(`use_class_weights=false`), Experiment 2 used the cap-20 artifacts
under `class_weights/`, and Experiment 3 used the cap-5 artifacts
under `class_weights_cap5/` (see §3 and the selection record). The
historical files are preserved byte-for-byte rather than backfilled.
