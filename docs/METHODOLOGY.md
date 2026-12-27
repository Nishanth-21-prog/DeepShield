# DeepShield — Research Methodology

**Project:** DeepShield — multiclass network intrusion detection on CIC-IDS2017
**Frozen selected model:** `lightgbm_unweighted_run2` (LightGBM, unweighted)
**Status of this document:** describes the methodology as implemented and
recorded in the repository. Numerical claims are taken from the saved
reports and documentation listed at the end of §12; they are not new
measurements. Where a statement is interpretation rather than a recorded
result, it is worded as such.

**Related documents:** project overview in [`../README.md`](../README.md);
system design in [`ARCHITECTURE.md`](ARCHITECTURE.md); the selection
decision in [`LIGHTGBM_MODEL_SELECTION.md`](LIGHTGBM_MODEL_SELECTION.md);
and limitations/future scope in
[`LIMITATIONS_AND_FUTURE_SCOPE.md`](LIMITATIONS_AND_FUTURE_SCOPE.md).

---

## 1. Research Objective

DeepShield is a multiclass network intrusion detection study. Its task is
to classify a single network-flow record into one of **15 categories**:
benign traffic (`BENIGN`) or one of 14 attack categories present in the
dataset (four DoS variants, DDoS, PortScan, FTP-Patator, SSH-Patator, Bot,
three Web Attack categories, Infiltration, and Heartbleed).

The formal classification objective is accompanied by a practical one that
shapes every design decision in this project: **detect attacks while
controlling false alarms**. In an operational network, the two error types
have different consequences. An attack classified as `BENIGN` (a *missed
attack*) may pass unexamined; a benign flow classified as an attack (a
*false alarm*) consumes analyst attention. A model that is accurate overall
but misses a whole attack category, or that alarms too often on benign
traffic, is not useful merely because its headline accuracy is high. This
is why the project (i) builds leakage-safe splits (§4), (ii) studies
class imbalance explicitly (§6), (iii) compares models with macro-averaged
and per-class metrics rather than accuracy alone (§10), and (iv) selects
the final model under an explicit, equal-cost comparison of missed attacks
and false alarms (§8).

## 2. Dataset Description

The dataset is **CIC-IDS2017** (Canadian Institute for Cybersecurity),
using the `MachineLearningCSV` release: flow records produced by the
CICFlowMeter feature extractor from traffic captured on 3–7 July 2017.
The given starting point is eight CSV files containing
**2,830,743 records** and **79 columns** — **78 numerical flow features**
plus the target column `Label` — with **15 distinct labels**.

Three dataset stages must be distinguished, because most older project
documents refer to one stage or another:

| Stage | Artifact | Records | Columns | Meaning |
|---|---|---:|---:|---|
| Raw | 8 `MachineLearningCSV` files in `data/raw/` | 2,830,743 | 79 | As distributed; headers/labels unnormalised, infinities present |
| Cleaned then conflict-free | `data/processed/conflict_free_dataset.csv` | 2,823,723 | 79 | Stage-1 cleaning applied (§3) and every label-conflicting record group removed (§3); still 78 features, duplicates and constants retained |
| Transformed (working) splits | `data/processed/deepshield_work/preprocessed/{train,val,test}.csv` | 1,976,604 / 423,560 / 423,559 | 66 | After split (§4) and the Priority-2/3 transforms (§5): **65 features** + `Label` |

The raw-to-conflict-free BENIGN count, for example, changes from 2,273,097
(raw; `reports/dataset_research.md`) to 2,272,361 (conflict-free;
`reports/final_dataset_audit.md`) because of the removed conflicts. Totals
from different stages are therefore not interchangeable, and this document
states the stage wherever a count is used.

Of the five recorded days and all attack families, the dataset is severely
imbalanced (§6): BENIGN is about 80.5% of the conflict-free data, while
Heartbleed has 11 records in total.

## 3. Data Cleaning

Cleaning was performed in audited stages (`src/preprocessing/`,
`src/analysis/`; see `reports/final_dataset_audit.md`).

**Stage-1 cleaning** (`clean_dataset.py`) reads the eight input files in
50,000-row chunks, strips leading/trailing whitespace from column names
and labels (the raw files contain a duplicated `Fwd Header Length` header,
which pandas disambiguates as `Fwd Header Length` and `Fwd Header Length.1`),
and converts the 4,376 infinite values in `Flow Bytes/s`/`Flow Packets/s`
to missing values. Chunks are streamed to a temporary file during
processing; only after exact expected record, column, and missing-value
count checks all pass is that temporary file promoted to
`cleaned_dataset.csv` (on failure the temporary file is removed and any
existing output is not replaced; the implementation makes no fsync
durability claim for this promotion).

**Conflict identification and removal.** Exact duplicate *feature vectors*
carrying *different* labels are ambiguous supervision: no classifier can
correctly learn both. The project identified **698 such conflicting
feature groups (7,020 records)** (`src/analysis/label_conflict_analysis.py`,
`reports/exact_label_conflicts.csv`) and removed them
(`remove_conflicting_records.py`), producing the conflict-free dataset
with **0 remaining conflicts**. This is a removal of unlearnable,
contradictory examples, not of hard examples in general.

**Missing-value investigation.** In the conflict-free data there are
**5,026 missing values**: `Flow Bytes/s` and `Flow Packets/s` are each
missing in 2,513 records, and in every case `Flow Duration == 0` — a
zero-duration flow from which a rate cannot be computed. These records
were *retained* at this stage so that imputation could later be fitted
strictly on the training split (§5), rather than leaking information by
imputing before splitting.

**Duplicate handling.** Same-label exact duplicates were investigated
separately: 2,520,966 unique feature vectors, **94,781 duplicate groups**
and 302,757 excess records. Unlike conflicting duplicates, same-label
duplicates may reflect genuine traffic multiplicity, so they were
**retained** — but this retention creates a leakage risk that the split
must neutralise (§4).

**Constant and duplicate features.** Two structural defects were verified
across all 2,823,723 conflict-free records: 8 features are constant zero
(`Bwd PSH Flags`, `Bwd URG Flags`, and the six `Fwd/Bwd Avg …/Bulk` rates),
and 5 column pairs are byte-for-byte identical (e.g. `Total Fwd Packets`
≡ `Subflow Fwd Packets`, `Fwd Header Length` ≡ `Fwd Header Length.1`).
Both kinds carry no additional information; they are dropped inside the
post-split preprocessing (§5), not in the audited artifact, so the audit
remains a faithful record of the source data.

## 4. Dataset Splitting

The conflict-free data were split once, deterministically
(`split_dataset.py`, **seed 42**), into **70% / 15% / 15%**
train/validation/test, with an independent on-disk validator
(`validate_splits.py`; all checks PASSED, `reports/splits/split_report.md`):

| Split | Records | Share | Unique feature groups |
|---|---:|---:|---:|
| Train | 1,976,604 | 70% | 1,765,476 |
| Validation | 423,560 | 15% | 377,708 |
| Test | 423,559 | 15% | 377,782 |
| **Total** | **2,823,723** | **100%** | **2,520,966** |

The split is **stratified** (per-class proportions preserved; the three
ultra-rare classes use fixed targets, e.g. Heartbleed 7/2/2) and
**group-aware**: every exact feature vector — all members of a duplicate
group — is assigned to a single split. This matters because a duplicated
flow is trivially memorisable: if copies of the same feature vector fell
in both train and test, a model could score highly by recognising records
it had already seen, and the evaluation would overstate generalisation to
*new* traffic. Group-aware splitting removes that channel of leakage,
which is precisely the failure mode random row-splitting would have
introduced here given the 302,757 excess duplicates. Reproducibility of
the assignment itself is anchored by its SHA-256
(`16813856424e46a9e0439c8dd4f1c146fde415d6302fd9d22ac6bddd306c075b`).

The assignment is not a random shuffle. For each class independently,
duplicate groups are kept intact and the split is optimised from
**16 starts**: a greedy initialisation (the first start in deterministic
order, the rest shuffled within duplicate-size tiers) is followed by
local search (at most 500 iterations) that improves the assignment
against the per-class targets — minimising relative squared deviation
from the 70/15/15 targets — and the best of the 16 starts is retained
(`split_dataset.py`, `optimize_all_classes`). The optimiser is run a
second time and the assignment hashes compared, so determinism is
checked rather than assumed.

## 5. Preprocessing

All transformations below were fitted on the **training split only** and
then applied unchanged to validation and test
(`fit_preprocessing.py`, Priority 3; verified parameters in
`preprocessing_metadata.json`). No preprocessing statistic was ever refit
on validation or test data downstream.

**Staged execution and working copies.** There is no single end-to-end
runner for the full pipeline (no Makefile or `pyproject.toml`): stages
are run separately, in order — cleaning, conflict removal, splitting,
then the Priority-2/3 transforms and experiments. The split stage
(`split_dataset.py`) writes its outputs to
`data/processed/splits/{train,val,test}.csv`; the later stages
(`treat_invalid_values.py`, `normalize_attack_labels.py`,
`fit_preprocessing.py`) instead operate on working copies at
`data/processed/deepshield_work/{train,val,test}.csv`, producing the
final `preprocessed/` splits.

**Safe provisioning (`provision_working_copies.py`).** The tracked
provisioning utility copies *only* the approved training/validation
artifacts and split reports —
`data/processed/splits/{train,val}.csv` to `train.csv`/`val.csv`, and
`reports/splits/{split_report.md,split_metadata.json,split_class_distribution.csv}`
under `reports/splits/` — into `data/processed/deepshield_work/`. It is
dry-run by default (prints the plan and writes nothing); `--execute`
performs the provisioning; `--verify-only` is a read-only check that
the sources and the already-provisioned copies still match the
`HISTORICAL_PRESERVATION_MANIFEST.csv` anchors, intended immediately
after provisioning and *before* any downstream preprocessing
transforms the copies. Safety is fail-closed throughout: sources must
match their manifest size/SHA-256 anchors before anything is copied;
copies are staged under `.provision_staging` (created with restrictive
`0700` permissions) and each staged file’s SHA-256 is verified before
any promotion; promotion itself is by hard-link creation, so an
existing destination — including a dangling symlink, or one created
concurrently — is never overwritten. Symlink and directory-structure
checks cover the source, manifest, work-directory, destination, and
staging path chains (a relative `--work-dir` is interpreted relative
to the repository root, any `..` component is refused, and absolute
paths without `..` remain subject to those checks). There is no CLI
option to include protected artifacts.

**Orchestrator (`run_pipeline.py`).** The pipeline orchestrator is
dry-run by default and, in its current version, orchestrates only the
safe provisioning stage above: `--execute` invokes
`provision_working_copies` as a subprocess with the working directory
pinned to the selected root, a per-stage timeout
(`--timeout-seconds`, default 300s), and stop-on-first-failure
semantics, after an in-process preflight that reports which checks it
performed and which are deferred to execution. Every other registered
stage — upstream stages that read the full corpus, the split stage,
the in-place transforms, and the dependency-blocked
`calculate_class_weights` — is statically classified
protected/blocked, is never probed or executed by the orchestrator,
and cannot be selected with `--only` (only the safe provisioning
stage can). A passing dry-run is not a guarantee that execution will
succeed, because the deferred checks run only at execution time.

**Operating assumption.** These tools are designed for a **trusted
local operator** and for accidental filesystem failures — explicitly
*not* against a hostile concurrent process. The accepted assumption
(Phase 5.4C) is that **no other process writes to the source tree, the
manifest, or the work directory while provisioning runs**; path
validation is pathname-based and does not claim descriptor-based
(`dir_fd`/`O_NOFOLLOW`) race-proof protection against concurrent
modification. The protected-artifact boundary (below) is likewise a
procedural safeguard for the operator, not an operating-system
permission boundary.

**Interrupted promotion and manual recovery.** Multi-file promotion
is *not* an atomic transaction, and the utility does not automatically
resume or roll back: it has no durable journal and performs no
`fsync`-based durability protocol. If execution is interrupted or
fails midway, some destinations may already be promoted — each one a
complete hard link to a hash-verified staged copy, never a partial
file — while the remaining staged copies stay preserved in the staging
directory, and a rerun refuses to proceed while staging or any
destination exists. Recovery is manual:

1. Inspect the preserved staging directory and inventory which
   destinations were actually created.
2. Run `--verify-only` to verify the promoted copies against the
   manifest anchors (before any downstream transform).
3. Manually remove the staging directory created by the interrupted
   run when it is no longer needed.
4. Before restarting a complete provisioning run, manually reconcile
   any already-promoted destinations from that run; execution will
   refuse to overwrite existing destinations.

Do not delete or modify pre-existing historical contents of
`data/processed/deepshield_work/` under the guise of recovery: that
directory predates this utility and must remain protected. Remove
only staging/destinations established above to belong to the
interrupted run, and only once they are independently established to
be safe to remove.

**Reproducibility limitation.** This workflow deliberately excludes
the protected artifacts — the final test split
(`data/processed/splits/test.csv`), the row-level split assignments
(`data/processed/splits/split_assignments.npz`), and the complete
conflict-free dataset
(`data/processed/conflict_free_dataset.csv`) — and they are never
opened, hashed, copied, or parsed by either tool. Downstream
preprocessing stages that, as written, require those artifacts remain
blocked in the orchestrator. The safe provisioning workflow therefore
provisions only train/validation working copies and split reports: it
is **not full end-to-end preprocessing reproducibility**, and no such
claim should be made for it.

**Invalid negative-value handling** (`treat_invalid_values.py`, applied to
the working split copies). Negative values were investigated in depth
(`reports/feature_analysis/negative_value_investigation.md`): most are
source-present anomalies, and the −1 values in `Init_Win_bytes_forward`/
`backward` are plausible TCP initial-window sentinels. In the working
copies, negative values in 11 timing/header/rate features (e.g.
`Flow Duration`, `Fwd Header Length`, `min_seg_size_forward`) were
converted to missing values — so that the train-fitted median imputation
below handles them — while the two `Init_Win_bytes_*` features were
deliberately preserved unchanged. (No sentinel indicator feature was
introduced; this is a recorded limitation, §12.) Note the distinction
from §3: negatives were retained in the *audited conflict-free artifact*;
the conversion happens only in the post-split working copies.

**Label normalization** (`normalize_attack_labels.py`). Three raw Web
Attack labels contain the Unicode replacement character `�`. In the
working copies they are display-normalised to `Web Attack - Brute Force`,
`Web Attack - XSS`, and `Web Attack - Sql Injection`. This is a renaming
of the same three classes, not a merge; it is why split-stage reports
show `�` while model reports show `-`.

**Train-only median imputation and robust scaling.** For each retained
feature, the training median is computed (ignoring missing values);
missing values are filled with that median; the median and interquartile
range (IQR = Q3 − Q1) of the imputed training column define the transform
`x′ = (x − median_train) / IQR_train`. Robust (median/IQR) scaling is used
because several features contain extreme outliers (e.g. `Flow Bytes/s` up
to ≈2.07×10⁹ in the source data), against which mean/σ scaling would be
distorted. If a training IQR is zero, the scale falls back to **1.0**, so
the feature is merely centred rather than divided by zero.

**Feature removal and final representation.** The 8 constant features and
the second member of each of the 5 identical pairs
(`Subflow Fwd Packets`, `Subflow Bwd Packets`, `SYN Flag Count`,
`CWE Flag Count`, `Fwd Header Length.1`) are removed: 78 − 8 − 5 =
**65 features**. One near-duplicate pair (`Total Length of Fwd Packets` /
`Subflow Fwd Bytes`) is *retained* because the columns are not identical.
Labels are encoded by the fixed sorted mapping in the metadata
(`BENIGN`=0 … `Web Attack - XSS`=14). The output is written to a staging
directory and renamed into place only after the row-count, finiteness,
and class-set checks pass; the metadata records `verified=true`, the
exact feature order, all removals, and expected row counts. (Unlike the
final evaluator in §9, this promotion claims no fsync durability.)

**Leakage prevention, summarised.** (i) Splitting precedes all fitting;
(ii) every fitted quantity (medians, IQRs, label mapping, class weights
in §6) comes from the training split only; (iii) downstream consumers
re-validate the metadata contract (feature count/order, verified flag,
row counts, class mapping) before reading data, and the LightGBM
training code (like the ResMLP dataset loader) refuses any `test.csv`
path outright (§7).

## 6. Class Imbalance

With BENIGN at ≈80.5% and Heartbleed at 11 records overall (7 in train),
an unweighted model can minimise its loss by favouring majority classes.
The studied remedy is **training-only class weighting**: sample weights
derived solely from training-label counts, applied to the training loss
only, with validation/test distributions preserved
(`calculate_class_weights.py`; `reports/class_imbalance_strategy.md`).

The chosen family is **capped square-root inverse-frequency weighting**:

\[
w_c^{raw}=\min\!\left(\sqrt{N/n_c},\ \text{cap}\right),
\qquad\text{then normalised so } \sum_c n_c w_c / N = 1,
\]

where *N* is the training size and *n_c* the training count of class *c*.
The square root tempers the extreme ratios of plain inverse-frequency
weighting. For Heartbleed (training count 7) the two schemes differ
sharply: the standard-balanced scheme would assign weight ≈18,825,
whereas the square-root formula gives $\sqrt{N/n_c} \approx 531$ before
the cap — so at cap 20 (or 5) it is the cap, not the square root, that
bounds the rarest classes' weights. Two verified configurations were
produced:

| Configuration | Raw cap | Max normalised weight | BENIGN weight |
|---|---:|---:|---:|
| Cap-20 (Exp. 2 / ResMLP / MLP-w / RF-w / SGD-w) | 20 | ≈10.559 | ≈0.589 |
| Cap-5 (Exp. 3) | 5 | ≈2.942 | ≈0.656 |

**SMOTE and oversampling were not used** in any experiment, and no class
was removed: the 15-class problem is retained throughout. Whether
weighting *helps* is an empirical question answered per model in §7–§8 —
for LightGBM it reduced missed attacks but increased false alarms (§8).

## 7. Model Experiments

Experiments were run in a fixed progression, all on the 65-feature
representation with the splits of §4. Experiment tracking is file-based
(configuration, history, checkpoint, metrics, and report files per run);
there is no external experiment-tracking service. The stricter
**write-once** safeguards are specific to the LightGBM pipelines, and
must not be read across to the other families: LightGBM training stores
per-block history (flushed after every block) and snapshots the best
booster at the moment a block becomes best, and both LightGBM training
and the LightGBM final evaluator preflight-refuse existing output
directories, protected paths, and test inputs, so completed artifacts
cannot be overwritten silently. The classical baselines and the ResMLP
do **not** implement identical safeguards — they create fixed output
directories with `exist_ok` semantics and write artifacts there (the
ResMLP additionally writes checkpoints via a temporary file replaced
into place, but has no experiment-directory refusal). Historical files
named in `HISTORICAL_PRESERVATION_MANIFEST.csv` and the selection-record
hashes (§11) anchor integrity.

**Classical baselines** (`src/models/baselines/`; results in
`reports/baseline_results/baseline_comparison.md`). A majority-class
DummyClassifier (full training labels) establishes the accuracy floor
that a trivial model reaches (validation accuracy 80.47% — essentially
the BENIGN share — against macro-F1 5.95%, demonstrating why accuracy
alone is inadequate here). Random Forest, SGD, and a small PyTorch MLP
were each trained unweighted and weighted on the same reproducible,
stratified **100,000-record** training sample and compared on validation.
All weighted variants load the same cap-20 normalised weight artifact
(`class_weights.npz`), but pass it to the model differently: Random
Forest and SGD receive it as scikit-learn's `class_weight` parameter
(a `{class_index: weight}` mapping), whereas the MLP converts it to a
tensor and passes it as the `weight=` argument of `CrossEntropyLoss`
(loss weighting). The unweighted variants pass no weight (`None`), and
the DummyClassifier has no weighted variant:

| Model (validation) | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Random Forest — weighted | 99.7818% | **81.8278%** | 99.7773% |
| Random Forest — unweighted | 99.7500% | 76.8882% | 99.7287% |
| MLP — weighted | 77.1699% | 29.3882% | 80.9111% |
| MLP — unweighted | 76.9039% | 13.4825% | 77.2439% |
| SGD — unweighted | 47.1629% | 10.8291% | 57.7402% |
| Dummy | 80.4736% | 5.9454% | 71.7667% |
| SGD — weighted | 14.6315% | 5.2606% | 24.1784% |

Weighted Random Forest was the strongest baseline. Any comparison with
LightGBM must state training rows: baselines saw 100,000 rows, LightGBM
below saw all 1,976,604.

**ResMLP experiment** (`src/models/deepshield/`). The deep-learning model
is a Residual MLP (65→256 projection, two residual blocks
`y = ReLU(F(x)+x)`, 256→128 head → 15 logits; 317,455 parameters), trained
with weighted cross-entropy (cap-20), AdamW, ReduceLROnPlateau on
validation macro-F1, and early stopping. Unlike the 100,000-row baselines
it was trained on the full preprocessed training split
(**1,976,604 rows**) and validated on the full validation split
(**423,560 rows**); the test split is not loaded. Its only recorded full
run stopped at epoch 28 with best validation macro-F1 **34.17%**
(epoch 20) — far below the Random Forest baseline despite training loss
decreasing normally.
The subsequent diagnostic
(`docs/development_logs/DeepShield_Development_Report_2026-12-10.md`)
isolated a severe PortScan failure: of 23,682 actual PortScan validation
flows, 16 were recalled (0.068%) and 98.93% were predicted BENIGN, with
the same behaviour on training data — ruling out ordinary overfitting or
split shift as the primary explanation. A shallow depth-8 decision tree,
trained balanced on BENIGN vs PortScan alone, separates the same classes
at F1 ≈99.75% on validation, and several single features have
PortScan-vs-BENIGN separation — reported as `max(AUC, 1 − AUC)` so either
direction of association scores highly — above 0.87, so the signal exists
in the representation;
the failure lies in the ResMLP's learning dynamics. No fix was applied
and the ResMLP was not carried forward (§12).

**LightGBM experiments** (`src/models/lightgbm/`; native `lgb.train`,
not the sklearn wrapper). Multiclass GBDT: learning rate 0.05,
`num_leaves` 31, `min_data_in_leaf` 100, `max_bin` 127, feature/bagging
fractions 0.8, λ2 = 1, seed 42 with `deterministic=true`, at most 500
rounds. Early stopping is **block-wise on validation macro-F1**: train 25
rounds, evaluate the full validation set, snapshot the booster whenever
a block is strictly best; patience is 100 rounds (4 blocks) and resets
only on improvement ≥ 0.001. (Two recorded consequences: best-iteration
resolution is one block, ±24 rounds; and block training, which re-seeds
per block, is a valid reproducible procedure but not numerically
equivalent to one uninterrupted 500-round run.) Three experiments were
completed on the full training split, differing only in weighting
(§6/§8). An initial unweighted run interrupted at round 200 is preserved
as-is and is **not** one of the three completed experiments; Experiment 1
was completed by a fresh run, `lightgbm_unweighted_run2`.

## 8. Model Selection

Selection among the three LightGBM experiments used **validation data
alone**; the test split played no part (§9). All three runs share the
split, features, hyperparameters, and per-class validation supports, and
each saved metrics file records `test_data_used: false`
(`docs/LIGHTGBM_MODEL_SELECTION.md`, §B):

| Validation metric | Exp 1 unweighted (`lightgbm_unweighted_run2`) | Exp 2 cap-20 (`lightgbm_weighted_run1`) | Exp 3 cap-5 (`lightgbm_weighted_cap5_run1`) |
|---|---:|---:|---:|
| Best iteration | 200 | 175 | 150 |
| Accuracy | 0.999141 | 0.999034 | 0.999053 |
| Macro-F1 | 0.848530 | 0.874106 | 0.891260 |
| Robust 12-class macro-F1 | **0.910663** | 0.909299 | 0.908520 |
| Weighted-F1 | 0.999119 | 0.999052 | 0.999063 |
| Log loss | **0.002812** | 0.003275 | 0.003022 |
| Attacks → BENIGN (missed) | 98 | 22 | 32 |
| BENIGN → attacks (false alarms) | 132 | 248 | 236 |
| Total errors | **364** | 409 | 401 |

**Robust 12-class macro-F1** averages per-class F1 over the 12 classes
with meaningful validation support, excluding Heartbleed (n=2),
Sql Injection (n=3), and Infiltration (n=6), whose F1 values swing wildly
with a single record. It matters because Exp 3's headline macro-F1 lead
is concentrated in exactly such a class: Sql Injection moves
0.000 → 0.400 → 0.667 across the three runs on 3 samples, contributing
+4.44 points of Exp 3's +4.27-point macro-F1 advantage over Exp 1.

**Equal-cost rationale.** Counting a missed attack and a false alarm
equally, Exp 1 has the lowest combined burden (98 + 132 = **230**, vs 270
and 268), the fewest total errors, the best accuracy/weighted-F1/log-loss,
the best robust-12 macro-F1, and the best Bot precision/F1 (0.892/0.836
vs ≈0.69 precision when weighted). Weighting buys fewer missed attacks
(98 → 22/32) at the price of roughly double the false alarms and more
total errors.

**Caveat (preserved verbatim in intent).** This selection is not claimed
universally optimal: if a missed attack is judged substantially costlier
than a false alarm — the breakeven against Exp 1's joint burden is
≈1.6:1 — the selection would need explicit reconsideration, recorded as
a new decision before any test evaluation. The XSS ↔ Web Attack-Brute
Force confusion (≈104 cross-errors in every experiment) was not resolved
by weighting in any run.

**Frozen selected model: Experiment 1, `lightgbm_unweighted_run2`**
(best round 200; checkpoint SHA-256
`c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140`).
Its checkpoint and configuration are frozen: not retrained, overwritten,
or modified; Experiments 2–3 remain historical comparisons
(`LIGHTGBM_MODEL_SELECTION.md`, §D).

## 9. Final Evaluation

The frozen model was evaluated **once** on the test split by a guarded,
approval-gated evaluator (`src/evaluation/final_lightgbm_test_evaluation.py`,
flag `--execute-final-test-evaluation`). Guarded means: the CLI refuses
without the flag; preflight verifies checkpoint/config SHA-256, metadata
contract, best iteration (200) and tree count (3,000) before any test row
is read; a persistent state machine (`STARTED → COMPLETED`, atomic JSON
with directory fsync and a lock file) claims the output directory
write-once — an existing state blocks any rerun; rows are streamed in
50,000-row chunks with shape/finiteness checks, and reports are written
atomically and read back for verification before the `COMPLETED`
transition. `evaluation_state.json` is the authoritative completion
record; `evaluation_summary.json` deliberately retains its
pre-transition value and must not be read as the final status.

- **Execution date:** 2026-12-12 (addendum recorded 2026-12-20)
- **Evaluation status:** `COMPLETED`
- **Rows evaluated:** 423,559 · **Errors:** 338

| Final test metric | Value |
|---|---:|
| Accuracy | 99.9202% |
| Macro-F1 | 89.6623% |
| Robust macro-F1 (support ≥ 10) | 92.1705% |
| Log loss | 0.002540 |

**Baseline-usage distinction (important).** The test split was **not**
globally untouched. On **2026-12-08**, seven earlier baseline models
(Dummy, Random Forest ×2, SGD ×2, MLP ×2) were evaluated once on the
test split (`src/evaluation/final_test_evaluation.py`;
`reports/final_evaluation/final_test_report.md` — e.g. weighted Random
Forest test macro-F1 81.2878%, *not* its 81.8278% validation figure).
That earlier use is exactly why the LightGBM selection in §8 was made on
validation evidence alone, and why the 2026-12-12 evaluation above is
described precisely as the *one-time final evaluation of the frozen
LightGBM candidate*: its results post-date selection and did not
influence the choice of model, checkpoint, or configuration. Neither
this document nor the project claims the test split was never seen.

## 10. Evaluation Metrics

All metrics use the fixed label set 0–14 with `zero_division=0`, so a
never-predicted class reports 0.0 rather than disappearing
(`src/models/lightgbm/metrics.py`); confusion-matrix totals and per-class
support sums are checked against the sample count.

- **Accuracy** — fraction of all records classified correctly. Reported
  for completeness, but dominated by BENIGN (≈80.5%): the Dummy baseline
  scores 80.47% while detecting no attack at all.
- **Macro-F1** — unweighted mean of the 15 per-class F1 scores; treats
  Heartbleed and BENIGN as equally important, and is therefore sensitive
  to the tiny-support classes (§8).
- **Robust macro-F1** — macro-F1 restricted to classes with support ≥ 10
  (12 classes here); the least distorted single summary for model
  comparison, always reported alongside the full per-class table.
- **Log loss** (`multi_logloss`) — mean negative log-probability of the
  true class; penalises confident errors and measures probability
  quality, complementing the hard-classification metrics. It is the
  training objective's metric but *not* the early-stopping criterion
  (macro-F1 is).
- **Per-class precision / recall / F1 and support** — for each class:
  precision = TP/(TP+FP), recall = TP/(TP+FN), F1 their harmonic mean,
  support = true count. These expose *which* attacks are missed (§12).
- **False alarms and missed attacks** — derived from the confusion
  matrix: attacks predicted as BENIGN (false negatives for detection)
  and BENIGN predicted as any attack (false positives). Attack-to-attack
  confusions (e.g. XSS ↔ Web Brute Force) count in neither, which is why
  §8 reports them separately from total errors.

## 11. Reproducibility and Artifact Integrity

- **Seeds:** 42 for the split, preprocessing (deterministic given the
  split), ResMLP, and LightGBM (all LightGBM RNG streams plus
  `deterministic=true`); baseline sampling is seeded and stratified.
- **Hashes:** frozen checkpoint SHA-256
  `c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140`;
  configuration SHA-256
  `9a1c6ddfedc0340aae80ea6f682b8c6f134a65f76e176d8834c1fdfc6ba15d99`;
  split-assignment SHA-256 (§4); selection-record hashes for all three
  LightGBM experiments (`LIGHTGBM_MODEL_SELECTION.md`, §E);
  `HISTORICAL_PRESERVATION_MANIFEST.csv` anchors pre-LightGBM artifacts.
  Historical report files are preserved byte-for-byte rather than
  backfilled, and their known quirks (e.g. the retained
  `REPORTS_VERIFIED_PENDING_COMPLETION` value, §9) are documented instead
  of edited.
- **Write-once outputs (LightGBM pipelines only):** LightGBM training
  and the LightGBM final evaluator refuse existing output directories
  *before* loading data; LightGBM per-block training history is flushed
  after every block, so an interrupted run retains exactly its finished
  blocks (as the preserved Exp-1 stub shows). The baseline and ResMLP
  scripts do not implement this refusal (§7).
- **Dependency lock (Phase 4, adopted 2026-12-26):** the split lock
  (`requirements/torch-cpu.txt` for CPU-only PyTorch, then the 32-pin
  PyPI lock `requirements.lock.txt`) reproduces the 33-package
  runtime/dev environment on CPython 3.14.10 / Linux x86_64; proven in
  a clean environment (Phase 3B: `pip check` clean, 249 synthetic
  tests passed, MATRIX smoke checks passed). This establishes
  *software-environment* reproducibility only — dataset provisioning
  (§3), checkpoint availability, and the manual staged-execution
  limitations above remain unchanged.
- **Evaluation state machine:** `STARTED → INTERRUPTED | COMPLETED`
  only, persisted atomically with fsync; `COMPLETED` is terminal.
- **Synthetic testing safeguards:** seven synthetic test suites in
  `tests/` (`test_lightgbm_synthetic.py`,
  `test_lightgbm_final_evaluation.py`, and five visualizer suites)
  exercise configuration validation, chunked loading, `test.csv`
  refusal, class-weight provenance, metric correctness (including a
  never-predicted class), early-stopping semantics, write-once
  protection, and the final-evaluation state machine — entirely on
  temporary synthetic data; they never access the real test split or the
  frozen checkpoint. (Tests were not run as part of writing this
  document.)

## 12. Current Research Findings

*Verified results* (saved artifacts): the frozen LightGBM model attains
validation accuracy 99.9141% / macro-F1 84.8530% (robust-12: 91.0663%)
and final-test accuracy **99.9202%**, macro-F1 **89.6623%** (robust:
**92.1705%**), log-loss 0.002540, with 338 errors in 423,559 rows.
Performance is strong and consistent across validation and test for the
majority classes. *Interpretation:* the pipeline's leakage controls mean
these figures estimate performance on unseen flows from the same
distribution — not on live network traffic, which the project does not
claim to have evaluated.

**Weak attack classes** (final test, saved `final_metrics.json`):

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Web Attack - XSS | 98 | 0.485 | 0.490 | 0.487 |
| Web Attack - Sql Injection | 3 | 1.000 | 0.333 | 0.500 |
| Web Attack - Brute Force | 226 | 0.770 | 0.770 | 0.770 |
| Bot | 295 | 0.863 | 0.793 | 0.827 |
| Infiltration | 5 | 1.000 | 0.800 | 0.889 |

The same weak-class set appears on validation (XSS F1 0.360; Sql
Injection 0.000 on n=3), although the ordering of individual classes
within the set differs between splits, so the weakness is a property of
the classes, not of one split.
The largest single confusion is **XSS ↔ Web Attack-Brute Force**
(≈104 validation cross-errors; 50 + 49 on final test): the two web
attacks are systematically confused with each other in all three
LightGBM experiments, weighted or not. The largest missed-attack pattern
is Bot → BENIGN (63 validation / 61 test).

**Rare-class limitations.** Heartbleed (11 records: 7/2/2), Sql
Injection (21: 15/3/3), and Infiltration (36: 25/6/5) cannot support
reliable per-class claims: with support 3, a single record changes
recall in steps of 1/3, so Sql Injection's F1 can swing by roughly a
third from one record. The project therefore reports robust macro-F1
alongside, and avoids claiming generalisation for these classes.

**Limitations of the setup.** Results rest on one dataset (2017 lab
traffic), one split, and one seed; baselines were trained on 100k rows
vs LightGBM's full split, so cross-family comparisons are indicative
rather than controlled; the ResMLP's PortScan failure remains diagnosed
but unexplained/unfixed; within preprocessing, `Init_Win_bytes_*`
sentinels are kept as raw values without an indicator, extreme source
outliers are handled only by robust scaling, and `Destination Port` is
used as a scaled numeric feature; and everything is evaluated offline on
stored CSVs — there is no live-capture, calibration, explainability, or
deployment evaluation in the current work. These are recorded here as
boundaries of the findings above, not as defects concealed by them.

**Project documentation referenced:** `docs/LIGHTGBM_MODEL.md` (pipeline
and configuration), `docs/LIGHTGBM_MODEL_SELECTION.md` (selection record
and hashes), `docs/DEEPSHIELD_CURRENT_STATUS.md` (2026-12-09 ResMLP-era
snapshot), `docs/development_logs/DeepShield_Development_Report_2026-12-10.md`
(PortScan diagnostic), `reports/final_dataset_audit.md`,
`reports/splits/split_report.md`, `reports/dataset_research.md`,
`reports/class_imbalance_strategy.md`,
`reports/baseline_results/baseline_comparison.md`,
`reports/final_evaluation/final_test_report.md`, and the saved LightGBM
validation/final report directories under `reports/lightgbm_results/`
and `reports/final_evaluation/lightgbm_unweighted_run2/`.
