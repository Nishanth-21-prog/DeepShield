# DeepShield — LightGBM Model Selection Record

**Status:** Experiment 1 is the validation-selected LightGBM model candidate
and is **frozen**. Its final untouched-test evaluation is **COMPLETED**
(once; see §F). Experiments 2 and 3 are retained as historical comparison
experiments.

This record was prepared from the saved validation artifacts only. Model
selection was based on validation data alone: the test dataset was not
accessed for model selection. Subsequently, the selected model underwent
its final one-time untouched-test evaluation, executed on 2026-12-12 under
separate explicit approval. Evaluation state: **COMPLETED** — 423,559 test
rows evaluated, 338 errors (addendum recorded 2026-12-20; see §F).

Related documentation: `docs/LIGHTGBM_MODEL.md` (pipeline, configuration and
experiment-running instructions).

## A. Decision

- **Selected candidate (frozen):** Experiment 1, `lightgbm_unweighted_run2`
  (unweighted LightGBM, best validation round 200).
- **Historical comparison only:** Experiment 2, `lightgbm_weighted_run1`
  (cap-20 square-root inverse-frequency class weights, best round 175).
- **Historical comparison only:** Experiment 3,
  `lightgbm_weighted_cap5_run1` (cap-5 weights, best round 150).

At the time of selection, a validation-selected candidate was not a
test-evaluated model, so no claim of final test performance was made in
§§A–C of this record. The one-time final test evaluation was completed
subsequently (see §F).

## B. Experiment comparison (validation only)

All three experiments used the same training/validation split
(1,976,604 training rows, 423,560 validation rows), the same 65 features and
15 classes, identical LightGBM hyperparameters, and identical per-class
validation supports. None accessed test data (`test_data_used: false` in each
saved metrics file).

| Metric | Exp 1 `lightgbm_unweighted_run2` | Exp 2 `lightgbm_weighted_run1` | Exp 3 `lightgbm_weighted_cap5_run1` |
|---|---:|---:|---:|
| Weighting strategy | none | capped sqrt inverse-frequency, raw cap 20 | capped sqrt inverse-frequency, raw cap 5 |
| Best validation iteration | 200 | 175 | 150 |
| Validation accuracy | 0.9991406176 | 0.9990343753 | 0.9990532628 |
| Validation macro precision | 0.8674833466 | 0.8870865883 | 0.8993806199 |
| Validation macro recall | 0.8356069472 | 0.8723648172 | 0.8923682138 |
| Validation macro-F1 | 0.8485303198 | 0.8741060665 | 0.8912603607 |
| Validation weighted-F1 | 0.9991187352 | 0.9990515394 | 0.9990630303 |
| Validation log loss | 0.0028123954 | 0.0032749438 | 0.0030215876 |
| Robust 12-class macro-F1 * | 0.9106628997 | 0.9092992498 | 0.9085198953 |
| Attacks misclassified as BENIGN | 98 | 22 | 32 |
| BENIGN misclassified as attacks | 132 | 248 | 236 |
| Total classification errors | 364 | 409 | 401 |
| Training duration | 1,304.48 s | 1,676.08 s | 1,465.35 s |
| Test-data usage | none | none | none |

\* Robust 12-class macro-F1 excludes the three classes with fewer than 10
validation samples (Heartbleed n=2, Sql Injection n=3, Infiltration n=6),
whose per-class scores are statistically unstable. Attack/BENIGN error
counts are derived from the saved confusion matrices.

## C. Selection rationale

Experiment 1 was selected under an equal-cost validation comparison that
counts attack false negatives (attacks classified as BENIGN) and BENIGN
false positives (benign traffic classified as attacks) together:

- **Lowest combined burden:** attacks→BENIGN plus BENIGN→attacks =
  230 (Exp 1) vs 270 (Exp 2) vs 268 (Exp 3).
- **Best robust 12-class macro-F1** (0.9107), the metric least distorted by
  classes with 2–6 validation samples.
- **Best accuracy and weighted-F1** (marginally), and the fewest total
  classification errors (364).
- **Best Bot precision and F1** (precision 0.8923, F1 0.8360), versus
  precision ≈0.69 in both weighted runs.
- **Best validation log loss** (0.002812 vs 0.003275 / 0.003022).

Experiments 2 and 3 do reduce attacks→BENIGN errors (98 → 22 / 32), but at
the cost of substantially more BENIGN false alarms (132 → 248 / 236) and
worse total errors. Experiment 3's headline macro-F1 advantage is strongly
influenced by Sql Injection, whose validation support is only 3 samples
(F1 0.000 → 0.400 → 0.667 across the three runs contributes +4.44 pp of
Exp 3's +4.27 pp macro-F1 advantage over Exp 1). The XSS ↔ Web Attack -
Brute Force confusion (≈104 cross-errors in every experiment) remains a
limitation of all three models and was not resolved by class weighting.

This selection is **not** claimed to be universally optimal for every
operational cost ratio. It uses the current equal-cost validation
comparison. If the operational cost of a missed attack is judged
substantially higher than that of a false alarm (breakeven ≈1.6:1 against
Experiment 1's joint burden), the selection would need explicit
reconsideration, recorded as a new decision before any test evaluation.

## D. Freeze policy

1. Experiment 1's existing checkpoint (`checkpoints/best_model.txt`, best
   round 200) and configuration are frozen as the selected candidate.
2. Do not retrain, overwrite, replace, or modify the Experiment 1 checkpoint
   or any of its experiment outputs.
3. Experiments 2 and 3 remain preserved as historical results.
4. Do not delete, rename, or relocate any experiment artifacts.
5. Do not perform further class-weight experiments or tuning as part of
   this selection.
6. Preserve the existing untouched test set.
7. Final test evaluation of the frozen candidate required separate explicit
   approval, was to be performed once on the frozen checkpoint/config, and
   must not be used to revisit checkpoint or configuration selection. This
   requirement was satisfied by the evaluation executed on 2026-12-12
   (addendum recorded 2026-12-20); evaluation state is **COMPLETED** (see §F).

## E. Artifact references and hashes

Experiment outputs live under
`data/processed/deepshield_work/model_outputs/lightgbm/<experiment>/`
(`checkpoints/`, `configs/training_config.json`, `metrics/`, `reports/`),
with copies of the five metric files under
`reports/lightgbm_results/<experiment>/` (verified byte-identical).

Selected candidate — Experiment 1 (`lightgbm_unweighted_run2`):

| Artifact | SHA-256 |
|---|---|
| `checkpoints/best_model.txt` | `c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140` |
| `checkpoints/final_model.txt` | `8d592776fa3e035a4ec88bd90fbb4acb4ccf8a17ccded1cf87b92258dbf11571` |
| `configs/training_config.json` | `9a1c6ddfedc0340aae80ea6f682b8c6f134a65f76e176d8834c1fdfc6ba15d99` |
| `metrics/best_validation_metrics.json` | `e885106c5aa99db4202dab7408e03260c577faba3380eaf87aa7029851d81adc` |
| `metrics/best_per_class_metrics.csv` | `5d5f490e9e716103803c27b296d8b9caf99eb50bdc7fae5edeeb3f884746783d` |
| `metrics/best_confusion_matrix.csv` | `2af5a377fd714e0380bfe7a93a60ff2203e5b2eef0a9bc5389832c3a7618cace` |
| `reports/training_report.md` | `078389f75793e0c73fabaa2c566c0439716df316b7cf16e9c8f1e2d0a54b4c5c` |

Historical experiments (best checkpoints/configs, for integrity reference):

| Experiment | `checkpoints/best_model.txt` SHA-256 | `configs/training_config.json` SHA-256 |
|---|---|---|
| `lightgbm_weighted_run1` | `4d006227544f4634fd3f00912b14ca01d6147db998feea6467a64c7cc67220f3` | `390200e2a9f562273dec1543f8f249f88673e25c6b688efbc353a90093513696` |
| `lightgbm_weighted_cap5_run1` | `306d8a68026f195e9934f690eac5c3f6c7a2a82d932b7fb0dbcc834bb7f937e7` | `05fbc56d2253c237adf5f3717c6674a60391725b98a0973dccf4efe94651433d` |

Notes: `HISTORICAL_PRESERVATION_MANIFEST.csv` (SHA-256
`3a5bc9aad45a523e40afea47ab916821a6fa05b15895a3472b63a787aaecd230`) covers the
cap-20 class-weight artifacts and historical datasets/preprocessing; it does
not list LightGBM experiment outputs or cap-5 weights, which is why this
record carries its own hashes. The interrupted initial run directory
`model_outputs/lightgbm/lightgbm_unweighted/` is a separate preserved stub,
not one of the three completed experiments above.

## F. Addendum (recorded 2026-12-20): final test evaluation completed

Subsequent to the validation-based selection recorded above, the
frozen selected candidate (`lightgbm_unweighted_run2`) underwent its
one-time final untouched-test evaluation — executed on 2026-12-12, as
recorded in the evaluation artifacts — under separate explicit approval
(guarded evaluator:
`src/evaluation/final_lightgbm_test_evaluation.py`). Evaluation
state is **COMPLETED** (`reports/final_evaluation/lightgbm_unweighted_run2/evaluation_state.json`,
the authoritative completion record): **423,559 test rows evaluated,
338 errors**. The summary file retains its pre-transition
`REPORTS_VERIFIED_PENDING_COMPLETION` value by design and must not be
read as the final status; historical report files are not rewritten.

This addendum supersedes only the pre-evaluation status statements
above (e.g. §D point 7 and the introduction). The model-selection
rationale in §A–§C is preserved unchanged: selection was made on
validation evidence alone, **before** final test evaluation, and the
final test results did not influence the choice of
`lightgbm_unweighted_run2` or the historical status of Experiments 2
and 3. The frozen checkpoint and configuration remain unchanged.
