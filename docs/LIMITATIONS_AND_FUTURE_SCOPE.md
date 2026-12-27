# DeepShield — Limitations and Future Scope

## 1. Introduction

Documenting limitations is part of evaluating a research result honestly.
DeepShield's headline metrics (validation accuracy 99.9141%, final-test
accuracy 99.9202%) describe performance on one stored dataset under one
documented evaluation protocol (subject to the historical test-split
caveat in §6); they do not, by themselves, establish that the system
would perform equally on contemporary production traffic, that its
confidence scores can be trusted as probabilities, or that it could be
operated safely as a live service. This document records what the current
implementation does not do, what the saved reports actually evidence, and
which improvements are merely proposed. Confirmed limitations (measured
or directly inspectable in code) are distinguished from proposed future
work throughout; no figure here is a new measurement.

## 2. Dataset limitations

DeepShield is trained and evaluated exclusively on **CIC-IDS2017**, a
single historical dataset recorded over **3–7 July 2017**
(`reports/dataset_research.md`). There is no external dataset, no
second-network, and no contemporary production-traffic evaluation in the
repository. Generalisation beyond the 2017 capture distribution —
different networks, encrypted-traffic mixes, newer attack tooling — is
therefore **unevaluated**, and this document makes no quantified claim
about degradation under such conditions.

Dataset artifacts inherited from the source data are handled, not
repaired: **2,440,928 negative observations across 13 features** are
retained in the audited conflict-free artifact (in working copies, 11
features' negatives become missing values; the `Init_Win_*` −1 values
remain as raw sentinel-like values with no indicator feature), extreme
outliers (e.g. `Flow Bytes/s` up to ≈2.07×10⁹) are met only with robust
median/IQR scaling, and `Destination Port` is used as a scaled numeric
feature. Exact same-label duplicates (94,781 groups) are likewise
retained to preserve natural traffic multiplicity; their leakage risk is
controlled at split level by group-aware splitting (METHODOLOGY §4),
which prevents identical vectors crossing splits but does not remove
duplication from the training distribution itself.

## 3. Class imbalance and rare classes

BENIGN is ≈80.5% of the conflict-free data. The rarest classes have
train/validation/test supports of:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Heartbleed | 7 | 2 | 2 |
| Web Attack - Sql Injection | 15 | 3 | 3 |
| Infiltration | 25 | 6 | 5 |

With support 2–6 in an evaluation split, per-class precision/recall/F1
move in steps of 1/2 to 1/3 per record: Sql Injection's F1 legitimately
reads 0.000 on validation and 0.500 on final test without any model
change in kind, and Heartbleed's F1 of 1.000 on n=2 evidences almost
nothing. This instability is why the project reports robust-12 macro-F1
alongside headline macro-F1 (selection record): robust macro-F1 averages
per-class F1 over the classes with support at least 10 **in the evaluated
split**, excluding exactly Heartbleed (2 validation / 2 test),
Sql Injection (3/3), and Infiltration (6/5) — the same three classes in
both splits, which is why the validation robust-12 value and the final
support-≥10 value are comparable. It is also why no reliable per-class
generalisation claim is made for the excluded classes.

Class weighting (capped square-root inverse-frequency, cap-20/cap-5,
computed from training labels only) rebalances the *loss*, but weighting
cannot create information that 7 training examples do not contain: it
changes the cost of errors on rare classes, not their evidence base.
SMOTE/oversampling were deliberately not used, since duplicating a
handful of unique flows would manufacture support without new signal.
The only remedy for this limitation is more data (§13).

## 4. Weak-class performance

Verified per-class results for the frozen model
(`reports/lightgbm_results/lightgbm_unweighted_run2/`,
`reports/final_evaluation/lightgbm_unweighted_run2/`):

| Class | Validation P / R / F1 (support) | Final P / R / F1 (support) |
|---|---|---|
| Web Attack - XSS | 0.419 / 0.316 / **0.360** (98) | 0.485 / 0.490 / **0.487** (98) |
| Web Attack - Sql Injection | 0.000 / 0.000 / **0.000** (3) | 1.000 / 0.333 / **0.500** (3) |
| Web Attack - Brute Force | 0.728 / 0.792 / **0.758** (226) | 0.770 / 0.770 / **0.770** (226) |
| Bot | 0.892 / 0.786 / **0.836** (295) | 0.863 / 0.793 / **0.827** (295) |

XSS is the weakest adequately-supported class on both splits; the same
weak set recurs on validation and final test, though the ordering within
the set differs, indicating a property of the classes rather than of one
split. The dominant systematic error is the **XSS ↔ Web Attack-Brute
Force** confusion (≈104 validation cross-errors — 64 + 40 — and 50 + 49
on final test), present in all three LightGBM experiments weighted or
not (102–104 cross-errors each): class weighting does not resolve it,
and no targeted remedy was attempted.

Separately, the (unselected) ResMLP experiment exhibited an unresolved
**PortScan collapse**: 16 of 23,682 PortScan validation flows recalled
(0.068%), with near-identical behaviour on training data, while a
shallow decision tree separates BENIGN/PortScan at F1 ≈0.9975 and
several features show separation `max(AUC, 1−AUC)` above 0.87
(`docs/development_logs/DeepShield_Development_Report_2026-12-10.md`).
The failure is diagnosed as a learning-dynamics problem, not a data
absence, but its root cause was never established and no fix applied.

## 5. False positives and missed attacks

Directional error counts for the frozen model, derived from the saved
confusion matrices:

| Error category | Validation | Final |
|---|---:|---:|
| Attacks → BENIGN (missed attacks) | 98 | 95 |
| BENIGN → attacks (false alarms) | 132 | 118 |

The largest missed-attack pattern is **Bot → BENIGN** (63 validation,
61 final). Note carefully: **338 is the total number of final-test
multiclass errors**, not the sum of the two rows above (95 + 118 = 213);
the remaining 125 final errors are attack-to-attack confusions such as
XSS ↔ Web Brute Force.

These counts encode a policy choice. The frozen model was selected
under an **equal-cost** comparison (missed attack = false alarm):
combined burden 230 on validation vs 270 (cap-20) and 268 (cap-5), whose
weighting cuts missed attacks to 22/32 but roughly doubles false alarms
(248/236) and total errors (409/401 vs 364). The selection record
preserves the caveat that at a missed-attack:false-alarm cost ratio
above ≈**1.6:1** breakeven, the choice would merit recorded
reconsideration. Neither weighting scheme is “wrong” in absolute terms;
the limitation is that the project's operational cost ratio is an
assumption, not a measured quantity.

## 6. Evaluation protocol limitations

- **Baseline test-split usage (2026-12-08):** seven baseline models were
  evaluated once on the test split before the LightGBM pipeline existed
  (`reports/final_evaluation/final_test_report.md`).
- **Validation-only LightGBM selection:** the three LightGBM experiments
  never accessed test data for selection (`test_data_used: false` in each
  saved metrics file).
- **Guarded final evaluation (2026-12-12):** the frozen candidate was
  then evaluated once; state `COMPLETED`, 423,559 rows, 338 errors.
  Mandatory caveat: *Baseline models used the test split on 2026-12-08;
  subsequent LightGBM model selection was validation-only.* The final
  test set must therefore **never be described as wholly untouched**.
- **Single split, single seed:** all results rest on one 70/15/15 split
  with seed 42. There is no cross-validation and no variance estimate,
  so small metric differences (e.g. accuracy differing in the third
  decimal between experiments) carry unknown sampling uncertainty.
- **Unequal training sizes:** baselines trained on 100,000 rows
  (Dummy excepted) vs LightGBM/ResMLP on the full 1,976,604 — cross-family
  comparisons are indicative, not controlled.
- **No reuse as a fresh holdout:** the guarded evaluator's write-once
  state machine blocks reruns by design. Future tuning or comparison
  must not treat these final-test results as an independent holdout for
  new selection decisions; that would require a new protocol and,
  ideally, new data.

## 7. Frozen-model limitations

The selected artefact rests on exactly **one frozen model and
configuration** (`lightgbm_unweighted_run2`, best iteration 200). Its
training used block-wise early stopping — evaluate every 25 rounds,
snapshot the best block — so best-iteration resolution is one block
(±24 rounds) and the procedure is not numerically equivalent to a
single uninterrupted 500-round run; the optimum inside a block is
unreachable by construction. Performance under distribution change,
different cost policies, or threshold-based operation has not been
assessed. None of this implies the selected model is inferior to the
weighted alternatives — on the recorded equal-cost validation criteria
it was the strongest of the three — only that its behaviour outside
those criteria is unmeasured.

## 8. Confidence and explainability

The visualizer's `FrozenModelPredictor` reports the predicted-class
probability as “confidence” and states explicitly that it is **not a
calibrated probability** (`src/visualizer/inference.py`). Calibration
has simply **not been quantitatively assessed** (no reliability curve
or calibration error is reported anywhere); this document does not
claim the model is miscalibrated, only that its probabilities are
unvalidated as frequencies — log loss (0.002540 final) measures
probability quality in aggregate but is not a calibration audit.
There is **no SHAP or feature-contribution analysis**, no per-flow
explanation, and no false-positive investigation workflow: an analyst
can see *that* Bot flows are missed, not *why* in feature terms.
Finally, no adversarial-robustness evaluation (evasion, feature
manipulation) exists in the repository (searched source: no
implementation), so robustness claims under adaptive attack cannot be
made.

## 9. Offline processing limitations

The entire pipeline operates on **stored CSV files**: raw captures are
read from disk, transformed, split, and evaluated offline on one
workstation. There is no live packet capture, no streaming flow
exporter, and no test that a live CICFlowMeter-equivalent pipeline
would produce feature vectors identical in distribution (or exact
values) to the stored ones. Feature parity between a future live
extractor and the frozen 65-feature contract is a **prerequisite to
validate before any deployment**, not an already-measured defect of
the current offline results.

## 10. MATRIX visualizer limitations

The MATRIX visualizer (`src/visualizer/`) is an integrity-verified
**offline terminal replay**, not live traffic monitoring:

- **Validation-only:** the resolved data path must be exactly the
  permitted `val.csv`; `test.csv`, symlinks, and renames are refused.
- **One pinned checkpoint:** no model or dataset override exists (CLI
  offers only `--version`/`--no-rain`); hashes are hard-pinned in
  `src/visualizer/config.py`.
- **Whole-validation replay:** each session reprocesses validation
  chunks from the start to rebuild aggregates.
- **Aggregate-only views:** class metrics, attack-miss and
  false-alarm summaries, and the confusion matrix — no per-flow
  inspection or drill-down workflow.
- **No persistence:** counters and summaries are in-memory; there is
  no logging, export, or history across sessions.
- **No live monitoring:** it cannot observe, alert on, or react to
  network traffic as it occurs.

## 11. Reproducibility and engineering limitations

- **No end-to-end orchestrator:** `run_pipeline.py` orchestrates only
  the safe provisioning stage (below); there is no Makefile,
  `pyproject.toml`, or full-pipeline runner, stages beyond
  provisioning are executed manually in the documented order, and
  `fit_preprocessing.py` assumes launch from the repository root
  (relative base path).
- **Provisioning limited to the safe subset:**
  `provision_working_copies.py` copies the approved train/validation
  splits and the three split-report files into
  `data/processed/deepshield_work/`, orchestrated dry-run-first by
  `run_pipeline.py`. It deliberately excludes the protected artifacts
  (test split, row-level split assignments, complete conflict-free
  dataset) and does not create
  `deepshield_work/source_conflict_free_dataset.csv` (required by
  `normalize_attack_labels.py`); downstream stages requiring those
  inputs remain blocked/manual. See `docs/METHODOLOGY.md` §5
  ("Staged execution and working copies") for the workflow, its
  safety assumptions and manual recovery procedure, and its
  limitations — this is not full end-to-end preprocessing
  reproducibility.
- **Git-ignored artifacts:** datasets, preprocessed splits, class
  weights, and all LightGBM/ResMLP experiment outputs live in ignored
  `data/processed/`; a fresh clone has the code and committed reports
  but cannot rerun training, final evaluation, or the visualizer, and
  no download script exists.
- **Dependency lock (adopted; full pipeline provisioning still open):**
  `requirements.lock.txt` (32 exact PyPI pins) plus the separate
  CPU-index install in `requirements/torch-cpu.txt` reproduce the
  33-package runtime/dev closure on CPython 3.14.10 / Linux x86_64,
  proven in a clean environment in Phase 3B (2026-12-26; 249 synthetic
  tests passed). The PyTorch `+cpu` source is now documented there.
  Still outstanding: notebook dependencies are not covered by this
  lock, `pip` itself is unpinned, and provisioning for the downstream
  protected preprocessing stages remains open (above) — environment
  reproducibility does not imply pipeline reproducibility.
- **No CI or packaging:** the seven synthetic suites exist but nothing
  runs them automatically; there is no package metadata or release
  process.
- **Per-pipeline safeguards:** write-once outputs, test-refusal, and
  SHA/state-machine protections exist only in the LightGBM
  training/final-evaluation path; baselines and ResMLP overwrite fixed
  locations. Safeguards are conventions in code, not platform
  guarantees.

## 12. Security and deployment limitations

DeepShield has no deployment security surface to audit because there is
no deployed service: **no API, authentication, authorization, rate
limiting, or audit logging**, and `backend/`/`frontend/` are empty
directories. There is **no model registry or deployment
infrastructure** (no container, service, or orchestration files), the
system runs only as a local user process on one workstation, and **no
serving latency or throughput has been measured**, so no operational
capacity claim can be extrapolated. Checkpoint/config **SHA-256
pinning provides local integrity checks** — it detects accidental or
malicious modification of files relative to recorded hashes — but it
is **not cryptographic authenticity**: there is no signature, key
management, or protection against an attacker who can also replace the
recorded hashes or the verifying code. Any future deployment must add
an explicit trust model rather than inheriting one from these checks.

## 13. Future scope

All items below are **proposed future work**. None is implemented, and
none should be read as present functionality.

| Proposed improvement | Why it matters | Prerequisite / caution |
|---|---|---|
| Real-time capture and feature parity | Moves evaluation from stored CSVs to actual traffic; prerequisite for any operational claim | Validate live extractor output against the 65-feature contract first; new protocol, not reuse of the consumed test evaluation |
| Inference API and web interface | Makes the frozen model usable by other systems/operators with access control and audit trails | `backend/`/`frontend/` are empty; API contracts, auth, and rate limiting must be designed |
| Model registry, packaging and CI | Reproducible, versioned, integrity-checked releases; automatic regression testing of safeguards | Dependency lockfile and documented torch `+cpu` source completed (Phase 3B/4, 2026-12-26); `pyproject.toml` packaging and CI remain future work |
| Probability calibration | Turns predicted-class probabilities into decision-grade confidences for thresholds and triage | Fit/validate calibration on validation data only — never on the final test split |
| SHAP/explainability and false-positive investigation | Explains XSS/WebBF confusion and Bot misses; enables analyst triage instead of aggregate counts | Add per-flow attribution tooling; aggregate visualizer views are insufficient |
| Drift monitoring and alerting | Detects distribution shift and silent performance decay in operation | Requires live input streams and labelled feedback loops that do not exist yet |
| Rare-class data collection and external datasets | Only cure for n=2–6 evaluation supports; tests generalisation beyond 2017 CIC-IDS2017 | Requires new data collection agreements/protocols, not modelling tricks |
| Cost-sensitive threshold/policy work | Replaces the assumed equal-cost ratio with an operational cost model; may revisit the 1.6:1 breakeven | Needs an agreed cost ratio recorded as a decision *before* any new evaluation |
| ResMLP failure investigation | Completes the deep-learning comparison; the PortScan collapse is diagnosed but unexplained | Start from the existing diagnostic report; do not tune on test |
| Sentinel AI integration | Named future system-level direction for integrating DeepShield into a larger AI security platform | **No implementation, interface, or contract exists**; inputs, latency, and ownership remain undesigned |

## 14. Conclusion

DeepShield demonstrates a completed, carefully guarded **offline
research and evaluation workflow**: leakage-safe data handling from raw
CSVs to a 65-feature contract, a documented progression from baselines
through a failed ResMLP to three LightGBM experiments, validation-only
selection with an explicit freeze, a one-time guarded final evaluation,
and an integrity-verified terminal visualizer. Its results are strong
on the evaluated distribution (final accuracy 99.9202%, macro-F1
89.6623%, 338 errors in 423,559 rows) and honest about their boundaries:
weak XSS/Web-attack classes, statistically fragile rare classes, an
equal-cost selection assumption, unassessed calibration, and the
historical baseline use of the test split. **Production deployment,
live monitoring, and operational security remain future work** — as do
calibration, explainability, drift monitoring, and Sentinel AI
integration. The contribution, as it stands, is a reproducible-in-
principle (artifact-bounded) research pipeline with unusually explicit
safeguards, not an operational intrusion detection system.
