# DeepShield — Baseline Model Comparison

## Experimental setup

- Features: 65 leakage-safe preprocessed features.
- Classes: 15 attack/traffic classes.
- Validation records: 423,560.
- Random Forest, SGD and MLP used the same 100,000-record training sample.
- DummyClassifier used the training labels from the full training split.
- Class weighting was applied only to weighted experiments.
- The test dataset was not accessed during these experiments.
- Metrics are validation results, not final test performance.

## Results

| Model | Accuracy | Macro F1 | Weighted F1 | Train (s) | Predict (s) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest — weighted | 99.7818% | 81.8278% | 99.7773% | 5.29 | 3.43 | 5.577 |
| Random Forest — unweighted | 99.7500% | 76.8882% | 99.7287% | 7.38 | 3.73 | 4.577 |
| MLP — weighted | 77.1699% | 29.3882% | 80.9111% | 47.20 | 0.45 | 0.072 |
| MLP — unweighted | 76.9039% | 13.4825% | 77.2439% | 10.29 | 0.43 | 0.072 |
| SGD — unweighted | 47.1629% | 10.8291% | 57.7402% | 61.77 | 2.47 | 0.005 |
| Dummy | 80.4736% | 5.9454% | 71.7667% | 0.24 | 0.00 | 0.001 |
| SGD — weighted | 14.6315% | 5.2606% | 24.1784% | 50.35 | 3.15 | 0.005 |

## Findings

- Best validation macro F1: **Random Forest — weighted (81.8278%)**.
- Weighted Random Forest outperformed the other evaluated baselines.
- Class weighting improved Random Forest and MLP macro F1.
- Class weighting reduced SGD macro F1 in this experiment.
- DummyClassifier achieved high accuracy by predicting only the majority class, demonstrating why accuracy alone is insufficient.
- The MLP weighted experiment improved over its unweighted version, but remained below Random Forest.

## Limitations

- These are baseline experiments, not exhaustive hyperparameter searches.
- The main ML/DL baselines used a 100,000-record training sample rather than the full training split.
- Very rare classes have extremely small validation support. Their scores are unstable and should not be treated as reliable generalization evidence.
- The final untouched test evaluation is still required.

## Current conclusion

Weighted Random Forest is the strongest baseline candidate so far. The final model decision must also consider per-class test performance, false positives, false negatives, inference cost and the project's deep-learning objective.
