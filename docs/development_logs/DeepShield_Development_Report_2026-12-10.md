# DeepShield Development Report — 10 December 2026

## Focus
Investigated the severe PortScan classification failure observed in the ResMLP model, with particular attention to whether the cause is the CIC-IDS2017 data, train/validation distribution, BatchNorm behavior, or model learning.

## 1. ResMLP PortScan failure

The best ResMLP checkpoint (best validation Macro F1 at epoch 20) was examined using the validation split and a deterministic sample from the training split.

### Validation probability diagnostic

- Actual PortScan validation samples: 23,682
- Correctly predicted PortScan: 16
- PortScan recall: 0.0676%
- Predicted BENIGN: 23,430 (98.93% of actual PortScan)
- Median PortScan probability: 0.0000269
- Median BENIGN probability: 0.994341

PortScan probability ranks:
- Rank 1: 16 samples
- Rank 2: 1,655 samples
- Rank 3: 267 samples
- Rank 4: 696 samples
- Rank 5: 485 samples

This indicates that the model is not merely losing a few close decisions. For most actual PortScan samples, it assigns extremely high probability to BENIGN and extremely low probability to PortScan.

### Training versus validation comparison

The same checkpoint was evaluated on a deterministic sample of 50,000 PortScan training records and all PortScan validation records.

| Metric | Training sample | Validation |
|---|---:|---:|
| PortScan samples | 50,000 | 23,682 |
| Predicted BENIGN | 49,490 | 23,430 |
| Predicted PortScan | 27 | 16 |
| PortScan recall | 0.0540% | 0.0676% |
| Median PortScan probability | 0.0000272 | 0.0000269 |
| Median BENIGN probability | 0.994432 | 0.994341 |

The behavior is nearly identical on training and validation data. This makes ordinary train/validation distribution shift and conventional overfitting unlikely to be the primary explanation. The model appears not to have learned the PortScan class effectively, even on examples drawn from its training set.

## 2. BatchNorm diagnostic

A controlled diagnostic changed only the first BatchNorm layer to use batch statistics while keeping the rest of the model in evaluation mode (so Dropout remained disabled).

| Metric | Normal evaluation | First BN uses batch statistics |
|---|---:|---:|
| PortScan recall | 0.0676% | 0% |
| BENIGN false-positive rate | 0.1279% | 0.2846% |
| BENIGN recall | 97.1369% | 71.8932% |

Using batch statistics made the predictions substantially worse. This does not prove every BatchNorm layer is ideal, but it provides no support for replacing the saved running statistics of the first BatchNorm layer as a fix. No architecture change was made.

## 3. Univariate feature discrimination

A balanced sample of 50,000 BENIGN and 50,000 PortScan training records was used to calculate one-feature-at-a-time ROC-AUC values. Separation is reported as `max(AUC, 1 - AUC)` so that either direction of association is represented as a high score.

Top features:

| Feature | AUC | Separation | PortScan association |
|---|---:|---:|---|
| Bwd Packets/s | 0.937163 | 0.937163 | Higher |
| Subflow Fwd Bytes | 0.096586 | 0.903414 | Lower |
| Total Length of Fwd Packets | 0.096586 | 0.903414 | Lower |
| Avg Fwd Segment Size | 0.103194 | 0.896806 | Lower |
| Fwd Packet Length Mean | 0.103194 | 0.896806 | Lower |
| Fwd Packet Length Max | 0.103216 | 0.896784 | Lower |
| Flow Duration | 0.117225 | 0.882775 | Lower |
| Total Fwd Packets | 0.123150 | 0.876850 | Lower |
| Flow IAT Max | 0.124662 | 0.875338 | Lower |
| Fwd IAT Total | 0.126039 | 0.873961 | Lower |
| PSH Flag Count | 0.871340 | 0.871340 | Higher |
| Flow Packets/s | 0.864078 | 0.864078 | Higher |

Several features individually contain strong PortScan-versus-BENIGN signal. These univariate results do not by themselves prove joint separability or establish that the neural network should learn the class, but they make a complete absence of useful signal unlikely.

## 4. Shallow Decision Tree diagnostic

A binary Decision Tree was trained on a balanced sample of 50,000 BENIGN and 50,000 PortScan training records, using the same preprocessed feature columns. It was evaluated on all BENIGN and PortScan validation records (364,536 total).

Configuration:
- `DecisionTreeClassifier`
- `max_depth=8`
- `class_weight="balanced"`
- `random_state=42`

Confusion matrix (actual rows; predicted columns):

| | Predicted BENIGN | Predicted PortScan |
|---|---:|---:|
| Actual BENIGN | 340,738 | 116 |
| Actual PortScan | 3 | 23,679 |

PortScan precision: approximately 99.51%  
PortScan recall: approximately 99.9873%  
PortScan F1: approximately 99.75%

The displayed classification report rounded these metrics to 1.00. The exact confusion counts are retained above to avoid implying perfect classification.

This is strong evidence that the preprocessed data contains a learnable distinction between BENIGN and PortScan for this binary diagnostic. It does not establish equivalent performance in the full 15-class problem: the tree was trained and evaluated only on these two classes.

## 5. Current assessment

Evidence so far points more strongly toward a ResMLP learning/optimization or representation problem than toward an absence of PortScan signal in the dataset:

- The ResMLP fails on both training and validation PortScan samples.
- PortScan and BENIGN have several strongly discriminative individual features.
- A shallow tree with balanced binary training data separates the two classes very effectively.
- The first-BatchNorm batch-statistics experiment worsened performance rather than improving it.

Still unresolved:
- Whether a very shallow tree can achieve similar binary separation (the planned depth comparison has not yet been run).
- Whether the ResMLP's loss, gradients, logits, and per-class learning dynamics explain its failure.
- Whether any feature ordering, scaling, or feature-selection interaction specifically affects the neural network input path.
- Whether the binary result carries over to the full 15-class setting.

## 6. Decisions

- No ResMLP architecture or preprocessing changes were made based on these diagnostics.
- No test-split data was used in today's investigation; diagnostics used training and validation data only.
- The existing test split must remain reserved for final assessment. Earlier baseline test results should not be used as a tuning target.

## 7. Next steps

1. Run the planned Decision Tree depth comparison (depths 1, 2, 3, 4, 6, and 8) using the same balanced training sample and binary validation set.
2. Inspect the tree's feature importance and decision thresholds after the depth behavior is understood.
3. Review ResMLP training behavior for PortScan specifically, including class-wise training predictions or loss contributions, without using the test split.
4. Verify the exact feature order and preprocessing metadata consumed by the model before changing architecture or hyperparameters.
5. Only then select one controlled model experiment and compare it on validation data.

---
**Report date:** 10 December 2026  
**Project:** DeepShield — CIC-IDS2017 Network Intrusion Detection System
