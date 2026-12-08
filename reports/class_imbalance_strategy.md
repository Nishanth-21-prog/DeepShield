# DeepShield — Class Imbalance Strategy

## 1. Objective

The CIC-IDS2017 dataset contains 15 classes with a highly uneven distribution. A model trained without addressing this imbalance may favour majority classes and perform poorly on rare attacks.

The objective is to investigate a training-only class-weighting strategy while preserving the original validation and test distributions.

## 2. Training class distribution

| Class | Training records |
|---|---:|
| BENIGN | 1,590,653 |
| Bot | 1,376 |
| DDoS | 89,615 |
| DoS GoldenEye | 7,205 |
| DoS Hulk | 158,095 |
| DoS Slowhttptest | 3,849 |
| DoS slowloris | 4,057 |
| FTP-Patator | 5,556 |
| Heartbleed | 7 |
| Infiltration | 25 |
| PortScan | 110,513 |
| SSH-Patator | 4,127 |
| Web Attack - Brute Force | 1,055 |
| Web Attack - Sql Injection | 15 |
| Web Attack - XSS | 456 |

Training records: 1,976,604.

BENIGN represents approximately 80.5% of the training dataset.

## 3. Weighting strategy investigation

Three approaches were compared:

1. Standard balanced class weights.
2. Square-root inverse-frequency weights.
3. Effective-number weights with beta = 0.99.

Standard balanced weights produced excessively large values for rare classes. For example, Heartbleed received a weight of 18,824.8.

Square-root weighting reduced the extremes but still produced a raw Heartbleed weight of approximately 272.4.

Effective-number weighting with beta = 0.99 provided insufficient differentiation for most classes.

## 4. Proposed strategy

The provisional choice is capped square-root inverse-frequency weighting.

For class c:

\[
w_c^{raw}=\min\left(\sqrt{\frac{N}{n_c}},20\right)
\]

Where:

- N = total number of training records.
- n_c = number of training records belonging to class c.
- 20 = provisional raw weight cap.

The resulting weights are normalized so their training sample-weighted mean equals 1.

The cap of 20 is applied before normalization. The maximum normalized weight in the investigated candidate was approximately 10.559.

### Candidate comparison

| Raw cap | Maximum normalized weight |
|---|---:|
| 5 | 2.942 |
| 10 | 5.651 |
| 20 | 10.559 |

Cap 20 is selected as the initial candidate because it preserves more differentiation between underrepresented classes.

This is a starting configuration, not a proven optimal value.

## 5. Data leakage prevention

- Calculate class weights using training labels only.
- Apply weights to the training loss only.
- Never calculate weights using validation or test labels.
- Do not oversample validation or test datasets.
- Preserve the original class distributions in all splits.

## 6. Oversampling decision

No oversampling will be applied initially.

The extremely small number of independent examples in classes such as Heartbleed, Infiltration and Sql Injection makes naive duplication potentially misleading.

Oversampling may be investigated later if validation experiments justify it.

## 7. Rare-class limitations

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Heartbleed | 7 | 2 | 2 |
| Infiltration | 25 | 6 | 5 |
| Web Attack - Sql Injection | 15 | 3 | 3 |

These sample counts severely limit reliable generalization and evaluation.

High performance on these classes must not be claimed without sufficient independent evidence.

## 8. Validation plan

During baseline experiments:

1. Compare unweighted training against the proposed weighted training.
2. Use identical training and validation splits.
3. Compare macro F1, per-class precision, recall and F1.
4. Monitor training stability and majority-class performance.
5. Retain the weighting strategy only if experimental results support it.

The test dataset remains untouched until final model evaluation.

## 9. Current status

**Priority 4 — Strategy design: Proposed strategy selected.**

Implementation and experimental validation are pending.

No datasets have been modified by this investigation.