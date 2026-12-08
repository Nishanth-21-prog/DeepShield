# DeepShield — Final Untouched Test Evaluation Report

## Experimental Protocol

- Test dataset: `data/processed/deepshield_work/preprocessed/test.csv`
- Test records evaluated per model: 423,559
- Features: 65 preprocessed features (exact order from `data/processed/deepshield_work/preprocessed/preprocessing_metadata.json`)
- Classes: 15 traffic/attack classes
- Chunk size: 50,000 rows (streaming evaluation; full feature matrix never loaded into RAM)
- Preprocessing/tuning on test data: None (already preprocessed; no fitting, imputation, scaling, or tuning performed)
- `test_data_used`: `true`
- Models succeeded: 7 / 7

## Consolidated Test Results

| Model | Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 | Predict Time (s) | Size (MB) | Rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (weighted) | RandomForestClassifier | 99.7759% | 81.6917% | 81.9962% | 81.2878% | 99.7710% | 99.7759% | 99.7711% | 0.9412 | 5.5767 | 423,559 |
| Random Forest (unweighted) | RandomForestClassifier | 99.7504% | 89.3357% | 75.4537% | 78.2291% | 99.7399% | 99.7504% | 99.7271% | 0.9627 | 4.5767 | 423,559 |
| PyTorch MLP (weighted) | PyTorch MLP | 76.9515% | 43.5195% | 29.2045% | 28.9225% | 90.9101% | 76.9515% | 80.7047% | 0.1454 | 0.0722 | 423,559 |
| PyTorch MLP (unweighted) | PyTorch MLP | 76.8072% | 14.5890% | 13.9885% | 13.4219% | 79.1612% | 76.8072% | 77.1509% | 0.1053 | 0.0722 | 423,559 |
| SGD (unweighted) | SGDClassifier | 45.4716% | 13.2665% | 14.6600% | 10.0426% | 80.3318% | 45.4716% | 56.6978% | 0.0602 | 0.0051 | 423,559 |
| Dummy Classifier | DummyClassifier | 80.4738% | 5.3649% | 6.6667% | 5.9454% | 64.7603% | 80.4738% | 71.7670% | 0.0010 | 0.0008 | 423,559 |
| SGD (weighted) | SGDClassifier | 13.1800% | 10.1200% | 7.6627% | 3.3536% | 78.8892% | 13.1800% | 22.0851% | 0.0579 | 0.0052 | 423,559 |

## Key Observations

- Highest Macro F1: **Random Forest (weighted)** (81.2878%)
- Highest Accuracy: **Random Forest (weighted)** (99.7759%)
- Fastest Inference: **Dummy Classifier** (0.0010 s)
- Smallest Artifact: **Dummy Classifier** (799 bytes / 0.0008 MB)

## Per-Model Artifacts & Zero-F1 Classes

- **Random Forest (weighted)** (`reports/final_evaluation/random_forest_weighted/`): Macro F1=81.2878%, Zero-F1 classes: Web Attack - Sql Injection (support=3)
- **Random Forest (unweighted)** (`reports/final_evaluation/random_forest_unweighted/`): Macro F1=78.2291%, Zero-F1 classes: Web Attack - Sql Injection (support=3)
- **PyTorch MLP (weighted)** (`reports/final_evaluation/mlp_weighted/`): Macro F1=28.9225%, Zero-F1 classes: DoS slowloris (support=869), Heartbleed (support=2), Infiltration (support=5), Web Attack - Brute Force (support=226), Web Attack - Sql Injection (support=3), Web Attack - XSS (support=98)
- **PyTorch MLP (unweighted)** (`reports/final_evaluation/mlp_unweighted/`): Macro F1=13.4219%, Zero-F1 classes: Bot (support=295), DoS GoldenEye (support=1544), DoS Slowhttptest (support=825), DoS slowloris (support=869), FTP-Patator (support=1191), Heartbleed (support=2), Infiltration (support=5), PortScan (support=23682), SSH-Patator (support=885), Web Attack - Brute Force (support=226), Web Attack - Sql Injection (support=3), Web Attack - XSS (support=98)
- **SGD (unweighted)** (`reports/final_evaluation/sgd_unweighted/`): Macro F1=10.0426%, Zero-F1 classes: Bot (support=295), DoS GoldenEye (support=1544), FTP-Patator (support=1191), Heartbleed (support=2), Infiltration (support=5), SSH-Patator (support=885), Web Attack - Brute Force (support=226), Web Attack - Sql Injection (support=3), Web Attack - XSS (support=98)
- **Dummy Classifier** (`reports/final_evaluation/dummy_classifier/`): Macro F1=5.9454%, Zero-F1 classes: Bot (support=295), DDoS (support=19203), DoS GoldenEye (support=1544), DoS Hulk (support=33877), DoS Slowhttptest (support=825), DoS slowloris (support=869), FTP-Patator (support=1191), Heartbleed (support=2), Infiltration (support=5), PortScan (support=23682), SSH-Patator (support=885), Web Attack - Brute Force (support=226), Web Attack - Sql Injection (support=3), Web Attack - XSS (support=98)
- **SGD (weighted)** (`reports/final_evaluation/sgd_weighted/`): Macro F1=3.3536%, Zero-F1 classes: Bot (support=295), FTP-Patator (support=1191), Heartbleed (support=2), Infiltration (support=5), SSH-Patator (support=885), Web Attack - Brute Force (support=226), Web Attack - Sql Injection (support=3), Web Attack - XSS (support=98)

## Output Files

- Consolidated comparison CSV: `reports/final_evaluation/final_test_comparison.csv`
- Consolidated Markdown report: `reports/final_evaluation/final_test_report.md`
- Per-model directories: `reports/final_evaluation/<model_name>/` containing `metrics.json`, `per_class_metrics.csv`, and `confusion_matrix.csv`
