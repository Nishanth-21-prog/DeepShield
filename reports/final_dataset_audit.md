# DeepShield Final Dataset Quality Audit (CIC-IDS2017)

**Audited artifact:** `data/processed/conflict_free_dataset.csv`  
**Audit script:** `src/analysis/final_dataset_audit.py`  
**Reference reports:** `reports/exact_label_conflicts.csv`, `reports/duplicate_analysis/duplicate_summary.csv`, `reports/feature_analysis/negative_value_summary.csv`, `reports/feature_analysis/negative_value_investigation.md`

## 1. Executive Summary & Validation Checks

| Validation Check | Observed | Expected | Status |
|---|---:|---:|:---:|
| Total records | 2,823,723 | 2,823,723 | PASSED |
| Total columns | 79 | 79 | PASSED |
| Feature columns | 78 | 78 | PASSED |
| All feature columns numeric | Yes | Yes | PASSED |
| Missing / blank labels | 0 | 0 | PASSED |
| Unique feature vectors | 2,520,966 | 2,520,966 | PASSED |
| Same-label duplicate groups | 94,781 | 94,781 | PASSED |
| Excess duplicate records | 302,757 | 302,757 | PASSED |
| Remaining conflicting groups | 0 | 0 | PASSED |
| Total missing feature values | 5,026 | 5,026 | PASSED |
| Missing values per feature | 2,513 / 2,513 | 2,513 / 2,513 | PASSED |
| Missing records with Flow Duration == 0 | 2,513 / 2,513 | 2,513 / 2,513 | PASSED |
| Infinite values | 0 | 0 | PASSED |
| Constant (all-zero) features | 8 | 8 | PASSED |
| Identical non-constant column pair | Fwd Header Length == Fwd Header Length.1 | Verified equal | PASSED |
| Negative feature observations | 2,440,928 across 13 features | 2,440,928 across 13 features | PASSED |

## 2. Schema, Feature Names, and Data Types

- **Dimensions:** `2,823,723` records x `79` columns (`78` numerical features + `1` target column `Label`).
- **Column-header note:** The raw CIC-IDS2017 CSVs contain a duplicate `Fwd Header Length` column header, which pandas disambiguates as `Fwd Header Length` and `Fwd Header Length.1`.

<details>
<summary>All 79 column names and observed chunk dtypes</summary>

| # | Column Name | Observed Chunk Dtype(s) |
|---:|---|---|
| 1 | `Destination Port` | `int64` |
| 2 | `Flow Duration` | `int64` |
| 3 | `Total Fwd Packets` | `int64` |
| 4 | `Total Backward Packets` | `int64` |
| 5 | `Total Length of Fwd Packets` | `int64` |
| 6 | `Total Length of Bwd Packets` | `int64` |
| 7 | `Fwd Packet Length Max` | `int64` |
| 8 | `Fwd Packet Length Min` | `int64` |
| 9 | `Fwd Packet Length Mean` | `float64` |
| 10 | `Fwd Packet Length Std` | `float64` |
| 11 | `Bwd Packet Length Max` | `int64` |
| 12 | `Bwd Packet Length Min` | `int64` |
| 13 | `Bwd Packet Length Mean` | `float64` |
| 14 | `Bwd Packet Length Std` | `float64` |
| 15 | `Flow Bytes/s` | `float64` |
| 16 | `Flow Packets/s` | `float64` |
| 17 | `Flow IAT Mean` | `float64` |
| 18 | `Flow IAT Std` | `float64` |
| 19 | `Flow IAT Max` | `int64` |
| 20 | `Flow IAT Min` | `int64` |
| 21 | `Fwd IAT Total` | `int64` |
| 22 | `Fwd IAT Mean` | `float64` |
| 23 | `Fwd IAT Std` | `float64` |
| 24 | `Fwd IAT Max` | `int64` |
| 25 | `Fwd IAT Min` | `int64` |
| 26 | `Bwd IAT Total` | `int64` |
| 27 | `Bwd IAT Mean` | `float64` |
| 28 | `Bwd IAT Std` | `float64` |
| 29 | `Bwd IAT Max` | `int64` |
| 30 | `Bwd IAT Min` | `int64` |
| 31 | `Fwd PSH Flags` | `int64` |
| 32 | `Bwd PSH Flags` | `int64` |
| 33 | `Fwd URG Flags` | `int64` |
| 34 | `Bwd URG Flags` | `int64` |
| 35 | `Fwd Header Length` | `int64` |
| 36 | `Bwd Header Length` | `int64` |
| 37 | `Fwd Packets/s` | `float64` |
| 38 | `Bwd Packets/s` | `float64` |
| 39 | `Min Packet Length` | `int64` |
| 40 | `Max Packet Length` | `int64` |
| 41 | `Packet Length Mean` | `float64` |
| 42 | `Packet Length Std` | `float64` |
| 43 | `Packet Length Variance` | `float64` |
| 44 | `FIN Flag Count` | `int64` |
| 45 | `SYN Flag Count` | `int64` |
| 46 | `RST Flag Count` | `int64` |
| 47 | `PSH Flag Count` | `int64` |
| 48 | `ACK Flag Count` | `int64` |
| 49 | `URG Flag Count` | `int64` |
| 50 | `CWE Flag Count` | `int64` |
| 51 | `ECE Flag Count` | `int64` |
| 52 | `Down/Up Ratio` | `int64` |
| 53 | `Average Packet Size` | `float64` |
| 54 | `Avg Fwd Segment Size` | `float64` |
| 55 | `Avg Bwd Segment Size` | `float64` |
| 56 | `Fwd Header Length.1` | `int64` |
| 57 | `Fwd Avg Bytes/Bulk` | `int64` |
| 58 | `Fwd Avg Packets/Bulk` | `int64` |
| 59 | `Fwd Avg Bulk Rate` | `int64` |
| 60 | `Bwd Avg Bytes/Bulk` | `int64` |
| 61 | `Bwd Avg Packets/Bulk` | `int64` |
| 62 | `Bwd Avg Bulk Rate` | `int64` |
| 63 | `Subflow Fwd Packets` | `int64` |
| 64 | `Subflow Fwd Bytes` | `int64` |
| 65 | `Subflow Bwd Packets` | `int64` |
| 66 | `Subflow Bwd Bytes` | `int64` |
| 67 | `Init_Win_bytes_forward` | `int64` |
| 68 | `Init_Win_bytes_backward` | `int64` |
| 69 | `act_data_pkt_fwd` | `int64` |
| 70 | `min_seg_size_forward` | `int64` |
| 71 | `Active Mean` | `float64` |
| 72 | `Active Std` | `float64` |
| 73 | `Active Max` | `int64` |
| 74 | `Active Min` | `int64` |
| 75 | `Idle Mean` | `float64` |
| 76 | `Idle Std` | `float64` |
| 77 | `Idle Max` | `int64` |
| 78 | `Idle Min` | `int64` |
| 79 | `Label` | `str` |

</details>

## 3. Label Distribution & Encoding Note

- **Unique classes:** `15`  
- **Removed conflicts (prior stage):** `698` conflicting feature groups (`7,020` records) documented in `reports/exact_label_conflicts.csv`.
- **UTF-8 replacement character (`\ufffd`) preservation:** `3` Web Attack labels in the raw dataset contain UTF-8 replacement characters (`U+FFFD`). Original label strings are preserved verbatim without silent renaming or merging:
  - `'Web Attack � Brute Force'`: `1,507` records
  - `'Web Attack � XSS'`: `652` records
  - `'Web Attack � Sql Injection'`: `21` records

| Label | Records | Share (%) | Duplicate Groups | Excess Duplicate Records |
|---|---:|---:|---:|---:|
| `BENIGN` | 2,272,361 | 80.4739% | 59,616 | 176,575 |
| `DoS Hulk` | 225,849 | 7.9983% | 1,239 | 53,130 |
| `PortScan` | 157,877 | 5.5911% | 33,132 | 67,622 |
| `DDoS` | 128,021 | 4.5338% | 8 | 8 |
| `DoS GoldenEye` | 10,293 | 0.3645% | 7 | 7 |
| `FTP-Patator` | 7,938 | 0.2811% | 452 | 2,005 |
| `SSH-Patator` | 5,897 | 0.2088% | 148 | 2,678 |
| `DoS slowloris` | 5,795 | 0.2052% | 96 | 411 |
| `DoS Slowhttptest` | 5,499 | 0.1947% | 52 | 271 |
| `Bot` | 1,966 | 0.0696% | 6 | 13 |
| `Web Attack � Brute Force` | 1,507 | 0.0534% | 25 | 37 |
| `Web Attack � XSS` | 652 | 0.0231% | 0 | 0 |
| `Infiltration` | 36 | 0.0013% | 0 | 0 |
| `Web Attack � Sql Injection` | 21 | 0.0007% | 0 | 0 |
| `Heartbleed` | 11 | 0.0004% | 0 | 0 |

## 4. Missing Values, Zero-Duration Flows, and Infinite Values

- **Total infinite values:** `0`
- **Total missing values:** `5,026` across `2,513` records (`0.0890%`).
- **All-or-nothing zero-duration pattern:** All `2,513` of the `2,513` affected records have **both** `Flow Bytes/s` and `Flow Packets/s` missing **and** `Flow Duration == 0`.

### Missing Values by Feature

| Feature | Missing Values |
|---|---:|
| `Flow Bytes/s` | 2,513 |
| `Flow Packets/s` | 2,513 |

### Missing Records by Label

| Label | Affected Records |
|---|---:|
| `BENIGN` | 1,774 |
| `DoS Hulk` | 598 |
| `PortScan` | 126 |
| `Bot` | 10 |
| `FTP-Patator` | 3 |
| `DDoS` | 2 |

## 5. Constant Features & Identical Feature Columns

- **Constant features (`min == max`):** `8` features (all strictly `0.0` across all `2,823,723` records, with `0` missing values):
  - `Bwd PSH Flags` (constant value `0`)
  - `Bwd URG Flags` (constant value `0`)
  - `Fwd Avg Bytes/Bulk` (constant value `0`)
  - `Fwd Avg Packets/Bulk` (constant value `0`)
  - `Fwd Avg Bulk Rate` (constant value `0`)
  - `Bwd Avg Bytes/Bulk` (constant value `0`)
  - `Bwd Avg Packets/Bulk` (constant value `0`)
  - `Bwd Avg Bulk Rate` (constant value `0`)

- **Identical non-constant columns:** Confirmed across all `2,823,723` records:
  - `Total Fwd Packets` == `Subflow Fwd Packets` (`0` mismatches)
  - `Total Backward Packets` == `Subflow Bwd Packets` (`0` mismatches)
  - `Fwd PSH Flags` == `SYN Flag Count` (`0` mismatches)
  - `Fwd URG Flags` == `CWE Flag Count` (`0` mismatches)
  - `Fwd Header Length` == `Fwd Header Length.1` (`0` mismatches)

## 6. Exact Duplicate Vectors & Conflict Freedom

- **Unique feature vectors:** `2,520,966`
- **Same-label duplicate groups:** `94,781` (totaling `397,538` records; `302,757` excess duplicate records beyond first occurrence).
- **Cross-check with `reports/duplicate_analysis/duplicate_summary.csv`:** Exact match on `duplicate_groups` (`94,781`), `records_in_duplicate_groups` (`397,538`), and `duplicate_records_beyond_first` (`302,757`).
- **Remaining conflicting feature groups:** `0` (`0` records).

## 7. Negative-Value Summary

- **Features containing negative values:** `13` of `78`
- **Total negative observations:** `2,440,928`
- **Handling policy:** Negative values are **retained** (not automatically deleted). Detailed root-cause findings (possible `-1` sentinels in `Init_Win_bytes_*`, source-present timing/header anomalies, and uninvestigated `Flow IAT Min` / `Fwd IAT Min` records) are documented in `reports/feature_analysis/negative_value_investigation.md`.

| Feature | Negative Count | Minimum | Maximum |
|---|---:|---:|---:|
| `Flow Duration` | 115 | -13 | 119,999,998 |
| `Flow Bytes/s` | 85 | -261,000,000 | 2,071,000,000 |
| `Flow Packets/s` | 115 | -2,000,000 | 4,000,000 |
| `Flow IAT Mean` | 115 | -13 | 120,000,000 |
| `Flow IAT Max` | 115 | -13 | 120,000,000 |
| `Flow IAT Min` | 2,891 | -14 | 120,000,000 |
| `Fwd IAT Min` | 17 | -12 | 120,000,000 |
| `Fwd Header Length` | 35 | -32,212,234,632 | 4,644,908 |
| `Bwd Header Length` | 22 | -1,073,741,320 | 5,838,440 |
| `Fwd Header Length.1` | 35 | -32,212,234,632 | 4,644,908 |
| `Init_Win_bytes_forward` | 1,001,189 | -1 | 65,535 |
| `Init_Win_bytes_backward` | 1,436,159 | -1 | 65,535 |
| `min_seg_size_forward` | 35 | -536,870,661 | 138 |

## 8. Conclusion & Readiness for Leakage-Safe Splitting

### Data-Quality Issues Resolved
- **Infinite values eliminated:** All `4,376` infinities (`Flow Bytes/s` and `Flow Packets/s`) were converted to `NaN` in Stage 1 (`0` remain).
- **Header & label whitespace normalized:** Leading/trailing whitespace in column names and labels was stripped cleanly (`0` missing or blank labels).
- **Ambiguous label conflicts removed:** All `698` exact conflicting feature groups (`7,020` records) were verified and removed (`0` conflicts remain).

### Characteristics Intentionally Retained
- **Same-label duplicates (`302,757` excess records across `94,781` groups):** Retained to preserve natural traffic multiplicity while requiring group-aware splitting.
- **Missing zero-duration flow rates (`2,513` records / `5,026` `NaN` values):** Retained so imputation is fit strictly on the training split.
- **Negative values (`2,440,928` observations across `13` features):** Retained (`-1` TCP initial-window sentinels and source-present timing/header anomalies).
- **Constant (`8`) & identical non-constant (`5` pairs) columns:** Retained in the audited artifact so feature pruning happens explicitly inside the post-split modeling pipeline.
- **Original Web Attack label strings (`\ufffd`):** Preserved without silent renaming or class merging.

### Transformations That Must Happen After Splitting
1. **Drop zero-variance & redundant columns:** Drop the `8` all-zero constant features and redundant identical columns (`Subflow Fwd Packets`, `Subflow Bwd Packets`, `SYN Flag Count`, `CWE Flag Count`, `Fwd Header Length.1`).
2. **Missing-value handling (train-fit only):** Impute `Flow Bytes/s` and `Flow Packets/s` (`NaN` on `Flow Duration == 0` flows) using statistics fit solely on the training fold, optionally paired with a binary missingness / zero-duration indicator.
3. **Sentinel, outlier & scale handling (train-fit only):** Handle `-1` sentinels in `Init_Win_bytes_forward` / `Init_Win_bytes_backward` (e.g., missing/sentinel flags), extreme negative/positive outliers (e.g., `Fwd Header Length` down to `-3.22e10`, `Flow Bytes/s` up to `2.07e9`), `Destination Port` representation (`0-65535`), and feature scaling exclusively fit on the training split.
4. **Optional display/UI label mapping:** Map `�` in Web Attack labels only at reporting/UI layers while preserving exact ground-truth class mapping.

### Readiness Verdict
**Ready for leakage-safe train/validation/test splitting.** `data/processed/conflict_free_dataset.csv` passes every schema, integrity, conflict-freedom, missingness, and duplicate-accounting check. Splitting must be **duplicate-group-aware** (keeping each of the `94,781` identical-feature groups within a single split) and **stratified** to preserve ultra-rare classes (`Heartbleed`: `11`, `Web Attack \ufffd Sql Injection`: `21`, `Infiltration`: `36`) without train/test duplicate leakage.
