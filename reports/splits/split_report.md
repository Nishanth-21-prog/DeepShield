# DeepShield Leakage-Safe Dataset Split Report

**Source dataset:** `data/processed/conflict_free_dataset.csv`  
**Seed:** `42` | **Target ratios:** `70% / 15% / 15%`  
**Assignments SHA-256:** `16813856424e46a9e0439c8dd4f1c146fde415d6302fd9d22ac6bddd306c075b`

## 1. Overall Split Summary

| Split | Records | Share (%) | Unique Groups | Missing Values |
|---|---:|---:|---:|---:|
| `train` | 1,976,604 | 69.9999% | 1,765,476 | 3,988 |
| `val` | 423,560 | 15.0001% | 377,708 | 498 |
| `test` | 423,559 | 15.0000% | 377,782 | 540 |
| **Total** | **2,823,723** | **100.0000%** | **2,520,966** | **5,026** |

## 2. Independent Validation Checks

| Validation Check | Status |
|---|:---:|
| Record conservation | PASSED |
| Per-label conservation | PASSED |
| All 15 labels in every split | PASSED |
| No blank labels | PASSED |
| Missing value conservation | PASSED |
| Zero cross-split feature leakage | PASSED |
| Unique feature-group conservation | PASSED |
| Exact semantic multiset identity | PASSED |
| Split assignments consistent | PASSED |
| Deterministic reproducibility | PASSED |

## 3. Per-Class Split Distribution & Large-Group Dominance

| Label | Total | Train (%) | Val (%) | Test (%) | Max Grp (Tr/Va/Te) | Max Eval Share |
|---|---:|---:|---:|---:|---|---:|
| `BENIGN` | 2,272,361 | 1,590,653 (70.00%) | 340,854 (15.00%) | 340,854 (15.00%) | 3,727 / 3,070 / 2,536 | 0.90% |
| `DoS Hulk` | 225,849 | 158,095 (70.00%) | 33,877 (15.00%) | 33,877 (15.00%) | 9,329 / 6,814 / 6,613 | 20.11% |
| `PortScan` | 157,877 | 110,513 (70.00%) | 23,682 (15.00%) | 23,682 (15.00%) | 16 / 15 / 14 | 0.06% |
| `DDoS` | 128,021 | 89,615 (70.00%) | 19,203 (15.00%) | 19,203 (15.00%) | 2 / 2 / 2 | 0.01% |
| `DoS GoldenEye` | 10,293 | 7,205 (70.00%) | 1,544 (15.00%) | 1,544 (15.00%) | 2 / 2 / 2 | 0.13% |
| `FTP-Patator` | 7,938 | 5,556 (69.99%) | 1,191 (15.00%) | 1,191 (15.00%) | 671 / 329 / 96 | 27.62% |
| `SSH-Patator` | 5,897 | 4,127 (69.98%) | 885 (15.01%) | 885 (15.01%) | 116 / 111 / 94 | 12.54% |
| `DoS slowloris` | 5,795 | 4,057 (70.01%) | 869 (15.00%) | 869 (15.00%) | 18 / 15 / 14 | 1.73% |
| `DoS Slowhttptest` | 5,499 | 3,849 (69.99%) | 825 (15.00%) | 825 (15.00%) | 82 / 45 / 28 | 5.45% |
| `Bot` | 1,966 | 1,376 (69.99%) | 295 (15.01%) | 295 (15.01%) | 6 / 3 / 3 | 1.02% |
| `Web Attack � Brute Force` | 1,507 | 1,055 (70.01%) | 226 (15.00%) | 226 (15.00%) | 5 / 4 / 3 | 1.77% |
| `Web Attack � XSS` | 652 | 456 (69.94%) | 98 (15.03%) | 98 (15.03%) | 1 / 1 / 1 | 1.02% |
| `Infiltration` | 36 | 25 (69.44%) | 6 (16.67%) | 5 (13.89%) | 1 / 1 / 1 | 20.00% |
| `Web Attack � Sql Injection` | 21 | 15 (71.43%) | 3 (14.29%) | 3 (14.29%) | 1 / 1 / 1 | 33.33% |
| `Heartbleed` | 11 | 7 (63.64%) | 2 (18.18%) | 2 (18.18%) | 1 / 1 / 1 | 50.00% |
