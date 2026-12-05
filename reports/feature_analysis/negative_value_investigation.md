# Negative Feature Value Investigation

## 1. Overview

The conflict-free CIC-IDS2017 dataset contains 2,823,723 records
and 78 numerical features.

Negative-value analysis identified:
- 13 features containing negative values
- 2,440,928 negative observations
- 5,026 missing feature values
- 0 infinite values

Negative values were investigated to distinguish source-data
anomalies from preprocessing issues.

## 2. TCP Initial Window Features

Features:
- Init_Win_bytes_forward: 1,001,189 negative values
- Init_Win_bytes_backward: 1,436,159 negative values

All observed negative values in these two features are -1.

These values are treated as possible sentinel values. They are
retained; no automatic replacement or deletion is performed.

## 3. Flow Timing and Rate Anomalies

A total of 115 records contain negative values in the investigated
Flow Duration, Flow IAT Mean, Flow IAT Max, Flow Bytes/s, or
Flow Packets/s features.

Findings:
- All 115 records have the BENIGN label.
- All 115 records were found in the original CSV files.
- Exact raw-to-processed feature comparisons matched all 115.
- Each record has one forward and one backward packet.
- Flow Duration ranges from -1 to -13.
- Flow Duration, Flow IAT Mean, and Flow IAT Max are identical
  for these affected records.

There are 107 unique complete feature vectors among the 115
records. Six vectors repeat, representing 14 records.

The repeated vectors were also found in the original CSV files.
These records are retained. Their exact cause remains unresolved.

## 4. Negative Flow IAT Min

There are 2,891 records with negative Flow IAT Min values.

- 115 overlap with the timing anomalies described above.
- 2,776 are outside that previously investigated group.
- 2,754 have a value of -1.
- The observed range is -14 to -1.

Label distribution:
- BENIGN: 2,697
- DoS Hulk: 159
- DDoS: 19
- DoS GoldenEye: 5
- FTP-Patator: 4
- Heartbleed: 4
- SSH-Patator: 2
- Infiltration: 1

The remaining 2,776 records have not received individual
source-level investigation. No removal is justified by the
current evidence.

## 5. Header and Segment Size Anomalies

Observed negative values:
- Fwd Header Length: 35
- Bwd Header Length: 22
- min_seg_size_forward: 35

All 35 affected records in the header/segment-size investigation
have the BENIGN label.

The affected records were found in the original CSV files:
- Monday: 23
- Tuesday: 11
- Wednesday: 1

These anomalies therefore predate preprocessing.

Fwd Header Length and Fwd Header Length.1 are identical across
the conflict-free dataset. The duplicate feature is not removed
as part of this investigation.

## 6. Other Negative Values

Fwd IAT Min contains 17 negative observations, ranging from
-12 to -1. These have not received a separate detailed
investigation.

They are retained pending further evidence.

## 7. Data Handling Decision

No negative values are automatically deleted or replaced solely
because they are negative.

The investigation established that several anomalies are
already present in the original CIC-IDS2017 CSV files.

Unresolved values will be retained for subsequent preprocessing
and model evaluation. Any future transformation must be
documented and validated.

## 8. Conclusion

The negative values are not all one type of issue. They include
possible sentinel values, source-present timing anomalies,
header/segment-size anomalies, and values that remain
uninvestigated.

The dataset remains unchanged by this investigation.

The next project phase is final preprocessing and
leakage-safe dataset splitting.
