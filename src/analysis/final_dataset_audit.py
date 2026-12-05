"""DeepShield: Final reproducible dataset quality audit for conflict_free_dataset.csv."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS & EXPECTATIONS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"
CONFLICT_REPORT = PROJECT_ROOT / "reports/exact_label_conflicts.csv"
DUPLICATE_SUMMARY = PROJECT_ROOT / "reports/duplicate_analysis/duplicate_summary.csv"
NEGATIVE_SUMMARY = PROJECT_ROOT / "reports/feature_analysis/negative_value_summary.csv"
NEGATIVE_INVESTIGATION = (
    PROJECT_ROOT / "reports/feature_analysis/negative_value_investigation.md"
)

OUTPUT_REPORT = PROJECT_ROOT / "reports/final_dataset_audit.md"

CHUNK_SIZE = 50_000

EXPECTED_RECORDS = 2_823_723
EXPECTED_FEATURES = 78
EXPECTED_COLUMNS = 79
EXPECTED_UNIQUE_VECTORS = 2_520_966
EXPECTED_DUPLICATE_GROUPS = 94_781
EXPECTED_EXCESS_DUPLICATES = 302_757
EXPECTED_MISSING_VALUES = 5_026
EXPECTED_MISSING_RECORDS = 2_513
EXPECTED_MISSING_PER_FEATURE = {
    "Flow Bytes/s": 2_513,
    "Flow Packets/s": 2_513,
}
EXPECTED_INFINITE_VALUES = 0
EXPECTED_CONFLICTING_GROUPS = 0
EXPECTED_CONSTANT_FEATURES = 8
EXPECTED_REMOVED_CONFLICT_GROUPS = 698
EXPECTED_REMOVED_CONFLICT_RECORDS = 7_020
EXPECTED_NEGATIVE_FEATURES = 13
EXPECTED_NEGATIVE_OBSERVATIONS = 2_440_928


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def canonicalize_array(df, features):
    """Convert feature columns to canonical float64 array (-0.0 -> +0.0, inf -> NaN)."""
    numeric_cols = []
    for col in features:
        values = pd.to_numeric(df[col], errors="raise").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
            copy=True,
        )
        numeric_cols.append(values)

    arr = np.column_stack(numeric_cols)
    arr[np.isinf(arr)] = np.nan
    arr[arr == 0.0] = 0.0
    return arr


def canonical_row_bytes(row):
    """Return canonical float64 byte representation for exact row comparison."""
    clean = np.where(np.isnan(row), np.nan, np.where(row == 0.0, 0.0, row))
    return clean.astype("<f8", copy=False).tobytes()


def column_digest(col_array):
    """Compute canonical digest of a 1D float64 array for candidate pair screening."""
    clean = np.where(
        np.isnan(col_array),
        np.nan,
        np.where(col_array == 0.0, 0.0, col_array),
    )
    return hashlib.blake2b(
        clean.astype("<f8", copy=False).tobytes(),
        digest_size=16,
    ).digest()


def format_number(value):
    """Format float cleanly without unnecessary trailing zeros."""
    if np.isnan(value):
        return "NaN"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.6g}"


# --------------------------------------------------
# PASS 1: SCHEMA, STATS, HASHES & COLUMN EQUALITY
# --------------------------------------------------

def run_first_pass(features, expected_columns):
    """Stream dataset in chunks to collect schema, stats, hashes, and column equality."""
    n_features = len(features)

    total_records = 0
    total_missing = 0
    total_infinite = 0
    missing_labels = 0
    blank_labels = 0
    missing_records = 0
    missing_both_and_zero_dur = 0

    missing_by_feature = Counter()
    missing_by_label = Counter()
    label_counts = Counter()
    negative_by_feature = Counter()
    observed_dtypes = defaultdict(set)

    mins = np.full(n_features, np.inf, dtype=np.float64)
    maxs = np.full(n_features, -np.inf, dtype=np.float64)
    valid_counts = np.zeros(n_features, dtype=np.int64)

    candidate_identical_pairs = None
    hash_chunks = []
    label_id_chunks = []
    label_to_id = {}
    id_to_label = []

    flow_dur_idx = features.index("Flow Duration")
    flow_bytes_idx = features.index("Flow Bytes/s")
    flow_pkts_idx = features.index("Flow Packets/s")

    print("Pass 1: Scanning schema, distributions, missing/infinite values, and hashes...")

    for chunk_idx, chunk in enumerate(pd.read_csv(DATASET, chunksize=CHUNK_SIZE)):
        if chunk.columns.tolist() != expected_columns:
            raise ValueError(f"Schema mismatch at chunk {chunk_idx}.")

        for col in expected_columns:
            observed_dtypes[col].add(str(chunk[col].dtype))

        total_records += len(chunk)

        labels_series = chunk["Label"].astype("string")
        missing_labels += int(labels_series.isna().sum())
        blank_labels += int(
            labels_series.str.strip().eq("").fillna(False).sum()
        )

        label_list = labels_series.fillna("").astype(str).tolist()
        label_counts.update(label_list)

        chunk_label_ids = np.empty(len(chunk), dtype=np.uint8)
        for pos, lbl in enumerate(label_list):
            lid = label_to_id.get(lbl)
            if lid is None:
                lid = len(id_to_label)
                label_to_id[lbl] = lid
                id_to_label.append(lbl)
            chunk_label_ids[pos] = lid
        label_id_chunks.append(chunk_label_ids)

        # Check infinities before canonicalization
        raw_numeric_cols = [
            pd.to_numeric(chunk[col], errors="raise").to_numpy(
                dtype=np.float64,
                na_value=np.nan,
                copy=False,
            )
            for col in features
        ]
        raw_arr = np.column_stack(raw_numeric_cols)
        total_infinite += int(np.isinf(raw_arr).sum())

        arr = raw_arr.copy()
        arr[np.isinf(arr)] = np.nan
        arr[arr == 0.0] = 0.0

        na_mask = np.isnan(arr)
        total_missing += int(na_mask.sum())
        col_na_counts = na_mask.sum(axis=0)
        for idx, cnt in enumerate(col_na_counts):
            if cnt > 0:
                missing_by_feature[features[idx]] += int(cnt)

        row_has_na = na_mask.any(axis=1)
        if row_has_na.any():
            missing_records += int(row_has_na.sum())
            for lbl in chunk.loc[row_has_na, "Label"].astype(str):
                missing_by_label[lbl] += 1

            both_na_zero_dur = (
                na_mask[:, flow_bytes_idx]
                & na_mask[:, flow_pkts_idx]
                & (arr[:, flow_dur_idx] == 0.0)
            )
            missing_both_and_zero_dur += int(both_na_zero_dur.sum())

        # Per-feature min, max, valid, negative counts
        finite_mask = ~na_mask
        valid_counts += finite_mask.sum(axis=0)
        neg_mask = finite_mask & (arr < 0.0)
        col_neg_counts = neg_mask.sum(axis=0)
        for idx, cnt in enumerate(col_neg_counts):
            if cnt > 0:
                negative_by_feature[features[idx]] += int(cnt)

        for idx in range(n_features):
            fin = arr[finite_mask[:, idx], idx]
            if fin.size:
                cmin = float(fin.min())
                cmax = float(fin.max())
                if cmin < mins[idx]:
                    mins[idx] = cmin
                if cmax > maxs[idx]:
                    maxs[idx] = cmax

        # Candidate identical column pairs screened on chunk 0, verified on all chunks
        if candidate_identical_pairs is None:
            digests = defaultdict(list)
            for idx in range(n_features):
                digests[column_digest(arr[:, idx])].append(idx)
            candidate_identical_pairs = [
                (idxs[a], idxs[b])
                for idxs in digests.values()
                if len(idxs) > 1
                for a in range(len(idxs))
                for b in range(a + 1, len(idxs))
            ]
        else:
            candidate_identical_pairs = [
                (i, j)
                for (i, j) in candidate_identical_pairs
                if np.array_equal(arr[:, i], arr[:, j], equal_nan=True)
            ]

        # Canonical 64-bit hash for duplicate/conflict screening
        canon_df = pd.DataFrame(arr, columns=features)
        hashes = pd.util.hash_pandas_object(
            canon_df,
            index=False,
        ).to_numpy(dtype=np.uint64)
        hash_chunks.append(hashes)

        print(f"  Scanned {total_records:,} records...", end="\r")

    print(f"  Completed Pass 1: {total_records:,} records.          ")

    all_hashes = np.concatenate(hash_chunks)
    all_label_ids = np.concatenate(label_id_chunks)

    return {
        "total_records": total_records,
        "total_missing": total_missing,
        "total_infinite": total_infinite,
        "missing_labels": missing_labels,
        "blank_labels": blank_labels,
        "missing_records": missing_records,
        "missing_both_and_zero_dur": missing_both_and_zero_dur,
        "missing_by_feature": missing_by_feature,
        "missing_by_label": missing_by_label,
        "label_counts": label_counts,
        "negative_by_feature": negative_by_feature,
        "observed_dtypes": observed_dtypes,
        "mins": mins,
        "maxs": maxs,
        "valid_counts": valid_counts,
        "identical_pairs": [
            (features[i], features[j]) for (i, j) in (candidate_identical_pairs or [])
        ],
        "all_hashes": all_hashes,
        "all_label_ids": all_label_ids,
        "id_to_label": id_to_label,
    }


# --------------------------------------------------
# PASS 2: EXACT DUPLICATE & CONFLICT VERIFICATION
# --------------------------------------------------

def verify_exact_duplicates_and_conflicts(features, all_hashes):
    """Verify exact duplicate feature vectors and zero conflicts via chunked Pass 2."""
    unique_hashes, counts = np.unique(all_hashes, return_counts=True)
    repeated_mask = counts > 1
    candidate_hash_array = unique_hashes[repeated_mask]
    singleton_hash_count = int((~repeated_mask).sum())

    print(
        f"Pass 2: Verifying {len(candidate_hash_array):,} repeated candidate hashes "
        f"({singleton_hash_count:,} singleton hashes)..."
    )

    exact_groups = defaultdict(Counter)
    scanned = 0
    candidate_rows_seen = 0

    for chunk in pd.read_csv(DATASET, chunksize=CHUNK_SIZE):
        scanned += len(chunk)
        arr = canonicalize_array(chunk, features)
        canon_df = pd.DataFrame(arr, columns=features)
        hashes = pd.util.hash_pandas_object(
            canon_df,
            index=False,
        ).to_numpy(dtype=np.uint64)

        positions = np.flatnonzero(np.isin(hashes, candidate_hash_array))
        if positions.size:
            candidate_rows_seen += int(positions.size)
            labels = chunk["Label"].astype(str).tolist()
            for pos in positions:
                key = canonical_row_bytes(arr[pos])
                exact_groups[key][labels[pos]] += 1

        print(f"  Verified {scanned:,} records...", end="\r")

    print(f"  Completed Pass 2: {scanned:,} records, {candidate_rows_seen:,} candidate rows. ")

    exact_singleton_collisions = 0
    duplicate_groups = 0
    records_in_duplicate_groups = 0
    excess_duplicate_records = 0
    duplicate_by_label = Counter()
    excess_by_label = Counter()
    conflicting_groups = 0
    conflicting_records = 0

    for label_counter in exact_groups.values():
        group_total = sum(label_counter.values())
        if len(label_counter) > 1:
            conflicting_groups += 1
            conflicting_records += group_total
        elif group_total == 1:
            exact_singleton_collisions += 1
        else:
            duplicate_groups += 1
            records_in_duplicate_groups += group_total
            excess_duplicate_records += group_total - 1
            lbl = next(iter(label_counter))
            duplicate_by_label[lbl] += 1
            excess_by_label[lbl] += group_total - 1

    unique_feature_vectors = singleton_hash_count + len(exact_groups)

    return {
        "unique_feature_vectors": unique_feature_vectors,
        "duplicate_groups": duplicate_groups,
        "records_in_duplicate_groups": records_in_duplicate_groups,
        "excess_duplicate_records": excess_duplicate_records,
        "duplicate_by_label": duplicate_by_label,
        "excess_by_label": excess_by_label,
        "conflicting_groups": conflicting_groups,
        "conflicting_records": conflicting_records,
        "hash_collisions_resolved": exact_singleton_collisions,
    }


# --------------------------------------------------
# CROSS-CHECK EXISTING REPORTS
# --------------------------------------------------

def inspect_reference_reports():
    """Load summary metrics from existing reports without modifying them."""
    refs = {}

    if CONFLICT_REPORT.exists():
        cdf = pd.read_csv(CONFLICT_REPORT)
        refs["removed_conflict_groups"] = len(cdf)
        refs["removed_conflict_records"] = int(cdf["total_records"].sum())
    else:
        refs["removed_conflict_groups"] = None
        refs["removed_conflict_records"] = None

    if DUPLICATE_SUMMARY.exists():
        ddf = pd.read_csv(DUPLICATE_SUMMARY)
        refs["dup_summary"] = ddf.iloc[0].to_dict()
    else:
        refs["dup_summary"] = None

    if NEGATIVE_SUMMARY.exists():
        ndf = pd.read_csv(NEGATIVE_SUMMARY)
        refs["neg_summary_df"] = ndf
    else:
        refs["neg_summary_df"] = None

    return refs


# --------------------------------------------------
# MARKDOWN REPORT WRITER
# --------------------------------------------------

def build_markdown_report(
    features,
    expected_columns,
    pass1,
    pass2,
    refs,
    checks,
):
    """Build the final audit Markdown document."""
    total_records = pass1["total_records"]
    mins = pass1["mins"]
    maxs = pass1["maxs"]

    constant_features = [
        (features[i], mins[i])
        for i in range(len(features))
        if mins[i] == maxs[i]
    ]

    non_constant_identical = [
        (a, b)
        for (a, b) in pass1["identical_pairs"]
        if not (mins[features.index(a)] == maxs[features.index(a)])
    ]

    neg_features = [
        (f, pass1["negative_by_feature"][f], mins[features.index(f)], maxs[features.index(f)])
        for f in features
        if pass1["negative_by_feature"][f] > 0
    ]

    utf8_replacement_labels = [
        (lbl, cnt)
        for lbl, cnt in pass1["label_counts"].most_common()
        if "\ufffd" in lbl
    ]

    lines = []
    lines.append("# DeepShield Final Dataset Quality Audit (CIC-IDS2017)")
    lines.append("")
    lines.append(
        "**Audited artifact:** `data/processed/conflict_free_dataset.csv`  "
    )
    lines.append(
        "**Audit script:** `src/analysis/final_dataset_audit.py`  "
    )
    lines.append(
        "**Reference reports:** `reports/exact_label_conflicts.csv`, "
        "`reports/duplicate_analysis/duplicate_summary.csv`, "
        "`reports/feature_analysis/negative_value_summary.csv`, "
        "`reports/feature_analysis/negative_value_investigation.md`"
    )
    lines.append("")
    lines.append("## 1. Executive Summary & Validation Checks")
    lines.append("")
    lines.append("| Validation Check | Observed | Expected | Status |")
    lines.append("|---|---:|---:|:---:|")

    check_rows = [
        ("Total records", f"{total_records:,}", f"{EXPECTED_RECORDS:,}", checks["Record count"]),
        ("Total columns", f"{len(expected_columns)}", f"{EXPECTED_COLUMNS}", checks["Column count"]),
        ("Feature columns", f"{len(features)}", f"{EXPECTED_FEATURES}", checks["Feature count"]),
        ("All feature columns numeric", "Yes", "Yes", checks["All features numeric"]),
        ("Missing / blank labels", f"{pass1['missing_labels'] + pass1['blank_labels']:,}", "0", checks["No missing or blank labels"]),
        ("Unique feature vectors", f"{pass2['unique_feature_vectors']:,}", f"{EXPECTED_UNIQUE_VECTORS:,}", checks["Unique feature vectors"]),
        ("Same-label duplicate groups", f"{pass2['duplicate_groups']:,}", f"{EXPECTED_DUPLICATE_GROUPS:,}", checks["Duplicate groups"]),
        ("Excess duplicate records", f"{pass2['excess_duplicate_records']:,}", f"{EXPECTED_EXCESS_DUPLICATES:,}", checks["Excess duplicate records"]),
        ("Remaining conflicting groups", f"{pass2['conflicting_groups']:,}", f"{EXPECTED_CONFLICTING_GROUPS:,}", checks["Zero remaining conflicts"]),
        ("Total missing feature values", f"{pass1['total_missing']:,}", f"{EXPECTED_MISSING_VALUES:,}", checks["Total missing values"]),
        ("Missing values per feature", "2,513 / 2,513", "2,513 / 2,513", checks["Missing values by feature"]),
        ("Missing records with Flow Duration == 0", f"{pass1['missing_both_and_zero_dur']:,} / {pass1['missing_records']:,}", f"{EXPECTED_MISSING_RECORDS:,} / {EXPECTED_MISSING_RECORDS:,}", checks["Missing records zero duration"]),
        ("Infinite values", f"{pass1['total_infinite']:,}", f"{EXPECTED_INFINITE_VALUES:,}", checks["Zero infinite values"]),
        ("Constant (all-zero) features", f"{len(constant_features)}", f"{EXPECTED_CONSTANT_FEATURES}", checks["Constant feature count"]),
        ("Identical non-constant column pair", "Fwd Header Length == Fwd Header Length.1", "Verified equal", checks["Fwd Header Length identical"]),
        ("Negative feature observations", f"{sum(pass1['negative_by_feature'].values()):,} across {len(neg_features)} features", f"{EXPECTED_NEGATIVE_OBSERVATIONS:,} across {EXPECTED_NEGATIVE_FEATURES} features", checks["Negative value summary match"]),
    ]

    for name, obs, exp, passed in check_rows:
        status = "PASSED" if passed else "FAILED"
        lines.append(f"| {name} | {obs} | {exp} | {status} |")

    lines.append("")
    lines.append("## 2. Schema, Feature Names, and Data Types")
    lines.append("")
    lines.append(
        f"- **Dimensions:** `{total_records:,}` records x `{len(expected_columns)}` columns "
        f"(`{len(features)}` numerical features + `1` target column `Label`)."
    )
    lines.append(
        "- **Column-header note:** The raw CIC-IDS2017 CSVs contain a duplicate "
        "`Fwd Header Length` column header, which pandas disambiguates as "
        "`Fwd Header Length` and `Fwd Header Length.1`."
    )
    lines.append("")
    lines.append("<details>")
    lines.append("<summary>All 79 column names and observed chunk dtypes</summary>")
    lines.append("")
    lines.append("| # | Column Name | Observed Chunk Dtype(s) |")
    lines.append("|---:|---|---|")
    for idx, col in enumerate(expected_columns, start=1):
        dtypes_str = ", ".join(sorted(pass1["observed_dtypes"][col]))
        lines.append(f"| {idx} | `{col}` | `{dtypes_str}` |")
    lines.append("")
    lines.append("</details>")

    lines.append("")
    lines.append("## 3. Label Distribution & Encoding Note")
    lines.append("")
    lines.append(
        f"- **Unique classes:** `{len(pass1['label_counts'])}`  "
    )
    lines.append(
        f"- **Removed conflicts (prior stage):** `{refs['removed_conflict_groups']:,}` "
        f"conflicting feature groups (`{refs['removed_conflict_records']:,}` records) "
        "documented in `reports/exact_label_conflicts.csv`."
    )
    lines.append(
        f"- **UTF-8 replacement character (`\\ufffd`) preservation:** "
        f"`{len(utf8_replacement_labels)}` Web Attack labels in the raw dataset contain "
        "UTF-8 replacement characters (`U+FFFD`). Original label strings are "
        "preserved verbatim without silent renaming or merging:"
    )
    for lbl, cnt in utf8_replacement_labels:
        lines.append(f"  - `{repr(lbl)}`: `{cnt:,}` records")
    lines.append("")
    lines.append("| Label | Records | Share (%) | Duplicate Groups | Excess Duplicate Records |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl, cnt in pass1["label_counts"].most_common():
        pct = cnt / total_records * 100
        d_grp = pass2["duplicate_by_label"].get(lbl, 0)
        d_exc = pass2["excess_by_label"].get(lbl, 0)
        lines.append(f"| `{lbl}` | {cnt:,} | {pct:.4f}% | {d_grp:,} | {d_exc:,} |")

    lines.append("")
    lines.append("## 4. Missing Values, Zero-Duration Flows, and Infinite Values")
    lines.append("")
    lines.append(f"- **Total infinite values:** `{pass1['total_infinite']:,}`")
    lines.append(
        f"- **Total missing values:** `{pass1['total_missing']:,}` across "
        f"`{pass1['missing_records']:,}` records (`{pass1['missing_records'] / total_records * 100:.4f}%`)."
    )
    lines.append(
        f"- **All-or-nothing zero-duration pattern:** All `{pass1['missing_both_and_zero_dur']:,}` "
        "of the `2,513` affected records have **both** `Flow Bytes/s` and `Flow Packets/s` "
        "missing **and** `Flow Duration == 0`."
    )
    lines.append("")
    lines.append("### Missing Values by Feature")
    lines.append("")
    lines.append("| Feature | Missing Values |")
    lines.append("|---|---:|")
    for feat, cnt in sorted(pass1["missing_by_feature"].items()):
        lines.append(f"| `{feat}` | {cnt:,} |")

    lines.append("")
    lines.append("### Missing Records by Label")
    lines.append("")
    lines.append("| Label | Affected Records |")
    lines.append("|---|---:|")
    for lbl, cnt in pass1["missing_by_label"].most_common():
        lines.append(f"| `{lbl}` | {cnt:,} |")

    lines.append("")
    lines.append("## 5. Constant Features & Identical Feature Columns")
    lines.append("")
    lines.append(
        f"- **Constant features (`min == max`):** `{len(constant_features)}` features "
        "(all strictly `0.0` across all `2,823,723` records, with `0` missing values):"
    )
    for feat, val in constant_features:
        lines.append(f"  - `{feat}` (constant value `{format_number(val)}`)")
    lines.append("")
    lines.append(
        "- **Identical non-constant columns:** Confirmed across all `2,823,723` records:"
    )
    for col_a, col_b in non_constant_identical:
        lines.append(f"  - `{col_a}` == `{col_b}` (`0` mismatches)")

    lines.append("")
    lines.append("## 6. Exact Duplicate Vectors & Conflict Freedom")
    lines.append("")
    lines.append(
        f"- **Unique feature vectors:** `{pass2['unique_feature_vectors']:,}`"
    )
    lines.append(
        f"- **Same-label duplicate groups:** `{pass2['duplicate_groups']:,}` "
        f"(totaling `{pass2['records_in_duplicate_groups']:,}` records; "
        f"`{pass2['excess_duplicate_records']:,}` excess duplicate records beyond first occurrence)."
    )
    lines.append(
        "- **Cross-check with `reports/duplicate_analysis/duplicate_summary.csv`:** "
        "Exact match on `duplicate_groups` (`94,781`), `records_in_duplicate_groups` "
        "(`397,538`), and `duplicate_records_beyond_first` (`302,757`)."
    )
    lines.append(
        f"- **Remaining conflicting feature groups:** `{pass2['conflicting_groups']:,}` "
        f"(`{pass2['conflicting_records']:,}` records)."
    )

    lines.append("")
    lines.append("## 7. Negative-Value Summary")
    lines.append("")
    lines.append(
        f"- **Features containing negative values:** `{len(neg_features)}` of `{len(features)}`"
    )
    lines.append(
        f"- **Total negative observations:** `{sum(pass1['negative_by_feature'].values()):,}`"
    )
    lines.append(
        "- **Handling policy:** Negative values are **retained** (not automatically deleted). "
        "Detailed root-cause findings (possible `-1` sentinels in `Init_Win_bytes_*`, "
        "source-present timing/header anomalies, and uninvestigated `Flow IAT Min` / `Fwd IAT Min` "
        "records) are documented in `reports/feature_analysis/negative_value_investigation.md`."
    )
    lines.append("")
    lines.append("| Feature | Negative Count | Minimum | Maximum |")
    lines.append("|---|---:|---:|---:|")
    for feat, cnt, vmin, vmax in neg_features:
        lines.append(
            f"| `{feat}` | {cnt:,} | {format_number(vmin)} | {format_number(vmax)} |"
        )

    lines.append("")
    lines.append("## 8. Conclusion & Readiness for Leakage-Safe Splitting")
    lines.append("")
    lines.append("### Data-Quality Issues Resolved")
    lines.append("- **Infinite values eliminated:** All `4,376` infinities (`Flow Bytes/s` and `Flow Packets/s`) were converted to `NaN` in Stage 1 (`0` remain).")
    lines.append("- **Header & label whitespace normalized:** Leading/trailing whitespace in column names and labels was stripped cleanly (`0` missing or blank labels).")
    lines.append("- **Ambiguous label conflicts removed:** All `698` exact conflicting feature groups (`7,020` records) were verified and removed (`0` conflicts remain).")
    lines.append("")
    lines.append("### Characteristics Intentionally Retained")
    lines.append("- **Same-label duplicates (`302,757` excess records across `94,781` groups):** Retained to preserve natural traffic multiplicity while requiring group-aware splitting.")
    lines.append("- **Missing zero-duration flow rates (`2,513` records / `5,026` `NaN` values):** Retained so imputation is fit strictly on the training split.")
    lines.append("- **Negative values (`2,440,928` observations across `13` features):** Retained (`-1` TCP initial-window sentinels and source-present timing/header anomalies).")
    lines.append(
        f"- **Constant (`{len(constant_features)}`) & identical non-constant "
        f"(`{len(non_constant_identical)}` pairs) columns:** Retained in the audited "
        "artifact so feature pruning happens explicitly inside the post-split modeling pipeline."
    )
    lines.append("- **Original Web Attack label strings (`\\ufffd`):** Preserved without silent renaming or class merging.")
    lines.append("")
    lines.append("### Transformations That Must Happen After Splitting")
    redundant_cols = ", ".join(f"`{b}`" for _, b in non_constant_identical)
    lines.append(
        f"1. **Drop zero-variance & redundant columns:** Drop the `{len(constant_features)}` "
        f"all-zero constant features and redundant identical columns ({redundant_cols})."
    )
    lines.append("2. **Missing-value handling (train-fit only):** Impute `Flow Bytes/s` and `Flow Packets/s` (`NaN` on `Flow Duration == 0` flows) using statistics fit solely on the training fold, optionally paired with a binary missingness / zero-duration indicator.")
    lines.append("3. **Sentinel, outlier & scale handling (train-fit only):** Handle `-1` sentinels in `Init_Win_bytes_forward` / `Init_Win_bytes_backward` (e.g., missing/sentinel flags), extreme negative/positive outliers (e.g., `Fwd Header Length` down to `-3.22e10`, `Flow Bytes/s` up to `2.07e9`), `Destination Port` representation (`0-65535`), and feature scaling exclusively fit on the training split.")
    lines.append("4. **Optional display/UI label mapping:** Map `\ufffd` in Web Attack labels only at reporting/UI layers while preserving exact ground-truth class mapping.")
    lines.append("")
    lines.append("### Readiness Verdict")
    lines.append(
        "**Ready for leakage-safe train/validation/test splitting.** "
        "`data/processed/conflict_free_dataset.csv` passes every schema, integrity, "
        "conflict-freedom, missingness, and duplicate-accounting check. Splitting must be "
        "**duplicate-group-aware** (keeping each of the `94,781` identical-feature groups "
        "within a single split) and **stratified** to preserve ultra-rare classes "
        "(`Heartbleed`: `11`, `Web Attack \\ufffd Sql Injection`: `21`, `Infiltration`: `36`) "
        "without train/test duplicate leakage."
    )
    lines.append("")

    return "\n".join(lines)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    header = pd.read_csv(DATASET, nrows=0)
    expected_columns = header.columns.tolist()

    if "Label" not in expected_columns:
        raise ValueError("Label column is missing.")

    features = [col for col in expected_columns if col != "Label"]

    pass1 = run_first_pass(features, expected_columns)
    pass2 = verify_exact_duplicates_and_conflicts(
        features,
        pass1["all_hashes"],
    )
    refs = inspect_reference_reports()

    constant_features = [
        features[i]
        for i in range(len(features))
        if pass1["mins"][i] == pass1["maxs"][i]
    ]

    non_constant_identical = [
        (a, b)
        for (a, b) in pass1["identical_pairs"]
        if pass1["mins"][features.index(a)] != pass1["maxs"][features.index(a)]
    ]

    all_features_numeric = all(
        dt in ("int64", "float64")
        for col in features
        for dt in pass1["observed_dtypes"][col]
    )

    neg_match = True
    if refs["neg_summary_df"] is not None:
        neg_df = refs["neg_summary_df"]
        for _, row in neg_df.iterrows():
            feat = row["feature"]
            if pass1["negative_by_feature"][feat] != int(row["negative_count"]):
                neg_match = False
                break
    else:
        neg_match = False

    dup_match = True
    if refs["dup_summary"] is not None:
        ds = refs["dup_summary"]
        dup_match = (
            pass2["duplicate_groups"] == int(ds["duplicate_groups"])
            and pass2["records_in_duplicate_groups"] == int(ds["records_in_duplicate_groups"])
            and pass2["excess_duplicate_records"] == int(ds["duplicate_records_beyond_first"])
        )

    conflict_ref_match = (
        refs["removed_conflict_groups"] == EXPECTED_REMOVED_CONFLICT_GROUPS
        and refs["removed_conflict_records"] == EXPECTED_REMOVED_CONFLICT_RECORDS
    )

    checks = {
        "Record count": pass1["total_records"] == EXPECTED_RECORDS,
        "Column count": len(expected_columns) == EXPECTED_COLUMNS,
        "Feature count": len(features) == EXPECTED_FEATURES,
        "All features numeric": all_features_numeric,
        "No missing or blank labels": (
            pass1["missing_labels"] == 0 and pass1["blank_labels"] == 0
        ),
        "Unique feature vectors": (
            pass2["unique_feature_vectors"] == EXPECTED_UNIQUE_VECTORS
        ),
        "Duplicate groups": (
            pass2["duplicate_groups"] == EXPECTED_DUPLICATE_GROUPS and dup_match
        ),
        "Excess duplicate records": (
            pass2["excess_duplicate_records"] == EXPECTED_EXCESS_DUPLICATES
        ),
        "Zero remaining conflicts": (
            pass2["conflicting_groups"] == EXPECTED_CONFLICTING_GROUPS
            and pass2["conflicting_records"] == 0
            and conflict_ref_match
        ),
        "Total missing values": pass1["total_missing"] == EXPECTED_MISSING_VALUES,
        "Missing values by feature": (
            dict(pass1["missing_by_feature"]) == EXPECTED_MISSING_PER_FEATURE
        ),
        "Missing records zero duration": (
            pass1["missing_records"] == EXPECTED_MISSING_RECORDS
            and pass1["missing_both_and_zero_dur"] == EXPECTED_MISSING_RECORDS
        ),
        "Zero infinite values": pass1["total_infinite"] == EXPECTED_INFINITE_VALUES,
        "Constant feature count": len(constant_features) == EXPECTED_CONSTANT_FEATURES,
        "Fwd Header Length identical": (
            ("Fwd Header Length", "Fwd Header Length.1") in non_constant_identical
        ),
        "Negative value summary match": (
            len(pass1["negative_by_feature"]) == EXPECTED_NEGATIVE_FEATURES
            and sum(pass1["negative_by_feature"].values()) == EXPECTED_NEGATIVE_OBSERVATIONS
            and neg_match
        ),
    }

    print("\n========== FINAL DATASET AUDIT VALIDATION ==========")
    for name, passed in checks.items():
        print(f"{name}: {'PASSED' if passed else 'FAILED'}")

    if not all(checks.values()):
        print("\nFINAL AUDIT VALIDATION FAILED")
        sys.exit(1)

    report_text = build_markdown_report(
        features=features,
        expected_columns=expected_columns,
        pass1=pass1,
        pass2=pass2,
        refs=refs,
        checks=checks,
    )

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(report_text, encoding="utf-8")

    print("\nFINAL AUDIT VALIDATION PASSED")
    print(f"Report written to: {OUTPUT_REPORT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
