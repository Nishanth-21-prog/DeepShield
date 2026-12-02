
"""Independently validate the conflict-free CIC-IDS2017 dataset."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"
REPORT = PROJECT_ROOT / "reports/exact_label_conflicts.csv"

EXPECTED_RECORDS = 2_823_723
EXPECTED_GROUPS = 698
EXPECTED_REMOVALS = 7_020
EXPECTED_MISSING_VALUES = 5_026

EXPECTED_MISSING_PER_FEATURE = {
    "Flow Bytes/s": 2_513,
    "Flow Packets/s": 2_513,
}

CHUNK_SIZE = 50_000

METADATA = {
    "feature_hash",
    "total_records",
    "number_of_labels",
    "labels",
}


def normalize_features(df, features):
    result = df[features].copy()

    for column in features:
        result[column] = pd.to_numeric(
            result[column], errors="raise"
        ).astype("float64")

    result.replace([np.inf, -np.inf], np.nan, inplace=True)

    return result


def row_key(values):
    return tuple(
        None if not np.isfinite(value) else float(value)
        for value in values
    )


def main():

    if not DATASET.exists() or not REPORT.exists():
        raise FileNotFoundError(
            "Conflict-free dataset or conflict report missing."
        )

    print("Loading conflict report...")

    report = pd.read_csv(REPORT)

    features = [
        column for column in report.columns
        if column not in METADATA
    ]

    if len(features) != 78:
        raise ValueError(
            f"Expected 78 features, found {len(features)}."
        )

    if len(report) != EXPECTED_GROUPS:
        raise ValueError("Unexpected number of conflict groups.")

    header = pd.read_csv(DATASET, nrows=0)

    if list(header.columns) != features + ["Label"]:
        raise ValueError("Dataset schema does not match conflict report.")

    normalized_report = normalize_features(report, features)

    expected_keys = {}

    for values, count in zip(
        normalized_report.itertuples(index=False, name=None),
        report["total_records"]
    ):
        key = row_key(values)

        if key in expected_keys:
            raise ValueError("Duplicate feature groups in report.")

        expected_keys[key] = int(count)

    if sum(expected_keys.values()) != EXPECTED_REMOVALS:
        raise ValueError("Unexpected conflict record total.")

    target_hashes = set(
        pd.util.hash_pandas_object(
            normalized_report,
            index=False
        ).astype("uint64")
    )

    print(f"Conflict groups to check: {len(expected_keys)}")
    print("\nScanning conflict-free dataset...")

    total_records = 0
    total_missing = 0
    total_infinite = 0
    missing_labels = 0
    blank_labels = 0

    missing_by_feature = Counter()
    label_counts = Counter()
    remaining_conflicts = Counter()

    for chunk in pd.read_csv(DATASET, chunksize=CHUNK_SIZE):

        total_records += len(chunk)

        missing_by_feature.update(
            chunk.isna().sum().to_dict()
        )

        total_missing += int(chunk.isna().sum().sum())

        numeric = chunk.select_dtypes(include=[np.number])

        total_infinite += int(
            np.isinf(numeric.to_numpy()).sum()
        )

        labels = chunk["Label"].astype("string")

        missing_labels += int(labels.isna().sum())

        blank_labels += int(
            labels.str.strip().eq("").fillna(False).sum()
        )

        label_counts.update(
            labels.dropna().value_counts().to_dict()
        )

        normalized = normalize_features(chunk, features)

        hashes = pd.util.hash_pandas_object(
            normalized,
            index=False
        ).astype("uint64")

        candidates = np.flatnonzero(
            hashes.isin(target_hashes).to_numpy()
        )

        for position in candidates:

            key = row_key(
                normalized.iloc[position].to_numpy()
            )

            if key in expected_keys:
                remaining_conflicts[key] += 1

        print(
            f"Scanned: {total_records:,}",
            end="\r"
        )

    print("\n\n========== VALIDATION REPORT ==========")

    print(f"Total records: {total_records:,}")
    print(f"Expected records: {EXPECTED_RECORDS:,}")
    print(f"Columns: {len(header.columns)}")
    print(f"Missing values: {total_missing:,}")
    print(f"Infinite values: {total_infinite:,}")
    print(f"Missing labels: {missing_labels:,}")
    print(f"Blank labels: {blank_labels:,}")

    print("\nMissing values by feature:")

    for feature, expected in EXPECTED_MISSING_PER_FEATURE.items():
        actual = missing_by_feature[feature]
        print(f"{feature}: {actual:,} (expected {expected:,})")

    print("\nRemaining conflicting records:", sum(remaining_conflicts.values()))
    print("Remaining conflicting groups:", len(remaining_conflicts))

    print("\nClass distribution:")

    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count:,}")

    checks = {
        "Record count": total_records == EXPECTED_RECORDS,
        "Column count": len(header.columns) == 79,
        "Total missing values": total_missing == EXPECTED_MISSING_VALUES,
        "Missing feature values": all(
            missing_by_feature[feature] == expected
            for feature, expected in EXPECTED_MISSING_PER_FEATURE.items()
        ),
        "Infinite values": total_infinite == 0,
        "Missing labels": missing_labels == 0,
        "Blank labels": blank_labels == 0,
        "Conflicting records removed": not remaining_conflicts,
    }

    print("\n========== VALIDATION CHECKS ==========")

    for check, passed in checks.items():
        print(f"{check}: {'PASSED' if passed else 'FAILED'}")

    if not all(checks.values()):
        print("\nVALIDATION FAILED")
        sys.exit(1)

    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    main()
