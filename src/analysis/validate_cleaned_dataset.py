
"""Validate the cleaned CIC-IDS2017 dataset."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = PROJECT_ROOT / "data/processed/cleaned_dataset.csv"

EXPECTED_RECORDS = 2_830_743
EXPECTED_MISSING_VALUES = 5_734
EXPECTED_MISSING_PER_FEATURE = {
    "Flow Bytes/s": 2_867,
    "Flow Packets/s": 2_867,
}

CHUNK_SIZE = 50_000


def main():

    if not DATASET.exists():
        print(f"Dataset not found: {DATASET}")
        sys.exit(1)

    total_records = 0
    total_missing = 0
    total_infinite = 0
    missing_labels = 0
    blank_labels = 0

    missing_by_feature = Counter()
    label_counts = Counter()

    print("Starting cleaned dataset validation...\n")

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

        label_col = next(
            (
                column for column in chunk.columns
                if column.strip().lower() == "label"
            ),
            None
        )

        if label_col is None:
            print("ERROR: Label column not found.")
            sys.exit(1)

        labels = chunk[label_col].astype("string")

        missing_labels += int(labels.isna().sum())

        blank_labels += int(
            labels.str.strip().eq("").fillna(False).sum()
        )

        label_counts.update(
            labels.dropna().value_counts().to_dict()
        )

        print(
            f"Validated {total_records:,} records",
            end="\r"
        )

    print("\n\n========== VALIDATION REPORT ==========")

    print(f"Total records       : {total_records:,}")
    print(f"Expected records    : {EXPECTED_RECORDS:,}")
    print(f"Missing values      : {total_missing:,}")
    print(f"Expected missing    : {EXPECTED_MISSING_VALUES:,}")
    print(f"Infinite values     : {total_infinite:,}")
    print(f"Missing labels      : {missing_labels:,}")
    print(f"Blank labels        : {blank_labels:,}")

    print("\nMissing values by feature:")
    for feature, expected in EXPECTED_MISSING_PER_FEATURE.items():
        actual = missing_by_feature[feature]
        print(f"{feature}: {actual:,} (expected {expected:,})")

    print("\nClass distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count:,}")

    checks = {
        "Record count": total_records == EXPECTED_RECORDS,
        "Total missing values": total_missing == EXPECTED_MISSING_VALUES,
        "Missing feature values": all(
            missing_by_feature[feature] == expected
            for feature, expected in EXPECTED_MISSING_PER_FEATURE.items()
        ),
        "Infinite values": total_infinite == 0,
        "Missing labels": missing_labels == 0,
        "Blank labels": blank_labels == 0,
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
