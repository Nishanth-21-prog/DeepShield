import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

INPUT = Path("data/processed/cleaned_dataset.csv")
REPORT = Path("reports/exact_label_conflicts.csv")
OUTPUT = Path("data/processed/conflict_free_dataset.csv")
TEMP = Path("data/processed/conflict_free_dataset.tmp")

CHUNK_SIZE = 50_000
EXPECTED_GROUPS = 698
EXPECTED_REMOVALS = 7_020
EXPECTED_RECORDS = 2_830_743

METADATA = {
    "feature_hash", "total_records",
    "number_of_labels", "labels"
}


def normalize_features(df, features):
    result = df[features].copy()

    for col in features:
        result[col] = pd.to_numeric(
            result[col], errors="raise"
        ).astype("float64")

    result.replace([np.inf, -np.inf], np.nan, inplace=True)
    return result


def row_key(values):
    return tuple(
        None if not np.isfinite(value) else float(value)
        for value in values
    )


def main():
    if not INPUT.exists() or not REPORT.exists():
        raise FileNotFoundError("Input dataset or conflict report missing.")

    if OUTPUT.exists() or TEMP.exists():
        raise FileExistsError(
            "Output or temporary file already exists. "
            "Inspect it before proceeding."
        )

    print("Loading verified conflict report...")

    report = pd.read_csv(REPORT)

    features = [
        col for col in report.columns
        if col not in METADATA
    ]

    if len(features) != 78:
        raise ValueError(f"Expected 78 features, found {len(features)}")

    header = pd.read_csv(INPUT, nrows=0)

    if features != list(header.columns.drop("Label")):
        raise ValueError("Feature names or ordering do not match.")

    if len(report) != EXPECTED_GROUPS:
        raise ValueError("Unexpected number of conflict groups.")

    expected_counts = {}

    normalized_report = normalize_features(report, features)

    for values, count in zip(
        normalized_report.itertuples(index=False, name=None),
        report["total_records"]
    ):
        key = row_key(values)

        if key in expected_counts:
            raise ValueError("Duplicate feature groups in conflict report.")

        expected_counts[key] = int(count)

    if sum(expected_counts.values()) != EXPECTED_REMOVALS:
        raise ValueError("Conflict report record total is incorrect.")

    target_hashes = set(
        pd.util.hash_pandas_object(
            normalized_report, index=False
        ).tolist()
    )

    print(f"Verified conflict groups: {len(expected_counts)}")
    print(f"Expected removals: {EXPECTED_REMOVALS:,}")
    print("\nScanning cleaned dataset...")

    removed_per_group = Counter()
    total_records = 0
    removed_records = 0

    try:
        for chunk in pd.read_csv(INPUT, chunksize=CHUNK_SIZE):
            total_records += len(chunk)

            normalized = normalize_features(chunk, features)

            hashes = pd.util.hash_pandas_object(
                normalized, index=False
            )

            candidates = np.flatnonzero(
                hashes.isin(target_hashes).to_numpy()
            )

            drop_mask = np.zeros(len(chunk), dtype=bool)

            for position in candidates:
                key = row_key(
                    normalized.iloc[position].to_numpy()
                )

                # Hash matches are only candidates.
                # Exact feature matching is mandatory.
                if key in expected_counts:
                    drop_mask[position] = True
                    removed_per_group[key] += 1

            count = int(drop_mask.sum())
            removed_records += count

            chunk.loc[~drop_mask].to_csv(
                TEMP,
                mode="a",
                header=not TEMP.exists(),
                index=False
            )

            print(
                f"Scanned: {total_records:,} | "
                f"Removed: {removed_records:,}",
                end="\r"
            )

        print("\n\n========== VALIDATION ==========")

        missing_groups = set(expected_counts) - set(removed_per_group)

        incorrect_groups = {
            key: (expected_counts[key], removed_per_group[key])
            for key in expected_counts
            if expected_counts[key] != removed_per_group[key]
        }

        print("Records scanned:", f"{total_records:,}")
        print("Records removed:", f"{removed_records:,}")
        print("Remaining records:", f"{total_records - removed_records:,}")
        print("Matched groups:", len(removed_per_group))
        print("Missing groups:", len(missing_groups))
        print("Incorrect group counts:", len(incorrect_groups))

        if (
            total_records != EXPECTED_RECORDS
            or removed_records != EXPECTED_REMOVALS
            or len(removed_per_group) != EXPECTED_GROUPS
            or missing_groups
            or incorrect_groups
        ):
            raise RuntimeError("Validation failed. Output not finalized.")

        os.replace(TEMP, OUTPUT)

        print("\nVALIDATION PASSED")
        print("Final dataset:", OUTPUT)

    except Exception:
        TEMP.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
