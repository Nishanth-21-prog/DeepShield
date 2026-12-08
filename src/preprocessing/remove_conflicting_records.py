
"""Remove verified CIC-IDS2017 label-conflict groups safely."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT = PROJECT_ROOT / "data/processed/cleaned_dataset.csv"
REPORT = PROJECT_ROOT / "reports/exact_label_conflicts.csv"
OUTPUT = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"
TEMP = PROJECT_ROOT / "data/processed/conflict_free_dataset.tmp"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 50_000

EXPECTED_GROUPS = 698
EXPECTED_REMOVALS = 7_020
EXPECTED_RECORDS = 2_830_743
EXPECTED_REMAINING = 2_823_723
EXPECTED_FEATURES = 78
EXPECTED_COLUMNS = 79

METADATA = {
    "feature_hash",
    "total_records",
    "number_of_labels",
    "labels",
}


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_features(df, features):
    result = df[features].copy()

    for col in features:
        result[col] = pd.to_numeric(
            result[col],
            errors="raise"
        ).astype("float64")

    result.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    return result


def row_key(values):
    return tuple(
        None if not np.isfinite(value) else float(value)
        for value in values
    )


# --------------------------------------------------
# REPORT VALIDATION
# --------------------------------------------------

def load_verified_conflicts():

    print("Loading verified conflict report...")

    report = pd.read_csv(REPORT)

    required_metadata = METADATA

    missing_metadata = required_metadata - set(report.columns)

    if missing_metadata:
        raise ValueError(
            f"Missing report metadata columns: {sorted(missing_metadata)}"
        )

    features = [
        col for col in report.columns
        if col not in METADATA
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"found {len(features)}."
        )

    if len(report) != EXPECTED_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_GROUPS} conflict groups, "
            f"found {len(report)}."
        )

    # Validate metadata types and values.
    for column in ("total_records", "number_of_labels"):
        report[column] = pd.to_numeric(
            report[column],
            errors="raise"
        )

        if report[column].isna().any():
            raise ValueError(
                f"Missing values found in {column}."
            )

        if not np.isfinite(report[column]).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if not report[column].eq(
            report[column].astype("int64")
        ).all():
            raise ValueError(
                f"Non-integer values found in {column}."
            )

        report[column] = report[column].astype("int64")

    if (report["total_records"] <= 0).any():
        raise ValueError(
            "Every conflict group must have a positive record count."
        )

    if not report["number_of_labels"].eq(2).all():
        raise ValueError(
            "Every conflict group must contain exactly two labels."
        )

    if report["labels"].isna().any():
        raise ValueError("Missing labels metadata found.")

    for index, value in report["labels"].items():

        labels = [
            label.strip()
            for label in str(value).split("|")
        ]

        if (
            len(labels) != 2
            or not all(labels)
            or len(set(labels)) != 2
        ):
            raise ValueError(
                f"Invalid labels metadata at report row {index}: {value}"
            )

    normalized_report = normalize_features(
        report,
        features
    )

    expected_counts = {}

    for values, count in zip(
        normalized_report.itertuples(
            index=False,
            name=None
        ),
        report["total_records"]
    ):

        key = row_key(values)

        if key in expected_counts:
            raise ValueError(
                "Duplicate feature groups found in conflict report."
            )

        expected_counts[key] = int(count)

    if sum(expected_counts.values()) != EXPECTED_REMOVALS:
        raise ValueError(
            "Conflict report record total is incorrect."
        )

    target_hashes = set(
        pd.util.hash_pandas_object(
            normalized_report,
            index=False
        ).tolist()
    )

    return features, expected_counts, target_hashes


# --------------------------------------------------
# MAIN PROCESS
# --------------------------------------------------

def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    if not REPORT.exists():
        raise FileNotFoundError(REPORT)

    if OUTPUT.exists() or TEMP.exists():
        raise FileExistsError(
            "Output or temporary file already exists.\n"
            "Inspect existing files before proceeding."
        )

    features, expected_counts, target_hashes = (
        load_verified_conflicts()
    )

    # Validate the complete input schema.
    header = pd.read_csv(INPUT, nrows=0)

    input_columns = header.columns.tolist()

    if len(input_columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} input columns, "
            f"found {len(input_columns)}."
        )

    if input_columns.count("Label") != 1:
        raise ValueError(
            "Input must contain exactly one Label column."
        )

    input_features = [
        column for column in input_columns
        if column != "Label"
    ]

    if input_features != features:
        raise ValueError(
            "Input feature names or ordering do not match the report."
        )

    print(f"Verified conflict groups: {len(expected_counts)}")
    print(f"Expected removals: {EXPECTED_REMOVALS:,}")
    print(f"Expected remaining records: {EXPECTED_REMAINING:,}")

    print("\nScanning cleaned dataset...")

    removed_per_group = Counter()

    total_records = 0
    removed_records = 0

    try:

        for chunk in pd.read_csv(
            INPUT,
            chunksize=CHUNK_SIZE
        ):

            if chunk.columns.tolist() != input_columns:
                raise ValueError(
                    "Input chunk schema changed during processing."
                )

            total_records += len(chunk)

            normalized = normalize_features(
                chunk,
                features
            )

            hashes = pd.util.hash_pandas_object(
                normalized,
                index=False
            )

            candidates = np.flatnonzero(
                hashes.isin(target_hashes).to_numpy()
            )

            drop_mask = np.zeros(
                len(chunk),
                dtype=bool
            )

            for position in candidates:

                key = row_key(
                    normalized.iloc[position].to_numpy()
                )

                # Hash matches only identify candidates.
                # Exact normalized feature matching is mandatory.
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

        remaining_records = total_records - removed_records

        missing_groups = (
            set(expected_counts) - set(removed_per_group)
        )

        incorrect_groups = {
            key: (
                expected_counts[key],
                removed_per_group[key]
            )
            for key in expected_counts
            if expected_counts[key] != removed_per_group[key]
        }

        checks = {
            "Input record count":
                total_records == EXPECTED_RECORDS,

            "Removed record count":
                removed_records == EXPECTED_REMOVALS,

            "Remaining record count":
                remaining_records == EXPECTED_REMAINING,

            "Matched conflict groups":
                len(removed_per_group) == EXPECTED_GROUPS,

            "All conflict groups found":
                not missing_groups,

            "All group counts correct":
                not incorrect_groups,

            "Temporary output exists":
                TEMP.exists(),
        }

        print(f"Records scanned: {total_records:,}")
        print(f"Records removed: {removed_records:,}")
        print(f"Remaining records: {remaining_records:,}")
        print(f"Matched groups: {len(removed_per_group)}")
        print(f"Missing groups: {len(missing_groups)}")
        print(f"Incorrect group counts: {len(incorrect_groups)}")

        for name, passed in checks.items():
            print(
                f"{name}: "
                f"{'PASSED' if passed else 'FAILED'}"
            )

        if not all(checks.values()):
            raise RuntimeError(
                "Validation failed. Output was not finalized."
            )

        TEMP.replace(OUTPUT)

        print("\nVALIDATION PASSED")
        print(f"Final dataset: {OUTPUT}")

    except Exception:
        TEMP.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
