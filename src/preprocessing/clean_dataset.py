
"""Stage 1: Safely clean and validate CIC-IDS2017 CSV files."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = (
    PROJECT_ROOT
    / "data/raw/CIC-IDS2017/MachineLearningCSV/MachineLearningCVE"
)

PROCESSED_DATA_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_FILE = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
TEMP_FILE = PROCESSED_DATA_DIR / "cleaned_dataset.tmp"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 50_000

EXPECTED_FILES = 8
EXPECTED_RECORDS = 2_830_743
EXPECTED_FEATURES = 78
EXPECTED_COLUMNS = 79

EXPECTED_MISSING_VALUES = 5_734

EXPECTED_MISSING_PER_FEATURE = {
    "Flow Bytes/s": 2_867,
    "Flow Packets/s": 2_867,
}


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_dataset():

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if len(csv_files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} raw CSV files, "
            f"found {len(csv_files)}."
        )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TEMP_FILE.exists():
        raise FileExistsError(
            f"Temporary file already exists: {TEMP_FILE}\n"
            "Inspect it before running the cleaner again."
        )

    expected_columns = None

    total_rows = 0
    total_infinities = 0
    total_invalid_values = 0
    total_missing = 0

    missing_by_feature = Counter()

    missing_labels = 0
    blank_labels = 0

    first_chunk = True

    print("Starting DeepShield Stage 1 cleaning...\n")

    try:

        # --------------------------------------------------
        # PROCESS EACH RAW CSV
        # --------------------------------------------------

        for csv_file in csv_files:

            print(f"Processing: {csv_file.name}")

            header = pd.read_csv(
                csv_file,
                nrows=0
            )

            columns = header.columns.str.strip().tolist()

            if len(columns) != len(set(columns)):
                raise ValueError(
                    f"Duplicate column names in {csv_file.name}."
                )

            if len(columns) != EXPECTED_COLUMNS:
                raise ValueError(
                    f"Expected {EXPECTED_COLUMNS} columns in "
                    f"{csv_file.name}, found {len(columns)}."
                )

            if "Label" not in columns:
                raise ValueError(
                    f"Label column missing in {csv_file.name}."
                )

            if expected_columns is None:
                expected_columns = columns

            elif columns != expected_columns:
                raise ValueError(
                    f"Schema mismatch in {csv_file.name}."
                )

            feature_columns = [
                column for column in columns
                if column != "Label"
            ]

            if len(feature_columns) != EXPECTED_FEATURES:
                raise ValueError(
                    f"Expected {EXPECTED_FEATURES} features, "
                    f"found {len(feature_columns)}."
                )

            # --------------------------------------------------
            # CHUNK PROCESSING
            # --------------------------------------------------

            for chunk in pd.read_csv(
                csv_file,
                chunksize=CHUNK_SIZE
            ):

                chunk.columns = chunk.columns.str.strip()

                if chunk.columns.tolist() != expected_columns:
                    raise ValueError(
                        f"Chunk schema mismatch in {csv_file.name}."
                    )

                # Normalize labels.
                chunk["Label"] = (
                    chunk["Label"]
                    .astype("string")
                    .str.strip()
                )

                missing_labels += int(
                    chunk["Label"].isna().sum()
                )

                blank_labels += int(
                    chunk["Label"]
                    .str.strip()
                    .eq("")
                    .fillna(False)
                    .sum()
                )

                # Convert feature columns to numeric.
                original_features = chunk[feature_columns]

                numeric = original_features.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                # Identify invalid values separately from genuine
                # missing values.
                invalid_mask = (
                    original_features.notna()
                    & numeric.isna()
                )

                total_invalid_values += int(
                    invalid_mask.sum().sum()
                )

                # Count infinities before replacing them.
                numeric_array = numeric.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan
                )

                total_infinities += int(
                    np.isinf(numeric_array).sum()
                )

                # Replace positive and negative infinity with NaN.
                numeric = numeric.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                chunk[feature_columns] = numeric

                # Count remaining missing feature values.
                missing_by_feature.update(
                    numeric.isna().sum().to_dict()
                )

                total_missing += int(
                    numeric.isna().sum().sum()
                )

                # Write cleaned chunk to temporary output.
                chunk.to_csv(
                    TEMP_FILE,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False
                )

                first_chunk = False
                total_rows += len(chunk)

            print(f"Completed: {csv_file.name}")

        # --------------------------------------------------
        # VALIDATION
        # --------------------------------------------------

        if first_chunk:
            raise RuntimeError("No records were processed.")

        print("\n========== CLEANING VALIDATION ==========")

        print(f"Files processed: {len(csv_files)}")
        print(f"Records processed: {total_rows:,}")
        print(f"Infinite values converted: {total_infinities:,}")
        print(f"Invalid numeric values: {total_invalid_values:,}")
        print(f"Missing feature values: {total_missing:,}")
        print(f"Missing labels: {missing_labels:,}")
        print(f"Blank labels: {blank_labels:,}")

        checks = {
            "Record count":
                total_rows == EXPECTED_RECORDS,

            "Feature count":
                len(feature_columns) == EXPECTED_FEATURES,

            "Missing values":
                total_missing == EXPECTED_MISSING_VALUES,

            "Missing values by feature":
                all(
                    missing_by_feature[feature] == expected
                    for feature, expected
                    in EXPECTED_MISSING_PER_FEATURE.items()
                ),

            "Invalid numeric values":
                total_invalid_values == 0,

            "Missing labels":
                missing_labels == 0,

            "Blank labels":
                blank_labels == 0,
        }

        for name, passed in checks.items():
            print(
                f"{name}: "
                f"{'PASSED' if passed else 'FAILED'}"
            )

        if not all(checks.values()):
            raise RuntimeError(
                "Cleaning validation failed. "
                "Existing output was not replaced."
            )

        # --------------------------------------------------
        # FINALIZE OUTPUT
        # --------------------------------------------------

        TEMP_FILE.replace(OUTPUT_FILE)

        print("\nCLEANING VALIDATION PASSED")
        print(f"Final dataset: {OUTPUT_FILE}")
        print("Duplicates removed: 0")

    except Exception:
        TEMP_FILE.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    clean_dataset()
