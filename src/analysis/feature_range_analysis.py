
"""Analyze CIC-IDS2017 feature ranges in memory-efficient chunks."""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "data/processed/cleaned_dataset.csv"

CHUNK_SIZE = 50_000

EXPECTED_FEATURES = 78
EXPECTED_RECORDS = 2_830_743

SAMPLE_SIZE = 100_000
RANDOM_SEED = 42


# --------------------------------------------------
# ANALYSIS
# --------------------------------------------------

def main():

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    header = pd.read_csv(DATASET, nrows=0)

    if "Label" not in header.columns:
        raise ValueError("Label column missing.")

    features = [
        col for col in header.columns
        if col != "Label"
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"found {len(features)}."
        )

    minimum = {col: np.inf for col in features}
    maximum = {col: -np.inf for col in features}

    missing = {col: 0 for col in features}
    valid = {col: 0 for col in features}
    infinite = {col: 0 for col in features}
    invalid = {col: 0 for col in features}

    samples = {col: [] for col in features}
    seen_count = {col: 0 for col in features}

    total_records = 0

    rng = np.random.default_rng(RANDOM_SEED)

    print("Starting feature range analysis...\n")

    # --------------------------------------------------
    # CHUNK PROCESSING
    # --------------------------------------------------

    for chunk in pd.read_csv(
        DATASET,
        chunksize=CHUNK_SIZE
    ):

        if chunk.columns.tolist() != header.columns.tolist():
            raise ValueError(
                "Dataset schema changed during analysis."
            )

        total_records += len(chunk)

        for col in features:

            original = chunk[col]

            values = pd.to_numeric(
                original,
                errors="coerce"
            )

            invalid_mask = original.notna() & values.isna()

            invalid[col] += int(invalid_mask.sum())

            if invalid_mask.any():
                raise ValueError(
                    f"Invalid numeric values found in {col}."
                )

            array = values.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
                copy=True
            )

            infinite_mask = np.isinf(array)

            infinite[col] += int(infinite_mask.sum())

            array[infinite_mask] = np.nan

            missing[col] += int(np.isnan(array).sum())

            finite = array[np.isfinite(array)]

            valid[col] += len(finite)

            if len(finite) == 0:
                continue

            minimum[col] = min(
                minimum[col],
                float(finite.min())
            )

            maximum[col] = max(
                maximum[col],
                float(finite.max())
            )

            # Reservoir sampling:
            # Keep a uniformly random sample of at most SAMPLE_SIZE.
            current = samples[col]

            for value in finite:

                seen_count[col] += 1

                if len(current) < SAMPLE_SIZE:
                    current.append(float(value))

                else:
                    index = rng.integers(seen_count[col])

                    if index < SAMPLE_SIZE:
                        current[index] = float(value)

        print(
            f"Processed records: {total_records:,}",
            end="\r"
        )

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if total_records != EXPECTED_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_RECORDS:,} records, "
            f"processed {total_records:,}."
        )

    if sum(invalid.values()) != 0:
        raise RuntimeError(
            "Invalid numeric values were found."
        )

    print("\n\n========== FEATURE ANALYSIS ==========")

    constant = []
    all_missing = []

    for col in features:

        print(f"\nFeature: {col}")

        if valid[col] == 0:

            all_missing.append(col)

            print("  No finite values available.")

        else:

            low = minimum[col]
            high = maximum[col]

            if low == high:
                constant.append(col)

            sample = np.asarray(samples[col])

            p25, median, p75, p95, p99 = np.percentile(
                sample,
                [25, 50, 75, 95, 99]
            )

            print(f"  Minimum : {low}")
            print(f"  Maximum : {high}")
            print(f"  25th percentile (sample): {p25}")
            print(f"  Median (sample)         : {median}")
            print(f"  75th percentile (sample): {p75}")
            print(f"  95th percentile (sample): {p95}")
            print(f"  99th percentile (sample): {p99}")

        print(f"  Valid   : {valid[col]:,}")
        print(f"  Missing : {missing[col]:,}")
        print(f"  Infinite: {infinite[col]:,}")

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== SUMMARY ==========")

    print("Records processed:", f"{total_records:,}")
    print("Total features:", len(features))
    print("Constant features:", len(constant))
    print("All-missing features:", len(all_missing))
    print("Invalid numeric values:", f"{sum(invalid.values()):,}")

    if constant:
        print("\nConstant feature candidates:")

        for col in constant:
            print("-", col)

    if all_missing:
        print("\nAll-missing features:")

        for col in all_missing:
            print("-", col)

    print("\nFeature range analysis completed.")


if __name__ == "__main__":
    main()
