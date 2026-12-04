
"""Analyze negative feature values in the conflict-free CIC-IDS2017 dataset."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"

REPORT_DIR = PROJECT_ROOT / "reports/feature_analysis"

SUMMARY_REPORT = REPORT_DIR / "negative_value_summary.csv"
LABEL_REPORT = REPORT_DIR / "negative_values_by_label.csv"
EXTREMES_REPORT = REPORT_DIR / "negative_value_extremes.csv"

CHUNK_SIZE = 50_000

EXPECTED_FEATURES = 78
EXPECTED_RECORDS = 2_823_723
EXPECTED_COLUMNS = 79

LABEL_COLUMN = "Label"


# --------------------------------------------------
# AGGREGATION HELPERS
# --------------------------------------------------

def create_feature_stats():
    return {
        "negative_count": 0,
        "affected_records": 0,
        "valid_count": 0,
        "missing_count": 0,
        "infinite_count": 0,
        "minimum_negative": np.nan,
        "maximum_negative": np.nan,
    }


def update_extremes(stats, negative_values):
    """Update minimum and maximum negative values."""

    if len(negative_values) == 0:
        return

    minimum = float(negative_values.min())
    maximum = float(negative_values.max())

    if np.isnan(stats["minimum_negative"]):
        stats["minimum_negative"] = minimum
        stats["maximum_negative"] = maximum
    else:
        stats["minimum_negative"] = min(
            stats["minimum_negative"], minimum
        )
        stats["maximum_negative"] = max(
            stats["maximum_negative"], maximum
        )


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    print("Loading dataset schema...")

    header = pd.read_csv(
        DATASET,
        nrows=0,
        keep_default_na=False
    )

    if len(header.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} columns, "
            f"found {len(header.columns)}."
        )

    if LABEL_COLUMN not in header.columns:
        raise ValueError("Label column missing.")

    features = [
        column for column in header.columns
        if column != LABEL_COLUMN
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"found {len(features)}."
        )

    overall_stats = {
        feature: create_feature_stats()
        for feature in features
    }

    label_stats = defaultdict(create_feature_stats)
    label_record_counts = defaultdict(int)

    total_records = 0

    print("Starting negative-value analysis...\n")

    # --------------------------------------------------
    # CHUNK PROCESSING
    # --------------------------------------------------

    for chunk in pd.read_csv(
        DATASET,
        chunksize=CHUNK_SIZE,
        keep_default_na=False,
        na_values=[""]
    ):

        if chunk.columns.tolist() != header.columns.tolist():
            raise ValueError(
                "Dataset schema changed during analysis."
            )

        total_records += len(chunk)

        labels = chunk[LABEL_COLUMN].astype("string")

        if (
            labels.isna().any()
            or labels.str.strip().eq("").any()
        ):
            raise ValueError(
                "Missing or blank labels detected."
            )

        # Accumulate label counts across chunks.
        for label, count in labels.value_counts().items():
            label_record_counts[str(label)] += int(count)

        label_codes, unique_labels = pd.factorize(
            labels,
            sort=False
        )

        number_of_labels = len(unique_labels)

        # Process every numerical feature.
        for feature in features:

            original = chunk[feature]

            # Treat blank and whitespace-only fields as missing.
            blank_mask = (
                original.astype("string").str.strip().eq("")
            )

            normalized = original.mask(
                blank_mask,
                np.nan
            )

            values = pd.to_numeric(
                normalized,
                errors="raise"
            )

            array = values.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
                copy=True
            )

            finite_mask = np.isfinite(array)
            missing_mask = np.isnan(array)
            infinite_mask = np.isinf(array)
            negative_mask = finite_mask & (array < 0)

            negative_values = array[negative_mask]

            overall = overall_stats[feature]

            # Overall feature statistics.
            overall["valid_count"] += int(
                finite_mask.sum()
            )
            overall["missing_count"] += int(
                missing_mask.sum()
            )
            overall["infinite_count"] += int(
                infinite_mask.sum()
            )
            overall["negative_count"] += len(
                negative_values
            )
            overall["affected_records"] += int(
                negative_mask.sum()
            )

            update_extremes(
                overall,
                negative_values
            )

            # Aggregate statistics by attack label.
            valid_counts = np.bincount(
                label_codes,
                weights=finite_mask.astype(np.int64),
                minlength=number_of_labels
            )

            missing_counts = np.bincount(
                label_codes,
                weights=missing_mask.astype(np.int64),
                minlength=number_of_labels
            )

            infinite_counts = np.bincount(
                label_codes,
                weights=infinite_mask.astype(np.int64),
                minlength=number_of_labels
            )

            negative_counts = np.bincount(
                label_codes,
                weights=negative_mask.astype(np.int64),
                minlength=number_of_labels
            )

            for code, label in enumerate(unique_labels):

                stats = label_stats[(feature, str(label))]

                stats["valid_count"] += int(
                    valid_counts[code]
                )
                stats["missing_count"] += int(
                    missing_counts[code]
                )
                stats["infinite_count"] += int(
                    infinite_counts[code]
                )
                stats["negative_count"] += int(
                    negative_counts[code]
                )
                stats["affected_records"] += int(
                    negative_counts[code]
                )

                if negative_counts[code] > 0:

                    label_mask = (
                        (label_codes == code)
                        & negative_mask
                    )

                    label_negative_values = array[label_mask]

                    update_extremes(
                        stats,
                        label_negative_values
                    )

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

    if sum(label_record_counts.values()) != total_records:
        raise RuntimeError(
            "Label record counts do not match total records."
        )

    validation_results = {}

    validation_results["Record count"] = (
        total_records == EXPECTED_RECORDS
    )

    validation_results["Feature count"] = (
        len(features) == EXPECTED_FEATURES
    )

    validation_results["Label record count"] = (
        sum(label_record_counts.values()) == total_records
    )

    validation_results["Label aggregation"] = True
    validation_results["Affected-record counts"] = True
    validation_results["Negative count bounds"] = True

    for feature in features:

        overall = overall_stats[feature]

        matching = [
            stats
            for (name, _), stats in label_stats.items()
            if name == feature
        ]

        if (
            sum(s["negative_count"] for s in matching)
            != overall["negative_count"]
            or sum(s["valid_count"] for s in matching)
            != overall["valid_count"]
            or sum(s["missing_count"] for s in matching)
            != overall["missing_count"]
            or sum(s["infinite_count"] for s in matching)
            != overall["infinite_count"]
        ):
            validation_results["Label aggregation"] = False

        if (
            overall["affected_records"]
            != overall["negative_count"]
        ):
            validation_results["Affected-record counts"] = False

        if (
            overall["negative_count"] > overall["valid_count"]
        ):
            validation_results["Negative count bounds"] = False

    print("\n\n========== VALIDATION ==========")

    for check, passed in validation_results.items():
        print(f"{check}: {'PASSED' if passed else 'FAILED'}")

    if not all(validation_results.values()):
        raise RuntimeError(
            "Negative-value analysis validation failed."
        )

    # --------------------------------------------------
    # SUMMARY REPORT
    # --------------------------------------------------

    summary_rows = []

    for feature in features:

        stats = overall_stats[feature]

        percentage = (
            stats["negative_count"]
            / stats["valid_count"] * 100
            if stats["valid_count"] else 0.0
        )

        summary_rows.append({
            "feature": feature,
            "negative_count": stats["negative_count"],
            "negative_percentage": percentage,
            "affected_records": stats["affected_records"],
            "valid_count": stats["valid_count"],
            "missing_count": stats["missing_count"],
            "infinite_count": stats["infinite_count"],
            "minimum_negative": stats["minimum_negative"],
            "maximum_negative": stats["maximum_negative"],
            "suspicious_feature": stats["negative_count"] > 0,
        })

    summary_df = pd.DataFrame(summary_rows)

    # --------------------------------------------------
    # LABEL REPORT
    # --------------------------------------------------

    label_rows = []

    for (feature, label), stats in sorted(label_stats.items()):

        percentage = (
            stats["negative_count"]
            / stats["valid_count"] * 100
            if stats["valid_count"] else 0.0
        )

        label_rows.append({
            "feature": feature,
            "label": label,
            "total_label_records": label_record_counts[label],
            "valid_count": stats["valid_count"],
            "negative_count": stats["negative_count"],
            "negative_percentage": percentage,
            "missing_count": stats["missing_count"],
            "infinite_count": stats["infinite_count"],
            "minimum_negative": stats["minimum_negative"],
            "maximum_negative": stats["maximum_negative"],
        })

    label_df = pd.DataFrame(label_rows)

    # --------------------------------------------------
    # EXTREMES REPORT
    # --------------------------------------------------

    extreme_rows = []

    for feature in features:

        stats = overall_stats[feature]

        if stats["negative_count"] == 0:
            continue

        extreme_rows.append({
            "feature": feature,
            "negative_count": stats["negative_count"],
            "affected_records": stats["affected_records"],
            "minimum_negative": stats["minimum_negative"],
            "maximum_negative": stats["maximum_negative"],
        })

    extremes_df = pd.DataFrame(extreme_rows)

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(SUMMARY_REPORT, index=False)
    label_df.to_csv(LABEL_REPORT, index=False)
    extremes_df.to_csv(EXTREMES_REPORT, index=False)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    suspicious = summary_df[
        summary_df["suspicious_feature"]
    ]

    print("\n========== NEGATIVE VALUE SUMMARY ==========")

    print(f"Records processed: {total_records:,}")
    print(f"Features analyzed: {len(features)}")

    print(
        "Features containing negative values:",
        len(suspicious)
    )

    print(
        "Total negative observations:",
        f"{summary_df['negative_count'].sum():,}"
    )

    print(
        "Total missing feature values:",
        f"{summary_df['missing_count'].sum():,}"
    )

    print(
        "Total infinite values:",
        f"{summary_df['infinite_count'].sum():,}"
    )

    print("\nFeatures requiring investigation:")

    if suspicious.empty:
        print("No negative values found.")
    else:
        for _, row in suspicious.iterrows():
            print(
                f"{row['feature']}: "
                f"{row['negative_count']:,} negative values "
                f"({row['negative_percentage']:.4f}%)"
            )

    print("\n========== REPORTS GENERATED ==========")

    print(SUMMARY_REPORT.relative_to(PROJECT_ROOT))
    print(LABEL_REPORT.relative_to(PROJECT_ROOT))
    print(EXTREMES_REPORT.relative_to(PROJECT_ROOT))

    print("\nNegative-value analysis completed successfully.")


if __name__ == "__main__":
    main()
