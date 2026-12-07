"""Priority 3: Leakage-safe, train-only preprocessing for DeepShield."""

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("data/processed/deepshield_work")
OUTPUT = BASE / "preprocessed"
STAGING = BASE / ".preprocessed_staging_retry"
CHUNK_SIZE = 50_000

SPLITS = {
    "train": BASE / "train.csv",
    "val": BASE / "val.csv",
    "test": BASE / "test.csv",
}

EXPECTED_ROWS = {
    "train": 1_976_604,
    "val": 423_560,
    "test": 423_559,
}

CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

DUPLICATE_PAIRS = [
    ("Total Fwd Packets", "Subflow Fwd Packets"),
    ("Total Backward Packets", "Subflow Bwd Packets"),
    ("SYN Flag Count", "Fwd PSH Flags"),
    ("CWE Flag Count", "Fwd URG Flags"),
    ("Fwd Header Length", "Fwd Header Length.1"),
]

RETAINED_DIFFERING_PAIRS = [
    ("Total Length of Fwd Packets", "Subflow Fwd Bytes"),
]

EXPECTED_PAIR_MISMATCHES = {
    "train": 0,
    "val": 0,
    "test": 1,
}

DROP_FEATURES = set(CONSTANT_FEATURES)
DROP_FEATURES.update(drop for _, drop in DUPLICATE_PAIRS)


def read_chunks(path):
    return pd.read_csv(path, chunksize=CHUNK_SIZE)


def verify_duplicate_pairs(chunk, split_name):
    for keep, drop in DUPLICATE_PAIRS:
        left = chunk[keep].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        right = chunk[drop].to_numpy(
            dtype=np.float64, na_value=np.nan
        )

        if not np.array_equal(left, right, equal_nan=True):
            raise ValueError(
                f"{split_name}: duplicate mismatch: {keep} != {drop}"
            )


def count_retained_pair_mismatches(chunk):
    total = 0

    for left_name, right_name in RETAINED_DIFFERING_PAIRS:
        left = chunk[left_name].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        right = chunk[right_name].to_numpy(
            dtype=np.float64, na_value=np.nan
        )

        mismatch = ~np.isclose(
            left, right, rtol=0, atol=0, equal_nan=True
        )
        total += int(mismatch.sum())

    return total


def verify_constant_features(chunk, references):
    for name in CONSTANT_FEATURES:
        values = chunk[name].to_numpy(
            dtype=np.float64, na_value=np.nan
        )

        if np.isnan(values).any() or np.isinf(values).any():
            raise ValueError(
                f"Cannot safely remove {name}: missing or infinite values found."
            )

        if references[name] is None:
            references[name] = float(values[0])

        if not np.all(values == references[name]):
            raise ValueError(
                f"Cannot safely remove {name}: training values are not constant."
            )


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}. Refusing to overwrite."
        )

    if STAGING.exists():
        raise FileExistsError(
            f"Staging directory already exists: {STAGING}. "
            "Inspect it before proceeding."
        )

    for name, path in SPLITS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} split: {path}")

    STAGING.mkdir(parents=True)

    try:
        # 1. Validate schema.
        header = pd.read_csv(SPLITS["train"], nrows=0).columns.tolist()

        if len(header) != 79 or "Label" not in header:
            raise ValueError("Unexpected training CSV schema.")

        original_features = [c for c in header if c != "Label"]

        if len(original_features) != 78:
            raise ValueError("Expected exactly 78 original features.")

        missing_drop = DROP_FEATURES - set(original_features)
        if missing_drop:
            raise ValueError(
                f"Expected removable features missing: {sorted(missing_drop)}"
            )

        features = [
            name for name in original_features
            if name not in DROP_FEATURES
        ]

        if len(features) != 65:
            raise ValueError(
                f"Expected 65 retained features, found {len(features)}."
            )

        print("===== FEATURE PLAN =====")
        print(f"Original features: {len(original_features)}")
        print(f"Constant features to remove: {len(CONSTANT_FEATURES)}")
        print(f"Duplicate features to remove: {len(DUPLICATE_PAIRS)}")
        print(f"Retained features: {len(features)}")
        print("One differing feature pair will be retained.")

        # 2. Count and validate training rows.
        train_rows = 0
        for chunk in read_chunks(SPLITS["train"]):
            train_rows += len(chunk)

        if train_rows != EXPECTED_ROWS["train"]:
            raise ValueError(
                f"Unexpected training row count: {train_rows:,}"
            )

        print(f"\nTraining rows: {train_rows:,}")

        # 3. Create a disk-backed float64 training matrix.
        memmap_path = STAGING / "training_features.tmp"

        matrix = np.memmap(
            memmap_path,
            dtype=np.float64,
            mode="w+",
            shape=(train_rows, len(features)),
        )

        constant_references = {
            name: None for name in CONSTANT_FEATURES
        }

        position = 0
        train_labels = set()

        for chunk in read_chunks(SPLITS["train"]):
            verify_duplicate_pairs(chunk, "train")
            verify_constant_features(chunk, constant_references)

            if chunk["Label"].isna().any():
                raise ValueError("Missing training labels found.")

            train_labels.update(chunk["Label"].astype(str).unique())

            values = chunk[features].to_numpy(
                dtype=np.float64,
                na_value=np.nan,
                copy=True,
            )

            if np.isinf(values).any():
                raise ValueError("Infinite training feature values found.")

            end = position + len(values)
            matrix[position:end] = values
            position = end

        if position != train_rows:
            raise RuntimeError("Training matrix row count mismatch.")

        if len(train_labels) != 15:
            raise ValueError(
                f"Expected 15 training classes, found {len(train_labels)}"
            )

        if any(value is None for value in constant_references.values()):
            raise ValueError("Unable to verify all constant features.")

        matrix.flush()

        print("Constant feature verification: PASSED")
        print("Duplicate feature verification: PASSED")
        print("Training label verification: PASSED")

        # 4. Fit exact medians and robust scaling on training only.
        medians = np.empty(len(features), dtype=np.float64)
        centers = np.empty(len(features), dtype=np.float64)
        scales = np.empty(len(features), dtype=np.float64)

        print("\n===== FITTING TRAINING PARAMETERS =====")

        for index, name in enumerate(features):
            column = np.asarray(
                matrix[:, index], dtype=np.float64
            ).copy()

            if np.isinf(column).any():
                raise ValueError(f"Infinite values in {name}.")

            median = np.nanmedian(column)

            if not np.isfinite(median):
                raise ValueError(
                    f"No usable training values for {name}."
                )

            # Median imputation before computing scaling quantiles.
            column[np.isnan(column)] = median

            q25, q75 = np.percentile(
                column, [25, 75], method="linear"
            )
            iqr = q75 - q25

            medians[index] = median
            centers[index] = median
            scales[index] = iqr if iqr > 0 else 1.0

            print(
                f"[{index + 1:02d}/65] {name}: "
                f"median={median:.8g}, IQR={iqr:.8g}"
            )

            del column

        if not (
            np.isfinite(medians).all()
            and np.isfinite(centers).all()
            and np.isfinite(scales).all()
            and (scales > 0).all()
        ):
            raise ValueError("Invalid fitted preprocessing parameters.")

        del matrix
        gc.collect()
        memmap_path.unlink()

        # 5. Save fitted parameters.
        np.savez_compressed(
            STAGING / "preprocessing_parameters.npz",
            medians=medians,
            centers=centers,
            scales=scales,
        )

        classes = sorted(train_labels)
        label_mapping = {
            label: index for index, label in enumerate(classes)
        }

        metadata = {
            "method": "median imputation followed by robust scaling",
            "fitting_split": "train only",
            "chunk_size": CHUNK_SIZE,
            "original_feature_count": len(original_features),
            "retained_feature_count": len(features),
            "target_column": "Label",
            "features": features,
            "removed_constant_features": CONSTANT_FEATURES,
            "retained_differing_feature_pairs": [
                {"feature_a": left, "feature_b": right}
                for left, right in RETAINED_DIFFERING_PAIRS
            ],
            "removed_duplicate_features": [
                {"kept": keep, "removed": drop}
                for keep, drop in DUPLICATE_PAIRS
            ],
            "constant_values": constant_references,
            "imputation": "training median",
            "scaling": "training median and IQR",
            "zero_iqr_scale_fallback": 1.0,
            "label_mapping": label_mapping,
            "inverse_label_mapping": {
                str(index): label
                for label, index in label_mapping.items()
            },
            "expected_rows": EXPECTED_ROWS,
        }

        # 6. Transform train, validation and test using the same parameters.
        print("\n===== TRANSFORMING SPLITS =====")

        split_statistics = {}

        for split_name, input_path in SPLITS.items():
            output_path = STAGING / f"{split_name}.csv"

            rows = 0
            missing = 0
            labels_seen = set()
            label_counts = {}
            first_chunk = True
            retained_pair_mismatches = 0

            for chunk in read_chunks(input_path):
                verify_duplicate_pairs(chunk, split_name)
                retained_pair_mismatches += count_retained_pair_mismatches(chunk)

                if chunk["Label"].isna().any():
                    raise ValueError(
                        f"{split_name}: missing target labels."
                    )

                values = chunk[features].to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                    copy=True,
                )

                if np.isinf(values).any():
                    raise ValueError(
                        f"{split_name}: infinite input values found."
                    )

                missing += int(np.isnan(values).sum())

                # Apply training-fitted imputation and scaling.
                values = np.where(
                    np.isnan(values),
                    medians,
                    values,
                )
                values = (values - centers) / scales

                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{split_name}: non-finite transformed values."
                    )

                labels = chunk["Label"].astype(str)
                labels_seen.update(labels.unique())

                counts = labels.value_counts()
                for label, count in counts.items():
                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

                result = pd.DataFrame(
                    values, columns=features
                )
                result["Label"] = labels.to_numpy()

                result.to_csv(
                    output_path,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False,
                    float_format="%.12g",
                )

                first_chunk = False
                rows += len(chunk)

            if rows != EXPECTED_ROWS[split_name]:
                raise ValueError(
                    f"{split_name}: expected {EXPECTED_ROWS[split_name]:,} "
                    f"rows, wrote {rows:,}."
                )

            expected_mismatches = EXPECTED_PAIR_MISMATCHES[split_name]
            if retained_pair_mismatches != expected_mismatches:
                raise ValueError(
                    f"{split_name}: expected {expected_mismatches} "
                    f"retained-pair mismatches, found "
                    f"{retained_pair_mismatches}."
                )

            if labels_seen != train_labels:
                raise ValueError(
                    f"{split_name}: class set differs from training."
                )

            split_statistics[split_name] = {
                "rows": rows,
                "input_missing_feature_values": missing,
                "output_missing_feature_values": 0,
                "class_count": len(labels_seen),
                "retained_pair_mismatches": retained_pair_mismatches,
                "class_distribution": label_counts,
            }

            print(f"\n{split_name}:")
            print(f"  Rows: {rows:,}")
            print(f"  Input missing feature values: {missing:,}")
            print("  Output missing values: 0")
            print("  Output infinite values: 0")
            print(f"  Classes: {len(labels_seen)}")

        # 7. Save metadata only after all transformations succeed.
        metadata["split_statistics"] = split_statistics
        metadata["verified"] = True

        with (STAGING / "preprocessing_metadata.json").open("w") as file:
            json.dump(metadata, file, indent=2)

        # 8. Promote complete output directory.
        STAGING.rename(OUTPUT)

        print("\n" + "=" * 55)
        print("PRIORITY 3 PREPROCESSING PASSED")
        print("=" * 55)
        print(f"Output directory: {OUTPUT}")
        print("65 retained features.")
        print("Training-only fitting confirmed.")
        print("Original working CSVs were not modified.")
        print("Original dataset and original splits were not modified.")

    except Exception:
        print(
            "\nPREPROCESSING FAILED. Staging files were preserved "
            "for inspection. No output directory was promoted."
        )
        raise


if __name__ == "__main__":
    main()
