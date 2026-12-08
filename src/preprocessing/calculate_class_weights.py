"""Calculate training-only capped square-root class weights."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[2]

PREPROCESSED_DIR = (
    BASE / "data/processed/deepshield_work/preprocessed"
)

METADATA_PATH = PREPROCESSED_DIR / "preprocessing_metadata.json"
TRAIN_PATH = PREPROCESSED_DIR / "train.csv"

OUTPUT_DIR = BASE / "data/processed/deepshield_work/class_weights"
OUTPUT_NPZ = OUTPUT_DIR / "class_weights.npz"
OUTPUT_JSON = OUTPUT_DIR / "class_weights_metadata.json"

RAW_WEIGHT_CAP = 20.0
CHUNK_SIZE = 250_000


def main():
    print("DEEPSHIELD — CLASS WEIGHT CALCULATION")
    print("=" * 50)

    if not METADATA_PATH.exists() or not TRAIN_PATH.exists():
        raise FileNotFoundError("Required preprocessing files are missing.")

    if OUTPUT_NPZ.exists() or OUTPUT_JSON.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}. "
            "Inspect it before rerunning."
        )

    metadata = json.loads(METADATA_PATH.read_text())

    label_mapping = metadata["label_mapping"]
    expected_stats = metadata["split_statistics"]["train"]
    expected_counts = expected_stats["class_distribution"]
    expected_rows = expected_stats["rows"]

    if len(label_mapping) != 15:
        raise ValueError("Expected exactly 15 classes in label mapping.")

    if set(label_mapping) != set(expected_counts):
        raise ValueError("Metadata label mapping and class distribution differ.")

    # Read only the training CSV's Label column.
    counts = {label: 0 for label in label_mapping}
    total_rows = 0

    print("\nReading training labels only...")

    for chunk in pd.read_csv(
        TRAIN_PATH,
        usecols=["Label"],
        chunksize=CHUNK_SIZE,
    ):
        chunk_counts = chunk["Label"].value_counts()

        for label, count in chunk_counts.items():
            if label not in counts:
                raise ValueError(f"Unexpected training label: {label}")

            counts[label] += int(count)

        total_rows += len(chunk)

    if total_rows != expected_rows:
        raise ValueError(
            f"Training row mismatch: {total_rows} != {expected_rows}"
        )

    if counts != expected_counts:
        raise ValueError("Training class counts do not match metadata.")

    if any(count <= 0 for count in counts.values()):
        raise ValueError("Every class must have at least one training record.")

    # Preserve the metadata's class-index order.
    labels = sorted(label_mapping, key=label_mapping.get)
    class_counts = np.array([counts[label] for label in labels], dtype=np.int64)

    # Capped square-root inverse-frequency weights.
    raw_weights = np.minimum(
        np.sqrt(total_rows / class_counts.astype(np.float64)),
        RAW_WEIGHT_CAP,
    )

    # Normalize so the sample-weighted mean equals 1.
    weighted_mean = np.average(raw_weights, weights=class_counts)
    weights = raw_weights / weighted_mean

    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Calculated weights must be finite and positive.")

    final_mean = np.average(weights, weights=class_counts)

    if not np.isclose(final_mean, 1.0):
        raise ValueError("Weight normalization failed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_NPZ,
        labels=np.array(labels, dtype=str),
        class_indices=np.array(
            [label_mapping[label] for label in labels],
            dtype=np.int64,
        ),
        counts=class_counts,
        raw_weights=raw_weights,
        weights=weights,
    )

    output_metadata = {
        "strategy": "capped_square_root_inverse_frequency",
        "source": "preprocessed/train.csv",
        "training_only": True,
        "raw_weight_cap": RAW_WEIGHT_CAP,
        "normalization": "training_sample_weighted_mean_equals_1",
        "total_training_records": total_rows,
        "number_of_classes": len(labels),
        "class_weights": {
            label: {
                "class_index": int(label_mapping[label]),
                "training_count": int(counts[label]),
                "raw_weight": float(raw_weights[i]),
                "normalized_weight": float(weights[i]),
            }
            for i, label in enumerate(labels)
        },
        "normalized_weighted_mean": float(final_mean),
        "verified": True,
    }

    OUTPUT_JSON.write_text(
        json.dumps(output_metadata, indent=2) + "\n"
    )

    print("\nCLASS WEIGHTS")
    print("-" * 65)

    for i, label in enumerate(labels):
        print(
            f"{label:30} "
            f"count={class_counts[i]:>10,} "
            f"weight={weights[i]:>9.3f}"
        )

    print("\nVALIDATION")
    print(f"Training records: {total_rows:,}")
    print(f"Classes: {len(labels)}")
    print(f"Raw weight cap: {RAW_WEIGHT_CAP}")
    print(f"Maximum normalized weight: {weights.max():.3f}")
    print(f"Weighted mean: {final_mean:.6f}")
    print("Training-only source verified.")
    print("All weights finite and positive.")
    print("\nCLASS WEIGHT CALCULATION PASSED")
    print(f"Saved: {OUTPUT_NPZ.relative_to(BASE)}")
    print(f"Saved: {OUTPUT_JSON.relative_to(BASE)}")


if __name__ == "__main__":
    main()
