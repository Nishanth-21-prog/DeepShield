"""Create a reproducible, stratified Random Forest training sample."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data/processed/deepshield_work/preprocessed"
WEIGHT_DIR = ROOT / "data/processed/deepshield_work/class_weights"
OUTPUT_DIR = ROOT / "data/processed/deepshield_work/baseline_samples"

SOURCE = DATA_DIR / "train.csv"
METADATA = DATA_DIR / "preprocessing_metadata.json"
WEIGHTS = WEIGHT_DIR / "class_weights.npz"

SAMPLE_SIZE = 100_000
CHUNK_SIZE = 50_000
SEED = 42


def calculate_quotas(labels, counts):
    """Allocate proportional quotas while retaining tiny classes."""

    total = int(counts.sum())
    quotas = np.floor(SAMPLE_SIZE * counts / total).astype(int)

    # Retain every record from classes with 100 or fewer examples.
    tiny = counts <= 100
    quotas[tiny] = counts[tiny]

    delta = SAMPLE_SIZE - int(quotas.sum())

    if delta < 0:
        # Remove the small excess from the majority class first.
        majority = int(np.argmax(quotas))
        quotas[majority] += delta

    elif delta > 0:
        eligible = ~tiny
        allocation = delta * counts[eligible] / counts[eligible].sum()
        extra = np.floor(allocation).astype(int)
        quotas[eligible] += extra

        remainder = SAMPLE_SIZE - int(quotas.sum())
        fractions = allocation - extra
        order = np.argsort(-fractions)

        for index in order[:remainder]:
            quotas[np.flatnonzero(eligible)[index]] += 1

    if quotas.sum() != SAMPLE_SIZE:
        raise RuntimeError("Sample quotas do not equal 100,000.")

    if np.any(quotas > counts) or np.any(quotas < 1):
        raise RuntimeError("Invalid class sampling quota.")

    return quotas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(METADATA.read_text())
    if metadata.get("verified") is not True:
        raise RuntimeError("Preprocessing metadata is not verified.")

    features = metadata["features"]
    label_mapping = metadata["label_mapping"]
    class_names = [
        name for name, _ in sorted(
            label_mapping.items(), key=lambda item: item[1]
        )
    ]

    with np.load(WEIGHTS, allow_pickle=False) as saved:
        weight_labels = saved["labels"].tolist()
        class_counts = saved["counts"].astype(np.int64)

    if weight_labels != class_names:
        raise RuntimeError("Class order differs from class-weight metadata.")

    if class_counts.sum() != 1_976_604:
        raise RuntimeError("Unexpected training class count.")

    quotas = calculate_quotas(weight_labels, class_counts)
    quota_by_label = dict(zip(weight_labels, quotas))

    print("===== RANDOM FOREST SAMPLE PREPARATION =====")
    print("Source: preprocessed/train.csv")
    print("Target sample:", SAMPLE_SIZE)
    print("Sampling seed:", SEED)
    print("Reading in chunks of:", CHUNK_SIZE)

    rng = np.random.default_rng(SEED)
    sampled_data = {}
    sampled_keys = {}

    dtypes = {feature: np.float32 for feature in features}

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            SOURCE,
            usecols=features + ["Label"],
            dtype=dtypes,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        if not set(chunk["Label"].unique()).issubset(label_mapping):
            raise RuntimeError("Unknown label found in training data.")

        for label, group in chunk.groupby("Label", sort=False):
            quota = quota_by_label[label]
            keys = rng.random(len(group))

            if label in sampled_data:
                combined = pd.concat(
                    [sampled_data[label], group],
                    ignore_index=True,
                )
                combined_keys = np.concatenate(
                    [sampled_keys[label], keys]
                )
            else:
                combined = group.reset_index(drop=True)
                combined_keys = keys

            if len(combined) > quota:
                selected = np.argpartition(
                    combined_keys, quota - 1
                )[:quota]
                combined = combined.iloc[selected].reset_index(drop=True)
                combined_keys = combined_keys[selected]

            sampled_data[label] = combined
            sampled_keys[label] = combined_keys

        print(f"Processed chunk {chunk_number}")

    if set(sampled_data) != set(class_names):
        raise RuntimeError("Not all 15 classes appeared in the source.")

    sample = pd.concat(
        [sampled_data[name] for name in class_names],
        ignore_index=True,
    )

    sample = sample.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)

    actual_counts = sample["Label"].value_counts().to_dict()

    for label in class_names:
        if actual_counts.get(label, 0) != quota_by_label[label]:
            raise RuntimeError(f"Incorrect sample count for {label}.")

    if len(sample) != SAMPLE_SIZE:
        raise RuntimeError("Final sample size is incorrect.")

    output_file = OUTPUT_DIR / "random_forest_train_100k.csv"
    distribution_file = OUTPUT_DIR / "random_forest_sample_distribution.csv"
    metadata_file = OUTPUT_DIR / "random_forest_sample_metadata.json"

    sample.to_csv(output_file, index=False)

    distribution = pd.DataFrame({
        "class_name": class_names,
        "original_training_count": class_counts,
        "sample_count": quotas,
    })
    distribution.to_csv(distribution_file, index=False)

    report = {
        "source": "preprocessed/train.csv",
        "sample_file": output_file.name,
        "sample_size": len(sample),
        "original_training_rows": int(class_counts.sum()),
        "number_of_classes": len(class_names),
        "sampling_method": "stratified proportional sampling with all records retained for classes of 100 or fewer",
        "random_seed": SEED,
        "chunk_size": CHUNK_SIZE,
        "validation_used": False,
        "test_used": False,
        "verified": True,
    }
    metadata_file.write_text(json.dumps(report, indent=4) + "\n")

    print("\n===== SAMPLE DISTRIBUTION =====")
    print(distribution.to_string(index=False))
    print("\nSample rows:", len(sample))
    print("Features:", len(features))
    print("Saved:", output_file)
    print("Verified: True")
    print("\nRANDOM FOREST SAMPLE CREATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
