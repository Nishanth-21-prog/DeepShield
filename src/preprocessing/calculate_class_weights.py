"""Calculate training-only capped square-root class weights.

Supports exactly two verified configurations, selected by ``--raw-cap``:

- ``20.0`` (default, Experiment 2): writes the historical artifacts under
  ``data/processed/deepshield_work/class_weights/``. This is the original
  behaviour, unchanged.
- ``5.0`` (Experiment 3): writes separate artifacts under
  ``data/processed/deepshield_work/class_weights_cap5/``.

Weights are computed from the ``Label`` column of ``train.csv`` only
(chunked), cross-checked against the preprocessing metadata's training
split statistics, and normalised so the training sample-weighted mean
equals 1. Outputs are write-once: if either destination file exists the
script refuses to run, so historical artifacts can never be overwritten.
Validation and test data are never read. Direct ``generate_weights()``
calls enforce the same protections as the CLI: test-split inputs are
refused, and a cap may never write to the other cap's registered
artifact destination (temporary custom destinations used by synthetic
tests remain allowed).
"""

import argparse
import json
import math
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

CAP5_OUTPUT_DIR = BASE / "data/processed/deepshield_work/class_weights_cap5"
CAP5_OUTPUT_NPZ = CAP5_OUTPUT_DIR / "class_weights_cap5.npz"
CAP5_OUTPUT_JSON = CAP5_OUTPUT_DIR / "class_weights_cap5_metadata.json"

RAW_WEIGHT_CAP = 20.0
CAP5_RAW_WEIGHT_CAP = 5.0
CHUNK_SIZE = 250_000

# The only legal (cap -> destination) combinations. Anything else is refused,
# so a cap-5 run can never target the historical cap-20 directory (or vice
# versa), even if the output directory is passed explicitly.
_CAP_DESTINATIONS = {
    RAW_WEIGHT_CAP: (OUTPUT_DIR, OUTPUT_NPZ.name, OUTPUT_JSON.name),
    CAP5_RAW_WEIGHT_CAP: (CAP5_OUTPUT_DIR, CAP5_OUTPUT_NPZ.name, CAP5_OUTPUT_JSON.name),
}

# Registered production artifact pairs (resolved), for direct-API guarding.
_REGISTERED_OUTPUT_PAIRS = {
    RAW_WEIGHT_CAP: (OUTPUT_NPZ.resolve(), OUTPUT_JSON.resolve()),
    CAP5_RAW_WEIGHT_CAP: (CAP5_OUTPUT_NPZ.resolve(), CAP5_OUTPUT_JSON.resolve()),
}
_REGISTERED_OUTPUT_OWNERS = {
    path: cap
    for cap, pair in _REGISTERED_OUTPUT_PAIRS.items()
    for path in pair
}

# Known test-split locations (resolved); filename checks below also cover
# copies/aliases named test.csv in any directory, in any case.
_FORBIDDEN_TRAIN_PATHS = frozenset(
    path.resolve()
    for path in (
        PREPROCESSED_DIR / "test.csv",
        BASE / "data/processed/deepshield_work/test.csv",
        BASE / "data/processed/splits/test.csv",
        BASE / "data/processed/deepshield_work/.preprocessed_staging/test.csv",
        BASE / "data/processed/deepshield_work/.pre_invalid_value_backup/test.csv",
    )
)


def _validate_raw_cap(raw_cap):
    """Return ``raw_cap`` as a positive finite float, or raise ValueError."""
    if isinstance(raw_cap, bool):
        raise ValueError(f"Unsupported raw weight cap: {raw_cap!r}.")
    try:
        cap = float(raw_cap)
    except (TypeError, ValueError):
        raise ValueError(f"Unsupported raw weight cap: {raw_cap!r}.") from None
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError(f"Raw weight cap must be finite and > 0, got {raw_cap!r}.")
    return cap


def _refuse_test_split_input(train_path):
    """Refuse any test-split file as class-weight training input.

    Matches the known test-split locations and, in any directory, a
    filename of ``test.csv`` in any case (including ``test.csv.gz``).
    Legitimate training inputs (``train.csv``, synthetic temp files with
    other names) are unaffected.
    """
    resolved = Path(train_path).resolve()
    name = resolved.name.strip().lower()
    if name.endswith(".gz"):
        name = name[: -len(".gz")]
    if name == "test.csv" or resolved in _FORBIDDEN_TRAIN_PATHS:
        raise ValueError(
            "Refusing to read a test split as class-weight training input: "
            f"{train_path}. Class weights must be computed from training "
            "labels (train.csv) only."
        )


def _validate_cap_destination_pairing(raw_cap, output_npz, output_json):
    """Enforce registered cap/destination pairing for direct API calls.

    A cap may never write to the other cap's registered destination, and
    using any registered destination requires the exact registered pair
    for that cap. Non-registered (e.g. temporary synthetic-test)
    destinations are allowed for any positive finite cap.
    """
    cap = _validate_raw_cap(raw_cap)
    npz_resolved = Path(output_npz).resolve()
    json_resolved = Path(output_json).resolve()
    for dest in (npz_resolved, json_resolved):
        owner_cap = _REGISTERED_OUTPUT_OWNERS.get(dest)
        if owner_cap is not None and owner_cap != cap:
            raise ValueError(
                f"Raw cap {cap} must not write to the registered cap "
                f"{owner_cap} class-weight destination: {dest}."
            )
    if cap in _REGISTERED_OUTPUT_PAIRS and (
        npz_resolved in _REGISTERED_OUTPUT_OWNERS
        or json_resolved in _REGISTERED_OUTPUT_OWNERS
    ):
        if (npz_resolved, json_resolved) != _REGISTERED_OUTPUT_PAIRS[cap]:
            raise ValueError(
                "Registered class-weight destinations must be used as the "
                f"exact cap-{cap} pair {_REGISTERED_OUTPUT_PAIRS[cap]}; "
                "refusing a split or partial registered destination."
            )
    return cap


def compute_capped_square_root_weights(class_counts, total_rows, raw_cap):
    """Capped sqrt inverse-frequency weights, normalised to weighted mean 1.

    Returns ``(raw_weights, normalised_weights)`` as float64 arrays.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    raw_weights = np.minimum(np.sqrt(float(total_rows) / counts), float(raw_cap))
    weighted_mean = np.average(raw_weights, weights=counts)
    weights = raw_weights / weighted_mean
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Calculated weights must be finite and positive.")
    final_mean = np.average(weights, weights=counts)
    if not np.isclose(final_mean, 1.0):
        raise ValueError("Weight normalization failed.")
    return raw_weights, weights


def resolve_output(raw_cap, output_dir=None):
    """Map a raw cap to its (directory, npz name, json name), with guard."""
    cap = float(raw_cap)
    if cap not in _CAP_DESTINATIONS:
        raise ValueError(
            f"Unsupported raw weight cap {raw_cap!r}; expected one of "
            f"{sorted(_CAP_DESTINATIONS)}."
        )
    dest_dir, npz_name, json_name = _CAP_DESTINATIONS[cap]
    if output_dir is not None and Path(output_dir).resolve() != dest_dir.resolve():
        raise ValueError(
            f"Output directory {output_dir} does not match the registered "
            f"destination for raw cap {cap}: {dest_dir}."
        )
    return dest_dir, npz_name, json_name


def generate_weights(
    train_path=TRAIN_PATH,
    metadata_path=METADATA_PATH,
    output_npz=None,
    output_json=None,
    *,
    raw_cap=RAW_WEIGHT_CAP,
    chunk_size=CHUNK_SIZE,
):
    """Generate capped square-root weights from training labels only.

    This core writer takes explicit destination files (the CLI ``main``
    resolves them through the cap→destination mapping in
    ``resolve_output``; tests point them at temporary directories).
    Direct calls are guarded before any input is read or output written:
    test-split training inputs are refused, and neither cap may target
    the other cap's registered artifact destination (exact registered
    pairings and non-registered temporary destinations are preserved).
    Returns the metadata dict written to disk. Write-once: refuses if
    either output file exists.
    """
    if (output_npz is None) != (output_json is None):
        raise ValueError("output_npz and output_json must be given together.")
    if output_npz is None:
        _dest_dir, npz_name, json_name = resolve_output(raw_cap)
        output_npz = _dest_dir / npz_name
        output_json = _dest_dir / json_name
    dest_dir = Path(output_npz).parent
    output_npz = Path(output_npz)
    output_json = Path(output_json)
    train_path = Path(train_path)
    metadata_path = Path(metadata_path)

    # Argument guards run before any input is read or output written.
    _validate_cap_destination_pairing(raw_cap, output_npz, output_json)
    _refuse_test_split_input(train_path)

    if not metadata_path.exists() or not train_path.exists():
        raise FileNotFoundError("Required preprocessing files are missing.")

    if output_npz.exists() or output_json.exists():
        raise FileExistsError(
            f"Output already exists: {dest_dir}. "
            "Inspect it before rerunning."
        )

    print("DEEPSHIELD — CLASS WEIGHT CALCULATION")
    print("=" * 50)

    metadata = json.loads(metadata_path.read_text())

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
        train_path,
        usecols=["Label"],
        chunksize=chunk_size,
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
    raw_weights, weights = compute_capped_square_root_weights(
        class_counts, total_rows, float(raw_cap)
    )
    final_mean = float(np.average(weights, weights=class_counts))

    dest_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_npz,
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
        "raw_weight_cap": float(raw_cap),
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

    output_json.write_text(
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
    print(f"Raw weight cap: {float(raw_cap)}")
    print(f"Maximum normalized weight: {weights.max():.3f}")
    print(f"Weighted mean: {final_mean:.6f}")
    print("Training-only source verified.")
    print("All weights finite and positive.")
    print("\nCLASS WEIGHT CALCULATION PASSED")
    for saved_path in (output_npz, output_json):
        try:
            shown = saved_path.relative_to(BASE)
        except ValueError:
            shown = saved_path
        print(f"Saved: {shown}")

    return output_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Calculate training-only capped square-root class weights."
    )
    parser.add_argument(
        "--raw-cap",
        type=float,
        choices=[RAW_WEIGHT_CAP, CAP5_RAW_WEIGHT_CAP],
        default=RAW_WEIGHT_CAP,
        help="Raw weight cap: 20 (Experiment 2, historical destination, "
        "default) or 5 (Experiment 3, separate cap-5 destination).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory; must exactly match the "
        "registered destination for the selected cap.",
    )
    args = parser.parse_args(argv)
    dest_dir, npz_name, json_name = resolve_output(args.raw_cap, args.output_dir)
    generate_weights(
        output_npz=dest_dir / npz_name,
        output_json=dest_dir / json_name,
        raw_cap=args.raw_cap,
    )
    return 0


if __name__ == "__main__":
    main()
