"""Memory-conscious dataset loading for DeepShield LightGBM training.

Reads the finalized preprocessed CSVs in chunks into preallocated float32
feature / int64 label NumPy arrays, validating everything against the
verified preprocessing metadata. This module never fits preprocessing,
never writes to the datasets, and refuses to open the test split. It is
deliberately NumPy-only (no torch import) to keep memory overhead low.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.lightgbm.config import (
    CLASS_WEIGHTS_METADATA,
    CLASS_WEIGHTS_NPZ,
    EXPECTED_NUM_CLASSES,
    EXPECTED_NUM_FEATURES,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_VAL_ROWS,
    PREPROCESSING_METADATA,
    PROJECT_ROOT,
    TRAIN_CSV,
    VAL_CSV,
)

DEFAULT_CHUNK_SIZE = 50_000

__all__ = [
    "load_and_validate_metadata",
    "ordered_class_names",
    "encode_labels",
    "validate_feature_label_arrays",
    "load_split_arrays",
    "load_real_datasets",
    "load_class_weights",
    "sample_weights_for_labels",
]

# Resolved paths that must never be opened by this module.
_FORBIDDEN_CSVS = {
    (PROJECT_ROOT / "data/processed/deepshield_work/preprocessed/test.csv").resolve(),
    (PROJECT_ROOT / "data/processed/deepshield_work/test.csv").resolve(),
    (PROJECT_ROOT / "data/processed/splits/test.csv").resolve(),
    (PROJECT_ROOT / "data/processed/deepshield_work/.preprocessed_staging/test.csv").resolve(),
    (PROJECT_ROOT / "data/processed/deepshield_work/.pre_invalid_value_backup/test.csv").resolve(),
}


def _refuse_test_csv(path: Path) -> None:
    resolved = path.resolve()
    if resolved in _FORBIDDEN_CSVS or path.name == "test.csv":
        raise ValueError(
            "Refusing to access a test.csv file in the LightGBM pipeline: "
            f"{path}. The test split is reserved and must not be read."
        )


def load_and_validate_metadata(
    metadata_path: Path | str = PREPROCESSING_METADATA,
    *,
    expected_num_features: int = EXPECTED_NUM_FEATURES,
    expected_num_classes: int = EXPECTED_NUM_CLASSES,
    expected_rows: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Load preprocessing metadata and validate its contract.

    By default this enforces the finalized DeepShield contract (65 features,
    15 classes, exact train/val row counts). Tests may relax the counts
    for small synthetic metadata files.
    """
    path = Path(metadata_path)
    metadata: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    if metadata.get("verified") is not True:
        raise ValueError(f"Preprocessing metadata is not verified: {path}")

    features = metadata.get("features")
    if not isinstance(features, list) or len(features) != expected_num_features:
        got = len(features) if isinstance(features, list) else type(features).__name__
        raise ValueError(f"Expected {expected_num_features} features in metadata, got {got}.")
    if len(set(features)) != expected_num_features:
        raise ValueError("Metadata feature names are not unique.")

    if metadata.get("target_column") != "Label":
        raise ValueError(
            f"Expected target_column='Label', got {metadata.get('target_column')!r}."
        )

    label_mapping = metadata.get("label_mapping")
    inverse_mapping = metadata.get("inverse_label_mapping")
    if (
        not isinstance(label_mapping, dict)
        or not isinstance(inverse_mapping, dict)
        or len(label_mapping) != expected_num_classes
        or len(inverse_mapping) != expected_num_classes
    ):
        raise ValueError(
            f"Metadata label mappings must define exactly {expected_num_classes} classes."
        )
    for idx in range(expected_num_classes):
        class_name = inverse_mapping.get(str(idx))
        if class_name is None or label_mapping.get(class_name) != idx:
            raise ValueError(
                f"Inconsistent label_mapping / inverse_label_mapping at index {idx}."
            )

    if expected_rows is not None:
        meta_rows = metadata.get("expected_rows", {})
        for split, count in expected_rows.items():
            if meta_rows.get(split) != count:
                raise ValueError(
                    f"Unexpected {split} row count in metadata: "
                    f"{meta_rows.get(split)}, expected {count}."
                )

    return metadata


def ordered_class_names(metadata: dict[str, Any]) -> list[str]:
    """Class names ordered by class index 0..K-1 from metadata."""
    inverse = metadata["inverse_label_mapping"]
    return [inverse[str(idx)] for idx in range(len(inverse))]


def encode_labels(
    values: Any,
    label_mapping: dict[str, int],
) -> np.ndarray:
    """Encode label values (strings or integers) to validated int64 indices."""
    num_classes = len(label_mapping)
    if isinstance(values, np.ndarray):
        series = pd.Series(values)
    elif isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(list(values))

    if pd.api.types.is_integer_dtype(series.dtype):
        encoded = series.to_numpy(dtype=np.int64, copy=False)
    else:
        mapped = series.map(label_mapping)
        if mapped.isna().any():
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.isna().any() or not np.equal(np.mod(numeric, 1), 0).all():
                unknown = series[mapped.isna()].unique()[:5].tolist()
                raise ValueError(f"Unknown or non-integer labels found: {unknown}")
            encoded = numeric.to_numpy(dtype=np.int64, copy=False)
        else:
            encoded = mapped.to_numpy(dtype=np.int64, copy=False)

    if encoded.size and ((encoded < 0).any() or (encoded >= num_classes).any()):
        raise ValueError(f"Encoded labels out of range [0, {num_classes - 1}].")
    return np.ascontiguousarray(encoded, dtype=np.int64)


def validate_feature_label_arrays(
    features_arr: np.ndarray,
    labels_arr: np.ndarray,
    *,
    expected_num_features: int,
    num_classes: int,
) -> None:
    """Validate an in-memory feature/label pair (used by loader and tests)."""
    if features_arr.ndim != 2 or features_arr.shape[1] != expected_num_features:
        raise ValueError(
            f"Expected features shape (N, {expected_num_features}), got {features_arr.shape}."
        )
    if labels_arr.ndim != 1 or labels_arr.shape[0] != features_arr.shape[0]:
        raise ValueError(
            f"Expected labels shape ({features_arr.shape[0]},), got {labels_arr.shape}."
        )
    if features_arr.shape[0] == 0:
        raise ValueError("Dataset cannot be empty.")
    if not np.isfinite(features_arr).all():
        raise ValueError("Non-finite values detected in dataset features.")
    if (labels_arr < 0).any() or (labels_arr >= num_classes).any():
        raise ValueError(f"Labels must be integers in [0, {num_classes - 1}].")


def load_split_arrays(
    csv_path: Path | str,
    features: list[str],
    label_mapping: dict[str, int],
    expected_rows: int,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    require_all_classes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream a preprocessed CSV into preallocated float32/int64 arrays.

    Memory-conscious: the CSV is read in chunks and written into a single
    preallocated float32 matrix; no float64 copy of the full file is made.
    """
    path = Path(csv_path)
    _refuse_test_csv(path)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    header = pd.read_csv(path, nrows=0).columns.tolist()
    if header != [*features, "Label"]:
        missing = sorted(set([*features, "Label"]) - set(header))
        extra = sorted(set(header) - set([*features, "Label"]))
        raise ValueError(
            f"{path} column order mismatch. Missing={missing} Extra={extra} "
            f"header={header[:3]}... expected {len(features) + 1} columns."
        )

    num_classes = len(label_mapping)
    X = np.empty((expected_rows, len(features)), dtype=np.float32)
    y = np.empty(expected_rows, dtype=np.int64)
    dtypes = {feature: np.float32 for feature in features}

    offset = 0
    for chunk in pd.read_csv(
        path,
        usecols=[*features, "Label"],
        dtype=dtypes,
        chunksize=chunk_size,
    ):
        rows = len(chunk)
        if offset + rows > expected_rows:
            raise ValueError(f"{path} has more rows than expected ({expected_rows}).")
        chunk_features = chunk[features].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(chunk_features).all():
            raise ValueError(f"Non-finite feature values detected in {path}.")
        X[offset : offset + rows] = chunk_features
        y[offset : offset + rows] = encode_labels(chunk["Label"], label_mapping)
        offset += rows

    if offset != expected_rows:
        raise ValueError(
            f"{path} row count mismatch: expected {expected_rows}, got {offset}."
        )

    validate_feature_label_arrays(
        X, y, expected_num_features=len(features), num_classes=num_classes
    )
    if require_all_classes and not np.array_equal(
        np.unique(y), np.arange(num_classes, dtype=np.int64)
    ):
        raise ValueError(f"{path} does not contain all {num_classes} expected classes.")

    gc.collect()
    return X, y


def load_real_datasets(
    *,
    train_csv: Path | str = TRAIN_CSV,
    val_csv: Path | str = VAL_CSV,
    metadata_path: Path | str = PREPROCESSING_METADATA,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[str]]:
    """Load validated train/val arrays plus metadata and ordered class names.

    Returns ``(X_train, y_train, X_val, y_val, metadata, class_names)``.
    """
    metadata = load_and_validate_metadata(
        metadata_path,
        expected_rows={"train": EXPECTED_TRAIN_ROWS, "val": EXPECTED_VAL_ROWS},
    )
    features: list[str] = metadata["features"]
    label_mapping: dict[str, int] = metadata["label_mapping"]
    rows: dict[str, int] = metadata["expected_rows"]

    X_train, y_train = load_split_arrays(
        train_csv, features, label_mapping, rows["train"], chunk_size=chunk_size
    )
    X_val, y_val = load_split_arrays(
        val_csv, features, label_mapping, rows["val"], chunk_size=chunk_size
    )
    return X_train, y_train, X_val, y_val, metadata, ordered_class_names(metadata)


def _class_labels_from_weight_metadata(cw_meta, expected_num_classes):
    """Derive class labels in class-index order from weight metadata.

    The generated format has no ``order`` field: labels are the keys of
    ``class_weights``, ordered by each entry's ``class_index``. A legacy
    ``order`` list is still accepted for backward compatibility, but only
    when it agrees with the ``class_weights`` derivation. Malformed
    metadata raises ``ValueError`` (never silently accepted).
    """
    if expected_num_classes < 1:
        raise ValueError(
            f"expected_num_classes must be >= 1, got {expected_num_classes!r}."
        )
    if not isinstance(cw_meta, dict):
        raise ValueError("Class-weight metadata must be a JSON object.")

    derived = None
    class_weights = cw_meta.get("class_weights")
    if class_weights is not None:
        if not isinstance(class_weights, dict) or not class_weights:
            raise ValueError("Class-weight metadata 'class_weights' must be a non-empty object.")
        by_index: dict[int, str] = {}
        for label, entry in class_weights.items():
            if not isinstance(label, str) or not label:
                raise ValueError("Class-weight metadata labels must be non-empty strings.")
            if not isinstance(entry, dict) or "class_index" not in entry:
                raise ValueError(
                    f"Class-weight metadata entry for {label!r} lacks 'class_index'."
                )
            idx = entry["class_index"]
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError(
                    f"Class-weight metadata class_index for {label!r} must be an integer."
                )
            if idx in by_index:
                raise ValueError(
                    f"Duplicate class_index {idx} in class-weight metadata."
                )
            by_index[idx] = label
        if set(by_index) != set(range(expected_num_classes)):
            raise ValueError(
                "Class-weight metadata class_index values must be exactly "
                f"0..{expected_num_classes - 1}, got {sorted(by_index)}."
            )
        derived = [by_index[i] for i in range(expected_num_classes)]

    order = cw_meta.get("order")
    if order is not None:
        if not isinstance(order, (list, tuple)):
            raise ValueError("Class-weight metadata 'order' must be a list of labels.")
        order = list(order)
        if (
            len(order) != expected_num_classes
            or any(not isinstance(label, str) or not label for label in order)
            or len(set(order)) != len(order)
        ):
            raise ValueError(
                "Class-weight metadata 'order' must list each of the "
                f"{expected_num_classes} class labels exactly once."
            )
        if derived is not None and order != derived:
            raise ValueError(
                "Class-weight metadata 'order' disagrees with the labels "
                "derived from 'class_weights' class_index values."
            )
        return order

    if derived is None:
        raise ValueError(
            "Class-weight metadata must contain 'class_weights' with "
            "per-class 'class_index' entries (or a legacy 'order' list)."
        )
    return derived


def load_class_weights(
    weights_path: Path | str = CLASS_WEIGHTS_NPZ,
    *,
    class_weights_metadata_path: Path | str = CLASS_WEIGHTS_METADATA,
    preprocessing_metadata_path: Path | str = PREPROCESSING_METADATA,
    expected_num_classes: int = EXPECTED_NUM_CLASSES,
    expected_num_features: int = EXPECTED_NUM_FEATURES,
    validate_against_metadata: bool = True,
    expected_raw_weight_cap: float | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Load the existing capped square-root class weights (read-only).

    Returns ``(weights_by_class_index float64[K], class_names ordered)``.
    Validates shape, finiteness, positivity and class ordering. When
    ``validate_against_metadata`` is set (real-data path) the weights are
    cross-checked against both metadata files; synthetic tests may use a
    small synthetic metadata pair instead. When it is disabled, labels are
    derived from the class-weight metadata's ``class_weights`` entries
    ordered by ``class_index`` (the generated format; a consistent legacy
    ``order`` list is also accepted). When ``expected_raw_weight_cap``
    is supplied, the on-disk metadata's declared raw cap (and every raw
    weight) is verified against it unconditionally, regardless of
    ``validate_against_metadata``.
    """
    if validate_against_metadata:
        metadata = load_and_validate_metadata(
            preprocessing_metadata_path,
            expected_num_features=expected_num_features,
            expected_num_classes=expected_num_classes,
        )
        expected_labels = ordered_class_names(metadata)
    else:
        cw_meta_labels = json.loads(
            Path(class_weights_metadata_path).read_text(encoding="utf-8")
        )
        expected_labels = _class_labels_from_weight_metadata(
            cw_meta_labels, expected_num_classes
        )

    with np.load(Path(weights_path), allow_pickle=False) as archive:
        required = {"labels", "class_indices", "counts", "raw_weights", "weights"}
        if not required.issubset(archive.files):
            raise ValueError(
                f"Missing keys in class weights file: {sorted(required - set(archive.files))}"
            )
        labels = archive["labels"].tolist()
        class_indices = archive["class_indices"]
        counts = archive["counts"].astype(np.int64)
        raw_weights = archive["raw_weights"].astype(np.float64)
        weights = archive["weights"].astype(np.float64)

    if weights.shape != (expected_num_classes,) or raw_weights.shape != (
        expected_num_classes,
    ):
        raise ValueError(
            f"Expected weight arrays shape ({expected_num_classes},), "
            f"got weights{weights.shape} raw_weights{raw_weights.shape}."
        )
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("All class weights must be finite and strictly positive.")
    if not np.isfinite(raw_weights).all() or (raw_weights <= 0).any():
        raise ValueError("All raw class weights must be finite and strictly positive.")
    if not np.array_equal(class_indices, np.arange(expected_num_classes)):
        raise ValueError(f"class_indices must equal 0..{expected_num_classes - 1}.")
    if labels != expected_labels:
        raise ValueError("Class weight labels do not match preprocessing metadata order.")

    # Expected-cap enforcement is unconditional: whenever a caller supplies
    # an expected raw cap, the metadata on disk must declare exactly that
    # cap (and the capped-square-root / training-only strategy), and no raw
    # weight may exceed it. This holds even when the general metadata
    # cross-validation below is disabled, so a cap-5 configuration can
    # never silently load cap-20 weights (or vice versa).
    if expected_raw_weight_cap is not None:
        expected_cap = float(expected_raw_weight_cap)
        if not np.isfinite(expected_cap) or expected_cap <= 0:
            raise ValueError(
                f"expected_raw_weight_cap must be finite and > 0, got {expected_raw_weight_cap!r}."
            )
        cw_meta_cap = json.loads(
            Path(class_weights_metadata_path).read_text(encoding="utf-8")
        )
        if cw_meta_cap.get("strategy") != "capped_square_root_inverse_frequency":
            raise ValueError(
                "Class-weight metadata strategy mismatch for expected-cap check: "
                f"{cw_meta_cap.get('strategy')!r}."
            )
        if cw_meta_cap.get("training_only") is not True:
            raise ValueError("Class-weight metadata is not training-only.")
        meta_cap_raw = cw_meta_cap.get("raw_weight_cap")
        if meta_cap_raw is None or not np.isclose(
            float(meta_cap_raw), expected_cap, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                f"Class-weight raw cap mismatch: metadata declares {meta_cap_raw!r}, "
                f"expected {expected_cap!r}."
            )
        if np.any(raw_weights > expected_cap * (1.0 + 1e-9) + 1e-12):
            raise ValueError(
                f"Raw class weight exceeds expected cap {expected_cap}: "
                f"max raw weight {float(raw_weights.max())}."
            )

    if validate_against_metadata:
        # Cross-check counts and both weight vectors against the verified
        # class-weight metadata file (integrity of the Exp2 inputs).
        cw_meta = json.loads(Path(class_weights_metadata_path).read_text(encoding="utf-8"))
        if cw_meta.get("verified") is not True:
            raise ValueError("Class-weight metadata is not verified.")
        if cw_meta.get("number_of_classes") != expected_num_classes:
            raise ValueError("Class-weight metadata number_of_classes mismatch.")
        if cw_meta.get("total_training_records") != int(counts.sum()):
            raise ValueError("Class-weight counts total does not match metadata.")
        distribution = cw_meta.get("class_weights", {})
        for idx, label in enumerate(labels):
            entry = distribution.get(label)
            if entry is None:
                raise ValueError(f"Class-weight metadata missing entry for {label!r}.")
            if entry.get("class_index") != idx or entry.get("training_count") != int(
                counts[idx]
            ):
                raise ValueError(f"Class count mismatch for {label!r} in metadata.")
            if not np.isclose(
                float(entry.get("raw_weight", float("nan"))),
                raw_weights[idx],
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError(f"Raw weight mismatch for {label!r} in metadata.")
            if not np.isclose(
                float(entry.get("normalized_weight", float("nan"))),
                weights[idx],
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError(f"Normalized weight mismatch for {label!r} in metadata.")
        weighted_mean = float(np.average(weights, weights=counts))
        if not np.isclose(weighted_mean, 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError(
                f"Normalized weights do not have sample-weighted mean 1 (got {weighted_mean})."
            )
        if "normalized_weighted_mean" in cw_meta and not np.isclose(
            float(cw_meta["normalized_weighted_mean"]), weighted_mean, rtol=1e-9, atol=1e-12
        ):
            raise ValueError("Class-weight metadata normalized mean mismatch.")

    return weights, expected_labels


def sample_weights_for_labels(
    labels: np.ndarray, weights_by_class: np.ndarray
) -> np.ndarray:
    """Expand per-class weights to per-sample weights (float64)."""
    labels = np.asarray(labels)
    if (labels < 0).any() or (labels >= len(weights_by_class)).any():
        raise ValueError("Labels out of range for class-weight vector.")
    return np.asarray(weights_by_class, dtype=np.float64)[labels]
