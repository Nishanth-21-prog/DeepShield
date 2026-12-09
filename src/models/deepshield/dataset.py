"""Dataset, class-weight, and DataLoader utilities for DeepShield."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data/processed/deepshield_work/preprocessed"
DEFAULT_TRAIN_CSV = DEFAULT_DATA_DIR / "train.csv"
DEFAULT_VAL_CSV = DEFAULT_DATA_DIR / "val.csv"
DEFAULT_PREPROCESSING_METADATA = DEFAULT_DATA_DIR / "preprocessing_metadata.json"
DEFAULT_CLASS_WEIGHTS_NPZ = (
    PROJECT_ROOT / "data/processed/deepshield_work/class_weights/class_weights.npz"
)
DEFAULT_CLASS_WEIGHTS_METADATA = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/class_weights/class_weights_metadata.json"
)

EXPECTED_NUM_FEATURES = 65
EXPECTED_NUM_CLASSES = 15
EXPECTED_TRAIN_ROWS = 1_976_604
EXPECTED_VAL_ROWS = 423_560
DEFAULT_TRAIN_BATCH_SIZE = 1024
DEFAULT_VAL_BATCH_SIZE = 2048
DEFAULT_CHUNK_SIZE = 100_000

__all__ = [
    "IntrusionDataset",
    "load_class_weights",
    "load_datasets",
    "create_dataloaders",
]


class IntrusionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """In-memory PyTorch dataset for preprocessed CIC-IDS2017 feature/label arrays."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        expected_num_features: int = EXPECTED_NUM_FEATURES,
        num_classes: int = EXPECTED_NUM_CLASSES,
    ) -> None:
        """Initialize the dataset from contiguous NumPy arrays.

        Args:
            features: Feature matrix of shape ``(N, expected_num_features)``.
            labels: Integer class indices of shape ``(N,)`` in ``[0, num_classes - 1]``.
            expected_num_features: Expected feature width.
            num_classes: Expected number of target classes.
        """
        features_arr = np.ascontiguousarray(features, dtype=np.float32)
        labels_arr = np.ascontiguousarray(labels, dtype=np.int64)

        if features_arr.ndim != 2 or features_arr.shape[1] != expected_num_features:
            raise ValueError(
                f"Expected features shape (N, {expected_num_features}), "
                f"got {features_arr.shape}."
            )
        if labels_arr.ndim != 1 or labels_arr.shape[0] != features_arr.shape[0]:
            raise ValueError(
                f"Expected labels shape ({features_arr.shape[0]},), "
                f"got {labels_arr.shape}."
            )
        if features_arr.shape[0] == 0:
            raise ValueError("Dataset cannot be empty.")
        if not np.isfinite(features_arr).all():
            raise ValueError("Non-finite values detected in dataset features.")
        if (labels_arr < 0).any() or (labels_arr >= num_classes).any():
            raise ValueError(
                f"Labels must be integers in [0, {num_classes - 1}]."
            )

        # torch.from_numpy shares memory with the contiguous NumPy buffers (zero copy).
        self.features: torch.Tensor = torch.from_numpy(features_arr)
        self.labels: torch.Tensor = torch.from_numpy(labels_arr)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]

    @property
    def num_features(self) -> int:
        """Return the number of input features per sample."""
        return int(self.features.shape[1])


def _load_validated_metadata(metadata_path: Path | str) -> dict[str, Any]:
    """Load and validate preprocessing metadata for train/val loading."""
    path = Path(metadata_path)
    metadata: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    if metadata.get("verified") is not True:
        raise ValueError(f"Preprocessing metadata is not verified: {path}")

    features = metadata.get("features")
    if not isinstance(features, list) or len(features) != EXPECTED_NUM_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_FEATURES} features in metadata, "
            f"got {len(features) if isinstance(features, list) else type(features)}."
        )

    if metadata.get("target_column") != "Label":
        raise ValueError(
            f"Expected target_column='Label', got {metadata.get('target_column')!r}."
        )

    label_mapping = metadata.get("label_mapping")
    inverse_mapping = metadata.get("inverse_label_mapping")
    if (
        not isinstance(label_mapping, dict)
        or not isinstance(inverse_mapping, dict)
        or len(label_mapping) != EXPECTED_NUM_CLASSES
        or len(inverse_mapping) != EXPECTED_NUM_CLASSES
    ):
        raise ValueError("Metadata label mappings must define exactly 15 classes.")

    for idx in range(EXPECTED_NUM_CLASSES):
        class_name = inverse_mapping.get(str(idx))
        if class_name is None or label_mapping.get(class_name) != idx:
            raise ValueError(
                f"Inconsistent label_mapping / inverse_label_mapping at index {idx}."
            )

    expected_rows = metadata.get("expected_rows", {})
    if expected_rows.get("train") != EXPECTED_TRAIN_ROWS:
        raise ValueError(
            f"Unexpected train row count in metadata: {expected_rows.get('train')}."
        )
    if expected_rows.get("val") != EXPECTED_VAL_ROWS:
        raise ValueError(
            f"Unexpected val row count in metadata: {expected_rows.get('val')}."
        )

    return metadata


def _ordered_class_names(metadata: dict[str, Any]) -> list[str]:
    """Return class names ordered by class index 0..14 from metadata."""
    inverse_mapping: dict[str, str] = metadata["inverse_label_mapping"]
    return [inverse_mapping[str(idx)] for idx in range(EXPECTED_NUM_CLASSES)]


def load_class_weights(
    weights_path: Path | str = DEFAULT_CLASS_WEIGHTS_NPZ,
    class_weights_metadata_path: Path | str = DEFAULT_CLASS_WEIGHTS_METADATA,
    preprocessing_metadata_path: Path | str = DEFAULT_PREPROCESSING_METADATA,
) -> torch.Tensor:
    """Load precomputed class weights as a validated float32 PyTorch tensor.

    Validates weights against both preprocessing metadata and class-weight metadata
    without modifying, normalizing, or capping the stored values.
    """
    preprocessing_meta = _load_validated_metadata(preprocessing_metadata_path)
    expected_labels = _ordered_class_names(preprocessing_meta)

    cw_meta: dict[str, Any] = json.loads(
        Path(class_weights_metadata_path).read_text(encoding="utf-8")
    )
    if cw_meta.get("number_of_classes") != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_CLASSES} classes in class-weight metadata."
        )

    with np.load(Path(weights_path), allow_pickle=False) as archive:
        required_keys = {"labels", "class_indices", "counts", "raw_weights", "weights"}
        if not required_keys.issubset(archive.files):
            missing = sorted(required_keys - set(archive.files))
            raise ValueError(f"Missing keys in class_weights.npz: {missing}")

        labels = archive["labels"].tolist()
        class_indices = archive["class_indices"]
        counts = archive["counts"]
        weights = archive["weights"]

    if weights.shape != (EXPECTED_NUM_CLASSES,):
        raise ValueError(
            f"Expected weights shape ({EXPECTED_NUM_CLASSES},), got {weights.shape}."
        )
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("All class weights must be finite and strictly positive.")

    expected_indices = np.arange(EXPECTED_NUM_CLASSES, dtype=np.int64)
    if not np.array_equal(class_indices, expected_indices):
        raise ValueError("class_indices in class_weights.npz must equal 0..14.")

    if labels != expected_labels:
        raise ValueError(
            "Class weight labels do not match preprocessing metadata order."
        )

    cw_distribution = cw_meta.get("class_weights", {})
    if int(counts.sum()) != cw_meta.get("total_training_records"):
        raise ValueError(
            "Total archive counts do not match total_training_records in metadata."
        )
    for idx, label in enumerate(labels):
        entry = cw_distribution.get(label)
        if (
            entry is None
            or entry.get("class_index") != idx
            or entry.get("training_count") != int(counts[idx])
        ):
            raise ValueError(
                f"Class count mismatch for {label!r} between archive and metadata."
            )

    return torch.tensor(weights, dtype=torch.float32)


def _encode_labels(
    label_series: pd.Series,
    label_mapping: dict[str, int],
    num_classes: int,
) -> np.ndarray:
    """Encode a CSV Label column into validated int64 class indices in [0, num_classes-1]."""
    if pd.api.types.is_integer_dtype(label_series.dtype):
        encoded = label_series.to_numpy(dtype=np.int64, copy=False)
    else:
        mapped = label_series.map(label_mapping)
        if mapped.isna().any():
            # Fallback if labels were stored as integer strings such as "0".."14".
            numeric = pd.to_numeric(label_series, errors="coerce")
            if numeric.isna().any() or not np.equal(np.mod(numeric, 1), 0).all():
                unknown = label_series[mapped.isna()].unique()[:5].tolist()
                raise ValueError(f"Unknown or non-integer labels found: {unknown}")
            encoded = numeric.to_numpy(dtype=np.int64, copy=False)
        else:
            encoded = mapped.to_numpy(dtype=np.int64, copy=False)

    if (encoded < 0).any() or (encoded >= num_classes).any():
        raise ValueError(f"Encoded labels out of range [0, {num_classes - 1}].")

    return encoded


def _load_split_arrays(
    csv_path: Path | str,
    features: list[str],
    label_mapping: dict[str, int],
    expected_rows: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream a preprocessed CSV into preallocated contiguous float32/int64 arrays."""
    path = Path(csv_path)
    if path.name == "test.csv":
        raise ValueError("Refusing to load test.csv in Stage 2.")

    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing_cols = [col for col in [*features, "Label"] if col not in header]
    if missing_cols:
        raise ValueError(f"{path} is missing expected columns: {missing_cols}")

    num_features = len(features)
    num_classes = len(label_mapping)

    X = np.empty((expected_rows, num_features), dtype=np.float32)
    y = np.empty(expected_rows, dtype=np.int64)

    usecols = [*features, "Label"]
    dtypes: dict[str, Any] = {feature: np.float32 for feature in features}

    offset = 0
    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtypes,
        chunksize=chunk_size,
    ):
        rows = len(chunk)
        if offset + rows > expected_rows:
            raise ValueError(
                f"{path} has more rows than expected ({expected_rows})."
            )

        chunk_features = chunk[features].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(chunk_features).all():
            raise ValueError(f"Non-finite feature values detected in {path}.")

        chunk_labels = _encode_labels(chunk["Label"], label_mapping, num_classes)

        X[offset : offset + rows] = chunk_features
        y[offset : offset + rows] = chunk_labels
        offset += rows

    if offset != expected_rows:
        raise ValueError(
            f"{path} row count mismatch: expected {expected_rows}, got {offset}."
        )

    expected_classes = np.arange(num_classes, dtype=np.int64)
    if not np.array_equal(np.unique(y), expected_classes):
        raise ValueError(
            f"{path} does not contain all {num_classes} expected classes."
        )

    gc.collect()
    return X, y


def load_datasets(
    train_csv_path: Path | str = DEFAULT_TRAIN_CSV,
    val_csv_path: Path | str = DEFAULT_VAL_CSV,
    metadata_path: Path | str = DEFAULT_PREPROCESSING_METADATA,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[IntrusionDataset, IntrusionDataset]:
    """Load validated training and validation IntrusionDataset instances."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    metadata = _load_validated_metadata(metadata_path)
    features: list[str] = metadata["features"]
    label_mapping: dict[str, int] = metadata["label_mapping"]
    expected_rows: dict[str, int] = metadata["expected_rows"]

    X_train, y_train = _load_split_arrays(
        csv_path=train_csv_path,
        features=features,
        label_mapping=label_mapping,
        expected_rows=expected_rows["train"],
        chunk_size=chunk_size,
    )
    train_dataset = IntrusionDataset(X_train, y_train)
    del X_train, y_train

    X_val, y_val = _load_split_arrays(
        csv_path=val_csv_path,
        features=features,
        label_mapping=label_mapping,
        expected_rows=expected_rows["val"],
        chunk_size=chunk_size,
    )
    val_dataset = IntrusionDataset(X_val, y_val)
    del X_val, y_val
    gc.collect()

    return train_dataset, val_dataset


def create_dataloaders(
    train_dataset: IntrusionDataset,
    val_dataset: IntrusionDataset,
    train_batch_size: int = DEFAULT_TRAIN_BATCH_SIZE,
    val_batch_size: int = DEFAULT_VAL_BATCH_SIZE,
    seed: int | None = None,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    """Create training and validation DataLoaders with approved settings."""
    if train_batch_size <= 0 or val_batch_size <= 0:
        raise ValueError("Batch sizes must be positive integers.")

    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, val_loader
