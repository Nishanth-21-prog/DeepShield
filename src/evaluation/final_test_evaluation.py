"""DeepShield Priority 6: Final untouched test evaluation for all seven baseline models."""

import gc
import json
import math
import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/deepshield_work/preprocessed"
TEST_FILE = DATA_DIR / "test.csv"
METADATA_FILE = DATA_DIR / "preprocessing_metadata.json"

MODEL_DIR = ROOT / "models/baselines"
RESULT_DIR = ROOT / "reports/final_evaluation"

EXPECTED_TEST_ROWS = 423_559
EXPECTED_FEATURE_COUNT = 65
EXPECTED_CLASS_COUNT = 15

CHUNK_SIZE = 50_000
MLP_BATCH_SIZE = 2048
SEED = 42


@dataclass(frozen=True)
class ModelSpec:
    """Descriptor for a saved baseline model artifact."""

    name: str
    display_name: str
    filename: str
    kind: str  # "dummy", "sklearn", or "mlp"
    algorithm: str


MODEL_SPECS = (
    ModelSpec(
        name="dummy_classifier",
        display_name="Dummy Classifier",
        filename="dummy_classifier.joblib",
        kind="dummy",
        algorithm="DummyClassifier",
    ),
    ModelSpec(
        name="random_forest_unweighted",
        display_name="Random Forest (unweighted)",
        filename="random_forest_unweighted.joblib",
        kind="sklearn",
        algorithm="RandomForestClassifier",
    ),
    ModelSpec(
        name="random_forest_weighted",
        display_name="Random Forest (weighted)",
        filename="random_forest_weighted.joblib",
        kind="sklearn",
        algorithm="RandomForestClassifier",
    ),
    ModelSpec(
        name="sgd_unweighted",
        display_name="SGD (unweighted)",
        filename="sgd_unweighted.joblib",
        kind="sklearn",
        algorithm="SGDClassifier",
    ),
    ModelSpec(
        name="sgd_weighted",
        display_name="SGD (weighted)",
        filename="sgd_weighted.joblib",
        kind="sklearn",
        algorithm="SGDClassifier",
    ),
    ModelSpec(
        name="mlp_unweighted",
        display_name="PyTorch MLP (unweighted)",
        filename="mlp_unweighted.pt",
        kind="mlp",
        algorithm="PyTorch MLP",
    ),
    ModelSpec(
        name="mlp_weighted",
        display_name="PyTorch MLP (weighted)",
        filename="mlp_weighted.pt",
        kind="mlp",
        algorithm="PyTorch MLP",
    ),
)


class DeepShieldMLP(nn.Module):
    """Exact PyTorch MLP architecture from src/models/baselines/mlp_baseline.py."""

    def __init__(self, input_features: int, num_classes: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def configure_determinism() -> None:
    """Configure deterministic RNG and CPU execution settings."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def load_and_validate_metadata(
    metadata_path: Path,
) -> tuple[list[str], list[str], np.ndarray, dict[str, int]]:
    """Read and validate the 65 features and 15-class mapping from preprocessing metadata."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("verified") is not True:
        raise RuntimeError("Preprocessing metadata is not verified.")

    features = metadata.get("features")
    if not isinstance(features, list) or len(features) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_FEATURE_COUNT} features in metadata, "
            f"got {0 if not isinstance(features, list) else len(features)}."
        )

    if len(set(features)) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError("Duplicate feature names detected in preprocessing metadata.")

    if metadata.get("retained_feature_count") != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"Metadata retained_feature_count mismatch: "
            f"{metadata.get('retained_feature_count')} != {EXPECTED_FEATURE_COUNT}."
        )

    label_mapping = metadata.get("label_mapping")
    if not isinstance(label_mapping, dict) or len(label_mapping) != EXPECTED_CLASS_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_CLASS_COUNT} classes in label_mapping, "
            f"got {0 if not isinstance(label_mapping, dict) else len(label_mapping)}."
        )

    sorted_items = sorted(label_mapping.items(), key=lambda item: item[1])
    expected_indices = list(range(EXPECTED_CLASS_COUNT))
    actual_indices = [idx for _, idx in sorted_items]
    if actual_indices != expected_indices:
        raise RuntimeError(
            f"Label mapping indices must be contiguous 0..{EXPECTED_CLASS_COUNT - 1}, "
            f"got {actual_indices}."
        )

    inverse_mapping = metadata.get("inverse_label_mapping")
    if inverse_mapping is not None:
        expected_inverse = {str(idx): name for name, idx in sorted_items}
        if inverse_mapping != expected_inverse:
            raise RuntimeError("Metadata inverse_label_mapping disagrees with label_mapping.")

    expected_test_rows = metadata.get("expected_rows", {}).get("test")
    if expected_test_rows != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Metadata expected test rows mismatch: "
            f"{expected_test_rows} != {EXPECTED_TEST_ROWS}."
        )

    class_names = [name for name, _ in sorted_items]
    class_indices = np.arange(EXPECTED_CLASS_COUNT, dtype=np.int64)
    return features, class_names, class_indices, label_mapping


def validate_test_header(test_path: Path, features: list[str]) -> None:
    """Validate that test.csv exists and has the exact expected columns in exact order."""
    if not test_path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    header_columns = pd.read_csv(test_path, nrows=0).columns.tolist()
    expected_columns = features + ["Label"]

    if header_columns != expected_columns:
        missing = sorted(set(expected_columns) - set(header_columns))
        extra = sorted(set(header_columns) - set(expected_columns))
        raise RuntimeError(
            "Test CSV column mismatch. "
            f"Missing={missing}, Extra={extra}, "
            f"ColumnCount={len(header_columns)} (expected {len(expected_columns)})."
        )


def load_test_labels(
    test_path: Path,
    label_mapping: dict[str, int],
    class_indices: np.ndarray,
) -> np.ndarray:
    """Stream and encode test labels without loading feature columns."""
    label_chunks: list[np.ndarray] = []
    total_rows = 0

    for chunk in pd.read_csv(test_path, usecols=["Label"], chunksize=CHUNK_SIZE):
        encoded = chunk["Label"].map(label_mapping)
        if encoded.isna().any():
            unknown = chunk.loc[encoded.isna(), "Label"].unique().tolist()
            raise ValueError(f"Unknown label(s) in test.csv: {unknown}")

        arr = encoded.to_numpy(dtype=np.int64)
        label_chunks.append(arr)
        total_rows += len(arr)
        del chunk, encoded, arr

    if total_rows != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Test row count mismatch while loading labels: "
            f"got {total_rows}, expected {EXPECTED_TEST_ROWS}."
        )

    y_test = np.concatenate(label_chunks)
    if not np.array_equal(np.unique(y_test), class_indices):
        present = np.unique(y_test).tolist()
        raise RuntimeError(
            f"Test dataset does not contain all {EXPECTED_CLASS_COUNT} classes: {present}"
        )

    return y_test


def load_model_for_evaluation(
    spec: ModelSpec,
    model_path: Path,
    features: list[str],
    class_names: list[str],
    class_indices: np.ndarray,
) -> tuple[Any, int, dict[str, Any]]:
    """Load an existing saved model artifact and verify its compatibility without modifying it."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model_size_bytes = int(model_path.stat().st_size)
    if model_size_bytes <= 0:
        raise RuntimeError(f"Model file is empty: {model_path}")

    if spec.kind == "mlp":
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise RuntimeError(f"Invalid MLP checkpoint format in {model_path.name}.")

        if checkpoint.get("input_features") != len(features):
            raise RuntimeError(
                f"{spec.name}: input_features mismatch "
                f"({checkpoint.get('input_features')} != {len(features)})."
            )
        if checkpoint.get("num_classes") != len(class_names):
            raise RuntimeError(
                f"{spec.name}: num_classes mismatch "
                f"({checkpoint.get('num_classes')} != {len(class_names)})."
            )
        if checkpoint.get("features") != features:
            raise RuntimeError(f"{spec.name}: checkpoint feature list/order mismatch.")
        if checkpoint.get("class_names") != class_names:
            raise RuntimeError(f"{spec.name}: checkpoint class_names order mismatch.")
        if checkpoint.get("architecture") != [128, 64] or checkpoint.get("dropout") != [0.3, 0.2]:
            raise RuntimeError(
                f"{spec.name}: unexpected checkpoint architecture="
                f"{checkpoint.get('architecture')}, dropout={checkpoint.get('dropout')}."
            )

        model = DeepShieldMLP(
            input_features=checkpoint["input_features"],
            num_classes=checkpoint["num_classes"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        model_metadata = {
            "best_epoch": checkpoint.get("best_epoch"),
            "architecture": checkpoint.get("architecture"),
            "dropout": checkpoint.get("dropout"),
            "pytorch_version": torch.__version__,
        }
        return model, model_size_bytes, model_metadata

    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise RuntimeError(f"{spec.name}: loaded artifact has no predict method.")

    model_classes = getattr(model, "classes_", None)
    if model_classes is None or not np.array_equal(
        np.asarray(model_classes, dtype=np.int64), class_indices
    ):
        raise RuntimeError(
            f"{spec.name}: model classes_ mismatch ({model_classes})."
        )

    expected_n_features = 1 if spec.kind == "dummy" else len(features)
    actual_n_features = getattr(model, "n_features_in_", None)
    if actual_n_features != expected_n_features:
        raise RuntimeError(
            f"{spec.name}: n_features_in_ mismatch "
            f"({actual_n_features} != {expected_n_features})."
        )

    model_metadata: dict[str, Any] = {
        "n_features_in": int(actual_n_features),
        "scikit_learn_version": sklearn.__version__,
    }
    if spec.kind == "dummy":
        model_metadata["strategy"] = getattr(model, "strategy", None)
    elif spec.algorithm == "RandomForestClassifier":
        model_metadata["n_estimators"] = getattr(model, "n_estimators", None)
        model_metadata["max_depth"] = getattr(model, "max_depth", None)
        model_metadata["class_weight_configured"] = getattr(model, "class_weight", None) is not None
    elif spec.algorithm == "SGDClassifier":
        model_metadata["loss"] = getattr(model, "loss", None)
        model_metadata["n_iter"] = int(getattr(model, "n_iter_", 0))
        model_metadata["class_weight_configured"] = getattr(model, "class_weight", None) is not None

    return model, model_size_bytes, model_metadata


def predict_chunk(model: Any, spec: ModelSpec, X_chunk: np.ndarray) -> np.ndarray:
    """Run inference on a single feature chunk using the model's exact input contract."""
    if spec.kind == "dummy":
        # DummyClassifier was trained with a 1-column uint8 placeholder matrix.
        dummy_X = np.zeros((len(X_chunk), 1), dtype=np.uint8)
        return np.asarray(model.predict(dummy_X), dtype=np.int64)

    if spec.kind == "sklearn":
        return np.asarray(model.predict(X_chunk), dtype=np.int64)

    if spec.kind == "mlp":
        batch_preds: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(X_chunk), MLP_BATCH_SIZE):
                batch_tensor = torch.from_numpy(X_chunk[start : start + MLP_BATCH_SIZE])
                logits = model(batch_tensor)
                batch_preds.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(batch_preds).astype(np.int64, copy=False)

    raise ValueError(f"Unsupported model kind: {spec.kind}")


def predict_in_chunks(
    model: Any,
    spec: ModelSpec,
    test_path: Path,
    features: list[str],
    class_indices: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Stream test features in chunks to keep RAM usage bounded."""
    predictions: list[np.ndarray] = []
    rows_evaluated = 0
    prediction_seconds = 0.0
    wall_start = time.perf_counter()

    dtype_map = {feature: np.float32 for feature in features}

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            test_path,
            usecols=features,
            dtype=dtype_map,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        # Explicitly index by metadata feature list to guarantee exact feature order.
        X_chunk = chunk[features].to_numpy(dtype=np.float32, copy=True)

        if not np.isfinite(X_chunk).all():
            raise RuntimeError(
                f"{spec.name}: non-finite test feature values detected in chunk {chunk_number}."
            )

        infer_start = time.perf_counter()
        chunk_preds = predict_chunk(model, spec, X_chunk)
        prediction_seconds += time.perf_counter() - infer_start

        if len(chunk_preds) != len(X_chunk):
            raise RuntimeError(
                f"{spec.name}: chunk {chunk_number} prediction length mismatch "
                f"({len(chunk_preds)} != {len(X_chunk)})."
            )

        if not np.isin(chunk_preds, class_indices).all():
            invalid = np.setdiff1d(np.unique(chunk_preds), class_indices).tolist()
            raise RuntimeError(
                f"{spec.name}: invalid predicted class indices in chunk {chunk_number}: {invalid}"
            )

        predictions.append(chunk_preds)
        rows_evaluated += len(chunk_preds)
        del X_chunk, chunk, chunk_preds

        print(f"  Chunk {chunk_number}: {rows_evaluated:,}/{EXPECTED_TEST_ROWS:,} rows predicted")

    evaluation_wall_seconds = time.perf_counter() - wall_start

    if rows_evaluated != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"{spec.name}: evaluated {rows_evaluated} rows, expected {EXPECTED_TEST_ROWS}."
        )

    all_predictions = np.concatenate(predictions)
    if len(all_predictions) != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"{spec.name}: concatenated prediction count {len(all_predictions)} != {EXPECTED_TEST_ROWS}."
        )

    return all_predictions, prediction_seconds, evaluation_wall_seconds


def compute_and_validate_metrics(
    y_test: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
    class_indices: np.ndarray,
) -> dict[str, Any]:
    """Compute overall metrics, per-class metrics, 15x15 confusion matrix, and TP/FP/FN/TN."""
    if len(y_test) != EXPECTED_TEST_ROWS or len(predictions) != EXPECTED_TEST_ROWS:
        raise RuntimeError("Label or prediction length does not match expected test row count.")

    accuracy = float(accuracy_score(y_test, predictions))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=class_indices,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=class_indices,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=class_indices,
        average="weighted",
        zero_division=0,
    )

    matrix = confusion_matrix(y_test, predictions, labels=class_indices)
    expected_shape = (len(class_names), len(class_names))
    if matrix.shape != expected_shape:
        raise RuntimeError(
            f"Confusion matrix shape mismatch: {matrix.shape} != {expected_shape}."
        )

    total_matrix_count = int(matrix.sum())
    if total_matrix_count != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Confusion matrix sum {total_matrix_count} != {EXPECTED_TEST_ROWS}."
        )

    tp = np.diag(matrix).astype(np.int64)
    fp = matrix.sum(axis=0).astype(np.int64) - tp
    fn = matrix.sum(axis=1).astype(np.int64) - tp
    tn = (total_matrix_count - (tp + fp + fn)).astype(np.int64)

    support_int = support.astype(np.int64)
    if int(support_int.sum()) != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Per-class support sum {int(support_int.sum())} != {EXPECTED_TEST_ROWS}."
        )
    if not np.array_equal(tp + fn, support_int):
        raise RuntimeError("TP + FN does not match per-class support.")
    if not np.all((tp + fp + fn + tn) == EXPECTED_TEST_ROWS):
        raise RuntimeError("TP + FP + FN + TN does not equal total test rows.")
    if np.any(tn < 0):
        raise RuntimeError("Negative TN count detected.")

    scalar_metrics = {
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }

    for metric_name, metric_value in scalar_metrics.items():
        if not math.isfinite(metric_value):
            raise RuntimeError(f"Non-finite scalar metric {metric_name}: {metric_value}")

    for arr_name, arr in (
        ("precision", precision),
        ("recall", recall),
        ("f1", f1),
        ("support", support_int),
        ("tp", tp),
        ("fp", fp),
        ("fn", fn),
        ("tn", tn),
        ("confusion_matrix", matrix),
    ):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values detected in {arr_name}.")

    per_class_df = pd.DataFrame({
        "class_index": class_indices,
        "class_name": class_names,
        "precision": precision.astype(np.float64),
        "recall": recall.astype(np.float64),
        "f1_score": f1.astype(np.float64),
        "support": support_int,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    })

    confusion_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    confusion_df.index.name = "actual"
    confusion_df.columns.name = "predicted"

    return {
        **scalar_metrics,
        "per_class_df": per_class_df,
        "confusion_df": confusion_df,
        "confusion_matrix_total": total_matrix_count,
    }


def evaluate_single_model(
    spec: ModelSpec,
    y_test: np.ndarray,
    features: list[str],
    class_names: list[str],
    class_indices: np.ndarray,
) -> dict[str, Any]:
    """Load one model, evaluate on chunked test.csv, validate metrics, and write outputs."""
    print("\n" + "=" * 70)
    print(f"EVALUATING MODEL: {spec.name} ({spec.filename})")
    print("=" * 70)

    model_path = MODEL_DIR / spec.filename
    model, model_size_bytes, model_metadata = load_model_for_evaluation(
        spec=spec,
        model_path=model_path,
        features=features,
        class_names=class_names,
        class_indices=class_indices,
    )
    model_size_mb = model_size_bytes / (1024 * 1024)
    print(f"Loaded {model_path.relative_to(ROOT)} ({model_size_bytes:,} bytes / {model_size_mb:.4f} MB)")

    predictions, prediction_seconds, wall_seconds = predict_in_chunks(
        model=model,
        spec=spec,
        test_path=TEST_FILE,
        features=features,
        class_indices=class_indices,
    )

    computed = compute_and_validate_metrics(
        y_test=y_test,
        predictions=predictions,
        class_names=class_names,
        class_indices=class_indices,
    )

    if not math.isfinite(prediction_seconds) or not math.isfinite(wall_seconds):
        raise RuntimeError(f"{spec.name}: non-finite timing measurement.")

    model_result_dir = RESULT_DIR / spec.name
    model_result_dir.mkdir(parents=True, exist_ok=True)

    per_class_df: pd.DataFrame = computed["per_class_df"]
    confusion_df: pd.DataFrame = computed["confusion_df"]

    per_class_df.to_csv(model_result_dir / "per_class_metrics.csv", index=False)
    confusion_df.to_csv(model_result_dir / "confusion_matrix.csv")

    per_class_records = [
        {
            "class_index": int(row.class_index),
            "class_name": str(row.class_name),
            "precision": float(row.precision),
            "recall": float(row.recall),
            "f1_score": float(row.f1_score),
            "support": int(row.support),
            "tp": int(row.tp),
            "fp": int(row.fp),
            "fn": int(row.fn),
            "tn": int(row.tn),
        }
        for row in per_class_df.itertuples(index=False)
    ]

    metrics_payload = {
        "model_name": spec.name,
        "display_name": spec.display_name,
        "algorithm": spec.algorithm,
        "model_file": str(model_path.relative_to(ROOT)),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_mb, 6),
        "dataset_split": "test",
        "test_file": str(TEST_FILE.relative_to(ROOT)),
        "test_rows_evaluated": int(len(predictions)),
        "expected_test_rows": EXPECTED_TEST_ROWS,
        "feature_count": len(features),
        "number_of_classes": len(class_names),
        "class_names": class_names,
        "accuracy": computed["accuracy"],
        "macro_precision": computed["macro_precision"],
        "macro_recall": computed["macro_recall"],
        "macro_f1": computed["macro_f1"],
        "weighted_precision": computed["weighted_precision"],
        "weighted_recall": computed["weighted_recall"],
        "weighted_f1": computed["weighted_f1"],
        "prediction_time_seconds": float(prediction_seconds),
        "evaluation_wall_time_seconds": float(wall_seconds),
        "confusion_matrix_shape": [len(class_names), len(class_names)],
        "confusion_matrix_total": computed["confusion_matrix_total"],
        "test_data_used": True,
        "all_metrics_finite": True,
        "verified": True,
        "model_metadata": model_metadata,
        "per_class_metrics": per_class_records,
    }

    (model_result_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=4) + "\n",
        encoding="utf-8",
    )

    print(f"\nResults for {spec.display_name}:")
    print(f"  Accuracy          : {computed['accuracy']:.6f}")
    print(f"  Macro precision   : {computed['macro_precision']:.6f}")
    print(f"  Macro recall      : {computed['macro_recall']:.6f}")
    print(f"  Macro F1          : {computed['macro_f1']:.6f}")
    print(f"  Weighted F1       : {computed['weighted_f1']:.6f}")
    print(f"  Prediction time   : {prediction_seconds:.4f} s (wall: {wall_seconds:.4f} s)")
    print(f"  Model size        : {model_size_bytes:,} bytes ({model_size_mb:.4f} MB)")
    print(f"  Saved directory   : {model_result_dir.relative_to(ROOT)}")

    summary_row = {
        "model_name": spec.name,
        "display_name": spec.display_name,
        "algorithm": spec.algorithm,
        "model_file": str(model_path.relative_to(ROOT)),
        "status": "success",
        "test_rows_evaluated": int(len(predictions)),
        "accuracy": computed["accuracy"],
        "macro_precision": computed["macro_precision"],
        "macro_recall": computed["macro_recall"],
        "macro_f1": computed["macro_f1"],
        "weighted_precision": computed["weighted_precision"],
        "weighted_recall": computed["weighted_recall"],
        "weighted_f1": computed["weighted_f1"],
        "prediction_time_seconds": float(prediction_seconds),
        "evaluation_wall_time_seconds": float(wall_seconds),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_mb, 6),
        "test_data_used": True,
        "per_class_records": per_class_records,
    }

    del model, predictions, per_class_df, confusion_df, computed
    gc.collect()

    return summary_row


def write_consolidated_reports(
    success_rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
    result_dir: Path,
) -> pd.DataFrame:
    """Write consolidated CSV comparison and Markdown final evaluation report."""
    ordered_success = sorted(
        success_rows,
        key=lambda row: (-row["macro_f1"], -row["accuracy"], row["model_name"]),
    )

    csv_columns = [
        "model_name",
        "display_name",
        "algorithm",
        "model_file",
        "status",
        "test_rows_evaluated",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "prediction_time_seconds",
        "evaluation_wall_time_seconds",
        "model_size_bytes",
        "model_size_mb",
        "test_data_used",
    ]

    comparison_records = [
        {col: row[col] for col in csv_columns}
        for row in ordered_success
    ]
    for fail in failures:
        comparison_records.append({
            "model_name": fail["model_name"],
            "display_name": fail["display_name"],
            "algorithm": fail["algorithm"],
            "model_file": fail["model_file"],
            "status": f"failed: {fail['error']}",
            "test_rows_evaluated": 0,
            "accuracy": math.nan,
            "macro_precision": math.nan,
            "macro_recall": math.nan,
            "macro_f1": math.nan,
            "weighted_precision": math.nan,
            "weighted_recall": math.nan,
            "weighted_f1": math.nan,
            "prediction_time_seconds": math.nan,
            "evaluation_wall_time_seconds": math.nan,
            "model_size_bytes": math.nan,
            "model_size_mb": math.nan,
            "test_data_used": True,
        })

    comparison_df = pd.DataFrame(comparison_records, columns=csv_columns)
    comparison_csv_path = result_dir / "final_test_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    lines: list[str] = [
        "# DeepShield — Final Untouched Test Evaluation Report",
        "",
        "## Experimental Protocol",
        "",
        f"- Test dataset: `{TEST_FILE.relative_to(ROOT)}`",
        f"- Test records evaluated per model: {EXPECTED_TEST_ROWS:,}",
        f"- Features: {EXPECTED_FEATURE_COUNT} preprocessed features (exact order from `{METADATA_FILE.relative_to(ROOT)}`)",
        f"- Classes: {EXPECTED_CLASS_COUNT} traffic/attack classes",
        f"- Chunk size: {CHUNK_SIZE:,} rows (streaming evaluation; full feature matrix never loaded into RAM)",
        "- Preprocessing/tuning on test data: None (already preprocessed; no fitting, imputation, scaling, or tuning performed)",
        "- `test_data_used`: `true`",
        f"- Models succeeded: {len(ordered_success)} / {len(MODEL_SPECS)}",
        "",
        "## Consolidated Test Results",
        "",
    ]

    if ordered_success:
        lines.extend([
            "| Model | Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 | Predict Time (s) | Size (MB) | Rows |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in ordered_success:
            lines.append(
                f"| {row['display_name']} | {row['algorithm']} | "
                f"{row['accuracy'] * 100:.4f}% | "
                f"{row['macro_precision'] * 100:.4f}% | "
                f"{row['macro_recall'] * 100:.4f}% | "
                f"{row['macro_f1'] * 100:.4f}% | "
                f"{row['weighted_precision'] * 100:.4f}% | "
                f"{row['weighted_recall'] * 100:.4f}% | "
                f"{row['weighted_f1'] * 100:.4f}% | "
                f"{row['prediction_time_seconds']:.4f} | "
                f"{row['model_size_mb']:.4f} | "
                f"{row['test_rows_evaluated']:,} |"
            )

        best_macro = ordered_success[0]
        best_acc = max(ordered_success, key=lambda r: (r["accuracy"], r["macro_f1"]))
        fastest = min(ordered_success, key=lambda r: r["prediction_time_seconds"])
        smallest = min(ordered_success, key=lambda r: r["model_size_bytes"])

        lines.extend([
            "",
            "## Key Observations",
            "",
            f"- Highest Macro F1: **{best_macro['display_name']}** ({best_macro['macro_f1'] * 100:.4f}%)",
            f"- Highest Accuracy: **{best_acc['display_name']}** ({best_acc['accuracy'] * 100:.4f}%)",
            f"- Fastest Inference: **{fastest['display_name']}** ({fastest['prediction_time_seconds']:.4f} s)",
            f"- Smallest Artifact: **{smallest['display_name']}** ({smallest['model_size_bytes']:,} bytes / {smallest['model_size_mb']:.4f} MB)",
            "",
            "## Per-Model Artifacts & Zero-F1 Classes",
            "",
        ])

        for row in ordered_success:
            zero_f1 = [
                f"{pc['class_name']} (support={pc['support']})"
                for pc in row["per_class_records"]
                if pc["f1_score"] == 0.0
            ]
            zero_f1_summary = ", ".join(zero_f1) if zero_f1 else "None"
            lines.append(
                f"- **{row['display_name']}** (`reports/final_evaluation/{row['model_name']}/`): "
                f"Macro F1={row['macro_f1'] * 100:.4f}%, "
                f"Zero-F1 classes: {zero_f1_summary}"
            )
    else:
        lines.append("No models completed evaluation successfully.")

    if failures:
        lines.extend([
            "",
            "## Evaluation Failures",
            "",
        ])
        for fail in failures:
            lines.append(
                f"- **{fail['display_name']}** (`{fail['model_file']}`): {fail['error']}"
            )

    lines.extend([
        "",
        "## Output Files",
        "",
        "- Consolidated comparison CSV: `reports/final_evaluation/final_test_comparison.csv`",
        "- Consolidated Markdown report: `reports/final_evaluation/final_test_report.md`",
        "- Per-model directories: `reports/final_evaluation/<model_name>/` containing `metrics.json`, `per_class_metrics.csv`, and `confusion_matrix.csv`",
        "",
    ])

    report_md_path = result_dir / "final_test_report.md"
    report_md_path.write_text("\n".join(lines), encoding="utf-8")

    return comparison_df


def main() -> None:
    """Run final untouched test evaluation across all seven saved baseline models."""
    configure_determinism()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("DEEPSHIELD — FINAL UNTOUCHED TEST EVALUATION (PRIORITY 6)")
    print("=" * 70)
    print(f"Test dataset : {TEST_FILE.relative_to(ROOT)}")
    print(f"Models dir   : {MODEL_DIR.relative_to(ROOT)}")
    print(f"Output dir   : {RESULT_DIR.relative_to(ROOT)}")
    print(f"Chunk size   : {CHUNK_SIZE:,} rows")

    print("\nValidating preprocessing metadata and test CSV header...")
    features, class_names, class_indices, label_mapping = load_and_validate_metadata(METADATA_FILE)
    validate_test_header(TEST_FILE, features)

    print("Loading and validating test labels in chunks...")
    y_test = load_test_labels(TEST_FILE, label_mapping, class_indices)
    print(
        f"Validated {len(y_test):,} test rows, {len(features)} features, "
        f"and all {len(class_names)} classes."
    )

    success_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for spec in MODEL_SPECS:
        try:
            row = evaluate_single_model(
                spec=spec,
                y_test=y_test,
                features=features,
                class_names=class_names,
                class_indices=class_indices,
            )
            success_rows.append(row)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            print(f"\n[ERROR] Failed to evaluate {spec.name}: {error_msg}")
            traceback.print_exc()
            failures.append({
                "model_name": spec.name,
                "display_name": spec.display_name,
                "algorithm": spec.algorithm,
                "model_file": str((MODEL_DIR / spec.filename).relative_to(ROOT)),
                "error": error_msg,
            })
            gc.collect()

    print("\n" + "=" * 70)
    print("WRITING CONSOLIDATED FINAL EVALUATION REPORTS")
    print("=" * 70)
    comparison_df = write_consolidated_reports(success_rows, failures, RESULT_DIR)

    print(
        comparison_df[[
            "model_name",
            "status",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "prediction_time_seconds",
            "model_size_mb",
        ]].to_string(index=False)
    )
    print(f"\nSaved comparison CSV : {(RESULT_DIR / 'final_test_comparison.csv').relative_to(ROOT)}")
    print(f"Saved Markdown report: {(RESULT_DIR / 'final_test_report.md').relative_to(ROOT)}")

    if failures:
        failed_names = ", ".join(item["model_name"] for item in failures)
        raise SystemExit(
            f"\nEvaluation completed with {len(failures)} failure(s): {failed_names}"
        )

    print("\nFINAL UNTOUCHED TEST EVALUATION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
