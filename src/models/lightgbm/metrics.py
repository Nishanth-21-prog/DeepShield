"""Validation metrics for the DeepShield LightGBM model.

All metrics always use the fixed label set 0..K-1 and ``zero_division=0``,
so a class that is never predicted still appears with precision/recall/F1
equal to 0 instead of being silently dropped. Evaluation over arrays can
be chunked (``evaluate_in_chunks``) to bound peak memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)

NUM_CLASSES = 15

__all__ = [
    "MetricsResult",
    "compute_metrics",
    "macro_f1_only",
    "log_loss_from_proba",
    "evaluate_in_chunks",
    "metrics_to_dict",
    "per_class_dataframe",
    "confusion_dataframe",
]


@dataclass(frozen=True)
class MetricsResult:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    log_loss: float | None
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    per_class_support: np.ndarray
    confusion_matrix: np.ndarray
    confusion_matrix_normalized: np.ndarray
    num_samples: int
    num_classes: int


def log_loss_from_proba(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    num_classes: int = NUM_CLASSES,
    eps: float = 1e-15,
) -> float:
    """Multiclass log loss from predicted probabilities (clipped, mean)."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    if y_proba.shape != (len(y_true), num_classes):
        raise ValueError(
            f"y_proba shape {y_proba.shape} does not match (N={len(y_true)}, K={num_classes})."
        )
    if not np.isfinite(y_proba).all():
        raise ValueError("Non-finite values in predicted probabilities.")
    clipped = np.clip(y_proba, eps, 1.0)
    picked = clipped[np.arange(len(y_true)), y_true]
    value = float(-np.mean(np.log(picked)))
    if not math.isfinite(value):
        raise ValueError("Computed log loss is non-finite.")
    return value


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    y_proba: np.ndarray | None = None,
) -> MetricsResult:
    """Compute the full validation metric suite on in-memory predictions."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true/y_pred must be 1D of equal length, got {y_true.shape} and {y_pred.shape}."
        )
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on empty predictions.")
    labels = np.arange(num_classes, dtype=np.int64)
    if (y_true < 0).any() or (y_true >= num_classes).any():
        raise ValueError("y_true contains labels outside [0, num_classes).")
    if (y_pred < 0).any() or (y_pred >= num_classes).any():
        raise ValueError("y_pred contains labels outside [0, num_classes).")

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if cm.shape != (num_classes, num_classes):
        raise RuntimeError(f"Confusion matrix shape mismatch: {cm.shape}.")
    if int(cm.sum()) != len(y_true):
        raise RuntimeError("Confusion matrix total does not equal the sample count.")
    if int(support.sum()) != len(y_true):
        raise RuntimeError("Per-class support does not sum to the sample count.")

    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    result = MetricsResult(
        accuracy=accuracy,
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        weighted_precision=float(weighted_p),
        weighted_recall=float(weighted_r),
        weighted_f1=float(weighted_f1),
        log_loss=(log_loss_from_proba(y_true, y_proba, num_classes) if y_proba is not None else None),
        per_class_precision=np.asarray(precision, dtype=np.float64),
        per_class_recall=np.asarray(recall, dtype=np.float64),
        per_class_f1=np.asarray(f1, dtype=np.float64),
        per_class_support=np.asarray(support, dtype=np.int64),
        confusion_matrix=cm,
        confusion_matrix_normalized=cm_norm,
        num_samples=int(len(y_true)),
        num_classes=num_classes,
    )
    for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                 "weighted_precision", "weighted_recall", "weighted_f1"):
        if not math.isfinite(getattr(result, name)):
            raise RuntimeError(f"Non-finite metric computed: {name}.")
    return result


def macro_f1_only(
    y_true: np.ndarray, y_pred: np.ndarray, *, num_classes: int = NUM_CLASSES
) -> float:
    """Lightweight macro-F1 with fixed labels (for early-stopping checks)."""
    _, _, f1, _ = precision_recall_fscore_support(
        np.asarray(y_true, dtype=np.int64),
        np.asarray(y_pred, dtype=np.int64),
        labels=np.arange(num_classes, dtype=np.int64),
        average="macro",
        zero_division=0,
    )
    return float(f1)


def evaluate_in_chunks(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    chunk_size: int = 50_000,
) -> MetricsResult:
    """Predict ``X`` in chunks and compute metrics over all samples.

    ``predict_proba_fn(chunk)`` must return an ``(n_chunk, num_classes)``
    probability matrix; predictions are its row-wise argmax. Probabilities
    are retained as float32 (N×K) only for the final log-loss computation.
    """
    X = np.asarray(X)
    y_true = np.asarray(y_true, dtype=np.int64)
    if X.shape[0] != len(y_true):
        raise ValueError("X and y_true row counts differ.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    predictions = np.empty(len(y_true), dtype=np.int64)
    proba_all = np.empty((len(y_true), num_classes), dtype=np.float32)
    for start in range(0, len(y_true), chunk_size):
        end = min(start + chunk_size, len(y_true))
        proba = np.asarray(predict_proba_fn(X[start:end]))
        if proba.shape != (end - start, num_classes):
            raise ValueError(
                f"predict_proba_fn returned shape {proba.shape}, "
                f"expected ({end - start}, {num_classes})."
            )
        if not np.isfinite(proba).all():
            raise ValueError("Non-finite predicted probabilities.")
        proba_all[start:end] = proba.astype(np.float32, copy=False)
        predictions[start:end] = np.argmax(proba, axis=1)
    return compute_metrics(y_true, predictions, num_classes=num_classes, y_proba=proba_all)


def metrics_to_dict(result: MetricsResult, class_names: list[str]) -> dict[str, Any]:
    """JSON-serializable summary with per-class records (all classes kept)."""
    return {
        "accuracy": result.accuracy,
        "macro_precision": result.macro_precision,
        "macro_recall": result.macro_recall,
        "macro_f1": result.macro_f1,
        "weighted_precision": result.weighted_precision,
        "weighted_recall": result.weighted_recall,
        "weighted_f1": result.weighted_f1,
        "log_loss": result.log_loss,
        "num_samples": result.num_samples,
        "num_classes": result.num_classes,
        "class_names": list(class_names),
        "per_class_metrics": [
            {
                "class_index": int(i),
                "class_name": str(name),
                "precision": float(result.per_class_precision[i]),
                "recall": float(result.per_class_recall[i]),
                "f1_score": float(result.per_class_f1[i]),
                "support": int(result.per_class_support[i]),
            }
            for i, name in enumerate(class_names)
        ],
        "confusion_matrix_shape": [int(result.num_classes), int(result.num_classes)],
        "confusion_matrix_total": int(result.confusion_matrix.sum()),
    }


def per_class_dataframe(result: MetricsResult, class_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "class_index": np.arange(result.num_classes, dtype=np.int64),
            "class_name": list(class_names),
            "precision": result.per_class_precision,
            "recall": result.per_class_recall,
            "f1_score": result.per_class_f1,
            "support": result.per_class_support,
        }
    )


def confusion_dataframe(
    matrix: np.ndarray, class_names: list[str]
) -> pd.DataFrame:
    df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    df.index.name = "actual"
    df.columns.name = "predicted"
    return df


# Re-exported for callers that prefer the sklearn name in reports.
__all__.append("log_loss")
