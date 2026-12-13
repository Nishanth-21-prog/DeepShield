"""Shared inference interface for the frozen model (Phase V1).

One booster, loaded once through the approved verifier, reused for all
predictions. Confidence means the model's predicted-class probability
(the maximum softmax-like LightGBM probability) — it is **not** a
calibrated probability. No predictions are fabricated: shape, finiteness,
range, row-sum, and class-index validation fail closed. No SHAP/
contribution analysis in V1.
"""

import inspect
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.visualizer import config as cfg
from src.visualizer.integrity import STAGE_INFERENCE_INIT, verify_frozen_model


def _emit_inference_init(on_stage, event, elapsed_seconds):
    if on_stage is None:
        return
    try:
        on_stage(STAGE_INFERENCE_INIT, event, elapsed_seconds)
    except Exception:  # noqa: BLE001 - progress display only
        pass

PROBA_ROW_SUM_ATOL = 1e-3


@dataclass(frozen=True)
class PredictionRecord:
    row_index: int
    predicted_class_index: int
    predicted_class_name: str
    confidence: float  # predicted-class probability; NOT calibrated
    probabilities: tuple[float, ...]
    actual_class_index: int | None = None
    actual_class_name: str | None = None


class FrozenModelPredictor:
    """Predictor over one already-verified booster (dependency-injected)."""

    def __init__(self, booster, *, class_names, n_features,
                 best_iteration=cfg.EXPECTED_BEST_ITERATION,
                 proba_row_sum_atol=PROBA_ROW_SUM_ATOL):
        if booster is None or not hasattr(booster, "predict"):
            raise ValueError("A booster with predict() is required.")
        self._booster = booster
        self._class_names = tuple(class_names)
        self._n_features = int(n_features)
        self._best_iteration = best_iteration
        self._tol = float(proba_row_sum_atol)

    @classmethod
    def from_frozen_model(cls, *, booster_loader=None, on_stage=None, **verify_kwargs):
        """Load+verify the frozen booster once; return (predictor, integrity).

        ``on_stage`` (optional) receives the integrity stages plus an
        ``INITIALIZING INFERENCE ENGINE`` started/completed pair spanning
        verification and predictor construction. It completes only after
        both succeed; failures emit ``failed`` and re-raise.
        """
        import time as _time

        _emit_inference_init(on_stage, "started", None)
        started = _time.perf_counter()
        try:
            booster, integrity = verify_frozen_model(
                booster_loader=booster_loader, on_stage=on_stage, **verify_kwargs
            )
            predictor = cls(
                booster,
                class_names=integrity.class_names,
                n_features=len(integrity.features),
                best_iteration=integrity.best_iteration,
            )
        except BaseException:
            _emit_inference_init(
                on_stage, "failed", _time.perf_counter() - started)
            raise
        _emit_inference_init(
            on_stage, "completed", _time.perf_counter() - started)
        return predictor, integrity

    @property
    def class_names(self):
        return self._class_names

    @property
    def n_features(self):
        return self._n_features

    def _raw_predict(self, X):
        predict = self._booster.predict
        if self._best_iteration is None:
            return np.asarray(predict(X))
        try:
            params = inspect.signature(predict).parameters
        except (TypeError, ValueError):
            params = {}
        accepts = "num_iteration" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if accepts:
            return np.asarray(
                predict(X, num_iteration=int(self._best_iteration))
            )
        return np.asarray(predict(X))

    def _validate_proba(self, proba, expected_rows):
        num_classes = len(self._class_names)
        if proba.ndim != 2 or proba.shape != (expected_rows, num_classes):
            raise ValueError(
                f"Probability shape {proba.shape} != ({expected_rows}, {num_classes})."
            )
        if not np.isfinite(proba).all():
            raise ValueError("Non-finite predicted probabilities.")
        if np.any(proba < 0) or np.any(proba > 1):
            raise ValueError("Predicted probabilities outside [0, 1].")
        if np.any(np.abs(proba.sum(axis=1) - 1.0) > self._tol):
            raise ValueError(
                f"Probability rows do not sum to ~1 (atol={self._tol})."
            )
        return proba

    # Backwards-friendly alias used by tests for the class-index guard.
    def _validate_prediction_indices(self, indices):
        if np.any(indices < 0) or np.any(indices >= len(self._class_names)):
            raise ValueError("Predicted class index out of range.")

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError(
                f"Feature matrix shape {X.shape} != (n, {self._n_features})."
            )
        if not np.isfinite(X).all():
            raise ValueError("Non-finite feature values.")
        return self._validate_proba(self._raw_predict(X), len(X))

    def predict_chunk(self, X, y_true=None, *, start_index=0):
        """Predict one chunk; returns list[PredictionRecord] in row order."""
        proba = self.predict_proba(X)
        predicted = np.argmax(proba, axis=1).astype(np.int64)
        self._validate_prediction_indices(predicted)
        if y_true is not None:
            y_true = np.asarray(y_true)
            if len(y_true) != len(X):
                raise ValueError("y_true length does not match X rows.")
            self._validate_prediction_indices(y_true.astype(np.int64))
        records = []
        for offset in range(len(X)):
            idx = int(predicted[offset])
            actual_idx = None if y_true is None else int(y_true[offset])
            records.append(PredictionRecord(
                row_index=int(start_index) + offset,
                predicted_class_index=idx,
                predicted_class_name=self._class_names[idx],
                confidence=float(proba[offset, idx]),
                probabilities=tuple(float(v) for v in proba[offset]),
                actual_class_index=actual_idx,
                actual_class_name=(
                    None if actual_idx is None
                    else self._class_names[actual_idx]
                ),
            ))
        return records

    def predict_row(self, x, actual_class_index=None) -> PredictionRecord:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        y = (
            None if actual_class_index is None
            else np.array([actual_class_index])
        )
        return self.predict_chunk(x, y)[0]

    def predict_chunks(self, chunks: Iterable[tuple]) -> list[PredictionRecord]:
        """Predict over an iterable of (X, y) chunks, preserving row order."""
        records: list[PredictionRecord] = []
        offset = 0
        for X_chunk, y_chunk in chunks:
            batch = self.predict_chunk(X_chunk, y_chunk, start_index=offset)
            records.extend(batch)
            offset += len(X_chunk)
            del X_chunk, y_chunk, batch
        return records


__all__ = ["PredictionRecord", "FrozenModelPredictor", "PROBA_ROW_SUM_ATOL"]
