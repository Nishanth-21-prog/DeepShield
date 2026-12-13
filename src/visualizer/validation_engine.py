"""Streaming validation engine for the visualizer (Phase V2.2).

Processes the permitted validation CSV one chunk at a time through an
already-verified ``FrozenModelPredictor`` (duck-typed: ``predict_proba``
plus ``class_names``), accumulating only a KxK confusion matrix, a
log-loss sum, and scalar counters — feature rows and probability matrices
are released per chunk, never retained. This is offline CIC-IDS2017
validation inference, not live traffic. No fitting/training occurs.

Metric definitions (fixed labels 0..K-1, zero-division → 0.0):
- Per-class precision/recall/F1 from the confusion matrix (TP/(TP+FP),
  TP/support, harmonic mean).
- Macro = unweighted mean over classes; weighted = support-weighted.
- Attack-to-BENIGN errors: attack rows whose predicted class is BENIGN
  (missed attacks — the primary NIDS failure mode).
- BENIGN-to-attack errors: BENIGN rows predicted as any attack.
- Attack detection rate: attacks predicted as any attack / all attacks.
- BENIGN false-positive rate: BENIGN predicted as attack / BENIGN support.
"""

import threading
import time
from contextlib import closing
from dataclasses import dataclass, field

import numpy as np

from src.visualizer import config as cfg
from src.visualizer.data_loader import iter_validation_chunks

DEFAULT_VALIDATION_CHUNK_SIZE = 10_000
LOG_LOSS_EPS = 1e-15


class ValidationCancelled(Exception):
    """Internal control-flow marker (not raised to callers; see status)."""


@dataclass
class ValidationProgress:
    rows_processed: int
    chunks_processed: int
    status: str  # running | completed | cancelled | error
    elapsed_seconds: float
    expected_rows: int | None = None
    # Predictions actually produced so far (one per processed row, only
    # incremented after a chunk's probabilities and argmax succeeded).
    predictions_completed: int = 0


@dataclass
class ValidationSummary:
    status: str  # completed | cancelled | error
    total_rows: int
    chunks_processed: int
    elapsed_seconds: float
    throughput_rows_per_second: float
    confusion_matrix: list
    confusion_matrix_normalized: list
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    log_loss: float
    per_class_metrics: list = field(default_factory=list)
    benign_support: int = 0
    benign_recall: float = 0.0
    benign_precision: float = 0.0
    total_attack_samples: int = 0
    attacks_misclassified_as_benign: int = 0
    benign_misclassified_as_attacks: int = 0
    attack_detection_rate: float = 0.0
    benign_false_positive_rate: float = 0.0
    correct_predictions: int = 0
    incorrect_predictions: int = 0
    error: str | None = None
    chunk_size: int = DEFAULT_VALIDATION_CHUNK_SIZE
    predictions_completed: int = 0


class ValidationEngine:
    """One-at-a-time streaming validator over an injected predictor."""

    def __init__(self, predictor, integrity, *, chunk_size=DEFAULT_VALIDATION_CHUNK_SIZE,
                 expected_rows=cfg.EXPECTED_VALIDATION_ROWS, chunk_factory=None):
        if predictor is None or not hasattr(predictor, "predict_proba"):
            raise ValueError("A predictor with predict_proba() is required.")
        if not (0 < int(chunk_size) <= cfg.MAX_CHUNK_SIZE):
            raise ValueError(
                f"chunk_size must be in (0, {cfg.MAX_CHUNK_SIZE}], got {chunk_size!r}."
            )
        self._predictor = predictor
        self._features = list(integrity.features)
        self._label_mapping = dict(integrity.label_mapping)
        self._class_names = list(integrity.class_names)
        self._chunk_size = int(chunk_size)
        self._expected_rows = None if expected_rows is None else int(expected_rows)
        self._chunk_factory = chunk_factory
        self._cancel_event = threading.Event()
        self._running = False
        self._last_summary: ValidationSummary | None = None
        self._run_started: float | None = None
        self._reset_accumulators()

    def _reset_accumulators(self):
        k = len(self._class_names)
        self._cm = np.zeros((k, k), dtype=np.int64)
        self._log_loss_sum = 0.0
        self._rows = 0
        self._chunks = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_summary(self) -> ValidationSummary | None:
        return self._last_summary

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def current_counters(self) -> dict:
        """Authoritative session counters from the live accumulators.

        Rows and predictions advance together only after a chunk has been
        fully predicted and accumulated, so partial counters after
        cancellation/errors always reflect work actually completed.
        """
        return {"rows": int(self._rows), "predictions": int(self._rows)}

    def progress_snapshot(self) -> ValidationProgress:
        """Current progress without running (0/0 before the first run)."""
        if self._running:
            status = "running"
            elapsed = (
                time.perf_counter() - self._run_started
                if self._run_started is not None else 0.0
            )
        elif self._last_summary is not None:
            status = self._last_summary.status
            elapsed = self._last_summary.elapsed_seconds
        else:
            status, elapsed = "running", 0.0
        return ValidationProgress(
            rows_processed=int(self._rows),
            chunks_processed=int(self._chunks),
            status=status,
            elapsed_seconds=float(elapsed),
            expected_rows=self._expected_rows,
            predictions_completed=int(self._rows),
        )

    def _default_chunks(self):
        return iter_validation_chunks(
            self._features,
            self._label_mapping,
            chunk_size=self._chunk_size,
            expected_rows=(
                self._expected_rows
                if self._expected_rows is not None
                else cfg.EXPECTED_VALIDATION_ROWS
            ),
        )

    def run(self, on_progress=None) -> ValidationSummary:
        """Process all chunks (or until cancelled). Returns a summary.

        Raises RuntimeError if a run is already in progress, and propagates
        data/model errors (recording an `error` summary first). Cancelled
        runs return a summary with status `cancelled` rather than raising.
        """
        if self._running:
            raise RuntimeError("Validation run already in progress.")
        self._reset_accumulators()
        self._cancel_event.clear()
        self._running = True
        started = time.perf_counter()
        self._run_started = started
        status = "completed"
        error_text = None
        k = len(self._class_names)
        try:
            factory = self._chunk_factory or self._default_chunks
            with closing(factory()) as chunks:
                for X_chunk, y_chunk in chunks:
                    if self._cancel_event.is_set():
                        status = "cancelled"
                        break
                    y_chunk = np.asarray(y_chunk)
                    if y_chunk.min(initial=0) < 0 or y_chunk.max(initial=0) >= k:
                        raise ValueError("Validation label index out of range.")
                    proba = self._predictor.predict_proba(X_chunk)
                    if proba.shape != (len(X_chunk), k):
                        raise ValueError(
                            f"Probability shape {proba.shape} != ({len(X_chunk)}, {k})."
                        )
                    y_pred = np.argmax(proba, axis=1).astype(np.int64)
                    self._cm += np.bincount(
                        y_chunk.astype(np.int64) * k + y_pred,
                        minlength=k * k,
                    ).reshape(k, k)
                    picked = np.clip(
                        proba[np.arange(len(y_chunk)), y_chunk],
                        LOG_LOSS_EPS, 1.0,
                    )
                    self._log_loss_sum += float(-np.log(picked).sum())
                    self._rows += len(y_chunk)
                    self._chunks += 1
                    del X_chunk, y_chunk, proba, y_pred, picked
                    if on_progress is not None:
                        on_progress(ValidationProgress(
                            rows_processed=self._rows,
                            chunks_processed=self._chunks,
                            status="running",
                            elapsed_seconds=time.perf_counter() - started,
                            expected_rows=self._expected_rows,
                            predictions_completed=self._rows,
                        ))
            if status == "completed" and self._expected_rows is not None \
                    and self._rows != self._expected_rows:
                raise ValueError(
                    f"Processed row count {self._rows} != expected "
                    f"{self._expected_rows}."
                )
        except BaseException as exc:
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            self._last_summary = self._build_summary(status, started, error_text)
            raise
        finally:
            self._running = False
        self._last_summary = self._build_summary(status, started, error_text)
        if on_progress is not None:
            on_progress(ValidationProgress(
                rows_processed=self._rows,
                chunks_processed=self._chunks,
                status=status,
                elapsed_seconds=self._last_summary.elapsed_seconds,
                expected_rows=self._expected_rows,
                predictions_completed=self._rows,
            ))
        return self._last_summary

    def _build_summary(self, status, started, error_text):
        cm = self._cm
        k = len(self._class_names)
        support = cm.sum(axis=1).astype(np.float64)
        tp = np.diag(cm).astype(np.float64)
        predicted_totals = cm.sum(axis=0).astype(np.float64)
        precision = np.divide(tp, predicted_totals, out=np.zeros_like(tp),
                              where=predicted_totals > 0)
        recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
        f1 = np.divide(2.0 * precision * recall, precision + recall,
                       out=np.zeros_like(tp), where=(precision + recall) > 0)
        row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
        cm_norm = np.divide(cm.astype(np.float64), row_sums,
                            out=np.zeros_like(cm, dtype=np.float64),
                            where=row_sums > 0)
        benign_idx = self._class_names.index("BENIGN") if "BENIGN" in self._class_names else None
        if benign_idx is None:
            benign_support = 0
            atk_to_benign = ben_to_attack = 0
            total_attacks = 0
        else:
            benign_support = int(support[benign_idx])
            attack_idx = [i for i in range(k) if i != benign_idx]
            total_attacks = int(support[attack_idx].sum())
            atk_to_benign = int(cm[attack_idx, benign_idx].sum())
            ben_to_attack = int(cm[benign_idx, attack_idx].sum())
        elapsed = max(0.0, time.perf_counter() - started)
        correct = int(tp.sum())
        return ValidationSummary(
            status=status,
            total_rows=int(self._rows),
            chunks_processed=int(self._chunks),
            elapsed_seconds=float(elapsed),
            throughput_rows_per_second=(
                float(self._rows / elapsed) if elapsed > 0 else 0.0
            ),
            confusion_matrix=cm.astype(int).tolist(),
            confusion_matrix_normalized=cm_norm.tolist(),
            accuracy=float(correct / self._rows) if self._rows else 0.0,
            macro_precision=float(precision.mean()) if k else 0.0,
            macro_recall=float(recall.mean()) if k else 0.0,
            macro_f1=float(f1.mean()) if k else 0.0,
            weighted_precision=float(np.average(precision, weights=support)) if self._rows else 0.0,
            weighted_recall=float(np.average(recall, weights=support)) if self._rows else 0.0,
            weighted_f1=float(np.average(f1, weights=support)) if self._rows else 0.0,
            log_loss=float(self._log_loss_sum / self._rows) if self._rows else 0.0,
            per_class_metrics=[
                {
                    "class_index": int(i),
                    "class_name": self._class_names[i],
                    "support": int(support[i]),
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1_score": float(f1[i]),
                }
                for i in range(k)
            ],
            benign_support=benign_support,
            benign_recall=float(recall[benign_idx]) if benign_idx is not None else 0.0,
            benign_precision=float(precision[benign_idx]) if benign_idx is not None else 0.0,
            total_attack_samples=total_attacks,
            attacks_misclassified_as_benign=atk_to_benign,
            benign_misclassified_as_attacks=ben_to_attack,
            attack_detection_rate=(
                1.0 - atk_to_benign / total_attacks if total_attacks else 0.0
            ),
            benign_false_positive_rate=(
                ben_to_attack / benign_support if benign_support else 0.0
            ),
            correct_predictions=correct,
            incorrect_predictions=int(self._rows - correct),
            error=error_text,
            chunk_size=int(self._chunk_size),
            predictions_completed=int(self._rows),
        )

    def metrics_snapshot(self) -> ValidationSummary:
        """Current-aggregate summary (status reflects last run/progress)."""
        if self._last_summary is not None:
            return self._last_summary
        return self._build_summary("running", time.perf_counter(), None)


__all__ = [
    "DEFAULT_VALIDATION_CHUNK_SIZE",
    "ValidationCancelled",
    "ValidationProgress",
    "ValidationSummary",
    "ValidationEngine",
]
