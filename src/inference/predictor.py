"""Predictor over one already-verified frozen booster (Phase 6.2).

Input contract -- read this before calling:

* Inputs here are **already-preprocessed** features: the frozen model's
  65 features, in canonical metadata order, with training-time median
  imputation and robust scaling already applied. This module does **not**
  apply raw-record preprocessing (that is a later phase), and it never
  silently reorders, imputes, clips, or repairs anything.
* Positional ``numpy`` arrays are accepted on the caller's responsibility:
  the caller must guarantee column order. Named inputs are checked
  exactly: a DataFrame-like input must carry the schema feature names in
  canonical order (missing/extra/duplicate/reordered names are rejected);
  a ``Mapping`` single record must contain exactly the schema feature
  names (any insertion order -- values are taken by name).
* Non-numeric, boolean, complex, NaN, and infinite values are rejected.
* Memory is bounded by hard ceilings, not caller discretion: batches are
  capped at ``max_batch_rows`` (never above ``cfg.MAX_BATCH_ROWS``), the
  validated float32 input copy is therefore bounded, and booster calls run
  in bounded internal chunks whose probability matrices are released per
  chunk. What *is* retained, by design, is the assembled ``(n, 15)``
  float64 probability matrix that ``predict_proba_preprocessed`` returns
  (plus, for ``detect_preprocessed_batch``, the caller-owned result list).
  There is no other accumulation and no way to raise the caps at runtime.

``confidence`` in results is the predicted-class probability from the
booster. It is **not calibrated**.

The booster is dependency-injected (duck-typed ``predict``), mirroring
``src/visualizer/inference.py``, so this module does not import LightGBM.
Use :meth:`FrozenDetector.load` for the verified production path.
"""

from __future__ import annotations

import inspect
import math
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from src.inference import config as cfg
from src.inference.detection import ClassScore, DetectionResult
from src.inference.schema import FeatureSchema

if TYPE_CHECKING:
    from src.inference.model import FrozenModelIdentity

# Internal misuse guard (Phase 6.2 review remediation, H1): only
# FrozenDetector.load() (via _from_identity) and the explicit synthetic-test
# seam may construct a detector. This token prevents *accidental* direct
# construction that would stamp genuine frozen-model provenance onto an
# arbitrary booster; it is not an unbreakable Python security boundary --
# in-process code that deliberately imports this private name can bypass
# it, which is exactly the trusted-caller boundary for this library.
_CONSTRUCTION_TOKEN = object()


def _require_int(name: str, value: Any, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum or (maximum is not None and v > maximum):
        bound = f"<= {maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}, got {v}.")
    return v


class FrozenDetector:
    """Detector over one verified frozen booster.

    Construction is restricted: ``FrozenDetector.load()`` is the production
    entry point and the only public way to obtain a detector. Direct
    construction requires the private construction token and a verified
    ``FrozenModelIdentity``; provenance in every result (experiment, best
    iteration, checkpoint SHA-256) is taken from that identity object and
    cannot be supplied or overridden by callers. ``_from_identity`` is the
    explicit internal seam used by ``load()`` and by synthetic tests.
    """

    def __init__(
        self,
        booster,
        *,
        identity: "FrozenModelIdentity",
        _token=None,
        proba_row_sum_atol: float = cfg.PROBA_ROW_SUM_ATOL,
        chunk_size: int = cfg.DEFAULT_CHUNK_SIZE,
        max_batch_rows: int = cfg.MAX_BATCH_ROWS,
    ) -> None:
        if _token is not _CONSTRUCTION_TOKEN:
            raise TypeError(
                "FrozenDetector must be constructed via FrozenDetector.load() "
                "(or the internal _from_identity() seam in tests). Direct "
                "construction is refused so that detection provenance can "
                "only originate from a verified FrozenModelIdentity."
            )
        if booster is None or not hasattr(booster, "predict"):
            raise ValueError("A booster with predict() is required.")
        schema = getattr(identity, "schema", None)
        if not isinstance(schema, FeatureSchema):
            raise ValueError("identity must carry a FeatureSchema (identity.schema).")
        experiment = getattr(identity, "experiment", None)
        if not experiment or not isinstance(experiment, str):
            raise ValueError("identity.experiment must be a non-empty string.")
        best_iteration = _require_int(
            "identity.best_iteration", getattr(identity, "best_iteration", None), minimum=1
        )
        checkpoint_sha256 = getattr(identity, "checkpoint_sha256", None)
        if not checkpoint_sha256 or not isinstance(checkpoint_sha256, str):
            raise ValueError("identity.checkpoint_sha256 must be a non-empty string.")
        atol = float(proba_row_sum_atol)
        if not math.isfinite(atol) or atol < 0 or atol > cfg.MAX_PROBA_ROW_SUM_ATOL:
            raise ValueError(
                f"proba_row_sum_atol must be finite and within "
                f"[0, {cfg.MAX_PROBA_ROW_SUM_ATOL}], got {proba_row_sum_atol!r}."
            )
        max_batch_rows = _require_int(
            "max_batch_rows", max_batch_rows, minimum=1, maximum=cfg.MAX_BATCH_ROWS
        )
        chunk_size = _require_int("chunk_size", chunk_size, minimum=1, maximum=max_batch_rows)

        self._booster = booster
        self._schema = schema
        self._experiment = experiment
        self._best_iteration = best_iteration
        self._checkpoint_sha256 = checkpoint_sha256
        self._tol = atol
        self._chunk_size = chunk_size
        self._max_batch_rows = max_batch_rows
        # Serialize raw booster calls: thread-safety of a shared booster is
        # not part of this contract, so concurrent callers queue instead.
        self._predict_lock = threading.Lock()

    # -- verified construction -------------------------------------------

    @classmethod
    def _from_identity(
        cls,
        booster,
        identity: "FrozenModelIdentity",
        *,
        proba_row_sum_atol: float = cfg.PROBA_ROW_SUM_ATOL,
        chunk_size: int = cfg.DEFAULT_CHUNK_SIZE,
        max_batch_rows: int = cfg.MAX_BATCH_ROWS,
    ) -> "FrozenDetector":
        """Internal construction seam: wrap an already-verified booster.

        Used by ``load()`` with the identity returned by the fail-closed
        loader, and by synthetic tests with fabricated identities (their
        provenance strings are synthetic and confined to tests).
        """
        return cls(
            booster,
            identity=identity,
            _token=_CONSTRUCTION_TOKEN,
            proba_row_sum_atol=proba_row_sum_atol,
            chunk_size=chunk_size,
            max_batch_rows=max_batch_rows,
        )

    @classmethod
    def load(
        cls,
        *,
        booster_loader=None,
        checkpoint_path=cfg.CHECKPOINT_PATH,
        config_path=cfg.CONFIG_PATH,
        validation_metrics_path=cfg.VALIDATION_METRICS_PATH,
        metadata_path=cfg.METADATA_PATH,
        proba_row_sum_atol: float = cfg.PROBA_ROW_SUM_ATOL,
        chunk_size: int = cfg.DEFAULT_CHUNK_SIZE,
        max_batch_rows: int = cfg.MAX_BATCH_ROWS,
    ) -> "FrozenDetector":
        """Load + verify the frozen booster, then wrap it (fail-closed).

        This is the production entry point. Identity expectations are
        always the pinned constants in ``src.inference.config`` -- there
        are deliberately no ``expected_*`` overrides at this layer (they
        exist only on the lower-level ``load_frozen_model`` seam).
        ``booster_loader`` is the synthetic-test seam: when injected, the
        real checkpoint is never touched by the loader, but all
        hash/identity checks still run on the injected files. Tests also
        monkeypatch the ``src.inference.config`` identity constants for
        positive synthetic end-to-end coverage of this method.
        """
        if validation_metrics_path is None:
            raise ValueError(
                "FrozenDetector.load() requires a validation metrics path "
                "for the pinned best-iteration check; skipping it is only "
                "available via the load_frozen_model() seam."
            )
        from src.inference.model import load_frozen_model

        booster, identity = load_frozen_model(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            validation_metrics_path=validation_metrics_path,
            metadata_path=metadata_path,
            booster_loader=booster_loader,
        )
        return cls._from_identity(
            booster,
            identity,
            proba_row_sum_atol=proba_row_sum_atol,
            chunk_size=chunk_size,
            max_batch_rows=max_batch_rows,
        )

    # -- introspection ----------------------------------------------------

    @property
    def schema(self) -> FeatureSchema:
        return self._schema

    @property
    def features(self) -> tuple[str, ...]:
        return self._schema.features

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._schema.class_names

    @property
    def benign_index(self) -> int:
        return self._schema.benign_index

    @property
    def experiment(self) -> str:
        return self._experiment

    @property
    def best_iteration(self) -> int:
        return self._best_iteration

    @property
    def checkpoint_sha256(self) -> str:
        return self._checkpoint_sha256

    # -- input validation -------------------------------------------------

    @staticmethod
    def _as_finite_float32(raw: Any, what: str) -> np.ndarray:
        arr = np.asarray(raw)
        if arr.dtype.kind not in "fiu":
            raise ValueError(
                f"{what} must contain real numeric values only; got dtype {arr.dtype}. "
                "Boolean, string, complex, and object inputs are rejected."
            )
        out = arr.astype(np.float32, copy=False)
        if not np.isfinite(out).all():
            raise ValueError(f"{what} contains NaN or infinite values.")
        return np.ascontiguousarray(out)

    def _validate_matrix(self, X) -> np.ndarray:
        """Validate a 2-D already-preprocessed batch -> float32 (n, 65)."""
        if hasattr(X, "columns") and hasattr(X, "to_numpy"):  # DataFrame-like
            self._schema.validate_feature_names(list(X.columns))
            # Row/shape checks BEFORE to_numpy(): materializing an oversized
            # frame only to reject it would defeat the memory bound.
            shape = getattr(X, "shape", None)
            if shape is not None:
                if len(shape) != 2 or shape[1] != self._schema.num_features:
                    raise ValueError(
                        f"Feature matrix shape {shape} != "
                        f"(n, {self._schema.num_features})."
                    )
                if shape[0] == 0:
                    raise ValueError("Cannot predict an empty batch.")
                if shape[0] > self._max_batch_rows:
                    raise ValueError(
                        f"Batch of {shape[0]} rows exceeds max_batch_rows="
                        f"{self._max_batch_rows}; split the input into bounded chunks."
                    )
            raw = np.asarray(X.to_numpy())
        else:
            raw = np.asarray(X)
            if raw.dtype.kind not in "fiu":
                raise ValueError(
                    "Preprocessed batch must contain real numeric values only; "
                    f"got dtype {raw.dtype}. Boolean, string, complex, and "
                    "object inputs are rejected."
                )
        if raw.ndim != 2 or raw.shape[1] != self._schema.num_features:
            raise ValueError(
                f"Feature matrix shape {raw.shape} != (n, {self._schema.num_features}). "
                "Positional arrays must already be in canonical metadata feature order."
            )
        if raw.shape[0] == 0:
            raise ValueError("Cannot predict an empty batch.")
        if raw.shape[0] > self._max_batch_rows:
            raise ValueError(
                f"Batch of {raw.shape[0]} rows exceeds max_batch_rows="
                f"{self._max_batch_rows}; split the input into bounded chunks."
            )
        return self._as_finite_float32(raw, "Preprocessed feature matrix")

    def _validate_single(self, x) -> np.ndarray:
        """Validate one already-preprocessed record -> float32 (1, 65)."""
        if isinstance(x, Mapping):
            keys = list(x.keys())
            missing = [f for f in self._schema.features if f not in x]
            extra = [k for k in keys if k not in self._schema.features]
            if missing or extra:
                raise ValueError(
                    "Named record must contain exactly the schema features "
                    f"(missing={missing}, extra={extra})."
                )
            values = [x[f] for f in self._schema.features]
            for name, value in zip(self._schema.features, values):
                if isinstance(value, bool) or value is None or isinstance(
                    value, (str, bytes, complex)
                ):
                    raise ValueError(
                        f"Feature {name!r} must be a real number, got {value!r}."
                    )
            raw = np.asarray(values)
        elif hasattr(x, "columns") and hasattr(x, "to_numpy"):
            raise ValueError(
                "Single-record prediction takes a 1-D array or a Mapping, "
                "not a DataFrame; use detect_preprocessed_batch for tables."
            )
        else:
            raw = np.asarray(x)
            if raw.ndim != 1:
                raise ValueError(
                    f"Single record must be 1-D with {self._schema.num_features} values, "
                    f"got shape {raw.shape}. Use a Mapping for named input."
                )
        if raw.ndim != 2 and raw.shape != (self._schema.num_features,):
            raise ValueError(
                f"Single record must have {self._schema.num_features} values, got shape {raw.shape}."
            )
        return self._as_finite_float32(raw.reshape(1, -1), "Preprocessed feature vector")

    # -- raw booster call + output validation -----------------------------

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        predict = self._booster.predict
        with self._predict_lock:
            try:
                params = inspect.signature(predict).parameters
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Cannot verify booster.predict accepts num_iteration; "
                    "refusing to guess the iteration count."
                ) from exc
            accepts = "num_iteration" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if not accepts:
                # Deliberately stricter than the evaluator/visualizer
                # fallback: silently predicting without the frozen best
                # iteration could mask a wrong booster.
                raise ValueError(
                    "booster.predict does not accept num_iteration="
                    f"{self._best_iteration}; refusing to predict with an "
                    "unverified iteration count."
                )
            return np.asarray(predict(X, num_iteration=int(self._best_iteration)))

    def _validate_proba(self, proba: Any, expected_rows: int) -> np.ndarray:
        arr = np.asarray(proba)
        num_classes = self._schema.num_classes
        if arr.ndim != 2 or arr.shape != (expected_rows, num_classes):
            raise ValueError(
                f"Probability shape {arr.shape} != ({expected_rows}, {num_classes})."
            )
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"Probabilities must be real numeric values, got dtype {arr.dtype}.")
        arr = arr.astype(np.float64, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite predicted probabilities.")
        if np.any(arr < 0) or np.any(arr > 1):
            raise ValueError("Predicted probabilities outside [0, 1].")
        if np.any(np.abs(arr.sum(axis=1) - 1.0) > self._tol):
            raise ValueError(f"Probability rows do not sum to ~1 (atol={self._tol}).")
        return arr

    def _validate_prediction_indices(self, indices: np.ndarray) -> None:
        idx = np.asarray(indices)
        if idx.size and (np.any(idx < 0) or np.any(idx >= self._schema.num_classes)):
            raise ValueError("Predicted class index out of range.")

    def _predict_proba_validated(self, X: np.ndarray) -> np.ndarray:
        """Predict a validated float32 matrix in bounded internal chunks.

        Each chunk's probability matrix is validated then copied into the
        assembled ``(n, num_classes)`` float64 result that is returned;
        chunk matrices are released per iteration, the assembled matrix
        (bounded by ``max_batch_rows``) is caller-retained.
        """
        n_rows = len(X)
        if n_rows <= self._chunk_size:
            return self._validate_proba(self._raw_predict(X), n_rows)
        out = np.empty((n_rows, self._schema.num_classes), dtype=np.float64)
        for start in range(0, n_rows, self._chunk_size):
            end = min(start + self._chunk_size, n_rows)
            chunk_proba = self._validate_proba(self._raw_predict(X[start:end]), end - start)
            out[start:end] = chunk_proba
            # chunk_proba is rebound next iteration, releasing the matrix.
        return out

    # -- public prediction ------------------------------------------------

    def predict_proba_preprocessed(self, X) -> np.ndarray:
        """Probabilities for an already-preprocessed (n, 65) batch.

        ``X`` is a positional numeric array in canonical feature order, or
        a DataFrame-like whose columns equal the schema features exactly.
        Returns a validated ``(n, 15)`` float64 probability matrix.
        """
        return self._predict_proba_validated(self._validate_matrix(X))

    def _validate_top_k(self, top_k: int) -> int:
        return _require_int(
            "top_k", top_k, minimum=0, maximum=self._schema.num_classes
        )

    def _result_from_row(self, row: np.ndarray, *, top_k: int) -> DetectionResult:
        predicted_idx = int(np.argmax(row))
        self._validate_prediction_indices(np.asarray([predicted_idx]))
        benign_idx = self._schema.benign_index
        benign_probability = float(row[benign_idx])
        tops: tuple[ClassScore, ...] = ()
        if top_k:
            order = np.argsort(-row, kind="stable")[:top_k]
            tops = tuple(
                ClassScore(
                    class_index=int(i),
                    class_name=self._schema.class_names[int(i)],
                    probability=float(row[int(i)]),
                )
                for i in order
            )
        return DetectionResult(
            predicted_class_index=predicted_idx,
            predicted_class_name=self._schema.class_names[predicted_idx],
            is_benign_prediction=predicted_idx == benign_idx,
            is_attack_prediction=predicted_idx != benign_idx,
            confidence=float(row[predicted_idx]),
            benign_probability=benign_probability,
            attack_probability=1.0 - benign_probability,
            probabilities=tuple(float(v) for v in row),
            top_predictions=tops,
            model_experiment=self._experiment,
            best_iteration=self._best_iteration,
            checkpoint_sha256=self._checkpoint_sha256,
        )

    def detect_preprocessed_one(self, x, *, top_k: int = cfg.DEFAULT_TOP_K) -> DetectionResult:
        """Detect one already-preprocessed record.

        ``x`` is a 1-D numeric array of length ``schema.num_features``
        (65 for the frozen model) in canonical order, or a
        ``Mapping`` with exactly the schema feature names. Returns a
        :class:`DetectionResult`; see module docstring for the
        uncalibrated-confidence contract.
        """
        top_k = self._validate_top_k(top_k)
        proba = self._predict_proba_validated(self._validate_single(x))
        return self._result_from_row(proba[0], top_k=top_k)

    def detect_preprocessed_batch(self, X, *, top_k: int = cfg.DEFAULT_TOP_K) -> list[DetectionResult]:
        """Detect an already-preprocessed (n, 65) batch, in input order.

        Bounded by the hard ``max_batch_rows`` ceiling; internally
        predicted in chunks. Memory retained during the call: the bounded
        float32 input copy, the assembled ``(n, 15)`` float64 probability
        matrix, and the returned list of ``DetectionResult`` objects
        (caller-owned) -- split larger inputs into bounded batches
        instead of raising the cap.
        """
        top_k = self._validate_top_k(top_k)
        proba = self._predict_proba_validated(self._validate_matrix(X))
        return [self._result_from_row(row, top_k=top_k) for row in proba]


__all__ = ["FrozenDetector"]
