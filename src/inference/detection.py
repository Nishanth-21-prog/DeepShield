"""Structured detection results for the frozen model (Phase 6.2).

A detection result is a description of one model prediction -- nothing
more. It carries no severity score, no alert threshold, no automated
blocking or response action, and it does not imply that a prediction is
a confirmed attack.

Confidence semantics (inherited from ``src/visualizer/inference.py``):
``confidence`` is the predicted-class probability produced by the frozen
LightGBM booster. It is **not calibrated** -- it is not a calibrated
probability and must not be treated as one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.inference.config import SCHEMA_VERSION
from src.inference.schema import BENIGN_CLASS_NAME


def _check_probability(field_name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{field_name} must be a finite probability in [0, 1], got {value!r}.")
    return v


@dataclass(frozen=True)
class ClassScore:
    """One entry of a top-k prediction list."""

    class_index: int
    class_name: str
    probability: float

    def __post_init__(self) -> None:
        if isinstance(self.class_index, bool) or int(self.class_index) < 0:
            raise ValueError(f"class_index must be a non-negative integer, got {self.class_index!r}.")
        object.__setattr__(self, "class_index", int(self.class_index))
        if not self.class_name:
            raise ValueError("class_name must be non-empty.")
        object.__setattr__(self, "probability", _check_probability("probability", self.probability))

    def to_dict(self) -> dict:
        return {
            "class_index": int(self.class_index),
            "class_name": str(self.class_name),
            "probability": float(self.probability),
        }


@dataclass(frozen=True)
class DetectionResult:
    """One frozen-model prediction in structured form.

    ``is_attack_prediction`` means only that the predicted class is some
    class other than BENIGN. ``attack_probability`` is the derived value
    ``1 - benign_probability``. ``confidence`` is the uncalibrated
    predicted-class probability (see module docstring).
    """

    predicted_class_index: int
    predicted_class_name: str
    is_benign_prediction: bool
    is_attack_prediction: bool
    confidence: float
    benign_probability: float
    attack_probability: float
    probabilities: tuple[float, ...]
    model_experiment: str
    best_iteration: int
    checkpoint_sha256: str
    top_predictions: tuple[ClassScore, ...] = ()
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or int(self.schema_version) < 1:
            raise ValueError(f"schema_version must be a positive integer, got {self.schema_version!r}.")
        object.__setattr__(self, "schema_version", int(self.schema_version))

        probs = tuple(float(p) for p in self.probabilities)
        if not probs:
            raise ValueError("probabilities must be non-empty.")
        for p in probs:
            _check_probability("probabilities entry", p)
        object.__setattr__(self, "probabilities", probs)

        if isinstance(self.predicted_class_index, bool):
            raise ValueError("predicted_class_index must be an integer.")
        idx = int(self.predicted_class_index)
        if not (0 <= idx < len(probs)):
            raise ValueError(
                f"predicted_class_index {idx} out of range for {len(probs)} probabilities."
            )
        object.__setattr__(self, "predicted_class_index", idx)
        if not self.predicted_class_name:
            raise ValueError("predicted_class_name must be non-empty.")

        object.__setattr__(self, "confidence", _check_probability("confidence", self.confidence))
        object.__setattr__(
            self, "benign_probability", _check_probability("benign_probability", self.benign_probability)
        )
        object.__setattr__(
            self, "attack_probability", _check_probability("attack_probability", self.attack_probability)
        )
        if not math.isclose(self.attack_probability, 1.0 - self.benign_probability, abs_tol=1e-6):
            raise ValueError(
                "attack_probability must equal 1 - benign_probability "
                f"(got attack={self.attack_probability}, benign={self.benign_probability})."
            )

        is_benign = bool(self.is_benign_prediction)
        is_attack = bool(self.is_attack_prediction)
        object.__setattr__(self, "is_benign_prediction", is_benign)
        object.__setattr__(self, "is_attack_prediction", is_attack)
        if is_benign == is_attack:
            raise ValueError(
                "Exactly one of is_benign_prediction / is_attack_prediction must be True."
            )
        if is_benign != (self.predicted_class_name == BENIGN_CLASS_NAME):
            raise ValueError(
                "is_benign_prediction is inconsistent with predicted_class_name "
                f"{self.predicted_class_name!r}."
            )
        if not math.isclose(self.confidence, probs[idx], abs_tol=1e-6):
            raise ValueError(
                "confidence must equal probabilities[predicted_class_index] "
                "(the uncalibrated predicted-class probability)."
            )

        tops = tuple(self.top_predictions)
        for entry in tops:
            if not isinstance(entry, ClassScore):
                raise ValueError("top_predictions entries must be ClassScore instances.")
            if entry.class_index >= len(probs):
                raise ValueError("top_predictions class_index out of range.")
        object.__setattr__(self, "top_predictions", tops)

        if not self.model_experiment:
            raise ValueError("model_experiment must be non-empty.")
        # Results always carry the producing model's best iteration (200
        # for the frozen model). There is no "unspecified" value: a result
        # without positive provenance is not constructible.
        if isinstance(self.best_iteration, bool) or int(self.best_iteration) < 1:
            raise ValueError(f"best_iteration must be a positive integer, got {self.best_iteration!r}.")
        object.__setattr__(self, "best_iteration", int(self.best_iteration))
        if not self.checkpoint_sha256:
            raise ValueError("checkpoint_sha256 must be non-empty.")

    def to_dict(self) -> dict:
        """JSON-serializable form of this result."""
        return {
            "schema_version": int(self.schema_version),
            "predicted_class_index": int(self.predicted_class_index),
            "predicted_class_name": str(self.predicted_class_name),
            "is_benign_prediction": bool(self.is_benign_prediction),
            "is_attack_prediction": bool(self.is_attack_prediction),
            "confidence": float(self.confidence),
            "benign_probability": float(self.benign_probability),
            "attack_probability": float(self.attack_probability),
            "probabilities": [float(p) for p in self.probabilities],
            "top_predictions": [entry.to_dict() for entry in self.top_predictions],
            "model_experiment": str(self.model_experiment),
            "best_iteration": int(self.best_iteration),
            "checkpoint_sha256": str(self.checkpoint_sha256),
        }


__all__ = ["ClassScore", "DetectionResult"]
