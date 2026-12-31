"""Structured security alert for one attack-class prediction (Phase 7.2).

A ``SecurityAlert`` is created from exactly one ``DetectionResult``
whose predicted class is an attack class (never BENIGN, decision
D7-1). It carries no severity score beyond the uniform policy
classification, no status/triage workflow, no raw network features,
no event timestamp, and no blocking or response action.

``confidence_uncalibrated`` is the exact ``confidence`` value copied
from the detection result: the frozen booster's predicted-class
probability. It is **not calibrated** and must not be treated as a
probability that an attack truly occurred.

Validation note (correction A): this module validates the values it
actually receives. ``DetectionResult`` may already have coerced some
upstream inputs (for example booleans or strings passed to its
``float()`` coercions in Phase 6); the alert layer cannot detect
what was originally supplied before that coercion, and it does not
claim to. Values received here -- including any booleans, non-finite
numbers, or out-of-range probabilities present in a hand-built
alert or serialized payload -- are rejected explicitly.

Trusted-caller boundary (audit M-3): provenance fields are copied
from the supplied ``DetectionResult`` at conversion time. This
module does not (and cannot) authenticate that a detection result
originated from the frozen detector; any in-process caller can
hand-build a structurally valid result or alert. The API therefore
assumes a trusted in-process caller. Future storage/CLI boundaries
(Phase 7.3/7.4) must accept only detector-produced results, never
arbitrary untrusted ``DetectionResult`` objects, and must
re-validate data read back from storage.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from src.alerts import config as cfg
from src.alerts.severity import Severity
from src.inference.detection import ClassScore
from src.inference.schema import BENIGN_CLASS_NAME

__all__ = ["SecurityAlert"]


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {v}.")
    return v


def _check_probability(field_name: str, value: Any) -> float:
    # Independent, explicit validation of the received value:
    # booleans are rejected outright (bool is an int subclass), only
    # genuine int/float values are accepted, then finiteness/range.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} must be a real number, got {value!r}."
        )
    try:
        v = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{field_name} is too large to represent as a finite float: {value!r}."
        ) from exc
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{field_name} must be a finite probability in [0, 1], got {value!r}.")
    return v


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _validate_alert_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"alert_id must be a string, got {value!r}.")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"alert_id is not a valid UUID: {value!r}.") from exc
    if parsed.hex != value:
        raise ValueError(
            f"alert_id must be canonical lowercase UUID hexadecimal (32 hex chars, "
            f"no dashes), got {value!r}."
        )
    if parsed.version != 4:
        raise ValueError(f"alert_id must be a version-4 UUID, got {value!r}.")
    return value


def _validate_source_id(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"source_id must be a non-empty string or None, got {value!r}.")
    if len(value) > cfg.MAX_SOURCE_ID_LENGTH:
        raise ValueError(
            f"source_id exceeds {cfg.MAX_SOURCE_ID_LENGTH} characters (got {len(value)})."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("source_id must not contain control characters.")
    return value


def _validate_created_at(value: Any) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"created_at must be a datetime, got {value!r}.")
    offset = value.utcoffset() if value.tzinfo is not None else None
    if offset is None:
        raise ValueError("created_at must be timezone-aware (naive datetimes are rejected).")
    if offset != timedelta(0):
        raise ValueError(f"created_at must be UTC (zero offset), got offset {offset}.")
    return value.astimezone(timezone.utc)


def _render_created_at(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class SecurityAlert:
    """One structured alert for one attack-class model prediction.

    ``is_attack_prediction`` means only that the predicted class is
    some class other than BENIGN. ``confidence_uncalibrated`` is the
    uncalibrated predicted-class probability copied from the
    detection result (see module docstring). ``created_at`` is the
    alert-processing time in UTC, not an event/flow timestamp (no
    such timestamp exists at this layer).
    """

    alert_id: str
    alert_schema_version: int
    detection_schema_version: int
    created_at: datetime
    source_row_index: int
    predicted_class_index: int
    predicted_class_name: str
    is_attack_prediction: bool
    confidence_uncalibrated: float
    benign_probability: float
    attack_probability: float
    probabilities: tuple[float, ...]
    severity: Severity
    severity_policy_version: str
    model_experiment: str
    best_iteration: int
    checkpoint_sha256: str
    source_id: str | None = None
    top_predictions: tuple[ClassScore, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "alert_id", _validate_alert_id(self.alert_id))

        alert_schema_version = _require_int(
            "alert_schema_version", self.alert_schema_version, minimum=1
        )
        if alert_schema_version != cfg.ALERT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported alert_schema_version {alert_schema_version}; "
                f"this build supports {cfg.ALERT_SCHEMA_VERSION}."
            )
        object.__setattr__(self, "alert_schema_version", alert_schema_version)
        object.__setattr__(
            self,
            "detection_schema_version",
            _require_int("detection_schema_version", self.detection_schema_version, minimum=1),
        )

        object.__setattr__(self, "created_at", _validate_created_at(self.created_at))
        object.__setattr__(
            self,
            "source_row_index",
            _require_int("source_row_index", self.source_row_index, minimum=0),
        )

        if not isinstance(self.probabilities, tuple):
            raise ValueError(
                f"probabilities must be a tuple, got {type(self.probabilities).__name__}."
            )
        probs = tuple(_check_probability("probabilities entry", p) for p in self.probabilities)
        if not probs:
            raise ValueError("probabilities must be non-empty.")
        if abs(math.fsum(probs) - 1.0) > cfg.PROBA_SUM_TOLERANCE:
            raise ValueError(
                f"probabilities must sum to ~1 (tolerance {cfg.PROBA_SUM_TOLERANCE}), "
                f"got sum {math.fsum(probs)!r}."
            )
        object.__setattr__(self, "probabilities", probs)

        idx = _require_int("predicted_class_index", self.predicted_class_index, minimum=0)
        if idx >= len(probs):
            raise ValueError(
                f"predicted_class_index {idx} out of range for {len(probs)} probabilities."
            )
        object.__setattr__(self, "predicted_class_index", idx)

        name = _require_nonempty_str("predicted_class_name", self.predicted_class_name)
        object.__setattr__(self, "predicted_class_name", name)
        if name == BENIGN_CLASS_NAME:
            raise ValueError(
                "BENIGN predictions must not produce alerts "
                "(BENIGN is suppressed at the conversion layer)."
            )

        if self.is_attack_prediction is not True:
            raise ValueError("is_attack_prediction must be exactly True for a SecurityAlert.")

        confidence = _check_probability("confidence_uncalibrated", self.confidence_uncalibrated)
        benign_probability = _check_probability("benign_probability", self.benign_probability)
        attack_probability = _check_probability("attack_probability", self.attack_probability)
        object.__setattr__(self, "confidence_uncalibrated", confidence)
        object.__setattr__(self, "benign_probability", benign_probability)
        object.__setattr__(self, "attack_probability", attack_probability)
        if not math.isclose(attack_probability, 1.0 - benign_probability, abs_tol=1e-6):
            raise ValueError(
                "attack_probability must equal 1 - benign_probability "
                f"(got attack={attack_probability}, benign={benign_probability})."
            )
        if not math.isclose(confidence, probs[idx], abs_tol=1e-6):
            raise ValueError(
                "confidence_uncalibrated must equal "
                "probabilities[predicted_class_index] exactly as received."
            )

        if not isinstance(self.severity, Severity):
            raise ValueError(f"severity must be a Severity member, got {self.severity!r}.")
        # Single-member v1 vocabulary; the identity check also guards
        # against future members being smuggled under this policy.
        if self.severity is not Severity.MEDIUM:
            raise ValueError(
                f"severity_policy_version {cfg.SEVERITY_POLICY_VERSION!r} assigns only "
                f"MEDIUM, got {self.severity!r}."
            )
        if not isinstance(self.severity_policy_version, str) or (
            self.severity_policy_version != cfg.SEVERITY_POLICY_VERSION
        ):
            raise ValueError(
                f"severity_policy_version must be {cfg.SEVERITY_POLICY_VERSION!r}, "
                f"got {self.severity_policy_version!r}."
            )

        object.__setattr__(
            self, "model_experiment", _require_nonempty_str("model_experiment", self.model_experiment)
        )
        object.__setattr__(
            self,
            "best_iteration",
            _require_int("best_iteration", self.best_iteration, minimum=1),
        )
        object.__setattr__(
            self,
            "checkpoint_sha256",
            _require_nonempty_str("checkpoint_sha256", self.checkpoint_sha256),
        )

        object.__setattr__(self, "source_id", _validate_source_id(self.source_id))

        if not isinstance(self.top_predictions, tuple):
            raise ValueError(
                f"top_predictions must be a tuple, got {type(self.top_predictions).__name__}."
            )
        for entry in self.top_predictions:
            if not isinstance(entry, ClassScore):
                raise ValueError("top_predictions entries must be ClassScore instances.")
            if entry.class_index >= len(probs):
                raise ValueError("top_predictions class_index out of range.")

    def to_dict(self) -> dict:
        """JSON-serializable form of this alert (19 keys, no action fields)."""
        return {
            "alert_id": str(self.alert_id),
            "alert_schema_version": int(self.alert_schema_version),
            "detection_schema_version": int(self.detection_schema_version),
            "created_at": _render_created_at(self.created_at),
            "source_row_index": int(self.source_row_index),
            "predicted_class_index": int(self.predicted_class_index),
            "predicted_class_name": str(self.predicted_class_name),
            "is_attack_prediction": bool(self.is_attack_prediction),
            "confidence_uncalibrated": float(self.confidence_uncalibrated),
            "benign_probability": float(self.benign_probability),
            "attack_probability": float(self.attack_probability),
            "probabilities": [float(p) for p in self.probabilities],
            "severity": self.severity.value,
            "severity_policy_version": str(self.severity_policy_version),
            "model_experiment": str(self.model_experiment),
            "best_iteration": int(self.best_iteration),
            "checkpoint_sha256": str(self.checkpoint_sha256),
            "source_id": self.source_id,
            "top_predictions": [entry.to_dict() for entry in self.top_predictions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SecurityAlert":
        """Strictly construct an alert from a ``to_dict()``-shaped mapping.

        Unknown or missing keys, malformed types (including
        booleans where numbers are expected, floats where integers
        are expected, tuples where JSON lists are expected), and
        non-canonical timestamps raise ``ValueError``. Nothing is
        silently ignored, corrected, or deserialized unsafely.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"from_dict requires a Mapping, got {type(data).__name__}.")
        expected = {
            "alert_id",
            "alert_schema_version",
            "detection_schema_version",
            "created_at",
            "source_row_index",
            "predicted_class_index",
            "predicted_class_name",
            "is_attack_prediction",
            "confidence_uncalibrated",
            "benign_probability",
            "attack_probability",
            "probabilities",
            "severity",
            "severity_policy_version",
            "model_experiment",
            "best_iteration",
            "checkpoint_sha256",
            "source_id",
            "top_predictions",
        }
        keys = set(data.keys())
        if keys != expected:
            raise ValueError(
                f"Serialized alert keys must be exactly {sorted(expected)} "
                f"(missing={sorted(expected - keys, key=repr)}, "
                f"extra={sorted(keys - expected, key=repr)})."
            )

        def _int_field(name: str) -> int:
            value = data[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}.")
            return int(value)

        def _str_field(name: str) -> str:
            value = data[name]
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string, got {value!r}.")
            return value

        def _prob_field(name: str) -> float:
            value = data[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}.")
            try:
                return float(value)
            except OverflowError as exc:
                raise ValueError(
                    f"{name} is too large to represent as a finite float: {value!r}."
                ) from exc

        created_raw = _str_field("created_at")
        if not created_raw.endswith("Z"):
            raise ValueError(
                f"created_at must be canonical UTC ISO-8601 ending in 'Z', got {created_raw!r}."
            )
        try:
            created_at = datetime.fromisoformat(created_raw[:-1] + "+00:00")
        except ValueError as exc:
            raise ValueError(f"created_at is not a valid ISO-8601 timestamp: {created_raw!r}.") from exc
        if _render_created_at(created_at) != created_raw:
            raise ValueError(
                f"created_at must be in the canonical form produced by to_dict(), got {created_raw!r}."
            )

        severity_raw = _str_field("severity")
        try:
            severity = Severity(severity_raw)
        except ValueError as exc:
            raise ValueError(f"Unknown severity value {severity_raw!r}.") from exc

        probabilities_raw = data["probabilities"]
        if not isinstance(probabilities_raw, list):
            raise ValueError(
                f"probabilities must be a JSON array (list), got {type(probabilities_raw).__name__}."
            )
        probabilities = tuple(
            _check_probability("probabilities entry", p) for p in probabilities_raw
        )

        top_raw = data["top_predictions"]
        if not isinstance(top_raw, list):
            raise ValueError(
                f"top_predictions must be a JSON array (list), got {type(top_raw).__name__}."
            )
        top_predictions: list[ClassScore] = []
        for i, entry in enumerate(top_raw):
            if not isinstance(entry, Mapping):
                raise ValueError(f"top_predictions[{i}] must be an object, got {entry!r}.")
            if set(entry.keys()) != {"class_index", "class_name", "probability"}:
                raise ValueError(
                    f"top_predictions[{i}] keys must be exactly "
                    "{'class_index', 'class_name', 'probability'}."
                )
            t_idx = entry["class_index"]
            if isinstance(t_idx, bool) or not isinstance(t_idx, int):
                raise ValueError(f"top_predictions[{i}].class_index must be an integer.")
            if not isinstance(entry["class_name"], str):
                raise ValueError(f"top_predictions[{i}].class_name must be a string.")
            t_prob = entry["probability"]
            if isinstance(t_prob, bool) or not isinstance(t_prob, (int, float)):
                raise ValueError(f"top_predictions[{i}].probability must be a number.")
            try:
                t_prob_float = float(t_prob)
            except OverflowError as exc:
                raise ValueError(
                    f"top_predictions[{i}].probability is too large to represent "
                    f"as a finite float: {t_prob!r}."
                ) from exc
            top_predictions.append(
                ClassScore(
                    class_index=int(t_idx),
                    class_name=entry["class_name"],
                    probability=t_prob_float,
                )
            )

        is_attack = data["is_attack_prediction"]
        if not isinstance(is_attack, bool):
            raise ValueError(f"is_attack_prediction must be a boolean, got {is_attack!r}.")

        return cls(
            alert_id=_str_field("alert_id"),
            alert_schema_version=_int_field("alert_schema_version"),
            detection_schema_version=_int_field("detection_schema_version"),
            created_at=created_at,
            source_row_index=_int_field("source_row_index"),
            predicted_class_index=_int_field("predicted_class_index"),
            predicted_class_name=_str_field("predicted_class_name"),
            is_attack_prediction=is_attack,
            confidence_uncalibrated=_prob_field("confidence_uncalibrated"),
            benign_probability=_prob_field("benign_probability"),
            attack_probability=_prob_field("attack_probability"),
            probabilities=probabilities,
            severity=severity,
            severity_policy_version=_str_field("severity_policy_version"),
            model_experiment=_str_field("model_experiment"),
            best_iteration=_int_field("best_iteration"),
            checkpoint_sha256=_str_field("checkpoint_sha256"),
            source_id=data["source_id"],
            top_predictions=tuple(top_predictions),
        )
