"""Pure conversion from detection results to alerts (Phase 7.2).

This module only transforms in-memory ``DetectionResult`` objects.
It performs no I/O, loads no model, and never mutates its inputs.
BENIGN predictions are suppressed (decision D7-1): single-result
conversion returns ``None`` for them, and batch conversion counts
them as suppressed. Every attack prediction becomes a
``SecurityAlert`` with uniform MEDIUM severity (D7-2).

Confidence semantics are preserved exactly: the value copied into
``confidence_uncalibrated`` is the detection's predicted-class
probability from the frozen booster. It is **not calibrated** --
not a calibrated probability that an attack occurred.

Per correction A, validation applies to the values actually
received here. If an upstream ``DetectionResult`` had already
coerced an originally supplied value (Phase 6 ``float()``
coercions), this layer validates the coerced value it received and
cannot detect the pre-coercion form. Phase 6 classes are not
modified to work around that limitation.

All-or-nothing per batch: if any element of a batch is invalid, the
conversion raises and no ``BatchAlertResult`` is returned for that
batch. Earlier batches already yielded by ``iter_alerts_from_batches``
remain caller-owned (mirroring Phase 6.4 streaming atomicity).

Trusted-caller boundary (audit M-3): provenance is copied from the
supplied ``DetectionResult``. This module does not authenticate
that a result originated from the frozen detector -- any in-process
caller can hand-build a structurally valid detection. The API
assumes a trusted in-process caller. Future Phase 7.3/7.4 storage
and CLI boundaries must accept only detector-produced results, not
arbitrary untrusted ``DetectionResult`` objects.

``alert_id_factory``, when supplied, must return a fresh, valid
UUID4 hexadecimal ID for every generated attack alert. It is
invoked once per attack alert, in row order, and never for BENIGN
predictions. Duplicate IDs within a batch are rejected (see
``BatchAlertResult``); they are never silently replaced or
regenerated.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.alerts import config as cfg
from src.alerts.model import (
    SecurityAlert,
    _validate_alert_id,
    _validate_created_at,
    _validate_source_id,
)
from src.alerts.severity import severity_for_class_name
from src.inference.detection import DetectionResult
from src.inference.schema import FeatureSchema

__all__ = [
    "BatchAlertResult",
    "alert_from_detection",
    "alerts_from_batch",
    "iter_alerts_from_batches",
]


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {v}.")
    return v


@dataclass(frozen=True)
class BatchAlertResult:
    """Outcome of converting one bounded batch of detections.

    Invariants (correction B), enforced at construction -- never
    silently corrected: counts are non-negative non-bool integers,
    ``attack_prediction_count == len(alerts)``, every entry is a
    ``SecurityAlert``, ``alerts`` is stored as a tuple, and all
    ``alert_id`` values are unique within the batch (audit M-2;
    duplicates are rejected, never replaced or regenerated).
    ``total_count`` is derived, so it always equals
    attack + benign-suppressed.
    """

    alerts: tuple[SecurityAlert, ...]
    attack_prediction_count: int
    benign_suppressed_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.alerts, tuple):
            raise ValueError(
                f"alerts must be stored as a tuple, got {type(self.alerts).__name__}."
            )
        for entry in self.alerts:
            if not isinstance(entry, SecurityAlert):
                raise ValueError(
                    f"alerts entries must be SecurityAlert instances, got {entry!r}."
                )
        alert_ids = [entry.alert_id for entry in self.alerts]
        if len(set(alert_ids)) != len(alert_ids):
            raise ValueError(
                "Duplicate alert_id values within a batch are rejected; "
                "alert_id_factory must return a fresh ID for every alert."
            )
        attack = _require_int(
            "attack_prediction_count", self.attack_prediction_count, minimum=0
        )
        benign = _require_int(
            "benign_suppressed_count", self.benign_suppressed_count, minimum=0
        )
        object.__setattr__(self, "attack_prediction_count", attack)
        object.__setattr__(self, "benign_suppressed_count", benign)
        if attack != len(self.alerts):
            raise ValueError(
                f"attack_prediction_count ({attack}) must equal len(alerts) "
                f"({len(self.alerts)}); refusing inconsistent construction."
            )

    @property
    def total_count(self) -> int:
        return int(self.attack_prediction_count) + int(self.benign_suppressed_count)


def _now_utc() -> datetime:
    from datetime import timezone

    return datetime.now(timezone.utc)


def _validate_schema(schema: Any) -> FeatureSchema:
    if not isinstance(schema, FeatureSchema):
        raise TypeError(f"schema must be a FeatureSchema, got {type(schema).__name__}.")
    return schema


def _validate_result_against_schema(result: DetectionResult, schema: FeatureSchema) -> None:
    """Cross-check a received result against the canonical schema.

    ``DetectionResult`` validates itself internally, but it carries
    no class-name list. Anything it does not guarantee -- probability
    vector length vs. the schema, index/name agreement, the BENIGN
    probability at the schema's BENIGN index, and top-prediction
    names -- is checked here and fails closed.
    """
    probs = result.probabilities
    if len(probs) != schema.num_classes:
        raise ValueError(
            f"Detection probabilities length {len(probs)} != schema class count "
            f"{schema.num_classes}; refusing to convert."
        )
    idx = result.predicted_class_index
    if not (0 <= idx < schema.num_classes) or schema.class_names[idx] != result.predicted_class_name:
        raise ValueError(
            f"Predicted class (index={idx}, name={result.predicted_class_name!r}) is "
            f"inconsistent with the schema class names {list(schema.class_names)!r}."
        )
    benign_probability = probs[schema.benign_index]
    if not math.isclose(result.benign_probability, benign_probability, abs_tol=1e-6):
        raise ValueError(
            "benign_probability is inconsistent with "
            f"probabilities[schema.benign_index] ({benign_probability!r})."
        )
    for entry in result.top_predictions:
        if entry.class_index >= schema.num_classes:
            raise ValueError("top_predictions class_index out of range for the schema.")
        if schema.class_names[entry.class_index] != entry.class_name:
            raise ValueError(
                f"top_predictions entry ({entry.class_index}, {entry.class_name!r}) is "
                "inconsistent with the schema class names."
            )


def _convert_one(
    result: Any,
    *,
    source_row_index: int,
    schema: FeatureSchema,
    source_id: str | None,
    created_at: datetime | None,
    alert_id: str | None,
    alert_id_factory: Callable[[], str] | None,
) -> SecurityAlert | None:
    """Convert one received result. ``created_at``/``alert_id`` here are
    pre-validated caller-supplied values (or None); the factory, when
    given, is invoked only for attack alerts, in row order."""
    if not isinstance(result, DetectionResult):
        raise TypeError(
            f"result must be a DetectionResult, got {type(result).__name__}."
        )
    _validate_result_against_schema(result, schema)

    # BENIGN is resolved by the schema (name/index), consistent with
    # result.is_benign_prediction, which DetectionResult guarantees
    # agrees with the predicted name.
    if result.is_benign_prediction or result.predicted_class_index == schema.benign_index:
        return None

    severity = severity_for_class_name(
        result.predicted_class_name, class_names=schema.class_names
    )

    if alert_id_factory is not None:
        resolved_alert_id = _validate_alert_id(alert_id_factory())
    elif alert_id is not None:
        resolved_alert_id = alert_id  # pre-validated by the caller
    else:
        resolved_alert_id = uuid.uuid4().hex

    return SecurityAlert(
        alert_id=resolved_alert_id,
        alert_schema_version=cfg.ALERT_SCHEMA_VERSION,
        detection_schema_version=int(result.schema_version),
        created_at=created_at if created_at is not None else _now_utc(),
        source_row_index=source_row_index,
        predicted_class_index=int(result.predicted_class_index),
        predicted_class_name=str(result.predicted_class_name),
        is_attack_prediction=True,
        confidence_uncalibrated=float(result.confidence),
        benign_probability=float(result.benign_probability),
        attack_probability=float(result.attack_probability),
        probabilities=tuple(float(p) for p in result.probabilities),
        severity=severity,
        severity_policy_version=cfg.SEVERITY_POLICY_VERSION,
        model_experiment=str(result.model_experiment),
        best_iteration=int(result.best_iteration),
        checkpoint_sha256=str(result.checkpoint_sha256),
        source_id=source_id,
        top_predictions=tuple(result.top_predictions),
    )


def alert_from_detection(
    result: DetectionResult,
    *,
    source_row_index: int,
    schema: FeatureSchema,
    source_id: str | None = None,
    created_at: datetime | None = None,
    alert_id: str | None = None,
) -> SecurityAlert | None:
    """Convert one detection to an alert, or ``None`` for BENIGN.

    Attack predictions become ``SecurityAlert`` objects with the
    detection's confidence (uncalibrated), probabilities, and
    provenance preserved exactly. ``source_row_index`` is the
    caller-known zero-based source row of this detection; the
    detection itself carries no row index. All supplied arguments
    are validated even when the result is BENIGN, so malformed
    inputs are never silently skipped.
    """
    schema = _validate_schema(schema)
    row_index = _require_int("source_row_index", source_row_index, minimum=0)
    validated_source_id = _validate_source_id(source_id)
    validated_created_at = _validate_created_at(created_at) if created_at is not None else None
    validated_alert_id = _validate_alert_id(alert_id) if alert_id is not None else None
    return _convert_one(
        result,
        source_row_index=row_index,
        schema=schema,
        source_id=validated_source_id,
        created_at=validated_created_at,
        alert_id=validated_alert_id,
        alert_id_factory=None,
    )


def _validate_common(
    schema: Any,
    source_id: str | None,
    created_at: datetime | None,
    alert_id_factory: Callable[[], str] | None,
) -> tuple[FeatureSchema, str | None, datetime | None]:
    validated_schema = _validate_schema(schema)
    validated_source_id = _validate_source_id(source_id)
    validated_created_at = _validate_created_at(created_at) if created_at is not None else None
    if alert_id_factory is not None and not callable(alert_id_factory):
        raise TypeError("alert_id_factory must be callable or None.")
    return validated_schema, validated_source_id, validated_created_at


def alerts_from_batch(
    results: Sequence[DetectionResult],
    *,
    first_row_index: int,
    schema: FeatureSchema,
    source_id: str | None = None,
    created_at: datetime | None = None,
    alert_id_factory: Callable[[], str] | None = None,
) -> BatchAlertResult:
    """Convert one bounded batch, all-or-nothing.

    Row indices are ``first_row_index + offset`` in input order.
    An empty batch is a valid no-op. The batch is capped at
    ``MAX_ALERT_BATCH_ROWS`` (checked before any conversion); any
    invalid element raises and no partial result is returned.
    Memory is bounded by the incoming batch plus the returned
    alert tuple. ``alert_id_factory`` must return a fresh valid
    UUID4 hex ID per attack alert; it is called once per attack
    alert in row order and never for BENIGN predictions, and
    duplicate IDs are rejected rather than regenerated.
    """
    validated_schema, validated_source_id, validated_created_at = _validate_common(
        schema, source_id, created_at, alert_id_factory
    )
    first = _require_int("first_row_index", first_row_index, minimum=0)
    if isinstance(results, (str, bytes, Mapping)) or not isinstance(results, Sequence):
        raise TypeError(
            "results must be a sized Sequence of DetectionResult objects "
            f"(got {type(results).__name__}); generators are not accepted here."
        )
    if len(results) > cfg.MAX_ALERT_BATCH_ROWS:
        raise ValueError(
            f"Batch of {len(results)} results exceeds the bounded maximum "
            f"MAX_ALERT_BATCH_ROWS={cfg.MAX_ALERT_BATCH_ROWS}."
        )

    alerts: list[SecurityAlert] = []
    benign_count = 0
    for offset, result in enumerate(results):
        alert = _convert_one(
            result,
            source_row_index=first + offset,
            schema=validated_schema,
            source_id=validated_source_id,
            created_at=validated_created_at,
            alert_id=None,
            alert_id_factory=alert_id_factory,
        )
        if alert is None:
            benign_count += 1
        else:
            alerts.append(alert)
    return BatchAlertResult(
        alerts=tuple(alerts),
        attack_prediction_count=len(alerts),
        benign_suppressed_count=benign_count,
    )


def iter_alerts_from_batches(
    batches: Iterable[tuple[int, Sequence[DetectionResult]]],
    *,
    schema: FeatureSchema,
    source_id: str | None = None,
    created_at: datetime | None = None,
    alert_id_factory: Callable[[], str] | None = None,
) -> Iterable[BatchAlertResult]:
    """Lazily convert an iterable of ``(first_row_index, batch)`` envelopes.

    Argument validation (schema, ``source_id``, ``created_at``,
    factory callability) is eager; each batch is converted only
    when the returned iterator is advanced, one batch at a time,
    with no accumulation across batches. This composes directly
    with Phase 6.4's ``iter_detect_csv`` output shape without
    importing it. ``alert_id_factory`` follows the same contract
    as in ``alerts_from_batch`` (fresh UUID4 hex per attack alert,
    never invoked for BENIGN predictions, duplicates rejected).
    """
    validated_schema, validated_source_id, validated_created_at = _validate_common(
        schema, source_id, created_at, alert_id_factory
    )

    def _impl() -> Iterable[BatchAlertResult]:
        for envelope in batches:
            if not isinstance(envelope, tuple) or len(envelope) != 2:
                raise ValueError(
                    "Each batch envelope must be a (first_row_index, results) "
                    f"tuple, got {envelope!r}."
                )
            first_row_index, batch = envelope
            yield alerts_from_batch(
                batch,
                first_row_index=first_row_index,
                schema=validated_schema,
                source_id=validated_source_id,
                created_at=validated_created_at,
                alert_id_factory=alert_id_factory,
            )

    return _impl()
