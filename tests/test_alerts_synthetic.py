"""Synthetic-only tests for the Phase 7.2 alert core.

Synthetic ``DetectionResult`` and ``FeatureSchema`` objects only.
No model checkpoint, preprocessing parameters, dataset, database,
or filesystem artifact is loaded or accessed. Note (correction A):
``DetectionResult`` float-coerces some upstream inputs before the
alert layer receives them, so alert-layer bool/type rejection is
tested at the ``SecurityAlert``/serialized-payload boundary, where
the received values are the values under test.

Run: .venv/bin/python -m pytest tests/test_alerts_synthetic.py -q
"""

import json
import subprocess
import sys
import unittest
import uuid
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.alerts import config as alerts_cfg
from src.alerts.conversion import (
    BatchAlertResult,
    alert_from_detection,
    alerts_from_batch,
    iter_alerts_from_batches,
)
from src.alerts.model import SecurityAlert
from src.alerts.severity import Severity, severity_for_class_name
from src.inference.detection import ClassScore, DetectionResult
from src.inference.schema import FeatureSchema

CLASS_NAMES = ("BENIGN", "Bot", "DDoS")
FIXED_ALERT_ID = "550e8400e29b41d4a716446655440000"  # canonical UUID4 hex
FIXED_TIME = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)


def make_schema(class_names=CLASS_NAMES):
    return FeatureSchema(
        features=("f0", "f1", "f2"),
        class_names=tuple(class_names),
        label_mapping={name: i for i, name in enumerate(class_names)},
    )


def make_detection(
    predicted_index=1,
    probabilities=(0.1, 0.8, 0.1),
    *,
    class_names=CLASS_NAMES,
    confidence=None,
    benign_probability=None,
    attack_probability=None,
    top_predictions=(),
    model_experiment="synthetic_exp",
    best_iteration=7,
    checkpoint_sha256="synthetic-sha",
    schema_version=1,
    predicted_class_name=None,
):
    benign_idx = tuple(class_names).index("BENIGN")
    benign_p = probabilities[benign_idx] if benign_probability is None else benign_probability
    return DetectionResult(
        predicted_class_index=predicted_index,
        predicted_class_name=(
            class_names[predicted_index] if predicted_class_name is None else predicted_class_name
        ),
        is_benign_prediction=predicted_index == benign_idx and predicted_class_name is None,
        is_attack_prediction=not (
            predicted_index == benign_idx and predicted_class_name is None
        ),
        confidence=probabilities[predicted_index] if confidence is None else confidence,
        benign_probability=benign_p,
        attack_probability=1.0 - benign_p if attack_probability is None else attack_probability,
        probabilities=tuple(probabilities),
        top_predictions=tuple(top_predictions),
        model_experiment=model_experiment,
        best_iteration=best_iteration,
        checkpoint_sha256=checkpoint_sha256,
        schema_version=schema_version,
    )


def benign_detection(**kw):
    return make_detection(0, (0.8, 0.1, 0.1), **kw)


def attack_detection(**kw):
    return make_detection(1, (0.1, 0.8, 0.1), **kw)


def make_alert_kwargs(**overrides):
    base = dict(
        alert_id=FIXED_ALERT_ID,
        alert_schema_version=alerts_cfg.ALERT_SCHEMA_VERSION,
        detection_schema_version=1,
        created_at=FIXED_TIME,
        source_row_index=3,
        predicted_class_index=1,
        predicted_class_name="Bot",
        is_attack_prediction=True,
        confidence_uncalibrated=0.8,
        benign_probability=0.1,
        attack_probability=0.9,
        probabilities=(0.1, 0.8, 0.1),
        severity=Severity.MEDIUM,
        severity_policy_version=alerts_cfg.SEVERITY_POLICY_VERSION,
        model_experiment="synthetic_exp",
        best_iteration=7,
        checkpoint_sha256="synthetic-sha",
        source_id=None,
        top_predictions=(),
    )
    base.update(overrides)
    return base


def make_alert(**overrides):
    return SecurityAlert(**make_alert_kwargs(**overrides))


class SeverityPolicyTests(unittest.TestCase):
    def test_every_attack_class_maps_to_medium(self):
        names = ("BENIGN",) + tuple(f"Attack{i}" for i in range(14))
        for name in names[1:]:
            self.assertIs(severity_for_class_name(name, class_names=names), Severity.MEDIUM)

    def test_confidence_cannot_influence_severity(self):
        # The policy function does not accept confidence at all.
        schema = make_schema()
        low = make_detection(1, (0.33, 0.34, 0.33))
        high = make_detection(1, (0.005, 0.99, 0.005))
        for det in (low, high):
            alert = alert_from_detection(
                det, source_row_index=0, schema=schema,
                created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
            )
            self.assertIs(alert.severity, Severity.MEDIUM)
        self.assertAlmostEqual(low.confidence, 0.34)
        self.assertAlmostEqual(high.confidence, 0.99)

    def test_benign_and_unknown_fail_closed(self):
        names = CLASS_NAMES
        with self.assertRaises(ValueError):
            severity_for_class_name("BENIGN", class_names=names)
        for bad in ("Nope", "", "  ", 1, True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                severity_for_class_name(bad, class_names=names)

    def test_invalid_class_names_rejected(self):
        for bad in ((), "BENIGN", ("Bot", "Bot"), ("Bot", "DDoS"), ("BENIGN", ""), (1, "BENIGN")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                severity_for_class_name("Bot", class_names=bad)

    def test_benign_resolved_by_name_not_index(self):
        shuffled = ("Bot", "BENIGN", "DDoS")  # BENIGN at index 1
        schema = make_schema(shuffled)
        benign = make_detection(1, (0.1, 0.8, 0.1), class_names=shuffled)
        self.assertIsNone(
            alert_from_detection(benign, source_row_index=0, schema=schema)
        )
        attack = make_detection(0, (0.8, 0.1, 0.1), class_names=shuffled)
        alert = alert_from_detection(
            attack, source_row_index=2, schema=schema,
            created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
        )
        self.assertEqual(alert.predicted_class_name, "Bot")
        self.assertIs(alert.severity, Severity.MEDIUM)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.schema = make_schema()

    def test_valid_attack_conversion_exact(self):
        det = attack_detection(
            top_predictions=(ClassScore(1, "Bot", 0.8), ClassScore(0, "BENIGN", 0.1))
        )
        alert = alert_from_detection(
            det, source_row_index=5, schema=self.schema, source_id="run-1",
            created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
        )
        self.assertEqual(alert.alert_id, FIXED_ALERT_ID)
        self.assertEqual(alert.alert_schema_version, 1)
        self.assertEqual(alert.detection_schema_version, 1)
        self.assertEqual(alert.created_at, FIXED_TIME)
        self.assertEqual(alert.source_row_index, 5)
        self.assertEqual(alert.predicted_class_index, 1)
        self.assertEqual(alert.predicted_class_name, "Bot")
        self.assertTrue(alert.is_attack_prediction)
        self.assertEqual(alert.confidence_uncalibrated, det.confidence)
        self.assertEqual(alert.benign_probability, det.benign_probability)
        self.assertEqual(alert.attack_probability, det.attack_probability)
        self.assertEqual(alert.probabilities, det.probabilities)
        self.assertEqual(alert.top_predictions, det.top_predictions)
        self.assertIs(alert.severity, Severity.MEDIUM)
        self.assertEqual(alert.severity_policy_version, alerts_cfg.SEVERITY_POLICY_VERSION)
        self.assertEqual(alert.model_experiment, "synthetic_exp")
        self.assertEqual(alert.best_iteration, 7)
        self.assertEqual(alert.checkpoint_sha256, "synthetic-sha")
        self.assertEqual(alert.source_id, "run-1")

    def test_benign_suppressed_returns_none(self):
        self.assertIsNone(
            alert_from_detection(benign_detection(), source_row_index=0, schema=self.schema)
        )

    def test_detection_not_mutated(self):
        det = attack_detection()
        before = det.to_dict()
        alert_from_detection(det, source_row_index=0, schema=self.schema)
        self.assertEqual(det.to_dict(), before)

    def test_generated_uuid4_and_timestamp_defaults(self):
        alert = alert_from_detection(attack_detection(), source_row_index=0, schema=self.schema)
        parsed = uuid.UUID(alert.alert_id)
        self.assertEqual(parsed.hex, alert.alert_id)
        self.assertEqual(parsed.version, 4)
        self.assertEqual(alert.created_at.utcoffset(), timedelta(0))
        self.assertIsNone(alert.source_id)

    def test_unknown_and_mismatched_classes_rejected(self):
        # Index/name mismatch vs schema (manually consistent DetectionResult).
        bad_name = make_detection(1, (0.1, 0.8, 0.1), predicted_class_name="Bot")
        # predicted_class_name="Bot" at idx1 is consistent; use idx0 attack name trick:
        mismatch = make_detection(
            2, (0.1, 0.1, 0.8), predicted_class_name="Bot"
        )
        # DetectionResult flags: idx2 != benign0 -> attack; name Bot != BENIGN ok.
        for det in (mismatch,):
            with self.assertRaises(ValueError):
                alert_from_detection(det, source_row_index=0, schema=self.schema)
        # Probability vector length != schema class count.
        short = make_detection(1, (0.2, 0.8))
        with self.assertRaises(ValueError):
            alert_from_detection(short, source_row_index=0, schema=self.schema)
        # BENIGN probability inconsistent with schema benign index.
        forged_benign = make_detection(
            1, (0.1, 0.8, 0.1), benign_probability=0.4
        )
        with self.assertRaises(ValueError):
            alert_from_detection(forged_benign, source_row_index=0, schema=self.schema)
        # Top-prediction name inconsistent with schema.
        bad_top = attack_detection(top_predictions=(ClassScore(1, "DDoS", 0.8),))
        with self.assertRaises(ValueError):
            alert_from_detection(bad_top, source_row_index=0, schema=self.schema)
        del bad_name

    def test_invalid_row_indices_rejected(self):
        for bad in (-1, True, 1.5, "3", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                alert_from_detection(attack_detection(), source_row_index=bad, schema=self.schema)
        # Even a BENIGN row with an invalid index must not be silently skipped.
        with self.assertRaises(ValueError):
            alert_from_detection(benign_detection(), source_row_index=-1, schema=self.schema)

    def test_wrong_types_rejected(self):
        with self.assertRaises(TypeError):
            alert_from_detection(object(), source_row_index=0, schema=self.schema)
        with self.assertRaises(TypeError):
            alert_from_detection(attack_detection(), source_row_index=0, schema=object())
        with self.assertRaises(TypeError):
            alert_from_detection({"predicted": "Bot"}, source_row_index=0, schema=self.schema)

    def test_invalid_supplied_id_and_timestamp_rejected_even_for_benign(self):
        with self.assertRaises(ValueError):
            alert_from_detection(
                attack_detection(), source_row_index=0, schema=self.schema, alert_id="not-a-uuid"
            )
        with self.assertRaises(ValueError):
            alert_from_detection(
                benign_detection(), source_row_index=0, schema=self.schema,
                alert_id="not-a-uuid",
            )
        with self.assertRaises(ValueError):
            alert_from_detection(
                attack_detection(), source_row_index=0, schema=self.schema,
                created_at=datetime(2026, 1, 1),  # naive
            )

    def test_source_id_optional_behavior(self):
        a_none = alert_from_detection(
            attack_detection(), source_row_index=0, schema=self.schema,
            created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
        )
        self.assertIsNone(a_none.source_id)
        for bad in ("", "   ", "x" * 129, "bad\nid", 5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                alert_from_detection(
                    attack_detection(), source_row_index=0, schema=self.schema, source_id=bad
                )


class BatchConversionTests(unittest.TestCase):
    def setUp(self):
        self.schema = make_schema()

    def test_batch_counts_and_row_mapping(self):
        dets = (benign_detection(), attack_detection(),
                make_detection(2, (0.1, 0.1, 0.8)), benign_detection())
        issued = []

        def factory():
            alert_id = uuid.UUID(int=len(issued) + 1, version=4).hex
            issued.append(alert_id)
            return alert_id

        result = alerts_from_batch(
            dets, first_row_index=10, schema=self.schema,
            created_at=FIXED_TIME, alert_id_factory=factory,
        )
        self.assertEqual(result.attack_prediction_count, 2)
        self.assertEqual(result.benign_suppressed_count, 2)
        self.assertEqual(result.total_count, 4)
        self.assertEqual([a.source_row_index for a in result.alerts], [11, 12])
        self.assertEqual([a.predicted_class_name for a in result.alerts], ["Bot", "DDoS"])
        self.assertIsInstance(result.alerts, tuple)
        # The factory is invoked exactly once per attack alert, in row
        # order (never for BENIGN rows), and those exact IDs are used.
        expected_ids = [uuid.UUID(int=i + 1, version=4).hex for i in range(2)]
        self.assertEqual(issued, expected_ids)
        self.assertEqual([a.alert_id for a in result.alerts], expected_ids)

    def test_empty_batch_is_valid_noop(self):
        result = alerts_from_batch((), first_row_index=0, schema=self.schema)
        self.assertEqual(result.alerts, ())
        self.assertEqual(result.attack_prediction_count, 0)
        self.assertEqual(result.benign_suppressed_count, 0)
        self.assertEqual(result.total_count, 0)

    def test_batch_all_or_nothing(self):
        forged = make_detection(1, (0.1, 0.8, 0.1), benign_probability=0.4)
        with self.assertRaises(ValueError):
            alerts_from_batch(
                (attack_detection(), forged), first_row_index=0, schema=self.schema
            )
        with self.assertRaises(TypeError):
            alerts_from_batch(
                (attack_detection(), object()), first_row_index=0, schema=self.schema
            )

    def test_batch_size_limit_checked_before_conversion(self):
        from src.alerts import config as cfg

        dets = [benign_detection()] * (cfg.MAX_ALERT_BATCH_ROWS + 1)
        with self.assertRaises(ValueError):
            alerts_from_batch(dets, first_row_index=0, schema=self.schema)

    def test_malformed_batch_inputs(self):
        for bad in (None, "Bot", {"a": 1}, 5):
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                alerts_from_batch(bad, first_row_index=0, schema=self.schema)
        with self.assertRaises(TypeError):
            alerts_from_batch(
                iter([attack_detection()]), first_row_index=0, schema=self.schema
            )
        for bad_first in (-1, True, 2.5):
            with self.assertRaises(ValueError, msg=repr(bad_first)):
                alerts_from_batch((), first_row_index=bad_first, schema=self.schema)

    def test_lazy_iterator_one_batch_at_a_time(self):
        consumed = []

        def gen():
            consumed.append(1)
            yield (0, (attack_detection(), benign_detection()))
            consumed.append(2)
            yield (2, (make_detection(2, (0.1, 0.1, 0.8)),))
            consumed.append(3)
            yield (3, (object(),))

        it = iter_alerts_from_batches(gen(), schema=self.schema, created_at=FIXED_TIME)
        self.assertEqual(consumed, [])  # nothing read before first next()
        first = next(it)
        self.assertEqual(consumed, [1])
        self.assertEqual(first.attack_prediction_count, 1)
        self.assertEqual(first.benign_suppressed_count, 1)
        self.assertEqual(first.alerts[0].source_row_index, 0)
        second = next(it)
        self.assertEqual(consumed, [1, 2])
        self.assertEqual(second.alerts[0].source_row_index, 2)
        with self.assertRaises(TypeError):
            next(it)  # failure in batch 3; earlier results stay valid

    def test_iter_malformed_envelope_and_eager_validation(self):
        with self.assertRaises(ValueError):
            list(iter_alerts_from_batches([0], schema=self.schema))
        with self.assertRaises(ValueError):
            list(iter_alerts_from_batches([(0, (), 3)], schema=self.schema))
        with self.assertRaises(TypeError):
            iter_alerts_from_batches([], schema=object())
        with self.assertRaises(ValueError):
            iter_alerts_from_batches([], schema=self.schema, created_at=datetime(2026, 1, 1))


class BatchAlertResultTests(unittest.TestCase):
    def test_valid_construction_and_total(self):
        alert = make_alert()
        result = BatchAlertResult(alerts=(alert,), attack_prediction_count=1,
                                  benign_suppressed_count=2)
        self.assertEqual(result.total_count, 3)
        self.assertEqual(result.alerts, (alert,))

    def test_count_invariants_and_bool_rejection(self):
        alert = make_alert()
        cases = [
            dict(alerts=(alert,), attack_prediction_count=0, benign_suppressed_count=0),
            dict(alerts=(alert,), attack_prediction_count=2, benign_suppressed_count=0),
            dict(alerts=(), attack_prediction_count=True, benign_suppressed_count=0),
            dict(alerts=(), attack_prediction_count=0, benign_suppressed_count=False),
            dict(alerts=(), attack_prediction_count=-1, benign_suppressed_count=0),
            dict(alerts=(), attack_prediction_count=0, benign_suppressed_count=1.5),
            dict(alerts=[alert], attack_prediction_count=1, benign_suppressed_count=0),
            dict(alerts=(object(),), attack_prediction_count=1, benign_suppressed_count=0),
            dict(alerts="x", attack_prediction_count=1, benign_suppressed_count=0),
        ]
        for kw in cases:
            with self.assertRaises(ValueError, msg=repr(kw)):
                BatchAlertResult(**kw)


class SecurityAlertModelTests(unittest.TestCase):
    def test_valid_baseline_constructs_and_equality(self):
        self.assertEqual(make_alert(), make_alert())
        self.assertEqual(hash(make_alert()), hash(make_alert()))

    def test_immutability(self):
        alert = make_alert()
        with self.assertRaises(FrozenInstanceError):
            alert.alert_id = FIXED_ALERT_ID
        with self.assertRaises(TypeError):
            alert.probabilities[0] = 0.5

    def test_uuid_validation(self):
        make_alert(alert_id=FIXED_ALERT_ID)  # valid canonical v4
        v1 = uuid.UUID(int=1, version=1).hex
        for bad in ("not-a-uuid", "", FIXED_ALERT_ID.upper(),
                    "550e8400-e29b-41d4-a716-446655440000", v1, 123, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                make_alert(alert_id=bad)

    def test_timestamp_validation_and_normalization(self):
        for bad in (datetime(2026, 1, 1), "2026-01-01T00:00:00Z", 0,
                    datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=2)))):
            with self.assertRaises(ValueError, msg=repr(bad)):
                make_alert(created_at=bad)
        alert = make_alert(created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(alert.to_dict()["created_at"], "2026-01-01T00:00:00Z")
        # Zero-offset non-utc tzinfo is normalized to UTC.
        alert2 = make_alert(created_at=datetime(2026, 1, 1, tzinfo=timezone(timedelta(0))))
        self.assertIs(alert2.created_at.tzinfo, timezone.utc)

    def test_bool_as_int_rejection(self):
        for field in ("alert_schema_version", "detection_schema_version",
                      "source_row_index", "predicted_class_index", "best_iteration"):
            with self.assertRaises(ValueError, msg=field):
                make_alert(**{field: True})
        with self.assertRaises(ValueError):
            make_alert(probabilities=(True, 0.0, 0.0))
        with self.assertRaises(ValueError):
            make_alert(source_row_index=-1)
        with self.assertRaises(ValueError):
            make_alert(best_iteration=0)

    def test_schema_and_policy_versions(self):
        for bad in (0, 2, "1", 1.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                make_alert(alert_schema_version=bad)
        with self.assertRaises(ValueError):
            make_alert(detection_schema_version=0)
        with self.assertRaises(ValueError):
            make_alert(severity_policy_version="uniform-medium-v99")
        with self.assertRaises(ValueError):
            make_alert(severity="medium")

    def test_probability_vector_validation(self):
        cases = [
            dict(probabilities=()),  # empty
            dict(probabilities=(0.1, 0.8)),  # sums to 0.9
            dict(probabilities=(0.1, 1.8, 0.1)),
            dict(probabilities=(-0.1, 0.8, 0.3)),
            dict(probabilities=[0.1, 0.8, 0.1]),  # list, not tuple
            dict(confidence_uncalibrated=0.7),  # != probs[idx]
            dict(attack_probability=0.5),  # != 1 - benign
            dict(predicted_class_index=3),  # out of range
            dict(predicted_class_name="BENIGN", predicted_class_index=0,
                 confidence_uncalibrated=0.1),  # BENIGN alert forbidden
            dict(is_attack_prediction=False),
            dict(is_attack_prediction=1),
        ]
        for kw in cases:
            with self.assertRaises(ValueError, msg=repr(kw)):
                make_alert(**kw)

    def test_nan_and_infinity_rejection(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            for field in ("confidence_uncalibrated", "benign_probability", "attack_probability"):
                with self.assertRaises(ValueError, msg=f"{field}={bad}"):
                    make_alert(**{field: bad})
            with self.assertRaises(ValueError, msg=f"probabilities entry {bad}"):
                make_alert(probabilities=(0.1, bad, 0.1))

    def test_provenance_fields(self):
        for kw in (dict(model_experiment=""), dict(model_experiment="  "),
                   dict(checkpoint_sha256=""), dict(checkpoint_sha256=5),
                   dict(predicted_class_name="")):
            with self.assertRaises(ValueError, msg=repr(kw)):
                make_alert(**kw)

    def test_top_predictions_validation(self):
        top = (ClassScore(1, "Bot", 0.8), ClassScore(0, "BENIGN", 0.1))
        alert = make_alert(top_predictions=top)
        self.assertEqual(alert.top_predictions, top)
        for bad in ((object(),), (ClassScore(9, "Bot", 0.8),), [ClassScore(1, "Bot", 0.8)]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                make_alert(top_predictions=bad)

    def test_source_id_model_validation(self):
        self.assertIsNone(make_alert(source_id=None).source_id)
        self.assertEqual(make_alert(source_id="run-1").source_id, "run-1")
        for bad in ("", "   ", "x" * 129, "a\x01b", 7):
            with self.assertRaises(ValueError, msg=repr(bad)):
                make_alert(source_id=bad)

    def test_no_action_status_or_blocking_fields(self):
        d = make_alert().to_dict()
        for forbidden in ("status", "action", "block", "blocked", "threshold", "notes"):
            self.assertNotIn(forbidden, d)


class SerializationTests(unittest.TestCase):
    def test_round_trip_through_json(self):
        alert = alert_from_detection(
            attack_detection(top_predictions=(ClassScore(1, "Bot", 0.8),)),
            source_row_index=4, schema=make_schema(), source_id="run-1",
            created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
        )
        data = alert.to_dict()
        self.assertEqual(len(data), 19)
        self.assertEqual(data["severity"], "medium")
        self.assertEqual(data["created_at"], "2026-12-31T12:00:00Z")
        self.assertEqual(data["confidence_uncalibrated"], 0.8)
        restored = SecurityAlert.from_dict(json.loads(json.dumps(data)))
        self.assertEqual(restored, alert)

    def test_strict_key_set(self):
        data = make_alert().to_dict()
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict({**data, "extra": 1})
        missing = {k: v for k, v in data.items() if k != "severity"}
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict(missing)
        with self.assertRaises(TypeError):
            SecurityAlert.from_dict(["not", "a", "mapping"])

    def test_malformed_serialized_fields(self):
        data = make_alert().to_dict()
        cases = [
            ("severity", "MEDIUM"), ("severity", "high"), ("severity", 1),
            ("created_at", "2026-12-31T12:00:00"),  # naive / no Z
            ("created_at", "2026-12-31T12:00:00+00:00"),  # non-canonical
            ("created_at", "not-a-timeZ"),
            ("source_row_index", 3.0), ("source_row_index", True),
            ("best_iteration", "7"), ("alert_id", "not-a-uuid"),
            ("probabilities", (0.1, 0.8, 0.1)),  # tuple, not JSON list
            ("probabilities", [0.1, "0.8", 0.1]),
            ("probabilities", [0.1, True, 0.1]),
            ("is_attack_prediction", 1), ("is_attack_prediction", False),
            ("confidence_uncalibrated", "0.8"),
            ("top_predictions", {"class_index": 1}),
            ("source_id", 5),
        ]
        for key, value in cases:
            with self.assertRaises(ValueError, msg=f"{key}={value!r}"):
                SecurityAlert.from_dict({**data, key: value})
        bad_top = {**data, "top_predictions": [{"class_index": 1, "class_name": "Bot",
                                                "probability": 0.8, "extra": 1}]}
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict(bad_top)
        bad_top2 = {**data, "top_predictions": [{"class_index": True, "class_name": "Bot",
                                                 "probability": 0.8}]}
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict(bad_top2)


class AuditRemediationRegressionTests(unittest.TestCase):
    """Regression tests for the Phase 7.2 independent audit (M-1, M-2)."""

    def setUp(self):
        self.schema = make_schema()

    # -- M-1: huge integers must raise ValueError, not OverflowError --

    def test_huge_int_direct_construction(self):
        huge = 10**400
        for field in ("confidence_uncalibrated", "benign_probability", "attack_probability"):
            with self.assertRaises(ValueError, msg=field) as ctx:
                make_alert(**{field: huge})
            self.assertIsInstance(ctx.exception.__cause__, OverflowError)
        with self.assertRaises(ValueError):
            make_alert(probabilities=(0.1, huge, 0.1))

    def test_huge_int_deserialization(self):
        data = make_alert().to_dict()
        huge = 10**400
        for key, value in (
            ("confidence_uncalibrated", huge),
            ("benign_probability", huge),
            ("probabilities", [0.1, huge, 0.1]),
        ):
            with self.assertRaises(ValueError, msg=key) as ctx:
                SecurityAlert.from_dict({**data, key: value})
            self.assertIsInstance(ctx.exception.__cause__, OverflowError)

    def test_huge_int_top_prediction_deserialization(self):
        data = make_alert().to_dict()
        bad_top = [{"class_index": 1, "class_name": "Bot", "probability": 10**400}]
        with self.assertRaises(ValueError) as ctx:
            SecurityAlert.from_dict({**data, "top_predictions": bad_top})
        self.assertIsInstance(ctx.exception.__cause__, OverflowError)

    # -- M-2: unique alert IDs --

    def test_duplicate_alert_ids_rejected_in_batch_result(self):
        alert = make_alert()
        with self.assertRaises(ValueError):
            BatchAlertResult(alerts=(alert, alert), attack_prediction_count=2,
                             benign_suppressed_count=0)
        # Distinct alerts sharing one ID are likewise rejected.
        twin = replace(alert, source_row_index=99)
        self.assertEqual(twin.alert_id, alert.alert_id)
        with self.assertRaises(ValueError):
            BatchAlertResult(alerts=(alert, twin), attack_prediction_count=2,
                             benign_suppressed_count=0)

    def test_unique_alert_ids_accepted(self):
        a1 = make_alert(alert_id=uuid.UUID(int=1, version=4).hex)
        a2 = make_alert(alert_id=uuid.UUID(int=2, version=4).hex, source_row_index=4)
        result = BatchAlertResult(alerts=(a1, a2), attack_prediction_count=2,
                                  benign_suppressed_count=1)
        self.assertEqual(result.total_count, 3)

    def test_duplicate_factory_ids_rejected_in_conversion(self):
        with self.assertRaises(ValueError):
            alerts_from_batch(
                (attack_detection(), attack_detection()),
                first_row_index=0, schema=self.schema, created_at=FIXED_TIME,
                alert_id_factory=lambda: FIXED_ALERT_ID,
            )

    def test_invalid_factory_outputs_rejected(self):
        for bad_factory in (lambda: "bad-id", lambda: 123, lambda: None,
                            lambda: uuid.UUID(int=1, version=1).hex):
            with self.assertRaises(ValueError, msg=repr(bad_factory())):
                alerts_from_batch(
                    (attack_detection(),), first_row_index=0, schema=self.schema,
                    created_at=FIXED_TIME, alert_id_factory=bad_factory,
                )

    def test_benign_predictions_do_not_consume_factory(self):
        calls = []

        def factory():
            calls.append(1)
            return uuid.UUID(int=len(calls), version=4).hex

        result = alerts_from_batch(
            (benign_detection(), attack_detection(), benign_detection(),
             make_detection(2, (0.1, 0.1, 0.8))),
            first_row_index=0, schema=self.schema, created_at=FIXED_TIME,
            alert_id_factory=factory,
        )
        self.assertEqual(len(calls), 2)  # attacks only, never BENIGN
        self.assertEqual(result.benign_suppressed_count, 2)
        self.assertEqual([a.alert_id for a in result.alerts],
                         [uuid.UUID(int=i + 1, version=4).hex for i in range(2)])

    # -- Additional audit-requested edge cases --

    def test_uuid_variant_bits_rejected(self):
        # Version nibble is 4, but variant bits are 0000 (not RFC 4122).
        with self.assertRaises(ValueError):
            make_alert(alert_id="550e8400e29b41d40117446655440000")
        with self.assertRaises(ValueError):
            make_alert(alert_id="550e8400e29b41d4f716446655440000")  # variant 1111

    def test_dataclasses_replace_reruns_validation(self):
        alert = make_alert()
        updated = replace(alert, source_id="run-2")  # valid change is allowed
        self.assertEqual(updated.source_id, "run-2")
        for kw in (dict(predicted_class_name="BENIGN"),
                   dict(probabilities=(0.5, 0.5, 0.5)),
                   dict(confidence_uncalibrated=0.2),
                   dict(alert_id="bad"),
                   dict(severity_policy_version="other-v9")):
            with self.assertRaises(ValueError, msg=repr(kw)):
                replace(alert, **kw)

    def test_probability_sum_tolerance_boundaries(self):
        # Sum 1.0009 is within the 1e-3 tolerance; 1.002 is not.
        # (Margins avoid float-representation fuzz at the exact boundary.)
        ok = make_alert(probabilities=(0.1, 0.8, 0.1009))
        self.assertAlmostEqual(sum(ok.probabilities), 1.0009)
        with self.assertRaises(ValueError):
            make_alert(probabilities=(0.1, 0.8, 0.102))

    def test_confidence_and_benign_tolerance_boundaries(self):
        # Confidence vs probabilities[idx] is a model invariant (1e-6).
        make_alert(confidence_uncalibrated=0.8 + 5e-7)  # within tolerance
        with self.assertRaises(ValueError):
            make_alert(confidence_uncalibrated=0.8 + 2e-6)  # beyond tolerance
        # Benign-probability vs probabilities[schema.benign_index] is a
        # conversion-layer invariant (the standalone model has no schema).
        within = make_detection(1, (0.1, 0.8, 0.1), benign_probability=0.1 + 5e-7)
        alert = alert_from_detection(
            within, source_row_index=0, schema=self.schema,
            created_at=FIXED_TIME, alert_id=FIXED_ALERT_ID,
        )
        self.assertIsNotNone(alert)
        beyond = make_detection(1, (0.1, 0.8, 0.1), benign_probability=0.1 + 2e-6)
        with self.assertRaises(ValueError):
            alert_from_detection(beyond, source_row_index=0, schema=self.schema)

    def test_source_id_exactly_at_limit(self):
        alert = make_alert(source_id="x" * 128)
        self.assertEqual(len(alert.source_id), 128)
        restored = SecurityAlert.from_dict(alert.to_dict())
        self.assertEqual(restored, alert)
        with self.assertRaises(ValueError):
            make_alert(source_id="x" * 129)

    def test_microsecond_timestamp_round_trip(self):
        alert = make_alert(
            created_at=datetime(2026, 1, 1, 0, 0, 0, 123456, tzinfo=timezone.utc)
        )
        data = alert.to_dict()
        self.assertEqual(data["created_at"], "2026-01-01T00:00:00.123456Z")
        self.assertEqual(SecurityAlert.from_dict(data), alert)
        # Non-canonical fractional forms are still rejected.
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict({**data, "created_at": "2026-01-01T00:00:00.123456+00:00"})

    def test_non_string_keys_rejected_in_deserialization(self):
        data = make_alert().to_dict()
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict({**data, 1: "extra"})
        with self.assertRaises(ValueError):
            SecurityAlert.from_dict({**data, 1: "x", "extra": 2})


class PackageLevelTests(unittest.TestCase):
    def test_detection_result_shape_unchanged_by_alert_layer(self):
        det = attack_detection()
        before = det.to_dict()
        alert_from_detection(det, source_row_index=0, schema=make_schema())
        self.assertEqual(det.to_dict(), before)
        for forbidden in ("severity", "alert", "block", "action", "threshold"):
            self.assertNotIn(forbidden, det.to_dict())

    def test_config_bounds_match_phase6(self):
        from src.inference import config as inference_cfg

        self.assertEqual(alerts_cfg.MAX_ALERT_BATCH_ROWS, inference_cfg.MAX_BATCH_ROWS)
        self.assertEqual(alerts_cfg.PROBA_SUM_TOLERANCE, inference_cfg.PROBA_ROW_SUM_ATOL)

    def test_plain_package_import_is_lazy(self):
        code = (
            "import sys\n"
            "import src.alerts\n"
            "for m in ('lightgbm', 'src.inference.predictor', 'src.inference.model',"
            " 'src.inference.csv_streaming', 'src.inference.preprocessing'):\n"
            "    assert m not in sys.modules, m\n"
            "print('ok')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ok", proc.stdout)

    def test_lazy_exports_resolve(self):
        import src.alerts as alerts

        self.assertIs(alerts.SecurityAlert, SecurityAlert)
        self.assertIs(alerts.Severity, Severity)
        self.assertIs(alerts.alert_from_detection, alert_from_detection)
        self.assertEqual(alerts.ALERT_SCHEMA_VERSION, 1)
        with self.assertRaises(AttributeError):
            alerts.NoSuchName


if __name__ == "__main__":
    unittest.main()
