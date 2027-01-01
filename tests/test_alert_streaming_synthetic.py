"""Synthetic-only tests for Phase 7.4 Step 1 streaming integration.

Temporary synthetic metadata/parameters/CSVs/databases and a fake
booster only. The genuine checkpoint, genuine preprocessing
parameters, real datasets, and project databases are never loaded
or accessed. Real Phase 6 detector/transformer objects are built
over synthetic fixtures via the established test seams
(``FrozenDetector._from_identity``, ``load_raw_record_transformer``
with synthetic hashes/counts); conversion and storage are the real
Phase 7.2/7.3 implementations.

Run: .venv/bin/python -m pytest tests/test_alert_streaming_synthetic.py -q
"""

import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.alerts.conversion import alerts_from_batch
from src.alerts.model import SecurityAlert
from src.alerts.severity import Severity
from src.alerts.storage.store import (
    AlertQuery,
    AlertStore,
    AlertStoreError,
    AlertStoreIntegrityError,
)
from src.alerts.streaming import (
    BatchPersistResult,
    StreamSummary,
    iter_persist_alert_batches,
    process_csv_to_alerts,
)
from src.inference.csv_streaming import iter_detect_csv
from src.inference.detection import DetectionResult
from src.inference.model import FrozenModelIdentity
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import load_raw_record_transformer
from src.inference.schema import FeatureSchema, load_feature_schema

# Mini retention schema using real names so Phase 6.3 rules apply:
# retained(4) + constant(1) + duplicate-dropped(1) = 6 raw names.
RETAINED = ["Flow Duration", "Destination Port", "Fwd Header Length", "Init_Win_bytes_forward"]
CONSTANTS = ["Bwd PSH Flags"]
DUP_KEPT = "Fwd Header Length"
DUP_REMOVED = "Fwd Header Length.1"
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}

MEDIANS = np.array([10.0, 100.0, 1000.0, -5.0])
CENTERS = MEDIANS.copy()
SCALES = np.array([2.0, 10.0, 100.0, 1.0])

FIXED_TIME = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
LATER_TIME = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

# FakeBooster maps round(X[:,0]) -> class; transformer gives
# X0 = (flow - 10) / 2, so flow 10 -> BENIGN, 12 -> Bot, 14 -> DDoS.
FLOW_BENIGN = 10.0
FLOW_BOT = 12.0
FLOW_DDOS = 14.0


def record65(flow=FLOW_BOT, port=120.0, fwd=900.0, win=-9.0):
    return {
        "Flow Duration": flow,
        "Destination Port": port,
        "Fwd Header Length": fwd,
        "Init_Win_bytes_forward": win,
    }


def write_metadata(path: Path) -> Path:
    payload = {
        "verified": True,
        "features": RETAINED,
        "target_column": "Label",
        "label_mapping": dict(MAPPING),
        "inverse_label_mapping": {str(v): k for k, v in MAPPING.items()},
        "expected_rows": {"train": 10, "val": 11, "test": 11},
        "removed_constant_features": list(CONSTANTS),
        "removed_duplicate_features": [{"kept": DUP_KEPT, "removed": DUP_REMOVED}],
    }
    path.write_text(json.dumps(payload))
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_params(path: Path) -> Path:
    np.savez(path, medians=MEDIANS.copy(), centers=CENTERS.copy(), scales=SCALES.copy())
    return path


class FakeBooster:
    """Intended class = round(X[:,0]) clipped, p=0.8 on it; records calls."""

    def __init__(self, num_classes=3, fail_on_call=None):
        self._num_classes = num_classes
        self.calls = []
        self.fail_on_call = fail_on_call

    def predict(self, X, num_iteration=None):
        self.calls.append((len(X), num_iteration))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("synthetic booster failure")
        n = len(X)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        proba = np.full((n, self._num_classes), 0.1)
        proba[np.arange(n), intended] = 0.8
        return proba


class IdFactory:
    """Deterministic UUID4-hex factory; records every invocation."""

    def __init__(self, start=1):
        self._next = start
        self.calls = 0

    def __call__(self):
        self.calls += 1
        value = uuid.UUID(int=self._next, version=4).hex
        self._next += 1
        return value


class SequenceIdFactory:
    """Factory returning a fixed sequence (duplicate-ID simulations)."""

    def __init__(self, values):
        self._values = list(values)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self._values.pop(0)


def make_detection(predicted_index, probabilities, class_names=CLASS_NAMES):
    benign_p = probabilities[class_names.index("BENIGN")]
    return DetectionResult(
        predicted_class_index=predicted_index,
        predicted_class_name=class_names[predicted_index],
        is_benign_prediction=predicted_index == class_names.index("BENIGN"),
        is_attack_prediction=predicted_index != class_names.index("BENIGN"),
        confidence=probabilities[predicted_index],
        benign_probability=benign_p,
        attack_probability=1.0 - benign_p,
        probabilities=tuple(probabilities),
        top_predictions=(),
        model_experiment="synthetic_exp",
        best_iteration=7,
        checkpoint_sha256="synthetic-sha",
        schema_version=1,
    )


def benign_detection():
    return make_detection(0, (0.8, 0.1, 0.1))


def bot_detection():
    return make_detection(1, (0.1, 0.8, 0.1))


def ddos_detection():
    return make_detection(2, (0.1, 0.1, 0.8))


class StreamingBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.metadata = write_metadata(self.tmp / "preprocessing_metadata.json")
        self.params = write_params(self.tmp / "preprocessing_parameters.npz")
        self.params_sha = sha256_of(self.params)
        self.schema = load_feature_schema(
            self.metadata,
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
        )
        self.transformer = self.make_transformer()
        self.booster = FakeBooster()
        self.detector = self.make_detector(self.booster)
        self.db_path = self.tmp / "alerts.db"
        self.store = self.open_store()

    def open_store(self, path=None, **kw):
        store = AlertStore(path or self.db_path, **kw)
        self.addCleanup(store.close)
        return store

    def make_transformer(self, **kw):
        kw.setdefault("expected_params_sha256", self.params_sha)
        kw.setdefault("expected_num_features", len(RETAINED))
        kw.setdefault("expected_num_classes", len(CLASS_NAMES))
        return load_raw_record_transformer(
            metadata_path=self.metadata, params_path=self.params, **kw
        )

    def make_detector(self, booster=None, schema=None, **kw):
        identity = FrozenModelIdentity(
            experiment="synthetic_exp",
            checkpoint_path="synthetic/checkpoints/best_model.txt",
            checkpoint_sha256="synthetic-sha",
            config_path="synthetic/configs/training_config.json",
            config_sha256="synthetic-config-sha",
            best_iteration=7,
            tree_count=10,
            schema=schema if schema is not None else self.schema,
        )
        return FrozenDetector._from_identity(
            booster if booster is not None else FakeBooster(), identity, **kw
        )

    def write_csv(self, name, header, rows):
        path = self.tmp / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def write_records(self, records, header=None, name="data.csv"):
        header = list(header) if header is not None else list(RETAINED)
        return self.write_csv(name, header, [[r[h] for h in header] for r in records])

    def mixed_records(self):
        return [
            record65(flow=FLOW_BENIGN),
            record65(flow=FLOW_BOT),
            record65(flow=FLOW_DDOS),
            record65(flow=FLOW_BENIGN),
            record65(flow=FLOW_BOT),
        ]

    def process(self, path, **kw):
        kw.setdefault("detector", self.detector)
        kw.setdefault("transformer", self.transformer)
        kw.setdefault("store", self.store)
        kw.setdefault("source_id", "run-1")
        return process_csv_to_alerts(path, **kw)

    def stored_by_row(self, store=None):
        alerts = (store or self.store).list_alerts(AlertQuery(limit=1000))
        return sorted(alerts, key=lambda a: a.source_row_index)


class HappyPathTests(StreamingBase):
    def test_mixed_batch_boundaries_counts_and_storage(self):
        path = self.write_records(self.mixed_records())
        factory = IdFactory()
        summary = self.process(
            path, chunk_size=2, created_at=FIXED_TIME, alert_id_factory=factory
        )
        self.assertEqual(summary.total_rows, 5)
        self.assertEqual(summary.benign_suppressed_count, 2)
        self.assertEqual(summary.attack_prediction_count, 3)
        self.assertEqual(summary.inserted_count, 3)
        self.assertEqual(summary.duplicate_count, 0)
        self.assertEqual(summary.batches_processed, 3)
        self.assertEqual(summary.source_id, "run-1")
        # Factory invoked once per attack alert, never for BENIGN.
        self.assertEqual(factory.calls, 3)

        stored = self.stored_by_row()
        self.assertEqual(self.store.count_alerts(), 3)
        self.assertEqual([a.source_row_index for a in stored], [1, 2, 4])
        self.assertEqual(
            [a.predicted_class_name for a in stored], ["Bot", "DDoS", "Bot"]
        )
        for alert in stored:
            self.assertIs(alert.severity, Severity.MEDIUM)
            self.assertEqual(alert.source_id, "run-1")
            self.assertEqual(alert.created_at, FIXED_TIME)
            self.assertEqual(alert.model_experiment, "synthetic_exp")
            self.assertEqual(alert.best_iteration, 7)
            self.assertEqual(alert.checkpoint_sha256, "synthetic-sha")
            self.assertTrue(alert.is_attack_prediction)
            self.assertNotEqual(alert.predicted_class_name, "BENIGN")

    def test_probabilities_preserved_verbatim(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        self.process(path, created_at=FIXED_TIME)
        (alert,) = self.store.list_alerts()
        self.assertEqual(alert.probabilities, (0.1, 0.8, 0.1))
        self.assertEqual(alert.confidence_uncalibrated, 0.8)
        self.assertEqual(alert.benign_probability, 0.1)
        self.assertEqual(alert.attack_probability, 0.9)

    def test_top_k_propagates_and_zero_top_k_stores_none(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        self.process(path, top_k=2, created_at=FIXED_TIME)
        (alert,) = self.store.list_alerts()
        self.assertEqual(len(alert.top_predictions), 2)
        self.assertEqual(alert.top_predictions[0].class_name, "Bot")

        other_path = self.write_records(
            [record65(flow=FLOW_DDOS)], name="data2.csv"
        )
        self.process(
            other_path, top_k=0, source_id="run-2", created_at=FIXED_TIME
        )
        alerts = self.store.list_alerts(AlertQuery(source_id="run-2"))
        self.assertEqual(alerts[0].top_predictions, ())

    def test_iter_persist_preserves_first_row_index_per_batch(self):
        path = self.write_records(self.mixed_records())
        detections = iter_detect_csv(
            path, detector=self.detector, transformer=self.transformer, chunk_size=2
        )
        results = list(
            iter_persist_alert_batches(
                detections,
                schema=self.schema,
                store=self.store,
                source_id="run-1",
                created_at=FIXED_TIME,
                alert_id_factory=IdFactory(),
            )
        )
        self.assertEqual([r.first_row_index for r in results], [0, 2, 4])
        self.assertEqual([r.total_count for r in results], [2, 2, 1])
        self.assertEqual([r.benign_suppressed_count for r in results], [1, 1, 0])
        self.assertEqual([r.attack_prediction_count for r in results], [1, 1, 1])
        self.assertEqual([r.inserted_count for r in results], [1, 1, 1])
        self.assertEqual([r.duplicate_count for r in results], [0, 0, 0])
        for result in results:
            self.assertIsInstance(result, BatchPersistResult)

    def test_direct_envelopes_mixed_and_empty_batch(self):
        batches = [
            (0, (benign_detection(), bot_detection())),
            (2, ()),
            (2, (ddos_detection(),)),
        ]
        results = list(
            iter_persist_alert_batches(
                iter(batches),
                schema=self.schema,
                store=self.store,
                source_id="direct-1",
                created_at=FIXED_TIME,
                alert_id_factory=IdFactory(),
            )
        )
        self.assertEqual([r.total_count for r in results], [2, 0, 1])
        self.assertEqual(results[1].inserted_count, 0)
        self.assertEqual(self.store.count_alerts(), 2)
        rows = [a.source_row_index for a in self.stored_by_row()]
        self.assertEqual(rows, [1, 2])

    def test_header_only_csv_is_successful_noop(self):
        path = self.write_records([])
        summary = self.process(path)
        self.assertEqual(
            summary,
            StreamSummary(
                source_id="run-1",
                total_rows=0,
                benign_suppressed_count=0,
                attack_prediction_count=0,
                inserted_count=0,
                duplicate_count=0,
                batches_processed=0,
            ),
        )
        self.assertEqual(self.store.count_alerts(), 0)
        self.assertEqual(self.booster.calls, [])

    def test_all_benign_suppressed_factory_never_called(self):
        path = self.write_records(
            [record65(flow=FLOW_BENIGN), record65(flow=FLOW_BENIGN)]
        )
        factory = IdFactory()
        summary = self.process(
            path, chunk_size=1, created_at=FIXED_TIME, alert_id_factory=factory
        )
        self.assertEqual(summary.total_rows, 2)
        self.assertEqual(summary.benign_suppressed_count, 2)
        self.assertEqual(summary.attack_prediction_count, 0)
        self.assertEqual(summary.inserted_count, 0)
        self.assertEqual(summary.batches_processed, 2)
        self.assertEqual(factory.calls, 0)
        self.assertEqual(self.store.count_alerts(), 0)

    def test_missing_csv_raises_and_inserts_nothing(self):
        with self.assertRaises(FileNotFoundError):
            self.process(self.tmp / "missing.csv")
        self.assertEqual(self.store.count_alerts(), 0)


class LazinessAndEagerValidationTests(StreamingBase):
    def test_iter_persist_is_lazy_until_first_next(self):
        path = self.write_records(self.mixed_records())
        detections = iter_detect_csv(
            path, detector=self.detector, transformer=self.transformer, chunk_size=2
        )
        persisted = iter_persist_alert_batches(
            detections,
            schema=self.schema,
            store=self.store,
            source_id="run-1",
            created_at=FIXED_TIME,
            alert_id_factory=IdFactory(),
        )
        # Nothing pulled, predicted, or written yet.
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

        first = next(persisted)
        self.assertEqual(first.first_row_index, 0)
        # Exactly one upstream chunk predicted so far.
        self.assertEqual(len(self.booster.calls), 1)
        self.assertEqual(self.store.count_alerts(), 1)

    def test_iter_persist_eager_validation_pulls_nothing(self):
        pulled = []

        def source():
            pulled.append("pulled")
            yield (0, (bot_detection(),))

        # Bad source_id must raise at CALL time, not on first next().
        with self.assertRaises(ValueError):
            iter_persist_alert_batches(
                source(),
                schema=self.schema,
                store=self.store,
                source_id=None,
            )
        self.assertEqual(pulled, [])
        with self.assertRaises(TypeError):
            iter_persist_alert_batches(
                source(), schema="bogus", store=self.store, source_id="run-1"
            )
        self.assertEqual(pulled, [])
        with self.assertRaises(TypeError):
            iter_persist_alert_batches(
                source(), schema=self.schema, store=object(), source_id="run-1"
            )
        self.assertEqual(pulled, [])
        with self.assertRaises(ValueError):
            iter_persist_alert_batches(
                source(),
                schema=self.schema,
                store=self.store,
                source_id="run-1",
                created_at=datetime(2026, 1, 1),  # naive
            )
        self.assertEqual(pulled, [])
        with self.assertRaises(TypeError):
            iter_persist_alert_batches(
                source(),
                schema=self.schema,
                store=self.store,
                source_id="run-1",
                alert_id_factory=42,
            )
        self.assertEqual(pulled, [])
        self.assertEqual(self.store.count_alerts(), 0)

    def test_upstream_iterator_closed_when_persist_closed_early(self):
        closed = []

        class Closable:
            def __iter__(self):
                return self

            def __next__(self):
                return (0, (bot_detection(),))

            def close(self):
                closed.append(True)

        persisted = iter_persist_alert_batches(
            Closable(),
            schema=self.schema,
            store=self.store,
            source_id="run-1",
            created_at=FIXED_TIME,
            alert_id_factory=IdFactory(),
        )
        next(persisted)
        persisted.close()
        self.assertEqual(closed, [True])
        with self.assertRaises(StopIteration):
            next(persisted)

    def test_process_eager_validation_before_booster_or_store(self):
        path = self.write_records(self.mixed_records())
        with self.assertRaises(ValueError):
            self.process(path, source_id="")
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)


class SourceIdTests(StreamingBase):
    INVALID = [None, "", "   ", "x" * 129, "a\nb", "a\tb", "a\x7fb", 42, b"run-1"]

    def test_invalid_source_ids_rejected_before_processing(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for bad in self.INVALID:
            with self.subTest(bad=repr(bad)):
                self.booster.calls.clear()
                with self.assertRaises((ValueError, TypeError)):
                    self.process(path, source_id=bad)
                self.assertEqual(self.booster.calls, [])
                self.assertEqual(self.store.count_alerts(), 0)

    def test_boundary_128_chars_accepted_and_stored_verbatim(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        ok_id = "x" * 128
        summary = self.process(path, source_id=ok_id, created_at=FIXED_TIME)
        self.assertEqual(summary.source_id, ok_id)
        (alert,) = self.store.list_alerts()
        self.assertEqual(alert.source_id, ok_id)

        spaced = self.write_records([record65(flow=FLOW_BOT)], name="spaced.csv")
        self.process(spaced, source_id="run 1", created_at=FIXED_TIME)
        alerts = self.store.list_alerts(AlertQuery(source_id="run 1"))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].source_id, "run 1")


class DuplicateSemanticsTests(StreamingBase):
    def test_duplicate_alert_id_across_runs_first_write_wins(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        first_factory = SequenceIdFactory([uuid.UUID(int=77, version=4).hex])
        summary1 = self.process(
            path, source_id="run-1", created_at=FIXED_TIME,
            alert_id_factory=first_factory,
        )
        self.assertEqual(summary1.inserted_count, 1)
        (stored1,) = self.store.list_alerts()

        second_factory = SequenceIdFactory([uuid.UUID(int=77, version=4).hex])
        summary2 = self.process(
            path, source_id="run-1", created_at=LATER_TIME,
            alert_id_factory=second_factory,
        )
        self.assertEqual(summary2.inserted_count, 0)
        self.assertEqual(summary2.duplicate_count, 1)
        self.assertEqual(self.store.count_alerts(), 1)
        (stored2,) = self.store.list_alerts()
        # First write wins: original timestamp retained, not overwritten.
        self.assertEqual(stored2.alert_id, stored1.alert_id)
        self.assertEqual(stored2.created_at, FIXED_TIME)

    def test_duplicate_alert_id_across_batches_same_run_counted(self):
        dup_id = uuid.UUID(int=55, version=4).hex
        factory = SequenceIdFactory([dup_id, dup_id])
        path = self.write_records(
            [record65(flow=FLOW_BOT), record65(flow=FLOW_DDOS)]
        )
        summary = self.process(
            path, chunk_size=1, created_at=FIXED_TIME, alert_id_factory=factory
        )
        self.assertEqual(summary.inserted_count, 1)
        self.assertEqual(summary.duplicate_count, 1)
        (alert,) = self.store.list_alerts()
        self.assertEqual(alert.predicted_class_name, "Bot")  # first wins

    def test_duplicate_alert_id_within_one_batch_rejects_whole_batch(self):
        dup_id = uuid.UUID(int=56, version=4).hex
        factory = SequenceIdFactory([dup_id, dup_id])
        batches = [(0, (bot_detection(), ddos_detection()))]
        with self.assertRaises(ValueError):
            list(
                iter_persist_alert_batches(
                    iter(batches),
                    schema=self.schema,
                    store=self.store,
                    source_id="run-1",
                    created_at=FIXED_TIME,
                    alert_id_factory=factory,
                )
            )
        self.assertEqual(self.store.count_alerts(), 0)

    def test_repeated_ingestion_fresh_uuids_inserts_again_not_idempotent(self):
        path = self.write_records(
            [record65(flow=FLOW_BOT), record65(flow=FLOW_BENIGN)]
        )
        summary1 = self.process(path, created_at=FIXED_TIME)
        summary2 = self.process(path, created_at=FIXED_TIME)
        self.assertEqual(summary1.inserted_count, 1)
        # Documented semantics: fresh UUIDs => NOT deduplicated.
        self.assertEqual(summary2.inserted_count, 1)
        self.assertEqual(summary2.duplicate_count, 0)
        self.assertEqual(self.store.count_alerts(), 2)
        self.assertEqual(
            len(self.store.list_alerts(AlertQuery(source_id="run-1"))), 2
        )


class FailureAtomicityTests(StreamingBase):
    def test_malformed_row_in_later_chunk_preserves_earlier_commits(self):
        rows = [
            [FLOW_BOT, 120, 900, -9],
            [FLOW_BENIGN, 120, 900, -9],
            ["oops", 120, 900, -9],
            [FLOW_BOT, 120, 900, -9],
        ]
        path = self.write_csv("bad.csv", RETAINED, rows)
        with self.assertRaises(ValueError):
            self.process(path, chunk_size=2, created_at=FIXED_TIME)
        # Chunk 1 (Bot + BENIGN) committed; failing chunk inserted nothing.
        self.assertEqual(self.store.count_alerts(), 1)
        self.assertEqual(self.stored_by_row()[0].source_row_index, 0)

    def test_detector_failure_in_later_chunk_preserves_earlier_commits(self):
        self.booster.fail_on_call = 2
        path = self.write_records(self.mixed_records())
        with self.assertRaises(RuntimeError):
            self.process(path, chunk_size=2, created_at=FIXED_TIME)
        self.assertEqual(self.store.count_alerts(), 1)

    def test_conversion_failure_in_later_batch_preserves_earlier_commits(self):
        # Internally valid DetectionResult, but 2 probabilities vs schema's 3.
        bad = make_detection(1, (0.2, 0.8))
        batches = [
            (0, (bot_detection(),)),
            (1, (bad,)),
            (2, (ddos_detection(),)),
        ]
        results = []
        with self.assertRaises(ValueError):
            for result in iter_persist_alert_batches(
                iter(batches),
                schema=self.schema,
                store=self.store,
                source_id="run-1",
                created_at=FIXED_TIME,
                alert_id_factory=IdFactory(),
            ):
                results.append(result)
        self.assertEqual(len(results), 1)  # only chunk 1 yielded (post-commit)
        self.assertEqual(self.store.count_alerts(), 1)

    def test_closed_store_between_batches_yields_nothing_further(self):
        batches = [(0, (bot_detection(),)), (1, (ddos_detection(),))]
        persisted = iter_persist_alert_batches(
            iter(batches),
            schema=self.schema,
            store=self.store,
            source_id="run-1",
            created_at=FIXED_TIME,
            alert_id_factory=IdFactory(start=10),
        )
        first = next(persisted)
        self.assertEqual(first.inserted_count, 1)
        self.store.close()
        with self.assertRaises(AlertStoreError):
            next(persisted)
        # Reopen to verify only the first chunk was ever committed.
        reopened = self.open_store()
        self.assertEqual(reopened.count_alerts(), 1)

    def test_closed_store_process_inserts_nothing(self):
        other_db = self.tmp / "other.db"
        other = self.open_store(other_db)
        other.close()
        path = self.write_records([record65(flow=FLOW_BOT)])
        with self.assertRaises(AlertStoreError):
            self.process(path, store=other, created_at=FIXED_TIME)
        reopened = self.open_store(other_db)
        self.assertEqual(reopened.count_alerts(), 0)

    def test_locked_database_rolls_back_failing_chunk(self):
        locked_db = self.tmp / "locked.db"
        store = self.open_store(locked_db, timeout_seconds=0.2)
        raw = sqlite3.connect(str(locked_db), isolation_level=None)
        try:
            raw.execute("BEGIN IMMEDIATE")
            path = self.write_records([record65(flow=FLOW_BOT)])
            with self.assertRaises(AlertStoreError):
                self.process(path, store=store, created_at=FIXED_TIME)
        finally:
            if raw.in_transaction:
                raw.execute("ROLLBACK")
            raw.close()
        self.assertEqual(store.count_alerts(), 0)

    def test_incompatible_database_refused_and_bytes_unchanged(self):
        bad_db = self.tmp / "incompatible.db"
        store = self.open_store(bad_db)
        store.close()
        raw = sqlite3.connect(str(bad_db), isolation_level=None)
        try:
            raw.execute("PRAGMA user_version=99")
        finally:
            raw.close()
        before = hashlib.sha256(bad_db.read_bytes()).hexdigest()

        self.booster.calls.clear()
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(bad_db)
        after = hashlib.sha256(bad_db.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual(self.booster.calls, [])


class ArgumentAndLimitTests(StreamingBase):
    def test_wrong_types_rejected_eagerly(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        with self.assertRaises(TypeError):
            self.process(path, detector=object())
        with self.assertRaises(TypeError):
            self.process(path, transformer=object())
        with self.assertRaises(TypeError):
            self.process(path, store=object())
        with self.assertRaises(TypeError):
            process_csv_to_alerts(
                12345,
                detector=self.detector,
                transformer=self.transformer,
                store=self.store,
                source_id="run-1",
            )
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

    def test_invalid_chunk_sizes_rejected_before_booster(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for bad in (0, -1, True, 1.5, "10", 50001):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    self.process(path, chunk_size=bad)
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

    def test_chunk_size_above_transformer_cap_rejected_eagerly(self):
        capped = self.make_transformer(max_batch_rows=2)
        path = self.write_records(self.mixed_records())
        with self.assertRaises(ValueError):
            self.process(path, transformer=capped, chunk_size=3)
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

    def test_detector_smaller_internal_cap_rejects_chunk_fail_closed(self):
        small_detector = self.make_detector(
            self.booster, chunk_size=1, max_batch_rows=1
        )
        path = self.write_records(
            [record65(flow=FLOW_BOT), record65(flow=FLOW_BOT)]
        )
        with self.assertRaises(ValueError):
            self.process(path, detector=small_detector, chunk_size=2)
        self.assertEqual(self.store.count_alerts(), 0)

    def test_invalid_top_k_rejected_before_booster(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for bad in (-1, 4, True, 1.5):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    self.process(path, top_k=bad)
        self.assertEqual(self.booster.calls, [])

    def test_detector_transformer_schema_mismatch_rejected(self):
        alt_schema = FeatureSchema(
            features=("a", "b", "c", "d"),
            class_names=tuple(CLASS_NAMES),
            label_mapping=dict(MAPPING),
        )
        alt_booster = FakeBooster()
        alt_detector = self.make_detector(alt_booster, schema=alt_schema)
        path = self.write_records([record65(flow=FLOW_BOT)])
        with self.assertRaises(ValueError):
            self.process(path, detector=alt_detector)
        self.assertEqual(alt_booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

    def test_invalid_envelopes_fail_closed_prior_chunk_preserved(self):
        bad_sources = [
            [(0, (bot_detection(),)), ["not-a-tuple"]],
            [(0, (bot_detection(),)), (1, (bot_detection(),), "extra")],
            [(0, (bot_detection(),)), (-1, (bot_detection(),))],
            [(0, (bot_detection(),)), (True, (bot_detection(),))],
            [(0, (bot_detection(),)), (1, (d for d in [bot_detection()]))],
        ]
        for source in bad_sources:
            with self.subTest(source=repr(source)[:60]):
                count_before = self.store.count_alerts()
                with self.assertRaises((ValueError, TypeError)):
                    list(
                        iter_persist_alert_batches(
                            iter(source),
                            schema=self.schema,
                            store=self.store,
                            source_id=f"bad-{count_before}",
                            created_at=FIXED_TIME,
                            alert_id_factory=IdFactory(start=1000 + count_before),
                        )
                    )
                self.assertEqual(self.store.count_alerts(), count_before + 1)

    def test_timestamp_validation(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        naive = datetime(2026, 1, 1, 12, 0, 0)
        non_utc = datetime(
            2026, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=-5))
        )
        for bad in (naive, non_utc):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    self.process(path, created_at=bad)
        self.assertEqual(self.booster.calls, [])
        self.assertEqual(self.store.count_alerts(), 0)

        # Validated even when every prediction is BENIGN (inherited
        # Phase 7.2 semantics): naive time + all-BENIGN still fails,
        # detected eagerly before the booster runs.
        benign_path = self.write_records(
            [record65(flow=FLOW_BENIGN)], name="benign.csv"
        )
        with self.assertRaises(ValueError):
            self.process(benign_path, created_at=naive)
        self.assertEqual(self.booster.calls, [])

    def test_invalid_alert_id_factory_outputs_reject_chunk(self):
        for bad_value in ("not-a-uuid", str(uuid.uuid4()), uuid.uuid4().hex.upper()):
            with self.subTest(bad=bad_value):
                factory = SequenceIdFactory([bad_value])
                batches = [(0, (bot_detection(),))]
                with self.assertRaises(ValueError):
                    list(
                        iter_persist_alert_batches(
                            iter(batches),
                            schema=self.schema,
                            store=self.store,
                            source_id="run-bad-id",
                            created_at=FIXED_TIME,
                            alert_id_factory=factory,
                        )
                    )
                self.assertEqual(
                    self.store.list_alerts(AlertQuery(source_id="run-bad-id")), ()
                )

    def test_result_dataclass_invariants(self):
        with self.assertRaises(ValueError):
            BatchPersistResult(
                first_row_index=0, total_count=1, benign_suppressed_count=0,
                attack_prediction_count=1, inserted_count=0, duplicate_count=0,
            )
        with self.assertRaises(ValueError):
            BatchPersistResult(
                first_row_index=0, total_count=2, benign_suppressed_count=0,
                attack_prediction_count=1, inserted_count=1, duplicate_count=0,
            )
        with self.assertRaises(ValueError):
            BatchPersistResult(
                first_row_index=True, total_count=0, benign_suppressed_count=0,
                attack_prediction_count=0, inserted_count=0, duplicate_count=0,
            )
        with self.assertRaises(ValueError):
            StreamSummary(
                source_id=None, total_rows=0, benign_suppressed_count=0,
                attack_prediction_count=0, inserted_count=0,
                duplicate_count=0, batches_processed=0,
            )
        with self.assertRaises(ValueError):
            StreamSummary(
                source_id="run-1", total_rows=1, benign_suppressed_count=0,
                attack_prediction_count=0, inserted_count=0,
                duplicate_count=0, batches_processed=0,
            )


class ConversionReuseTests(StreamingBase):
    def test_streaming_uses_phase72_conversion_semantics(self):
        # alerts_from_batch (Phase 7.2) applied directly must agree
        # with what streaming persisted for the same inputs.
        results = self.detector.detect_preprocessed_batch(
            self.transformer.transform_batch(self.mixed_records())
        )
        expected_batch = alerts_from_batch(
            results,
            first_row_index=0,
            schema=self.schema,
            source_id="run-1",
            created_at=FIXED_TIME,
            alert_id_factory=IdFactory(start=500),
        )
        path = self.write_records(self.mixed_records())
        self.process(
            path, created_at=FIXED_TIME, alert_id_factory=IdFactory(start=500)
        )
        stored = self.stored_by_row()
        self.assertEqual(
            [a.to_dict() for a in stored],
            [a.to_dict() for a in expected_batch.alerts],
        )
        for alert in stored:
            self.assertIsInstance(alert, SecurityAlert)


class LazyImportTests(unittest.TestCase):
    def _run_fresh(self, code):
        project_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ok", proc.stdout)

    def test_streaming_import_does_not_load_lightgbm(self):
        self._run_fresh(
            "import sys\n"
            "import src.alerts.streaming\n"
            "assert 'lightgbm' not in sys.modules, 'lightgbm loaded eagerly'\n"
            "print('ok')\n"
        )

    def test_plain_alerts_package_import_stays_lazy(self):
        self._run_fresh(
            "import sys\n"
            "import src.alerts\n"
            "assert 'src.alerts.streaming' not in sys.modules\n"
            "assert 'lightgbm' not in sys.modules\n"
            "print('ok')\n"
        )


if __name__ == "__main__":
    unittest.main()
