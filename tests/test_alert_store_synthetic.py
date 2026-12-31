"""Synthetic-only tests for the Phase 7.3 SQLite alert store.

Temporary directories and ``:memory:`` databases only. Synthetic
``SecurityAlert`` objects only -- no model checkpoint, preprocessing
parameters, real datasets, or project database is ever touched.
Raw ``sqlite3`` connections opened by individual tests operate
exclusively on databases created inside the test's own temporary
directory (to simulate corruption/incompatibility/locking).

Run: .venv/bin/python -m pytest tests/test_alert_store_synthetic.py -q
"""

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from src.alerts import config as alert_core_cfg
from src.alerts.conversion import BatchAlertResult
from src.alerts.model import SecurityAlert
from src.alerts.severity import Severity
from src.alerts.storage import config as store_cfg
from src.alerts.storage.store import (
    AlertQuery,
    AlertStore,
    AlertStoreError,
    AlertStoreIntegrityError,
    InsertResult,
)
from src.inference.detection import ClassScore

FIXED_TIME = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)


def make_alert(alert_id=None, **overrides):
    base = dict(
        alert_id=alert_id or uuid.uuid4().hex,
        alert_schema_version=1,
        detection_schema_version=1,
        created_at=FIXED_TIME,
        source_row_index=0,
        predicted_class_index=1,
        predicted_class_name="Bot",
        is_attack_prediction=True,
        confidence_uncalibrated=0.8,
        benign_probability=0.1,
        attack_probability=0.9,
        probabilities=(0.1, 0.8, 0.1),
        severity=Severity.MEDIUM,
        severity_policy_version="uniform-medium-v1",
        model_experiment="synthetic_exp",
        best_iteration=7,
        checkpoint_sha256="synthetic-sha",
        source_id="run-1",
        top_predictions=(),
    )
    base.update(overrides)
    return SecurityAlert(**base)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StoreTestBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.db_path = self.tmp / "alerts.db"

    def open_store(self, path=None, **kw):
        store = AlertStore(path or self.db_path, **kw)
        self.addCleanup(store.close)
        return store

    def raw_connect(self, path=None):
        # Test-only manipulation of the test's own temporary database.
        return sqlite3.connect(str(path or self.db_path))


class InitializationTests(StoreTestBase):
    def test_new_database_created_with_secure_permissions(self):
        store = self.open_store()
        self.assertTrue(self.db_path.is_file())
        mode = self.db_path.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)
        self.assertEqual(store.count_alerts(), 0)
        store.close()

    def test_initialization_idempotent_and_preserves_data(self):
        store = self.open_store()
        alert = make_alert()
        store.add_alert(alert)
        store.close()
        reopened = self.open_store()  # same path: adopt, do not reset
        self.assertEqual(reopened.count_alerts(), 1)
        self.assertEqual(reopened.get_alert(alert.alert_id), alert)

    def test_preexisting_zero_byte_file_is_initialized_and_secured(self):
        self.db_path.write_bytes(b"")
        os.chmod(self.db_path, 0o644)
        store = self.open_store()
        self.assertEqual(store.count_alerts(), 0)
        self.assertEqual(self.db_path.stat().st_mode & 0o777, 0o600)

    def test_incompatible_user_version_zero_with_tables_rejected_unmodified(self):
        # Correction 1: user_version=0 with real tables is NOT "empty".
        conn = self.raw_connect()
        conn.execute("CREATE TABLE unrelated (x TEXT)")
        conn.execute("INSERT INTO unrelated VALUES ('keep-me')")
        conn.commit()
        conn.close()
        before = file_hash(self.db_path)
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)
        self.assertEqual(file_hash(self.db_path), before)  # not modified/adopted

    def test_incompatible_future_schema_version_rejected_unmodified(self):
        store = self.open_store()
        store.add_alert(make_alert())
        store.close()
        conn = self.raw_connect()
        conn.execute(f"PRAGMA user_version={store_cfg.STORE_SCHEMA_VERSION + 1}")
        conn.commit()
        conn.close()
        before = file_hash(self.db_path)
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)
        self.assertEqual(file_hash(self.db_path), before)

    def test_missing_table_under_current_version_rejected(self):
        store = self.open_store()
        store.close()
        conn = self.raw_connect()
        conn.execute("DROP TABLE alerts")
        conn.commit()
        conn.close()
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)

    def test_unexpected_extra_object_rejected(self):
        store = self.open_store()
        store.close()
        conn = self.raw_connect()
        conn.execute("CREATE TABLE extra_table (x TEXT)")
        conn.commit()
        conn.close()
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)

    def test_missing_index_rejected(self):
        store = self.open_store()
        store.close()
        conn = self.raw_connect()
        conn.execute("DROP INDEX idx_alerts_created")
        conn.commit()
        conn.close()
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)

    # -- F-1 remediation: SQL definition verification --

    @staticmethod
    def _canonical_index_sqls():
        return [
            "CREATE INDEX idx_alerts_source_created ON alerts(source_id, created_at, alert_id)",
            "CREATE INDEX idx_alerts_severity_created ON alerts(severity, created_at, alert_id)",
            "CREATE INDEX idx_alerts_class_created ON alerts(predicted_class_name, created_at, alert_id)",
            "CREATE INDEX idx_alerts_created ON alerts(created_at, alert_id)",
        ]

    def _craft_variant_database(self, table_sql, index_sqls):
        conn = self.raw_connect()
        try:
            conn.execute(table_sql)
            for statement in index_sqls:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version={store_cfg.STORE_SCHEMA_VERSION}")
            conn.execute(f"PRAGMA application_id={store_cfg.STORE_APPLICATION_ID}")
            conn.commit()
        finally:
            conn.close()

    def test_check_less_schema_rejected_unmodified(self):
        # F-1 regression: matching columns/PK/indexes/versions but no
        # CHECK constraints must not be adopted.
        checkless_table = (
            "CREATE TABLE alerts ("
            "alert_id TEXT NOT NULL PRIMARY KEY, "
            "source_id TEXT NOT NULL, "
            "predicted_class_name TEXT NOT NULL, "
            "severity TEXT NOT NULL, "
            "created_at TEXT NOT NULL, "
            "payload_json TEXT NOT NULL)"
        )
        self._craft_variant_database(checkless_table, self._canonical_index_sqls())
        sentinel_id = uuid.uuid4().hex
        conn = self.raw_connect()
        conn.execute(
            "INSERT INTO alerts VALUES (?, 'run-1', 'Bot', 'medium', "
            "'2026-01-01T00:00:00.000000Z', '{}')",
            (sentinel_id,),
        )
        conn.commit()
        conn.close()

        before = file_hash(self.db_path)
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)
        self.assertEqual(file_hash(self.db_path), before)  # bytes unchanged

        conn = self.raw_connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM alerts WHERE alert_id=?", (sentinel_id,)
            ).fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [("{}",)])  # sentinel row intact, not adopted/modified

    def test_harmless_sql_formatting_variants_adopted(self):
        # Lowercase keywords, extra whitespace, spacing around
        # punctuation, trailing semicolons: semantically identical
        # DDL must still open (normalization must not over-reject).
        variant_table = """
            create table alerts (
                alert_id text not null primary key,
                source_id text not null check ( length(source_id) between 1 and 128 ),
                predicted_class_name text not null check(length(predicted_class_name)>=1),
                severity text not null check(severity='medium'),
                created_at text not null,
                payload_json text not null check(json_valid(payload_json))
            );
        """
        variant_indexes = [
            "create index idx_alerts_source_created on alerts ( source_id , created_at , alert_id ) ;",
            "create index idx_alerts_severity_created on alerts ( severity , created_at , alert_id ) ;",
            "create index idx_alerts_class_created on alerts ( predicted_class_name , created_at , alert_id ) ;",
            "create index idx_alerts_created on alerts ( created_at , alert_id ) ;",
        ]
        self._craft_variant_database(variant_table, variant_indexes)
        store = self.open_store()
        alert = make_alert()
        self.assertEqual(store.add_alert(alert).inserted_count, 1)
        self.assertEqual(store.get_alert(alert.alert_id), alert)

    def test_severity_literal_case_difference_rejected_unmodified(self):
        # 'MEDIUM' != 'medium': string literals must never be
        # normalized away, so this variant is incompatible.
        variant_table = (
            "CREATE TABLE alerts ("
            "alert_id TEXT NOT NULL PRIMARY KEY, "
            "source_id TEXT NOT NULL CHECK (length(source_id) BETWEEN 1 AND 128), "
            "predicted_class_name TEXT NOT NULL CHECK (length(predicted_class_name) >= 1), "
            "severity TEXT NOT NULL CHECK (severity = 'MEDIUM'), "
            "created_at TEXT NOT NULL, "
            "payload_json TEXT NOT NULL CHECK (json_valid(payload_json)))"
        )
        self._craft_variant_database(variant_table, self._canonical_index_sqls())
        before = file_hash(self.db_path)
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)
        self.assertEqual(file_hash(self.db_path), before)

    def test_non_database_file_rejected_and_preserved(self):
        self.db_path.write_text("this is not a sqlite database\n", encoding="utf-8")
        before = file_hash(self.db_path)
        with self.assertRaises(AlertStoreIntegrityError):
            AlertStore(self.db_path)
        self.assertEqual(file_hash(self.db_path), before)

    def test_symlink_path_rejected(self):
        target = self.tmp / "real.db"
        target.write_bytes(b"")
        link = self.tmp / "link.db"
        link.symlink_to(target)
        with self.assertRaises(ValueError):
            AlertStore(link)

    def test_missing_parent_and_wrong_suffix_rejected(self):
        with self.assertRaises(ValueError):
            AlertStore(self.tmp / "nope" / "alerts.db")
        with self.assertRaises(ValueError):
            AlertStore(self.tmp / "alerts.csv")
        with self.assertRaises(ValueError):
            AlertStore(self.tmp / "alerts")  # no suffix

    def test_directory_path_rejected(self):
        with self.assertRaises(ValueError):
            AlertStore(self.tmp)

    def test_permission_failure_fails_safely_without_deleting(self):
        with mock.patch.object(os, "chmod", side_effect=OSError("synthetic chmod failure")):
            with self.assertRaises(AlertStoreError):
                AlertStore(self.db_path)
        # The (still empty/schema-only) file was not deleted by the failure.
        self.assertTrue(self.db_path.exists())

    def test_memory_database_round_trip(self):
        store = AlertStore(":memory:")
        self.addCleanup(store.close)
        alert = make_alert()
        self.assertEqual(store.add_alert(alert).inserted_count, 1)
        self.assertEqual(store.get_alert(alert.alert_id), alert)

    def test_invalid_timeout_rejected(self):
        for bad in (0, -1, True, "5", float("inf"), 61.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                AlertStore(":memory:", timeout_seconds=bad)


class InsertionTests(StoreTestBase):
    def test_single_insertion_preserves_alert_exactly(self):
        store = self.open_store()
        alert = make_alert(
            top_predictions=(ClassScore(1, "Bot", 0.8), ClassScore(0, "BENIGN", 0.1)),
            created_at=datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc),
        )
        result = store.add_alert(alert)
        self.assertEqual((result.inserted_count, result.duplicate_count, result.total_count), (1, 0, 1))
        stored = store.get_alert(alert.alert_id)
        self.assertEqual(stored, alert)
        self.assertEqual(stored.probabilities, (0.1, 0.8, 0.1))

    def test_batch_insertion_and_result_counts(self):
        store = self.open_store()
        alerts = tuple(make_alert(source_row_index=i) for i in range(5))
        result = store.add_alerts(alerts)
        self.assertEqual((result.inserted_count, result.duplicate_count), (5, 0))
        self.assertEqual(store.count_alerts(), 5)

    def test_empty_batch_is_valid_noop(self):
        store = self.open_store()
        result = store.add_alerts(())
        self.assertEqual((result.inserted_count, result.duplicate_count), (0, 0))

    def test_add_batch_result_delegates(self):
        store = self.open_store()
        alert = make_alert()
        batch = BatchAlertResult(alerts=(alert,), attack_prediction_count=1,
                                 benign_suppressed_count=3)
        result = store.add_batch_result(batch)
        self.assertEqual(result.inserted_count, 1)
        self.assertEqual(store.get_alert(alert.alert_id), alert)
        with self.assertRaises(TypeError):
            store.add_batch_result(object())

    def test_non_alert_objects_rejected_without_writes(self):
        store = self.open_store()
        for bad in ({"alert_id": "x"}, "alert", 5, None):
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                store.add_alert(bad)
        self.assertEqual(store.count_alerts(), 0)

    def test_source_id_required_at_storage_boundary(self):
        store = self.open_store()
        with self.assertRaises(ValueError):
            store.add_alert(make_alert(source_id=None))
        self.assertEqual(store.count_alerts(), 0)

    def test_tampered_alert_rejected_by_round_trip_revalidation(self):
        store = self.open_store()
        alert = make_alert()
        object.__setattr__(alert, "source_id", None)  # bypass frozen guard
        with self.assertRaises(ValueError):
            store.add_alert(alert)
        alert2 = make_alert()
        object.__setattr__(alert2, "confidence_uncalibrated", 0.01)  # breaks consistency
        with self.assertRaises(ValueError):
            store.add_alert(alert2)
        self.assertEqual(store.count_alerts(), 0)

    def test_batch_all_or_nothing_on_invalid_element(self):
        store = self.open_store()
        good1, good2 = make_alert(), make_alert()
        bad = make_alert(source_id=None)
        with self.assertRaises(ValueError):
            store.add_alerts((good1, bad, good2))
        self.assertEqual(store.count_alerts(), 0)  # nothing from the batch persisted

    def test_batch_size_cap(self):
        store = self.open_store()
        alerts = [make_alert()] * (store_cfg.MAX_STORE_BATCH_ROWS + 1)
        with self.assertRaises(ValueError):
            store.add_alerts(alerts)
        self.assertEqual(store.count_alerts(), 0)

    def test_oversized_payload_rejected_before_write(self):
        store = self.open_store()
        probs = (0.1, 0.8, 0.1) + (0.0,) * 20_000  # valid core alert, >64 KiB payload
        alert = make_alert(probabilities=probs)
        with self.assertRaises(ValueError):
            store.add_alert(alert)
        self.assertEqual(store.count_alerts(), 0)

    def test_malformed_batch_containers_rejected(self):
        store = self.open_store()
        for bad in (None, "alerts", {"a": 1}):
            with self.assertRaises(TypeError, msg=repr(bad)):
                store.add_alerts(bad)
        with self.assertRaises(TypeError):
            store.add_alerts(iter([make_alert()]))


class DuplicateHandlingTests(StoreTestBase):
    def test_duplicate_single_counts_and_preserves_original(self):
        store = self.open_store()
        alert = make_alert()
        first = store.add_alert(alert)
        # Same ID, different other fields: still a duplicate; original wins.
        impostor = make_alert(alert_id=alert.alert_id, source_row_index=999,
                              predicted_class_name="DDoS", predicted_class_index=2,
                              confidence_uncalibrated=0.1, probabilities=(0.8, 0.1, 0.1),
                              benign_probability=0.8, attack_probability=0.2,
                              top_predictions=())
        # impostor predicted idx2 prob 0.1 but confidence must equal probs[2]=0.1 ok;
        # benign 0.8 = probs[0] attack 0.2 consistent.
        second = store.add_alert(impostor)
        self.assertEqual((first.inserted_count, first.duplicate_count), (1, 0))
        self.assertEqual((second.inserted_count, second.duplicate_count), (0, 1))
        self.assertEqual(store.count_alerts(), 1)
        self.assertEqual(store.get_alert(alert.alert_id), alert)

    def test_duplicate_batch_counts(self):
        store = self.open_store()
        a, b = make_alert(), make_alert()
        store.add_alert(a)
        result = store.add_alerts((a, b, a))  # intra-batch repeat of a
        self.assertEqual((result.inserted_count, result.duplicate_count), (1, 2))
        self.assertEqual(store.count_alerts(), 2)

    def test_reinsertion_is_idempotent(self):
        store = self.open_store()
        alerts = tuple(make_alert() for _ in range(3))
        self.assertEqual(store.add_alerts(alerts).inserted_count, 3)
        again = store.add_alerts(alerts)
        self.assertEqual((again.inserted_count, again.duplicate_count), (0, 3))
        self.assertEqual(store.count_alerts(), 3)

    def test_concurrent_duplicate_insertion_single_row(self):
        alert = make_alert()
        stores = [AlertStore(self.db_path) for _ in range(2)]
        for s in stores:
            self.addCleanup(s.close)

        def insert(store):
            return store.add_alert(alert)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(insert, stores * 4))  # 8 attempts, 2 stores
        self.assertEqual(sum(r.inserted_count for r in results), 1)
        self.assertEqual(sum(r.duplicate_count for r in results), 7)
        self.assertEqual(stores[0].count_alerts(), 1)


class RetrievalTests(StoreTestBase):
    def setUp(self):
        super().setUp()
        self.store = self.open_store()
        self.t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        self.alerts = []
        specs = [
            dict(source_id="run-a", predicted_class_name="Bot", predicted_class_index=1,
                 confidence_uncalibrated=0.8, probabilities=(0.1, 0.8, 0.1),
                 benign_probability=0.1, attack_probability=0.9,
                 created_at=self.t0, source_row_index=0),
            dict(source_id="run-a", predicted_class_name="DDoS", predicted_class_index=2,
                 confidence_uncalibrated=0.7, probabilities=(0.2, 0.1, 0.7),
                 benign_probability=0.2, attack_probability=0.8,
                 created_at=self.t0 + timedelta(hours=1), source_row_index=1),
            dict(source_id="run-b", predicted_class_name="Bot", predicted_class_index=1,
                 confidence_uncalibrated=0.6, probabilities=(0.3, 0.6, 0.1),
                 benign_probability=0.3, attack_probability=0.7,
                 created_at=self.t0 + timedelta(hours=2), source_row_index=2),
        ]
        for spec in specs:
            alert = make_alert(**spec)
            self.alerts.append(alert)
            self.store.add_alert(alert)

    def test_get_by_id_and_absent(self):
        self.assertEqual(self.store.get_alert(self.alerts[0].alert_id), self.alerts[0])
        self.assertIsNone(self.store.get_alert(uuid.uuid4().hex))

    def test_get_malformed_id_rejected_before_sql(self):
        for bad in ("not-a-uuid", "", 123, None, uuid.UUID(int=1, version=1).hex):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.store.get_alert(bad)

    def test_filter_by_source(self):
        rows = self.store.list_alerts(AlertQuery(source_id="run-a"))
        self.assertEqual([a.alert_id for a in rows],
                         [self.alerts[0].alert_id, self.alerts[1].alert_id])
        self.assertEqual(self.store.count_alerts(AlertQuery(source_id="run-a")), 2)
        self.assertEqual(self.store.list_alerts(AlertQuery(source_id="nope")), ())

    def test_filter_by_severity(self):
        rows = self.store.list_alerts(AlertQuery(severity=Severity.MEDIUM))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(a.severity is Severity.MEDIUM for a in rows))

    def test_filter_by_class(self):
        rows = self.store.list_alerts(AlertQuery(predicted_class_name="Bot"))
        self.assertEqual([a.alert_id for a in rows],
                         [self.alerts[0].alert_id, self.alerts[2].alert_id])

    def test_filter_by_time_range_half_open(self):
        rows = self.store.list_alerts(AlertQuery(
            created_after=self.t0 + timedelta(hours=1),
            created_before=self.t0 + timedelta(hours=2)))
        self.assertEqual([a.alert_id for a in rows], [self.alerts[1].alert_id])
        rows = self.store.list_alerts(AlertQuery(created_after=self.t0))
        self.assertEqual(len(rows), 3)  # inclusive lower bound

    def test_pagination_stable_order_with_ties(self):
        store = AlertStore(self.tmp / "ties.db")
        self.addCleanup(store.close)
        tied = [make_alert(created_at=self.t0, source_row_index=i) for i in range(5)]
        store.add_alerts(tuple(tied))
        expected_order = sorted(a.alert_id for a in tied)  # same time -> alert_id order
        page1 = store.list_alerts(AlertQuery(limit=2, offset=0))
        page2 = store.list_alerts(AlertQuery(limit=2, offset=2))
        page3 = store.list_alerts(AlertQuery(limit=2, offset=4))
        seen = [a.alert_id for a in page1 + page2 + page3]
        self.assertEqual(seen, expected_order)
        self.assertEqual(len(set(seen)), 5)  # disjoint pages

    def test_query_validation(self):
        for kw in (dict(limit=0), dict(limit=1001), dict(limit=True), dict(limit=1.5),
                   dict(offset=-1), dict(offset=True),
                   dict(severity="medium"), dict(predicted_class_name=""),
                   dict(source_id=""), dict(source_id="x" * 129),
                   dict(created_after=datetime(2026, 1, 1)),  # naive
                   dict(created_after=self.t0, created_before=self.t0),
                   dict(created_after=self.t0 + timedelta(hours=2), created_before=self.t0)):
            with self.assertRaises(ValueError, msg=repr(kw)):
                AlertQuery(**kw)
        q = AlertQuery(limit=1000, offset=store_cfg.MAX_QUERY_OFFSET)  # boundaries accepted
        self.assertEqual(q.limit, 1000)


class CorruptionTests(StoreTestBase):
    def _tamper(self, sql, params=()):
        conn = self.raw_connect()
        try:
            conn.execute(sql, params)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def test_non_json_payload_is_integrity_error_not_absence(self):
        store = self.open_store()
        alert = make_alert()
        store.add_alert(alert)
        # The json_valid CHECK rejects non-JSON at write time...
        with self.assertRaises(sqlite3.IntegrityError):
            self._tamper("UPDATE alerts SET payload_json='not json' WHERE alert_id=?",
                         (alert.alert_id,))
        # ...so simulate deeper corruption with valid-JSON wrong-shape data.
        self._tamper("UPDATE alerts SET payload_json='[1, 2, 3]' WHERE alert_id=?",
                     (alert.alert_id,))
        with self.assertRaises(AlertStoreIntegrityError):
            store.get_alert(alert.alert_id)
        with self.assertRaises(AlertStoreIntegrityError):
            store.list_alerts()

    def test_valid_json_wrong_shape_is_integrity_error(self):
        store = self.open_store()
        alert = make_alert()
        store.add_alert(alert)
        self._tamper("UPDATE alerts SET payload_json=? WHERE alert_id=?",
                     (json.dumps({"bogus": 1}), alert.alert_id))
        with self.assertRaises(AlertStoreIntegrityError):
            store.get_alert(alert.alert_id)
        self.assertEqual(store.count_alerts(), 1)  # COUNT does not deserialize; still works

    def test_column_payload_mismatch_is_integrity_error(self):
        store = self.open_store()
        alert = make_alert()
        store.add_alert(alert)
        # The severity CHECK (='medium') already rejects that tamper at write time.
        with self.assertRaises(sqlite3.IntegrityError):
            self._tamper("UPDATE alerts SET severity='critical' WHERE alert_id=?",
                         (alert.alert_id,))
        for sql in (
            "UPDATE alerts SET source_id='other' WHERE alert_id=?",
            "UPDATE alerts SET predicted_class_name='DDoS' WHERE alert_id=?",
            "UPDATE alerts SET created_at='2020-01-01T00:00:00.000000Z' WHERE alert_id=?",
        ):
            self._tamper(sql, (alert.alert_id,))
            with self.assertRaises(AlertStoreIntegrityError, msg=sql):
                store.get_alert(alert.alert_id)
            self._tamper("UPDATE alerts SET severity='medium', source_id='run-1', "
                         "predicted_class_name='Bot', "
                         "created_at='2026-12-31T12:00:00.000000Z' WHERE alert_id=?",
                         (alert.alert_id,))
        self.assertEqual(store.get_alert(alert.alert_id), alert)  # restored row reads clean

    def test_truncated_database_file_rejected_on_open(self):
        store = self.open_store()
        store.add_alert(make_alert())
        store.close()
        data = self.db_path.read_bytes()
        self.db_path.write_bytes(data[: len(data) // 2])
        with self.assertRaises(AlertStoreError):
            AlertStore(self.db_path)


class LockingAndLifecycleTests(StoreTestBase):
    def test_locked_database_surfaces_bounded_error_then_recovers(self):
        store = self.open_store(timeout_seconds=0.05)
        alert = make_alert()
        raw = self.raw_connect()
        raw.execute("BEGIN IMMEDIATE")
        try:
            with self.assertRaises(AlertStoreError):
                store.add_alert(alert)
        finally:
            raw.execute("ROLLBACK")
            raw.close()
        self.assertEqual(store.count_alerts(), 0)
        self.assertEqual(store.add_alert(alert).inserted_count, 1)  # works after release

    def test_close_idempotent_and_use_after_close_rejected(self):
        store = AlertStore(self.db_path)
        store.close()
        store.close()  # second close is a no-op
        self.assertTrue(store.closed)
        for op in (lambda: store.count_alerts(),
                   lambda: store.add_alert(make_alert()),
                   lambda: store.get_alert(uuid.uuid4().hex),
                   lambda: store.list_alerts()):
            with self.assertRaises(AlertStoreError):
                op()

    def test_context_manager_closes(self):
        with AlertStore(self.db_path) as store:
            store.add_alert(make_alert())
        self.assertTrue(store.closed)
        with self.assertRaises(AlertStoreError):
            with store:
                pass

    def test_insert_result_validation(self):
        ok = InsertResult(inserted_count=2, duplicate_count=1)
        self.assertEqual(ok.total_count, 3)
        for kw in (dict(inserted_count=True, duplicate_count=0),
                   dict(inserted_count=-1, duplicate_count=0),
                   dict(inserted_count=0, duplicate_count=1.5)):
            with self.assertRaises(ValueError, msg=repr(kw)):
                InsertResult(**kw)

    def test_config_reuses_alert_core_batch_cap(self):
        self.assertEqual(store_cfg.MAX_STORE_BATCH_ROWS, alert_core_cfg.MAX_ALERT_BATCH_ROWS)
        self.assertEqual(store_cfg.MAX_STORE_BATCH_ROWS, 50_000)


class LazyImportTests(unittest.TestCase):
    def test_plain_storage_import_is_lazy(self):
        import subprocess
        import sys

        code = (
            "import sys\n"
            "import src.alerts.storage\n"
            "for m in ('lightgbm', 'src.inference.predictor', 'src.inference.model',"
            " 'sqlite3'):\n"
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


if __name__ == "__main__":
    unittest.main()
