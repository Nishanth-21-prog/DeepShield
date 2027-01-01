"""Synthetic-only tests for the Phase 7.4 alert CLI (Step 2).

Synthetic metadata/parameters, a fake booster, temporary CSVs and
temporary databases only. Every test injects prebuilt
detector/transformer objects through ``main``'s internal loader
parameters (never CLI arguments); the genuine checkpoint and
preprocessing parameters are never loaded, and no project dataset
or database is touched.

Run: .venv/bin/python -m pytest tests/test_alert_cli_synthetic.py -q
"""

import csv
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from src.alerts import cli as alerts_cli
from src.alerts.cli import build_parser, main
from src.alerts.storage.store import AlertQuery, AlertStore
from src.inference.model import FrozenModelIdentity
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import load_raw_record_transformer
from src.inference.schema import load_feature_schema

RETAINED = ["Flow Duration", "Destination Port", "Fwd Header Length", "Init_Win_bytes_forward"]
CONSTANTS = ["Bwd PSH Flags"]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}
MEDIANS = np.array([10.0, 100.0, 1000.0, -5.0])
SCALES = np.array([2.0, 10.0, 100.0, 1.0])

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
        "removed_duplicate_features": [{"kept": "Fwd Header Length", "removed": "Fwd Header Length.1"}],
    }
    path.write_text(json.dumps(payload))
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


class Recorder:
    """Loader/factory seam double: counts calls, optionally raises."""

    def __init__(self, obj=None, exc=None, factory=None):
        self.obj = obj
        self.exc = exc
        self.factory = factory
        self.calls = 0
        self.seen = []

    def __call__(self, *args):
        self.calls += 1
        self.seen.append(args)
        if self.exc is not None:
            raise self.exc
        if self.factory is not None:
            return self.factory(*args)
        return self.obj


class SequenceIdFactory:
    def __init__(self, values):
        self._values = list(values)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self._values.pop(0)


class CliBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.metadata = write_metadata(self.tmp / "preprocessing_metadata.json")
        self.params = self.tmp / "preprocessing_parameters.npz"
        np.savez(self.params, medians=MEDIANS.copy(), centers=MEDIANS.copy(), scales=SCALES.copy())
        self.schema = load_feature_schema(
            self.metadata, expected_num_features=len(RETAINED), expected_num_classes=len(CLASS_NAMES)
        )
        self.transformer = load_raw_record_transformer(
            metadata_path=self.metadata,
            params_path=self.params,
            expected_params_sha256=sha256_of(self.params),
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
        )
        self.booster = FakeBooster()
        self.detector = self.make_detector(self.booster)
        self.detector_loader = Recorder(self.detector)
        self.transformer_loader = Recorder(self.transformer)
        self.store_factory = Recorder(factory=lambda path: AlertStore(path))
        self.db_path = self.tmp / "alerts.db"

    def make_detector(self, booster, **kw):
        identity = FrozenModelIdentity(
            experiment="synthetic_exp",
            checkpoint_path="synthetic/checkpoints/best_model.txt",
            checkpoint_sha256="synthetic-sha",
            config_path="synthetic/configs/training_config.json",
            config_sha256="synthetic-config-sha",
            best_iteration=7,
            tree_count=10,
            schema=self.schema,
        )
        return FrozenDetector._from_identity(booster, identity, **kw)

    def make_capped_transformer(self, cap):
        return load_raw_record_transformer(
            metadata_path=self.metadata,
            params_path=self.params,
            expected_params_sha256=sha256_of(self.params),
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
            max_batch_rows=cap,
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

    def run_cli(self, argv, **seams):
        seams.setdefault("detector_loader", self.detector_loader)
        seams.setdefault("transformer_loader", self.transformer_loader)
        seams.setdefault("store_factory", self.store_factory)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, **seams)
        return code, out.getvalue(), err.getvalue()

    def ingest_argv(self, path, db=None, source_id="run-1", *extra):
        return ["ingest", "--input", str(path), "--db", str(db or self.db_path),
                "--source-id", source_id, *extra]

    def populated_db(self):
        """Ingest run-1 (3 alerts) + run-2 (1 alert); return AlertStore view."""
        path = self.write_records(self.mixed_records())
        code, _, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "2")
        )
        self.assertEqual(code, 0, msg=err)
        path2 = self.write_records([record65(flow=FLOW_DDOS)], name="second.csv")
        code, _, err = self.run_cli(self.ingest_argv(path2, None, "run-2"))
        self.assertEqual(code, 0, msg=err)

    def open_db(self, path=None):
        store = AlertStore(path or self.db_path)
        self.addCleanup(store.close)
        return store

    def tamper_user_version(self, path, version=99):
        raw = sqlite3.connect(str(path), isolation_level=None)
        try:
            raw.execute(f"PRAGMA user_version={version}")
        finally:
            raw.close()


class ParserTests(CliBase):
    def test_ingest_defaults(self):
        args = build_parser().parse_args(
            ["ingest", "--input", "x.csv", "--db", "a.db", "--source-id", "s"]
        )
        self.assertEqual(args.command, "ingest")
        self.assertEqual(args.chunk_size, 10000)
        self.assertEqual(args.top_k, 3)

    def test_list_defaults(self):
        args = build_parser().parse_args(["list", "--db", "a.db"])
        self.assertEqual(args.limit, 100)
        self.assertEqual(args.offset, 0)
        self.assertIsNone(args.source_id)
        self.assertIsNone(args.severity)

    def test_subcommand_required_and_unknown_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli([])
        self.assertEqual(ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["bogus"])
        self.assertEqual(ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["list", "--db", "a.db", "--nope"])
        self.assertEqual(ctx.exception.code, 2)

    def test_unknown_severity_rejected_by_parser(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["list", "--db", "a.db", "--severity", "high"])
        self.assertEqual(ctx.exception.code, 2)

    def test_naive_and_nonutc_datetimes_rejected_by_parser(self):
        for bad in ("2027-01-01T12:00:00", "2027-01-01T12:00:00+05:00"):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as ctx:
                    self.run_cli(["list", "--db", "a.db", "--after", bad])
                self.assertEqual(ctx.exception.code, 2)

    def test_utc_datetime_forms_accepted(self):
        args = build_parser().parse_args(
            ["list", "--db", "a.db", "--after", "2027-01-01T12:00:00Z",
             "--before", "2027-01-02T00:00:00+00:00"]
        )
        self.assertEqual(args.created_after.utcoffset().total_seconds(), 0)
        self.assertLess(args.created_after, args.created_before)

    def test_memory_db_rejected_for_all_commands(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for argv in (
            self.ingest_argv(path, db=":memory:"),
            ["init", "--db", ":memory:"],
            ["list", "--db", ":memory:"],
            ["get", "--db", ":memory:", "--alert-id", uuid.uuid4().hex],
            ["count", "--db", ":memory:"],
        ):
            with self.subTest(argv=argv[0]):
                code, out, err = self.run_cli(argv)
                self.assertEqual(code, 1)
                self.assertIn(":memory:", err)
        self.assertEqual(self.detector_loader.calls, 0)
        self.assertEqual(self.store_factory.calls, 0)


class IngestPreflightTests(CliBase):
    def assert_preflight_fails(self, argv, needle=None):
        code, out, err = self.run_cli(argv)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        if needle:
            self.assertIn(needle, err)
        self.assertEqual(self.detector_loader.calls, 0)
        self.assertEqual(self.transformer_loader.calls, 0)
        self.assertEqual(self.store_factory.calls, 0)
        return err

    def test_missing_input(self):
        self.assert_preflight_fails(
            self.ingest_argv(self.tmp / "missing.csv"), "not found"
        )

    def test_input_is_directory(self):
        self.assert_preflight_fails(self.ingest_argv(self.tmp), "not a regular file")

    def test_invalid_db_suffix(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        self.assert_preflight_fails(
            self.ingest_argv(path, db=self.tmp / "alerts.txt"), ".db"
        )

    def test_db_parent_missing(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        self.assert_preflight_fails(
            self.ingest_argv(path, db=self.tmp / "nope" / "alerts.db"),
            "parent directory",
        )

    def test_db_symlink_refused(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        target = self.tmp / "real.db"
        target.write_bytes(b"")
        link = self.tmp / "link.db"
        link.symlink_to(target)
        self.assert_preflight_fails(
            self.ingest_argv(path, db=link), "symlink"
        )

    def test_existing_db_non_regular_refused(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        dbdir = self.tmp / "dir.db"
        dbdir.mkdir()
        self.assert_preflight_fails(
            self.ingest_argv(path, db=dbdir), "not a regular file"
        )

    def test_input_db_alias_refused(self):
        same = self.tmp / "same.db"
        same.write_text("synthetic")
        self.assert_preflight_fails(self.ingest_argv(same, db=same), "same file")

    def test_chunk_and_topk_bounds_preflight(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        self.assert_preflight_fails(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "0"), "chunk-size"
        )
        self.assert_preflight_fails(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "50001"), "chunk-size"
        )
        self.assert_preflight_fails(
            self.ingest_argv(path, None, "run-1", "--top-k", "-1"), "top-k"
        )

    def test_invalid_source_ids_preflight(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for bad in ("", "   ", "x" * 129, "a\nb"):
            with self.subTest(bad=repr(bad)):
                self.assert_preflight_fails(self.ingest_argv(path, None, bad))
        self.assertFalse(self.db_path.exists())

    def test_protected_input_path_refused_without_opening(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        with mock.patch.object(
            alerts_cli, "_PROTECTED_INPUT_PATHS", (path.resolve(),)
        ):
            self.assert_preflight_fails(self.ingest_argv(path), "protected")

    def test_loader_failure_creates_no_database(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        failing = Recorder(exc=RuntimeError("synthetic load failure"))
        code, out, err = self.run_cli(
            self.ingest_argv(path), detector_loader=failing
        )
        self.assertEqual(code, 1)
        self.assertIn("synthetic load failure", err)
        self.assertEqual(self.store_factory.calls, 0)
        self.assertFalse(self.db_path.exists())

    def test_top_k_above_class_count_rejected_before_store_open(self):
        # F-1 regression (audit probe P1): top-k bound depends on the
        # loaded detector (3 synthetic classes), so it is validated
        # after loading but BEFORE the store is opened/created.
        path = self.write_records([record65(flow=FLOW_BOT)])
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--top-k", "99")
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("top_k", err)
        self.assertEqual(self.detector_loader.calls, 1)
        self.assertEqual(self.transformer_loader.calls, 1)
        self.assertEqual(self.store_factory.calls, 0)
        self.assertFalse(self.db_path.exists())

    def test_chunk_size_above_transformer_cap_rejected_before_store_open(self):
        # F-1 regression: chunk bound depends on the loaded
        # transformer's cap (2) while passing the global preflight.
        path = self.write_records([record65(flow=FLOW_BOT)])
        capped_loader = Recorder(self.make_capped_transformer(2))
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "3"),
            transformer_loader=capped_loader,
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("chunk_size", err)
        self.assertEqual(self.detector_loader.calls, 1)
        self.assertEqual(capped_loader.calls, 1)
        self.assertEqual(self.store_factory.calls, 0)
        self.assertFalse(self.db_path.exists())

    def test_chunk_size_at_transformer_cap_accepted(self):
        # Boundary control for the F-1 block: chunk == cap proceeds.
        path = self.write_records([record65(flow=FLOW_BOT)])
        capped_loader = Recorder(self.make_capped_transformer(2))
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "2"),
            transformer_loader=capped_loader,
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(self.store_factory.calls, 1)
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(self.open_db().count_alerts(), 1)


class IngestTests(CliBase):
    def test_mixed_ingestion_success(self):
        path = self.write_records(self.mixed_records())
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "2")
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(out, "")  # no per-row detections on stdout
        self.assertIn("ingested 2 row(s)", err)
        self.assertIn("ingested 5 row(s)", err)
        self.assertIn("Ingestion complete.", err)
        self.assertIn("Processed 5 row(s) in 3 batch(es).", err)
        self.assertIn("BENIGN predictions suppressed: 2", err)
        self.assertIn("Alerts inserted: 3", err)
        self.assertIn("Duplicate alerts skipped: 0", err)
        self.assertIn("Source ID: run-1", err)
        self.assertIn("synthetic_exp", err)
        self.assertIn("not a dedup key", err)
        # Privacy: no raw record values surface in CLI output.
        self.assertNotIn("900", out + err)
        self.assertNotIn("payload", (out + err).lower())

        store = self.open_db()
        self.assertEqual(store.count_alerts(), 3)
        alerts = sorted(store.list_alerts(), key=lambda a: a.source_row_index)
        self.assertEqual([a.source_row_index for a in alerts], [1, 2, 4])
        self.assertEqual(
            [a.predicted_class_name for a in alerts], ["Bot", "DDoS", "Bot"]
        )
        self.assertTrue(all(a.source_id == "run-1" for a in alerts))
        mode = self.db_path.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_header_only_ingestion(self):
        path = self.write_records([])
        code, out, err = self.run_cli(self.ingest_argv(path))
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Processed 0 row(s) in 0 batch(es).", err)
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(self.open_db().count_alerts(), 0)

    def test_all_benign_ingestion(self):
        path = self.write_records(
            [record65(flow=FLOW_BENIGN), record65(flow=FLOW_BENIGN)]
        )
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "1")
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("BENIGN predictions suppressed: 2", err)
        self.assertIn("Alerts inserted: 0", err)
        self.assertEqual(self.open_db().count_alerts(), 0)

    def test_partial_ingestion_after_second_batch_failure(self):
        self.booster.fail_on_call = 2
        path = self.write_records(self.mixed_records())
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "2")
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("synthetic booster failure", err)
        self.assertIn("PARTIAL INGESTION", err)
        self.assertIn("2 row(s) in 1 committed batch(es)", err)
        self.assertIn("1 inserted", err)
        self.assertNotIn("Ingestion complete.", err)
        store = self.open_db()
        self.assertEqual(store.count_alerts(), 1)

    def test_malformed_row_partial_ingestion(self):
        rows = [
            [FLOW_BOT, 120, 900, -9],
            [FLOW_BENIGN, 120, 900, -9],
            ["oops", 120, 900, -9],
        ]
        path = self.write_csv("bad.csv", RETAINED, rows)
        code, out, err = self.run_cli(
            self.ingest_argv(path, None, "run-1", "--chunk-size", "2")
        )
        self.assertEqual(code, 1)
        self.assertIn("PARTIAL INGESTION", err)
        self.assertEqual(self.open_db().count_alerts(), 1)

    def test_duplicate_across_runs_reported_first_wins(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        alert_id = uuid.UUID(int=4242, version=4).hex
        code, _, err = self.run_cli(
            self.ingest_argv(path),
            alert_id_factory=SequenceIdFactory([alert_id]),
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Alerts inserted: 1", err)

        code, _, err = self.run_cli(
            self.ingest_argv(path),
            alert_id_factory=SequenceIdFactory([alert_id]),
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Duplicate alerts skipped: 1", err)
        self.assertIn("Alerts inserted: 0", err)
        store = self.open_db()
        self.assertEqual(store.count_alerts(), 1)
        self.assertEqual(store.list_alerts()[0].alert_id, alert_id)

    def test_repeated_ingestion_fresh_ids_inserts_again(self):
        path = self.write_records([record65(flow=FLOW_BOT)])
        for _ in range(2):
            code, _, err = self.run_cli(self.ingest_argv(path))
            self.assertEqual(code, 0, msg=err)
            self.assertIn("Alerts inserted: 1", err)
        self.assertEqual(self.open_db().count_alerts(), 2)

    def test_incompatible_db_refused_bytes_unchanged(self):
        store = self.open_db()
        store.close()
        self.tamper_user_version(self.db_path)
        before = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        path = self.write_records([record65(flow=FLOW_BOT)])
        code, out, err = self.run_cli(self.ingest_argv(path))
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertNotIn("PARTIAL INGESTION", err)  # failure before any commit
        after = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)


class InitTests(CliBase):
    def test_init_creates_secure_db_and_is_idempotent(self):
        code, out, err = self.run_cli(["init", "--db", str(self.db_path)])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("schema version 1", out)
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(self.db_path.stat().st_mode & 0o777, 0o600)

        path = self.write_records([record65(flow=FLOW_BOT)])
        code, _, err = self.run_cli(self.ingest_argv(path))
        self.assertEqual(code, 0, msg=err)

        code, out, err = self.run_cli(["init", "--db", str(self.db_path)])
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(self.open_db().count_alerts(), 1)  # contents preserved

    def test_init_incompatible_db_refused_bytes_unchanged(self):
        store = self.open_db()
        store.close()
        self.tamper_user_version(self.db_path)
        before = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        code, out, err = self.run_cli(["init", "--db", str(self.db_path)])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertEqual(before, hashlib.sha256(self.db_path.read_bytes()).hexdigest())

    def test_init_bad_path_preflight(self):
        code, _, err = self.run_cli(["init", "--db", str(self.tmp / "x.txt")])
        self.assertEqual(code, 1)
        self.assertEqual(self.store_factory.calls, 0)


class ListGetCountTests(CliBase):
    def setUp(self):
        super().setUp()
        self.populated_db()

    def test_list_all_projection_and_privacy(self):
        code, out, err = self.run_cli(["list", "--db", str(self.db_path)])
        self.assertEqual(code, 0, msg=err)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        joined = "\n".join(lines)
        self.assertIn("class=Bot(1)", joined)
        self.assertIn("class=DDoS(2)", joined)
        self.assertIn("severity=medium", joined)
        self.assertIn("confidence_uncalibrated=0.8", joined)
        self.assertIn("source_id=run-1", joined)
        self.assertIn("source_row_index=4", joined)
        self.assertIn("checkpoint_sha256=synthetic-sha", joined)
        # Privacy: no payload, probability vector, top-k, or raw cells.
        self.assertNotIn("payload", joined.lower())
        self.assertNotIn("top_predictions", joined)
        self.assertNotIn("[0.1", joined)
        self.assertNotIn("900", joined)
        self.assertEqual(self.detector_loader.calls, 2)  # only the 2 ingests

    def test_list_filters(self):
        def run(*extra):
            code, out, err = self.run_cli(["list", "--db", str(self.db_path), *extra])
            self.assertEqual(code, 0, msg=err)
            return [ln for ln in out.splitlines() if ln.strip()]

        self.assertEqual(len(run("--source-id", "run-1")), 3)
        self.assertEqual(len(run("--source-id", "nope")), 0)
        self.assertEqual(len(run("--class", "DDoS")), 2)
        self.assertEqual(len(run("--class", "Bot")), 2)
        self.assertEqual(len(run("--severity", "medium")), 4)
        self.assertEqual(len(run("--source-id", "run-1", "--class", "DDoS")), 1)
        self.assertEqual(len(run("--after", "1970-01-01T00:00:00Z")), 4)
        self.assertEqual(len(run("--after", "2099-01-01T00:00:00Z")), 0)
        self.assertEqual(len(run("--before", "1970-01-01T00:00:00Z")), 0)
        self.assertEqual(
            len(run("--after", "1970-01-01T00:00:00Z",
                    "--before", "2099-01-01T00:00:00Z")), 4
        )

    def test_list_pagination_disjoint_stable_pages(self):
        def run(*extra):
            code, out, err = self.run_cli(["list", "--db", str(self.db_path), *extra])
            self.assertEqual(code, 0, msg=err)
            return [ln for ln in out.splitlines() if ln.strip()]

        page1 = run("--limit", "2", "--offset", "0")
        page2 = run("--limit", "2", "--offset", "2")
        self.assertEqual(len(page1), 2)
        self.assertEqual(len(page2), 2)
        self.assertTrue(set(page1).isdisjoint(page2))
        self.assertEqual(len(run("--limit", "2", "--offset", "4")), 0)

    def test_list_invalid_pagination_fails_before_opening_store(self):
        self.store_factory.calls = 0
        for extra in (("--limit", "0"), ("--limit", "1001"),
                      ("--offset", "-1"), ("--offset", "1000001")):
            with self.subTest(extra=extra):
                code, out, err = self.run_cli(
                    ["list", "--db", str(self.db_path), *extra]
                )
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
        self.assertEqual(self.store_factory.calls, 0)

    def test_list_reversed_time_range_rejected(self):
        code, out, err = self.run_cli(
            ["list", "--db", str(self.db_path),
             "--after", "2099-01-01T00:00:00Z", "--before", "1970-01-01T00:00:00Z"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")

    def test_count_filters(self):
        def count(*extra):
            code, out, err = self.run_cli(["count", "--db", str(self.db_path), *extra])
            self.assertEqual(code, 0, msg=err)
            return out.strip()

        self.assertEqual(count(), "4")
        self.assertEqual(count("--class", "DDoS"), "2")
        self.assertEqual(count("--source-id", "run-1"), "3")
        self.assertEqual(count("--source-id", "nope"), "0")
        self.assertEqual(count("--severity", "medium"), "4")

    def test_get_success_projection_and_privacy(self):
        store = self.open_db()
        alert = store.list_alerts(AlertQuery(limit=1))[0]
        before = self.detector_loader.calls
        code, out, err = self.run_cli(
            ["get", "--db", str(self.db_path), "--alert-id", alert.alert_id]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn(alert.alert_id, out)
        self.assertIn(f"class={alert.predicted_class_name}", out)
        self.assertNotIn("payload", out.lower())
        self.assertNotIn("top_predictions", out)
        self.assertNotIn("[0.1", out)
        # Management commands never invoke model loaders.
        self.assertEqual(self.detector_loader.calls, before)

    def test_get_malformed_vs_not_found(self):
        code, out, err = self.run_cli(
            ["get", "--db", str(self.db_path), "--alert-id", "not-a-uuid"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("error:", err)
        self.assertNotIn("not found", err)

        missing_id = uuid.uuid4().hex
        code, out, err = self.run_cli(
            ["get", "--db", str(self.db_path), "--alert-id", missing_id]
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("not found", err)
        self.assertIn(missing_id, err)

    def test_sql_injection_shaped_filters_are_parameterized(self):
        evil = "Bot' OR '1'='1"
        code, out, err = self.run_cli(
            ["list", "--db", str(self.db_path), "--class", evil]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual([ln for ln in out.splitlines() if ln.strip()], [])
        code, out, err = self.run_cli(
            ["count", "--db", str(self.db_path), "--source-id", evil]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(out.strip(), "0")
        self.assertEqual(self.open_db().count_alerts(), 4)

    def test_incompatible_db_list_refused_bytes_unchanged(self):
        store = self.open_db()
        store.close()
        self.tamper_user_version(self.db_path)
        before = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        code, out, err = self.run_cli(["list", "--db", str(self.db_path)])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertEqual(before, hashlib.sha256(self.db_path.read_bytes()).hexdigest())


class MissingDatabaseTests(CliBase):
    def test_management_never_creates_missing_database(self):
        missing = self.tmp / "missing.db"
        for argv in (
            ["list", "--db", str(missing)],
            ["count", "--db", str(missing)],
            ["get", "--db", str(missing), "--alert-id", uuid.uuid4().hex],
        ):
            with self.subTest(argv=argv[0]):
                code, out, err = self.run_cli(argv)
                self.assertEqual(code, 1)
                self.assertIn("not found", err)
                self.assertFalse(missing.exists())
        self.assertEqual(self.store_factory.calls, 0)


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
        return proc

    def test_management_path_does_not_load_lightgbm_or_inference_runtime(self):
        proc = self._run_fresh(
            "import sys\n"
            "from src.alerts.cli import main\n"
            "code = main(['count', '--db', 'definitely-missing-alerts.db'])\n"
            "assert code == 1, code\n"
            "assert 'lightgbm' not in sys.modules, 'lightgbm loaded'\n"
            "assert 'src.inference.model' not in sys.modules\n"
            "assert 'src.inference.preprocessing' not in sys.modules\n"
            "assert 'src.inference.csv_streaming' not in sys.modules\n"
            "assert 'src.alerts.streaming' not in sys.modules\n"
            "print('ok')\n"
        )
        self.assertIn("ok", proc.stdout)

    def test_help_subprocess_exit0(self):
        project_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "src.alerts.cli", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("deep-shield-alerts", proc.stdout)
        for word in ("ingest", "init", "list", "get", "count"):
            self.assertIn(word, proc.stdout)

    def test_ingest_help_subprocess_exit0(self):
        project_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "src.alerts.cli", "ingest", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--source-id", proc.stdout)
        self.assertIn("--chunk-size", proc.stdout)


if __name__ == "__main__":
    unittest.main()
