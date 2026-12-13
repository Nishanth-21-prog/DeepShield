"""Synthetic V2.3 tests: session counters, intelligence views, staged boot.

Fake predictors / temporary synthetic files / in-memory summaries only.
The real checkpoint, validation CSV, and test CSV are never loaded or
accessed, and no real inference is performed.
Run: .venv/bin/python -m unittest tests.test_visualizer_v23_synthetic -v
"""

import asyncio
import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.visualizer import intelligence as intel
from src.visualizer.integrity import FrozenModelIntegrity, verify_frozen_model
from src.visualizer.screens.boot import BootScreen
from src.visualizer.screens.dashboard import DashboardScreen
from src.visualizer.screens.intelligence import ConfusionMatrixScreen
from src.visualizer.validation_engine import ValidationEngine

NAMES15 = list(intel.CLASS_ORDER_V23)  # spec ordering (synthetic display)
MAPPING15 = {n: i for i, n in enumerate(NAMES15)}


class FakePredictor15:
    """Predicted class encoded in X[:, 0]; optional per-chunk delay."""

    def __init__(self, num_classes=15, delay=0.0):
        self._k = num_classes
        self._delay = delay

    def predict_proba(self, X):
        if self._delay:
            import time as _time

            _time.sleep(self._delay)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._k - 1)
        rest = 0.28 / (self._k - 1) if self._k > 1 else 0.0
        proba = np.full((len(X), self._k), rest, dtype=float)
        proba[np.arange(len(X)), intended] = 0.72
        return proba


def make_engine(pairs, chunk=3, expected=None, predictor=None, factory=None):
    integrity = SimpleNamespace(
        features=("f0", "f1", "f2"),
        class_names=tuple(NAMES15),
        label_mapping=dict(MAPPING15),
    )
    if factory is None:
        def factory():
            for start in range(0, len(pairs), chunk):
                batch = pairs[start:start + chunk]
                X = np.array([[p, 0, 0] for _, p in batch], dtype=np.float32)
                y = np.array([t for t, _ in batch], dtype=np.int64)
                yield X, y
    return ValidationEngine(
        predictor or FakePredictor15(), integrity, chunk_size=chunk,
        expected_rows=len(pairs) if expected is None else expected,
        chunk_factory=factory,
    )


def manual_cm(pairs, k=15):
    cm = np.zeros((k, k), dtype=int)
    for t, p in pairs:
        cm[t, p] += 1
    return cm


# Pairs exercising: BENIGN errors, attack->BENIGN, attack->other,
# zero-support class 5 (predicted once) and fully-unused class 6.
PAIRS15 = [
    (0, 0), (0, 0), (0, 0), (0, 1),
    (1, 1), (1, 0),
    (2, 2), (2, 3),
    (3, 3), (3, 5),
    (9, 1),
    (14, 14),
]


class SessionCounterEngineTests(unittest.TestCase):
    def test_snapshot_zero_before_first_run(self):
        engine = make_engine(PAIRS15)
        snap = engine.progress_snapshot()
        self.assertEqual((snap.rows_processed, snap.predictions_completed), (0, 0))
        self.assertEqual(engine.current_counters(), {"rows": 0, "predictions": 0})

    def test_progress_predictions_track_rows_each_chunk(self):
        events = []
        summary = make_engine(PAIRS15, chunk=4).run(on_progress=events.append)
        for event in events:
            self.assertEqual(event.predictions_completed, event.rows_processed)
        self.assertEqual(events[-1].rows_processed, len(PAIRS15))
        self.assertEqual(events[-1].predictions_completed, len(PAIRS15))
        self.assertEqual(summary.predictions_completed, len(PAIRS15))
        self.assertEqual(summary.total_rows, len(PAIRS15))

    def test_cancellation_preserves_partial_counters(self):
        engine = make_engine(PAIRS15, chunk=3)

        def cancel_first(progress):
            if progress.chunks_processed == 1:
                engine.request_cancel()

        summary = engine.run(on_progress=cancel_first)
        self.assertEqual(summary.status, "cancelled")
        self.assertEqual(summary.total_rows, 3)
        self.assertEqual(summary.predictions_completed, 3)
        snap = engine.progress_snapshot()
        self.assertEqual(
            (snap.rows_processed, snap.predictions_completed), (3, 3))

    def test_error_preserves_partial_counters(self):
        def flaky():
            yield (np.zeros((2, 3), dtype=np.float32), np.array([0, 1]))
            raise RuntimeError("synthetic stream failure")

        engine = make_engine([], chunk=2, expected=10, factory=flaky)
        with self.assertRaises(RuntimeError):
            engine.run()
        self.assertEqual(engine.last_summary.status, "error")
        self.assertEqual(engine.last_summary.total_rows, 2)
        self.assertEqual(engine.last_summary.predictions_completed, 2)
        self.assertEqual(
            engine.current_counters(), {"rows": 2, "predictions": 2})

    def test_rerun_resets_accumulators(self):
        engine = make_engine(PAIRS15, chunk=5)
        first = engine.run()
        second = engine.run()
        self.assertEqual(first.total_rows, len(PAIRS15))
        self.assertEqual(second.total_rows, len(PAIRS15))  # not doubled


class ClassMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = make_engine(PAIRS15, chunk=4).run()

    def test_all_15_classes_in_exact_order(self):
        rows = intel.class_metric_rows(self.summary, NAMES15)
        self.assertEqual([r.name for r in rows], NAMES15)
        self.assertEqual([r.index for r in rows], list(range(15)))
        self.assertEqual(len(rows), 15)

    def test_support_tp_and_metrics_match_manual_cm(self):
        cm = manual_cm(PAIRS15)
        rows = intel.class_metric_rows(self.summary, NAMES15)
        for i, row in enumerate(rows):
            self.assertEqual(row.support, int(cm[i].sum()), row.name)
            self.assertEqual(row.true_positives, int(cm[i, i]), row.name)
            tp = float(cm[i, i])
            prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
            rec = tp / cm[i].sum() if cm[i].sum() else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            self.assertAlmostEqual(row.precision, prec, places=9, msg=row.name)
            self.assertAlmostEqual(row.recall, rec, places=9, msg=row.name)
            self.assertAlmostEqual(row.f1_score, f1, places=9, msg=row.name)

    def test_zero_support_and_zero_prediction_classes_safe(self):
        rows = intel.class_metric_rows(self.summary, NAMES15)
        # Class 5: never actual, predicted once.
        self.assertEqual(rows[5].support, 0)
        self.assertEqual(rows[5].precision, 0.0)
        self.assertEqual(rows[5].recall, 0.0)
        # Class 6: never actual and never predicted.
        self.assertEqual(rows[6].support, 0)
        self.assertEqual(rows[6].true_positives, 0)
        self.assertEqual(rows[6].f1_score, 0.0)

    def test_benign_separated_and_formatter_flags_weak(self):
        rows = intel.class_metric_rows(self.summary, NAMES15)
        self.assertEqual([r.is_benign for r in rows].index(True), 0)
        self.assertTrue(rows[0].is_benign)
        self.assertFalse(any(r.is_benign for r in rows[1:]))
        text = "\n".join(line for line, _ in intel.format_class_metrics(rows))
        self.assertIn("[BENIGN]", text)
        # Infiltration (9,1): recall 0% with support 1 -> weakest attack.
        self.assertIn("Weakest attack class by recall: Infiltration", text)


class ConfusionMatrixViewTests(unittest.TestCase):
    def test_orientation_and_ordering(self):
        summary = make_engine(PAIRS15, chunk=12).run()
        matrix, names = intel.confusion_matrix(summary, NAMES15)
        self.assertEqual(names, NAMES15)
        self.assertEqual(matrix, manual_cm(PAIRS15).tolist())
        # Row = actual, column = predicted: (9,1) lands at [9][1].
        self.assertEqual(matrix[9][1], 1)
        self.assertEqual(matrix[1][9], 0)

    def test_diagonal_and_off_diagonal(self):
        summary = make_engine(PAIRS15, chunk=12).run()
        matrix, _ = intel.confusion_matrix(summary, NAMES15)
        self.assertEqual(matrix[0][0], 3)  # correct BENIGN
        self.assertEqual(matrix[0][1], 1)  # BENIGN -> Bot false alarm
        self.assertEqual(matrix[1][0], 1)  # Bot -> BENIGN miss

    def test_selected_row_detail_and_screen_cycling(self):
        summary = make_engine(PAIRS15, chunk=12).run()
        screen = ConfusionMatrixScreen(summary, tuple(NAMES15))
        self.assertIn("[0] BENIGN", screen.body_text())
        self.assertIn("-> [1] Bot: 1", screen.body_text())
        screen.action_next_class()
        self.assertEqual(screen.selected_index, 1)
        self.assertIn("Selected actual class: [1] Bot", screen.body_text())
        self.assertIn("[correct]", screen.body_text())
        screen.action_previous_class()
        screen.action_previous_class()  # wraps to last class
        self.assertEqual(screen.selected_index, 14)
        self.assertIn("[14] Web Attack - XSS", screen.body_text())


class AttackMissTests(unittest.TestCase):
    PAIRS = [(0, 0), (0, 3), (1, 0), (1, 2), (1, 1), (2, 2), (2, 0)]

    def test_missed_vs_other_attack_distinguished(self):
        summary = make_engine(self.PAIRS, chunk=7).run()
        a = intel.attack_miss_analysis(summary, NAMES15)
        self.assertEqual(a.total_attacks, 5)
        self.assertEqual(a.attacks_as_benign, 2)  # (1,0), (2,0)
        self.assertEqual(a.attacks_as_other_attack, 1)  # (1,2) only
        self.assertEqual(a.correct_class_attacks, 2)  # (1,1), (2,2)
        self.assertEqual(a.correctly_detected_attacks, 3)
        self.assertAlmostEqual(a.attack_detection_rate, 3 / 5)
        # Engine headline values agree (single computation source).
        self.assertEqual(summary.attacks_misclassified_as_benign, 2)
        self.assertAlmostEqual(summary.attack_detection_rate, 3 / 5)

    def test_per_class_rows(self):
        summary = make_engine(self.PAIRS, chunk=7).run()
        a = intel.attack_miss_analysis(summary, NAMES15)
        bot = a.rows[0]
        self.assertEqual(bot.name, "Bot")
        self.assertEqual((bot.support, bot.correct), (3, 1))
        self.assertEqual(bot.missed_as_benign, 1)
        self.assertEqual(bot.misclassified_as_other_attack, 1)
        self.assertEqual(bot.detected_any_attack, 2)
        self.assertAlmostEqual(bot.detection_recall, 2 / 3)
        self.assertAlmostEqual(bot.recall, 1 / 3)
        text = "\n".join(
            line for line, _ in intel.format_attack_miss(a))
        self.assertIn("Missed — classified as BENIGN:  2", text)
        self.assertIn("60.00%", text)

    def test_zero_attack_edge(self):
        summary = make_engine([(0, 0), (0, 0)], chunk=2).run()
        a = intel.attack_miss_analysis(summary, NAMES15)
        self.assertEqual(a.total_attacks, 0)
        self.assertEqual(a.attack_detection_rate, 0.0)
        self.assertTrue(all(r.support == 0 for r in a.rows))
        self.assertTrue(all(r.detection_recall == 0.0 for r in a.rows))


class BenignFalseAlarmTests(unittest.TestCase):
    PAIRS = [(0, 0), (0, 0), (0, 1), (0, 1), (0, 2), (1, 1)]

    def test_false_alarm_totals_and_grouping(self):
        summary = make_engine(self.PAIRS, chunk=6).run()
        b = intel.benign_false_alarm_analysis(summary, NAMES15)
        self.assertEqual(b.total_benign, 5)
        self.assertEqual(b.correctly_classified_benign, 2)
        self.assertEqual(b.false_alarms, 3)
        self.assertAlmostEqual(b.false_positive_rate, 3 / 5)
        by_name = {name: count for _, name, count in b.by_predicted_class}
        self.assertEqual(by_name["Bot"], 2)
        self.assertEqual(by_name["DDoS"], 1)
        self.assertEqual(by_name["DoS Hulk"], 0)
        self.assertAlmostEqual(summary.benign_false_positive_rate, 3 / 5)
        text = "\n".join(
            line for line, _ in intel.format_benign_false_alarms(b))
        self.assertIn("60.00%", text)
        self.assertLess(text.index("Bot"), text.index("DDoS"))  # count desc

    def test_zero_benign_edge(self):
        summary = make_engine([(1, 1), (2, 2)], chunk=2).run()
        b = intel.benign_false_alarm_analysis(summary, NAMES15)
        self.assertEqual(b.total_benign, 0)
        self.assertEqual(b.false_alarms, 0)
        self.assertEqual(b.false_positive_rate, 0.0)


class _FakeBooster:
    def num_trees(self):
        return 10

    def num_feature(self):
        return 3

    def num_class(self):
        return 3

    def predict(self, X, num_iteration=None):  # pragma: no cover - unused
        return np.zeros((len(X), 3))


def _staged_verify_setup(tmp: Path):
    checkpoint = tmp / "best_model.txt"
    checkpoint.write_bytes(b"synthetic checkpoint bytes")
    sha = hashlib.sha256(b"synthetic checkpoint bytes").hexdigest()
    config = tmp / "training_config.json"
    config.write_text(json.dumps({
        "experiment_name": "synthetic_exp",
        "use_class_weights": False, "num_class": 3,
    }))
    config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    val_metrics = tmp / "best_validation_metrics.json"
    val_metrics.write_text(json.dumps({
        "experiment": "synthetic_exp", "best_round": 7,
        "test_data_used": False,
    }))
    metadata = tmp / "preprocessing_metadata.json"
    metadata.write_text(json.dumps({
        "verified": True,
        "features": ["f0", "f1", "f2"],
        "label_mapping": {"BENIGN": 0, "Bot": 1, "DDoS": 2},
        "inverse_label_mapping": {"0": "BENIGN", "1": "Bot", "2": "DDoS"},
        "expected_rows": {"train": 10, "val": 11, "test": 11},
    }))
    calls = []

    def loader(path):
        calls.append(Path(path))
        return _FakeBooster()

    kwargs = dict(
        checkpoint_path=checkpoint, config_path=config,
        validation_metrics_path=val_metrics, metadata_path=metadata,
        expected_checkpoint_sha256=sha, expected_config_sha256=config_sha,
        expected_experiment="synthetic_exp", expected_best_iteration=7,
        expected_tree_count=10, expected_feature_count=3,
        expected_class_count=3, expected_metadata_test_rows=11,
        booster_loader=loader,
    )
    return kwargs, calls


class StartupStageTests(unittest.TestCase):
    def test_stage_order_and_durations_on_success(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = _staged_verify_setup(Path(td))
            events = []
            booster, integrity = verify_frozen_model(
                on_stage=lambda s, e, t: events.append((s, e, t)), **kwargs)
            self.assertEqual(len(calls), 1)  # single load, no double hash path
            kinds = [(s.replace("VERIFYING ", "").replace("LOADING ", ""),
                      e) for s, e, _ in events]
            self.assertIn(("MODEL CONFIGURATION", "started"), kinds)
            self.assertIn(("MODEL CONFIGURATION", "completed"), kinds)
            self.assertIn(("PREPROCESSING METADATA", "completed"), kinds)
            self.assertIn(("CHECKPOINT INTEGRITY", "completed"), kinds)
            self.assertIn(("LIGHTGBM MODEL", "completed"), kinds)
            # Checkpoint integrity completes before model loading starts.
            seq = [(s, e) for s, e, _ in events]
            self.assertLess(
                seq.index(("VERIFYING CHECKPOINT INTEGRITY", "completed")),
                seq.index(("LOADING LIGHTGBM MODEL", "started")))
            for _, event, elapsed in events:
                if event == "completed":
                    self.assertIsInstance(elapsed, float)
                    self.assertGreaterEqual(elapsed, 0.0)

    def test_config_failure_fails_closed_with_failed_stage(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = _staged_verify_setup(Path(td))
            kwargs["expected_config_sha256"] = "0" * 64
            events = []
            with self.assertRaises(ValueError):
                verify_frozen_model(
                    on_stage=lambda s, e, t: events.append((s, e)),
                    **kwargs)
            self.assertEqual(calls, [])  # loader never invoked
            self.assertIn(
                ("VERIFYING MODEL CONFIGURATION", "failed"), events)
            self.assertNotIn(
                ("VERIFYING CHECKPOINT INTEGRITY", "completed"), events)

    def test_checkpoint_failure_never_loads_model(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = _staged_verify_setup(Path(td))
            kwargs["expected_checkpoint_sha256"] = "0" * 64
            events = []
            with self.assertRaises(ValueError):
                verify_frozen_model(
                    on_stage=lambda s, e, t: events.append((s, e)),
                    **kwargs)
            self.assertEqual(calls, [])
            self.assertIn(
                ("VERIFYING CHECKPOINT INTEGRITY", "failed"), events)
            self.assertNotIn(("LOADING LIGHTGBM MODEL", "started"), events)

    def test_model_loading_failure_emits_failed_stage(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, _ = _staged_verify_setup(Path(td))

            def bad_loader(path):
                raise RuntimeError("synthetic load failure")

            kwargs["booster_loader"] = bad_loader
            events = []
            with self.assertRaises(RuntimeError):
                verify_frozen_model(
                    on_stage=lambda s, e, t: events.append((s, e)),
                    **kwargs)
            self.assertIn(("LOADING LIGHTGBM MODEL", "failed"), events)

    def test_predictor_init_stage_spans_verification(self):
        from src.visualizer.inference import FrozenModelPredictor

        with tempfile.TemporaryDirectory() as td:
            kwargs, _ = _staged_verify_setup(Path(td))
            events = []
            predictor, integrity = FrozenModelPredictor.from_frozen_model(
                on_stage=lambda s, e, t: events.append((s, e)), **kwargs)
            self.assertEqual(
                events[0], ("INITIALIZING INFERENCE ENGINE", "started"))
            self.assertEqual(
                events[-1], ("INITIALIZING INFERENCE ENGINE", "completed"))
            self.assertIsNotNone(predictor)

    def test_boot_screen_stage_line_updates_in_place(self):
        screen = BootScreen()
        screen.show_stage("VERIFYING MODEL CONFIGURATION", "started")
        screen.show_stage("VERIFYING MODEL CONFIGURATION", "completed", 0.01)
        matches = [t for t, _ in screen._lines
                   if "VERIFYING MODEL CONFIGURATION" in t]
        self.assertEqual(len(matches), 1)  # updated, not duplicated
        self.assertIn("[OK]", matches[0])
        self.assertIn("(0.01s)", matches[0])
        screen.show_stage("LOADING LIGHTGBM MODEL", "started")
        screen.mark_failed(RuntimeError("synthetic"))
        matches = [t for t, _ in screen._lines
                   if "LOADING LIGHTGBM MODEL" in t]
        self.assertIn("[FAIL]", matches[0])


def _fake_integrity15():
    return FrozenModelIntegrity(
        experiment="synthetic_exp", checkpoint_path="/tmp/best_model.txt",
        checkpoint_sha256="a" * 64, config_path="/tmp/training_config.json",
        config_sha256="b" * 64, best_iteration=7, tree_count=10,
        num_feature=3, num_class=15, features=("f0", "f1", "f2"),
        class_names=tuple(NAMES15), label_mapping=dict(MAPPING15),
    )


class AppPilotV23Tests(unittest.IsolatedAsyncioTestCase):
    def _make_app(self, pairs, chunk=2, delay=0.0, chunk_fn=None):
        from src.visualizer.app import DeepShieldApp

        def engine_factory(predictor, integ):
            def factory():
                if chunk_fn is not None:
                    yield from chunk_fn()
                    return
                for start in range(0, len(pairs), chunk):
                    batch = pairs[start:start + chunk]
                    X = np.array([[p, 0, 0] for _, p in batch],
                                 dtype=np.float32)
                    y = np.array([t for t, _ in batch], dtype=np.int64)
                    yield X, y

            return ValidationEngine(
                predictor, integ, chunk_size=chunk,
                expected_rows=len(pairs), chunk_factory=factory,
            )

        return DeepShieldApp(
            predictor_factory=lambda on_stage=None: (
                FakePredictor15(delay=delay), _fake_integrity15()),
            validation_engine_factory=engine_factory,
        )

    async def _to_dashboard(self, app, pilot):
        for _ in range(80):
            await pilot.pause()
            await asyncio.sleep(0.05)
            if isinstance(app.screen, DashboardScreen):
                return
        self.fail("dashboard not reached")

    def _engine_text(self, app):
        return str(app.screen.query_one("#dash-engine").render())

    def _status_text(self, app):
        try:
            return str(app.screen.query_one("#validation-status").render())
        except Exception:
            return ""

    async def _wait_status(self, app, pilot, needle):
        for _ in range(100):
            await pilot.pause()
            await asyncio.sleep(0.05)
            if needle in self._status_text(app):
                return True
        return False

    async def test_completion_counters_reach_dashboard_panel(self):
        # Regression: engine completed while the panel stayed at zero.
        pairs = [(0, 0), (0, 1), (1, 1), (1, 0), (2, 2)]
        app = self._make_app(pairs)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            self.assertIn("ROWS PROCESSED (THIS SESSION): 0",
                          self._engine_text(app))
            await pilot.press("v")
            self.assertTrue(await self._wait_status(app, pilot, "COMPLETED"))
            self.assertEqual(app.session_counters, {"rows": 5, "predictions": 5})
            text = self._engine_text(app)
            self.assertIn("ROWS PROCESSED (THIS SESSION): 5", text)
            self.assertIn("PREDICTIONS COMPLETED (THIS SESSION): 5", text)

    async def test_counters_update_while_running(self):
        pairs = [(0, 0)] * 30
        app = self._make_app(pairs, chunk=1, delay=0.1)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            saw_panel_update = False
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.03)
                rows = app.session_counters["rows"]
                if rows > 0 and "RUNNING" in self._status_text(app):
                    self.assertIn(
                        f"ROWS PROCESSED (THIS SESSION): {rows}",
                        self._engine_text(app))
                    saw_panel_update = True
                    break
            self.assertTrue(saw_panel_update)
            await pilot.press("c")
            self.assertTrue(await self._wait_status(app, pilot, "CANCELLED"))

    async def test_cancellation_preserves_partial_panel_counters(self):
        pairs = [(0, 0)] * 40
        app = self._make_app(pairs, chunk=1, delay=0.12)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if app.session_counters["rows"] > 0:
                    break
            await pilot.press("c")
            self.assertTrue(await self._wait_status(app, pilot, "CANCELLED"))
            rows = app.session_counters["rows"]
            self.assertGreater(rows, 0)
            self.assertLess(rows, 40)
            self.assertEqual(app.session_counters["predictions"], rows)
            text = self._engine_text(app)
            self.assertIn(f"ROWS PROCESSED (THIS SESSION): {rows}", text)
            self.assertNotIn("COMPLETED", self._status_text(app))

    async def test_error_preserves_partial_panel_counters(self):
        def flaky():
            yield (np.zeros((2, 3), dtype=np.float32), np.array([0, 1]))
            raise RuntimeError("synthetic stream failure")

        app = self._make_app([(0, 0), (1, 1)], chunk=2, chunk_fn=flaky)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            self.assertTrue(await self._wait_status(app, pilot, "FAILED"))
            self.assertEqual(app.session_counters, {"rows": 2, "predictions": 2})
            self.assertIn("ROWS PROCESSED (THIS SESSION): 2",
                          self._engine_text(app))

    async def test_new_run_resets_counters_and_summary(self):
        pairs = [(0, 0)] * 6
        app = self._make_app(pairs, chunk=2, delay=0.08)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            self.assertTrue(await self._wait_status(app, pilot, "COMPLETED"))
            self.assertEqual(app.session_counters["rows"], 6)
            self.assertIsNotNone(app.last_validation_summary)
            # Synchronous reset: counters are zero before any new progress.
            app.action_start_validation()
            self.assertEqual(app.session_counters, {"rows": 0, "predictions": 0})
            self.assertIsNone(app.last_validation_summary)
            self.assertIn("ROWS PROCESSED (THIS SESSION): 0",
                          self._engine_text(app))
            self.assertTrue(await self._wait_status(app, pilot, "COMPLETED"))
            self.assertEqual(app.session_counters["rows"], 6)

    async def test_intelligence_navigation_small_terminal(self):
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (14, 14)]
        app = self._make_app(pairs)
        async with app.run_test(size=(48, 14)) as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            self.assertTrue(await self._wait_status(app, pilot, "COMPLETED"))

            await pilot.press("m")
            await pilot.pause()
            self.assertIn("CLASS-WISE DETECTION METRICS",
                          app.screen.body_text())
            self.assertIn("BENIGN", app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

            await pilot.press("x")
            await pilot.pause()
            self.assertIn("[0] BENIGN", app.screen.body_text())
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(app.screen.selected_index, 1)
            self.assertIn("Selected actual class: [1] Bot",
                          app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

            await pilot.press("a")
            await pilot.pause()
            self.assertIn("Attack detection rate", app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()

            await pilot.press("b")
            await pilot.pause()
            self.assertIn("false-positive rate", app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_intelligence_views_without_results(self):
        app = self._make_app([(0, 0)])
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("m")
            await pilot.pause()
            self.assertIn("NO VALIDATION RESULTS YET",
                          app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_help_documents_new_keys_and_any_key_closes(self):
        from src.visualizer.app import DeepShieldApp  # noqa: F401 (import sanity)

        app = self._make_app([(0, 0)])
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("?")
            await pilot.pause()
            from textual.widgets import Static as _Static

            help_text = "\n".join(
                str(w.render()) for w in app.screen.query(_Static))
            self.assertIn("Class-wise detection metrics", help_text)
            self.assertIn("Confusion matrix", help_text)
            self.assertIn("Attack-miss analysis", help_text)
            self.assertIn("BENIGN false-alarm", help_text)
            # 'x' closes help only; it must not also open the matrix view.
            await pilot.press("x")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_boot_failure_never_enters_dashboard_or_validation(self):
        from src.visualizer.app import DeepShieldApp

        def bad_factory(on_stage=None):
            raise RuntimeError("synthetic verification failure")

        app = DeepShieldApp(predictor_factory=bad_factory)
        async with app.run_test() as pilot:
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if any("FAIL" in t for t, _ in app._boot_screen._lines):
                    break
            self.assertIsInstance(app.screen, BootScreen)
            self.assertIsNone(app.predictor)
            await pilot.press("v")
            await pilot.pause()
            self.assertIsInstance(app.screen, BootScreen)
            self.assertIsNone(app.validation_engine)

    async def test_boot_stage_visible_and_not_ready_while_blocked(self):
        from src.visualizer.app import DeepShieldApp

        entered = threading.Event()
        release = threading.Event()

        def slow_factory(on_stage=None):
            if on_stage is not None:
                on_stage("INITIALIZING INFERENCE ENGINE", "started", None)
            entered.set()
            release.wait(timeout=10)
            if on_stage is not None:
                on_stage("INITIALIZING INFERENCE ENGINE", "completed", 0.01)
            return object(), _fake_integrity15()

        app = DeepShieldApp(predictor_factory=slow_factory)
        async with app.run_test() as pilot:
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if entered.is_set():
                    break
            await pilot.pause()
            # Still on boot, predictor unset, stage shown in-progress.
            self.assertIsInstance(app.screen, BootScreen)
            self.assertIsNone(app.predictor)
            self.assertTrue(any(
                "[..]" in t and "INITIALIZING INFERENCE ENGINE" in t
                for t, _ in app._boot_screen._lines))
            release.set()
            await self._to_dashboard(app, pilot)
            self.assertIsNotNone(app.predictor)
            self.assertTrue(any(
                "[OK]" in t and "MODEL VERIFIED" in t
                for t, _ in app._boot_screen._lines))


if __name__ == "__main__":
    unittest.main()
