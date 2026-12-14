"""Synthetic Textual Pilot tests for the V2.1 visualizer shell.

Fake predictor factory only — the real checkpoint, validation CSV, and
test CSV are never loaded or accessed.
Run: .venv/bin/python -m unittest tests.test_visualizer_ui_synthetic -v
"""

import asyncio
import unittest
from unittest.mock import patch

from src.visualizer.app import DeepShieldApp
from src.visualizer.integrity import FrozenModelIntegrity
from src.visualizer.screens.boot import BootScreen
from src.visualizer.screens.dashboard import DashboardScreen


def _fake_integrity():
    return FrozenModelIntegrity(
        experiment="synthetic_exp",
        checkpoint_path="/tmp/best_model.txt",
        checkpoint_sha256="a" * 64,
        config_path="/tmp/training_config.json",
        config_sha256="b" * 64,
        best_iteration=7,
        tree_count=10,
        num_feature=3,
        num_class=3,
        features=("f0", "f1", "f2"),
        class_names=("BENIGN", "Bot", "DDoS"),
        label_mapping={"BENIGN": 0, "Bot": 1, "DDoS": 2},
    )


class BootLineStorageTests(unittest.TestCase):
    def test_append_line_preserves_bracketed_entries(self):
        screen = BootScreen()
        screen.append_line("[OK] first entry", style="ok")
        screen.append_line("[FAIL] second entry", style="alert")
        self.assertEqual(screen._lines[0], ("[OK] first entry", "#C5D2C7"))
        self.assertEqual(screen._lines[1][0], "[FAIL] second entry")


class AppPilotTests(unittest.IsolatedAsyncioTestCase):
    async def _run_until_dashboard(self, app):
        async with app.run_test() as pilot:
            for _ in range(50):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if isinstance(app.screen, DashboardScreen):
                    break
            return pilot

    async def test_boot_with_fake_engine_reaches_dashboard_single_load(self):
        calls = []

        def factory():
            calls.append(1)
            return object(), _fake_integrity()

        app = DeepShieldApp(predictor_factory=factory)
        async with app.run_test() as pilot:
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if isinstance(app.screen, DashboardScreen):
                    break
            self.assertIsInstance(app.screen, DashboardScreen)
            self.assertEqual(len(calls), 1)  # checkpoint loaded at most once
            self.assertIsNotNone(app.predictor)
            text = str(app.screen.query_one("#dash-engine").render())
            self.assertIn("VERIFIED", text)
            self.assertIn("ROWS PROCESSED (THIS SESSION): 0", text)

    async def test_help_binding_opens_and_closes(self):
        def factory():
            return object(), _fake_integrity()

        app = DeepShieldApp(predictor_factory=factory)
        async with app.run_test() as pilot:
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if isinstance(app.screen, DashboardScreen):
                    break
            await pilot.press("?")
            await pilot.pause()
            self.assertEqual(type(app.screen).__name__, "_HelpScreen")
            await pilot.press("x")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_resolve_failure_fails_closed_on_boot(self):
        def factory():
            return object(), _fake_integrity()

        app = DeepShieldApp(predictor_factory=factory)
        with patch(
            "src.visualizer.data_loader.resolve_validation_path",
            side_effect=FileNotFoundError("synthetic missing val.csv"),
        ):
            async with app.run_test() as pilot:
                for _ in range(40):
                    await pilot.pause()
                    await asyncio.sleep(0.05)
                    if app._boot_screen._lines and any(
                        "FAIL" in t for t, _ in app._boot_screen._lines
                    ):
                        break
                await pilot.pause()
                self.assertIsInstance(app.screen, BootScreen)
                self.assertIsNone(app.predictor)


class ValidationFlowPilotTests(unittest.IsolatedAsyncioTestCase):
    """V2.2: press v -> streaming validation on the dashboard."""

    def _make_app(self, pairs, chunk=2, delay=0.0):
        import numpy as np

        from src.visualizer.validation_engine import ValidationEngine

        names = ["BENIGN", "Bot", "DDoS",
                 "Web Attack - Brute Force", "Web Attack - XSS"]
        integrity = FrozenModelIntegrity(
            experiment="synthetic_exp",
            checkpoint_path="/tmp/best_model.txt",
            checkpoint_sha256="a" * 64,
            config_path="/tmp/training_config.json",
            config_sha256="b" * 64,
            best_iteration=7,
            tree_count=10,
            num_feature=3,
            num_class=5,
            features=("f0", "f1", "f2"),
            class_names=tuple(names),
            label_mapping={n: i for i, n in enumerate(names)},
        )

        class _FakePredictor:
            def predict_proba(self, X):
                import time as _time

                if delay:
                    _time.sleep(delay)
                intended = np.clip(np.rint(X[:, 0]).astype(int), 0, 4)
                proba = np.full((len(X), 5), 0.05, dtype=float)
                proba[np.arange(len(X)), intended] = 0.8
                return proba

        def engine_factory(predictor, integ):
            def factory():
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

        def predictor_factory():
            return _FakePredictor(), integrity

        return DeepShieldApp(
            predictor_factory=predictor_factory,
            validation_engine_factory=engine_factory,
        )

    async def _to_dashboard(self, app, pilot):
        for _ in range(60):
            await pilot.pause()
            await asyncio.sleep(0.05)
            if isinstance(app.screen, DashboardScreen):
                return
        self.fail("dashboard not reached")

    def _status_text(self, app):
        try:
            widget = app.screen.query_one("#validation-status")
        except Exception:
            return ""
        return str(widget.render())

    async def test_press_v_completes_validation(self):
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)]
        app = self._make_app(pairs)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if "COMPLETED" in self._status_text(app):
                    break
            text = self._status_text(app)
            self.assertIn("COMPLETED", text)
            self.assertIn("Attacks -> BENIGN (missed): 1", text)
            self.assertEqual(app.session_counters["rows"], 5)
            self.assertFalse(app._validation_running)

    async def test_press_c_cancels_validation(self):
        pairs = [(0, 0)] * 40
        app = self._make_app(pairs, chunk=1, delay=0.15)
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if "RUNNING" in self._status_text(app):
                    break
            await pilot.press("c")
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if "CANCELLED" in self._status_text(app):
                    break
            self.assertIn("CANCELLED", self._status_text(app))
            self.assertFalse(app._validation_running)

    async def test_validation_error_shown_not_ready(self):
        app = self._make_app([(0, 0), (1, 1)])

        def bad_factory():
            raise RuntimeError("synthetic stream failure")

        from src.visualizer.validation_engine import ValidationEngine

        def engine_factory(predictor, integ):
            return ValidationEngine(
                predictor, integ, chunk_size=2, expected_rows=2,
                chunk_factory=bad_factory,
            )

        app._validation_engine_factory = engine_factory
        async with app.run_test() as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("v")
            for _ in range(60):
                await pilot.pause()
                await asyncio.sleep(0.05)
                if "FAILED" in self._status_text(app):
                    break
            text = self._status_text(app)
            self.assertIn("FAILED", text)
            self.assertIn("synthetic stream failure", text)
            self.assertNotIn("COMPLETED", text)
            self.assertFalse(app._validation_running)


if __name__ == "__main__":
    unittest.main()
