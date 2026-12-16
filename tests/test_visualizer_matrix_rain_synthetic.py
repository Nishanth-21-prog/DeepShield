"""Synthetic V2.4 tests: Matrix digital rain (state, widgets, lifecycle).

Fake predictors / in-memory state only. The real checkpoint, validation
CSV, and test CSV are never loaded or accessed, and no real inference
is performed.
Run: .venv/bin/python -m unittest tests.test_visualizer_matrix_rain_synthetic -v
"""

import asyncio
import re
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from rich.cells import cell_len
from rich.text import Text
from textual.widgets import Static

from src.visualizer.integrity import FrozenModelIntegrity
from src.visualizer import theme
from src.visualizer.matrix_rain import (
    GREEN_GRADIENT,
    RAIN_CHARSET,
    TEAL_GRADIENT,
    MatrixRain,
    RainState,
    _validate_fps,
    active_column_count,
    is_active_column,
)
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


def _rows_of(svg: str) -> list[str]:
    items = re.findall(
        r'<text[^>]*x="([\d.-]+)"[^>]*y="([\d.-]+)"[^>]*>([^<]*)</text>', svg)
    rows: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for x, y, t in items:
        rows[round(float(y))].append((float(x), t))
    return ["".join(t for _, t in sorted(rows[y])).rstrip() for y in sorted(rows)]


class RainStateUnitTests(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = RainState(80, 24, seed=42)
        b = RainState(80, 24, seed=42)
        for _ in range(50):
            a.tick()
            b.tick()
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.frame, 50)

    def test_different_seeds_diverge(self):
        a = RainState(80, 24, seed=42)
        b = RainState(80, 24, seed=43)
        for _ in range(20):
            a.tick()
            b.tick()
        self.assertNotEqual(a.snapshot()[3], b.snapshot()[3])

    def test_movement_advances_heads(self):
        state = RainState(40, 20, seed=1)
        # Only currently-falling columns advance on the next tick;
        # idle columns stay put until their respawn tick.
        before = {c.x: (c.head, c.speed)
                  for c in state.columns if c.idle == 0}
        self.assertTrue(before)
        state.tick()
        moved = 0
        for col in state.columns:
            if col.x not in before or col.idle != 0:
                continue
            old_head, speed = before[col.x]
            if col.speed == speed:
                self.assertAlmostEqual(col.head, old_head + speed)
                moved += 1
        self.assertGreater(moved, 0)

    def test_cells_always_in_bounds_and_styled_from_palette(self):
        state = RainState(60, 18, seed=9)
        allowed = set(GREEN_GRADIENT) | set(TEAL_GRADIENT)
        for _ in range(200):
            state.tick()
            for (x, y), (ch, style) in state.cells().items():
                self.assertTrue(0 <= x < 60, (x, y))
                self.assertTrue(0 <= y < 18, (x, y))
                self.assertEqual(cell_len(ch), 1)
                self.assertIn(
                    "#" + "".join(f"{v:02X}" for v in style.color.triplet),
                    allowed,
                )

    def test_trail_length_bounded_by_column(self):
        state = RainState(80, 24, seed=3)
        for _ in range(80):
            state.tick()
        cells = state.cells()
        per_x: dict[int, int] = defaultdict(int)
        for (x, _y) in cells:
            per_x[x] += 1
        max_len = {c.x: c.length for c in state.columns}
        for x, count in per_x.items():
            self.assertLessEqual(count, max_len[x])

    def test_charset_single_cell(self):
        for ch in RAIN_CHARSET:
            self.assertEqual(cell_len(ch), 1, repr(ch))
        self.assertNotIn(" ", RAIN_CHARSET)

    def test_row_segments_exact_width(self):
        for size in ((80, 24), (48, 14), (200, 60), (10, 3)):
            state = RainState(*size, seed=5)
            for _ in range(10):
                state.tick()
            for y in range(size[1]):
                strip = state.row_segments(y)
                self.assertEqual(strip.cell_length, size[0], (size, y))
            self.assertEqual(state.row_segments(-1).cell_length, size[0])
            self.assertEqual(state.row_segments(size[1] + 5).cell_length, size[0])

    def test_resize_grow_shrink_noop_and_zero(self):
        state = RainState(80, 24, seed=11)
        for _ in range(10):
            state.tick()
        snap = state.snapshot()
        state.resize(80, 24)
        self.assertEqual(state.snapshot(), snap)  # same-size no-op

        state.resize(40, 12)
        self.assertEqual((state.width, state.height), (40, 12))
        self.assertTrue(all(c.x < 40 for c in state.columns))
        self.assertEqual(len(state.columns), active_column_count(40))
        for (x, y) in state.cells():
            self.assertTrue(0 <= x < 40 and 0 <= y < 12)

        state.resize(120, 40)
        self.assertEqual(len(state.columns), active_column_count(120))
        self.assertEqual(len({c.x for c in state.columns}), len(state.columns))

        state.resize(0, 0)
        self.assertEqual(state.columns, [])
        self.assertEqual(state.cells(), {})
        state.tick()  # must not raise
        state.resize(80, 24)
        self.assertEqual(len(state.columns), active_column_count(80))

    def test_density_active_columns_65_percent(self):
        # V2.5.1: ~65% active columns, evenly distributed.
        self.assertEqual(len(RainState(80, 24, seed=0).columns), 52)
        self.assertEqual(len(RainState(48, 14, seed=0).columns), 32)
        self.assertEqual(len(RainState(200, 60, seed=0).columns), 130)
        self.assertEqual(len(RainState(3, 10, seed=0).columns), 2)
        self.assertEqual(RainState(0, 10, seed=0).columns, [])
        for width in (80, 48, 200):
            fraction = active_column_count(width) / width
            self.assertTrue(0.60 <= fraction <= 0.70, (width, fraction))
            xs = [c.x for c in RainState(width, 24, seed=0).columns]
            self.assertEqual(xs, [x for x in range(width)
                                  if is_active_column(x)])
            # Even distribution: never two adjacent inactive columns.
            inactive = [x for x in range(width) if not is_active_column(x)]
            for a, b in zip(inactive, inactive[1:]):
                self.assertGreater(b - a, 1, (width, a, b))

    def test_active_in_rect_relative_offsets(self):
        state = RainState(80, 24, seed=21)
        for _ in range(15):
            state.tick()
        rect = state.active_in_rect(10, 5, 20, 6)
        for (dx, dy), (ch, _style) in rect.items():
            self.assertTrue(0 <= dx < 20 and 0 <= dy < 6)
            self.assertEqual(state.cells()[(10 + dx, 5 + dy)][0], ch)
        self.assertEqual(state.active_in_rect(0, 0, 0, 5), {})

    def test_fps_validation(self):
        self.assertEqual(_validate_fps(10), 10.0)
        self.assertEqual(_validate_fps(12), 12.0)
        for bad in (0, -1, 12.5, 13, "soon", None):
            with self.assertRaises(ValueError):
                _validate_fps(bad)

    def test_app_rejects_bad_fps(self):
        from src.visualizer.app import DeepShieldApp

        with self.assertRaises(ValueError):
            DeepShieldApp(rain_fps=13)
        with self.assertRaises(ValueError):
            DeepShieldApp(rain_fps=0)
        app = DeepShieldApp()
        self.assertEqual(app._rain_fps, 10.0)
        self.assertIsNotNone(app._rain_state)


class RainPilotTests(unittest.IsolatedAsyncioTestCase):
    def _make_app(self, *, blocked=False, **rain_kwargs):
        from src.visualizer.app import DeepShieldApp

        entered = threading.Event()
        release = threading.Event()

        def slow_factory(on_stage=None):
            entered.set()
            release.wait(timeout=10)
            return SimpleNamespace(), _fake_integrity()

        if blocked:
            factory = slow_factory
        else:
            factory = lambda on_stage=None: (  # noqa: E731
                SimpleNamespace(), _fake_integrity())
        rain_kwargs.setdefault("rain_seed", 7)
        app = DeepShieldApp(predictor_factory=factory, **rain_kwargs)
        return app, entered, release

    async def _to_dashboard(self, app, pilot):
        for _ in range(80):
            await pilot.pause()
            await asyncio.sleep(0.05)
            if isinstance(app.screen, DashboardScreen):
                return
        self.fail("dashboard not reached")

    async def test_rain_present_on_boot_while_blocked(self):
        app, entered, release = self._make_app(blocked=True)
        async with app.run_test(size=(80, 24)) as pilot:
            for _ in range(60):
                await pilot.pause()
                if entered.is_set():
                    break
            await pilot.pause(0.35)
            self.assertIsInstance(app.screen, BootScreen)
            widget = app.screen.query_one("#matrix-rain", MatrixRain)
            self.assertFalse(widget.can_focus)
            self.assertEqual(widget.region.width, app.screen.region.width)
            self.assertGreater(app._rain_state.frame, 0)
            release.set()
            await self._to_dashboard(app, pilot)

    async def test_dashboard_rain_advances_and_boot_suspended(self):
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            widget = app.screen.query_one("#matrix-rain", MatrixRain)
            self.assertFalse(widget.can_focus)
            self.assertIs(app.screen.focused, None)
            boot_widget = app._boot_screen.query_one("#matrix-rain", MatrixRain)
            self.assertTrue(boot_widget._suspended)
            self.assertTrue(boot_widget.is_effectively_paused)
            self.assertFalse(widget._suspended)
            frame = app._rain_state.frame
            await pilot.pause(0.35)
            self.assertGreater(app._rain_state.frame, frame)

    async def test_r_toggles_pause_resume_and_freezes_frame(self):
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("r")
            await pilot.pause()
            self.assertTrue(app._rain_paused)
            frame = app._rain_state.frame
            snap = app._rain_state.snapshot()
            await pilot.pause(0.4)
            self.assertEqual(app._rain_state.frame, frame)
            self.assertEqual(app._rain_state.snapshot(), snap)
            await pilot.press("r")
            await pilot.pause()
            self.assertFalse(app._rain_paused)
            await pilot.pause(0.35)
            self.assertGreater(app._rain_state.frame, frame)

    async def test_intel_and_help_rain_and_suspension(self):
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            dash_widget = app.screen.query_one("#matrix-rain", MatrixRain)
            await pilot.press("m")
            await pilot.pause()
            await pilot.pause()
            self.assertEqual(type(app.screen).__name__, "ClassMetricsScreen")
            self.assertTrue(app.screen.query("#matrix-rain"))
            self.assertTrue(dash_widget._suspended)  # covered -> paused
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)
            self.assertFalse(dash_widget._suspended)

            await pilot.press("?")
            await pilot.pause()
            await pilot.pause()
            self.assertEqual(type(app.screen).__name__, "_HelpScreen")
            self.assertTrue(app.screen.query("#matrix-rain"))
            help_text = "\n".join(
                str(w.render()) for w in app.screen.query(Static))
            self.assertIn("Pause/resume matrix rain", help_text)
            # 'r' inside Help closes Help only; it must not toggle rain.
            await pilot.press("r")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)
            self.assertFalse(app._rain_paused)

    async def test_resize_terminal_updates_state(self):
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            widget = app.screen.query_one("#matrix-rain", MatrixRain)
            await pilot.resize_terminal(48, 14)
            await pilot.pause()
            await pilot.pause()
            self.assertEqual(app._rain_state.width, widget.size.width)
            self.assertEqual(app._rain_state.height, widget.size.height)
            self.assertIn("VERIFIED",
                          str(app.screen.query_one("#dash-engine").render()))
            await pilot.resize_terminal(120, 40)
            await pilot.pause()
            await pilot.pause()
            self.assertEqual(app._rain_state.width, widget.size.width)
            self.assertEqual(len(app._rain_state.columns),
                             active_column_count(widget.size.width))
            await pilot.press("m")
            await pilot.pause()
            self.assertEqual(type(app.screen).__name__, "ClassMetricsScreen")
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_panels_are_plain_static_rain_stays_behind(self):
        # Panel protection by construction: every panel is a plain
        # opaque Static; the only rain widget is the background
        # MatrixRain on the layer beneath. Enforced across screens.
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            for panel_id in ("#dash-title", "#dash-engine",
                             "#validation-status", "#dash-note"):
                panel = app.screen.query_one(panel_id)
                self.assertIs(type(panel), Static, panel_id)
            self.assertEqual(len(app.screen.query(MatrixRain)), 1)
            for panel_id in ("#boot-title", "#boot-log", "#boot-hint"):
                self.assertIs(
                    type(app._boot_screen.query_one(panel_id)), Static)
            self.assertEqual(
                len(app._boot_screen.query(MatrixRain)), 1)
            await pilot.press("m")
            await pilot.pause()
            for panel_id in ("#intel-title", "#intel-body", "#intel-hint"):
                self.assertIs(
                    type(app.screen.query_one(panel_id)), Static)
            self.assertEqual(len(app.screen.query(MatrixRain)), 1)
            await pilot.press("escape")
            await pilot.pause()
            await pilot.press("?")
            await pilot.pause()
            statics = [w for w in app.screen.query("*")
                       if isinstance(w, Static)]
            self.assertTrue(statics)
            self.assertTrue(all(type(w) is Static for w in statics))
            self.assertEqual(len(app.screen.query(MatrixRain)), 1)

    async def test_no_rain_inside_panel_text_area(self):
        app, _, _ = self._make_app()
        # Tall terminal: at 80x24 the status panel is below the fold.
        async with app.run_test(size=(80, 40)) as pilot:
            await self._to_dashboard(app, pilot)
            # Freeze timer ticks, then advance rain behind the UI:
            # panel interiors must stay exactly the foreground text.
            rain_widget = app.screen.query_one("#matrix-rain", MatrixRain)
            rain_widget.set_user_paused(True)
            panel = app.screen.query_one("#validation-status", Static)
            panel.update(Text("FAIL … ─ RED-TEXT", style="#FF4545"))
            for _ in range(50):
                app._rain_state.tick()
            await pilot.pause(0.2)
            rows = [r.replace("&#160;", " ")
                    for r in _rows_of(app.export_screenshot())]
            status_rows = [r for r in rows if "FAIL" in r]
            self.assertTrue(status_rows)
            for row in status_rows:
                # Inside the borders only the authored text remains:
                # no rain glyphs in spaces or padding. (Chars outside
                # the borders are margins, where rain belongs.)
                interior = row[row.index("│") + 1:row.rindex("│")]
                self.assertEqual(interior.strip(), "FAIL … ─ RED-TEXT")
            # ...while rain is still visibly falling in empty regions.
            top_row = rows[0] if rows else ""
            self.assertTrue(
                any(ch in top_row for ch in "<>{}#$%&*+-=;:"), top_row)

    async def test_screenshot_words_intact_and_rain_visible(self):
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.pause(0.4)
            rows = _rows_of(app.export_screenshot())
            text = "\n".join(rows)
            for word in ("DEEPSHIELD", "MODEL:", "VERIFIED", "(offline)",
                         "ENGINE", "READY", "ROWS", "PROCESSED"):
                self.assertIn(word, text)
            # Rain glyphs present somewhere on screen (gaps + panels).
            self.assertTrue(any(ch in text for ch in "<>{}#$%&*+-=;:"))

    async def test_lifecycle_timer_cleanup_on_pop_and_exit(self):
        app, _, _ = self._make_app()
        widget_ref = None
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            await pilot.press("m")
            await pilot.pause()
            intel_widget = app.screen.query_one("#matrix-rain", MatrixRain)
            self.assertIsNotNone(intel_widget._timer)
            await pilot.press("escape")
            await pilot.pause()
            await pilot.pause()
            self.assertIsNone(intel_widget._timer)  # stopped on unmount
            widget_ref = app.screen.query_one("#matrix-rain", MatrixRain)
            self.assertIsNotNone(widget_ref._timer)
        self.assertIsNone(widget_ref._timer)  # stopped on shutdown

    async def test_disabled_mode_has_no_rain(self):
        app, _, _ = self._make_app(enable_rain=False)
        self.assertIsNone(app._rain_state)
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            self.assertEqual(list(app.screen.query("#matrix-rain")), [])
            self.assertEqual(list(app._boot_screen.query("#matrix-rain")), [])
            self.assertIn("VERIFIED",
                          str(app.screen.query_one("#dash-engine").render()))
            await pilot.press("r")  # no-op notify, must not crash
            await pilot.pause()
            await pilot.press("m")
            await pilot.pause()
            self.assertEqual(type(app.screen).__name__, "ClassMetricsScreen")
            self.assertEqual(list(app.screen.query("#matrix-rain")), [])

    async def test_validation_and_navigation_with_rain_on(self):
        from src.visualizer.app import DeepShieldApp
        from src.visualizer.validation_engine import ValidationEngine

        def engine_factory(predictor, integ):
            def factory():
                pairs = [(0, 0), (0, 1), (1, 1), (1, 0), (2, 2)]
                for start in range(0, len(pairs), 2):
                    batch = pairs[start:start + 2]
                    X = np.array([[p, 0, 0] for _, p in batch],
                                 dtype=np.float32)
                    y = np.array([t for t, _ in batch], dtype=np.int64)
                    yield X, y

            return ValidationEngine(
                predictor, integ, chunk_size=2, expected_rows=5,
                chunk_factory=factory)

        class _FakePredictor:
            def predict_proba(self, X):
                intended = np.clip(np.rint(X[:, 0]).astype(int), 0, 2)
                proba = np.full((len(X), 3), 0.05, dtype=float)
                proba[np.arange(len(X)), intended] = 0.9
                return proba

        app = DeepShieldApp(
            predictor_factory=lambda: (_FakePredictor(), _fake_integrity()),
            validation_engine_factory=engine_factory,
            rain_seed=3,
        )
        async with app.run_test(size=(48, 14)) as pilot:
            await self._to_dashboard(app, pilot)
            self.assertTrue(app.screen.query("#matrix-rain"))
            await pilot.press("v")
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.05)
                status = str(
                    app.screen.query_one("#validation-status").render())
                if "COMPLETED" in status:
                    break
            self.assertIn("COMPLETED", status)
            self.assertEqual(app.session_counters,
                             {"rows": 5, "predictions": 5})
            await pilot.press("x")
            await pilot.pause()
            self.assertEqual(app.screen.selected_index, 0)
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(app.screen.selected_index, 1)
            self.assertIn("[1] Bot", app.screen.body_text())
            await pilot.press("escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, DashboardScreen)

    async def test_panel_backgrounds_are_opaque(self):
        # Panel protection: every panel paints a fully opaque dark
        # background (no alpha), so the rain layer behind can never
        # show through or compromise text contrast.
        app, _, _ = self._make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            await self._to_dashboard(app, pilot)
            for panel_id in ("#dash-title", "#dash-engine",
                             "#validation-status", "#dash-note"):
                panel = app.screen.query_one(panel_id, Static)
                bg = panel.styles.background
                self.assertEqual(bg.a, 1.0, panel_id)
                self.assertEqual(bg.rgb, (11, 16, 12), panel_id)
            # The rain widget and screen base are opaque too.
            rain = app.screen.query_one("#matrix-rain", MatrixRain)
            self.assertEqual(rain.styles.background.rgb, (8, 11, 9))
            self.assertEqual(
                app.screen.styles.background.rgb, (8, 11, 9))


class DenseRainV25Tests(unittest.TestCase):
    """V2.5 CMATRIX edition: density, independence, gradient, opacity."""

    @staticmethod
    def _luminance(triplet) -> float:
        r, g, b = triplet
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def test_dense_coverage_every_column(self):
        state = RainState(80, 24, seed=1)
        self.assertEqual(
            [c.x for c in state.columns],
            [x for x in range(80) if is_active_column(x)])
        for _ in range(300):
            state.tick()
        samples = []
        for _ in range(10):
            state.tick()
            samples.append(state.coverage())
        # V2.5.1: ~65% of the V2.5 coverage (~0.37) — still dense
        # cmatrix-like saturation (V2.4 sparse columns were ~0.05).
        self.assertGreater(sum(samples) / len(samples), 0.15)

    def test_independent_column_movement(self):
        state = RainState(80, 24, seed=4)
        self.assertGreater(len({c.speed for c in state.columns}), 1)
        self.assertGreater(len({c.length for c in state.columns}), 3)
        heads_before = [c.head for c in state.columns]
        for _ in range(10):
            state.tick()
        moved = sum(
            1 for c, h in zip(state.columns, heads_before)
            if c.head != h or c.idle > 0)
        self.assertGreater(moved, len(state.columns) // 2)
        # Heads are not synchronized across columns.
        self.assertGreater(len({round(c.head, 3) for c in state.columns}), 10)

    def test_gradient_fades_from_electric_head(self):
        state = RainState(80, 24, seed=6)
        green_set = set(GREEN_GRADIENT)
        checked = 0
        for _ in range(200):
            state.tick()
            for col in state.columns:
                if col.idle or col.head < 8 or col.head > 23:
                    continue
                head_hex = "#" + "".join(
                    f"{v:02X}" for v in col.styles[0].color.triplet)
                self.assertEqual(head_hex, "#00FF41")
                self.assertTrue(col.styles[0].bold)
                green_lums = []
                for style in col.styles:
                    hx = "#" + "".join(
                        f"{v:02X}" for v in style.color.triplet)
                    # Exclude electric head/highlight cells (bright by
                    # design at any depth); the trail gradient itself
                    # must fade monotonically head→tail.
                    if hx in green_set and hx != "#00FF41":
                        green_lums.append(self._luminance(style.color.triplet))
                if len(green_lums) >= 6:
                    self.assertGreater(green_lums[0], green_lums[-1])
                    self.assertTrue(all(
                        a >= b for a, b in zip(green_lums, green_lums[1:])),
                        green_lums)
                    checked += 1
            if checked >= 3:
                break
        self.assertGreaterEqual(checked, 1)

    def test_trail_gradient_is_subdued(self):
        # Cinematic hierarchy: heads are the only full-brightness
        # cells; mid-trail is a small fraction of electric luminance
        # and the tail approaches the background.
        def lum(hexstr):
            return self._luminance(tuple(
                int(hexstr[i:i + 2], 16) for i in (1, 3, 5)))

        head = lum("#00FF41")
        self.assertLess(lum(GREEN_GRADIENT[8]), 0.35 * head)
        self.assertLess(lum(GREEN_GRADIENT[12]), 0.15 * head)
        self.assertLess(lum(GREEN_GRADIENT[-1]), 0.08 * head)
        lums = [lum(h) for h in GREEN_GRADIENT]
        self.assertTrue(all(a >= b for a, b in zip(lums, lums[1:])))

    def test_teal_occasional_and_never_at_head(self):
        state = RainState(80, 24, seed=8)
        teal_set = set(TEAL_GRADIENT)
        seen_teal = False
        for _ in range(200):
            state.tick()
            for col in state.columns:
                head_hex = "#" + "".join(
                    f"{v:02X}" for v in col.styles[0].color.triplet)
                self.assertEqual(head_hex, "#00FF41")
                for style in col.styles[1:]:
                    hx = "#" + "".join(
                        f"{v:02X}" for v in style.color.triplet)
                    if hx in teal_set:
                        seen_teal = True
            if seen_teal:
                break
        self.assertTrue(seen_teal)

    def test_every_segment_opaque_background(self):
        state = RainState(80, 24, seed=12)
        for _ in range(30):
            state.tick()
            for y in range(state.height):
                strip = state.row_segments(y)
                self.assertEqual(strip.cell_length, state.width)
                for _text, style, control in strip._segments:
                    if not control:
                        self.assertIsNotNone(style.bgcolor, (y, _text))
                        self.assertEqual(style.bgcolor.triplet, (8, 11, 9))

    def test_zero_dimension_state(self):
        state = RainState(0, 0, seed=0)
        self.assertEqual(state.columns, [])
        self.assertEqual(state.coverage(), 0.0)
        state.tick()
        state.resize(0, 24)
        self.assertEqual(state.columns, [])
        state.resize(80, 0)
        self.assertEqual(len(state.columns), active_column_count(80))
        self.assertEqual(state.cells(), {})
        state.tick()  # must not raise

    def test_palette_and_css_consistency(self):
        palette = theme.PALETTE
        self.assertEqual(palette["background"], "#080B09")
        self.assertEqual(palette["electric_green"], "#00FF41")
        self.assertEqual(palette["neon_teal"], "#00CFA6")
        self.assertEqual(palette["cyber_blue"], "#39A9FF")
        self.assertEqual(palette["amber"], "#FFD166")
        self.assertEqual(palette["alert_red"], "#FF4545")
        self.assertEqual(palette["primary_text"], "#C5D2C7")
        self.assertEqual(palette["muted_text"], "#789080")
        for hexval in ("#00FF41", "#00CFA6", "#39A9FF", "#FFD166",
                       "#FF4545", "#C5D2C7", "#789080", "#080B09"):
            self.assertIn(hexval, theme.CSS)
        for legacy in ("#87A88B", "#52765A", "#354D3A", "#C65B5B",
                       "#C6A568", "#B2C8B0"):
            self.assertNotIn(legacy, theme.CSS)
            self.assertNotIn(legacy, palette.values())

    def test_performance_tick_and_frame(self):
        import time

        for size, bound_ms in (((80, 24), 10.0), ((200, 60), 50.0)):
            state = RainState(*size, seed=1)
            for _ in range(20):
                state.tick()
            start = time.perf_counter()
            for _ in range(100):
                state.tick()
                for y in range(state.height):
                    state.row_segments(y)
            avg_ms = (time.perf_counter() - start) / 100 * 1000
            self.assertLess(avg_ms, bound_ms, (size, avg_ms))


class RainCliTests(unittest.TestCase):
    def test_no_rain_flag_parses(self):
        from src.visualizer.cli import build_parser

        self.assertTrue(build_parser().parse_args(["--no-rain"]).no_rain)
        self.assertFalse(build_parser().parse_args([]).no_rain)

    def test_version_still_exits_cleanly(self):
        from src.visualizer.cli import main

        self.assertEqual(main(["--version"]), 0)


if __name__ == "__main__":
    unittest.main()
