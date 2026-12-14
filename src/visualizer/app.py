"""DeepShield MATRIX Visualizer application (V2.1 initial shell).

Boot flow (all genuine operations, in order):
1. Show boot screen with static identity lines.
2. Worker thread: ``FrozenModelPredictor.from_frozen_model()`` — the V1
   fail-closed verification (config/hash/metadata/best-iteration) and
   single checkpoint load.
3. On success: log metadata/engine/stream-readiness lines (stream
   readiness = the V1 path guard resolving the permitted validation
   file; the dataset itself is not opened at boot), then enter the
   dashboard. On failure: log the real error and never open the dashboard.
"""

import inspect

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Header, Static

from src.visualizer import theme
from src.visualizer.matrix_rain import (
    DEFAULT_FPS,
    MatrixRain,
    RainPanel,
    RainScreenMixin,
    RainState,
    _validate_fps,
)
from src.visualizer.screens.boot import BootScreen


class _HelpScreen(RainScreenMixin, ModalScreen):
    """Minimal keyboard-help overlay (Textual 8.x has no App.action_help)."""

    def compose(self) -> ComposeResult:
        rain = self._matrix_rain_widget()
        if rain is not None:
            yield rain
        yield RainPanel(
            "KEYS\n\n"
            "q        Quit\n"
            "?        This help\n"
            "r        Pause/resume matrix rain\n"
            "v        Start offline validation inference\n"
            "c        Cancel running validation\n"
            "m        Class-wise detection metrics\n"
            "x        Confusion matrix (up/down selects actual class)\n"
            "a        Attack-miss analysis (attacks -> BENIGN)\n"
            "b        BENIGN false-alarm analysis\n"
            "esc      Back from an intelligence view\n"
            "up/down  Scroll / select class in intelligence views\n"
            "any key  Boot: skip the pause / enter dashboard\n\n"
            "Intelligence views use the last validation run's aggregate "
            "confusion matrix; run validation with v first.\n\n"
            "Press any key to close.",
            classes="panel",
        )

    def on_key(self, event) -> None:
        # Consume: any key closes help only — it must not also trigger
        # app-level bindings (v/c/m/x/a/b/q) underneath the modal.
        event.stop()
        self.app.pop_screen()


def _default_predictor_factory(on_stage=None):
    # Marker first: importing the inference stack pulls in LightGBM, which
    # is the slowest startup step — show it as in-progress, not frozen.
    if on_stage is not None:
        try:
            on_stage("INITIALIZING INFERENCE ENGINE", "started", None)
        except Exception:  # noqa: BLE001 - progress display only
            pass
    from src.visualizer.inference import FrozenModelPredictor

    return FrozenModelPredictor.from_frozen_model(on_stage=on_stage)


def _default_validation_engine_factory(predictor, integrity):
    from src.visualizer.validation_engine import ValidationEngine

    return ValidationEngine(predictor, integrity)


class DeepShieldApp(App):
    TITLE = "DeepShield MATRIX Visualizer"
    CSS = theme.CSS

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("?", "help", "Help"),
        Binding("r", "toggle_rain", "Rain"),
        Binding("v", "start_validation", "Validate"),
        Binding("c", "cancel_validation", "Cancel"),
        Binding("m", "show_class_metrics", "Class metrics"),
        Binding("x", "show_confusion_matrix", "Confusion matrix"),
        Binding("a", "show_attack_miss", "Attack misses"),
        Binding("b", "show_benign_false_alarms", "False alarms"),
    ]

    def __init__(self, predictor_factory=None,
                 validation_engine_factory=None,
                 enable_rain: bool = True, rain_seed=None,
                 rain_fps: float = DEFAULT_FPS, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # V2.4 digital rain (visual only): one shared deterministic
        # state for the whole session so columns continue across
        # screens; only the visible screen's widget ticks it.
        self.enable_rain = bool(enable_rain)
        self._rain_fps = _validate_fps(rain_fps)
        self._rain_paused = False
        self._rain_state = (
            RainState(seed=rain_seed) if self.enable_rain else None
        )
        # Injectable for future synthetic UI tests; loaded at most once.
        self._predictor_factory = predictor_factory or _default_predictor_factory
        self._validation_engine_factory = (
            validation_engine_factory or _default_validation_engine_factory
        )
        self.predictor = None
        self.integrity = None
        self.validation_engine = None
        self._validation_running = False
        self._validation_worker = None
        self.session_counters = {"rows": 0, "predictions": 0}
        self.last_validation_summary = None
        self._boot_screen = BootScreen()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)

    def on_mount(self) -> None:
        # Pin the first boot stage before the worker can complete, so the
        # log order is chronological even with an instant (fake) factory.
        self._boot_screen.show_stage("MATRIX INITIALIZING", "started")
        # Correct Textual lifecycle: screens go on the screen stack via
        # push_screen (yielding a Screen from compose() is not valid).
        self.push_screen(self._boot_screen)
        self.run_worker(self._verify_worker, thread=True, exclusive=True)

    def action_help(self) -> None:
        self.push_screen(_HelpScreen())

    def action_toggle_rain(self) -> None:
        if self._rain_state is None:
            self.notify("Matrix rain is disabled.", severity="warning")
            return
        self._rain_paused = not self._rain_paused
        for screen in list(getattr(self, "screen_stack", []) or []):
            try:
                widget = screen.query_one("#matrix-rain", MatrixRain)
            except Exception:  # noqa: BLE001 - screen without rain
                continue
            widget.set_user_paused(self._rain_paused)
        self.notify(
            "Matrix rain paused." if self._rain_paused
            else "Matrix rain resumed.",
            severity="information",
        )

    # -- Offline validation inference (V2.2) --------------------------------
    def action_start_validation(self) -> None:
        if self.predictor is None or self.integrity is None:
            self.notify(
                "Engine not initialized; cannot start validation.",
                severity="error",
            )
            return
        if self._validation_running:
            self.notify(
                "Validation already running; press c to cancel first.",
                severity="warning",
            )
            return
        self.validation_engine = self._validation_engine_factory(
            self.predictor, self.integrity
        )
        # New run: reset session counters and clear stale results before
        # the worker produces any authoritative progress.
        self.last_validation_summary = None
        self._apply_session_counters(0, 0)
        status = self._dashboard_status_update()
        if status is not None:
            status(
                "VALIDATION: STARTING — session counters reset. "
                "Processing validation chunks…",
                style="#39A9FF",
            )
        self._validation_running = True
        self._validation_worker = self.run_validation_worker()

    # -- V2.3 intelligence views -------------------------------------------
    def _open_intelligence(self, screen_cls) -> None:
        if self.predictor is None or self.integrity is None:
            self.notify(
                "Engine not initialized; cannot open intelligence views.",
                severity="error",
            )
            return
        current = self.screen
        if isinstance(current, screen_cls):
            if len(getattr(self, "screen_stack", []) or []) > 1:
                self.pop_screen()
            return
        self.push_screen(screen_cls(
            self.last_validation_summary,
            tuple(getattr(self.integrity, "class_names", ()) or ()),
        ))

    def action_show_class_metrics(self) -> None:
        from src.visualizer.screens.intelligence import ClassMetricsScreen

        self._open_intelligence(ClassMetricsScreen)

    def action_show_confusion_matrix(self) -> None:
        from src.visualizer.screens.intelligence import ConfusionMatrixScreen

        self._open_intelligence(ConfusionMatrixScreen)

    def action_show_attack_miss(self) -> None:
        from src.visualizer.screens.intelligence import AttackMissScreen

        self._open_intelligence(AttackMissScreen)

    def action_show_benign_false_alarms(self) -> None:
        from src.visualizer.screens.intelligence import BenignFalseAlarmScreen

        self._open_intelligence(BenignFalseAlarmScreen)

    def run_validation_worker(self):
        return self.run_worker(
            self._validation_worker_fn, thread=True, exclusive=False,
            name="validation",
        )

    def action_cancel_validation(self) -> None:
        if self.validation_engine is not None and self._validation_running:
            self.validation_engine.request_cancel()
            self.notify("Cancellation requested…", severity="warning")

    def _validation_worker_fn(self) -> None:
        engine = self.validation_engine
        try:
            summary = engine.run(
                on_progress=lambda p: self.call_from_thread(
                    self._on_validation_progress, p
                )
            )
        except Exception as exc:  # noqa: BLE001 - reported on dashboard
            self.call_from_thread(
                self._on_validation_finished, engine.last_summary, exc
            )
            return
        self.call_from_thread(self._on_validation_finished, summary, None)

    def _find_dashboard(self):
        """Dashboard anywhere in the stack (it may sit under an intel view)."""
        for screen in getattr(self, "screen_stack", []) or []:
            if type(screen).__name__ == "DashboardScreen":
                return screen
        screen = self.screen
        if type(screen).__name__ == "DashboardScreen":
            return screen
        return None

    def _dashboard_status_update(self):
        dashboard = self._find_dashboard()
        if dashboard is None:
            return getattr(self.screen, "update_validation_status", None)
        return getattr(dashboard, "update_validation_status", None)

    def _validation_status_widget(self):
        return self._dashboard_status_update()

    def _apply_session_counters(self, rows, predictions) -> None:
        """Single path for counter state: app dict + dashboard panel."""
        self.session_counters = {
            "rows": int(rows), "predictions": int(predictions),
        }
        dashboard = self._find_dashboard()
        update = getattr(dashboard, "update_session_counters", None)
        if update is not None:
            update(int(rows), int(predictions))

    def _on_validation_progress(self, progress) -> None:
        # Authoritative engine progress (rows + predictions actually made).
        predictions = getattr(
            progress, "predictions_completed", progress.rows_processed)
        self._apply_session_counters(progress.rows_processed, predictions)
        update = self._validation_status_widget()
        if update is not None:
            expected = (
                f" / {progress.expected_rows}"
                if progress.expected_rows is not None else ""
            )
            update(
                f"VALIDATION: RUNNING — {progress.rows_processed} rows"
                f"{expected} ({progress.chunks_processed} chunks, "
                f"{progress.elapsed_seconds:.1f}s)",
                style="#39A9FF",
            )

    def _on_validation_finished(self, summary, error) -> None:
        self._validation_running = False
        update = self._validation_status_widget()
        effective = summary
        if effective is None and self.validation_engine is not None:
            effective = self.validation_engine.last_summary
        if effective is not None:
            self.last_validation_summary = effective
            predictions = getattr(
                effective, "predictions_completed", effective.total_rows)
            self._apply_session_counters(effective.total_rows, predictions)
        elif self.validation_engine is not None:
            # No summary (unexpected): fall back to engine snapshot counts.
            snapshot = self.validation_engine.progress_snapshot()
            self._apply_session_counters(
                snapshot.rows_processed, snapshot.predictions_completed)
        if update is None:
            return
        if error is not None:
            update(
                f"VALIDATION: FAILED — {type(error).__name__}: {error}",
                style="#FF4545",
            )
            return
        if effective is None:
            update("VALIDATION: FAILED — no result produced.", style="#FF4545")
            return
        label = {
            "completed": "COMPLETED",
            "cancelled": "CANCELLED",
            "error": "FAILED",
        }.get(effective.status, effective.status.upper())
        # Important results in neon teal; cancellation is a warning
        # (amber); failure is an intrusion-style alert (red).
        style = {
            "error": "#FF4545",
            "cancelled": "#FFD166",
        }.get(effective.status, "#00CFA6")
        update(
            f"VALIDATION: {label} — {effective.total_rows} rows in "
            f"{effective.elapsed_seconds:.1f}s "
            f"({effective.throughput_rows_per_second:.0f} rows/s)\n"
            f"Accuracy: {effective.accuracy:.4f}  |  "
            f"Macro-F1: {effective.macro_f1:.4f}  |  "
            f"Log loss: {effective.log_loss:.4f}\n"
            f"Attacks -> BENIGN (missed): "
            f"{effective.attacks_misclassified_as_benign}  |  "
            f"BENIGN -> attacks (false alarms): "
            f"{effective.benign_misclassified_as_attacks}\n"
            f"Attack detection rate: "
            f"{effective.attack_detection_rate:.4f}  |  "
            f"BENIGN false-positive rate: "
            f"{effective.benign_false_positive_rate:.4f}",
            style=style,
        )

    def _verify_worker(self) -> None:
        def _stage(stage, event, elapsed):
            # Worker thread -> UI thread (Textual thread-safe bridge).
            self.call_from_thread(
                self._boot_screen.show_stage, stage, event, elapsed)

        try:
            factory = self._predictor_factory
            try:
                params = inspect.signature(factory).parameters
                accepts_stage = (
                    "on_stage" in params
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD
                           for p in params.values())
                )
            except (TypeError, ValueError):
                accepts_stage = False
            if accepts_stage:
                predictor, integrity = factory(on_stage=_stage)
            else:
                predictor, integrity = factory()
        except Exception as exc:  # noqa: BLE001 - reported on boot screen
            self.call_from_thread(self._boot_screen.mark_failed, exc)
            return
        self.call_from_thread(self._on_verified, predictor, integrity)

    def _on_verified(self, predictor, integrity) -> None:
        boot = self._boot_screen
        try:
            # Genuine readiness check first (strict resolution; the CSV
            # itself is not opened at boot). Failure fails closed: the
            # dashboard is never entered and no predictor is retained.
            from src.visualizer.data_loader import resolve_validation_path

            resolve_validation_path()
        except Exception as exc:  # noqa: BLE001 - reported on boot screen
            boot.append_line(
                f"[OK] Frozen checkpoint verified "
                f"(sha256 {integrity.checkpoint_sha256[:12]}…, "
                f"{integrity.tree_count} trees, best iteration "
                f"{integrity.best_iteration})"
            )
            boot.mark_failed(exc)
            return
        self.predictor = predictor
        self.integrity = integrity
        boot.append_line(
            f"[OK] Frozen checkpoint verified "
            f"(sha256 {integrity.checkpoint_sha256[:12]}…, "
            f"{integrity.tree_count} trees, best iteration "
            f"{integrity.best_iteration})"
        )
        boot.append_line(
            f"[OK] Preprocessing metadata verified "
            f"({len(integrity.features)} features, "
            f"{len(integrity.class_names)} classes)"
        )
        boot.append_line("[OK] Inference engine initialized (single load)")
        boot.append_line("[OK] Validation data stream ready (guarded path)")
        boot.mark_verified()


__all__ = ["DeepShieldApp"]
