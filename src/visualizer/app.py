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

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Header, Static

from src.visualizer import theme
from src.visualizer.screens.boot import BootScreen


class _HelpScreen(ModalScreen):
    """Minimal keyboard-help overlay (Textual 8.x has no App.action_help)."""

    def compose(self) -> ComposeResult:
        yield Static(
            "KEYS\n\n"
            "q        Quit\n"
            "?        This help\n"
            "v        Start offline validation inference\n"
            "c        Cancel running validation\n"
            "any key  Boot: skip the pause / enter dashboard\n\n"
            "The dashboard is the initial command centre; advanced "
            "panels arrive in later V2 phases.\n\n"
            "Press any key to close.",
            classes="panel",
        )

    def on_key(self, event) -> None:
        self.app.pop_screen()


def _default_predictor_factory():
    from src.visualizer.inference import FrozenModelPredictor

    return FrozenModelPredictor.from_frozen_model()


def _default_validation_engine_factory(predictor, integrity):
    from src.visualizer.validation_engine import ValidationEngine

    return ValidationEngine(predictor, integrity)


class DeepShieldApp(App):
    TITLE = "DeepShield MATRIX Visualizer"
    CSS = theme.CSS

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("?", "help", "Help"),
        Binding("v", "start_validation", "Validate"),
        Binding("c", "cancel_validation", "Cancel"),
    ]

    def __init__(self, predictor_factory=None,
                 validation_engine_factory=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
        self._boot_screen = BootScreen()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)

    def on_mount(self) -> None:
        # Correct Textual lifecycle: screens go on the screen stack via
        # push_screen (yielding a Screen from compose() is not valid).
        self.push_screen(self._boot_screen)
        self.run_worker(self._verify_worker, thread=True, exclusive=True)

    def action_help(self) -> None:
        self.push_screen(_HelpScreen())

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
        self._validation_running = True
        self._validation_worker = self.run_validation_worker()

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

    def _validation_status_widget(self):
        screen = self.screen
        update = getattr(screen, "update_validation_status", None)
        return update

    def _on_validation_progress(self, progress) -> None:
        self.session_counters = {
            "rows": progress.rows_processed,
            "predictions": progress.rows_processed,
        }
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
                style="#87A88B",
            )

    def _on_validation_finished(self, summary, error) -> None:
        self._validation_running = False
        update = self._validation_status_widget()
        effective = summary
        if effective is None and self.validation_engine is not None:
            effective = self.validation_engine.last_summary
        if effective is not None:
            self.session_counters = {
                "rows": effective.total_rows,
                "predictions": effective.total_rows,
            }
        if update is None:
            return
        if error is not None:
            update(
                f"VALIDATION: FAILED — {type(error).__name__}: {error}",
                style="#C65B5B",
            )
            return
        if effective is None:
            update("VALIDATION: FAILED — no result produced.", style="#C65B5B")
            return
        label = {
            "completed": "COMPLETED",
            "cancelled": "CANCELLED",
            "error": "FAILED",
        }.get(effective.status, effective.status.upper())
        style = "#C65B5B" if effective.status == "error" else "#87A88B"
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
        try:
            predictor, integrity = self._predictor_factory()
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
