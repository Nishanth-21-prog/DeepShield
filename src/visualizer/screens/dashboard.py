"""Command centre dashboard (V2.1 shell + V2.3 session counters).

Displays only genuine state: the verified frozen-model identity from the
boot sequence and this session's counters. The counters are authoritative
engine progress copied into ``app.session_counters`` by the app on every
progress/finish callback; ``update_session_counters`` re-renders the
engine panel in place so the panel tracks inference live (it must not be
a compose-time snapshot). Advanced V2.3 intelligence views (class metrics,
confusion matrix, attack-miss and false-alarm analysis) are separate
screens reached with m/x/a/b from here.
"""

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Static

from src.visualizer.matrix_rain import RainPanel, RainScreenMixin


def _engine_body(integrity, predictor, counters) -> str:
    if integrity is None or predictor is None:
        return "ENGINE STATE: NOT INITIALIZED"
    return (
        f"MODEL: {integrity.experiment}\n"
        f"CHECKPOINT INTEGRITY: VERIFIED "
        f"(sha256 {integrity.checkpoint_sha256[:12]}…, "
        f"{integrity.tree_count} trees, best iteration "
        f"{integrity.best_iteration})\n"
        f"FEATURES: {len(integrity.features)}  |  "
        f"CLASSES: {len(integrity.class_names)}\n"
        f"DATASET: CIC-IDS2017 validation (offline)\n"
        f"EXECUTION MODE: offline validation inference\n"
        f"ENGINE STATE: READY\n"
        f"ROWS PROCESSED (THIS SESSION): {counters['rows']}\n"
        f"PREDICTIONS COMPLETED (THIS SESSION): "
        f"{counters['predictions']}"
    )


class DashboardScreen(RainScreenMixin, Screen):
    def compose(self) -> ComposeResult:
        rain = self._matrix_rain_widget()
        if rain is not None:
            yield rain
        app = self.app
        integrity = getattr(app, "integrity", None)
        predictor = getattr(app, "predictor", None)
        counters = getattr(app, "session_counters", {"rows": 0, "predictions": 0})

        title = (
            "DEEPSHIELD // NETWORK INTRUSION DETECTION\n"
            "COMMAND CENTRE"
        )
        yield RainPanel(title, classes="panel title", id="dash-title")

        if integrity is None or predictor is None:
            yield RainPanel(
                "ENGINE STATE: NOT INITIALIZED",
                classes="panel alert",
                id="dash-engine",
            )
        else:
            yield RainPanel(
                _engine_body(integrity, predictor, counters),
                classes="panel",
                id="dash-engine",
            )

        yield RainPanel(
            "VALIDATION: not started — press v to run offline "
            "CIC-IDS2017 validation inference (c cancels).",
            classes="panel",
            id="validation-status",
        )

        yield RainPanel(
            "Intelligence views (after a validation run): "
            "m class metrics · x confusion matrix · "
            "a attack-miss analysis · b BENIGN false alarms. "
            "Esc returns from those views.\n"
            "Press ? for keys. Press q to quit.",
            classes="panel dim",
            id="dash-note",
        )

    def update_session_counters(self, rows: int, predictions: int) -> None:
        """Re-render the engine panel with authoritative engine counters."""
        app = self.app
        app.session_counters = {
            "rows": int(rows), "predictions": int(predictions),
        }
        from rich.text import Text

        try:
            widget = self.query_one("#dash-engine", Static)
        except Exception:
            return
        widget.update(Text(_engine_body(
            getattr(app, "integrity", None),
            getattr(app, "predictor", None),
            app.session_counters,
        )))

    def update_validation_status(self, text: str, style: str = "#C5D2C7") -> None:
        from rich.text import Text

        try:
            widget = self.query_one("#validation-status", Static)
        except Exception:
            return
        widget.update(Text(text, style=style))
