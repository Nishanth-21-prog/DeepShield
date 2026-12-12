"""Command centre dashboard (V2.1 initial screen).

Displays only genuine state: the verified frozen-model identity from the
boot sequence and this session's (initially zero) counters. Advanced
intelligence panels arrive in later phases and are labelled as such.
"""

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Static


class DashboardScreen(Screen):
    def compose(self) -> ComposeResult:
        app = self.app
        integrity = getattr(app, "integrity", None)
        predictor = getattr(app, "predictor", None)
        counters = getattr(app, "session_counters", {"rows": 0, "predictions": 0})

        title = (
            "DEEPSHIELD // NETWORK INTRUSION DETECTION\n"
            "COMMAND CENTRE"
        )
        yield Static(title, classes="panel title", id="dash-title")

        if integrity is None or predictor is None:
            yield Static(
                "ENGINE STATE: NOT INITIALIZED",
                classes="panel alert",
                id="dash-engine",
            )
        else:
            body = (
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
            yield Static(body, classes="panel", id="dash-engine")

        yield Static(
            "VALIDATION: not started — press v to run offline "
            "CIC-IDS2017 validation inference (c cancels).",
            classes="panel",
            id="validation-status",
        )

        yield Static(
            "Advanced intelligence panels (traffic, threat monitor, live "
            "classification, flow explorer, feature intelligence) are not "
            "yet implemented — arriving in later V2 phases.\n"
            "Press ? for keys. Press q to quit.",
            classes="panel dim",
            id="dash-note",
        )

    def update_validation_status(self, text: str, style: str = "#87A88B") -> None:
        from rich.text import Text

        try:
            widget = self.query_one("#validation-status", Static)
        except Exception:
            return
        widget.update(Text(text, style=style))
