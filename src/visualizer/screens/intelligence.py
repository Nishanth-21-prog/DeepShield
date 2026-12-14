"""V2.3 intelligence screens over the aggregate validation summary.

Thin Textual wrappers around ``src.visualizer.intelligence`` formatters.
Bodies live in a ``VerticalScroll`` so they remain navigable on small
terminals; the confusion-matrix screen additionally offers a selected
actual-class row view (up/down) instead of shrinking the full 15x15 grid.
Esc pops back to the dashboard. No predictions/flows are retained here —
only the engine's aggregate summary passed in by the app.
"""

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.containers import VerticalScroll
from textual.widgets import Static

from src.visualizer import intelligence as intel
from src.visualizer import theme
from src.visualizer.matrix_rain import RainPanel, RainScreenMixin

_STYLE_KEYS = {
    "": theme.PALETTE["primary_text"],
    "benign": theme.PALETTE["neon_teal"],
    "ok": theme.PALETTE["primary_text"],
    "alert": theme.PALETTE["alert_red"],
    "dim": theme.PALETTE["muted_text"],
}

_NO_RESULTS = [
    ("NO VALIDATION RESULTS YET", "alert"),
    ("Run offline validation first: Esc to return, then press v.", ""),
    ("Class metrics, confusion matrix, attack-miss and BENIGN "
     "false-alarm views appear here after a run completes "
     "(partial results are shown after cancellation/errors).", "dim"),
]


def _to_text(lines) -> Text:
    rendered = Text()
    for i, (line, style_key) in enumerate(lines):
        if i:
            rendered.append("\n")
        style = _STYLE_KEYS.get(style_key, "")
        if style_key == "benign":
            style = f"bold {style}"
        rendered.append(line, style=style or None)
    return rendered


class _IntelligenceScreen(RainScreenMixin, Screen):
    """Shared scrollable body + Esc-to-return behaviour."""

    TITLE_TEXT = "INTELLIGENCE"
    FOOTER_HINT = "Esc: back to dashboard"

    BINDINGS = [
        Binding("escape", "close", "Back"),
    ]

    def __init__(self, summary=None, class_names=(), *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._summary = summary
        self._class_names = tuple(class_names)

    def body_lines(self):
        return list(_NO_RESULTS)

    def body_text(self) -> str:
        return "\n".join(line for line, _ in self.body_lines())

    def compose(self) -> ComposeResult:
        rain = self._matrix_rain_widget()
        if rain is not None:
            yield rain
        yield RainPanel(
            f"DEEPSHIELD // NETWORK INTRUSION DETECTION\n{self.TITLE_TEXT}",
            classes="panel title", id="intel-title",
        )
        yield VerticalScroll(
            RainPanel(_to_text(self.body_lines()), classes="panel",
                      id="intel-body"),
            id="intel-scroll",
        )
        yield RainPanel(self.FOOTER_HINT, classes="panel dim", id="intel-hint")

    def on_mount(self) -> None:
        try:
            self.query_one("#intel-scroll", VerticalScroll).focus()
        except Exception:
            pass

    def refresh_body(self) -> None:
        try:
            widget = self.query_one("#intel-body", Static)
        except Exception:
            return
        widget.update(_to_text(self.body_lines()))

    def action_close(self) -> None:
        stack = getattr(self.app, "screen_stack", []) or []
        if len(stack) > 1:
            self.app.pop_screen()


class ClassMetricsScreen(_IntelligenceScreen):
    TITLE_TEXT = "CLASS-WISE DETECTION METRICS"

    def body_lines(self):
        if self._summary is None:
            return list(_NO_RESULTS)
        rows = intel.class_metric_rows(self._summary, self._class_names or None)
        return intel.format_class_metrics(rows)


class AttackMissScreen(_IntelligenceScreen):
    TITLE_TEXT = "ATTACK-MISS ANALYSIS"

    def body_lines(self):
        if self._summary is None:
            return list(_NO_RESULTS)
        analysis = intel.attack_miss_analysis(
            self._summary, self._class_names or None)
        return intel.format_attack_miss(analysis)


class BenignFalseAlarmScreen(_IntelligenceScreen):
    TITLE_TEXT = "BENIGN FALSE-ALARM ANALYSIS"

    def body_lines(self):
        if self._summary is None:
            return list(_NO_RESULTS)
        analysis = intel.benign_false_alarm_analysis(
            self._summary, self._class_names or None)
        return intel.format_benign_false_alarms(analysis)


class ConfusionMatrixScreen(_IntelligenceScreen):
    TITLE_TEXT = "CONFUSION MATRIX"
    FOOTER_HINT = "Up/Down (or j/k): select actual class · Esc: back"

    # Priority bindings: arrows select the actual class even though the
    # scroll container is the auto-focused widget on this screen.
    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("up", "previous_class", "Previous class", priority=True),
        Binding("down", "next_class", "Next class", priority=True),
        Binding("right", "next_class", "Next class", priority=True),
        Binding("left", "previous_class", "Previous class", priority=True),
        Binding("j", "next_class", "Next class", priority=True),
        Binding("k", "previous_class", "Previous class", priority=True),
    ]

    def __init__(self, summary=None, class_names=(), *args, **kwargs):
        super().__init__(summary, class_names, *args, **kwargs)
        self.selected_index = 0

    def on_mount(self) -> None:
        # Deliberately do not focus the scroll container: up/down must
        # reach this screen's class-selection bindings (mouse-wheel
        # scrolling over the container still works on small terminals).
        pass

    def _matrix(self):
        if self._summary is None:
            return None, list(self._class_names)
        return intel.confusion_matrix(
            self._summary, self._class_names or None)

    def body_lines(self):
        if self._summary is None:
            return list(_NO_RESULTS)
        matrix, names = self._matrix()
        if names:
            self.selected_index = max(
                0, min(self.selected_index, len(names) - 1))
        return intel.format_confusion_matrix_detail(
            matrix, names, self.selected_index)

    def action_next_class(self) -> None:
        _, names = self._matrix()
        if names:
            self.selected_index = (self.selected_index + 1) % len(names)
            self.refresh_body()

    def action_previous_class(self) -> None:
        _, names = self._matrix()
        if names:
            self.selected_index = (self.selected_index - 1) % len(names)
            self.refresh_body()


__all__ = [
    "ClassMetricsScreen", "ConfusionMatrixScreen",
    "AttackMissScreen", "BenignFalseAlarmScreen",
]
