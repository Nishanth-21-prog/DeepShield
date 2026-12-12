"""Boot screen: displays only operations that actually completed.

The verification work itself runs in the app's worker (see ``app.py``);
every line appended here is appended *after* the corresponding real
operation succeeded. Pressing any key before verification finishes marks
the pause as skippable; pressing a key afterwards enters the dashboard.
"""

from rich.text import Text
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Static

from src.visualizer import config as cfg


_STYLE_MAP = {
    "ok": "#87A88B",
    "alert": "#C65B5B",
    "warning": "#C6A568",
}


class BootScreen(Screen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._verified = False
        self._skip_requested = False
        # Authoritative in-memory log; widget rendering is rebuilt from
        # these plain segments (never re-parsed from rendered markup,
        # which would corrupt lines such as "[OK] ...").
        self._lines: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        yield Static(
            "DEEPSHIELD // NETWORK INTRUSION DETECTION\n"
            "MATRIX VISUALIZER",
            classes="panel title",
            id="boot-title",
        )
        yield Static("", classes="panel", id="boot-log")
        yield Static(
            "Verifying frozen model… completes before entry. "
            "Press any key to skip the pause once ready.",
            classes="panel dim",
            id="boot-hint",
        )

    def _log(self) -> Static:
        return self.query_one("#boot-log", Static)

    def append_line(self, text: str, style: str = "ok") -> None:
        self._lines.append((str(text), _STYLE_MAP.get(style, style)))
        try:
            widget = self._log()
        except Exception:
            return  # not mounted (unit tests); segments retained above
        rendered = Text()
        for i, (line_text, line_style) in enumerate(self._lines):
            if i:
                rendered.append("\n")
            rendered.append(line_text, style=line_style)
        widget.update(rendered)

    def mark_verified(self) -> None:
        self._verified = True
        self.query_one("#boot-hint", Static).update(
            "Verification complete. Press any key to enter the command centre."
        )
        if self._skip_requested:
            self._enter_dashboard()
        else:
            self.set_timer(0.8, self._enter_dashboard)

    def mark_failed(self, error: Exception) -> None:
        self.append_line(
            f"[FAIL] {type(error).__name__}: {error}", style="alert"
        )
        self.append_line(
            "Verification failed closed; the command centre will not open. "
            "Press q to quit.",
            style="warning",
        )

    def on_key(self, event) -> None:
        if event.key == "q":
            return  # app-level quit binding handles it
        if self._verified:
            self._enter_dashboard()
        else:
            self._skip_requested = True

    def _enter_dashboard(self) -> None:
        from src.visualizer.screens.dashboard import DashboardScreen

        self.app.push_screen(DashboardScreen())
