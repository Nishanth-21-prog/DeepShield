"""Boot screen: displays only operations that actually completed.

The verification work itself runs in the app's worker (see ``app.py``).
Stage lines are pinned as in-progress when an operation starts and flip
to [OK] (with measured duration) only *after* it succeeds; a stage is
never shown completed early. Pressing any key before verification
finishes marks the pause as skippable; afterwards it enters the dashboard.
"""

import time

from rich.text import Text
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Static

from src.visualizer import config as cfg
from src.visualizer.matrix_rain import RainPanel, RainScreenMixin


_STYLE_MAP = {
    "ok": "#C5D2C7",
    "alert": "#FF4545",
    "warning": "#FFD166",
}


class BootScreen(RainScreenMixin, Screen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._verified = False
        self._entered = False
        self._skip_requested = False
        self._boot_started = time.perf_counter()
        # Authoritative in-memory log; widget rendering is rebuilt from
        # these plain segments (never re-parsed from rendered markup,
        # which would corrupt lines such as "[OK] ...").
        self._lines: list[tuple[str, str]] = []
        # Stage entries live in _lines too, updated in place: position is
        # fixed when a stage starts, text flips to [OK]/[FAIL] on completion.
        self._stage_pos: dict[str, int] = {}
        self._stage_started: dict[str, float] = {}

    def compose(self) -> ComposeResult:
        rain = self._matrix_rain_widget()
        if rain is not None:
            yield rain
        yield RainPanel(
            "DEEPSHIELD // NETWORK INTRUSION DETECTION\n"
            "MATRIX VISUALIZER",
            classes="panel title",
            id="boot-title",
        )
        yield RainPanel("", classes="panel", id="boot-log")
        yield RainPanel(
            "Verifying frozen model… completes before entry. "
            "Press any key to skip the pause once ready.",
            classes="panel dim",
            id="boot-hint",
        )

    def on_mount(self) -> None:
        self.show_stage("MATRIX INITIALIZING", "started")

    def _log(self) -> Static:
        return self.query_one("#boot-log", Static)

    def _render_log(self) -> None:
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

    def append_line(self, text: str, style: str = "ok") -> None:
        self._lines.append((str(text), _STYLE_MAP.get(style, style)))
        self._render_log()

    def show_stage(self, stage: str, state: str = "completed",
                   elapsed: float | None = None) -> None:
        """Show/updated one genuine initialization stage line.

        ``started`` pins the line as in-progress; ``completed`` flips it to
        [OK] with the stage duration (measured here when not supplied);
        ``failed`` flips it to [FAIL]. A stage is never shown completed
        before its operation succeeded (callers emit after the fact).
        """
        stage = str(stage)
        if state == "started":
            self._stage_started.setdefault(stage, time.perf_counter())
            text, style = f"[..] {stage}…", _STYLE_MAP["warning"]
        elif state == "failed":
            if elapsed is None and stage in self._stage_started:
                elapsed = time.perf_counter() - self._stage_started[stage]
            suffix = f" ({elapsed:.2f}s)" if elapsed is not None else ""
            text, style = f"[FAIL] {stage}{suffix}", _STYLE_MAP["alert"]
        else:
            if elapsed is None and stage in self._stage_started:
                elapsed = time.perf_counter() - self._stage_started[stage]
            suffix = f" ({elapsed:.2f}s)" if elapsed is not None else ""
            text, style = f"[OK] {stage}{suffix}", _STYLE_MAP["ok"]
        if stage in self._stage_pos:
            self._lines[self._stage_pos[stage]] = (text, style)
        else:
            self._stage_pos[stage] = len(self._lines)
            self._lines.append((text, style))
        self._render_log()

    def mark_verified(self) -> None:
        self._verified = True
        total = time.perf_counter() - self._boot_started
        self.show_stage("MATRIX INITIALIZING", "completed", elapsed=total)
        self.show_stage("MODEL VERIFIED", "completed", elapsed=None)
        self.append_line(f"Total initialization: {total:.2f}s", style="ok")
        try:
            self.query_one("#boot-hint", Static).update(
                "Verification complete. Press any key to enter the command centre."
            )
        except Exception:
            pass
        if self._skip_requested:
            self._enter_dashboard()
        else:
            self.set_timer(0.25, self._enter_dashboard)

    def mark_failed(self, error: Exception) -> None:
        # Any stage still shown in-progress has failed.
        for stage, pos in list(self._stage_pos.items()):
            if self._lines[pos][0].startswith("[..]"):
                self.show_stage(stage, "failed")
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
        if self._entered or not self._verified:
            return
        self._entered = True
        self.show_stage("DASHBOARD READY", "completed")
        from src.visualizer.screens.dashboard import DashboardScreen

        self.app.push_screen(DashboardScreen())
