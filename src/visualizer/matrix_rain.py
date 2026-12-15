"""Cmatrix-style digital rain background for the DeepShield visualizer.

Visual-only decoration built on Textual 8.2.8's verified rendering
lifecycle (see V2.4 notes): the compositor paints front-to-back, so
a background widget is visible only where no foreground widget
covers the cell, and transparent foreground backgrounds do not
reveal layers beneath. ``MatrixRain`` is therefore a pure background
layer: a non-focusable full-screen widget on the ``rain`` CSS layer
(below the ``default`` layer every UI widget lives on) painting an
opaque near-black background with cmatrix-style streams. Opaque
foreground panels occlude it completely — rain shows only in empty
terminal regions and can never overwrite, distort, or compete with
UI text (readability is protected by construction, not by careful
placement). Earlier panel-space injection (V2.4 Phase 2) was removed
in this refinement for exactly that reason.

``RainState`` is a pure deterministic model (injectable seed,
explicit resize, precomputed style gradients with shared ``Style``
objects — no per-frame style allocation) so it is unit-testable
without a Pilot and cheap on a CPU-only laptop. The gradient is
exponential: only the single leading cell of each stream (and rare
highlight cells) is bright electric green; most of each trail is
subdued dark green fading to the background, with occasional teal
cells for depth. Every style carries an explicit opaque ``#080B09``
background: no cell is ever transparent, so no terminal wallpaper
can show through. The visible screen's widget owns the single
animation timer; covered screens pause on suspend (Textual keeps
their pumps alive), the user can pause with ``r``, and timers stop
on unmount.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from rich.segment import Segment
from rich.style import Style
from textual.events import Resize
from textual.strip import Strip
from textual.widget import Widget

from src.visualizer.theme import PALETTE

# Single-cell ASCII only: every glyph must occupy exactly one terminal
# cell or strip cell-length accounting (and hence all layout) breaks.
RAIN_CHARSET = "01<>{}[]#$%&*+-=;:."

_BG = PALETTE["background"]            # #080B09
_ELECTRIC = PALETTE["electric_green"]  # #00FF41
_TEAL = PALETTE["neon_teal"]           # #00CFA6


def _gradient(fg_hex: str, stops: int = 16) -> tuple[str, ...]:
    """Exponential RGB fade from ``fg_hex`` to the background, head→tail.

    The ``**2.2`` falloff keeps only the leading edge bright: most of
    each trail is subdued dark green (cinematic depth without a
    uniformly bright screen), while the head — a single cell per
    stream — carries the full electric green.
    """
    fg = tuple(int(fg_hex[i:i + 2], 16) for i in (1, 3, 5))
    bg = tuple(int(_BG[i:i + 2], 16) for i in (1, 3, 5))
    out = []
    for i in range(stops):
        t = i / (stops - 1) if stops > 1 else 0.0
        factor = (1.0 - t) ** 2.2
        rgb = tuple(round(bg[c] + (fg[c] - bg[c]) * factor) for c in range(3))
        out.append("#{:02X}{:02X}{:02X}".format(*rgb))
    return tuple(out)


GREEN_GRADIENT = _gradient(_ELECTRIC)
TEAL_GRADIENT = _gradient(_TEAL)

# Shared, precomputed styles: creating Styles per cell per frame is
# avoided entirely — streams reference these singletons. Every style
# carries an explicit opaque background.
_STYLE_HEAD = Style(color=_ELECTRIC, bgcolor=_BG, bold=True)
_GREEN_STYLES = tuple(Style(color=hx, bgcolor=_BG) for hx in GREEN_GRADIENT)
_TEAL_STYLES = tuple(Style(color=hx, bgcolor=_BG) for hx in TEAL_GRADIENT)
_STYLE_SPACE = Style(bgcolor=_BG)

MAX_FPS = 12.0
DEFAULT_FPS = 10.0

# V2.5.1 density tuning: ~65% of columns carry streams, spread evenly
# across the width. Inactive columns repeat with period 20 (7 of every
# 20 columns, never two adjacent), so the reduction is uniform at any
# terminal width and resize-safe (activation depends only on x).
ACTIVE_FRACTION = 0.65
_INACTIVE_RESIDUES = frozenset((2, 5, 8, 11, 14, 17, 19))


def is_active_column(x: int) -> bool:
    """True if column ``x`` carries a stream (V2.5.1 density mask)."""
    return (x % 20) not in _INACTIVE_RESIDUES


def active_column_count(width: int) -> int:
    return sum(1 for x in range(max(0, int(width))) if is_active_column(x))


def _validate_fps(fps: float) -> float:
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rain fps must be a number, got {fps!r}") from exc
    if not 0.0 < value <= MAX_FPS:
        raise ValueError(f"rain fps must be in (0, {MAX_FPS}], got {value!r}")
    return value


@dataclass
class RainColumn:
    """One vertical stream: falls, passes, idles, then respawns."""

    x: int
    head: float  # float row of the leading cell; may be above the top
    speed: float  # cells per tick
    length: int  # trail length in cells
    chars: list[str] = field(default_factory=list)
    styles: list[Style] = field(default_factory=list)
    idle: int = 0  # frames remaining before this column respawns


class RainState:
    """Deterministic dense-stream animation state (pure model).

    There is one column per active ``x`` (~65% of columns, evenly
    spaced — see ``is_active_column``; V2.5.1 density tuning):
    columns move independently with randomized lengths, speeds and
    short idle gaps between streams, and trail characters shimmer
    while falling. All randomness flows from one seeded RNG in tick
    order, so identical seed + size + tick count ⇒ identical state.
    """

    def __init__(self, width: int = 0, height: int = 0, *, seed=None,
                 charset: str = RAIN_CHARSET):
        self.width = max(0, int(width))
        self.height = max(0, int(height))
        self.charset = charset or RAIN_CHARSET
        self._rng = random.Random(seed)
        self.frame = 0
        self.columns: list[RainColumn] = []
        self._cells_cache: dict[tuple[int, int], tuple[str, Style]] | None = None
        self._rows_cache: dict[int, dict[int, tuple[str, Style]]] | None = None
        self._populate_from(0)

    # -- population ---------------------------------------------------

    def _length_range(self) -> tuple[int, int]:
        # Streams comparable to or longer than the screen height (as
        # in cmatrix) keep columns saturated with glyphs for much of
        # each cycle instead of brief short trails.
        if self.height < 4:
            return (1, 6)
        return (max(2, self.height // 2), min(80, max(4, 2 * self.height)))

    def _make_stream(self, x: int, *, staggered: bool) -> RainColumn:
        lo, hi = self._length_range()
        length = self._rng.randint(lo, hi)
        chars = [self._rng.choice(self.charset) for _ in range(length)]
        # Gradient spans the visible screen height so a stream longer
        # than the screen still fades fully from head to tail on it.
        span = max(1, min(length, self.height)) if self.height > 0 else length
        styles: list[Style] = []
        for i in range(length):
            if i == 0:
                styles.append(_STYLE_HEAD)
                continue
            bucket = min(15, int(i / span * 16))
            roll = self._rng.random()
            if roll < 0.05:  # occasional teal depth
                styles.append(_TEAL_STYLES[bucket])
            elif roll < 0.08:  # rare bright highlight in the trail
                styles.append(_STYLE_HEAD)
            else:
                styles.append(_GREEN_STYLES[bucket])
        speed = self._rng.choice((1.0, 1.0, 1.0, 1.0, 2.0))
        idle = 0
        if staggered:
            head = self._rng.uniform(-length, max(0, self.height))
            if self._rng.random() < 0.10:  # a few columns start idle
                idle = self._rng.randint(1, 12)
        else:
            head = float(-self._rng.randint(0, length))
        return RainColumn(x=x, head=head, speed=speed, length=length,
                          chars=chars, styles=styles, idle=idle)

    def _respawn(self, col: RainColumn) -> None:
        fresh = self._make_stream(col.x, staggered=False)
        col.head, col.speed = fresh.head, fresh.speed
        col.length, col.chars = fresh.length, fresh.chars
        col.styles, col.idle = fresh.styles, 0

    def _populate_from(self, start_x: int) -> None:
        for x in range(start_x, self.width):
            if is_active_column(x):
                self.columns.append(self._make_stream(x, staggered=True))

    # -- lifecycle ------------------------------------------------------

    def resize(self, width: int, height: int) -> None:
        width = max(0, int(width))
        height = max(0, int(height))
        if width == self.width and height == self.height:
            return  # no-op: every stacked screen reports the same resize
        old_width = self.width
        self.width, self.height = width, height
        self.columns = [c for c in self.columns if c.x < width]
        if width > old_width:
            self._populate_from(old_width)
        self._cells_cache = None
        self._rows_cache = None

    def tick(self) -> None:
        self.frame += 1
        rng = self._rng
        for col in self.columns:
            if col.idle > 0:
                col.idle -= 1
                if col.idle == 0:
                    self._respawn(col)
                continue
            col.head += col.speed
            # cmatrix shimmer: trail glyphs mutate while falling.
            if col.chars and rng.random() < 0.25:
                col.chars[rng.randrange(len(col.chars))] = rng.choice(self.charset)
            if col.head - col.length > self.height:
                col.idle = rng.randint(1, 6)
        self._cells_cache = None
        self._rows_cache = None

    # -- queries --------------------------------------------------------

    def cells(self) -> dict[tuple[int, int], tuple[str, Style]]:
        """Active cells as ``{(x, y): (char, style)}`` in state coords."""
        if self._cells_cache is None:
            cells: dict[tuple[int, int], tuple[str, Style]] = {}
            rows: dict[int, dict[int, tuple[str, Style]]] = {}
            for col in self.columns:
                if col.idle > 0 or not 0 <= col.x < self.width:
                    continue
                head_row = math.floor(col.head)
                for i, (ch, style) in enumerate(zip(col.chars, col.styles)):
                    y = head_row - i
                    if 0 <= y < self.height:
                        value = (ch, style)
                        cells[(col.x, y)] = value
                        rows.setdefault(y, {})[col.x] = value
            self._cells_cache = cells
            self._rows_cache = rows
        return self._cells_cache

    def _rows(self) -> dict[int, dict[int, tuple[str, Style]]]:
        self.cells()  # builds both caches
        assert self._rows_cache is not None
        return self._rows_cache

    def snapshot(self) -> tuple:
        """Comparable snapshot for deterministic tests."""
        return (
            self.width, self.height, self.frame,
            tuple(sorted(
                (x, y, ch,
                 style.color.triplet if style.color else None, style.bold)
                for (x, y), (ch, style) in self.cells().items()
            )),
        )

    def active_in_rect(self, x0: int, y0: int, width: int, height: int):
        """Active cells inside a rect, keyed by rect-relative offsets."""
        if width <= 0 or height <= 0:
            return {}
        rows = self._rows()
        out: dict[tuple[int, int], tuple[str, Style]] = {}
        for y in range(y0, y0 + height):
            for x, value in rows.get(y, {}).items():
                if x0 <= x < x0 + width:
                    out[(x - x0, y - y0)] = value
        return out

    def coverage(self) -> float:
        """Fraction of state cells currently showing a rain glyph."""
        total = self.width * self.height
        return len(self.cells()) / total if total else 0.0

    def row_segments(self, y: int, width: int | None = None) -> Strip:
        """One screen row as run-length-grouped segments (exact width)."""
        width = self.width if width is None else max(0, int(width))
        if width <= 0:
            return Strip()
        row = self._rows().get(y, {}) if 0 <= y < self.height else {}
        segments: list[Segment] = []
        run_chars: list[str] = []
        run_style: Style | None = None

        def flush() -> None:
            if run_chars and run_style is not None:
                segments.append(Segment("".join(run_chars), run_style))

        for x in range(width):
            cell = row.get(x)
            ch, style = cell if cell is not None else (" ", _STYLE_SPACE)
            if run_style is not None and style == run_style:
                run_chars.append(ch)
            else:
                flush()
                run_chars, run_style = [ch], style
        flush()
        return Strip(segments)


class MatrixRain(Widget):
    """Full-screen opaque rain background on the ``rain`` layer.

    Owns the animation timer for the shared ``RainState``. Only the
    visible screen's rain widget ticks: suspension (a covered screen
    keeps its message pump alive in Textual 8.2.8) and the user
    toggle both pause the timer via ``Timer.pause()``.
    """

    CAN_FOCUS = False

    def __init__(self, state: RainState | None = None,
                 fps: float = DEFAULT_FPS, *, enabled: bool = True,
                 user_paused: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._state = state
        self._fps = _validate_fps(fps)
        self._enabled = bool(enabled) and state is not None
        self._user_paused = bool(user_paused)
        self._suspended = False
        self._timer = None

    # -- state accessors --------------------------------------------------

    @property
    def state(self) -> RainState | None:
        return self._state

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def is_effectively_paused(self) -> bool:
        return (not self._enabled) or self._user_paused or self._suspended

    def _sync_timer(self) -> None:
        if self._timer is None:
            return
        if self.is_effectively_paused:
            self._timer.pause()
        else:
            self._timer.resume()

    def set_enabled(self, value: bool) -> None:
        self._enabled = bool(value) and self._state is not None
        self._sync_timer()
        self.refresh(layout=False)

    def set_user_paused(self, value: bool) -> None:
        self._user_paused = bool(value)
        self._sync_timer()

    def set_suspended(self, value: bool) -> None:
        self._suspended = bool(value)
        self._sync_timer()

    # -- lifecycle ----------------------------------------------------------

    def on_mount(self) -> None:
        self._timer = self.set_interval(
            1.0 / self._fps, self._tick,
            name="matrix-rain", pause=self.is_effectively_paused,
        )

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def on_resize(self, event: Resize) -> None:
        if self._state is not None:
            self._state.resize(event.size.width, event.size.height)
        self.refresh(layout=False)

    def _tick(self) -> None:
        # Background only: foreground widgets render independently
        # and are never repainted by the rain timer.
        if self._state is None or self.is_effectively_paused:
            return
        self._state.tick()
        self.refresh(layout=False)

    # -- rendering ------------------------------------------------------------

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        if width <= 0:
            return Strip()
        if self._state is None or not self._enabled:
            return Strip.blank(width, _STYLE_SPACE)
        # Screen-visible row: region.y tracks the screen scroll offset.
        abs_y = self.region.y + y
        return self._state.row_segments(abs_y, width)


class RainScreenMixin:
    """Compose/pause plumbing shared by every rain-bearing screen."""

    def _matrix_rain_widget(self) -> MatrixRain | None:
        try:
            app = self.app
        except Exception:  # noqa: BLE001 - unattached screen (unit tests)
            return None
        state = getattr(app, "_rain_state", None)
        if state is None:
            return None
        return MatrixRain(
            state,
            fps=getattr(app, "_rain_fps", DEFAULT_FPS),
            enabled=True,
            user_paused=bool(getattr(app, "_rain_paused", False)),
            id="matrix-rain",
        )

    def _set_rain_suspended(self, value: bool) -> None:
        try:
            widget = self.query_one("#matrix-rain", MatrixRain)
        except Exception:  # noqa: BLE001 - rain disabled / not composed
            return
        widget.set_suspended(value)

    def on_screen_suspend(self, event) -> None:
        self._set_rain_suspended(True)

    def on_screen_resume(self, event) -> None:
        self._set_rain_suspended(False)


__all__ = [
    "RAIN_CHARSET",
    "GREEN_GRADIENT",
    "TEAL_GRADIENT",
    "MAX_FPS",
    "DEFAULT_FPS",
    "ACTIVE_FRACTION",
    "is_active_column",
    "active_column_count",
    "RainColumn",
    "RainState",
    "MatrixRain",
    "RainScreenMixin",
]
