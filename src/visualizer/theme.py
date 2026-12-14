"""CMATRIX-inspired theme tokens for the DeepShield visualizer (V2.5).

Palette roles (applied consistently, not indiscriminately):
electric green / neon teal for headings and important values, cyber
blue for technical information, amber for warnings, alert red for
intrusions, and a readable neutral grey-green-white for normal text.
Consumed as Textual CSS by ``app.py``; tokens are also importable for
Rich styling in widgets.
"""

PALETTE = {
    "background": "#080B09",
    "panel_background": "#0B100C",
    "electric_green": "#00FF41",
    "neon_teal": "#00CFA6",
    "cyber_blue": "#39A9FF",
    "amber": "#FFD166",
    "alert_red": "#FF4545",
    "primary_text": "#C5D2C7",
    "muted_text": "#789080",
    # Compatibility aliases for keys older formatter code refers to.
    "primary_green": "#00FF41",
    "secondary_green": "#00CFA6",
    "muted_green": "#789080",
    "highlight": "#00CFA6",
    "attack_red": "#FF4545",
    "warning_amber": "#FFD166",
    "border": "#789080",
    "text": "#C5D2C7",
    "dim_text": "#789080",
}

CSS = """
Screen {
    layers: rain default;
    background: #080B09;
    color: #C5D2C7;
}
#matrix-rain {
    layer: rain;
    width: 100%;
    height: 100%;
    background: #080B09;
}
.panel {
    border: solid #789080;
    background: #0B100C;
    padding: 1 2;
    margin: 1 2;
}
.title {
    text-style: bold;
    color: #00FF41;
}
.heading {
    text-style: bold;
    color: #00CFA6;
}
.dim {
    color: #789080;
}
VerticalScroll {
    background: #080B09;
}
HorizontalScroll {
    background: #080B09;
}
.muted {
    color: #789080;
}
.alert {
    color: #FF4545;
    text-style: bold;
}
.warning {
    color: #FFD166;
}
.ok {
    color: #00FF41;
}
Header {
    background: #0B100C;
    color: #00CFA6;
}
Footer {
    background: #0B100C;
    color: #39A9FF;
}
"""

__all__ = ["PALETTE", "CSS"]
