"""MATRIX-inspired theme tokens for the DeepShield visualizer (V2.1).

Restrained dark palette — no neon green, no glow. Consumed as Textual CSS
by ``app.py``; tokens are also importable for Rich styling in widgets.
"""

PALETTE = {
    "background": "#080B09",
    "panel_background": "#0B100C",
    "primary_green": "#87A88B",
    "secondary_green": "#52765A",
    "muted_green": "#354D3A",
    "highlight": "#B2C8B0",
    "attack_red": "#C65B5B",
    "warning_amber": "#C6A568",
    "border": "#26392B",
    "text": "#87A88B",
    "dim_text": "#52765A",
}

CSS = """
Screen {
    background: #080B09;
    color: #87A88B;
}
.panel {
    border: solid #26392B;
    background: #0B100C;
    padding: 1 2;
    margin: 1 2;
}
.title {
    text-style: bold;
    color: #B2C8B0;
}
.heading {
    text-style: bold;
    color: #B2C8B0;
}
.dim {
    color: #7E9A84;
}
VerticalScroll {
    background: #080B09;
}
HorizontalScroll {
    background: #080B09;
}
.muted {
    color: #354D3A;
}
.alert {
    color: #C65B5B;
    text-style: bold;
}
.warning {
    color: #C6A568;
}
.ok {
    color: #87A88B;
}
Header, Footer {
    background: #0B100C;
    color: #52765A;
}
"""

__all__ = ["PALETTE", "CSS"]
