"""Command-line entry point for the DeepShield MATRIX Visualizer.

Usage (from the repository root, inside Kitty for the full experience)::

    .venv/bin/python -m src.visualizer.cli [--version]

There is no packaging metadata in this project, so there is deliberately
no console-script entry point; the module invocation above is the
supported launch command. Importing this module loads nothing heavy and
never touches the checkpoint or any dataset — the Textual app (and with
it model verification) starts only after argument parsing succeeds and
the user launches interactively.

No dataset-path, model-override, training, or evaluation options exist:
the visualizer is pinned to the frozen Experiment 1 model and the
validation split by the V1 foundation.
"""

import argparse
import threading

VERSION = "2.5.0"


def _start_lightgbm_warmup() -> None:
    """Import LightGBM on a daemon thread, overlapping Textual startup.

    Measured bottleneck (2026-12-13): ``import lightgbm`` ~1.2s vs
    checkpoint SHA-256 ~0.02s and booster load ~0.05s (warm cache).
    Importing is not verification: the boot worker still performs the
    full fail-closed SHA-256/config/metadata verification before any
    inference is allowed, and the dashboard cannot enter READY earlier.
    Warm-up failures are ignored here — the real import in the worker
    will surface any genuine error on the boot screen.
    """

    def _warm():
        try:
            import lightgbm  # noqa: F401
        except Exception:  # noqa: BLE001 - real path reports failures
            pass

    threading.Thread(target=_warm, name="lightgbm-warmup", daemon=True).start()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-shield-visualizer",
        description=(
            "DeepShield MATRIX Visualizer (V2.5): full-screen terminal "
            "interface over the frozen LightGBM Experiment 1 model, "
            "offline validation inference only."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the visualizer version and exit.",
    )
    parser.add_argument(
        "--no-rain",
        action="store_true",
        help="Disable the Matrix digital-rain background "
             "(reduced-motion / plain-theme fallback).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"DeepShield MATRIX Visualizer {VERSION}")
        return 0
    _start_lightgbm_warmup()
    # Lazy import: textual/app stack loads only on interactive launch.
    from src.visualizer.app import DeepShieldApp

    app = DeepShieldApp(enable_rain=not args.no_rain)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["VERSION", "build_parser", "main"]
