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

VERSION = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-shield-visualizer",
        description=(
            "DeepShield MATRIX Visualizer (V2.1): full-screen terminal "
            "interface over the frozen LightGBM Experiment 1 model, "
            "offline validation inference only."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the visualizer version and exit.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"DeepShield MATRIX Visualizer {VERSION}")
        return 0
    # Lazy import: textual/app stack loads only on interactive launch.
    from src.visualizer.app import DeepShieldApp

    app = DeepShieldApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["VERSION", "build_parser", "main"]
