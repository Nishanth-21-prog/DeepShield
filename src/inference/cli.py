"""Command-line demonstration over the frozen inference stack (Phase 6.5).

Usage (from the repository root)::

    .venv/bin/python -m src.inference.cli --input sample_flows.csv
    .venv/bin/python -m src.inference.cli --input sample_flows.csv \\
        --output results.csv --chunk-size 10000 --top-k 3

There is no packaging metadata in this project, so there is deliberately
no console-script entry point; the module invocation above is the
supported launch command (mirroring ``src/visualizer/cli.py``). Importing
this module loads nothing heavy: ``argparse`` runs first and the model /
preprocessing / streaming stacks are imported lazily inside :func:`main`,
only after argument parsing and input preflight succeed.

Safety properties:

* No CLI option can override the frozen-model identity, checkpoint,
  config, metadata, or preprocessing-parameter locations. Production
  loading always goes through ``FrozenDetector.load()`` and
  ``RawRecordTransformer.load()`` with their pinned expectations.
  ``detector_loader``/``transformer_loader`` parameters on :func:`main`
  are an internal test seam (synthetic suites inject prebuilt objects);
  they are not exposed as CLI arguments.
* Input existence/regular-file status, output/input aliasing, existing
  output paths (never overwritten or truncated; exclusive creation),
  and chunk/top-k positivity are preflight-checked **before** any model
  artifact is loaded.
* The output file is created only after authoritative CSV header
  validation has succeeded (i.e. on the first yielded batch, or after
  clean exhaustion of a header-only file). Results are streamed one
  bounded chunk at a time; see :mod:`src.inference.csv_streaming` for
  the streaming contract.
* On a mid-stream failure the process exits ``1``, any already-written
  output rows are preserved, a ``PARTIAL OUTPUT`` warning goes to
  stderr, and no success summary is printed.

``confidence`` values shown and exported are predicted-class
probabilities from the frozen booster under the column name
``confidence_uncalibrated``. They are **not calibrated** probabilities.
An "attack-class prediction" is a model prediction, not a confirmed
attack; a "BENIGN prediction" is not proof that traffic is safe.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from src.inference import config as cfg

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.inference.detection import DetectionResult
    from src.inference.predictor import FrozenDetector
    from src.inference.preprocessing import RawRecordTransformer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-shield-inference",
        description=(
            "DeepShield offline inference over an unlabeled network-flow "
            "CSV using the frozen LightGBM model. Predictions are model "
            "outputs (confidence is uncalibrated), not confirmed attacks."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        metavar="PATH",
        help="Unlabeled CSV with exactly the 65 retained or 78 raw features.",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=None,
        help=(
            "Export results to this new file (streamed incrementally; "
            "must not already exist). Omit to print detections to stdout."
        ),
    )
    parser.add_argument(
        "--format",
        choices=("csv", "jsonl"),
        default="csv",
        help="Export format when --output is given (default: csv).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=cfg.DEFAULT_CHUNK_SIZE,
        metavar="N",
        help=f"Rows processed per batch (default: {cfg.DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=cfg.DEFAULT_TOP_K,
        metavar="K",
        help=f"Top-k class predictions per row (default: {cfg.DEFAULT_TOP_K}).",
    )
    return parser


def _csv_header_columns(top_k: int) -> list[str]:
    columns = [
        "row_index",
        "predicted_class",
        "predicted_class_index",
        "is_benign",
        "is_attack_prediction",
        "confidence_uncalibrated",
        "benign_probability",
        "attack_probability",
    ]
    for i in range(1, top_k + 1):
        columns.append(f"top{i}_class")
        columns.append(f"top{i}_probability")
    columns.extend(["model_experiment", "best_iteration", "checkpoint_sha256"])
    return columns


def _csv_row(row_index: int, result: "DetectionResult") -> list:
    row: list = [
        row_index,
        result.predicted_class_name,
        result.predicted_class_index,
        str(bool(result.is_benign_prediction)).lower(),
        str(bool(result.is_attack_prediction)).lower(),
        result.confidence,
        result.benign_probability,
        result.attack_probability,
    ]
    for top in result.top_predictions:
        row.append(top.class_name)
        row.append(top.probability)
    row.extend(
        [result.model_experiment, result.best_iteration, result.checkpoint_sha256]
    )
    return row


def _format_line(row_index: int, result: "DetectionResult") -> str:
    kind = (
        "BENIGN prediction"
        if result.is_benign_prediction
        else "attack-class prediction"
    )
    tops = ", ".join(
        f"{top.class_name}={top.probability:.6g}" for top in result.top_predictions
    )
    line = (
        f"row {row_index}: {result.predicted_class_name} "
        f"(class {result.predicted_class_index}, {kind}) "
        f"confidence_uncalibrated={result.confidence:.6g} "
        f"benign_probability={result.benign_probability:.6g} "
        f"attack_probability={result.attack_probability:.6g}"
    )
    if tops:
        line += f" top_k: {tops}"
    return line


def _print_summary(
    *,
    total_rows: int,
    benign_count: int,
    attack_count: int,
    per_class: dict[str, int],
    detector: "FrozenDetector",
    stream,
) -> None:
    print(f"Processed {total_rows} row(s).", file=stream)
    print(f"BENIGN predictions: {benign_count}", file=stream)
    print(f"Attack-class predictions: {attack_count}", file=stream)
    print("Per-class prediction counts:", file=stream)
    for class_name, count in per_class.items():
        print(f"  {class_name}: {count}", file=stream)
    print(f"Model experiment: {detector.experiment}", file=stream)
    print(f"Best iteration: {detector.best_iteration}", file=stream)
    print(f"Checkpoint SHA-256: {detector.checkpoint_sha256}", file=stream)
    print(
        "Note: confidence is the uncalibrated predicted-class probability; "
        "predictions are model outputs, not confirmed attacks or proof of safety.",
        file=stream,
    )


def main(
    argv=None,
    *,
    detector_loader=None,
    transformer_loader=None,
) -> int:
    """Run offline CLI inference. Returns a process exit code.

    ``detector_loader``/``transformer_loader`` are internal synthetic-test
    seams returning prebuilt objects; production defaults call the pinned
    fail-closed ``FrozenDetector.load()`` / ``RawRecordTransformer.load()``.
    They are never selectable from the command line.
    """
    args = build_parser().parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None

    # Preflight: fail before loading any model artifact.
    if not input_path.exists():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 1
    if not input_path.is_file():
        print(f"error: input is not a regular file: {input_path}", file=sys.stderr)
        return 1
    if args.chunk_size < 1:
        print(
            f"error: --chunk-size must be a positive integer, got {args.chunk_size}",
            file=sys.stderr,
        )
        return 1
    if args.top_k < 0:
        print(f"error: --top-k must be non-negative, got {args.top_k}", file=sys.stderr)
        return 1
    if output_path is not None:
        if output_path.resolve() == input_path.resolve():
            print(
                "error: --output must not be the same file as --input",
                file=sys.stderr,
            )
            return 1
        if output_path.exists() or output_path.is_symlink():
            print(
                f"error: output file already exists (refusing to overwrite): "
                f"{output_path}",
                file=sys.stderr,
            )
            return 1

    # Lazy imports: --help and preflight failures stay light.
    if detector_loader is None:
        from src.inference.predictor import FrozenDetector

        def detector_loader() -> "FrozenDetector":  # noqa: F811
            return FrozenDetector.load()

    if transformer_loader is None:
        from src.inference.preprocessing import RawRecordTransformer

        def transformer_loader() -> "RawRecordTransformer":  # noqa: F811
            return RawRecordTransformer.load()

    from src.inference.csv_streaming import iter_detect_csv

    total_rows = 0
    benign_count = 0
    attack_count = 0
    output_started = False
    out_fh = None
    csv_writer = None
    iterator = None
    per_class: dict[str, int] = {}
    detector = None
    try:
        detector = detector_loader()
        transformer = transformer_loader()
        for class_name in detector.class_names:
            per_class[str(class_name)] = 0

        iterator = iter_detect_csv(
            input_path,
            detector=detector,
            transformer=transformer,
            chunk_size=args.chunk_size,
            top_k=args.top_k,
        )

        if output_path is None:
            print(
                "DeepShield offline inference: confidence values are "
                "uncalibrated predicted-class probabilities."
            )

        for first_row_index, batch in iterator:
            if output_path is not None and out_fh is None:
                # Header validation has succeeded by definition once a
                # batch is yielded. Exclusive creation: never truncate.
                out_fh = open(
                    output_path, "x", newline="", encoding="utf-8", buffering=1
                )
                output_started = True
                if args.format == "csv":
                    csv_writer = csv.writer(out_fh)
                    csv_writer.writerow(_csv_header_columns(args.top_k))

            for offset, result in enumerate(batch):
                row_index = first_row_index + offset
                total_rows += 1
                if result.is_benign_prediction:
                    benign_count += 1
                else:
                    attack_count += 1
                per_class[result.predicted_class_name] = (
                    per_class.get(result.predicted_class_name, 0) + 1
                )

                if output_path is None:
                    print(_format_line(row_index, result))
                elif args.format == "csv":
                    csv_writer.writerow(_csv_row(row_index, result))
                else:
                    record = {"row_index": row_index, **result.to_dict()}
                    out_fh.write(json.dumps(record) + "\n")

            if output_path is not None:
                out_fh.flush()
                print(f"processed {total_rows} rows", file=sys.stderr)

        if output_path is not None and out_fh is None:
            # Header-only input: header validation succeeded (clean
            # exhaustion with zero batches), so create a valid export
            # containing just the expected CSV header (or empty JSONL).
            out_fh = open(
                output_path, "x", newline="", encoding="utf-8", buffering=1
            )
            output_started = True
            if args.format == "csv":
                csv_writer = csv.writer(out_fh)
                csv_writer.writerow(_csv_header_columns(args.top_k))

        summary_stream = sys.stdout if output_path is None else sys.stderr
        _print_summary(
            total_rows=total_rows,
            benign_count=benign_count,
            attack_count=attack_count,
            per_class=per_class,
            detector=detector,
            stream=summary_stream,
        )
        return 0
    except Exception as exc:  # fail closed: report, never claim success
        print(f"error: {exc}", file=sys.stderr)
        if output_started or total_rows:
            if output_path is not None:
                print(
                    f"PARTIAL OUTPUT: {total_rows} completed row(s) were "
                    f"written to {output_path}; processing did not complete.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"PARTIAL OUTPUT: {total_rows} completed row(s) were "
                    "printed above; processing did not complete.",
                    file=sys.stderr,
                )
        return 1
    finally:
        if iterator is not None:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        if out_fh is not None:
            out_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
