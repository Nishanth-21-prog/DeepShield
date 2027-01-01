"""Alert management CLI (Phase 7.4): ingest, init, list, get, count.

Usage (from the repository root)::

    .venv/bin/python -m src.alerts.cli ingest --input flows.csv \\
        --db alerts.db --source-id run-1 --chunk-size 10000 --top-k 3
    .venv/bin/python -m src.alerts.cli init --db alerts.db
    .venv/bin/python -m src.alerts.cli list --db alerts.db \\
        --source-id run-1 --class Bot --limit 100
    .venv/bin/python -m src.alerts.cli get --db alerts.db --alert-id <uuid4-hex>
    .venv/bin/python -m src.alerts.cli count --db alerts.db --severity medium

There is no packaging metadata in this project, so there is deliberately
no console-script entry point; the module invocation above is the
supported launch command (mirroring ``src.inference.cli``). Importing
this module loads nothing heavy: ``argparse`` runs first and the
model / preprocessing / streaming stacks are imported lazily inside
:func:`main`, only for ``ingest`` and only after argument parsing and
path preflight succeed. Management commands (``init``/``list``/
``get``/``count``) never load LightGBM, a model checkpoint,
preprocessing parameters, or the inference streaming stack.
(Importing this module imports ``src.inference.config`` constants,
which loads the lightweight ``src.inference.predictor`` module via
that package's ``__init__``; no model is loaded.)

Safety properties:

* No CLI option can override the frozen-model identity, checkpoint,
  config, metadata, or preprocessing-parameter locations. Production
  loading always goes through ``FrozenDetector.load()`` and
  ``RawRecordTransformer.load()`` with their pinned expectations.
  ``detector_loader``/``transformer_loader``/``store_factory``/
  ``alert_id_factory`` parameters on :func:`main` are internal test
  seams; they are not CLI arguments.
* ``ingest`` preflights input/database paths, ``--source-id``, and
  the lower/global bounds of ``--chunk-size``/``--top-k`` **before**
  any model artifact is loaded. The ``top_k`` class-count bound and
  the ``chunk_size`` transformer-cap bound are validated immediately
  after loading and before the store is opened, so neither hash
  failures nor bound failures create a database side effect.
* Ingestion streams one bounded chunk at a time through the Phase
  7.4 streaming library (Phase 7.2 conversion, Phase 7.3 storage),
  reports per-batch progress to stderr, and prints a success
  summary only on complete success. On mid-stream failure it exits
  ``1``, reports ``PARTIAL INGESTION`` with the committed-batch
  counts, and previously committed batches remain in the store.
  Re-ingesting with freshly generated alert IDs inserts new alerts
  again (``--source-id`` is a grouping label, not a dedup key);
  ingestion is not claimed idempotent.
* ``list``/``get``/``count`` require an existing database file (they
  never create one); ``init`` creates or verifies one. They print
  only projected alert fields -- never the
  stored JSON payload, the full probability vector, top-k lists, or
  raw CSV record contents. Errors go to stderr, contain no
  tracebacks, and inherited store errors carry no payloads or paths.

``confidence_uncalibrated`` values shown are predicted-class
probabilities from the frozen booster. They are **not calibrated**
probabilities. An alert records an attack-class *prediction*, not a
confirmed attack. Severity is the uniform Phase 7.2 policy
(``MEDIUM`` for every alert).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from src.alerts import config as alert_cfg
from src.alerts.model import _validate_source_id
from src.alerts.severity import Severity
from src.alerts.storage import config as store_cfg
from src.inference import config as inference_cfg

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.alerts.model import SecurityAlert
    from src.alerts.storage.store import AlertStore

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Defence-in-depth for ingest only: exact resolved-path refusal for the
# project's protected artifacts. Comparison only -- these files are
# never opened, read, hashed, or parsed by this CLI. (They would also
# fail the unlabeled-CSV header contract, but refusing up front keeps
# the operator from pointing the tool at them at all.)
_PROTECTED_INPUT_PATHS = (
    _PROJECT_ROOT / "data/processed/splits/test.csv",
    _PROJECT_ROOT / "data/processed/splits/split_assignments.npz",
    _PROJECT_ROOT / "data/processed/conflict_free_dataset.csv",
)

_EFFECTIVE_MAX_CHUNK = min(
    inference_cfg.MAX_BATCH_ROWS,
    alert_cfg.MAX_ALERT_BATCH_ROWS,
    store_cfg.MAX_STORE_BATCH_ROWS,
)


def _parse_utc_datetime(value: str) -> datetime:
    """argparse type: ISO-8601, timezone-aware, UTC (zero offset)."""
    text = value.strip()
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid ISO-8601 datetime {value!r}: expected e.g. 2027-01-01T12:00:00Z"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f"datetime {value!r} must be timezone-aware (UTC, ending in 'Z' or '+00:00')"
        )
    if parsed.utcoffset() != timedelta(0):
        raise argparse.ArgumentTypeError(
            f"datetime {value!r} must be UTC (zero offset)"
        )
    return parsed.astimezone(timezone.utc)


def _add_query_filters(parser: argparse.ArgumentParser, *, paginated: bool) -> None:
    parser.add_argument(
        "--source-id",
        metavar="ID",
        default=None,
        help="Only alerts with this source_id.",
    )
    parser.add_argument(
        "--severity",
        choices=[member.value for member in Severity],
        default=None,
        help="Only alerts with this severity (v1 policy: medium).",
    )
    parser.add_argument(
        "--class",
        dest="predicted_class_name",
        metavar="NAME",
        default=None,
        help="Only alerts predicted as this class (exact, case-sensitive).",
    )
    parser.add_argument(
        "--after",
        dest="created_after",
        type=_parse_utc_datetime,
        metavar="ISO",
        default=None,
        help="Only alerts created at or after this UTC datetime (inclusive).",
    )
    parser.add_argument(
        "--before",
        dest="created_before",
        type=_parse_utc_datetime,
        metavar="ISO",
        default=None,
        help="Only alerts created before this UTC datetime (exclusive).",
    )
    if paginated:
        parser.add_argument(
            "--limit",
            type=int,
            default=store_cfg.DEFAULT_QUERY_LIMIT,
            metavar="N",
            help=f"Maximum alerts to list (default: {store_cfg.DEFAULT_QUERY_LIMIT}).",
        )
        parser.add_argument(
            "--offset",
            type=int,
            default=0,
            metavar="N",
            help="Alerts to skip (default: 0).",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-shield-alerts",
        description=(
            "DeepShield alert management over a local SQLite alert store: "
            "stream unlabeled CSVs through the frozen model into alerts "
            "(ingest), initialize/verify a store (init), or inspect stored "
            "alerts (list/get/count). Confidence is uncalibrated; alerts "
            "record attack-class predictions, not confirmed attacks."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser(
        "ingest",
        help="Stream an unlabeled CSV through the frozen model into the alert store.",
        description=(
            "Stream an unlabeled CSV (exactly the 65 retained or 78 raw "
            "features) through the frozen model, convert attack-class "
            "predictions (BENIGN suppressed) to alerts under --source-id, "
            "and persist them to the SQLite store one batch at a time."
        ),
    )
    ingest.add_argument(
        "--input",
        required=True,
        metavar="PATH",
        help="Unlabeled CSV with exactly the 65 retained or 78 raw features.",
    )
    ingest.add_argument(
        "--db",
        required=True,
        metavar="PATH",
        help="SQLite alert store (.db/.sqlite/.sqlite3); created if absent.",
    )
    ingest.add_argument(
        "--source-id",
        required=True,
        metavar="ID",
        help=(
            "Required provenance label stored on every alert of this run "
            "(non-empty, <=128 chars). Grouping/query label only -- not a "
            "dedup key; re-ingesting with fresh alert IDs inserts again."
        ),
    )
    ingest.add_argument(
        "--chunk-size",
        type=int,
        default=inference_cfg.DEFAULT_CHUNK_SIZE,
        metavar="N",
        help=f"Rows processed per batch (default: {inference_cfg.DEFAULT_CHUNK_SIZE}).",
    )
    ingest.add_argument(
        "--top-k",
        type=int,
        default=inference_cfg.DEFAULT_TOP_K,
        metavar="K",
        help=f"Top-k class predictions retained per alert (default: {inference_cfg.DEFAULT_TOP_K}).",
    )

    init = subparsers.add_parser(
        "init",
        help="Initialize a new alert store or verify an existing compatible one.",
    )
    init.add_argument(
        "--db",
        required=True,
        metavar="PATH",
        help="SQLite alert store (.db/.sqlite/.sqlite3); created if absent.",
    )

    listing = subparsers.add_parser(
        "list",
        help="List stored alerts (projected fields only), filtered and paginated.",
    )
    listing.add_argument(
        "--db", required=True, metavar="PATH", help="Existing SQLite alert store."
    )
    _add_query_filters(listing, paginated=True)

    get = subparsers.add_parser(
        "get", help="Show one stored alert (projected fields only) by alert ID."
    )
    get.add_argument(
        "--db", required=True, metavar="PATH", help="Existing SQLite alert store."
    )
    get.add_argument(
        "--alert-id",
        required=True,
        metavar="HEX",
        help="Canonical lowercase UUID4 hex alert ID (32 hex chars, no dashes).",
    )

    count = subparsers.add_parser(
        "count", help="Count stored alerts matching the filters."
    )
    count.add_argument(
        "--db", required=True, metavar="PATH", help="Existing SQLite alert store."
    )
    _add_query_filters(count, paginated=False)

    return parser


def _db_preflight(db_text: str, *, must_exist: bool) -> tuple[Path | None, str | None]:
    """Validate a CLI database path. Returns (path, None) or (None, error)."""
    if db_text == ":memory:":
        return None, "alert database ':memory:' is not allowed for CLI use"
    path = Path(db_text)
    if path.suffix.lower() not in store_cfg.ALLOWED_DB_SUFFIXES:
        return None, (
            "alert database path must end in .db, .sqlite, or .sqlite3 "
            f"(got suffix {path.suffix!r})"
        )
    parent = path.parent if str(path.parent) else Path(".")
    if not parent.exists() or not parent.is_dir():
        return None, "alert database parent directory does not exist"
    if path.is_symlink():
        return None, "refusing to open an alert database through a symlink"
    if path.exists() and not path.is_file():
        return None, "alert database path exists but is not a regular file"
    if must_exist and not path.exists():
        return None, f"alert database not found: {path}"
    return path, None


def _build_query(args, *, paginated: bool):
    from src.alerts.storage.store import AlertQuery

    kwargs: dict = {
        "source_id": args.source_id,
        "severity": Severity(args.severity) if args.severity else None,
        "predicted_class_name": args.predicted_class_name,
        "created_after": args.created_after,
        "created_before": args.created_before,
    }
    if paginated:
        kwargs["limit"] = args.limit
        kwargs["offset"] = args.offset
    return AlertQuery(**kwargs)


def _format_alert(alert: "SecurityAlert") -> str:
    """Projected one-line rendering: never the payload, probability
    vector, top-k list, or any raw record content."""
    created = alert.created_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return (
        f"{alert.alert_id} created_at={created} source_id={alert.source_id} "
        f"class={alert.predicted_class_name}({alert.predicted_class_index}) "
        f"severity={alert.severity.value} "
        f"confidence_uncalibrated={alert.confidence_uncalibrated:.6g} "
        f"benign_probability={alert.benign_probability:.6g} "
        f"attack_probability={alert.attack_probability:.6g} "
        f"source_row_index={alert.source_row_index} "
        f"model_experiment={alert.model_experiment} "
        f"best_iteration={alert.best_iteration} "
        f"checkpoint_sha256={alert.checkpoint_sha256}"
    )


def _print_ingest_summary(*, source_id, total_rows, benign_suppressed, attack_count,
                          inserted, duplicates, batches, detector) -> None:
    print("Ingestion complete.", file=sys.stderr)
    print(f"Source ID: {source_id}", file=sys.stderr)
    print(f"Processed {total_rows} row(s) in {batches} batch(es).", file=sys.stderr)
    print(f"BENIGN predictions suppressed: {benign_suppressed}", file=sys.stderr)
    print(f"Attack-class predictions (alerts submitted): {attack_count}", file=sys.stderr)
    print(f"Alerts inserted: {inserted}", file=sys.stderr)
    print(f"Duplicate alerts skipped: {duplicates}", file=sys.stderr)
    print(f"Model experiment: {detector.experiment}", file=sys.stderr)
    print(f"Best iteration: {detector.best_iteration}", file=sys.stderr)
    print(f"Checkpoint SHA-256: {detector.checkpoint_sha256}", file=sys.stderr)
    print(
        "Note: confidence is the uncalibrated predicted-class probability; "
        "alerts record attack-class predictions, not confirmed attacks. "
        "Re-ingesting with fresh alert IDs inserts new alerts again -- "
        "source_id is a grouping label, not a dedup key.",
        file=sys.stderr,
    )


def _run_ingest(args, *, detector_loader, transformer_loader, store_factory,
                alert_id_factory) -> int:
    input_path = Path(args.input)
    db_path, db_error = _db_preflight(args.db, must_exist=False)
    if db_error is not None or db_path is None:
        print(f"error: {db_error}", file=sys.stderr)
        return 1
    # Preflight: fail before loading any model artifact or database.
    if not input_path.exists():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 1
    if not input_path.is_file():
        print(f"error: input is not a regular file: {input_path}", file=sys.stderr)
        return 1
    protected = {Path(p).resolve() for p in _PROTECTED_INPUT_PATHS}
    if input_path.resolve() in protected:
        print(
            "error: refusing to process a protected project artifact as input",
            file=sys.stderr,
        )
        return 1
    if db_path.resolve() == input_path.resolve():
        print("error: --db must not be the same file as --input", file=sys.stderr)
        return 1
    try:
        validated_source_id = _validate_source_id(args.source_id)
    except ValueError as exc:
        print(f"error: --source-id: {exc}", file=sys.stderr)
        return 1
    if validated_source_id is None:
        print("error: --source-id is required", file=sys.stderr)
        return 1
    if args.chunk_size < 1 or args.chunk_size > _EFFECTIVE_MAX_CHUNK:
        print(
            f"error: --chunk-size must be in [1, {_EFFECTIVE_MAX_CHUNK}], "
            f"got {args.chunk_size}",
            file=sys.stderr,
        )
        return 1
    if args.top_k < 0:
        print(f"error: --top-k must be non-negative, got {args.top_k}", file=sys.stderr)
        return 1

    # Lazy imports: preflight and --help stay light; no model loads here.
    if detector_loader is None:
        from src.inference.predictor import FrozenDetector

        def detector_loader():  # noqa: F811
            return FrozenDetector.load()

        detector_loader = detector_loader  # type: ignore[no-redef]

    if transformer_loader is None:
        from src.inference.preprocessing import RawRecordTransformer

        def transformer_loader():  # noqa: F811
            return RawRecordTransformer.load()

        transformer_loader = transformer_loader  # type: ignore[no-redef]

    from src.alerts.streaming import iter_persist_alert_batches
    from src.inference.csv_streaming import iter_detect_csv

    total_rows = 0
    benign_suppressed = 0
    attack_count = 0
    inserted = 0
    duplicates = 0
    batches = 0
    detections = None
    persisted = None
    store = None
    detector = None
    try:
        detector = detector_loader()
        transformer = transformer_loader()
        # Load-dependent upper bounds (class count, transformer cap) are
        # validated here -- after loading, before the store is opened --
        # so invalid values cannot create or open the database. The
        # streaming layer re-validates authoritatively (defence in depth).
        if args.top_k > len(detector.class_names):
            raise ValueError(
                f"top_k must be in [0, {len(detector.class_names)}], got {args.top_k}."
            )
        effective_chunk_max = min(_EFFECTIVE_MAX_CHUNK, transformer.max_batch_rows)
        if args.chunk_size > effective_chunk_max:
            raise ValueError(
                f"chunk_size must be in [1, {effective_chunk_max}], got {args.chunk_size}."
            )
        # Store opened only after both loads succeeded: a model or
        # parameter hash failure creates no database side effect.
        store = store_factory(db_path)
        detections = iter_detect_csv(
            input_path,
            detector=detector,
            transformer=transformer,
            chunk_size=args.chunk_size,
            top_k=args.top_k,
        )
        persisted = iter_persist_alert_batches(
            detections,
            schema=detector.schema,
            store=store,
            source_id=validated_source_id,
            alert_id_factory=alert_id_factory,
        )
        for result in persisted:
            batches += 1
            total_rows += result.total_count
            benign_suppressed += result.benign_suppressed_count
            attack_count += result.attack_prediction_count
            inserted += result.inserted_count
            duplicates += result.duplicate_count
            print(
                f"ingested {total_rows} row(s) ({inserted} inserted, "
                f"{duplicates} duplicates, {benign_suppressed} benign suppressed)",
                file=sys.stderr,
            )
        _print_ingest_summary(
            source_id=validated_source_id,
            total_rows=total_rows,
            benign_suppressed=benign_suppressed,
            attack_count=attack_count,
            inserted=inserted,
            duplicates=duplicates,
            batches=batches,
            detector=detector,
        )
        return 0
    except Exception as exc:  # fail closed: report, never claim success
        print(f"error: {exc}", file=sys.stderr)
        if batches or total_rows:
            print(
                f"PARTIAL INGESTION: {total_rows} row(s) in {batches} committed "
                f"batch(es) ({inserted} inserted, {duplicates} duplicates, "
                f"{benign_suppressed} benign suppressed) were persisted to the "
                "alert store; processing did not complete. The failing batch "
                "inserted nothing. Re-ingesting appends new alerts (fresh IDs "
                "are not deduplicated).",
                file=sys.stderr,
            )
        return 1
    finally:
        for iterator in (persisted, detections):
            if iterator is not None:
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


def _run_management(args, *, store_factory) -> int:
    command = args.command
    db_path, db_error = _db_preflight(args.db, must_exist=command != "init")
    if db_error is not None or db_path is None:
        print(f"error: {db_error}", file=sys.stderr)
        return 1

    query = None
    if command in ("list", "count"):
        try:
            query = _build_query(args, paginated=command == "list")
        except (ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    store = None
    try:
        store = store_factory(db_path)
        if command == "init":
            print(
                f"Alert store initialized/verified at {db_path} "
                f"(schema version {store_cfg.STORE_SCHEMA_VERSION})."
            )
            return 0
        if command == "list":
            for alert in store.list_alerts(query):
                print(_format_alert(alert))
            return 0
        if command == "count":
            print(store.count_alerts(query))
            return 0
        # get
        alert = store.get_alert(args.alert_id)
        if alert is None:
            print(f"error: alert not found: {args.alert_id}", file=sys.stderr)
            return 1
        print(_format_alert(alert))
        return 0
    except Exception as exc:  # sanitized store errors; no traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


def main(
    argv=None,
    *,
    detector_loader=None,
    transformer_loader=None,
    store_factory=None,
    alert_id_factory=None,
) -> int:
    """Run the alert CLI. Returns a process exit code.

    ``detector_loader``/``transformer_loader``/``store_factory`` /
    ``alert_id_factory`` are internal synthetic-test seams; production
    defaults load the pinned frozen detector/transformer and open a
    real ``AlertStore``. They are never selectable from the command
    line. Management commands never invoke the detector/transformer
    loaders or load LightGBM, a checkpoint, preprocessing parameters,
    or the inference streaming stack at all. (The lightweight
    ``src.inference.predictor`` module may be imported via the
    ``src.inference`` package ``__init__``; no model is loaded.)
    """
    args = build_parser().parse_args(argv)

    if store_factory is None:

        def store_factory(path):  # noqa: F811
            from src.alerts.storage.store import AlertStore

            return AlertStore(path)

    if args.command == "ingest":
        return _run_ingest(
            args,
            detector_loader=detector_loader,
            transformer_loader=transformer_loader,
            store_factory=store_factory,
            alert_id_factory=alert_id_factory,
        )
    return _run_management(args, store_factory=store_factory)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
