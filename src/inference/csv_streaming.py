"""Bounded-memory streaming detection over unlabeled CSV files (Phase 6.4).

Pipeline per chunk, with no other accumulation anywhere:

    unlabeled CSV (one bounded chunk of rows)
        -> RawRecordTransformer.transform_batch()   (Phase 6.3, unchanged)
        -> FrozenDetector.detect_preprocessed_batch() (Phase 6.2, unchanged)
        -> yield (first_row_index, tuple[DetectionResult, ...])

Contract:

* The CSV must contain **exactly** the retained features (65 in
  production) or **exactly** the reconstructed raw features (78 in
  production: retained + removed constants + removed duplicate names),
  in any column order -- records are built by feature name, matching
  the transformer's by-name contract. Missing, extra, partial,
  duplicated, whitespace-padded, or case-mismatched headers are
  rejected before any row is read. A ``Label`` column is an extra
  column and is rejected: labels are never required, read, or used.
* Parsing uses :mod:`csv` (``csv.reader``, ``strict=True``), never
  pandas and never ``DictReader``: pandas mangles duplicate headers
  (``"Fwd Header Length"`` -> ``"Fwd Header Length.1"``, colliding
  with a legitimate raw feature) and ``DictReader`` silently
  overwrites duplicated keys. No dialect sniffing is performed.
* Empty/whitespace-only fields become ``None`` (missing); all other
  fields go through ``float()``. ``nan``/``inf`` spellings pass
  through to the transformer's Phase 6.3 semantics (inf -> NaN ->
  imputed). Non-numeric fields, wrong field counts, and blank lines
  raise ``ValueError`` with the zero-based data-row ordinal, the CSV
  line number, and (where applicable) the column name.
* Memory is bounded by ``chunk_size``: at most one chunk of raw
  record dicts, one transformed matrix, and one yielded result tuple
  exist at a time. Raw records and the transformed matrix are
  released **before** yielding, and the next chunk is not read until
  the caller resumes the generator. The full input and all outputs
  are never accumulated; callers must not accumulate yields either.
* Atomicity is per chunk: if chunk *k* fails, previously yielded
  chunks remain caller-owned, the failing chunk is not yielded, the
  exception propagates, and the iterator terminates. Callers that
  require a complete successful result must discard a partially
  consumed stream after any error. There is no skipping, repair, or
  resume.
* Argument validation (detector/transformer types, schema
  compatibility, ``chunk_size``, ``top_k``) is eager at call time;
  file opening, header validation, and row processing are lazy and
  happen on the first ``next()``.
* If a detector was constructed with a smaller internal
  ``max_batch_rows`` than the CSV ``chunk_size``, the detector's
  existing fail-closed rejection applies to that chunk. The CSV
  layer deliberately does not inspect private detector attributes
  or silently resize batches.

``confidence`` in yielded results is the predicted-class probability
from the frozen booster. It is **not calibrated** (see
:mod:`src.inference.detection`).
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from src.inference import config as cfg
from src.inference.detection import DetectionResult
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import RawRecordTransformer

_EOF = object()


def _require_int(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum or v > maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {v}.")
    return v


def _validate_header(header: list[str], transformer: RawRecordTransformer) -> None:
    """Require *header* to be exactly the retained or exactly the raw schema."""
    duplicated = sorted({name for name in header if header.count(name) > 1})
    if duplicated:
        raise ValueError(
            f"CSV header contains duplicated column name(s): {duplicated}. "
            "Refusing to guess which occurrence a value belongs to."
        )

    retained = tuple(transformer.features)
    constants = tuple(transformer.removed_constant_features)
    duplicate_removed = tuple(removed for _, removed in transformer.duplicate_pairs)
    combined = [*retained, *constants, *duplicate_removed]
    if len(set(combined)) != len(combined):
        raise ValueError(
            "Transformer retained/constant/duplicate-removed feature names "
            "overlap; the raw schema cannot be reconstructed unambiguously."
        )

    retained_set = set(retained)
    raw_set = set(combined)
    header_set = set(header)
    if header_set == retained_set or header_set == raw_set:
        return

    def _diff(expected: set[str]) -> tuple[list[str], list[str]]:
        return (
            sorted(expected - header_set),
            sorted(header_set - expected),
        )

    retained_missing, retained_extra = _diff(retained_set)
    raw_missing, raw_extra = _diff(raw_set)
    raise ValueError(
        "CSV header must contain exactly the "
        f"{len(retained_set)} retained features or exactly the "
        f"{len(raw_set)} raw features (any order; no normalization). "
        f"vs retained schema: missing={retained_missing}, extra={retained_extra}; "
        f"vs raw schema: missing={raw_missing}, extra={raw_extra}."
    )


def _next_csv_row(reader) -> Any:
    """Next parsed row, the ``_EOF`` sentinel, or a wrapped ``ValueError``."""
    try:
        return next(reader)
    except StopIteration:
        return _EOF
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"CSV is not valid UTF-8 (near line {reader.line_num}): {exc}"
        ) from exc
    except csv.Error as exc:
        raise ValueError(
            f"Malformed CSV near line {reader.line_num}: {exc}"
        ) from exc


def _parse_row(
    row: list[str],
    header: list[str],
    *,
    row_index: int,
    line_num: int,
) -> dict[str, float | None]:
    """Validate field count and parse one row into a by-name record."""
    if len(row) != len(header):
        raise ValueError(
            f"CSV data row {row_index} (line {line_num}): expected "
            f"{len(header)} fields, got {len(row)}."
        )
    record: dict[str, float | None] = {}
    for name, cell in zip(header, row):
        text = cell.strip()
        if text == "":
            record[name] = None  # missing; transformer imputes (Phase 6.3)
            continue
        try:
            record[name] = float(text)
        except ValueError as exc:
            raise ValueError(
                f"CSV data row {row_index} (line {line_num}): column "
                f"{name!r} has non-numeric value {cell!r}."
            ) from exc
    return record


def _iter_detect_csv_impl(
    csv_path: str | Path,
    *,
    detector: FrozenDetector,
    transformer: RawRecordTransformer,
    chunk_size: int,
    top_k: int,
) -> Iterator[tuple[int, tuple[DetectionResult, ...]]]:
    fh = open(csv_path, newline="", encoding="utf-8-sig", errors="strict")
    try:
        reader = csv.reader(fh, strict=True)

        header = _next_csv_row(reader)
        if header is _EOF or not header:
            raise ValueError("CSV file is empty: missing header row.")
        _validate_header(header, transformer)

        first_row_index = 0
        while True:
            records: list[dict[str, float | None]] = []
            chunk_first_row_index = first_row_index
            at_eof = False
            while len(records) < chunk_size:
                row = _next_csv_row(reader)
                if row is _EOF:
                    at_eof = True
                    break
                row_index = chunk_first_row_index + len(records)
                records.append(
                    _parse_row(
                        row,
                        header,
                        row_index=row_index,
                        line_num=reader.line_num,
                    )
                )

            if not records:
                return

            matrix = transformer.transform_batch(records)
            del records
            results = detector.detect_preprocessed_batch(matrix, top_k=top_k)
            del matrix
            batch = tuple(results)
            del results

            first_row_index = chunk_first_row_index + len(batch)
            yield (chunk_first_row_index, batch)
            del batch
            if at_eof:
                return
    finally:
        fh.close()


def iter_detect_csv(
    csv_path: str | Path,
    *,
    detector: FrozenDetector,
    transformer: RawRecordTransformer,
    chunk_size: int = cfg.DEFAULT_CHUNK_SIZE,
    top_k: int = cfg.DEFAULT_TOP_K,
) -> Iterator[tuple[int, tuple[DetectionResult, ...]]]:
    """Stream bounded detection batches over an unlabeled CSV file.

    Yields ``(first_row_index, results)`` per chunk, where
    ``first_row_index`` is the zero-based ordinal of the first data
    row in the batch (first data row is 0) and ``results`` is an
    immutable tuple of :class:`DetectionResult` objects in input row
    order. See the module docstring for the full parsing, header,
    memory, error, and per-chunk-atomicity contract.

    Detector/transformer types, feature/class schema compatibility,
    ``chunk_size``, and ``top_k`` are validated eagerly here; file
    I/O and header validation occur lazily on first iteration. If
    the detector was built with a smaller internal batch cap than
    ``chunk_size``, its fail-closed rejection applies (see module
    docstring); private detector attributes are never inspected.
    """
    if not isinstance(detector, FrozenDetector):
        raise TypeError(
            f"detector must be a FrozenDetector, got {type(detector).__name__}."
        )
    if not isinstance(transformer, RawRecordTransformer):
        raise TypeError(
            "transformer must be a RawRecordTransformer, got "
            f"{type(transformer).__name__}."
        )
    if tuple(transformer.features) != tuple(detector.features):
        raise ValueError(
            "Transformer and detector feature schemas differ "
            f"(transformer={list(transformer.features)!r}, "
            f"detector={list(detector.features)!r}); refusing to predict."
        )
    if tuple(transformer.schema.class_names) != tuple(detector.class_names):
        raise ValueError(
            "Transformer and detector class names differ "
            f"(transformer={list(transformer.schema.class_names)!r}, "
            f"detector={list(detector.class_names)!r}); refusing to predict."
        )

    max_chunk = min(cfg.MAX_BATCH_ROWS, transformer.max_batch_rows)
    chunk_size = _require_int("chunk_size", chunk_size, minimum=1, maximum=max_chunk)
    top_k = _require_int(
        "top_k", top_k, minimum=0, maximum=len(detector.class_names)
    )

    return _iter_detect_csv_impl(
        csv_path,
        detector=detector,
        transformer=transformer,
        chunk_size=chunk_size,
        top_k=top_k,
    )


__all__ = ["iter_detect_csv"]
