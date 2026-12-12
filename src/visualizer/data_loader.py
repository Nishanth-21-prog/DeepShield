"""Validation-only streaming data access for the visualizer (Phase V1).

Hard boundary: the resolved candidate path must be **exactly** the
permitted validation CSV path. Resolution uses ``Path.resolve(strict=True)``
so symlinks, renamed copies, `test.csv` files, and alternate relative
paths all fail closed *before* any file is opened. There is no arbitrary
dataset-path override: the optional parameters exist only so synthetic
tests can inject a temporary permitted-path fixture, and the equality
check still applies.
"""

from pathlib import Path

from src.evaluation.final_lightgbm_test_evaluation import iter_evaluation_chunks
from src.visualizer import config as cfg


class ValidationPathError(ValueError):
    """Raised when a requested dataset path is not the permitted val.csv."""


def resolve_validation_path(candidate=None, *, permitted_path=None) -> Path:
    """Resolve ``candidate`` (default: the permitted path) and require an
    exact match with the permitted validation CSV path.

    Raises FileNotFoundError for a missing candidate (strict resolution),
    ValidationPathError for any resolved path != the permitted path.
    Returns the resolved permitted path.
    """
    permitted = Path(
        cfg.VALIDATION_CSV_PATH if permitted_path is None else permitted_path
    ).resolve()
    requested = permitted if candidate is None else Path(candidate)
    resolved = requested.resolve(strict=True)
    if resolved != permitted:
        raise ValidationPathError(
            f"Refusing dataset path {resolved}: the visualizer may only "
            f"read the permitted validation file {permitted}."
        )
    return resolved


def iter_validation_chunks(
    features,
    label_mapping,
    *,
    candidate_path=None,
    permitted_path=None,
    chunk_size=cfg.DEFAULT_CHUNK_SIZE,
    expected_rows=cfg.EXPECTED_VALIDATION_ROWS,
):
    """Yield ``(X_chunk, y_chunk)`` from the permitted validation CSV only.

    Validates the path (before opening anything), enforces a positive
    chunk size bounded by ``MAX_CHUNK_SIZE``, delegates streaming/header/
    finite/label validation to the existing evaluator reader, and checks
    the total row count against ``expected_rows`` when fully consumed.
    Never loads the whole dataset into memory.
    """
    if not (0 < int(chunk_size) <= cfg.MAX_CHUNK_SIZE):
        raise ValueError(
            f"chunk_size must be in (0, {cfg.MAX_CHUNK_SIZE}], got {chunk_size!r}."
        )
    resolved = resolve_validation_path(
        candidate_path, permitted_path=permitted_path
    )
    rows_seen = 0
    for X_chunk, y_chunk in iter_evaluation_chunks(
        resolved, features, label_mapping, chunk_size=int(chunk_size)
    ):
        rows_seen += len(y_chunk)
        yield X_chunk, y_chunk
    if rows_seen != int(expected_rows):
        raise ValueError(
            f"Validation row count {rows_seen} != expected {expected_rows}."
        )


__all__ = [
    "ValidationPathError",
    "resolve_validation_path",
    "iter_validation_chunks",
]
