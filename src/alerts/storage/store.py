"""SQLite-backed alert store (Phase 7.3).

Persists Phase 7.2 ``SecurityAlert`` objects in a single local
SQLite database file (or ``:memory:`` for tests/embedding). The
serialized Phase 7.2 payload (``SecurityAlert.to_dict()`` as JSON)
is authoritative; projected columns exist only to serve the
required filters and are cross-checked against the payload on
every read -- a mismatch is an integrity failure, never silently
skipped. BENIGN predictions never reach this layer (suppressed in
Phase 7.2); alerts persisted here are attack-class predictions
with uniform MEDIUM severity, and ``confidence_uncalibrated``
remains uncalibrated exactly as in the alert core.

Duplicate semantics are deterministic and race-free: ``alert_id``
is the primary key, insertion uses ``ON CONFLICT DO NOTHING``
inside a single ``BEGIN IMMEDIATE`` transaction, and callers
receive exact inserted/duplicate counts. Duplicates never
overwrite the stored row. This is alert-ID deduplication only --
no flow-level fingerprint exists in Phase 7.2 data and none is
invented here.

All SQL is parameterized; caller-controlled identifiers are never
interpolated. Error messages never contain alert payloads, record
contents, or file paths.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.alerts.model import (
    SecurityAlert,
    _validate_alert_id,
    _validate_created_at,
    _validate_source_id,
)
from src.alerts.severity import Severity
from src.alerts.storage import config as cfg
from src.alerts.storage import schema as schema_mod

__all__ = [
    "AlertStore",
    "AlertQuery",
    "InsertResult",
    "AlertStoreError",
    "AlertStoreIntegrityError",
]

# Storage errors live in schema.py (schema classification raises
# them too); re-exported here as the public store surface.
AlertStoreError = schema_mod.AlertStoreError
AlertStoreIntegrityError = schema_mod.AlertStoreIntegrityError


def _require_int(name: str, value: Any, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum or (maximum is not None and v > maximum):
        bound = f"<= {maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}, got {v}.")
    return v


def _column_time(value: datetime) -> str:
    """Fixed-width UTC rendering for the created_at column.

    ``timespec='microseconds'`` always emits six fractional digits,
    unlike ``to_dict()``'s canonical form, so lexicographic order
    equals chronological order (mixed-precision strings would not).
    """
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _parse_column_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise AlertStoreIntegrityError("Stored created_at column is malformed.")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00") if value.endswith("Z") else None
    except ValueError as exc:
        raise AlertStoreIntegrityError("Stored created_at column is malformed.") from exc
    if parsed is None or _column_time(parsed) != value:
        raise AlertStoreIntegrityError("Stored created_at column is malformed.")
    return parsed


@dataclass(frozen=True)
class InsertResult:
    """Outcome of an insertion operation.

    ``inserted_count + duplicate_count`` always equals the number
    of submitted alerts; both counts are validated (non-negative,
    non-bool integers) at construction.
    """

    inserted_count: int
    duplicate_count: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "inserted_count", _require_int("inserted_count", self.inserted_count, minimum=0)
        )
        object.__setattr__(
            self, "duplicate_count", _require_int("duplicate_count", self.duplicate_count, minimum=0)
        )

    @property
    def total_count(self) -> int:
        return int(self.inserted_count) + int(self.duplicate_count)


@dataclass(frozen=True)
class AlertQuery:
    """Bounded retrieval filter. Time range is [after, before)."""

    source_id: str | None = None
    severity: Severity | None = None
    predicted_class_name: str | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int = cfg.DEFAULT_QUERY_LIMIT
    offset: int = 0

    def __post_init__(self) -> None:
        if self.source_id is not None:
            object.__setattr__(self, "source_id", _validate_source_id(self.source_id))
        if self.severity is not None and not isinstance(self.severity, Severity):
            raise ValueError(f"severity must be a Severity member or None, got {self.severity!r}.")
        if self.predicted_class_name is not None:
            if not isinstance(self.predicted_class_name, str) or not self.predicted_class_name.strip():
                raise ValueError("predicted_class_name must be a non-empty string or None.")
        after = _validate_created_at(self.created_after) if self.created_after is not None else None
        before = (
            _validate_created_at(self.created_before) if self.created_before is not None else None
        )
        object.__setattr__(self, "created_after", after)
        object.__setattr__(self, "created_before", before)
        if after is not None and before is not None and not after < before:
            raise ValueError("created_after must be strictly before created_before.")
        object.__setattr__(
            self, "limit", _require_int("limit", self.limit, minimum=1, maximum=cfg.MAX_QUERY_LIMIT)
        )
        object.__setattr__(
            self, "offset", _require_int("offset", self.offset, minimum=0, maximum=cfg.MAX_QUERY_OFFSET)
        )


_INSERT_SQL = (
    "INSERT INTO alerts (alert_id, source_id, predicted_class_name, severity, created_at, payload_json) "
    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(alert_id) DO NOTHING"
)
_SELECT_COLUMNS = "alert_id, source_id, predicted_class_name, severity, created_at, payload_json"


class AlertStore:
    """Single-connection SQLite alert store.

    One store instance owns one connection and serializes all
    operations with an internal lock, so an instance may be shared
    across threads. Multiple instances/processes contend via
    SQLite file locking with a bounded busy timeout. Use as a
    context manager or call :meth:`close`.
    """

    def __init__(self, path: str | Path, *, timeout_seconds: float = cfg.DEFAULT_TIMEOUT_SECONDS) -> None:
        timeout = self._validate_timeout(timeout_seconds)
        is_memory, file_path = self._classify_path(path)

        self._lock = threading.Lock()
        self._closed = False
        self._conn: sqlite3.Connection | None = None

        created_new_file = False
        if file_path is not None and not file_path.exists():
            # Create the file ourselves with an exclusive, owner-only
            # creation so no permissive-mode window exists, then let
            # SQLite initialize the (still empty) file.
            try:
                fd = os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass  # raced with another creator; treat as existing below
            except OSError as exc:
                raise AlertStoreError("Could not create the alert database file.") from exc
            else:
                os.close(fd)
                created_new_file = True

        conn: sqlite3.Connection | None = None
        try:
            connect_target = ":memory:" if is_memory else str(file_path)
            conn = sqlite3.connect(
                connect_target,
                timeout=timeout,
                isolation_level=None,
                check_same_thread=False,
            )
            kind = schema_mod.classify_database(conn)
            schema_mod.apply_pragmas(conn, is_memory=is_memory)
            if kind == "new":
                schema_mod.initialize_new_database(conn)
                if not is_memory and file_path is not None:
                    self._ensure_secure_permissions(file_path)
            # Existing compatible databases are deliberately not
            # chmodded or otherwise modified by opening them.
        except BaseException:
            if conn is not None:
                conn.close()
            raise
        self._conn = conn

    # -- construction helpers -------------------------------------------

    @staticmethod
    def _validate_timeout(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"timeout_seconds must be a number, got {value!r}.")
        v = float(value)
        if not math.isfinite(v) or v <= 0 or v > cfg.MAX_TIMEOUT_SECONDS:
            raise ValueError(
                f"timeout_seconds must be finite and in (0, {cfg.MAX_TIMEOUT_SECONDS}], got {value!r}."
            )
        return v

    @staticmethod
    def _classify_path(path: Any) -> tuple[bool, Path | None]:
        """Return (is_memory, file_path). Performs no filesystem writes."""
        if isinstance(path, str) and path == ":memory:":
            return True, None
        if isinstance(path, Path) and str(path) == ":memory:":
            return True, None
        if not isinstance(path, (str, Path)) or isinstance(path, bytes):
            raise TypeError(f"path must be a str or Path, got {type(path).__name__}.")
        p = Path(path)
        if p.suffix.lower() not in cfg.ALLOWED_DB_SUFFIXES:
            raise ValueError(
                "Alert database path must end in .db, .sqlite, or .sqlite3 "
                f"(got suffix {p.suffix!r})."
            )
        parent = p.parent if str(p.parent) else Path(".")
        if not parent.exists() or not parent.is_dir():
            raise ValueError("Alert database parent directory does not exist.")
        if p.is_symlink():
            raise ValueError("Refusing to open an alert database through a symlink.")
        if p.exists() and not p.is_file():
            raise ValueError("Alert database path exists but is not a regular file.")
        return False, p

    @staticmethod
    def _ensure_secure_permissions(path: Path) -> None:
        """Mandatory correction 2: newly created/initialized files
        must carry 0600 permissions. Any failure to establish or
        verify that mode is fatal -- never silently ignored -- and
        the file is left in place (never deleted)."""
        try:
            os.chmod(path, 0o600)
            mode = os.stat(path).st_mode & 0o777
        except OSError as exc:
            raise AlertStoreError(
                "Could not establish secure (0600) permissions on the new alert database."
            ) from exc
        if mode != 0o600:
            raise AlertStoreError(
                "Could not establish secure (0600) permissions on the new alert database."
            )

    # -- lifecycle -------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise AlertStoreError("Alert store is closed.")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def __enter__(self) -> "AlertStore":
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- insertion -------------------------------------------------------

    @staticmethod
    def _prepare_alert(alert: Any) -> tuple[tuple[str, str, str, str, str, str], SecurityAlert]:
        """Validate one received alert and serialize it for storage.

        Re-validates by round-tripping through the Phase 7.2
        ``to_dict``/``from_dict`` contract, so objects tampered with
        after construction (e.g. via ``object.__setattr__``) are
        rejected before any write. Requires ``source_id`` (D7-3).
        """
        if not isinstance(alert, SecurityAlert):
            raise TypeError(f"Alerts must be SecurityAlert objects, got {type(alert).__name__}.")
        try:
            data = alert.to_dict()
            reparsed = SecurityAlert.from_dict(data)
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("Alert object fails Phase 7.2 validation.") from exc
        if reparsed != alert:
            raise ValueError("Alert object is inconsistent with its serialized form.")
        if reparsed.source_id is None:
            raise ValueError(
                "source_id is required at the storage boundary (Phase 7.2 core allows None)."
            )
        _validate_source_id(reparsed.source_id)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(payload.encode("utf-8")) > cfg.MAX_ALERT_PAYLOAD_BYTES:
            raise ValueError(
                f"Serialized alert exceeds the {cfg.MAX_ALERT_PAYLOAD_BYTES}-byte storage limit."
            )
        row = (
            reparsed.alert_id,
            str(reparsed.source_id),
            reparsed.predicted_class_name,
            reparsed.severity.value,
            _column_time(reparsed.created_at),
            payload,
        )
        return row, reparsed

    def add_alert(self, alert: SecurityAlert) -> InsertResult:
        """Insert one alert. Duplicates are counted, never errors."""
        return self.add_alerts((alert,))

    def add_batch_result(self, result: Any) -> InsertResult:
        """Insert the alerts carried by a Phase 7.2 ``BatchAlertResult``."""
        from src.alerts.conversion import BatchAlertResult

        if not isinstance(result, BatchAlertResult):
            raise TypeError(f"result must be a BatchAlertResult, got {type(result).__name__}.")
        return self.add_alerts(result.alerts)

    def add_alerts(self, alerts: Sequence[SecurityAlert]) -> InsertResult:
        """Insert a bounded batch atomically (all-or-nothing on failure).

        Every alert is validated and serialized before the writing
        transaction begins. Duplicate alert IDs (against the
        database or earlier in the same batch) are skipped and
        counted; the first stored row always wins and is never
        overwritten.
        """
        with self._lock:
            conn = self._ensure_open()
            if isinstance(alerts, (str, bytes, Mapping)) or not isinstance(alerts, Sequence):
                raise TypeError(
                    "alerts must be a sized Sequence of SecurityAlert objects "
                    f"(got {type(alerts).__name__})."
                )
            if len(alerts) > cfg.MAX_STORE_BATCH_ROWS:
                raise ValueError(
                    f"Batch of {len(alerts)} alerts exceeds the bounded maximum "
                    f"MAX_STORE_BATCH_ROWS={cfg.MAX_STORE_BATCH_ROWS}."
                )
            rows = [self._prepare_alert(alert)[0] for alert in alerts]
            if not rows:
                return InsertResult(inserted_count=0, duplicate_count=0)
            inserted = 0
            try:
                conn.execute("BEGIN IMMEDIATE")
                for row in rows:
                    cur = conn.execute(_INSERT_SQL, row)
                    inserted += int(cur.rowcount)
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                self._rollback_quietly(conn)
                raise AlertStoreError(
                    "Alert insertion failed; the batch was rolled back."
                ) from exc
            return InsertResult(
                inserted_count=inserted, duplicate_count=len(rows) - inserted
            )

    @staticmethod
    def _rollback_quietly(conn: sqlite3.Connection) -> None:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    # -- retrieval ---------------------------------------------------------

    @staticmethod
    def _row_to_alert(row: tuple[Any, ...]) -> SecurityAlert:
        alert_id, source_id, class_name, severity, created_column, payload_json = row
        if not isinstance(payload_json, str):
            raise AlertStoreIntegrityError("Stored alert record is malformed.")
        if len(payload_json.encode("utf-8")) > cfg.MAX_ALERT_PAYLOAD_BYTES:
            raise AlertStoreIntegrityError("Stored alert record exceeds the payload size limit.")
        try:
            data = json.loads(payload_json)
        except ValueError as exc:
            raise AlertStoreIntegrityError("Stored alert record is not valid JSON.") from exc
        try:
            alert = SecurityAlert.from_dict(data)
        except (ValueError, TypeError, OverflowError) as exc:
            raise AlertStoreIntegrityError(
                "Stored alert record fails Phase 7.2 validation."
            ) from exc
        # Cross-check projected columns against the authoritative payload.
        if (
            alert.alert_id != alert_id
            or alert.source_id != source_id
            or alert.predicted_class_name != class_name
            or alert.severity.value != severity
            or _column_time(alert.created_at) != created_column
            or _parse_column_time(created_column) != alert.created_at
        ):
            raise AlertStoreIntegrityError(
                "Stored alert record columns do not match its payload."
            )
        return alert

    def get_alert(self, alert_id: str) -> SecurityAlert | None:
        """Return the alert with this ID, or ``None`` if absent.

        Malformed IDs raise ``ValueError`` before any SQL. A corrupt
        stored record raises ``AlertStoreIntegrityError`` -- it is
        never reported as absence.
        """
        validated_id = _validate_alert_id(alert_id)
        with self._lock:
            conn = self._ensure_open()
            try:
                row = conn.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM alerts WHERE alert_id = ?",
                    (validated_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise AlertStoreError("Alert lookup failed.") from exc
        if row is None:
            return None
        return self._row_to_alert(tuple(row))

    def _where_clause(self, query: AlertQuery) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if query.source_id is not None:
            clauses.append("source_id = ?")
            params.append(query.source_id)
        if query.severity is not None:
            clauses.append("severity = ?")
            params.append(query.severity.value)
        if query.predicted_class_name is not None:
            clauses.append("predicted_class_name = ?")
            params.append(query.predicted_class_name)
        if query.created_after is not None:
            clauses.append("created_at >= ?")
            params.append(_column_time(query.created_after))
        if query.created_before is not None:
            clauses.append("created_at < ?")
            params.append(_column_time(query.created_before))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def list_alerts(self, query: AlertQuery | None = None) -> tuple[SecurityAlert, ...]:
        """Return at most ``query.limit`` alerts in stable order
        (``created_at ASC, alert_id ASC``). Any corrupt record in
        the result set aborts the whole listing with
        ``AlertStoreIntegrityError`` -- records are never skipped."""
        q = query if query is not None else AlertQuery()
        if not isinstance(q, AlertQuery):
            raise TypeError(f"query must be an AlertQuery, got {type(q).__name__}.")
        where, params = self._where_clause(q)
        sql = (
            f"SELECT {_SELECT_COLUMNS} FROM alerts{where} "
            "ORDER BY created_at ASC, alert_id ASC LIMIT ? OFFSET ?"
        )
        with self._lock:
            conn = self._ensure_open()
            try:
                rows = conn.execute(sql, [*params, q.limit, q.offset]).fetchall()
            except sqlite3.Error as exc:
                raise AlertStoreError("Alert listing failed.") from exc
        return tuple(self._row_to_alert(tuple(row)) for row in rows)

    def count_alerts(self, query: AlertQuery | None = None) -> int:
        """Count alerts matching the query filters (limit/offset ignored)."""
        q = query if query is not None else AlertQuery()
        if not isinstance(q, AlertQuery):
            raise TypeError(f"query must be an AlertQuery, got {type(q).__name__}.")
        where, params = self._where_clause(q)
        with self._lock:
            conn = self._ensure_open()
            try:
                row = conn.execute(f"SELECT COUNT(*) FROM alerts{where}", params).fetchone()
            except sqlite3.Error as exc:
                raise AlertStoreError("Alert counting failed.") from exc
        return int(row[0]) if row else 0
