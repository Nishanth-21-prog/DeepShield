"""SQLite schema definition, classification, and verification (Phase 7.3).

Mandatory correction 1 is implemented here: initialization must
distinguish a genuinely new/empty database from an existing
incompatible one. ``user_version=0`` is **never** assumed to mean
"empty" -- classification reads the actual database contents
(user_version, application_id magic, and the full ``sqlite_master``
object inventory) before anything is written. A database is only
ever *adopted* (opened as an existing store) when its complete
schema verifies exactly; a genuinely new database has its schema
created inside a transaction and fully verified against the
expected shape **before** COMMIT. Incompatible files are rejected
without being modified, adopted, deleted, or replaced.
"""

from __future__ import annotations

import re
import sqlite3

from src.alerts.storage import config as cfg

__all__ = [
    "AlertStoreError",
    "AlertStoreIntegrityError",
    "classify_database",
    "apply_pragmas",
    "initialize_new_database",
    "verify_complete_schema",
]


class AlertStoreError(Exception):
    """Operational storage failure (locked, I/O, closed store, ...).

    Messages are deliberately sanitized: they never contain alert
    payloads, record contents, or file paths. The underlying
    ``sqlite3`` error is available via exception chaining for the
    trusted local caller.
    """


class AlertStoreIntegrityError(AlertStoreError):
    """The database file or a stored record is incompatible/corrupt.

    Raised for unsupported schema versions, unexpected schema
    objects, failed integrity checks, and malformed stored records.
    Distinct from "not found": corruption is never silently skipped
    or treated as absence.
    """


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id             TEXT NOT NULL PRIMARY KEY,
    source_id            TEXT NOT NULL CHECK (length(source_id) BETWEEN 1 AND 128),
    predicted_class_name TEXT NOT NULL CHECK (length(predicted_class_name) >= 1),
    severity             TEXT NOT NULL CHECK (severity = 'medium'),
    created_at           TEXT NOT NULL,
    payload_json         TEXT NOT NULL CHECK (json_valid(payload_json))
)
"""

_CREATE_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_alerts_source_created "
    "ON alerts(source_id, created_at, alert_id)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_severity_created "
    "ON alerts(severity, created_at, alert_id)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_class_created "
    "ON alerts(predicted_class_name, created_at, alert_id)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_created "
    "ON alerts(created_at, alert_id)",
)

# PRAGMA table_info(alerts) rows: (cid, name, type, notnull, dflt_value, pk).
_EXPECTED_TABLE_INFO = [
    (0, "alert_id", "TEXT", 1, None, 1),
    (1, "source_id", "TEXT", 1, None, 0),
    (2, "predicted_class_name", "TEXT", 1, None, 0),
    (3, "severity", "TEXT", 1, None, 0),
    (4, "created_at", "TEXT", 1, None, 0),
    (5, "payload_json", "TEXT", 1, None, 0),
]

# Index name -> ordered column names (including the PK autoindex).
_EXPECTED_INDEX_COLUMNS = {
    "sqlite_autoindex_alerts_1": ("alert_id",),
    "idx_alerts_source_created": ("source_id", "created_at", "alert_id"),
    "idx_alerts_severity_created": ("severity", "created_at", "alert_id"),
    "idx_alerts_class_created": ("predicted_class_name", "created_at", "alert_id"),
    "idx_alerts_created": ("created_at", "alert_id"),
}

_EXPECTED_OBJECTS = frozenset(
    {("table", "alerts")}
    | {("index", name) for name in _EXPECTED_INDEX_COLUMNS}
)

_STRING_LITERAL_RE = re.compile(r"'([^']|'')*'")


def _normalize_sql_definition(sql: str | None) -> str | None:
    """Canonicalize a stored SQL definition for comparison.

    Normalizes only harmless differences: surrounding whitespace,
    trailing semicolons, a CREATE-header ``IF NOT EXISTS`` (which
    SQLite itself strips when storing DDL), keyword/identifier
    case, and whitespace runs / spacing around punctuation --
    all *outside* string literals. String literal contents are
    preserved byte-for-byte, so e.g. ``severity = 'MEDIUM'`` never
    normalizes to ``'medium'``. Returns ``None`` for ``None`` input
    (e.g. the PK autoindex, which is excluded from SQL comparison).
    """
    if sql is None:
        return None
    s = str(sql).strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    # IF NOT EXISTS removal is restricted to the CREATE header.
    s = re.sub(
        r"(?i)^(CREATE\s+(?:TABLE|INDEX))\s+IF\s+NOT\s+EXISTS\b", r"\1", s, count=1
    )
    literals: list[str] = []

    def _stash(match: re.Match) -> str:
        literals.append(match.group(0))
        return f"\x00{len(literals) - 1}\x00"

    s = _STRING_LITERAL_RE.sub(_stash, s)
    s = s.upper()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),=])\s*", r"\1", s)
    s = s.strip()
    for i, literal in enumerate(literals):
        s = s.replace(f"\x00{i}\x00", literal)
    return s


def _build_expected_sql_definitions() -> dict[str, str]:
    """Derive expected definitions from the canonical DDL constants,
    so verification can never drift from the creation statements."""
    definitions = {"alerts": _normalize_sql_definition(_CREATE_TABLE_SQL)}
    for statement in _CREATE_INDEX_SQL:
        match = re.search(
            r"(?i)\bCREATE\s+INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
            statement,
        )
        if match is None:  # defensive; our constants always match
            continue
        definitions[match.group(1)] = _normalize_sql_definition(statement)
    return {name: sql for name, sql in definitions.items() if sql is not None}


_EXPECTED_SQL_DEFINITIONS = _build_expected_sql_definitions()


def _read_pragma_int(conn: sqlite3.Connection, name: str) -> int:
    row = conn.execute(f"PRAGMA {name}").fetchone()
    if row is None:
        raise AlertStoreIntegrityError(f"Could not read database setting {name}.")
    return int(row[0])


def _object_inventory(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    return {
        (str(row[0]), str(row[1]))
        for row in conn.execute("SELECT type, name FROM sqlite_master")
    }


def _verify_schema_shape(conn: sqlite3.Connection) -> None:
    """Verify versions, object inventory, columns, and indexes exactly.

    Read-only. Raises ``AlertStoreIntegrityError`` on any deviation.
    Used both to adopt an existing database and to verify a newly
    created schema inside its transaction, before COMMIT.
    """
    try:
        user_version = _read_pragma_int(conn, "user_version")
        application_id = _read_pragma_int(conn, "application_id")
        objects = _object_inventory(conn)
        table_info = [tuple(row) for row in conn.execute("PRAGMA table_info(alerts)")]
        index_columns: dict[str, tuple[str, ...]] = {}
        for name in _EXPECTED_INDEX_COLUMNS:
            rows = conn.execute(f"PRAGMA index_info({name})").fetchall()
            index_columns[name] = tuple(str(row[2]) for row in rows)
        index_list = {
            str(row[1]): (int(row[2]), str(row[3]))
            for row in conn.execute("PRAGMA index_list(alerts)")
        }
        definitions = {
            str(row[1]): row[2]
            for row in conn.execute("SELECT type, name, sql FROM sqlite_master")
        }
    except AlertStoreIntegrityError:
        raise
    except (sqlite3.DatabaseError, sqlite3.Error, ValueError, TypeError) as exc:
        raise AlertStoreIntegrityError(
            "Database file is not a readable, compatible alert store."
        ) from exc

    if user_version != cfg.STORE_SCHEMA_VERSION:
        raise AlertStoreIntegrityError(
            f"Unsupported alert store schema version {user_version}; "
            f"this build supports {cfg.STORE_SCHEMA_VERSION}."
        )
    if application_id != cfg.STORE_APPLICATION_ID:
        raise AlertStoreIntegrityError(
            "Database does not carry this store's application identifier; "
            "refusing to adopt an unrelated SQLite file."
        )
    if objects != _EXPECTED_OBJECTS:
        raise AlertStoreIntegrityError(
            "Database schema objects do not match the expected alert store schema; "
            "refusing to adopt it."
        )
    if table_info != _EXPECTED_TABLE_INFO:
        raise AlertStoreIntegrityError(
            "alerts table structure does not match the expected schema."
        )
    if index_columns != _EXPECTED_INDEX_COLUMNS:
        raise AlertStoreIntegrityError(
            "alerts indexes do not match the expected schema."
        )
    expected_index_list = {
        "sqlite_autoindex_alerts_1": (1, "pk"),
        "idx_alerts_source_created": (0, "c"),
        "idx_alerts_severity_created": (0, "c"),
        "idx_alerts_class_created": (0, "c"),
        "idx_alerts_created": (0, "c"),
    }
    if index_list != expected_index_list:
        raise AlertStoreIntegrityError(
            "alerts index definitions do not match the expected schema."
        )
    # F-1: verify the actual SQL definitions (including CHECK
    # constraints) against the canonical DDL -- shape alone (columns
    # and indexes) is not sufficient. The PK autoindex is excluded:
    # SQLite stores sql=NULL for it; its uniqueness is covered by
    # the table definition and the index_list check above. Error
    # messages name the object only -- never SQL contents.
    for obj_name, expected_sql in _EXPECTED_SQL_DEFINITIONS.items():
        actual_sql = definitions.get(obj_name)
        if actual_sql is None or _normalize_sql_definition(str(actual_sql)) != expected_sql:
            raise AlertStoreIntegrityError(
                f"Schema definition for '{obj_name}' does not match the expected "
                "alert store schema; refusing to adopt it."
            )


def verify_complete_schema(conn: sqlite3.Connection) -> None:
    """Full verification: exact schema shape plus integrity checks."""
    _verify_schema_shape(conn)
    try:
        integrity = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    except sqlite3.Error as exc:
        raise AlertStoreIntegrityError(
            "Database integrity could not be verified."
        ) from exc
    if integrity != ["ok"]:
        raise AlertStoreIntegrityError("Database integrity_check failed.")
    if fk_violations:
        raise AlertStoreIntegrityError("Database foreign_key_check failed.")


def classify_database(conn: sqlite3.Connection) -> str:
    """Classify an opened database as ``"new"`` or ``"existing"``.

    Read-only; performs no writes. ``"new"`` is returned only for a
    genuinely empty database: ``user_version == 0``, no application
    identifier, and **zero** objects in ``sqlite_master`` (covers a
    just-created empty file and a header-only empty SQLite file).
    Any existing content under version 0 -- tables, indexes, views,
    triggers, or a foreign application_id -- is rejected as
    incompatible rather than assumed empty. ``"existing"`` requires
    full schema verification to pass.
    """
    try:
        user_version = _read_pragma_int(conn, "user_version")
        application_id = _read_pragma_int(conn, "application_id")
        objects = _object_inventory(conn)
    except AlertStoreIntegrityError:
        raise
    except (sqlite3.DatabaseError, sqlite3.Error, ValueError, TypeError) as exc:
        raise AlertStoreIntegrityError(
            "Database file is not a readable, compatible alert store."
        ) from exc

    if user_version == 0 and application_id == 0 and not objects:
        return "new"
    if user_version == cfg.STORE_SCHEMA_VERSION:
        verify_complete_schema(conn)
        return "existing"
    raise AlertStoreIntegrityError(
        "Existing database is incompatible with this alert store "
        f"(user_version={user_version}, application_id={application_id}, "
        f"objects={sorted(objects)!r}); refusing to modify or adopt it."
    )


def apply_pragmas(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    """Apply per-connection durability pragmas (called only after a
    database has been classified new/existing-compatible, except for
    the new-database path where the file is still schema-empty)."""
    row = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
    mode = str(row[0]).lower() if row else ""
    expected = "memory" if is_memory else "delete"
    if mode != expected:
        raise AlertStoreError(
            f"Could not establish {expected.upper()} journal mode (got {mode!r})."
        )
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")


def _rollback_quietly(conn: sqlite3.Connection) -> None:
    try:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    except sqlite3.Error:
        pass


def initialize_new_database(conn: sqlite3.Connection) -> None:
    """Create the store schema in a genuinely new database.

    The complete expected schema (versions, table, indexes) is
    verified inside the transaction **before** COMMIT. On any
    failure the transaction is rolled back and the error
    propagates; the underlying file is never deleted or replaced.
    """
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as exc:
        raise AlertStoreError("Could not begin schema initialization transaction.") from exc
    try:
        conn.execute(_CREATE_TABLE_SQL)
        for statement in _CREATE_INDEX_SQL:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version={int(cfg.STORE_SCHEMA_VERSION)}")
        conn.execute(f"PRAGMA application_id={int(cfg.STORE_APPLICATION_ID)}")
        _verify_schema_shape(conn)
        conn.execute("COMMIT")
    except AlertStoreIntegrityError:
        _rollback_quietly(conn)
        raise
    except sqlite3.Error as exc:
        _rollback_quietly(conn)
        raise AlertStoreError("Alert store schema initialization failed.") from exc
    # Post-commit full verification (includes integrity_check).
    verify_complete_schema(conn)
