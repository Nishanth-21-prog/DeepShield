"""Constants and hard bounds for the Phase 7.3 SQLite alert store.

Leaf module. Batch-size bounds are reused from the Phase 7.2 alert
core (``src.alerts.config``) rather than duplicated, so the store
cannot silently drift from the conversion layer's caps; the
synthetic tests cross-check the identity.
"""

from src.alerts import config as alert_cfg

STORE_SCHEMA_VERSION = 1

# PRAGMA application_id magic ("ALRT") marking a database created by
# this store. Together with user_version it distinguishes a genuine
# store database from an unrelated/incompatible SQLite file that
# merely happens to have user_version=0.
STORE_APPLICATION_ID = 0x414C5254

DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 60.0

# Insertion batches reuse the Phase 7.2 conversion bound.
MAX_STORE_BATCH_ROWS = alert_cfg.MAX_ALERT_BATCH_ROWS

# Bounded serialized payload per alert (a production 15-class alert
# is ~1 KiB; 64 KiB is generous headroom while still bounding the
# unbounded lengths the pure core permits). Enforced in Python
# before any write, from the exact bytes that would be stored.
MAX_ALERT_PAYLOAD_BYTES = 65_536

# Bounded retrieval.
DEFAULT_QUERY_LIMIT = 100
MAX_QUERY_LIMIT = 1_000
MAX_QUERY_OFFSET = 1_000_000

ALLOWED_DB_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})

__all__ = [
    "STORE_SCHEMA_VERSION",
    "STORE_APPLICATION_ID",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_TIMEOUT_SECONDS",
    "MAX_STORE_BATCH_ROWS",
    "MAX_ALERT_PAYLOAD_BYTES",
    "DEFAULT_QUERY_LIMIT",
    "MAX_QUERY_LIMIT",
    "MAX_QUERY_OFFSET",
    "ALLOWED_DB_SUFFIXES",
]
