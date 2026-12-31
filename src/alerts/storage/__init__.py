"""SQLite alert storage (Phase 7.3).

Persists Phase 7.2 ``SecurityAlert`` objects in a local SQLite
database with strict initialization (new-vs-incompatible
classification, verified schema, secure file permissions),
transactional bounded insertion with deterministic alert-ID
duplicate handling, and bounded, parameterized retrieval through
the Phase 7.2 ``SecurityAlert.from_dict()`` contract.

Plain ``import src.alerts.storage`` is lazy (mirroring
``src.alerts``): no submodule -- and no database connection -- is
loaded until a name is accessed. Importing a storage submodule
does not import the inference runtime or LightGBM.

Typical use::

    from src.alerts.storage import AlertStore

    with AlertStore("alerts.db") as store:
        result = store.add_alerts(batch.alerts)
"""

from __future__ import annotations

from typing import Any

_STORE_NAMES = {"AlertStore", "AlertQuery", "InsertResult"}
_SCHEMA_NAMES = {"AlertStoreError", "AlertStoreIntegrityError"}
_CONFIG_NAMES = {
    "STORE_SCHEMA_VERSION",
    "MAX_ALERT_PAYLOAD_BYTES",
    "MAX_STORE_BATCH_ROWS",
    "MAX_QUERY_LIMIT",
}


def __getattr__(name: str) -> Any:
    if name in _STORE_NAMES:
        from src.alerts.storage import store

        return getattr(store, name)
    if name in _SCHEMA_NAMES:
        from src.alerts.storage.schema import AlertStoreError, AlertStoreIntegrityError

        return {"AlertStoreError": AlertStoreError, "AlertStoreIntegrityError": AlertStoreIntegrityError}[name]
    if name in _CONFIG_NAMES:
        from src.alerts.storage import config

        return getattr(config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AlertQuery",
    "AlertStore",
    "AlertStoreError",
    "AlertStoreIntegrityError",
    "InsertResult",
    "MAX_ALERT_PAYLOAD_BYTES",
    "MAX_QUERY_LIMIT",
    "MAX_STORE_BATCH_ROWS",
    "STORE_SCHEMA_VERSION",
]
