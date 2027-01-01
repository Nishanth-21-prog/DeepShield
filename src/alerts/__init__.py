"""DeepShield alerts (Phases 7.2-7.4): pure alert core, SQLite store,
streaming integration, and alert CLI support.

``SecurityAlert`` objects are created from attack-class
``DetectionResult`` predictions only; BENIGN predictions are
suppressed. Every alert receives uniform MEDIUM severity under
policy ``uniform-medium-v1`` -- severity is an alert-management
classification, not a model output.

``confidence_uncalibrated`` in alerts is the frozen booster's
predicted-class probability copied verbatim from the detection. It
is **not calibrated** and must not be treated as a probability that
an attack truly occurred. Alerts carry no blocking, mitigation, or
automated-action capability. The pure core (Phase 7.2) performs no
storage or I/O; persistence lives in ``src.alerts.storage``
(Phase 7.3) and streaming composition in ``src.alerts.streaming``
(Phase 7.4), reachable lazily through this package.

Plain ``import src.alerts`` is lazy: names are resolved via
``__getattr__`` (mirroring ``src.inference``) and no submodule --
and no model runtime -- is loaded. Importing an alert *submodule*
(e.g. ``src.alerts.conversion``) initializes the existing Phase 6
``src.inference`` package along the way, which can load the
predictor module; it does not load LightGBM or the
model/preprocessing/CSV-streaming runtime.

Typical use::

    from src.alerts import alert_from_detection

    alert = alert_from_detection(
        result, source_row_index=row_index, schema=schema
    )  # None for BENIGN predictions
"""

from __future__ import annotations

from typing import Any

_MODEL_NAMES = {"SecurityAlert"}
_SEVERITY_NAMES = {"Severity", "severity_for_class_name"}
_CONVERSION_NAMES = {
    "BatchAlertResult",
    "alert_from_detection",
    "alerts_from_batch",
    "iter_alerts_from_batches",
}
_CONFIG_NAMES = {"ALERT_SCHEMA_VERSION", "SEVERITY_POLICY_VERSION"}
_STREAMING_NAMES = {
    "BatchPersistResult",
    "StreamSummary",
    "iter_persist_alert_batches",
    "process_csv_to_alerts",
}


def __getattr__(name: str) -> Any:
    if name in _MODEL_NAMES:
        from src.alerts import model

        return getattr(model, name)
    if name in _SEVERITY_NAMES:
        from src.alerts import severity

        return getattr(severity, name)
    if name in _CONVERSION_NAMES:
        from src.alerts import conversion

        return getattr(conversion, name)
    if name in _CONFIG_NAMES:
        from src.alerts import config

        return getattr(config, name)
    if name in _STREAMING_NAMES:
        from src.alerts import streaming

        return getattr(streaming, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALERT_SCHEMA_VERSION",
    "BatchAlertResult",
    "BatchPersistResult",
    "SEVERITY_POLICY_VERSION",
    "SecurityAlert",
    "Severity",
    "StreamSummary",
    "alert_from_detection",
    "alerts_from_batch",
    "iter_alerts_from_batches",
    "iter_persist_alert_batches",
    "process_csv_to_alerts",
    "severity_for_class_name",
]
