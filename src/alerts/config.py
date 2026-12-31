"""Constants for the Phase 7.2 alert core.

Leaf module: defines the alert schema/policy versions and the hard
bound mirroring the Phase 6 inference caps. No model, dataset, or
database is touched here. The batch/probability bounds are restated
(rather than imported) so the alert package stays independent; the
synthetic tests cross-check them against ``src.inference.config`` so
the copies cannot silently drift apart.
"""

ALERT_SCHEMA_VERSION = 1

SEVERITY_POLICY_VERSION = "uniform-medium-v1"

MAX_ALERT_BATCH_ROWS = 50_000

MAX_SOURCE_ID_LENGTH = 128

# Tolerance for the probability-row sum, mirroring the Phase 6
# predictor's PROBA_ROW_SUM_ATOL (src/inference/config.py).
PROBA_SUM_TOLERANCE = 1e-3

__all__ = [
    "ALERT_SCHEMA_VERSION",
    "SEVERITY_POLICY_VERSION",
    "MAX_ALERT_BATCH_ROWS",
    "MAX_SOURCE_ID_LENGTH",
    "PROBA_SUM_TOLERANCE",
]
