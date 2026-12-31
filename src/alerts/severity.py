"""Severity policy for alerts (Phase 7.2, decision D7-2).

Severity is an alert-management classification assigned by this
module. It is not a model output, not a calibrated risk estimate, and
it must never be derived from the predicted-class confidence (which
is uncalibrated -- see ``src.inference.detection``).

The v1 policy is deliberately uniform: every valid attack-class
prediction receives ``Severity.MEDIUM``. Confidence is not even an
input to this module, so no confidence-based modifier can creep in.
Any future policy change requires a new ``SEVERITY_POLICY_VERSION``
and a recorded decision.

BENIGN is located by name (``BENIGN_CLASS_NAME``), never by assumed
class index, and unknown class names fail closed.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from src.alerts import config as cfg
from src.inference.schema import BENIGN_CLASS_NAME

__all__ = ["Severity", "severity_for_class_name", "SEVERITY_POLICY_VERSION"]

# Re-exported for callers that look for the policy version next to the
# policy. The single definition lives in src.alerts.config.
SEVERITY_POLICY_VERSION = cfg.SEVERITY_POLICY_VERSION


class Severity(str, Enum):
    """Alert severity vocabulary (v1 policy: only MEDIUM is assigned)."""

    MEDIUM = "medium"


def _validate_class_names(class_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(class_names, (str, bytes)) or not isinstance(class_names, Sequence):
        raise ValueError("class_names must be a sequence of class-name strings.")
    names = tuple(class_names)
    if not names:
        raise ValueError("class_names must be non-empty.")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"class_names entries must be non-empty strings, got {name!r}.")
    if len(set(names)) != len(names):
        raise ValueError("class_names must be unique.")
    if BENIGN_CLASS_NAME not in names:
        raise ValueError(
            f"class_names must include {BENIGN_CLASS_NAME!r} "
            "(BENIGN is located by name, never by assumed index)."
        )
    return names


def severity_for_class_name(
    predicted_class_name: str,
    *,
    class_names: Sequence[str],
) -> Severity:
    """Return the v1 severity for a predicted attack class.

    Every valid attack class maps to ``Severity.MEDIUM`` (D7-2);
    confidence plays no part. Unknown class names and BENIGN raise
    ``ValueError`` -- fail closed rather than guessing a severity.
    """
    names = _validate_class_names(class_names)
    if not isinstance(predicted_class_name, str) or not predicted_class_name.strip():
        raise ValueError(
            f"predicted_class_name must be a non-empty string, got {predicted_class_name!r}."
        )
    if predicted_class_name not in names:
        raise ValueError(
            f"Unknown predicted class {predicted_class_name!r}: not present in the "
            "schema class names. Refusing to assign a severity."
        )
    if predicted_class_name == BENIGN_CLASS_NAME:
        raise ValueError(
            "BENIGN predictions do not produce alerts and have no severity. "
            "Suppression is the caller's (conversion layer's) responsibility."
        )
    return Severity.MEDIUM
