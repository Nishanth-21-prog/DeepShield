"""DeepShield Phase 6.2 frozen inference core.

Standalone prediction/detection over the already-selected frozen model
(``lightgbm_unweighted_run2``) for already-preprocessed 65-feature inputs.
Importing this package loads no dataset and no model. LightGBM is
imported when :mod:`src.inference.model` is imported (that module imports
the evaluator, which imports LightGBM at its top level) -- i.e. via
``FrozenDetector.load()`` / ``load_frozen_model`` -- not by a plain
``import src.inference``.

Typical production use::

    from src.inference import FrozenDetector

    detector = FrozenDetector.load()
    result = detector.detect_preprocessed_one(vector)  # (65,) float array

``confidence`` in results is the predicted-class probability and is NOT
calibrated. Raw-record preprocessing is available via
``RawRecordTransformer`` (Phase 6.3); CSV streaming, alerting, and any
Sentinel AI integration remain out of scope.
"""

from __future__ import annotations

from typing import Any

from src.inference.detection import ClassScore, DetectionResult
from src.inference.predictor import FrozenDetector
from src.inference.schema import FeatureSchema, load_feature_schema


def __getattr__(name: str) -> Any:
    # Lazy: importing src.inference.model pulls in the evaluator module
    # (and with it LightGBM); importing src.inference.preprocessing pulls
    # the training dataset loader. Keep plain `import src.inference` light.
    if name in {"FrozenModelIdentity", "load_frozen_model"}:
        from src.inference import model

        return getattr(model, name)
    if name in {"RawRecordTransformer", "load_raw_record_transformer"}:
        from src.inference import preprocessing

        return getattr(preprocessing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClassScore",
    "DetectionResult",
    "FeatureSchema",
    "FrozenDetector",
    "FrozenModelIdentity",
    "RawRecordTransformer",
    "load_feature_schema",
    "load_frozen_model",
    "load_raw_record_transformer",
]
