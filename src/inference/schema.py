"""Canonical feature/class schema for the frozen model (Phase 6.2).

The ordered feature list and the class-index -> class-name mapping are
*not* duplicated here: they are read at load time from the verified
preprocessing metadata, reusing the training loader's contract validation
(``src.models.lightgbm.dataset.load_and_validate_metadata``). No
preprocessing statistic is loaded or applied in this phase -- callers
supply already-preprocessed features in exactly this order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.inference import config as cfg
from src.models.lightgbm.dataset import (
    load_and_validate_metadata,
    ordered_class_names,
)

BENIGN_CLASS_NAME = "BENIGN"


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered features and class names for the frozen 65x15 model."""

    features: tuple[str, ...]
    class_names: tuple[str, ...]
    label_mapping: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        features = tuple(self.features)
        class_names = tuple(self.class_names)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "class_names", class_names)

        if not features or any(not isinstance(f, str) or not f for f in features):
            raise ValueError("features must be non-empty strings.")
        if len(set(features)) != len(features):
            raise ValueError("Feature names must be unique.")
        if len(class_names) < 2 or any(
            not isinstance(c, str) or not c for c in class_names
        ):
            raise ValueError("class_names must contain at least two non-empty strings.")
        if len(set(class_names)) != len(class_names):
            raise ValueError("Class names must be unique.")
        if BENIGN_CLASS_NAME not in class_names:
            raise ValueError(
                f"Class names must include {BENIGN_CLASS_NAME!r} "
                "(BENIGN is located by name, never by assumed index)."
            )

        mapping = {str(k): int(v) for k, v in dict(self.label_mapping).items()}
        if not mapping:
            mapping = {name: idx for idx, name in enumerate(class_names)}
        expected = {name: idx for idx, name in enumerate(class_names)}
        if mapping != expected:
            raise ValueError(
                "label_mapping must map each class name to its index "
                f"in class_names order; got {mapping!r}."
            )
        object.__setattr__(self, "label_mapping", mapping)

    @property
    def num_features(self) -> int:
        return len(self.features)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def benign_index(self) -> int:
        """Index of BENIGN, located by name in the canonical mapping."""
        return self.class_names.index(BENIGN_CLASS_NAME)

    def validate_feature_names(self, names) -> None:
        """Require *names* to equal the canonical feature list exactly.

        Missing, extra, duplicated, or reordered names all raise
        ``ValueError`` describing the mismatch. Nothing is reordered or
        dropped silently: an incorrectly ordered named input is a caller
        bug that would otherwise produce silently wrong predictions.
        """
        actual = [str(n) for n in names]
        expected = list(self.features)
        if actual == expected:
            return
        missing = [f for f in expected if f not in actual]
        extra = [n for n in actual if n not in expected]
        duplicated = sorted({n for n in actual if actual.count(n) > 1})
        order = (
            "matches"
            if not missing and not extra and not duplicated
            else "differs"
        )
        raise ValueError(
            "Feature names do not match the frozen schema exactly "
            f"(missing={missing}, extra={extra}, duplicated={duplicated}, "
            f"order={order}). Expected (n, {len(expected)}) inputs whose "
            "columns are the metadata features in canonical order."
        )


def load_feature_schema(
    metadata_path: str | Path = cfg.METADATA_PATH,
    *,
    expected_num_features: int = cfg.EXPECTED_FEATURE_COUNT,
    expected_num_classes: int = cfg.EXPECTED_CLASS_COUNT,
) -> FeatureSchema:
    """Load and validate the canonical schema from preprocessing metadata.

    Reuses the training contract validation (verified flag, exact feature
    count/uniqueness, target column, consistent 15-class mappings). Row
    counts are deliberately *not* asserted: inference must not depend on
    any split's expected rows. Raises ``FileNotFoundError`` for a missing
    file and ``ValueError`` for any contract violation.
    """
    metadata: dict[str, Any] = load_and_validate_metadata(
        Path(metadata_path),
        expected_num_features=int(expected_num_features),
        expected_num_classes=int(expected_num_classes),
    )
    return FeatureSchema(
        features=tuple(metadata["features"]),
        class_names=tuple(ordered_class_names(metadata)),
        label_mapping={k: int(v) for k, v in metadata["label_mapping"].items()},
    )


__all__ = ["BENIGN_CLASS_NAME", "FeatureSchema", "load_feature_schema"]
