"""Fail-closed loading of the frozen booster (Phase 6.2).

This module reuses the evaluator's already-verified identity checks
(``src/evaluation/final_lightgbm_test_evaluation.py``) rather than
reimplementing or weakening them, and adds the two checks the visualizer
pioneered: the training-config SHA-256 and the booster feature-name
cross-check. Verification order is always:

1. LightGBM version (real loader only),
2. config identity + config SHA-256,
3. saved best-iteration record,
4. preprocessing-metadata schema (65 features / 15 classes / BENIGN),
5. checkpoint basename + SHA-256 -- verified *before* the booster loader
   is invoked (inside ``load_and_verify_checkpoint``),
6. tree/feature/class counts and booster ``feature_name()`` vs. schema.

Any mismatch raises before a usable booster is returned. ``booster_loader``
is the synthetic-test seam: injected loaders still pass through the
config identity + SHA-256, best-iteration, schema, and checkpoint
basename/SHA-256 checks on the injected files, but two checks are
bypassed in that case (see ``load_frozen_model``): the LightGBM version
assert and the booster ``feature_name()`` cross-check when the injected
booster does not expose it. Production callers should use
``FrozenDetector.load()``, which exposes no identity overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.evaluation.final_lightgbm_test_evaluation import (
    load_and_verify_checkpoint,
    sha256_file,
    validate_best_iteration,
    validate_config_identity,
)
from src.inference import config as cfg
from src.inference.schema import FeatureSchema, load_feature_schema


# Sentinel for "resolve the pinned default from cfg at call time" (see
# load_frozen_model). Call-time resolution lets synthetic tests monkeypatch
# src.inference.config identity constants for positive FrozenDetector.load()
# coverage; production values are exactly the pinned constants.
_UNSET = object()


@dataclass(frozen=True)
class FrozenModelIdentity:
    """Verified identity of a loaded frozen booster."""

    experiment: str
    checkpoint_path: str
    checkpoint_sha256: str
    config_path: str
    config_sha256: str
    best_iteration: int
    tree_count: int
    schema: FeatureSchema

    def __post_init__(self) -> None:
        for name in ("experiment", "checkpoint_path", "checkpoint_sha256",
                     "config_path", "config_sha256"):
            value = getattr(self, name)
            if not value or not isinstance(value, str):
                raise ValueError(f"FrozenModelIdentity.{name} must be a non-empty string.")
        for name in ("best_iteration", "tree_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) < 1:
                raise ValueError(f"FrozenModelIdentity.{name} must be a positive integer.")
            object.__setattr__(self, name, int(value))
        if not isinstance(self.schema, FeatureSchema):
            raise ValueError("FrozenModelIdentity.schema must be a FeatureSchema.")

    @property
    def features(self) -> tuple[str, ...]:
        return self.schema.features

    @property
    def class_names(self) -> tuple[str, ...]:
        return self.schema.class_names


def load_frozen_model(
    *,
    checkpoint_path=_UNSET,
    config_path=_UNSET,
    validation_metrics_path=_UNSET,
    metadata_path=_UNSET,
    expected_checkpoint_sha256=_UNSET,
    expected_config_sha256=_UNSET,
    expected_experiment=_UNSET,
    expected_best_iteration=_UNSET,
    expected_tree_count=_UNSET,
    expected_feature_count=_UNSET,
    expected_class_count=_UNSET,
    expected_lightgbm_version=_UNSET,
    booster_loader=None,
) -> tuple[Any, FrozenModelIdentity]:
    """Verify identity, then load. Returns ``(booster, identity)``.

    Lower-level seam: this function accepts ``expected_*`` overrides for
    synthetic tests. Production callers must use
    ``FrozenDetector.load()``, which pins every expectation to
    ``src.inference.config`` and exposes no overrides.

    Unset parameters resolve to the pinned ``cfg`` constants **at call
    time** (so tests can monkeypatch ``cfg`` identity constants and still
    exercise the production ``FrozenDetector.load()`` path positively
    against temporary fixtures). ``validation_metrics_path=None``
    explicitly skips the saved best-iteration file check (the tree-count
    check in step 6 still binds the booster to the expected best
    iteration); this skip is unavailable via ``FrozenDetector.load()``.
    When ``booster_loader`` is injected, the LightGBM version assert
    (step 1) does not run and the ``feature_name()`` cross-check (step 6)
    is skipped if the injected booster does not expose it.
    """
    # Resolve pinned defaults at call time.
    checkpoint_path = cfg.CHECKPOINT_PATH if checkpoint_path is _UNSET else checkpoint_path
    config_path = cfg.CONFIG_PATH if config_path is _UNSET else config_path
    validation_metrics_path = (
        cfg.VALIDATION_METRICS_PATH if validation_metrics_path is _UNSET else validation_metrics_path
    )
    metadata_path = cfg.METADATA_PATH if metadata_path is _UNSET else metadata_path
    expected_checkpoint_sha256 = (
        cfg.EXPECTED_CHECKPOINT_SHA256
        if expected_checkpoint_sha256 is _UNSET
        else expected_checkpoint_sha256
    )
    expected_config_sha256 = (
        cfg.EXPECTED_CONFIG_SHA256 if expected_config_sha256 is _UNSET else expected_config_sha256
    )
    expected_experiment = cfg.EXPERIMENT_NAME if expected_experiment is _UNSET else expected_experiment
    expected_best_iteration = (
        cfg.EXPECTED_BEST_ITERATION if expected_best_iteration is _UNSET else expected_best_iteration
    )
    expected_tree_count = cfg.EXPECTED_TREE_COUNT if expected_tree_count is _UNSET else expected_tree_count
    expected_feature_count = (
        cfg.EXPECTED_FEATURE_COUNT if expected_feature_count is _UNSET else expected_feature_count
    )
    expected_class_count = (
        cfg.EXPECTED_CLASS_COUNT if expected_class_count is _UNSET else expected_class_count
    )
    expected_lightgbm_version = (
        cfg.EXPECTED_LIGHTGBM_VERSION
        if expected_lightgbm_version is _UNSET
        else expected_lightgbm_version
    )
    if booster_loader is None:
        # Real path only: the frozen booster must be loaded by the exact
        # LightGBM version that produced/verified it. Injected synthetic
        # loaders are exempt -- they never touch a real model file.
        import lightgbm as lgb

        if lgb.__version__ != expected_lightgbm_version:
            raise ValueError(
                f"LightGBM version {lgb.__version__} != expected "
                f"{expected_lightgbm_version}; refusing to load the frozen booster."
            )

    config_path = Path(config_path)
    validate_config_identity(config_path, expected_experiment, expected_class_count)
    actual_config_sha256 = sha256_file(config_path)
    if actual_config_sha256 != expected_config_sha256:
        raise ValueError(
            f"Configuration SHA-256 mismatch: {actual_config_sha256} "
            f"!= expected {expected_config_sha256}. Refusing."
        )

    if validation_metrics_path is not None:
        validate_best_iteration(
            Path(validation_metrics_path),
            expected_experiment,
            expected_best_iteration,
        )

    schema = load_feature_schema(
        Path(metadata_path),
        expected_num_features=int(expected_feature_count),
        expected_num_classes=int(expected_class_count),
    )

    # Basename + checkpoint SHA-256 are verified inside this call BEFORE
    # booster_loader is invoked; tree/feature/class counts are checked
    # on the loaded booster.
    booster, loader_info = load_and_verify_checkpoint(
        Path(checkpoint_path),
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_tree_count=int(expected_tree_count),
        expected_feature_count=int(expected_feature_count),
        expected_class_count=int(expected_class_count),
        booster_loader=booster_loader,
    )

    # Cross-check the booster's own feature names (recorded at training
    # time from the same metadata) against the canonical schema. Boosters
    # that do not expose feature_name() (synthetic test doubles) skip
    # this check, mirroring the evaluator's optional-count pattern; the
    # real LightGBM Booster always exposes it.
    feature_name = getattr(booster, "feature_name", None)
    if callable(feature_name):
        booster_features = [str(n) for n in feature_name()]
        if booster_features != list(schema.features):
            raise ValueError(
                "Booster feature_name() does not match the metadata feature "
                f"order (booster={booster_features[:3]}..., "
                f"schema={list(schema.features)[:3]}..., "
                f"counts {len(booster_features)} vs {schema.num_features}). Refusing."
            )

    if int(loader_info["tree_count"]) != int(expected_tree_count):
        raise ValueError(
            f"Booster tree count {loader_info['tree_count']} != expected {expected_tree_count}."
        )

    identity = FrozenModelIdentity(
        experiment=str(expected_experiment),
        checkpoint_path=str(loader_info["checkpoint_path"]),
        checkpoint_sha256=str(loader_info["checkpoint_sha256"]),
        config_path=str(config_path),
        config_sha256=str(actual_config_sha256),
        best_iteration=int(expected_best_iteration),
        tree_count=int(loader_info["tree_count"]),
        schema=schema,
    )
    return booster, identity


__all__ = ["FrozenModelIdentity", "load_frozen_model"]
