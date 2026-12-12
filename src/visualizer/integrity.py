"""Frozen-model integrity verification for the visualizer (Phase V1).

Reuses the final evaluator's approved implementations
(``validate_config_identity``, ``validate_best_iteration``,
``load_and_validate_metadata``, ``load_and_verify_checkpoint``) — no
duplicate or weaker loader lives here. Verification hashes the checkpoint
and config and loads the booster **only** through that approved loader;
it never reads any dataset (validation data is not loaded for integrity
checks) and never touches the test split.
"""

from dataclasses import dataclass
from pathlib import Path

from src.evaluation.final_lightgbm_test_evaluation import (
    load_and_validate_metadata,
    load_and_verify_checkpoint,
    sha256_file,
    validate_best_iteration,
    validate_config_identity,
)
from src.visualizer import config as cfg


@dataclass(frozen=True)
class FrozenModelIntegrity:
    """Read-only summary of a verified frozen model (for later UI display)."""

    experiment: str
    checkpoint_path: str
    checkpoint_sha256: str
    config_path: str
    config_sha256: str
    best_iteration: int
    tree_count: int
    num_feature: int | None
    num_class: int | None
    features: tuple[str, ...]
    class_names: tuple[str, ...]
    label_mapping: dict


def verify_frozen_model(
    *,
    checkpoint_path=cfg.CHECKPOINT_PATH,
    config_path=cfg.CONFIG_PATH,
    validation_metrics_path=cfg.VALIDATION_METRICS_PATH,
    metadata_path=cfg.METADATA_PATH,
    expected_checkpoint_sha256=cfg.EXPECTED_CHECKPOINT_SHA256,
    expected_config_sha256=cfg.EXPECTED_CONFIG_SHA256,
    expected_experiment=cfg.EXPERIMENT_NAME,
    expected_best_iteration=cfg.EXPECTED_BEST_ITERATION,
    expected_tree_count=cfg.EXPECTED_TREE_COUNT,
    expected_feature_count=cfg.EXPECTED_FEATURE_COUNT,
    expected_class_count=cfg.EXPECTED_CLASS_COUNT,
    expected_metadata_test_rows=cfg.EXPECTED_METADATA_TEST_ROWS,
    booster_loader=None,
):
    """Fail-closed verification. Returns ``(booster, FrozenModelIntegrity)``.

    Order: config identity + config SHA-256, saved best-iteration check,
    preprocessing-metadata contract (verified, exact feature count,
    15-class mapping), then the approved checkpoint loader (basename +
    SHA-256 verified before loading; tree/feature/class counts checked).
    Any mismatch raises before a usable booster is returned.
    """
    config_path = Path(config_path)
    validate_config_identity(
        config_path, expected_experiment, expected_class_count
    )
    config_sha256 = sha256_file(config_path)
    if config_sha256 != expected_config_sha256:
        raise ValueError(
            f"Configuration SHA-256 mismatch: {config_sha256} "
            f"!= expected {expected_config_sha256}. Refusing."
        )
    validate_best_iteration(
        validation_metrics_path, expected_experiment, expected_best_iteration
    )
    features, class_names, label_mapping = load_and_validate_metadata(
        Path(metadata_path),
        expected_feature_count,
        expected_class_count,
        expected_metadata_test_rows,
    )
    booster, loader_info = load_and_verify_checkpoint(
        Path(checkpoint_path),
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_tree_count=expected_tree_count,
        expected_feature_count=expected_feature_count,
        expected_class_count=expected_class_count,
        booster_loader=booster_loader,
    )
    integrity = FrozenModelIntegrity(
        experiment=expected_experiment,
        checkpoint_path=loader_info["checkpoint_path"],
        checkpoint_sha256=loader_info["checkpoint_sha256"],
        config_path=str(config_path),
        config_sha256=config_sha256,
        best_iteration=int(expected_best_iteration),
        tree_count=int(loader_info["tree_count"]),
        num_feature=loader_info["num_feature"],
        num_class=loader_info["num_class"],
        features=tuple(features),
        class_names=tuple(class_names),
        label_mapping={k: int(v) for k, v in label_mapping.items()},
    )
    return booster, integrity


__all__ = ["FrozenModelIntegrity", "verify_frozen_model"]
