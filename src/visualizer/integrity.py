"""Frozen-model integrity verification for the visualizer (Phase V1).

Reuses the final evaluator's approved implementations
(``validate_config_identity``, ``validate_best_iteration``,
``load_and_validate_metadata``, ``load_and_verify_checkpoint``) — no
duplicate or weaker loader lives here. Verification hashes the checkpoint
and config and loads the booster **only** through that approved loader;
it never reads any dataset (validation data is not loaded for integrity
checks) and never touches the test split.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from src.evaluation.final_lightgbm_test_evaluation import (
    _default_booster_loader,
    load_and_validate_metadata,
    load_and_verify_checkpoint,
    sha256_file,
    validate_best_iteration,
    validate_config_identity,
)

# Boot stage labels (actual execution stages, V2.3). Displayed by the boot
# screen only as each operation starts/completes; see app.py/boot.py.
STAGE_CONFIG = "VERIFYING MODEL CONFIGURATION"
STAGE_METADATA = "VERIFYING PREPROCESSING METADATA"
STAGE_CHECKPOINT = "VERIFYING CHECKPOINT INTEGRITY"
STAGE_MODEL_LOAD = "LOADING LIGHTGBM MODEL"
STAGE_INFERENCE_INIT = "INITIALIZING INFERENCE ENGINE"


def _emit_stage(on_stage, stage, event, elapsed_seconds):
    """Notify the optional stage callback; UI failures never abort checks."""
    if on_stage is None:
        return
    try:
        on_stage(stage, event, elapsed_seconds)
    except Exception:  # noqa: BLE001 - progress display must not fail closed/open
        pass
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
    on_stage=None,
):
    """Fail-closed verification. Returns ``(booster, FrozenModelIntegrity)``.

    Order: config identity + config SHA-256, saved best-iteration check,
    preprocessing-metadata contract (verified, exact feature count,
    15-class mapping), then the approved checkpoint loader (basename +
    SHA-256 verified before loading; tree/feature/class counts checked).
    Any mismatch raises before a usable booster is returned.

    ``on_stage(stage, event, elapsed_seconds)`` (optional) reports genuine
    execution stages: ``started`` before an operation and ``completed`` /
    ``failed`` only after it succeeds/fails, with that stage's duration.
    The checkpoint-integrity stage completes at the moment the approved
    loader invokes the booster loader — i.e. after basename + SHA-256
    verification inside ``load_and_verify_checkpoint`` — and the model-load
    stage times the booster load itself. With no callback the verification
    path is exactly as before (no wrapper, no double hashing/loading).
    """
    config_path = Path(config_path)
    stage_started: dict[str, float] = {}
    current_stage: list[str] = []

    def _started(stage):
        current_stage[:] = [stage]
        stage_started[stage] = time.perf_counter()
        _emit_stage(on_stage, stage, "started", None)

    def _completed(stage):
        started_at = stage_started.get(stage)
        elapsed = time.perf_counter() - started_at if started_at else 0.0
        _emit_stage(on_stage, stage, "completed", elapsed)

    def _timed_booster_loader(path):
        # Invoked by load_and_verify_checkpoint only AFTER the checkpoint
        # basename + SHA-256 have been verified.
        _completed(STAGE_CHECKPOINT)
        _started(STAGE_MODEL_LOAD)
        booster_obj = (booster_loader or _default_booster_loader)(path)
        _completed(STAGE_MODEL_LOAD)
        return booster_obj

    try:
        _started(STAGE_CONFIG)
        validate_config_identity(
            config_path, expected_experiment, expected_class_count
        )
        config_sha256 = sha256_file(config_path)
        if config_sha256 != expected_config_sha256:
            raise ValueError(
                f"Configuration SHA-256 mismatch: {config_sha256} "
                f"!= expected {expected_config_sha256}. Refusing."
            )
        _completed(STAGE_CONFIG)

        _started(STAGE_METADATA)
        validate_best_iteration(
            validation_metrics_path, expected_experiment, expected_best_iteration
        )
        features, class_names, label_mapping = load_and_validate_metadata(
            Path(metadata_path),
            expected_feature_count,
            expected_class_count,
            expected_metadata_test_rows,
        )
        _completed(STAGE_METADATA)

        _started(STAGE_CHECKPOINT)
        booster, loader_info = load_and_verify_checkpoint(
            Path(checkpoint_path),
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_tree_count=expected_tree_count,
            expected_feature_count=expected_feature_count,
            expected_class_count=expected_class_count,
            booster_loader=_timed_booster_loader if on_stage is not None else booster_loader,
        )
    except BaseException:
        if on_stage is not None and current_stage:
            stage = current_stage[0]
            started_at = stage_started.get(stage)
            elapsed = time.perf_counter() - started_at if started_at else 0.0
            _emit_stage(on_stage, stage, "failed", elapsed)
        raise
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


__all__ = [
    "FrozenModelIntegrity", "verify_frozen_model",
    "STAGE_CONFIG", "STAGE_METADATA", "STAGE_CHECKPOINT",
    "STAGE_MODEL_LOAD", "STAGE_INFERENCE_INIT",
]
