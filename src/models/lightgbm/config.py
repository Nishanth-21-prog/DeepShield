"""Centralized configuration for the DeepShield LightGBM multiclass model.

All hyperparameters live here (frozen dataclass) so experiments can be
changed without touching training logic. Defaults are the approved
conservative preset from the implementation plan. Nothing in this module
creates directories or touches the datasets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import re
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data/processed/deepshield_work/preprocessed"
TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
PREPROCESSING_METADATA = DATA_DIR / "preprocessing_metadata.json"
CLASS_WEIGHTS_NPZ = (
    PROJECT_ROOT / "data/processed/deepshield_work/class_weights/class_weights.npz"
)
CLASS_WEIGHTS_METADATA = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/class_weights/class_weights_metadata.json"
)
CLASS_WEIGHTS_CAP5_DIR = (
    PROJECT_ROOT / "data/processed/deepshield_work/class_weights_cap5"
)
CLASS_WEIGHTS_CAP5_NPZ = CLASS_WEIGHTS_CAP5_DIR / "class_weights_cap5.npz"
CLASS_WEIGHTS_CAP5_METADATA = (
    CLASS_WEIGHTS_CAP5_DIR / "class_weights_cap5_metadata.json"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data/processed/deepshield_work/model_outputs/lightgbm"
)
REPORTS_ROOT = PROJECT_ROOT / "reports/lightgbm_results"

EXPECTED_NUM_FEATURES = 65
EXPECTED_NUM_CLASSES = 15
EXPECTED_TRAIN_ROWS = 1_976_604
EXPECTED_VAL_ROWS = 423_560

_EXPERIMENT_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_EXPERIMENT_NAME_MAX_LENGTH = 128

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "TRAIN_CSV",
    "VAL_CSV",
    "PREPROCESSING_METADATA",
    "CLASS_WEIGHTS_NPZ",
    "CLASS_WEIGHTS_METADATA",
    "CLASS_WEIGHTS_CAP5_DIR",
    "CLASS_WEIGHTS_CAP5_NPZ",
    "CLASS_WEIGHTS_CAP5_METADATA",
    "OUTPUT_ROOT",
    "REPORTS_ROOT",
    "EXPECTED_NUM_FEATURES",
    "EXPECTED_NUM_CLASSES",
    "EXPECTED_TRAIN_ROWS",
    "EXPECTED_VAL_ROWS",
    "LightGBMConfig",
    "unweighted_config",
    "weighted_config",
    "weighted_cap5_config",
    "config_to_dict",
]


@dataclass(frozen=True)
class LightGBMConfig:
    """Approved LightGBM multiclass configuration (one frozen preset)."""

    experiment_name: str = "lightgbm_unweighted"

    # LightGBM parameters
    objective: str = "multiclass"
    num_class: int = EXPECTED_NUM_CLASSES
    metric: str = "multi_logloss"
    boosting_type: str = "gbdt"
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    max_bin: int = 127
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l1: float = 0.0
    lambda_l2: float = 1.0
    min_data_in_leaf: int = 100
    num_threads: int = 4
    seed: int = 42
    deterministic: bool = True

    # Training loop / validation-based early stopping (macro-F1, block-wise)
    max_boost_rounds: int = 500
    eval_block_rounds: int = 25
    early_stopping_patience_rounds: int = 100
    early_stopping_min_delta: float = 0.001

    # Experiment switch: False = Experiment 1 (unweighted),
    # True = Experiment 2 (cap-20 weights) or Experiment 3 (cap-5 weights,
    # via weighted_cap5_config). The weight file paths and raw cap below
    # select which verified weight artifact is loaded; they are ignored
    # when use_class_weights is False.
    use_class_weights: bool = False
    class_weights_npz: Path = field(default=CLASS_WEIGHTS_NPZ)
    class_weights_metadata_path: Path = field(default=CLASS_WEIGHTS_METADATA)
    class_weight_raw_cap: float = 20.0

    # Output locations (created only when training actually runs)
    output_root: Path = field(default=OUTPUT_ROOT)
    reports_root: Path = field(default=REPORTS_ROOT)

    def __post_init__(self) -> None:
        if (
            len(self.experiment_name) > _EXPERIMENT_NAME_MAX_LENGTH
            or not _EXPERIMENT_NAME_RE.fullmatch(self.experiment_name)
        ):
            raise ValueError(
                "experiment_name must be a safe single directory name "
                f"(letters/digits/._-, max {_EXPERIMENT_NAME_MAX_LENGTH} chars), "
                f"got {self.experiment_name!r}."
            )
        if self.objective != "multiclass":
            raise ValueError(f"objective must be 'multiclass', got {self.objective!r}.")
        if self.num_class < 2:
            raise ValueError(f"num_class must be >= 2, got {self.num_class}.")
        if self.metric != "multi_logloss":
            raise ValueError(f"metric must be 'multi_logloss', got {self.metric!r}.")
        if self.boosting_type != "gbdt":
            raise ValueError(f"boosting_type must be 'gbdt', got {self.boosting_type!r}.")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}.")
        if self.num_leaves < 2:
            raise ValueError(f"num_leaves must be >= 2, got {self.num_leaves}.")
        if self.max_depth != -1 and self.max_depth < 1:
            raise ValueError(f"max_depth must be -1 or >= 1, got {self.max_depth}.")
        if not (2 <= self.max_bin <= 255):
            raise ValueError(f"max_bin must be in [2, 255], got {self.max_bin}.")
        if not (0.0 < self.feature_fraction <= 1.0):
            raise ValueError(f"feature_fraction must be in (0, 1], got {self.feature_fraction}.")
        if not (0.0 < self.bagging_fraction <= 1.0):
            raise ValueError(f"bagging_fraction must be in (0, 1], got {self.bagging_fraction}.")
        if self.bagging_freq < 0:
            raise ValueError(f"bagging_freq must be >= 0, got {self.bagging_freq}.")
        if self.lambda_l1 < 0 or self.lambda_l2 < 0:
            raise ValueError("lambda_l1/lambda_l2 must be >= 0.")
        if self.min_data_in_leaf < 1:
            raise ValueError(f"min_data_in_leaf must be >= 1, got {self.min_data_in_leaf}.")
        if self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads}.")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}.")
        if self.eval_block_rounds < 1:
            raise ValueError(f"eval_block_rounds must be >= 1, got {self.eval_block_rounds}.")
        if self.max_boost_rounds < self.eval_block_rounds:
            raise ValueError("max_boost_rounds must be >= eval_block_rounds.")
        if self.max_boost_rounds % self.eval_block_rounds != 0:
            raise ValueError("max_boost_rounds must be a multiple of eval_block_rounds.")
        if self.early_stopping_patience_rounds < self.eval_block_rounds:
            raise ValueError("early_stopping_patience_rounds must be >= eval_block_rounds.")
        if self.early_stopping_patience_rounds % self.eval_block_rounds != 0:
            raise ValueError(
                "early_stopping_patience_rounds must be a multiple of eval_block_rounds."
            )
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be >= 0.")
        if not math.isfinite(self.class_weight_raw_cap) or self.class_weight_raw_cap <= 0:
            raise ValueError(
                f"class_weight_raw_cap must be finite and > 0, got {self.class_weight_raw_cap!r}."
            )

    @property
    def patience_blocks(self) -> int:
        """Early-stopping patience expressed in evaluation blocks."""
        return self.early_stopping_patience_rounds // self.eval_block_rounds

    def experiment_dir(self) -> Path:
        """Unique (not-yet-created) output directory for this experiment."""
        return Path(self.output_root) / self.experiment_name

    def to_lightgbm_params(self) -> dict[str, Any]:
        """Return the canonical LightGBM parameter dictionary."""
        params: dict[str, Any] = {
            "objective": self.objective,
            "num_class": self.num_class,
            "metric": self.metric,
            "boosting_type": self.boosting_type,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "max_bin": self.max_bin,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_data_in_leaf": self.min_data_in_leaf,
            "num_threads": self.num_threads,
            "seed": self.seed,
            "data_random_seed": self.seed,
            "feature_fraction_seed": self.seed,
            "bagging_seed": self.seed,
            "deterministic": bool(self.deterministic),
            "verbose": -1,
        }
        return params


def unweighted_config(**overrides: Any) -> LightGBMConfig:
    """Experiment 1: unweighted LightGBM baseline."""
    base = LightGBMConfig(experiment_name="lightgbm_unweighted", use_class_weights=False)
    return replace(base, **overrides) if overrides else base


def weighted_config(**overrides: Any) -> LightGBMConfig:
    """Experiment 2: capped square-root inverse-frequency class weights."""
    base = LightGBMConfig(experiment_name="lightgbm_weighted", use_class_weights=True)
    return replace(base, **overrides) if overrides else base


def weighted_cap5_config(**overrides: Any) -> LightGBMConfig:
    """Experiment 3: capped square-root inverse-frequency weights, raw cap 5.

    Identical to ``weighted_config`` (Experiment 2) except for the
    experiment name, the cap-5 weight artifact paths, and the raw cap.
    """
    base = LightGBMConfig(
        experiment_name="lightgbm_weighted_cap5_run1",
        use_class_weights=True,
        class_weights_npz=CLASS_WEIGHTS_CAP5_NPZ,
        class_weights_metadata_path=CLASS_WEIGHTS_CAP5_METADATA,
        class_weight_raw_cap=5.0,
    )
    return replace(base, **overrides) if overrides else base


def _to_json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_json_value(v) for v in value]
    if isinstance(value, list):
        return [_to_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    return value


def config_to_dict(config: LightGBMConfig) -> dict[str, Any]:
    """Serialize a config to a JSON-compatible dictionary."""
    return _to_json_value(asdict(config))
