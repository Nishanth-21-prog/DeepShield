"""Centralized configuration and reproducibility utilities for ResMLP training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / "data/processed/deepshield_work/model_outputs/resmlp"
CHECKPOINTS_DIR = OUTPUT_ROOT / "checkpoints"
CONFIGS_DIR = OUTPUT_ROOT / "configs"
METRICS_DIR = OUTPUT_ROOT / "metrics"
REPORTS_DIR = OUTPUT_ROOT / "reports"

__all__ = [
    "PROJECT_ROOT",
    "OUTPUT_ROOT",
    "CHECKPOINTS_DIR",
    "CONFIGS_DIR",
    "METRICS_DIR",
    "REPORTS_DIR",
    "ResMLPTrainingConfig",
    "DEFAULT_CONFIG",
    "set_random_seeds",
    "configure_cpu_threads",
    "config_to_dict",
]


@dataclass(frozen=True)
class ResMLPTrainingConfig:
    """Approved configuration for DeepShield ResMLP architecture and training."""

    # Architecture
    input_dim: int = 65
    hidden_dim: int = 256
    num_blocks: int = 2
    head_dim: int = 128
    num_classes: int = 15
    block_dropout: float = 0.10
    head_dropout: float = 0.20

    # Training & execution
    max_epochs: int = 50
    train_batch_size: int = 1024
    val_batch_size: int = 2048
    seed: int = 42
    cpu_threads: int = 4
    device: str = "cpu"
    num_workers: int = 0
    pin_memory: bool = False

    # Optimizer (AdamW)
    optimizer_name: str = "AdamW"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    # Loss (weighted CrossEntropyLoss using precomputed class weights)
    loss_name: str = "CrossEntropyLoss"
    loss_reduction: str = "mean"
    use_class_weights: bool = True

    # Learning rate scheduler (ReduceLROnPlateau)
    scheduler_name: str = "ReduceLROnPlateau"
    scheduler_mode: str = "max"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    min_lr: float = 0.00001

    # Early stopping & checkpoint selection
    early_stopping_metric: str = "val_macro_f1"
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 0.001
    preserve_absolute_best_checkpoint: bool = True

    # Evaluation metrics
    primary_metric: str = "macro_f1"
    tracked_metrics: tuple[str, ...] = ("macro_f1", "accuracy", "weighted_f1")
    selection_metric: str = "val_macro_f1"

    # Output directories (not created on import)
    output_root: Path = OUTPUT_ROOT
    checkpoints_dir: Path = CHECKPOINTS_DIR
    configs_dir: Path = CONFIGS_DIR
    metrics_dir: Path = METRICS_DIR
    reports_dir: Path = REPORTS_DIR


DEFAULT_CONFIG = ResMLPTrainingConfig()


def set_random_seeds(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch CPU random seeds for reproducibility.

    This improves run-to-run consistency on CPU without guaranteeing strict
    bit-for-bit determinism across different hardware or library versions.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_cpu_threads(num_threads: int = 4) -> None:
    """Configure the number of intra-op CPU threads used by PyTorch."""
    if num_threads <= 0:
        raise ValueError(f"num_threads must be positive, got {num_threads}.")
    torch.set_num_threads(num_threads)


def _to_json_value(value: Any) -> Any:
    """Recursively convert configuration values into JSON-compatible types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_json_value(item) for item in value]
    if isinstance(value, list):
        return [_to_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    return value


def config_to_dict(config: ResMLPTrainingConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """Serialize a ResMLPTrainingConfig instance into a JSON-compatible dictionary."""
    return _to_json_value(asdict(config))
