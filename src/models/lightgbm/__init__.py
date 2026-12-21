"""DeepShield LightGBM multiclass model package.

Importing this package does not load datasets, create directories, or
train anything. Training entry points live in ``src.models.lightgbm.train``
and are approval-gated (see docs/LIGHTGBM_MODEL.md).
"""

from src.models.lightgbm.config import (
    LightGBMConfig,
    config_to_dict,
    unweighted_config,
    weighted_config,
    weighted_cap5_config,
)

__all__ = [
    "LightGBMConfig",
    "config_to_dict",
    "unweighted_config",
    "weighted_config",
    "weighted_cap5_config",
]
