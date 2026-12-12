"""Frozen constants for the DeepShield visualizer (Phase V1 foundation).

Only the pinned Experiment 1 identity and the validation-split location
live here. Class names and feature ordering are *not* duplicated: they are
obtained at runtime from the verified preprocessing metadata.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/processed/deepshield_work/preprocessed"

EXPERIMENT_NAME = "lightgbm_unweighted_run2"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/model_outputs/lightgbm"
    / EXPERIMENT_NAME
    / "checkpoints/best_model.txt"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140"
)
CONFIG_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/model_outputs/lightgbm"
    / EXPERIMENT_NAME
    / "configs/training_config.json"
)
EXPECTED_CONFIG_SHA256 = (
    "9a1c6ddfedc0340aae80ea6f682b8c6f134a65f76e176d8834c1fdfc6ba15d99"
)
VALIDATION_METRICS_PATH = (
    PROJECT_ROOT
    / "reports/lightgbm_results"
    / EXPERIMENT_NAME
    / "best_validation_metrics.json"
)
METADATA_PATH = DATA_DIR / "preprocessing_metadata.json"

# The one and only dataset the visualizer may read (validation split).
VALIDATION_CSV_PATH = DATA_DIR / "val.csv"

EXPECTED_FEATURE_COUNT = 65
EXPECTED_CLASS_COUNT = 15
EXPECTED_BEST_ITERATION = 200
EXPECTED_TREE_COUNT = 3000
EXPECTED_VALIDATION_ROWS = 423_560
# Metadata contract value (not a data source): expected_rows.test.
EXPECTED_METADATA_TEST_ROWS = 423_559

DEFAULT_CHUNK_SIZE = 5_000
MAX_CHUNK_SIZE = 50_000

__all__ = [
    "PROJECT_ROOT",
    "EXPERIMENT_NAME",
    "CHECKPOINT_PATH",
    "EXPECTED_CHECKPOINT_SHA256",
    "CONFIG_PATH",
    "EXPECTED_CONFIG_SHA256",
    "VALIDATION_METRICS_PATH",
    "METADATA_PATH",
    "VALIDATION_CSV_PATH",
    "EXPECTED_FEATURE_COUNT",
    "EXPECTED_CLASS_COUNT",
    "EXPECTED_BEST_ITERATION",
    "EXPECTED_TREE_COUNT",
    "EXPECTED_VALIDATION_ROWS",
    "EXPECTED_METADATA_TEST_ROWS",
    "DEFAULT_CHUNK_SIZE",
    "MAX_CHUNK_SIZE",
]
