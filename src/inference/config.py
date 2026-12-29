"""Pinned frozen-model identity for the Phase 6.2 inference core.

These constants identify the already-selected model
(``lightgbm_unweighted_run2``). The same identity was previously restated in
``src/evaluation/final_lightgbm_test_evaluation.py`` and
``src/visualizer/config.py``; this module is the inference package's single
copy, and the synthetic tests cross-check it against those modules so the
copies cannot silently drift apart.

Nothing here opens the checkpoint, loads a model, or touches any dataset.
The default paths point at the existing verified artifacts; tests inject
temporary synthetic paths and hashes instead.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_NAME = "lightgbm_unweighted_run2"

_MODEL_DIR = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/model_outputs/lightgbm"
    / EXPERIMENT_NAME
)

CHECKPOINT_PATH = _MODEL_DIR / "checkpoints/best_model.txt"
CONFIG_PATH = _MODEL_DIR / "configs/training_config.json"

# Recorded in docs/LIGHTGBM_MODEL_SELECTION.md (artifact hashes) and pinned
# identically by the evaluator and visualizer configs.
EXPECTED_CHECKPOINT_SHA256 = (
    "c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140"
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
METADATA_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/preprocessed/preprocessing_metadata.json"
)
PREPROCESSING_PARAMS_PATH = (
    METADATA_PATH.parent / "preprocessing_parameters.npz"
)

# SHA-256 of preprocessing_parameters.npz (train-fitted medians/centers/
# scales). Established at Phase 6.3 Gate 0: file size (1159 bytes) and
# SHA-256 verified against the pre-existing Phase 5 anchor
# HISTORICAL_PRESERVATION_MANIFEST.csv (line 19) before pinning; the NPZ
# was not parsed during verification. The transformer verifies this hash
# before np.load is ever called.
EXPECTED_PREPROCESSING_PARAMS_SHA256 = (
    "5623f914e1af71353d039c873dd8cea397b31e47c7dd4a592f0c79e134f0d044"
)

EXPECTED_FEATURE_COUNT = 65
EXPECTED_CLASS_COUNT = 15
EXPECTED_BEST_ITERATION = 200
EXPECTED_TREE_COUNT = 3000  # 200 iterations x 15 classes, multiclass snapshot

# The frozen booster was produced by, and must be loaded with, this exact
# LightGBM version (requirements/lightgbm.txt, requirements.lock.txt).
EXPECTED_LIGHTGBM_VERSION = "4.7.0"

# Probability row-sum tolerance, matching the evaluator and visualizer.
PROBA_ROW_SUM_ATOL = 1e-3

# Hard ceiling for caller-configured row-sum tolerance (Phase 6.2 review
# remediation): a tolerance above this would accept probability rows whose
# deviation from 1 is itself evidence of invalid model output. The default
# above (1e-3) is unchanged; the ceiling only bounds misconfiguration.
MAX_PROBA_ROW_SUM_ATOL = 0.01

DEFAULT_CHUNK_SIZE = 10_000
MAX_BATCH_ROWS = 50_000

DEFAULT_TOP_K = 3

SCHEMA_VERSION = 1

__all__ = [
    "PROJECT_ROOT",
    "EXPERIMENT_NAME",
    "CHECKPOINT_PATH",
    "CONFIG_PATH",
    "EXPECTED_CHECKPOINT_SHA256",
    "EXPECTED_CONFIG_SHA256",
    "VALIDATION_METRICS_PATH",
    "METADATA_PATH",
    "PREPROCESSING_PARAMS_PATH",
    "EXPECTED_PREPROCESSING_PARAMS_SHA256",
    "EXPECTED_FEATURE_COUNT",
    "EXPECTED_CLASS_COUNT",
    "EXPECTED_BEST_ITERATION",
    "EXPECTED_TREE_COUNT",
    "EXPECTED_LIGHTGBM_VERSION",
    "PROBA_ROW_SUM_ATOL",
    "MAX_PROBA_ROW_SUM_ATOL",
    "DEFAULT_CHUNK_SIZE",
    "MAX_BATCH_ROWS",
    "DEFAULT_TOP_K",
    "SCHEMA_VERSION",
]
