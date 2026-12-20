"""Training pipeline for the DeepShield LightGBM multiclass model.

Validation-based early stopping is implemented as *block-wise* training:
the booster is trained for ``config.eval_block_rounds`` rounds at a time,
then evaluated on the full validation set in chunks (macro-F1 primary,
log loss secondary). A block only resets the patience counter when
macro-F1 improves by at least ``early_stopping_min_delta``; the absolute
best block (strict improvement) is snapshotted. This avoids depending on
LightGBM's built-in early stopping, which monitors the first configured
metric (log loss) and is therefore not equivalent to macro-F1 stopping.

Verified against LightGBM 4.7.0 (see docs/LIGHTGBM_MODEL.md):
- Block continuation via ``init_model`` requires
  ``Dataset(..., free_raw_data=False)``.
- No ``valid_sets`` are passed during training: LightGBM would otherwise
  evaluate the validation set after *every* round (quadratic overhead).
  Validation log loss is computed from block-end probabilities instead.
- The best booster is snapshotted at the moment a block becomes best;
  ``save_model``/``model_to_string`` ``num_iteration`` truncation did not
  reduce the tree count for multiclass boosters and is not relied upon.
- Block-wise continuation re-seeds LightGBM's RNGs per block segment, so
  block training is a valid reproducible procedure in its own right but
  is *not* numerically equivalent to one monolithic run.

Importing this module does not create directories, load data, or train.
Real-data training additionally requires the explicit
``--execute-real-training`` CLI flag (see ``main``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from src.models.lightgbm.config import (
    PROJECT_ROOT,
    LightGBMConfig,
    config_to_dict,
    unweighted_config,
    weighted_config,
    weighted_cap5_config,
)
from src.models.lightgbm.dataset import (
    load_class_weights,
    load_real_datasets,
    sample_weights_for_labels,
    validate_feature_label_arrays,
)
from src.models.lightgbm.metrics import (
    MetricsResult,
    confusion_dataframe,
    evaluate_in_chunks,
    metrics_to_dict,
    per_class_dataframe,
)

__all__ = [
    "EarlyStoppingDecision",
    "MacroF1EarlyStoppingTracker",
    "TrainingOutcome",
    "prepare_experiment_output_dir",
    "predict_proba_in_chunks",
    "train_model",
    "run_real_experiment",
    "main",
]

OUTPUT_SUBDIRS = ("configs", "checkpoints", "metrics", "reports")

# Historical/protected directories that LightGBM outputs must never target,
# even if a caller overrides output_root/reports_root programmatically.
_PROTECTED_OUTPUT_DIRS = [
    PROJECT_ROOT / "data/processed/deepshield_work/model_outputs/resmlp",
    PROJECT_ROOT / "data/processed/deepshield_work/preprocessed",
    PROJECT_ROOT / "data/processed/deepshield_work/class_weights",
    PROJECT_ROOT / "data/processed/deepshield_work/class_weights_cap5",
    PROJECT_ROOT / "data/processed/deepshield_work/baseline_samples",
    PROJECT_ROOT / "data/processed/deepshield_work/reports",
    PROJECT_ROOT / "data/processed/splits",
    PROJECT_ROOT / "models/baselines",
    PROJECT_ROOT / "reports/baseline_results",
    PROJECT_ROOT / "reports/final_evaluation",
    PROJECT_ROOT / "reports/splits",
    PROJECT_ROOT / "src/models/baselines",
    PROJECT_ROOT / "src/models/deepshield",
]


def _assert_output_not_protected(path: Path | str) -> None:
    """Refuse output destinations inside protected historical directories."""
    resolved = Path(path).resolve()
    for protected in _PROTECTED_OUTPUT_DIRS:
        protected_resolved = protected.resolve()
        if resolved == protected_resolved or resolved.is_relative_to(protected_resolved):
            raise ValueError(
                f"Refusing to write LightGBM output into protected directory: {path}."
            )


@dataclass(frozen=True)
class EarlyStoppingDecision:
    is_best: bool
    improved_for_patience: bool
    should_stop: bool
    best_round: int
    best_macro_f1: float
    patience_counter_blocks: int


class MacroF1EarlyStoppingTracker:
    """Block-wise macro-F1 tracker: absolute best vs patience improvement.

    Mirrors the semantics of the ResMLP tracker: a strict new high defines
    the best checkpoint, but the patience counter only resets when macro-F1
    improves over the patience-best by at least ``min_delta``.
    """

    def __init__(self, patience_blocks: int, min_delta: float) -> None:
        if patience_blocks <= 0:
            raise ValueError(f"patience_blocks must be positive, got {patience_blocks}.")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}.")
        self.patience_blocks = int(patience_blocks)
        self.min_delta = float(min_delta)
        self.best_macro_f1 = float("-inf")
        self.best_round = 0
        self.patience_best_macro_f1 = float("-inf")
        self.patience_counter_blocks = 0

    def update(self, rounds_completed: int, macro_f1: float) -> EarlyStoppingDecision:
        if rounds_completed <= 0:
            raise ValueError(f"rounds_completed must be positive, got {rounds_completed}.")
        if not math.isfinite(macro_f1):
            raise ValueError(f"Validation macro-F1 is non-finite: {macro_f1!r}.")

        is_best = macro_f1 > self.best_macro_f1
        if is_best:
            self.best_macro_f1 = float(macro_f1)
            self.best_round = int(rounds_completed)

        first = self.patience_best_macro_f1 == float("-inf")
        improved = first or macro_f1 >= self.patience_best_macro_f1 + self.min_delta
        if improved:
            self.patience_best_macro_f1 = float(macro_f1)
            self.patience_counter_blocks = 0
        else:
            self.patience_counter_blocks += 1

        return EarlyStoppingDecision(
            is_best=is_best,
            improved_for_patience=improved,
            should_stop=self.patience_counter_blocks >= self.patience_blocks,
            best_round=self.best_round,
            best_macro_f1=self.best_macro_f1,
            patience_counter_blocks=self.patience_counter_blocks,
        )


def prepare_experiment_output_dir(exp_dir: Path | str) -> Path:
    """Create a fresh experiment output directory (write-once guard).

    Raises ``FileExistsError`` if the directory already exists, so a
    completed experiment can never be overwritten by a rerun; use a new
    experiment name instead.
    """
    exp_dir = Path(exp_dir)
    _assert_output_not_protected(exp_dir)
    # Atomic write-once claim: os.mkdir without exist_ok succeeds for
    # exactly one caller; concurrent losers get FileExistsError here
    # instead of racing into shared subdirectories.
    exp_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(exp_dir)
    except FileExistsError:
        raise FileExistsError(
            f"Experiment output directory already exists: {exp_dir}. "
            "Refusing to overwrite historical artifacts; choose a new experiment_name."
        ) from None
    for sub in OUTPUT_SUBDIRS:
        (exp_dir / sub).mkdir()
    return exp_dir


def _prepare_reports_dir(reports_root: Path, experiment_name: str) -> Path:
    dest = Path(reports_root) / experiment_name
    _assert_output_not_protected(dest)
    if dest.exists():
        raise FileExistsError(
            f"Reports directory already exists: {dest}. Refusing to overwrite."
        )
    dest.mkdir(parents=True)
    return dest


def _preflight_output_destinations(
    config: LightGBMConfig,
) -> tuple[Path, Path]:
    """Verify both output destinations are fresh and unprotected.

    Called before any dataset is loaded in ``run_real_experiment`` so a
    doomed run fails immediately instead of after hours of training.
    """
    exp_dir = config.experiment_dir()
    reports_dir = Path(config.reports_root) / config.experiment_name
    _assert_output_not_protected(exp_dir)
    _assert_output_not_protected(reports_dir)
    if exp_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists: {exp_dir}. Refusing to overwrite."
        )
    if reports_dir.exists():
        raise FileExistsError(
            f"Reports directory already exists: {reports_dir}. Refusing to overwrite."
        )
    if config.use_class_weights:
        # Validate NPZ + metadata + expected raw cap together via the
        # loader's own rules (existence, shapes, ordering, cap pairing)
        # before any real dataset is loaded. The artifacts are tiny;
        # run_real_experiment re-loads them when building sample weights.
        load_class_weights(
            config.class_weights_npz,
            class_weights_metadata_path=config.class_weights_metadata_path,
            expected_raw_weight_cap=config.class_weight_raw_cap,
        )
    return exp_dir, reports_dir


@dataclass
class TrainingOutcome:
    best_booster: Any
    final_booster: Any
    best_round: int
    best_macro_f1: float
    best_metrics: MetricsResult
    history: list[dict[str, Any]] = field(default_factory=list)
    rounds_completed: int = 0
    stopped_early: bool = False


def predict_proba_in_chunks(
    booster: Any, X: np.ndarray, *, chunk_size: int = 50_000
) -> np.ndarray:
    """Predict probabilities for ``X`` chunk-by-chunk (float32 result)."""
    X = np.asarray(X)
    if len(X) == 0:
        raise ValueError("Cannot predict an empty array.")
    # LightGBM 4.7.0 Booster has no public num_class accessor; infer the
    # class width from the first chunk's prediction.
    first_end = min(chunk_size, len(X))
    first = np.asarray(booster.predict(X[:first_end]))
    out = np.empty((len(X), first.shape[1]), dtype=np.float32)
    out[:first_end] = first.astype(np.float32, copy=False)
    for start in range(first_end, len(X), chunk_size):
        end = min(start + chunk_size, len(X))
        out[start:end] = np.asarray(booster.predict(X[start:end]), dtype=np.float32)
    return out


def _save_booster_atomic(booster: Any, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        booster.save_model(str(tmp))
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: LightGBMConfig,
    *,
    class_names: list[str] | None = None,
    sample_weight: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    feature_names: list[str] | None = None,
) -> TrainingOutcome:
    """Train with block-wise validation macro-F1 early stopping.

    Pure computation on the arrays given (used on synthetic data in tests).
    If ``output_dir`` is given it is created write-once via
    :func:`prepare_experiment_output_dir` before training and the best
    booster, history, metrics, confusion matrices and a report are saved
    beneath it. No real datasets are loaded by this function.
    """
    X_train = np.ascontiguousarray(X_train, dtype=np.float32)
    X_val = np.ascontiguousarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Train/validation feature counts differ.")
    validate_feature_label_arrays(
        X_train, y_train,
        expected_num_features=X_train.shape[1], num_classes=config.num_class,
    )
    validate_feature_label_arrays(
        X_val, y_val,
        expected_num_features=X_val.shape[1], num_classes=config.num_class,
    )
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != y_train.shape:
            raise ValueError("sample_weight shape must match y_train.")
        if not np.isfinite(sample_weight).all() or (sample_weight <= 0).any():
            raise ValueError("sample_weight must be finite and strictly positive.")

    class_names = class_names or [f"class_{i}" for i in range(config.num_class)]
    if len(class_names) != config.num_class:
        raise ValueError("class_names length must equal num_class.")

    exp_dir: Path | None = None
    if output_dir is not None:
        exp_dir = prepare_experiment_output_dir(output_dir)
        (exp_dir / "configs" / "training_config.json").write_text(
            json.dumps(config_to_dict(config), indent=2) + "\n", encoding="utf-8"
        )

    params = config.to_lightgbm_params()
    # free_raw_data=False is required for init_model block continuation.
    train_set = lgb.Dataset(
        X_train, label=y_train, weight=sample_weight,
        feature_name=feature_names, free_raw_data=False,
    )
    # Deliberately no validation Dataset/valid_sets: passing valid_sets
    # would make LightGBM evaluate the full validation set after every
    # round. Validation happens once per block, in chunks, below.

    tracker = MacroF1EarlyStoppingTracker(config.patience_blocks, config.early_stopping_min_delta)
    booster = None
    best_booster: Any = None
    best_model_str: str | None = None
    best_metrics: MetricsResult | None = None
    history: list[dict[str, Any]] = []
    rounds_done = 0
    stopped_early = False
    train_start = time.perf_counter()

    while rounds_done < config.max_boost_rounds:
        block_start = time.perf_counter()
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=config.eval_block_rounds,
            init_model=booster,
        )
        rounds_done += config.eval_block_rounds
        block_seconds = time.perf_counter() - block_start

        metrics = evaluate_in_chunks(
            lambda chunk, b=booster: b.predict(chunk),
            X_val, y_val,
            num_classes=config.num_class,
            chunk_size=50_000,
        )
        decision = tracker.update(rounds_done, metrics.macro_f1)

        history.append(
            {
                "iteration_end": rounds_done,
                "val_log_loss": metrics.log_loss,
                "val_accuracy": metrics.accuracy,
                "val_macro_precision": metrics.macro_precision,
                "val_macro_recall": metrics.macro_recall,
                "val_macro_f1": metrics.macro_f1,
                "val_weighted_f1": metrics.weighted_f1,
                "block_seconds": float(block_seconds),
                "patience_counter_blocks": decision.patience_counter_blocks,
                "best_val_macro_f1": decision.best_macro_f1,
            }
        )
        if exp_dir is not None:
            # Flush after every block so an interrupted long run does not
            # silently lose the history of all completed blocks.
            pd.DataFrame(history).to_csv(
                exp_dir / "metrics" / "training_history.csv", index=False
            )

        if decision.is_best:
            best_metrics = metrics
            best_model_str = booster.model_to_string()
            if exp_dir is not None:
                _save_booster_atomic(booster, exp_dir / "checkpoints" / "best_model.txt")

        print(
            f"[{config.experiment_name}] round {rounds_done}/{config.max_boost_rounds} "
            f"| val_macro_f1={metrics.macro_f1:.6f} val_logloss={metrics.log_loss:.6f} "
            f"| best={decision.best_macro_f1:.6f}@{decision.best_round} "
            f"| patience={decision.patience_counter_blocks}/{config.patience_blocks} "
            f"| {block_seconds:.1f}s"
        )

        if decision.should_stop:
            stopped_early = True
            break

    total_seconds = time.perf_counter() - train_start
    if best_metrics is None or best_model_str is None:
        raise RuntimeError("Training finished without a valid best block.")
    best_booster = lgb.Booster(model_str=best_model_str)

    if exp_dir is not None:
        _save_booster_atomic(booster, exp_dir / "checkpoints" / "final_model.txt")
        pd.DataFrame(history).to_csv(exp_dir / "metrics" / "training_history.csv", index=False)

        summary = metrics_to_dict(best_metrics, class_names)
        summary.update(
            {
                "experiment": config.experiment_name,
                "algorithm": "LightGBM (native API, block-wise macro-F1 early stopping)",
                "best_round": int(tracker.best_round),
                "rounds_completed": int(rounds_done),
                "stopped_early": bool(stopped_early),
                "training_time_seconds": float(total_seconds),
                "training_rows": int(len(y_train)),
                "validation_rows": int(len(y_val)),
                "feature_count": int(X_train.shape[1]),
                "test_data_used": False,
                "class_weighted": bool(config.use_class_weights),
                "class_weight_raw_cap": (
                    float(config.class_weight_raw_cap) if config.use_class_weights else None
                ),
                "class_weights_npz": (
                    str(config.class_weights_npz) if config.use_class_weights else None
                ),
                "class_weights_metadata": (
                    str(config.class_weights_metadata_path)
                    if config.use_class_weights
                    else None
                ),
                "parameters": params,
                "lightgbm_version": lgb.__version__,
                "scikit_learn_version": sklearn.__version__,
                "verified": True,
            }
        )
        (exp_dir / "metrics" / "best_validation_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        per_class_dataframe(best_metrics, class_names).to_csv(
            exp_dir / "metrics" / "best_per_class_metrics.csv", index=False
        )
        confusion_dataframe(best_metrics.confusion_matrix, class_names).to_csv(
            exp_dir / "metrics" / "best_confusion_matrix.csv"
        )
        confusion_dataframe(best_metrics.confusion_matrix_normalized, class_names).to_csv(
            exp_dir / "metrics" / "best_confusion_matrix_normalized.csv"
        )
        _write_training_report(
            exp_dir / "reports" / "training_report.md",
            config=config,
            outcome_rounds=rounds_done,
            best_round=int(tracker.best_round),
            stopped_early=stopped_early,
            metrics=best_metrics,
            class_names=class_names,
            total_seconds=total_seconds,
        )

    return TrainingOutcome(
        best_booster=best_booster,
        final_booster=booster,
        best_round=int(tracker.best_round),
        best_macro_f1=float(tracker.best_macro_f1),
        best_metrics=best_metrics,
        history=history,
        rounds_completed=int(rounds_done),
        stopped_early=stopped_early,
    )


def _write_training_report(
    path: Path,
    *,
    config: LightGBMConfig,
    outcome_rounds: int,
    best_round: int,
    stopped_early: bool,
    metrics: MetricsResult,
    class_names: list[str],
    total_seconds: float,
) -> None:
    lines = [
        f"# DeepShield LightGBM Training Report — {config.experiment_name}",
        "",
        "## Configuration",
        f"- Objective: `{config.objective}` (num_class={config.num_class}), metric `{config.metric}`",
        f"- learning_rate={config.learning_rate}, num_leaves={config.num_leaves}, "
        f"max_depth={config.max_depth}, max_bin={config.max_bin}",
        f"- feature_fraction={config.feature_fraction}, bagging_fraction={config.bagging_fraction} "
        f"(freq={config.bagging_freq}), lambda_l1={config.lambda_l1}, lambda_l2={config.lambda_l2}",
        f"- min_data_in_leaf={config.min_data_in_leaf}, num_threads={config.num_threads}, seed={config.seed}",
        f"- Class weights used: {config.use_class_weights} "
        f"(raw cap={config.class_weight_raw_cap if config.use_class_weights else None}; "
        f"training only; validation unweighted)",
        f"- Early stopping: validation macro-F1, block={config.eval_block_rounds} rounds, "
        f"patience={config.early_stopping_patience_rounds} rounds, min_delta={config.early_stopping_min_delta}",
        f"- Max rounds: {config.max_boost_rounds} · LightGBM {lgb.__version__}",
        "",
        "## Run Summary",
        f"- Rounds completed: {outcome_rounds} · Best round: {best_round} · Stopped early: {stopped_early}",
        f"- Training time: {total_seconds:.2f} seconds",
        "- Test dataset accessed: `False`",
        "",
        "## Best Validation Metrics",
        f"- Accuracy: {metrics.accuracy:.6f}",
        f"- Macro precision / recall / F1: {metrics.macro_precision:.6f} / "
        f"{metrics.macro_recall:.6f} / {metrics.macro_f1:.6f}",
        f"- Weighted F1: {metrics.weighted_f1:.6f}",
        f"- Log loss: {metrics.log_loss}",
        "",
        "### Per-Class Validation Metrics (Best Round)",
        "| Index | Class | Precision | Recall | F1 | Support |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for i, name in enumerate(class_names):
        lines.append(
            f"| {i} | {name} | {metrics.per_class_precision[i]:.6f} | "
            f"{metrics.per_class_recall[i]:.6f} | {metrics.per_class_f1[i]:.6f} | "
            f"{int(metrics.per_class_support[i])} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_real_experiment(config: LightGBMConfig) -> dict[str, Any]:
    """Load real train/val data and run one approved experiment end-to-end.

    This is the *only* entry point that touches the real datasets. It
    refuses to start if the experiment output or reports directories
    already exist (write-once), and never reads the test split.
    """
    # Preflight BEFORE loading any dataset: both destinations must be
    # fresh and outside protected historical directories.
    exp_dir, _reports_preview = _preflight_output_destinations(config)

    X_train, y_train, X_val, y_val, metadata, class_names = load_real_datasets()
    features: list[str] = metadata["features"]

    sample_weight = None
    if config.use_class_weights:
        weights_by_class, weight_names = load_class_weights(
            config.class_weights_npz,
            class_weights_metadata_path=config.class_weights_metadata_path,
            expected_raw_weight_cap=config.class_weight_raw_cap,
        )
        if weight_names != class_names:
            raise RuntimeError("Class-weight ordering does not match metadata.")
        sample_weight = sample_weights_for_labels(y_train, weights_by_class)

    outcome = train_model(
        X_train, y_train, X_val, y_val, config,
        class_names=class_names,
        sample_weight=sample_weight,
        output_dir=exp_dir,
        feature_names=features,
    )

    # Tracked, lightweight summaries under reports/lightgbm_results/<exp>/.
    reports_dir = _prepare_reports_dir(Path(config.reports_root), config.experiment_name)
    for src_name in (
        "best_validation_metrics.json",
        "best_per_class_metrics.csv",
        "best_confusion_matrix.csv",
        "best_confusion_matrix_normalized.csv",
        "training_history.csv",
    ):
        shutil.copyfile(exp_dir / "metrics" / src_name, reports_dir / src_name)

    return {
        "experiment": config.experiment_name,
        "best_round": outcome.best_round,
        "rounds_completed": outcome.rounds_completed,
        "stopped_early": outcome.stopped_early,
        "best_val_macro_f1": outcome.best_macro_f1,
        "best_val_accuracy": outcome.best_metrics.accuracy,
        "best_val_log_loss": outcome.best_metrics.log_loss,
        "experiment_dir": str(exp_dir),
        "reports_dir": str(reports_dir),
        "test_data_used": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield LightGBM training (approval-gated).")
    parser.add_argument(
        "--experiment", choices=["unweighted", "weighted", "weighted_cap5"],
        default="unweighted",
        help="Experiment preset: unweighted (Exp1), weighted cap-20 (Exp2), "
        "or weighted cap-5 (Exp3).",
    )
    parser.add_argument(
        "--experiment-name", default=None,
        help="Override the preset experiment name. Must be a new, unused "
             "name: existing experiment/report directories are refused by "
             "preflight and are never overwritten. Omit to keep the preset "
             "default name.",
    )
    parser.add_argument(
        "--execute-real-training", action="store_true",
        help="Required acknowledgement to load real data and train. "
             "Pass ONLY after separate explicit training approval.",
    )
    args = parser.parse_args(argv)

    if not args.execute_real_training:
        print(
            "Refusing to start: real LightGBM training was NOT explicitly "
            "requested in this invocation (--execute-real-training missing). "
            "No datasets were loaded and nothing was trained."
        )
        return 2

    config_factory = {
        "unweighted": unweighted_config,
        "weighted": weighted_config,
        "weighted_cap5": weighted_cap5_config,
    }[args.experiment]
    overrides = (
        {"experiment_name": args.experiment_name}
        if args.experiment_name is not None
        else {}
    )
    # LightGBMConfig validation (in the factories) rejects unsafe names.
    # run_real_experiment() then re-checks both output destinations
    # (write-once + protected paths) before any dataset is loaded.
    config = config_factory(**overrides)
    summary = run_real_experiment(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
