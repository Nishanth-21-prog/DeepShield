"""Training pipeline for the DeepShield ResMLP intrusion detection model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.deepshield.config import (
    DEFAULT_CONFIG,
    ResMLPTrainingConfig,
    config_to_dict,
    configure_cpu_threads,
    set_random_seeds,
)
from src.models.deepshield.dataset import (
    DEFAULT_PREPROCESSING_METADATA,
    create_dataloaders,
    load_class_weights,
    load_datasets,
)
from src.models.deepshield.model import ResMLP

__all__ = [
    "ValidationResult",
    "EarlyStoppingDecision",
    "EarlyStoppingTracker",
    "load_class_names",
    "build_model",
    "train_one_epoch",
    "compute_validation_metrics",
    "evaluate_validation",
    "save_checkpoint_atomic",
    "save_validation_artifacts",
    "generate_training_report",
    "train",
    "main",
]


@dataclass(frozen=True)
class ValidationResult:
    """Container for full-split validation loss, aggregate metrics, and confusion matrices."""

    val_loss: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    per_class_support: np.ndarray
    confusion_matrix: np.ndarray
    confusion_matrix_normalized: np.ndarray
    num_samples: int


@dataclass(frozen=True)
class EarlyStoppingDecision:
    """Outcome of updating early-stopping and absolute-best state for one epoch."""

    is_best: bool
    improved_for_patience: bool
    should_stop: bool
    best_val_macro_f1: float
    best_epoch: int
    early_stopping_best_macro_f1: float
    early_stopping_counter: int


class EarlyStoppingTracker:
    """Tracks absolute best Macro F1 independently from patience-threshold improvements."""

    def __init__(self, patience: int = 8, min_delta: float = 0.001) -> None:
        if patience <= 0:
            raise ValueError(f"patience must be positive, got {patience}.")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}.")

        self.patience = patience
        self.min_delta = min_delta
        self.best_val_macro_f1: float = float("-inf")
        self.best_epoch: int = 0
        self.early_stopping_best_macro_f1: float = float("-inf")
        self.early_stopping_counter: int = 0

    def update(self, epoch: int, val_macro_f1: float) -> EarlyStoppingDecision:
        """Update tracker state for a completed epoch and return the decision."""
        if epoch <= 0:
            raise ValueError(f"epoch must be positive, got {epoch}.")
        if not math.isfinite(val_macro_f1):
            raise ValueError(f"Validation Macro F1 is non-finite: {val_macro_f1!r}")

        is_best = val_macro_f1 > self.best_val_macro_f1
        if is_best:
            self.best_val_macro_f1 = val_macro_f1
            self.best_epoch = epoch

        first_epoch = self.early_stopping_best_macro_f1 == float("-inf")
        improved_for_patience = (
            first_epoch
            or val_macro_f1 >= self.early_stopping_best_macro_f1 + self.min_delta
        )
        if improved_for_patience:
            self.early_stopping_best_macro_f1 = val_macro_f1
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1

        should_stop = self.early_stopping_counter >= self.patience
        return EarlyStoppingDecision(
            is_best=is_best,
            improved_for_patience=improved_for_patience,
            should_stop=should_stop,
            best_val_macro_f1=self.best_val_macro_f1,
            best_epoch=self.best_epoch,
            early_stopping_best_macro_f1=self.early_stopping_best_macro_f1,
            early_stopping_counter=self.early_stopping_counter,
        )


def load_class_names(
    metadata_path: Path | str = DEFAULT_PREPROCESSING_METADATA,
    num_classes: int = 15,
) -> list[str]:
    """Load class names ordered 0..num_classes-1 from preprocessing metadata."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    inverse_mapping: dict[str, str] = metadata["inverse_label_mapping"]
    if len(inverse_mapping) != num_classes:
        raise ValueError(
            f"Expected {num_classes} classes in metadata, got {len(inverse_mapping)}."
        )
    return [inverse_mapping[str(idx)] for idx in range(num_classes)]


def build_model(config: ResMLPTrainingConfig) -> ResMLP:
    """Construct the approved ResMLP model from configuration."""
    return ResMLP(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_blocks=config.num_blocks,
        head_dim=config.head_dim,
        num_classes=config.num_classes,
        block_dropout=config.block_dropout,
        head_dropout=config.head_dropout,
    )


def _batch_loss_denominator(criterion: nn.Module, labels: torch.Tensor) -> float:
    """Return the exact reduction denominator for a weighted or unweighted loss batch."""
    weight = getattr(criterion, "weight", None)
    if weight is not None:
        batch_denominator = float(weight[labels].sum().item())
    else:
        batch_denominator = float(labels.shape[0])

    if not math.isfinite(batch_denominator) or batch_denominator <= 0.0:
        raise RuntimeError(
            f"Batch loss denominator must be finite and positive, got {batch_denominator!r}."
        )
    return batch_denominator


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return the exact mean training loss."""
    if len(train_loader) == 0:
        raise ValueError("Training DataLoader is empty.")

    model.train()
    running_loss = 0.0
    total_denominator = 0.0

    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered: {loss.item()!r}")

        loss.backward()
        optimizer.step()

        batch_denominator = _batch_loss_denominator(criterion, labels)
        running_loss += float(loss.item()) * batch_denominator
        total_denominator += batch_denominator

    if not math.isfinite(total_denominator) or total_denominator <= 0.0:
        raise ValueError(
            f"Total training loss denominator must be finite and positive, got {total_denominator!r}."
        )

    return running_loss / total_denominator


def compute_validation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    val_loss: float,
    num_classes: int,
) -> ValidationResult:
    """Calculate aggregate, per-class, and confusion matrix metrics on predictions."""
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must be 1D arrays of equal length, "
            f"got {y_true.shape} and {y_pred.shape}."
        )
    if len(y_true) == 0:
        raise ValueError("Cannot compute validation metrics on empty predictions.")
    if not math.isfinite(val_loss):
        raise ValueError(f"Validation loss must be finite, got {val_loss!r}.")

    class_indices = np.arange(num_classes, dtype=np.int64)
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_indices,
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_indices,
        average="macro",
        zero_division=0,
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_indices,
        average="weighted",
        zero_division=0,
    )

    macro_f1_val = float(macro_f1)
    weighted_f1_val = float(weighted_f1)
    if not (
        math.isfinite(accuracy)
        and math.isfinite(macro_f1_val)
        and math.isfinite(weighted_f1_val)
    ):
        raise RuntimeError("Computed validation metrics contain non-finite values.")

    conf_mat = confusion_matrix(y_true, y_pred, labels=class_indices)
    row_sums = conf_mat.sum(axis=1, keepdims=True).astype(np.float64)
    conf_mat_norm = np.divide(
        conf_mat.astype(np.float64),
        row_sums,
        out=np.zeros_like(conf_mat, dtype=np.float64),
        where=row_sums > 0,
    )

    return ValidationResult(
        val_loss=float(val_loss),
        accuracy=accuracy,
        macro_f1=macro_f1_val,
        weighted_f1=weighted_f1_val,
        per_class_precision=np.asarray(precision, dtype=np.float64),
        per_class_recall=np.asarray(recall, dtype=np.float64),
        per_class_f1=np.asarray(f1, dtype=np.float64),
        per_class_support=np.asarray(support, dtype=np.int64),
        confusion_matrix=conf_mat,
        confusion_matrix_normalized=conf_mat_norm,
        num_samples=int(len(y_true)),
    )


def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> ValidationResult:
    """Evaluate model across the entire validation DataLoader without gradients."""
    if len(val_loader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    model.eval()
    running_loss = 0.0
    total_denominator = 0.0
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []

    with torch.inference_mode():
        for features, labels in val_loader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite validation loss encountered: {loss.item()!r}"
                )

            batch_denominator = _batch_loss_denominator(criterion, labels)
            running_loss += float(loss.item()) * batch_denominator
            total_denominator += batch_denominator

            preds = logits.argmax(dim=1)
            all_predictions.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    if not math.isfinite(total_denominator) or total_denominator <= 0.0:
        raise ValueError(
            f"Total validation loss denominator must be finite and positive, got {total_denominator!r}."
        )

    val_loss = running_loss / total_denominator
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)
    return compute_validation_metrics(y_true, y_pred, val_loss, num_classes)


def save_checkpoint_atomic(payload: dict[str, Any], target_path: Path | str) -> Path:
    """Write a PyTorch checkpoint to a temporary file and atomically replace target."""
    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return destination


def _build_checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    decision: EarlyStoppingDecision,
    config: ResMLPTrainingConfig,
    train_loss: float,
    val_result: ValidationResult,
    class_names: list[str],
) -> dict[str, Any]:
    """Assemble checkpoint state dictionary and training metadata."""
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_val_macro_f1": decision.best_val_macro_f1,
        "early_stopping_best_macro_f1": decision.early_stopping_best_macro_f1,
        "early_stopping_counter": decision.early_stopping_counter,
        "config": config_to_dict(config),
        "random_seed": config.seed,
        "training_metadata": {
            "best_epoch": decision.best_epoch,
            "train_loss": train_loss,
            "val_loss": val_result.val_loss,
            "val_accuracy": val_result.accuracy,
            "val_macro_f1": val_result.macro_f1,
            "val_weighted_f1": val_result.weighted_f1,
            "class_names": class_names,
            "device": config.device,
            "pytorch_version": torch.__version__,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def save_validation_artifacts(
    metrics_dir: Path,
    best_result: ValidationResult,
    best_epoch: int,
    epochs_completed: int,
    stopping_reason: str,
    total_training_seconds: float,
    class_names: list[str],
) -> None:
    """Write best-checkpoint validation metrics, per-class metrics, and confusion matrices."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)

    summary = {
        "best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "stopping_reason": stopping_reason,
        "total_training_seconds": float(total_training_seconds),
        "validation_samples": best_result.num_samples,
        "num_classes": num_classes,
        "val_loss": best_result.val_loss,
        "accuracy": best_result.accuracy,
        "macro_f1": best_result.macro_f1,
        "weighted_f1": best_result.weighted_f1,
        "class_names": class_names,
        "test_data_used": False,
    }
    (metrics_dir / "best_validation_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    per_class_df = pd.DataFrame(
        {
            "class_index": np.arange(num_classes, dtype=np.int64),
            "class_name": class_names,
            "precision": best_result.per_class_precision,
            "recall": best_result.per_class_recall,
            "f1_score": best_result.per_class_f1,
            "support": best_result.per_class_support,
        }
    )
    per_class_df.to_csv(metrics_dir / "best_per_class_metrics.csv", index=False)

    cm_df = pd.DataFrame(
        best_result.confusion_matrix,
        index=class_names,
        columns=class_names,
    )
    cm_df.index.name = "actual"
    cm_df.columns.name = "predicted"
    cm_df.to_csv(metrics_dir / "best_confusion_matrix.csv")

    cm_norm_df = pd.DataFrame(
        best_result.confusion_matrix_normalized,
        index=class_names,
        columns=class_names,
    )
    cm_norm_df.index.name = "actual"
    cm_norm_df.columns.name = "predicted"
    cm_norm_df.to_csv(metrics_dir / "best_confusion_matrix_normalized.csv")


def generate_training_report(
    report_path: Path,
    config: ResMLPTrainingConfig,
    trainable_params: int,
    best_epoch: int,
    best_result: ValidationResult,
    epochs_completed: int,
    stopping_reason: str,
    best_checkpoint_path: Path,
    latest_checkpoint_path: Path,
    total_training_seconds: float,
    class_names: list[str],
) -> None:
    """Write a concise Markdown summary report of the training run."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    per_class_lines = [
        "| Index | Class | Precision | Recall | F1 | Support |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for idx, name in enumerate(class_names):
        per_class_lines.append(
            f"| {idx} | {name} | "
            f"{best_result.per_class_precision[idx]:.6f} | "
            f"{best_result.per_class_recall[idx]:.6f} | "
            f"{best_result.per_class_f1[idx]:.6f} | "
            f"{int(best_result.per_class_support[idx])} |"
        )

    report = "\n".join(
        [
            "# DeepShield ResMLP Training Report",
            "",
            "## Architecture",
            f"- Model: `ResMLP`",
            f"- Input dimension: {config.input_dim}",
            f"- Hidden dimension: {config.hidden_dim}",
            f"- Residual blocks: {config.num_blocks} (dropout={config.block_dropout})",
            f"- Classification head dimension: {config.head_dim} (dropout={config.head_dropout})",
            f"- Output classes: {config.num_classes}",
            f"- Trainable parameters: {trainable_params:,}",
            "",
            "## Training Configuration",
            f"- Device: `{config.device}` (CPU threads={config.cpu_threads}, seed={config.seed})",
            f"- Max epochs: {config.max_epochs}",
            f"- Batch sizes: train={config.train_batch_size}, val={config.val_batch_size}",
            f"- Optimizer: {config.optimizer_name} (lr={config.learning_rate}, weight_decay={config.weight_decay}, betas={config.betas}, eps={config.eps})",
            f"- Loss: {config.loss_name} (weighted={config.use_class_weights}, reduction={config.loss_reduction})",
            f"- Scheduler: {config.scheduler_name} (mode={config.scheduler_mode}, factor={config.scheduler_factor}, patience={config.scheduler_patience}, min_lr={config.min_lr})",
            f"- Early stopping: monitor={config.early_stopping_metric}, patience={config.early_stopping_patience}, min_delta={config.early_stopping_min_delta}",
            "",
            "## Run Summary",
            f"- Epochs completed: {epochs_completed}",
            f"- Stopping reason: {stopping_reason}",
            f"- Best epoch: {best_epoch}",
            f"- Total training duration: {total_training_seconds:.2f} seconds",
            "- Test dataset accessed: `False` (`test.csv` was not loaded or evaluated)",
            "",
            "## Best Validation Metrics",
            f"- Validation loss: {best_result.val_loss:.6f}",
            f"- Validation accuracy: {best_result.accuracy:.6f}",
            f"- Validation Macro F1: {best_result.macro_f1:.6f}",
            f"- Validation Weighted F1: {best_result.weighted_f1:.6f}",
            "",
            "### Per-Class Validation Metrics (Best Checkpoint)",
            *per_class_lines,
            "",
            "## Checkpoint Locations",
            f"- Best model checkpoint: `{best_checkpoint_path}`",
            f"- Latest checkpoint: `{latest_checkpoint_path}`",
            "",
        ]
    )
    report_path.write_text(report, encoding="utf-8")


def train(config: ResMLPTrainingConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """Execute full ResMLP training on CPU using approved datasets and configuration."""
    if config.device != "cpu":
        raise ValueError(f"Only CPU execution is supported, got {config.device!r}.")

    set_random_seeds(config.seed)
    configure_cpu_threads(config.cpu_threads)
    device = torch.device(config.device)

    # Create output directories only when training starts.
    config.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    config.configs_dir.mkdir(parents=True, exist_ok=True)
    config.metrics_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    (config.configs_dir / "training_config.json").write_text(
        json.dumps(config_to_dict(config), indent=2) + "\n",
        encoding="utf-8",
    )

    class_names = load_class_names(num_classes=config.num_classes)
    class_weights = load_class_weights().to(device) if config.use_class_weights else None

    train_dataset, val_dataset = load_datasets()
    train_loader, val_loader = create_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_batch_size=config.train_batch_size,
        val_batch_size=config.val_batch_size,
        seed=config.seed,
    )

    model = build_model(config).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        reduction=config.loss_reduction,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=config.scheduler_mode,
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=config.min_lr,
    )
    tracker = EarlyStoppingTracker(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
    )

    best_checkpoint_path = config.checkpoints_dir / "best_model.pt"
    latest_checkpoint_path = config.checkpoints_dir / "latest_checkpoint.pt"

    history_rows: list[dict[str, Any]] = []
    best_result: ValidationResult | None = None
    stopping_reason = f"Reached maximum epochs ({config.max_epochs})"

    training_start = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        epoch_start = time.perf_counter()
        lr_start = float(optimizer.param_groups[0]["lr"])

        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_result = evaluate_validation(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=config.num_classes,
        )

        scheduler.step(val_result.macro_f1)
        lr_after = float(optimizer.param_groups[0]["lr"])

        decision = tracker.update(epoch=epoch, val_macro_f1=val_result.macro_f1)
        epoch_seconds = time.perf_counter() - epoch_start

        checkpoint_payload = _build_checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            decision=decision,
            config=config,
            train_loss=train_loss,
            val_result=val_result,
            class_names=class_names,
        )

        if decision.is_best:
            best_result = val_result
            save_checkpoint_atomic(checkpoint_payload, best_checkpoint_path)

        save_checkpoint_atomic(checkpoint_payload, latest_checkpoint_path)

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_result.val_loss,
                "val_accuracy": val_result.accuracy,
                "val_macro_f1": val_result.macro_f1,
                "val_weighted_f1": val_result.weighted_f1,
                "lr_start": lr_start,
                "lr_after_scheduler": lr_after,
                "early_stopping_counter": decision.early_stopping_counter,
                "best_val_macro_f1": decision.best_val_macro_f1,
                "epoch_seconds": epoch_seconds,
            }
        )
        pd.DataFrame(history_rows).to_csv(
            config.metrics_dir / "training_history.csv",
            index=False,
        )

        print(
            f"Epoch {epoch:02d}/{config.max_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_result.val_loss:.6f} | "
            f"Val Acc: {val_result.accuracy:.6f} | "
            f"Val Macro F1: {val_result.macro_f1:.6f} | "
            f"Best Macro F1: {decision.best_val_macro_f1:.6f} | "
            f"LR: {lr_start:.2e}->{lr_after:.2e} | "
            f"ES: {decision.early_stopping_counter}/{config.early_stopping_patience} | "
            f"Time: {epoch_seconds:.2f}s"
        )

        if decision.should_stop:
            stopping_reason = (
                f"Early stopping triggered at epoch {epoch} "
                f"(no improvement >= {config.early_stopping_min_delta} "
                f"for {config.early_stopping_patience} epochs)"
            )
            print(stopping_reason)
            break

    total_training_seconds = time.perf_counter() - training_start
    if best_result is None or tracker.best_epoch == 0:
        raise RuntimeError("Training completed without producing a valid best checkpoint.")

    epochs_completed = len(history_rows)
    save_validation_artifacts(
        metrics_dir=config.metrics_dir,
        best_result=best_result,
        best_epoch=tracker.best_epoch,
        epochs_completed=epochs_completed,
        stopping_reason=stopping_reason,
        total_training_seconds=total_training_seconds,
        class_names=class_names,
    )
    generate_training_report(
        report_path=config.reports_dir / "training_report.md",
        config=config,
        trainable_params=trainable_params,
        best_epoch=tracker.best_epoch,
        best_result=best_result,
        epochs_completed=epochs_completed,
        stopping_reason=stopping_reason,
        best_checkpoint_path=best_checkpoint_path,
        latest_checkpoint_path=latest_checkpoint_path,
        total_training_seconds=total_training_seconds,
        class_names=class_names,
    )

    return {
        "best_epoch": tracker.best_epoch,
        "best_val_macro_f1": tracker.best_val_macro_f1,
        "best_val_accuracy": best_result.accuracy,
        "best_val_weighted_f1": best_result.weighted_f1,
        "epochs_completed": epochs_completed,
        "stopping_reason": stopping_reason,
        "total_training_seconds": total_training_seconds,
        "best_checkpoint_path": str(best_checkpoint_path),
        "latest_checkpoint_path": str(latest_checkpoint_path),
    }


def main() -> None:
    """Run DeepShield ResMLP training with the default approved configuration."""
    summary = train(DEFAULT_CONFIG)
    print("\nTraining finished:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
