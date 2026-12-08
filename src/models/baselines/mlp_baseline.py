"""DeepShield baseline 4: Weighted and unweighted PyTorch MLP."""

import gc
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data/processed/deepshield_work/preprocessed"
SAMPLE_FILE = (
    ROOT / "data/processed/deepshield_work/baseline_samples/"
    "random_forest_train_100k.csv"
)
WEIGHT_FILE = (
    ROOT / "data/processed/deepshield_work/class_weights/"
    "class_weights.npz"
)
METADATA_FILE = DATA_DIR / "preprocessing_metadata.json"

MODEL_DIR = ROOT / "models/baselines"
RESULT_DIR = ROOT / "reports/baseline_results"

SEED = 42
BATCH_SIZE = 2048
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001
NUM_WORKERS = 0
CHUNK_SIZE = 50_000


class DeepShieldMLP(nn.Module):
    def __init__(self, input_features, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def load_validation_labels(path, label_mapping):
    frame = pd.read_csv(path, usecols=["Label"])
    encoded = frame["Label"].map(label_mapping)

    if encoded.isna().any():
        raise ValueError("Unknown validation label.")

    return encoded.to_numpy(dtype=np.int64)


def load_validation_features(path, features):
    """Load validation features in chunks to control memory."""
    chunks = []

    for number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=features,
            dtype={feature: np.float32 for feature in features},
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        values = chunk.to_numpy(dtype=np.float32, copy=True)

        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite validation features detected.")

        chunks.append(values)
        del values, chunk

        print(f"  Loaded validation chunk {number}")

    return np.concatenate(chunks, axis=0)


def evaluate(model, X_val, y_val, class_indices):
    model.eval()
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(X_val), BATCH_SIZE):
            batch = torch.from_numpy(
                X_val[start:start + BATCH_SIZE]
            )
            logits = model(batch)
            predictions.append(
                logits.argmax(dim=1).cpu().numpy()
            )

    predictions = np.concatenate(predictions)

    accuracy = accuracy_score(y_val, predictions)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_val,
        predictions,
        labels=class_indices,
        zero_division=0,
    )

    macro = precision_recall_fscore_support(
        y_val,
        predictions,
        labels=class_indices,
        average="macro",
        zero_division=0,
    )

    weighted = precision_recall_fscore_support(
        y_val,
        predictions,
        labels=class_indices,
        average="weighted",
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=class_indices,
    )

    return (
        predictions,
        accuracy,
        precision,
        recall,
        f1,
        support,
        macro,
        weighted,
        matrix,
    )


def run_experiment(
    experiment_name,
    X_train,
    y_train,
    X_val,
    y_val,
    features,
    class_names,
    class_indices,
    class_weights,
):
    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 60)

    set_seed()

    model = DeepShieldMLP(
        input_features=len(features),
        num_classes=len(class_names),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=False,
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None
    history = []

    print("\nTraining MLP...")
    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.0
        total_records = 0

        for batch_X, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_records += len(batch_y)

        average_loss = total_loss / total_records

        (
            predictions,
            accuracy,
            precision,
            recall,
            f1,
            support,
            macro,
            weighted,
            matrix,
        ) = evaluate(
            model,
            X_val,
            y_val,
            class_indices,
        )

        macro_f1 = float(macro[2])
        epoch_seconds = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "training_loss": float(average_loss),
            "validation_accuracy": float(accuracy),
            "validation_macro_f1": macro_f1,
            "epoch_seconds": float(epoch_seconds),
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Loss: {average_loss:.6f} | "
            f"Val accuracy: {accuracy:.6f} | "
            f"Val macro F1: {macro_f1:.6f} | "
            f"Time: {epoch_seconds:.2f}s"
        )

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        del (
            predictions,
            precision,
            recall,
            f1,
            support,
            macro,
            weighted,
            matrix,
        )

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    training_seconds = time.perf_counter() - training_start

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation macro F1: {best_macro_f1:.6f}")

    print("\nFinal evaluation using best checkpoint...")
    prediction_start = time.perf_counter()

    (
        predictions,
        accuracy,
        precision,
        recall,
        f1,
        support,
        macro,
        weighted,
        matrix,
    ) = evaluate(
        model,
        X_val,
        y_val,
        class_indices,
    )

    prediction_seconds = time.perf_counter() - prediction_start

    per_class = pd.DataFrame({
        "class_index": class_indices,
        "class_name": class_names,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support,
    })

    confusion = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )
    confusion.index.name = "actual"
    confusion.columns.name = "predicted"

    model_path = MODEL_DIR / f"{experiment_name}.pt"
    result_path = RESULT_DIR / experiment_name
    result_path.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": best_state,
        "input_features": len(features),
        "num_classes": len(class_names),
        "features": features,
        "class_names": class_names,
        "best_epoch": best_epoch,
        "architecture": [128, 64],
        "dropout": [0.3, 0.2],
    }, model_path)

    per_class.to_csv(
        result_path / "per_class_metrics.csv",
        index=False,
    )
    confusion.to_csv(result_path / "confusion_matrix.csv")

    pd.DataFrame(history).to_csv(
        result_path / "training_history.csv",
        index=False,
    )

    results = {
        "experiment": experiment_name,
        "algorithm": "PyTorch MLP",
        "training_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "feature_count": len(features),
        "number_of_classes": len(class_names),
        "accuracy": float(accuracy),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "training_time_seconds": float(training_seconds),
        "prediction_time_seconds": float(prediction_seconds),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "class_weighted": class_weights is not None,
        "test_data_used": False,
        "parameters": {
            "architecture": [128, 64],
            "dropout": [0.3, 0.2],
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "random_seed": SEED,
        },
        "verified": True,
        "pytorch_version": torch.__version__,
    }

    (result_path / "metrics.json").write_text(
        json.dumps(results, indent=4) + "\n"
    )

    print("\n===== RESULTS =====")
    print(f"Accuracy         : {accuracy:.6f}")
    print(f"Macro precision : {macro[0]:.6f}")
    print(f"Macro recall    : {macro[1]:.6f}")
    print(f"Macro F1         : {macro[2]:.6f}")
    print(f"Weighted F1      : {weighted[2]:.6f}")
    print(f"Training time    : {training_seconds:.2f} seconds")
    print(f"Prediction time  : {prediction_seconds:.2f} seconds")
    print(f"Best epoch       : {best_epoch}")
    print(f"Saved model      : {model_path.relative_to(ROOT)}")

    del (
        model,
        best_state,
        predictions,
        per_class,
        confusion,
        matrix,
        train_dataset,
        loader,
    )
    gc.collect()

    return results


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    metadata = json.loads(METADATA_FILE.read_text())

    if metadata.get("verified") is not True:
        raise RuntimeError("Preprocessing metadata is not verified.")

    features = metadata["features"]
    label_mapping = metadata["label_mapping"]

    class_names = [
        name for name, _ in sorted(
            label_mapping.items(),
            key=lambda item: item[1],
        )
    ]
    class_indices = np.arange(len(class_names))

    print("=" * 60)
    print("DEEPSHIELD — PYTORCH MLP BASELINES")
    print("=" * 60)
    print("PyTorch:", torch.__version__)
    print("Device: CPU")
    print("CPU threads:", torch.get_num_threads())

    print("\nLoading class weights...")
    with np.load(WEIGHT_FILE, allow_pickle=False) as saved:
        weight_labels = saved["labels"].tolist()
        weight_indices = saved["class_indices"]
        weights = saved["weights"].astype(np.float32)

    if weight_labels != class_names:
        raise RuntimeError("Class weight label order mismatch.")

    if not np.array_equal(weight_indices, class_indices):
        raise RuntimeError("Class weight index mismatch.")

    print("\nLoading 100,000-record training sample...")
    sample = pd.read_csv(
        SAMPLE_FILE,
        dtype={feature: np.float32 for feature in features},
    )

    if sample.columns.tolist() != features + ["Label"]:
        raise RuntimeError("Training sample feature order mismatch.")

    encoded = sample["Label"].map(label_mapping)

    if encoded.isna().any():
        raise RuntimeError("Unknown training label.")

    X_train = sample[features].to_numpy(
        dtype=np.float32,
        copy=True,
    )
    y_train = encoded.to_numpy(dtype=np.int64)

    del sample, encoded
    gc.collect()

    if not np.isfinite(X_train).all():
        raise RuntimeError("Non-finite training features detected.")

    if not np.array_equal(np.unique(y_train), class_indices):
        raise RuntimeError("Training sample does not contain all classes.")

    print("Training rows:", len(y_train))
    print("Features:", len(features))
    print("Classes:", len(class_names))

    print("\nLoading validation labels...")
    y_val = load_validation_labels(
        DATA_DIR / "val.csv",
        label_mapping,
    )

    if not np.array_equal(np.unique(y_val), class_indices):
        raise RuntimeError("Validation data does not contain all classes.")

    print("Validation rows:", len(y_val))
    print("\nLoading validation features...")
    X_val = load_validation_features(
        DATA_DIR / "val.csv",
        features,
    )

    if len(X_val) != len(y_val):
        raise RuntimeError("Validation feature/label count mismatch.")

    print("Validation feature shape:", X_val.shape)
    print("\nTest dataset will not be accessed.")

    results = []

    results.append(run_experiment(
        "mlp_unweighted",
        X_train,
        y_train,
        X_val,
        y_val,
        features,
        class_names,
        class_indices,
        None,
    ))

    del X_val
    gc.collect()

    print("\nReloading validation features for weighted experiment...")
    X_val = load_validation_features(
        DATA_DIR / "val.csv",
        features,
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
    )

    results.append(run_experiment(
        "mlp_weighted",
        X_train,
        y_train,
        X_val,
        y_val,
        features,
        class_names,
        class_indices,
        class_weights,
    ))

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        RESULT_DIR / "mlp_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("MLP EXPERIMENTS COMPLETED")
    print("=" * 60)
    print(comparison[[
        "experiment",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "training_time_seconds",
        "best_epoch",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
