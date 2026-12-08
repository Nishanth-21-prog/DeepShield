"""DeepShield baseline 3: Weighted and unweighted SGD classifiers."""

import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import SGDClassifier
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

CHUNK_SIZE = 50_000
RANDOM_SEED = 42

MAX_ITER = 1000
TOLERANCE = 1e-3
ALPHA = 1e-4


def load_validation_labels(path, label_mapping):
    frame = pd.read_csv(path, usecols=["Label"])
    encoded = frame["Label"].map(label_mapping)

    if encoded.isna().any():
        raise ValueError("Unknown label in validation dataset.")

    return encoded.to_numpy(dtype=np.int64)


def predict_validation(model, path, features):
    """Predict validation records in chunks to control memory usage."""
    predictions = []

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=features,
            dtype={feature: np.float32 for feature in features},
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        X = chunk.to_numpy(dtype=np.float32, copy=True)

        if not np.isfinite(X).all():
            raise RuntimeError("Non-finite validation features detected.")

        predictions.append(model.predict(X))
        del X, chunk

        print(f"  Validation chunk {chunk_number} completed")

    return np.concatenate(predictions)


def run_experiment(
    experiment_name,
    X_train,
    y_train,
    y_val,
    features,
    class_names,
    class_indices,
    class_weight,
):
    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 60)

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        learning_rate="optimal",
        shuffle=True,
        random_state=RANDOM_SEED,
        class_weight=class_weight,
        n_jobs=2,
    )

    print("\nTraining SGD Classifier...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    print(f"Training completed in {training_seconds:.2f} seconds")
    print("Iterations used:", int(model.n_iter_))

    print("\nPredicting validation data...")
    start = time.perf_counter()

    predictions = predict_validation(
        model,
        DATA_DIR / "val.csv",
        features,
    )

    prediction_seconds = time.perf_counter() - start

    if len(predictions) != len(y_val):
        raise RuntimeError("Validation prediction count mismatch.")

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

    model_path = MODEL_DIR / f"{experiment_name}.joblib"
    result_path = RESULT_DIR / experiment_name
    result_path.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    per_class.to_csv(
        result_path / "per_class_metrics.csv",
        index=False,
    )
    confusion.to_csv(result_path / "confusion_matrix.csv")

    results = {
        "experiment": experiment_name,
        "algorithm": "SGDClassifier",
        "loss": "log_loss",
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
        "iterations": int(model.n_iter_),
        "test_data_used": False,
        "class_weighted": class_weight is not None,
        "parameters": {
            "loss": "log_loss",
            "penalty": "l2",
            "alpha": ALPHA,
            "max_iter": MAX_ITER,
            "tol": TOLERANCE,
            "learning_rate": "optimal",
            "random_state": RANDOM_SEED,
            "n_jobs": 2,
        },
        "verified": True,
        "scikit_learn_version": sklearn.__version__,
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
    print(f"Iterations       : {model.n_iter_}")
    print(f"Saved model      : {model_path.relative_to(ROOT)}")

    del model, predictions, per_class, confusion, matrix
    gc.collect()

    return results


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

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
    print("DEEPSHIELD — SGD CLASSIFIER BASELINES")
    print("=" * 60)

    print("\nLoading class weights...")
    with np.load(WEIGHT_FILE, allow_pickle=False) as saved:
        weight_labels = saved["labels"].tolist()
        weight_indices = saved["class_indices"]
        weights = saved["weights"].astype(np.float64)

    if weight_labels != class_names:
        raise RuntimeError("Class weight label order mismatch.")

    if not np.array_equal(weight_indices, class_indices):
        raise RuntimeError("Class weight index mismatch.")

    class_weight = {
        int(index): float(weight)
        for index, weight in zip(class_indices, weights)
    }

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
    print("\nTest dataset will not be accessed.")

    results = []

    results.append(run_experiment(
        "sgd_unweighted",
        X_train,
        y_train,
        y_val,
        features,
        class_names,
        class_indices,
        None,
    ))

    results.append(run_experiment(
        "sgd_weighted",
        X_train,
        y_train,
        y_val,
        features,
        class_names,
        class_indices,
        class_weight,
    ))

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        RESULT_DIR / "sgd_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("SGD EXPERIMENTS COMPLETED")
    print("=" * 60)
    print(comparison[[
        "experiment",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "training_time_seconds",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
