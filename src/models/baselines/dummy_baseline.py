"""DeepShield baseline 1: Majority-class Dummy Classifier."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data/processed/deepshield_work/preprocessed"
MODEL_DIR = ROOT / "models/baselines"
RESULT_DIR = ROOT / "reports/baseline_results/dummy_classifier"

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "val.csv"
METADATA_FILE = DATA_DIR / "preprocessing_metadata.json"

MODEL_FILE = MODEL_DIR / "dummy_classifier.joblib"


def load_labels(path, label_mapping):
    """Load and encode labels without loading feature columns."""
    frame = pd.read_csv(path, usecols=["Label"])
    labels = frame["Label"].map(label_mapping)

    if labels.isna().any():
        unknown = frame.loc[labels.isna(), "Label"].unique().tolist()
        raise ValueError(f"Unknown labels in {path.name}: {unknown}")

    return labels.to_numpy(dtype=np.int64)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(METADATA_FILE.read_text())

    if metadata.get("verified") is not True:
        raise RuntimeError("Preprocessing metadata is not verified.")

    label_mapping = metadata["label_mapping"]
    class_names = [
        name
        for name, index in sorted(
            label_mapping.items(), key=lambda item: item[1]
        )
    ]

    class_indices = np.arange(len(class_names))

    print("=" * 60)
    print("DEEPSHIELD — DUMMY CLASSIFIER BASELINE")
    print("=" * 60)

    print("\nLoading training labels...")
    y_train = load_labels(TRAIN_FILE, label_mapping)

    print("Loading validation labels...")
    y_val = load_labels(VAL_FILE, label_mapping)

    if len(y_train) == 0 or len(y_val) == 0:
        raise RuntimeError("Training or validation data is empty.")

    if not np.array_equal(np.unique(y_train), class_indices):
        raise RuntimeError("Training data does not contain all 15 classes.")

    if not np.array_equal(np.unique(y_val), class_indices):
        raise RuntimeError("Validation data does not contain all 15 classes.")

    # DummyClassifier requires X, but does not use its feature values.
    X_train = np.zeros((len(y_train), 1), dtype=np.uint8)
    X_val = np.zeros((len(y_val), 1), dtype=np.uint8)

    model = DummyClassifier(strategy="most_frequent")

    print("\nTraining majority-class baseline...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    print("Predicting validation labels...")
    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_seconds = time.perf_counter() - start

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
        y_val, predictions, labels=class_indices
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

    # Save model and experiment results.
    joblib.dump(model, MODEL_FILE)

    per_class.to_csv(RESULT_DIR / "per_class_metrics.csv", index=False)
    confusion.to_csv(RESULT_DIR / "confusion_matrix.csv")

    results = {
        "experiment": "DummyClassifier",
        "strategy": "most_frequent",
        "prediction_class": class_names[int(model.classes_[0])],
        "training_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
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
        "test_data_used": False,
        "class_names": class_names,
        "verified": True,
        "scikit_learn_version": sklearn.__version__,
    }

    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(results, indent=4) + "\n"
    )

    print("\n===== BASELINE RESULTS =====")
    print(f"Prediction class : {results['prediction_class']}")
    print(f"Accuracy         : {accuracy:.6f}")
    print(f"Macro precision : {macro[0]:.6f}")
    print(f"Macro recall    : {macro[1]:.6f}")
    print(f"Macro F1         : {macro[2]:.6f}")
    print(f"Weighted F1      : {weighted[2]:.6f}")
    print(f"Training time    : {training_seconds:.4f} seconds")
    print(f"Prediction time  : {prediction_seconds:.4f} seconds")

    print("\n===== SAVED FILES =====")
    print(MODEL_FILE.relative_to(ROOT))
    print((RESULT_DIR / "metrics.json").relative_to(ROOT))
    print((RESULT_DIR / "per_class_metrics.csv").relative_to(ROOT))
    print((RESULT_DIR / "confusion_matrix.csv").relative_to(ROOT))

    print("\nDUMMY BASELINE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
