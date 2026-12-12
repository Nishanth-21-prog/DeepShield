"""Synthetic-only tests for the V1 visualizer foundation.

Temporary files and fake boosters only. The real checkpoint, real
validation CSV, and real test CSV are never loaded or accessed.
Run: .venv/bin/python -m unittest tests.test_visualizer_synthetic -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.visualizer import data_loader
from src.visualizer.data_loader import ValidationPathError, resolve_validation_path
from src.visualizer.inference import FrozenModelPredictor
from src.visualizer.integrity import verify_frozen_model

FEATURES = ["f0", "f1", "f2"]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}


class FakeBooster:
    """Deterministic booster: intended class = round(X[:,0]), p=0.8 on it."""

    def __init__(self, num_classes=3, trees=10, n_features=3, mode="ok"):
        self._num_classes = num_classes
        self._trees = trees
        self._n_features = n_features
        self.mode = mode
        self.calls = []

    def num_trees(self):
        return self._trees

    def num_feature(self):
        return self._n_features

    def num_class(self):
        return self._num_classes

    def predict(self, X, num_iteration=None):
        self.calls.append((len(X), num_iteration))
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        if self.mode == "bad_shape":
            return np.zeros((len(X), self._num_classes - 1))
        rest = 0.2 / (self._num_classes - 1) if self._num_classes > 1 else 0.0
        proba = np.full((len(X), self._num_classes), rest, dtype=float)
        proba[np.arange(len(X)), intended] = 0.8
        if self.mode == "negative":
            proba[0, 0] = -0.1
        elif self.mode == "nan":
            proba[0, 0] = np.nan
        elif self.mode == "inf":
            proba[0, 0] = np.inf
        elif self.mode == "bad_sum":
            proba = proba * 2.0
        elif self.mode == "above_one":
            proba[0, int(intended[0])] = 1.5
            proba = proba / proba.sum(axis=1, keepdims=True) * 1.0
            proba[0, int(intended[0])] = 1.5  # row sum now > 1 as well
        return proba


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    lines.extend(",".join(str(v) for v in row) for row in rows)
    path.write_text("\n".join(lines) + "\n")
    return path


def good_rows(n=5):
    # f0 encodes intended prediction; label encodes ground truth.
    return [[i % 3, 0, 0, CLASS_NAMES[i % 3]] for i in range(n)]


class ValidationPathGuardTests(unittest.TestCase):
    def test_exact_validation_path_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            permitted = write_csv(
                Path(td) / "val.csv", [*FEATURES, "Label"], good_rows()
            )
            resolved = resolve_validation_path(
                permitted, permitted_path=permitted
            )
            self.assertEqual(resolved, permitted.resolve())
            chunks = list(
                data_loader.iter_validation_chunks(
                    FEATURES, MAPPING,
                    candidate_path=permitted, permitted_path=permitted,
                    chunk_size=2, expected_rows=5,
                )
            )
            self.assertEqual([len(X) for X, _ in chunks], [2, 2, 1])

    def test_arbitrary_path_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            permitted = write_csv(tmp / "val.csv", [*FEATURES, "Label"], good_rows())
            other = write_csv(tmp / "other.csv", [*FEATURES, "Label"], good_rows())
            with self.assertRaises(ValidationPathError):
                resolve_validation_path(other, permitted_path=permitted)

    def test_test_named_path_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            permitted = write_csv(tmp / "val.csv", [*FEATURES, "Label"], good_rows())
            test_named = write_csv(
                tmp / "test.csv", [*FEATURES, "Label"], good_rows()
            )
            with self.assertRaises(ValidationPathError):
                resolve_validation_path(test_named, permitted_path=permitted)
            # Renamed copy with a val-like name in another directory: still rejected.
            renamed = write_csv(
                tmp / "sub" / "val.csv", [*FEATURES, "Label"], good_rows()
            )
            with self.assertRaises(ValidationPathError):
                resolve_validation_path(renamed, permitted_path=permitted)

    def test_symlink_outside_rejected_symlink_inside_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            permitted = write_csv(tmp / "val.csv", [*FEATURES, "Label"], good_rows())
            outside = write_csv(tmp / "outside.csv", [*FEATURES, "Label"], good_rows())
            link_out = tmp / "link_out.csv"
            link_out.symlink_to(outside)
            with self.assertRaises(ValidationPathError):
                resolve_validation_path(link_out, permitted_path=permitted)
            link_in = tmp / "link_in.csv"
            link_in.symlink_to(permitted)
            self.assertEqual(
                resolve_validation_path(link_in, permitted_path=permitted),
                permitted.resolve(),
            )

    def test_missing_validation_file_fails(self):
        with tempfile.TemporaryDirectory() as td:
            permitted = Path(td) / "val.csv"  # never created
            with self.assertRaises(FileNotFoundError):
                resolve_validation_path(permitted, permitted_path=permitted)


class DataLoaderValidationTests(unittest.TestCase):
    def _chunks(self, tmp: Path, rows, header=None, **kw):
        permitted = write_csv(
            tmp / "val.csv",
            header or [*FEATURES, "Label"],
            rows,
        )
        return list(
            data_loader.iter_validation_chunks(
                FEATURES, MAPPING,
                candidate_path=permitted, permitted_path=permitted,
                chunk_size=kw.pop("chunk_size", 2),
                expected_rows=kw.pop("expected_rows", len(rows)),
                **kw,
            )
        )

    def test_incorrect_feature_count_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                self._chunks(
                    Path(td), [[0, 0, "BENIGN"]],
                    header=["f0", "f1", "Label"],
                )

    def test_incorrect_feature_ordering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                self._chunks(
                    Path(td), [[0, 0, 0, "BENIGN"]],
                    header=["f1", "f0", "f2", "Label"],
                )

    def test_invalid_label_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                self._chunks(Path(td), [[0, 0, 0, "UNKNOWN"]])

    def test_non_finite_feature_rejected(self):
        for bad in ("nan", "inf"):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError, msg=bad):
                    self._chunks(Path(td), [[bad, 0, 0, "BENIGN"]])

    def test_chunk_size_bounds_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            permitted = write_csv(tmp / "val.csv", [*FEATURES, "Label"], good_rows())
            for bad_size in (0, -1, 10**9):
                with self.assertRaises(ValueError, msg=str(bad_size)):
                    list(
                        data_loader.iter_validation_chunks(
                            FEATURES, MAPPING,
                            candidate_path=permitted, permitted_path=permitted,
                            chunk_size=bad_size, expected_rows=5,
                        )
                    )


class InferenceTests(unittest.TestCase):
    def _predictor(self, mode="ok", **kw):
        return FrozenModelPredictor(
            FakeBooster(mode=mode, **kw),
            class_names=CLASS_NAMES, n_features=3, best_iteration=200,
        )

    def test_correct_fake_booster_prediction_output(self):
        predictor = self._predictor()
        record = predictor.predict_row(
            np.array([1.0, 0.0, 0.0], dtype=np.float32), actual_class_index=2
        )
        self.assertEqual(record.predicted_class_index, 1)
        self.assertEqual(record.predicted_class_name, "Bot")
        self.assertEqual(record.actual_class_name, "DDoS")
        self.assertAlmostEqual(record.confidence, 0.8)
        self.assertEqual(len(record.probabilities), 3)
        self.assertAlmostEqual(sum(record.probabilities), 1.0)

    def test_chunked_inference_preserves_order_and_count(self):
        rows = [(0, 0), (1, 1), (2, 2), (0, 2), (1, 0)]
        X = np.array([[p, 0, 0] for _, p in rows], dtype=np.float32)
        y = np.array([t for t, _ in rows])
        predictor = self._predictor()
        chunks = [(X[:2], y[:2]), (X[2:], y[2:])]
        records = predictor.predict_chunks(iter(chunks))
        self.assertEqual([r.row_index for r in records], list(range(5)))
        self.assertEqual(
            [r.predicted_class_index for r in records], [p for _, p in rows]
        )
        self.assertEqual(
            [r.actual_class_index for r in records], [t for t, _ in rows]
        )

    def test_probability_shape_mismatch_rejected(self):
        predictor = self._predictor(mode="bad_shape")
        with self.assertRaises(ValueError):
            predictor.predict_row(np.zeros(3, dtype=np.float32))

    def test_nan_inf_probabilities_rejected(self):
        for mode in ("nan", "inf"):
            predictor = self._predictor(mode=mode)
            with self.assertRaises(ValueError, msg=mode):
                predictor.predict_row(np.zeros(3, dtype=np.float32))

    def test_invalid_probability_range_rejected(self):
        predictor = self._predictor(mode="negative")
        with self.assertRaises(ValueError):
            predictor.predict_row(np.zeros(3, dtype=np.float32))

    def test_invalid_probability_sum_rejected(self):
        predictor = self._predictor(mode="bad_sum")
        with self.assertRaises(ValueError):
            predictor.predict_row(np.zeros(3, dtype=np.float32))

    def test_invalid_prediction_class_space_rejected(self):
        # Booster emitting a wider class space than the frozen 15-class
        # contract (here 99 classes) must fail shape validation.
        predictor = FrozenModelPredictor(
            FakeBooster(num_classes=99),
            class_names=CLASS_NAMES, n_features=3, best_iteration=200,
        )
        with self.assertRaises(ValueError):
            predictor.predict_row(np.zeros(3, dtype=np.float32))
        # Direct index guard also rejects out-of-range indices.
        with self.assertRaises(ValueError):
            predictor._validate_prediction_indices(np.array([3]))


class IntegrityTests(unittest.TestCase):
    def _setup(self, tmp: Path, *, booster=None, config_overrides=None,
               metadata_overrides=None, best_round=7):
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = ckpt_dir / "best_model.txt"
        checkpoint.write_bytes(b"synthetic checkpoint bytes")
        sha = hashlib.sha256(b"synthetic checkpoint bytes").hexdigest()
        config = tmp / "training_config.json"
        config_payload = {
            "experiment_name": "synthetic_exp",
            "use_class_weights": False,
            "num_class": 3,
        }
        config_payload.update(config_overrides or {})
        config.write_text(json.dumps(config_payload))
        config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
        val_metrics = tmp / "best_validation_metrics.json"
        val_metrics.write_text(json.dumps({
            "experiment": "synthetic_exp",
            "best_round": best_round,
            "test_data_used": False,
        }))
        metadata = tmp / "preprocessing_metadata.json"
        meta_payload = {
            "verified": True,
            "features": FEATURES,
            "label_mapping": dict(MAPPING),
            "inverse_label_mapping": {str(v): k for k, v in MAPPING.items()},
            "expected_rows": {"train": 10, "val": 11, "test": 11},
        }
        meta_payload.update(metadata_overrides or {})
        metadata.write_text(json.dumps(meta_payload))
        if booster is None:
            booster = FakeBooster(num_classes=3, trees=10, n_features=3)
        loader_calls = []

        def loader(path):
            loader_calls.append(Path(path))
            return booster

        kwargs = dict(
            checkpoint_path=checkpoint,
            config_path=config,
            validation_metrics_path=val_metrics,
            metadata_path=metadata,
            expected_checkpoint_sha256=sha,
            expected_config_sha256=config_sha,
            expected_experiment="synthetic_exp",
            expected_best_iteration=7,
            expected_tree_count=10,
            expected_feature_count=3,
            expected_class_count=3,
            expected_metadata_test_rows=11,
            booster_loader=loader,
        )
        return kwargs, loader_calls

    def test_integrity_success_returns_structured_result(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, loader_calls = self._setup(Path(td))
            booster, integrity = verify_frozen_model(**kwargs)
            self.assertEqual(integrity.class_names, tuple(CLASS_NAMES))
            self.assertEqual(integrity.features, tuple(FEATURES))
            self.assertEqual(integrity.tree_count, 10)
            self.assertEqual(len(loader_calls), 1)

    def test_integrity_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls = self._setup(tmp)
            kwargs["expected_checkpoint_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_frozen_model(**kwargs)
            self.assertEqual(loader_calls, [])  # loader never invoked

    def test_integrity_wrong_config_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls = self._setup(
                tmp, config_overrides={"experiment_name": "wrong_exp"}
            )
            with self.assertRaises(ValueError):
                verify_frozen_model(**kwargs)
            self.assertEqual(loader_calls, [])

    def test_integrity_wrong_feature_count_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls = self._setup(
                tmp, metadata_overrides={"features": ["f0", "f1"]}
            )
            with self.assertRaises(ValueError):
                verify_frozen_model(**kwargs)
            self.assertEqual(loader_calls, [])


if __name__ == "__main__":
    unittest.main()
