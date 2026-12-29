"""Synthetic-only tests for the Phase 6.2 frozen inference core.

Temporary files, fake boosters, and synthetic probability matrices only.
The real checkpoint, real datasets, and generated evaluation reports are
never loaded or accessed.

Run: .venv/bin/python -m pytest tests/test_inference_synthetic.py -q
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.inference import config as cfg
from src.inference.detection import DetectionResult
from src.inference.model import FrozenModelIdentity, load_frozen_model
from src.inference.predictor import FrozenDetector
from src.inference.schema import FeatureSchema

FEATURES = ["f0", "f1", "f2"]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}


class FakeBooster:
    """Deterministic booster: intended class = round(X[:,0]), p=0.8 on it.

    Mirrors tests/test_visualizer_synthetic.py's fake, extended with a
    fixed-probability mode and an optional feature_name() surface.
    """

    def __init__(
        self,
        num_classes=3,
        trees=10,
        n_features=3,
        mode="ok",
        fixed_proba=None,
        feature_names=None,
    ):
        self._num_classes = num_classes
        self._trees = trees
        self._n_features = n_features
        self.mode = mode
        self.fixed_proba = fixed_proba
        self.calls = []
        if feature_names is not None:
            # Only boosters asked to expose feature names get the attribute;
            # others must look like they lack it entirely (getattr check).
            self.feature_name = lambda: list(feature_names)

    def num_trees(self):
        return self._trees

    def num_feature(self):
        return self._n_features

    def num_class(self):
        return self._num_classes

    def predict(self, X, num_iteration=None):
        self.calls.append((len(X), num_iteration))
        n = len(X)
        if self.mode == "bad_shape":
            return np.zeros((n, self._num_classes - 1))
        if self.fixed_proba is not None:
            proba = np.array(self.fixed_proba, dtype=float)
            if proba.shape[0] != n:
                proba = np.repeat(proba, n, axis=0)[:n]
            return proba
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        rest = 0.2 / (self._num_classes - 1) if self._num_classes > 1 else 0.0
        proba = np.full((n, self._num_classes), rest, dtype=float)
        proba[np.arange(n), intended] = 0.8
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
        return proba


class PlainBooster:
    """Booster whose predict() takes no num_iteration kwarg."""

    def predict(self, X):
        n = len(X)
        proba = np.full((n, 3), 0.1)
        proba[:, 0] = 0.8
        return proba


def make_schema(class_names=CLASS_NAMES, features=FEATURES):
    return FeatureSchema(
        features=tuple(features),
        class_names=tuple(class_names),
        label_mapping={name: i for i, name in enumerate(class_names)},
    )


def make_identity(schema=None, **kw):
    """Synthetic identity for the _from_identity() test seam (H1)."""
    kw.setdefault("experiment", cfg.EXPERIMENT_NAME)
    kw.setdefault("best_iteration", 200)
    kw.setdefault("checkpoint_sha256", "synthetic-sha")
    kw.setdefault("tree_count", 3000)
    return FrozenModelIdentity(
        checkpoint_path="synthetic/checkpoints/best_model.txt",
        config_path="synthetic/configs/training_config.json",
        config_sha256="synthetic-config-sha",
        schema=schema if schema is not None else make_schema(),
        **kw,
    )


def make_detector(booster=None, schema=None, **kw):
    """Build a detector through the explicit internal test seam."""
    identity = kw.pop("identity", None)
    if identity is None:
        id_kw = {}
        for key in ("experiment", "best_iteration", "checkpoint_sha256", "tree_count"):
            if key in kw:
                id_kw[key] = kw.pop(key)
        identity = make_identity(schema=schema, **id_kw)
    return FrozenDetector._from_identity(
        booster if booster is not None else FakeBooster(),
        identity,
        **kw,
    )


class PredictorInputValidationTests(unittest.TestCase):
    def test_single_record_array(self):
        det = make_detector()
        result = det.detect_preprocessed_one(np.array([1.0, 0.0, 0.0]))
        self.assertEqual(result.predicted_class_index, 1)
        self.assertEqual(result.predicted_class_name, "Bot")

    def test_single_record_mapping_by_name_any_order(self):
        det = make_detector()
        result = det.detect_preprocessed_one({"f2": 0.0, "f0": 2.0, "f1": 0.0})
        self.assertEqual(result.predicted_class_name, "DDoS")

    def test_mapping_missing_extra_rejected(self):
        det = make_detector()
        with self.assertRaises(ValueError):
            det.detect_preprocessed_one({"f0": 0.0, "f1": 0.0})
        with self.assertRaises(ValueError):
            det.detect_preprocessed_one({"f0": 0.0, "f1": 0.0, "f2": 0.0, "fx": 0.0})

    def test_mapping_bool_none_string_rejected(self):
        det = make_detector()
        for bad in (True, None, "1.0"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                det.detect_preprocessed_one({"f0": bad, "f1": 0.0, "f2": 0.0})

    def test_batch_dataframe_exact_columns_ok(self):
        det = make_detector()
        df = pd.DataFrame({f: [0.0, 1.0] for f in FEATURES})
        proba = det.predict_proba_preprocessed(df)
        self.assertEqual(proba.shape, (2, 3))

    def test_dataframe_missing_extra_reordered_duplicate_rejected(self):
        det = make_detector()
        base = np.zeros((2, 3))
        for cols in (
            ["f0", "f1"],                      # missing
            ["f0", "f1", "f2", "fx"],          # extra (also wrong width)
            ["f1", "f0", "f2"],                # reordered
            ["f0", "f0", "f2"],                # duplicated
        ):
            df = pd.DataFrame(base[:, : len(cols)] if len(cols) <= 3 else np.zeros((2, 4)), columns=cols)
            with self.assertRaises(ValueError, msg=str(cols)):
                det.predict_proba_preprocessed(df)

    def test_invalid_dimensions_rejected(self):
        det = make_detector()
        for bad in (
            np.zeros((2, 2)),          # wrong feature count (batch)
            np.zeros(3),               # 1-D to batch
            np.zeros((0, 3)),          # empty batch
            np.zeros((2, 3, 1)),       # 3-D
            np.zeros((5, 3,)),         # placeholder replaced below
        ):
            if bad.shape == (5, 3):
                continue
            with self.assertRaises(ValueError, msg=str(bad.shape)):
                det.predict_proba_preprocessed(bad)
        with self.assertRaises(ValueError):
            det.detect_preprocessed_one(np.zeros((1, 3)))   # 2-D to single
        with self.assertRaises(ValueError):
            det.detect_preprocessed_one(np.zeros(2))        # short vector
        with self.assertRaises(ValueError):
            det.detect_preprocessed_one(1.0)                # scalar

    def test_nan_inf_rejected(self):
        det = make_detector()
        for bad in (np.nan, np.inf, -np.inf):
            X = np.array([[0.0, 0.0, 0.0]])
            X[0, 1] = bad
            with self.assertRaises(ValueError, msg=str(bad)):
                det.predict_proba_preprocessed(X)
            with self.assertRaises(ValueError, msg=str(bad)):
                det.detect_preprocessed_one(X[0])

    def test_non_numeric_and_bool_rejected(self):
        det = make_detector()
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.array([["a", "b", "c"]], dtype=object))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.array([[True, False, True]]))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.array([[1 + 2j, 0, 0]]))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(pd.DataFrame({"f0": ["x"], "f1": [0.0], "f2": [0.0]}))

    def test_batch_cap_enforced(self):
        det = make_detector(max_batch_rows=2, chunk_size=2)
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.zeros((3, 3)))

    def test_constructor_validation(self):
        # Direct construction without the private token is refused (H1),
        # regardless of booster validity.
        with self.assertRaises(TypeError):
            FrozenDetector(FakeBooster(), identity=make_identity())
        with self.assertRaises(TypeError):
            FrozenDetector(FakeBooster(), identity=make_identity(), _token=object())
        # Provenance cannot be supplied as constructor kwargs (H1).
        with self.assertRaises(TypeError):
            FrozenDetector._from_identity(
                FakeBooster(), make_identity(), checkpoint_sha256="forged"
            )
        with self.assertRaises(TypeError):
            FrozenDetector(FakeBooster(), schema=make_schema())
        # Seam construction still validates booster and config knobs.
        with self.assertRaises(ValueError):
            FrozenDetector._from_identity(None, make_identity())
        with self.assertRaises(ValueError):
            FrozenDetector._from_identity(object(), make_identity())
        with self.assertRaises(ValueError):
            make_detector(chunk_size=0)
        with self.assertRaises(ValueError):
            make_detector(best_iteration=0)

    def test_provenance_comes_from_identity(self):
        det = make_detector(
            experiment="synthetic_exp2", best_iteration=7, checkpoint_sha256="abc123"
        )
        r = det.detect_preprocessed_one(np.array([1.0, 0.0, 0.0]))
        self.assertEqual(r.model_experiment, "synthetic_exp2")
        self.assertEqual(r.best_iteration, 7)
        self.assertEqual(r.checkpoint_sha256, "abc123")
        self.assertEqual(det.experiment, "synthetic_exp2")
        self.assertEqual(det.best_iteration, 7)
        self.assertEqual(det.checkpoint_sha256, "abc123")

    def test_config_ceilings_enforced(self):
        make_detector(proba_row_sum_atol=cfg.MAX_PROBA_ROW_SUM_ATOL)  # boundary ok
        with self.assertRaises(ValueError):
            make_detector(proba_row_sum_atol=0.010001)
        with self.assertRaises(ValueError):
            make_detector(proba_row_sum_atol=1.0)
        make_detector(max_batch_rows=cfg.MAX_BATCH_ROWS)  # boundary ok
        with self.assertRaises(ValueError):
            make_detector(max_batch_rows=cfg.MAX_BATCH_ROWS + 1)

    def test_dataframe_cap_checked_before_booster_call(self):
        booster = FakeBooster()
        det = make_detector(booster, max_batch_rows=2, chunk_size=2)
        df = pd.DataFrame({f: [0.0, 0.0, 0.0] for f in FEATURES})
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(df)
        self.assertEqual(booster.calls, [])  # rejected before any prediction


class PredictionOutputValidationTests(unittest.TestCase):
    def test_predict_proba_batch(self):
        det = make_detector()
        X = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
        proba = det.predict_proba_preprocessed(X)
        self.assertEqual(proba.shape, (3, 3))
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0))
        self.assertEqual(list(np.argmax(proba, axis=1)), [0, 1, 2])

    def test_batch_matches_single(self):
        det = make_detector()
        X = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [1.0, 0, 0]])
        batch = det.detect_preprocessed_batch(X)
        singles = [det.detect_preprocessed_one(row) for row in X]
        self.assertEqual(batch, singles)

    def test_chunked_batch_matches_single_chunk(self):
        det = make_detector(chunk_size=2)
        X = np.array([[float(i % 3), 0, 0] for i in range(7)])
        proba = det.predict_proba_preprocessed(X)
        det1 = make_detector(chunk_size=50)
        self.assertTrue(np.allclose(proba, det1.predict_proba_preprocessed(X)))

    def test_bad_shape_rejected(self):
        det = make_detector(FakeBooster(mode="bad_shape"))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.zeros((2, 3)))

    def test_wider_class_space_rejected(self):
        det = make_detector(FakeBooster(num_classes=99))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.zeros((2, 3)))

    def test_nan_inf_probabilities_rejected(self):
        for mode in ("nan", "inf"):
            det = make_detector(FakeBooster(mode=mode))
            with self.assertRaises(ValueError, msg=mode):
                det.predict_proba_preprocessed(np.zeros((2, 3)))

    def test_negative_and_above_one_rejected(self):
        for mode in ("negative", "above_one"):
            det = make_detector(FakeBooster(mode=mode))
            with self.assertRaises(ValueError, msg=mode):
                det.predict_proba_preprocessed(np.zeros((2, 3)))

    def test_bad_row_sum_rejected(self):
        det = make_detector(FakeBooster(mode="bad_sum"))
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.zeros((2, 3)))

    def test_invalid_prediction_indices_guard(self):
        det = make_detector()
        with self.assertRaises(ValueError):
            det._validate_prediction_indices(np.array([3]))
        with self.assertRaises(ValueError):
            det._validate_prediction_indices(np.array([-1]))
        det._validate_prediction_indices(np.array([0, 1, 2]))  # must not raise

    def test_num_iteration_forwarded(self):
        booster = FakeBooster()
        det = make_detector(booster, best_iteration=200)
        det.predict_proba_preprocessed(np.zeros((1, 3)))
        self.assertEqual(booster.calls[-1], (1, 200))

    def test_plain_booster_without_num_iteration_refused(self):
        det = make_detector(PlainBooster(), best_iteration=200)
        with self.assertRaises(ValueError):
            det.predict_proba_preprocessed(np.zeros((1, 3)))


class DetectionResultTests(unittest.TestCase):
    def test_attack_result_fields_and_semantics(self):
        det = make_detector()
        r = det.detect_preprocessed_one(np.array([1.0, 0.0, 0.0]), top_k=2)
        self.assertEqual(r.schema_version, 1)
        self.assertEqual(r.predicted_class_index, 1)
        self.assertEqual(r.predicted_class_name, "Bot")
        self.assertFalse(r.is_benign_prediction)
        self.assertTrue(r.is_attack_prediction)
        self.assertAlmostEqual(r.confidence, 0.8)
        benign_idx = det.benign_index
        self.assertAlmostEqual(r.benign_probability, r.probabilities[benign_idx])
        self.assertAlmostEqual(r.attack_probability, 1.0 - r.benign_probability)
        self.assertEqual(len(r.probabilities), 3)
        self.assertAlmostEqual(sum(r.probabilities), 1.0)
        self.assertEqual(r.model_experiment, cfg.EXPERIMENT_NAME)
        self.assertEqual(r.best_iteration, 200)
        self.assertEqual(r.checkpoint_sha256, "synthetic-sha")
        self.assertEqual(len(r.top_predictions), 2)
        self.assertEqual(r.top_predictions[0].class_name, "Bot")
        self.assertGreaterEqual(r.top_predictions[0].probability, r.top_predictions[1].probability)
        d = r.to_dict()
        self.assertEqual(d["predicted_class_name"], "Bot")
        self.assertEqual(d["top_predictions"][0]["class_index"], 1)
        json.dumps(d)  # must be JSON-serializable

    def test_benign_result_fields(self):
        det = make_detector()
        r = det.detect_preprocessed_one(np.array([0.0, 0.0, 0.0]))
        self.assertTrue(r.is_benign_prediction)
        self.assertFalse(r.is_attack_prediction)
        self.assertAlmostEqual(r.benign_probability, 0.8)
        self.assertAlmostEqual(r.attack_probability, 0.2)

    def test_benign_identified_by_name_not_assumed_index(self):
        shuffled = ["Bot", "BENIGN", "DDoS"]  # BENIGN at index 1
        det = make_detector(schema=make_schema(class_names=shuffled))
        self.assertEqual(det.benign_index, 1)
        r_benign = det.detect_preprocessed_one(np.array([1.0, 0.0, 0.0]))  # intended idx 1
        self.assertEqual(r_benign.predicted_class_name, "BENIGN")
        self.assertTrue(r_benign.is_benign_prediction)
        self.assertAlmostEqual(r_benign.benign_probability, 0.8)
        r_attack = det.detect_preprocessed_one(np.array([0.0, 0.0, 0.0]))  # intended idx 0 = Bot
        self.assertEqual(r_attack.predicted_class_name, "Bot")
        self.assertTrue(r_attack.is_attack_prediction)
        self.assertAlmostEqual(r_attack.benign_probability, 0.1)
        self.assertAlmostEqual(r_attack.attack_probability, 0.9)

    def test_top_k_validation(self):
        det = make_detector()
        for bad in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                det.detect_preprocessed_one(np.zeros(3), top_k=bad)
        r0 = det.detect_preprocessed_one(np.zeros(3), top_k=0)
        self.assertEqual(r0.top_predictions, ())

    def test_confidence_documented_uncalibrated(self):
        texts = [
            (DetectionResult.__doc__ or ""),
            __import__("src.inference.predictor", fromlist=["x"]).__doc__ or "",
            __import__("src.inference.detection", fromlist=["x"]).__doc__ or "",
        ]
        self.assertTrue(any("not calibrated" in t.lower() for t in texts))

    def test_result_invariants_enforced(self):
        base = dict(
            predicted_class_index=1,
            predicted_class_name="Bot",
            is_benign_prediction=False,
            is_attack_prediction=True,
            confidence=0.8,
            benign_probability=0.1,
            attack_probability=0.9,
            probabilities=(0.1, 0.8, 0.1),
            model_experiment="synthetic_exp",
            best_iteration=7,
            checkpoint_sha256="abc",
        )
        DetectionResult(**base)  # valid baseline must construct
        with self.assertRaises(ValueError):  # both flags true
            DetectionResult(**{**base, "is_benign_prediction": True})
        with self.assertRaises(ValueError):  # attack prob inconsistent
            DetectionResult(**{**base, "attack_probability": 0.5})
        with self.assertRaises(ValueError):  # confidence != proba[predicted]
            DetectionResult(**{**base, "confidence": 0.7})
        with self.assertRaises(ValueError):  # benign flag vs name
            DetectionResult(**{**base, "predicted_class_name": "BENIGN"})
        with self.assertRaises(ValueError):  # index out of range
            DetectionResult(**{**base, "predicted_class_index": 3})
        with self.assertRaises(ValueError):  # no "unspecified" provenance
            DetectionResult(**{**base, "best_iteration": 0})

    def test_no_alert_or_blocking_fields(self):
        det = make_detector()
        d = det.detect_preprocessed_one(np.zeros(3)).to_dict()
        for forbidden in ("severity", "alert", "block", "blocked", "action", "threshold"):
            self.assertNotIn(forbidden, d)


class SchemaTests(unittest.TestCase):
    def test_schema_requires_benign_by_name(self):
        with self.assertRaises(ValueError):
            make_schema(class_names=["Bot", "DDoS", "PortScan"])

    def test_schema_rejects_duplicate_features(self):
        with self.assertRaises(ValueError):
            FeatureSchema(features=("f0", "f0", "f2"), class_names=tuple(CLASS_NAMES))

    def test_schema_rejects_inconsistent_mapping(self):
        with self.assertRaises(ValueError):
            FeatureSchema(
                features=tuple(FEATURES),
                class_names=tuple(CLASS_NAMES),
                label_mapping={"BENIGN": 0, "Bot": 2, "DDoS": 1},
            )

    def test_validate_feature_names_exact(self):
        schema = make_schema()
        schema.validate_feature_names(FEATURES)  # must not raise
        for bad in (["f0", "f1"], ["f0", "f1", "f2", "fx"], ["f1", "f0", "f2"], ["f0", "f0", "f2"]):
            with self.assertRaises(ValueError, msg=str(bad)):
                schema.validate_feature_names(bad)


class LoadFrozenModelTests(unittest.TestCase):
    def _setup(self, tmp: Path, *, booster=None, config_overrides=None,
               metadata_overrides=None, best_round=7, checkpoint_name="best_model.txt"):
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = ckpt_dir / checkpoint_name
        checkpoint.write_bytes(b"synthetic checkpoint bytes")
        sha = hashlib.sha256(b"synthetic checkpoint bytes").hexdigest()
        config = tmp / "training_config.json"
        payload = {"experiment_name": "synthetic_exp", "use_class_weights": False, "num_class": 3}
        payload.update(config_overrides or {})
        config.write_text(json.dumps(payload))
        config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
        val_metrics = tmp / "best_validation_metrics.json"
        val_metrics.write_text(json.dumps(
            {"experiment": "synthetic_exp", "best_round": best_round, "test_data_used": False}
        ))
        metadata = tmp / "preprocessing_metadata.json"
        meta = {
            "verified": True,
            "features": FEATURES,
            "target_column": "Label",
            "label_mapping": dict(MAPPING),
            "inverse_label_mapping": {str(v): k for k, v in MAPPING.items()},
            "expected_rows": {"train": 10, "val": 11, "test": 11},
        }
        meta.update(metadata_overrides or {})
        metadata.write_text(json.dumps(meta))
        if booster is None:
            booster = FakeBooster()
        calls = []

        def loader(path):
            calls.append(Path(path))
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
            booster_loader=loader,
        )
        return kwargs, calls

    def test_load_success_identity(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            booster, identity = load_frozen_model(**kwargs)
            self.assertEqual(len(calls), 1)
            self.assertEqual(identity.experiment, "synthetic_exp")
            self.assertEqual(identity.best_iteration, 7)
            self.assertEqual(identity.tree_count, 10)
            self.assertEqual(identity.features, tuple(FEATURES))
            self.assertEqual(identity.class_names, tuple(CLASS_NAMES))
            det = FrozenDetector._from_identity(booster, identity)
            r = det.detect_preprocessed_one(np.array([2.0, 0.0, 0.0]))
            self.assertEqual(r.predicted_class_name, "DDoS")
            self.assertEqual(r.checkpoint_sha256, identity.checkpoint_sha256)

    def test_frozen_detector_load_monkeypatched_end_to_end(self):
        # Positive synthetic coverage of the production load() path (M1):
        # cfg identity constants are monkeypatched to the temp fixtures'
        # values and all paths point at temp files; the loader is fake, so
        # the real checkpoint is never touched.
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            loader = kwargs.pop("booster_loader")
            paths = {
                k: kwargs[k]
                for k in ("checkpoint_path", "config_path",
                          "validation_metrics_path", "metadata_path")
            }
            with mock.patch.object(cfg, "EXPERIMENT_NAME", "synthetic_exp"), \
                 mock.patch.object(cfg, "EXPECTED_CHECKPOINT_SHA256",
                                   kwargs["expected_checkpoint_sha256"]), \
                 mock.patch.object(cfg, "EXPECTED_CONFIG_SHA256",
                                   kwargs["expected_config_sha256"]), \
                 mock.patch.object(cfg, "EXPECTED_BEST_ITERATION", 7), \
                 mock.patch.object(cfg, "EXPECTED_TREE_COUNT", 10), \
                 mock.patch.object(cfg, "EXPECTED_FEATURE_COUNT", 3), \
                 mock.patch.object(cfg, "EXPECTED_CLASS_COUNT", 3):
                det = FrozenDetector.load(booster_loader=loader, **paths)
            self.assertEqual(len(calls), 1)
            r = det.detect_preprocessed_one(np.array([0.0, 0.0, 0.0]))
            self.assertTrue(r.is_benign_prediction)
            self.assertEqual(r.model_experiment, "synthetic_exp")
            self.assertEqual(r.best_iteration, 7)
            self.assertEqual(r.checkpoint_sha256, kwargs["expected_checkpoint_sha256"])

    def test_frozen_detector_load_pinned_identity_mismatch_before_loader(self):
        # Without monkeypatching, load() enforces the pinned production
        # identity: the synthetic fixtures mismatch and fail before loading.
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            loader = kwargs.pop("booster_loader")
            paths = {
                k: kwargs[k]
                for k in ("checkpoint_path", "config_path",
                          "validation_metrics_path", "metadata_path")
            }
            with self.assertRaises(ValueError):
                FrozenDetector.load(booster_loader=loader, **paths)
            self.assertEqual(calls, [])

    def test_frozen_detector_load_rejects_identity_overrides(self):
        for kw in (
            {"expected_checkpoint_sha256": "0" * 64},
            {"expected_config_sha256": "0" * 64},
            {"expected_experiment": "synthetic_exp"},
            {"expected_best_iteration": 7},
            {"expected_tree_count": 10},
            {"expected_feature_count": 3},
            {"expected_class_count": 3},
            {"expected_lightgbm_version": "0.0.0"},
        ):
            with self.assertRaises(TypeError, msg=str(kw)):
                FrozenDetector.load(**kw)
        with self.assertRaises(ValueError):
            FrozenDetector.load(validation_metrics_path=None)

    def test_identity_object_validation(self):
        base = dict(
            experiment="synthetic_exp",
            checkpoint_path="ckpt/best_model.txt",
            checkpoint_sha256="abc",
            config_path="cfg/training_config.json",
            config_sha256="def",
            best_iteration=7,
            tree_count=10,
            schema=make_schema(),
        )
        FrozenModelIdentity(**base)  # valid baseline must construct
        for override in (
            {"experiment": ""},
            {"checkpoint_sha256": ""},
            {"config_sha256": ""},
            {"best_iteration": 0},
            {"tree_count": 0},
            {"schema": object()},
        ):
            with self.assertRaises(ValueError, msg=str(override)):
                FrozenModelIdentity(**{**base, **override})

    def test_checkpoint_hash_mismatch_loader_never_called(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            kwargs["expected_checkpoint_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])  # verification strictly before loading

    def test_missing_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            kwargs["checkpoint_path"] = Path(td) / "nope" / "best_model.txt"
            with self.assertRaises(FileNotFoundError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])

    def test_final_model_name_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td), checkpoint_name="final_model.txt")
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])

    def test_wrong_config_identity_and_hash_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td), config_overrides={"experiment_name": "wrong"})
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            kwargs["expected_config_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])

    def test_wrong_best_iteration_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td), best_round=99)
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])

    def test_wrong_feature_and_class_counts_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td), metadata_overrides={"features": ["f0", "f1"]})
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td))
            kwargs["expected_class_count"] = 4
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(calls, [])

    def test_wrong_tree_count_rejected_after_load(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs, calls = self._setup(Path(td), booster=FakeBooster(trees=999))
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)
            self.assertEqual(len(calls), 1)

    def test_booster_feature_name_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            booster = FakeBooster(feature_names=["f1", "f0", "f2"])
            kwargs, _ = self._setup(Path(td), booster=booster)
            with self.assertRaises(ValueError):
                load_frozen_model(**kwargs)

    def test_booster_feature_name_match_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            booster = FakeBooster(feature_names=list(FEATURES))
            kwargs, _ = self._setup(Path(td), booster=booster)
            _, identity = load_frozen_model(**kwargs)
            self.assertEqual(identity.features, tuple(FEATURES))

    def test_default_identity_constants_match_existing_modules(self):
        # Guard against drift between the inference copy of the frozen
        # identity and the evaluator/visualizer copies. Imports read module
        # constants only -- no checkpoint is loaded.
        from src.evaluation import final_lightgbm_test_evaluation as ev
        from src.visualizer import config as viz

        self.assertEqual(cfg.EXPERIMENT_NAME, ev.EXPECTED_EXPERIMENT)
        self.assertEqual(cfg.EXPECTED_CHECKPOINT_SHA256, ev.EXPECTED_CHECKPOINT_SHA256)
        self.assertEqual(cfg.EXPECTED_CHECKPOINT_SHA256, viz.EXPECTED_CHECKPOINT_SHA256)
        self.assertEqual(cfg.EXPECTED_CONFIG_SHA256, viz.EXPECTED_CONFIG_SHA256)
        self.assertEqual(cfg.EXPECTED_BEST_ITERATION, ev.EXPECTED_BEST_ITERATION)
        self.assertEqual(cfg.EXPECTED_BEST_ITERATION, viz.EXPECTED_BEST_ITERATION)
        self.assertEqual(cfg.EXPECTED_TREE_COUNT, ev.EXPECTED_TREE_COUNT)
        self.assertEqual(cfg.EXPECTED_FEATURE_COUNT, 65)
        self.assertEqual(cfg.EXPECTED_CLASS_COUNT, 15)

    def test_default_counts_are_65_and_15(self):
        self.assertEqual(cfg.EXPECTED_FEATURE_COUNT, 65)
        self.assertEqual(cfg.EXPECTED_CLASS_COUNT, 15)
        self.assertEqual(cfg.EXPECTED_BEST_ITERATION, 200)
        self.assertEqual(cfg.EXPECTED_TREE_COUNT, 3000)
        self.assertEqual(cfg.EXPECTED_LIGHTGBM_VERSION, "4.7.0")


if __name__ == "__main__":
    unittest.main()
