"""Synthetic-only tests for Phase 6.3 raw-record preprocessing.

Temporary synthetic metadata + NPZ parameters only. The real parameter
artifact is never loaded or parsed; the real checkpoint and datasets are
never touched.

Run: .venv/bin/python -m pytest tests/test_raw_preprocessing_synthetic.py -q
"""

import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

import numpy as np

from src.inference import config as cfg
from src.inference.model import FrozenModelIdentity
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import (
    INVALID_NEGATIVE_FEATURES,
    RawRecordTransformer,
    load_raw_record_transformer,
)
from src.inference.schema import load_feature_schema

# Mini retention schema using real names so the negative-value list applies:
# retained(4) + constant(1) + duplicate-dropped(1) = 6 raw names.
RETAINED = ["Flow Duration", "Destination Port", "Fwd Header Length", "Init_Win_bytes_forward"]
CONSTANTS = ["Bwd PSH Flags"]
DUP_KEPT = "Fwd Header Length"
DUP_REMOVED = "Fwd Header Length.1"
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}

MEDIANS = np.array([10.0, 100.0, 1000.0, -5.0])
CENTERS = MEDIANS.copy()
SCALES = np.array([2.0, 10.0, 100.0, 1.0])

# (14-10)/2=2, (120-100)/10=2, (900-1000)/100=-1, (-9+5)/1=-4
BASE_RECORD = {
    "Flow Duration": 14.0,
    "Destination Port": 120.0,
    "Fwd Header Length": 900.0,
    "Init_Win_bytes_forward": -9.0,
}
BASE_EXPECTED = np.array([2.0, 2.0, -1.0, -4.0], dtype=np.float32)


def base78(**overrides):
    rec = dict(BASE_RECORD)
    rec["Bwd PSH Flags"] = 0.0
    rec["Fwd Header Length.1"] = 900.0
    rec.update(overrides)
    return rec


def write_metadata(path: Path) -> Path:
    payload = {
        "verified": True,
        "features": RETAINED,
        "target_column": "Label",
        "label_mapping": dict(MAPPING),
        "inverse_label_mapping": {str(v): k for k, v in MAPPING.items()},
        "expected_rows": {"train": 10, "val": 11, "test": 11},
        "removed_constant_features": list(CONSTANTS),
        "removed_duplicate_features": [{"kept": DUP_KEPT, "removed": DUP_REMOVED}],
    }
    path.write_text(json.dumps(payload))
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_params(path: Path, *, medians=None, centers=None, scales=None, extra=None, omit=()):
    arrays = {
        "medians": MEDIANS.copy() if medians is None else medians,
        "centers": CENTERS.copy() if centers is None else centers,
        "scales": SCALES.copy() if scales is None else scales,
    }
    for key in omit:
        arrays.pop(key, None)
    if extra:
        arrays.update(extra)
    np.savez(path, **arrays)
    return path


class FakeBooster:
    """Intended class = round(X[:,0]), p=0.8 on it (6.2 test pattern)."""

    def __init__(self, num_classes=3):
        self._num_classes = num_classes

    def predict(self, X, num_iteration=None):
        n = len(X)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        proba = np.full((n, self._num_classes), 0.1)
        proba[np.arange(n), intended] = 0.8
        return proba


class TransformerTestBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        tmp = Path(self._td.name)
        self.metadata = write_metadata(tmp / "preprocessing_metadata.json")
        self.params = write_params(tmp / "preprocessing_parameters.npz")
        self.params_sha = sha256_of(self.params)

    def make_transformer(self, **kw):
        kw.setdefault("expected_params_sha256", self.params_sha)
        kw.setdefault("expected_num_features", len(RETAINED))
        kw.setdefault("expected_num_classes", len(CLASS_NAMES))
        return load_raw_record_transformer(
            metadata_path=self.metadata, params_path=self.params, **kw
        )


class TransformCoreTests(TransformerTestBase):
    def test_65_mode_hand_computed(self):
        out = self.make_transformer().transform_one(dict(BASE_RECORD))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (4,))
        np.testing.assert_allclose(out, BASE_EXPECTED)

    def test_78_mode_hand_computed(self):
        out = self.make_transformer().transform_one(base78())
        np.testing.assert_allclose(out, BASE_EXPECTED)

    def test_nan_and_none_imputed(self):
        t = self.make_transformer()
        rec = dict(BASE_RECORD, **{"Flow Duration": np.nan})
        out = t.transform_one(rec)
        self.assertEqual(out[0], np.float32(0.0))  # imputed median == center
        rec2 = dict(BASE_RECORD, **{"Destination Port": None})
        self.assertEqual(t.transform_one(rec2)[1], np.float32(0.0))

    def test_infinity_becomes_nan_then_imputed(self):
        # Approved decision D2 (clean-pipeline parity), both signs.
        t = self.make_transformer()
        for bad in (np.inf, -np.inf, float("inf")):
            rec = dict(BASE_RECORD, **{"Flow Duration": bad})
            self.assertEqual(t.transform_one(rec)[0], np.float32(0.0), msg=repr(bad))
        # Infinity in a dropped constant column is likewise NaN'd and dropped.
        out = t.transform_one(base78(**{"Bwd PSH Flags": np.inf}))
        np.testing.assert_allclose(out, BASE_EXPECTED)

    def test_negative_rules_and_sentinel_preservation(self):
        t = self.make_transformer()
        # Flow Duration is an invalid-negative feature: -3 -> NaN -> imputed 0.
        rec = dict(BASE_RECORD, **{"Flow Duration": -3.0})
        self.assertEqual(t.transform_one(rec)[0], np.float32(0.0))
        # Destination Port negatives are preserved and scaled: (-50-100)/10.
        rec = dict(BASE_RECORD, **{"Destination Port": -50.0})
        self.assertEqual(t.transform_one(rec)[1], np.float32(-15.0))
        # Init_Win sentinel negatives preserved (already in BASE_EXPECTED[-1]).
        self.assertEqual(t.transform_one(dict(BASE_RECORD))[3], np.float32(-4.0))

    def test_duplicate_verification(self):
        t = self.make_transformer()
        # Both NaN: equal under equal_nan semantics -> accepted, imputed.
        rec = base78(**{"Fwd Header Length": np.nan, "Fwd Header Length.1": np.nan})
        self.assertEqual(t.transform_one(rec)[2], np.float32(0.0))
        # Mismatch rejected.
        with self.assertRaises(ValueError):
            t.transform_one(base78(**{"Fwd Header Length.1": 901.0}))

    def test_missing_extra_and_partial_keys_rejected(self):
        t = self.make_transformer()
        rec = dict(BASE_RECORD)
        del rec["Destination Port"]
        with self.assertRaises(ValueError):
            t.transform_one(rec)
        with self.assertRaises(ValueError):
            t.transform_one(dict(BASE_RECORD, **{"Nope": 1.0}))
        with self.assertRaises(ValueError):  # 65 + constant only: neither schema
            t.transform_one(dict(BASE_RECORD, **{"Bwd PSH Flags": 0.0}))
        rec78 = base78()
        del rec78["Bwd PSH Flags"]
        with self.assertRaises(ValueError):
            t.transform_one(rec78)

    def test_invalid_value_types_rejected(self):
        t = self.make_transformer()
        for bad in (True, "1.5", 1 + 2j, [1.0], Decimal("1.0")):
            rec = dict(BASE_RECORD, **{"Flow Duration": bad})
            with self.assertRaises(ValueError, msg=repr(bad)):
                t.transform_one(rec)

    def test_non_mapping_record_rejected(self):
        t = self.make_transformer()
        with self.assertRaises(TypeError):
            t.transform_one([14.0, 120.0, 900.0, -9.0])

    def test_float32_overflow_rejected(self):
        t = self.make_transformer()
        rec = dict(BASE_RECORD, **{"Flow Duration": 1e300})
        with self.assertRaises(ValueError):
            t.transform_one(rec)


class TransformBatchTests(TransformerTestBase):
    def test_batch_matches_single_and_shape_dtype(self):
        t = self.make_transformer()
        recs = [dict(BASE_RECORD), base78(), dict(BASE_RECORD, **{"Flow Duration": np.nan})]
        out = t.transform_batch(recs)
        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.dtype, np.float32)
        for i, rec in enumerate(recs):
            np.testing.assert_allclose(out[i], t.transform_one(rec))

    def test_empty_and_generator_rejected(self):
        t = self.make_transformer()
        with self.assertRaises(ValueError):
            t.transform_batch([])
        with self.assertRaises(TypeError):
            t.transform_batch(iter([dict(BASE_RECORD)]))

    def test_batch_cap_enforced(self):
        t = self.make_transformer(max_batch_rows=2)
        with self.assertRaises(ValueError):
            t.transform_batch([dict(BASE_RECORD)] * 3)

    def test_batch_bad_record_aborts(self):
        t = self.make_transformer()
        bad = dict(BASE_RECORD, **{"Flow Duration": "x"})
        with self.assertRaises(ValueError):
            t.transform_batch([dict(BASE_RECORD), bad])


class ParamsLoaderTests(TransformerTestBase):
    def _load_with_params(self, params_path, **kw):
        kw.setdefault("expected_num_features", len(RETAINED))
        kw.setdefault("expected_num_classes", len(CLASS_NAMES))
        return load_raw_record_transformer(
            metadata_path=self.metadata, params_path=params_path, **kw
        )

    def test_wrong_sha_rejected_before_parse(self):
        corrupt = Path(self._td.name) / "corrupt.npz"
        corrupt.write_bytes(b"not an npz archive")
        # Unpatched production pin: hash mismatch must fire before np.load
        # would raise a zip-format error on these corrupt bytes.
        with self.assertRaises(ValueError):
            RawRecordTransformer.load(metadata_path=self.metadata, params_path=corrupt)

    def test_corrupt_npz_with_matching_sha_fails_closed(self):
        corrupt = Path(self._td.name) / "corrupt2.npz"
        corrupt.write_bytes(b"not an npz archive")
        with self.assertRaises(Exception):
            self._load_with_params(corrupt, expected_params_sha256=sha256_of(corrupt))

    def test_missing_params_file(self):
        with self.assertRaises(FileNotFoundError):
            self._load_with_params(
                Path(self._td.name) / "missing.npz", expected_params_sha256="0" * 64
            )

    def test_unpinned_params_refused(self):
        with self.assertRaises(ValueError):
            self._load_with_params(self.params, expected_params_sha256="")

    def test_format_validation(self):
        tmp = Path(self._td.name)
        cases = {}

        def variant(name, **kw):
            p = write_params(tmp / f"{name}.npz", **kw)
            cases[name] = p

        variant("missing_key", omit=("scales",))
        variant("extra_key", extra={"bonus": np.ones(4)})
        variant("wrong_shape", medians=np.ones(3))
        variant("nonfinite", medians=np.array([10.0, np.inf, 1000.0, -5.0]))
        variant("zero_scale", scales=np.array([2.0, 0.0, 100.0, 1.0]))
        variant("negative_scale", scales=np.array([2.0, -10.0, 100.0, 1.0]))
        variant("medians_ne_centers", centers=np.array([11.0, 100.0, 1000.0, -5.0]))
        variant("bool_dtype", medians=np.array([True] * 4))
        variant("complex_dtype", scales=np.array([2 + 0j, 10, 100, 1], dtype=complex))
        for name, path in cases.items():
            with self.assertRaises(ValueError, msg=name):
                self._load_with_params(path, expected_params_sha256=sha256_of(path))

    def test_production_load_rejects_overrides(self):
        with self.assertRaises(TypeError):
            RawRecordTransformer.load(expected_params_sha256="0" * 64)
        with self.assertRaises(ValueError):
            self._load_with_params(
                self.params,
                expected_params_sha256=self.params_sha,
                max_batch_rows=cfg.MAX_BATCH_ROWS + 1,
            )

    def test_production_load_monkeypatched_positive(self):
        with mock.patch.object(cfg, "EXPECTED_PREPROCESSING_PARAMS_SHA256", self.params_sha), \
             mock.patch.object(cfg, "EXPECTED_FEATURE_COUNT", len(RETAINED)), \
             mock.patch.object(cfg, "EXPECTED_CLASS_COUNT", len(CLASS_NAMES)):
            t = RawRecordTransformer.load(
                metadata_path=self.metadata, params_path=self.params
            )
        np.testing.assert_allclose(t.transform_one(dict(BASE_RECORD)), BASE_EXPECTED)


class DetectorIntegrationTests(TransformerTestBase):
    def _detector(self, transformer):
        schema = load_feature_schema(
            self.metadata,
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
        )
        self.assertEqual(transformer.features, schema.features)
        identity = FrozenModelIdentity(
            experiment="synthetic_exp",
            checkpoint_path="synthetic/checkpoints/best_model.txt",
            checkpoint_sha256="synthetic-sha",
            config_path="synthetic/configs/training_config.json",
            config_sha256="synthetic-config-sha",
            best_iteration=7,
            tree_count=10,
            schema=schema,
        )
        return FrozenDetector._from_identity(FakeBooster(), identity)

    def test_raw_record_to_detection(self):
        t = self.make_transformer()
        det = self._detector(t)
        # Flow Duration 12 -> transformed 1.0 -> FakeBooster intended class 1 (Bot).
        rec = dict(BASE_RECORD, **{"Flow Duration": 12.0})
        result = det.detect_preprocessed_one(t.transform_one(rec))
        self.assertEqual(result.predicted_class_name, "Bot")
        self.assertTrue(result.is_attack_prediction)
        self.assertEqual(result.model_experiment, "synthetic_exp")
        self.assertEqual(result.best_iteration, 7)
        self.assertEqual(result.checkpoint_sha256, "synthetic-sha")

    def test_raw_batch_to_detection(self):
        t = self.make_transformer()
        det = self._detector(t)
        recs = [
            dict(BASE_RECORD, **{"Flow Duration": 10.0}),   # -> 0.0 -> BENIGN
            dict(BASE_RECORD, **{"Flow Duration": 12.0}),   # -> 1.0 -> Bot
        ]
        results = det.detect_preprocessed_batch(t.transform_batch(recs))
        self.assertEqual([r.predicted_class_name for r in results], ["BENIGN", "Bot"])
        self.assertTrue(results[0].is_benign_prediction)


class DriftGuardTests(unittest.TestCase):
    def test_negative_features_match_treatment_module(self):
        from src.preprocessing import treat_invalid_values as tiv

        self.assertEqual(
            INVALID_NEGATIVE_FEATURES, tuple(tiv.INVALID_NEGATIVE_FEATURES)
        )

    def test_params_pin_matches_historical_manifest(self):
        manifest = cfg.PROJECT_ROOT / "HISTORICAL_PRESERVATION_MANIFEST.csv"
        target = "data/processed/deepshield_work/preprocessed/preprocessing_parameters.npz"
        found = None
        for line in manifest.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if parts and parts[0] == target:
                found = parts
                break
        self.assertIsNotNone(found, "params NPZ missing from preservation manifest")
        self.assertEqual(found[2].strip(), cfg.EXPECTED_PREPROCESSING_PARAMS_SHA256)
        self.assertEqual(found[1].strip(), "1159")


if __name__ == "__main__":
    unittest.main()
