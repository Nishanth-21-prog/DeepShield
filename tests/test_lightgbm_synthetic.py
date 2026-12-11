"""Synthetic-only tests for the DeepShield LightGBM pipeline.

Every test uses small synthetic arrays / temp files created in this file.
No real train/validation/test dataset is ever read.
Run from the repository root with:
    .venv/bin/python -m unittest tests.test_lightgbm_synthetic -v
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.models.lightgbm.train as train_module
from src.models.lightgbm.config import (
    PROJECT_ROOT,
    LightGBMConfig,
    unweighted_config,
    weighted_config,
)
from src.models.lightgbm.dataset import (
    encode_labels,
    load_and_validate_metadata,
    load_class_weights,
    load_split_arrays,
    sample_weights_for_labels,
    validate_feature_label_arrays,
)
from src.models.lightgbm.metrics import (
    MetricsResult,
    compute_metrics,
    evaluate_in_chunks,
    log_loss_from_proba,
    macro_f1_only,
)
from src.models.lightgbm.train import (
    MacroF1EarlyStoppingTracker,
    main,
    predict_proba_in_chunks,
    prepare_experiment_output_dir,
    run_real_experiment,
    train_model,
)

NUM_CLASSES = 15


def make_blobs(n_per_class=40, n_features=8, seed=0):
    """Deterministic synthetic 15-class Gaussian blobs."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 2.0, size=(NUM_CLASSES, n_features))
    X, y = [], []
    for c in range(NUM_CLASSES):
        X.append(centers[c] + rng.normal(0, 1.0, size=(n_per_class, n_features)))
        y.append(np.full(n_per_class, c, dtype=np.int64))
    return np.vstack(X).astype(np.float32), np.concatenate(y)


def shuffled_split(X, y, n_train, seed=99):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return X[idx[:n_train]], y[idx[:n_train]], X[idx[n_train:]], y[idx[n_train:]]


def small_config(**overrides):
    base = dict(
        experiment_name="synthetic_test",
        num_class=NUM_CLASSES,
        num_leaves=15,
        min_data_in_leaf=5,
        num_threads=2,
        max_boost_rounds=30,
        eval_block_rounds=10,
        early_stopping_patience_rounds=20,
        early_stopping_min_delta=0.001,
    )
    base.update(overrides)
    return LightGBMConfig(**base)


class ConfigTests(unittest.TestCase):
    def test_approved_defaults(self):
        cfg = LightGBMConfig()
        self.assertEqual(cfg.objective, "multiclass")
        self.assertEqual(cfg.num_class, 15)
        self.assertEqual(cfg.metric, "multi_logloss")
        self.assertEqual(cfg.boosting_type, "gbdt")
        self.assertEqual(cfg.learning_rate, 0.05)
        self.assertEqual(cfg.num_leaves, 31)
        self.assertEqual(cfg.max_depth, -1)
        self.assertEqual(cfg.max_bin, 127)
        self.assertEqual(cfg.feature_fraction, 0.8)
        self.assertEqual(cfg.bagging_fraction, 0.8)
        self.assertEqual(cfg.bagging_freq, 1)
        self.assertEqual(cfg.lambda_l1, 0)
        self.assertEqual(cfg.lambda_l2, 1)
        self.assertEqual(cfg.min_data_in_leaf, 100)
        self.assertEqual(cfg.num_threads, 4)
        self.assertTrue(cfg.deterministic)
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.max_boost_rounds, 500)
        self.assertEqual(cfg.patience_blocks, 4)

    def test_presets(self):
        self.assertFalse(unweighted_config().use_class_weights)
        self.assertEqual(unweighted_config().experiment_name, "lightgbm_unweighted")
        self.assertTrue(weighted_config().use_class_weights)
        self.assertEqual(weighted_config().experiment_name, "lightgbm_weighted")

    def test_params_dict(self):
        params = unweighted_config().to_lightgbm_params()
        self.assertEqual(params["num_class"], 15)
        self.assertEqual(params["seed"], 42)
        self.assertTrue(params["deterministic"])
        self.assertNotIn("deterministic_force", params)

    def test_deterministic_parameter_accepted_by_lightgbm(self):
        """C1: the installed LightGBM must not warn 'Unknown parameter'."""
        code = (
            "import numpy as np, lightgbm as lgb\n"
            "from src.models.lightgbm.config import unweighted_config\n"
            "p = unweighted_config().to_lightgbm_params()\n"
            "p['verbose'] = 1\n"
            "rng = np.random.default_rng(0)\n"
            "X = rng.normal(size=(90, 4)).astype(np.float32)\n"
            "y = rng.integers(0, 15, 90)\n"
            "ds = lgb.Dataset(X, label=y)\n"
            "lgb.train(p, ds, num_boost_round=2)\n"
            "print('TRAINED_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True, text=True, timeout=180,
        )
        combined = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, combined)
        self.assertIn("TRAINED_OK", combined)
        self.assertNotIn("Unknown parameter", combined)

    def test_invalid_configs_raise(self):
        for kwargs in (
            {"learning_rate": 0.0},
            {"num_leaves": 1},
            {"max_bin": 999},
            {"feature_fraction": 1.5},
            {"min_data_in_leaf": 0},
            {"num_threads": 0},
            {"max_boost_rounds": 501},  # not a multiple of block 25
            {"early_stopping_patience_rounds": 30},  # not a multiple of block 25
            {"experiment_name": "../escape"},
            {"objective": "binary"},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                LightGBMConfig(**kwargs)


def synthetic_metadata(tmp: Path, n_features=3, classes=("a", "b", "c")) -> Path:
    meta = {
        "verified": True,
        "features": [f"f{i}" for i in range(n_features)],
        "target_column": "Label",
        "label_mapping": {name: i for i, name in enumerate(classes)},
        "inverse_label_mapping": {str(i): name for i, name in enumerate(classes)},
        "expected_rows": {"train": 6, "val": 6},
    }
    path = tmp / "metadata.json"
    path.write_text(json.dumps(meta))
    return path


class DatasetTests(unittest.TestCase):
    def test_encode_labels_strings_ints_and_unknown(self):
        mapping = {"benign": 0, "attack": 1}
        out = encode_labels(pd.Series(["attack", "benign", "attack"]), mapping)
        self.assertEqual(out.tolist(), [1, 0, 1])
        self.assertEqual(out.dtype, np.int64)
        out_int = encode_labels(np.array([2, 0]), {"a": 0, "b": 1, "c": 2})
        self.assertEqual(out_int.tolist(), [2, 0])
        with self.assertRaises(ValueError):
            encode_labels(pd.Series(["unknown"]), mapping)

    def test_validate_arrays_rejects_nonfinite_and_bad_labels(self):
        validate_feature_label_arrays(
            np.zeros((3, 2), dtype=np.float32), np.array([0, 1, 2]),
            expected_num_features=2, num_classes=3,
        )
        with self.assertRaises(ValueError):
            validate_feature_label_arrays(
                np.array([[np.nan, 0.0]], dtype=np.float32), np.array([0]),
                expected_num_features=2, num_classes=3,
            )
        with self.assertRaises(ValueError):
            validate_feature_label_arrays(
                np.zeros((1, 2), dtype=np.float32), np.array([3]),
                expected_num_features=2, num_classes=3,
            )

    def test_metadata_validation_and_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            path = synthetic_metadata(Path(td))
            meta = load_and_validate_metadata(
                path, expected_num_features=3, expected_num_classes=3,
                expected_rows={"train": 6},
            )
            self.assertEqual(meta["features"], ["f0", "f1", "f2"])
            with self.assertRaises(ValueError):
                load_and_validate_metadata(path, expected_rows={"train": 999})

    def test_load_split_arrays_synthetic_csv(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            df = pd.DataFrame(
                {
                    "f0": np.arange(6, dtype=np.float32),
                    "f1": np.ones(6, dtype=np.float32),
                    "f2": np.zeros(6, dtype=np.float32),
                    "Label": ["a", "b", "c", "a", "b", "c"],
                }
            )
            path = tmp / "tiny_train.csv"
            df.to_csv(path, index=False)
            X, y = load_split_arrays(
                path, ["f0", "f1", "f2"], {"a": 0, "b": 1, "c": 2}, 6, chunk_size=2
            )
            self.assertEqual(X.shape, (6, 3))
            self.assertEqual(X.dtype, np.float32)
            self.assertEqual(y.tolist(), [0, 1, 2, 0, 1, 2])
            with self.assertRaises(ValueError):  # wrong expected rows
                load_split_arrays(path, ["f0", "f1", "f2"], {"a": 0, "b": 1, "c": 2}, 99)

    def test_test_csv_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            path.write_text("f0,Label\n1.0,a\n")
            with self.assertRaises(ValueError):
                load_split_arrays(path, ["f0"], {"a": 0}, 1)

    def test_class_weights_synthetic_and_order_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            classes = ("a", "b", "c")
            meta_path = synthetic_metadata(tmp, classes=classes)
            counts = np.array([600, 30, 3])
            raw = np.minimum(np.sqrt(counts.sum() / counts.astype(np.float64)), 20.0)
            weights_expected = raw / np.average(raw, weights=counts)
            cw_meta_obj = {
                "verified": True,
                "number_of_classes": 3,
                "total_training_records": int(counts.sum()),
                "normalized_weighted_mean": float(
                    np.average(weights_expected, weights=counts)
                ),
                "class_weights": {
                    label: {
                        "class_index": i,
                        "training_count": int(counts[i]),
                        "raw_weight": float(raw[i]),
                        "normalized_weight": float(weights_expected[i]),
                    }
                    for i, label in enumerate(classes)
                },
            }
            cw_meta = tmp / "cw_metadata.json"
            cw_meta.write_text(json.dumps(cw_meta_obj))
            npz_path = tmp / "weights.npz"
            np.savez_compressed(
                npz_path,
                labels=np.array(list(classes)),
                class_indices=np.arange(3),
                counts=counts,
                raw_weights=raw,
                weights=weights_expected,
            )
            weights, names = load_class_weights(
                npz_path,
                class_weights_metadata_path=cw_meta,
                preprocessing_metadata_path=meta_path,
                expected_num_classes=3,
                expected_num_features=3,
            )
            self.assertEqual(names, list(classes))
            self.assertTrue(np.allclose(weights, weights_expected))
            sw = sample_weights_for_labels(np.array([2, 0, 2]), weights)
            self.assertTrue(
                np.allclose(sw, [weights_expected[2], weights_expected[0], weights_expected[2]])
            )

            def expect_refused(weights_file, metadata_file):
                with self.assertRaises(ValueError):
                    load_class_weights(
                        weights_file,
                        class_weights_metadata_path=metadata_file,
                        preprocessing_metadata_path=meta_path,
                        expected_num_classes=3,
                        expected_num_features=3,
                    )

            # Wrong label order in the NPZ.
            bad_path = tmp / "bad_order.npz"
            np.savez_compressed(
                bad_path,
                labels=np.array(["b", "a", "c"]),
                class_indices=np.arange(3),
                counts=counts,
                raw_weights=raw,
                weights=weights_expected,
            )
            expect_refused(bad_path, cw_meta)

            # Counts in the NPZ disagree with the metadata.
            bad_counts = tmp / "bad_counts.npz"
            np.savez_compressed(
                bad_counts,
                labels=np.array(list(classes)),
                class_indices=np.arange(3),
                counts=np.array([601, 30, 3]),
                raw_weights=raw,
                weights=weights_expected,
            )
            expect_refused(bad_counts, cw_meta)

            # Normalized weight in the metadata disagrees with the NPZ.
            tampered = json.loads(json.dumps(cw_meta_obj))
            tampered["class_weights"]["b"]["normalized_weight"] += 1.0
            tampered_path = tmp / "cw_metadata_tampered.json"
            tampered_path.write_text(json.dumps(tampered))
            expect_refused(npz_path, tampered_path)


class MetricsTests(unittest.TestCase):
    def test_known_metrics_and_zero_prediction_class(self):
        # Class 2 has support but is never predicted -> must appear with 0s.
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        res = compute_metrics(y_true, y_pred, num_classes=4)
        self.assertEqual(len(res.per_class_f1), 4)
        self.assertEqual(res.per_class_precision[2], 0.0)
        self.assertEqual(res.per_class_recall[2], 0.0)
        self.assertEqual(res.per_class_support.tolist(), [2, 2, 2, 0])
        self.assertEqual(int(res.confusion_matrix.sum()), 6)
        self.assertEqual(res.confusion_matrix.shape, (4, 4))
        # Normalized rows with support sum to 1; empty-support row stays 0.
        self.assertAlmostEqual(float(res.confusion_matrix_normalized[0].sum()), 1.0)
        self.assertEqual(float(res.confusion_matrix_normalized[3].sum()), 0.0)
        # Class 3 never appears and is never predicted.
        self.assertEqual(res.per_class_f1[3], 0.0)

    def test_perfect_predictions_and_log_loss(self):
        y_true = np.array([0, 1, 2, 2, 1])
        proba = np.full((5, 3), 0.05)
        proba[np.arange(5), y_true] = 0.9
        expected_ll = float(-np.log(0.9))
        self.assertAlmostEqual(log_loss_from_proba(y_true, proba, 3), expected_ll, places=12)
        res = compute_metrics(y_true, np.argmax(proba, axis=1), num_classes=3, y_proba=proba)
        self.assertEqual(res.accuracy, 1.0)
        self.assertEqual(res.macro_f1, 1.0)
        self.assertAlmostEqual(res.log_loss, expected_ll, places=12)

    def test_macro_f1_only_matches_full(self):
        rng = np.random.default_rng(1)
        y_true = rng.integers(0, NUM_CLASSES, 500)
        y_pred = rng.integers(0, NUM_CLASSES, 500)
        full = compute_metrics(y_true, y_pred, num_classes=NUM_CLASSES)
        self.assertAlmostEqual(
            macro_f1_only(y_true, y_pred, num_classes=NUM_CLASSES), full.macro_f1, places=12
        )

    def test_evaluate_in_chunks(self):
        X, y = make_blobs(n_per_class=10, n_features=4, seed=3)
        calls = {"n": 0}

        def fake_predict(chunk):
            calls["n"] += 1
            proba = np.full((len(chunk), NUM_CLASSES), 1.0 / NUM_CLASSES)
            proba[np.arange(len(chunk)), np.argmax(chunk, axis=1) % NUM_CLASSES] = 0.5
            return proba

        res = evaluate_in_chunks(fake_predict, X, y, num_classes=NUM_CLASSES, chunk_size=37)
        self.assertGreater(calls["n"], 1)  # actually chunked
        self.assertEqual(res.num_samples, len(y))
        self.assertEqual(int(res.confusion_matrix.sum()), len(y))


class EarlyStoppingTests(unittest.TestCase):
    def test_tracker_best_vs_patience(self):
        tracker = MacroF1EarlyStoppingTracker(patience_blocks=2, min_delta=0.001)
        d1 = tracker.update(25, 0.50)
        self.assertTrue(d1.is_best and d1.improved_for_patience and not d1.should_stop)
        d2 = tracker.update(50, 0.5005)  # strict best, but < min_delta over patience-best
        self.assertTrue(d2.is_best)
        self.assertFalse(d2.improved_for_patience)
        self.assertEqual(d2.patience_counter_blocks, 1)
        d3 = tracker.update(75, 0.60)  # real improvement resets counter
        self.assertTrue(d3.improved_for_patience)
        self.assertEqual(d3.patience_counter_blocks, 0)
        tracker.update(100, 0.59)
        d5 = tracker.update(125, 0.59)
        self.assertTrue(d5.should_stop)
        self.assertEqual(d5.best_round, 75)
        with self.assertRaises(ValueError):
            tracker.update(150, float("nan"))


class TrainingLogicTests(unittest.TestCase):
    def test_unweighted_synthetic_training(self):
        X, y = make_blobs(n_per_class=40, n_features=8, seed=0)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 450)
        outcome = train_model(Xtr, ytr, Xva, yva, small_config())
        proba = outcome.best_booster.predict(Xva[:20])
        self.assertEqual(proba.shape, (20, NUM_CLASSES))
        pred = np.argmax(proba, axis=1)
        self.assertTrue(((pred >= 0) & (pred < NUM_CLASSES)).all())
        self.assertEqual(outcome.best_booster.num_trees(), outcome.best_round * NUM_CLASSES)
        self.assertGreaterEqual(outcome.best_round, 10)
        self.assertLessEqual(outcome.rounds_completed, 30)
        self.assertGreater(outcome.best_macro_f1, 0.5)

    def test_weighted_synthetic_training(self):
        X, y = make_blobs(n_per_class=40, n_features=8, seed=1)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 450)
        weights = np.linspace(0.5, 2.0, NUM_CLASSES)
        sw = sample_weights_for_labels(ytr, weights)
        outcome = train_model(
            Xtr, ytr, Xva, yva, small_config(use_class_weights=True), sample_weight=sw
        )
        self.assertEqual(outcome.best_booster.predict(Xva[:5]).shape, (5, NUM_CLASSES))

    def test_determinism_synthetic(self):
        X, y = make_blobs(n_per_class=15, n_features=6, seed=2)
        cfg = small_config(max_boost_rounds=10, eval_block_rounds=10,
                           early_stopping_patience_rounds=10)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 180)
        o1 = train_model(Xtr, ytr, Xva, yva, cfg)
        o2 = train_model(Xtr, ytr, Xva, yva, cfg)
        p1 = o1.best_booster.predict(Xva[:20])
        p2 = o2.best_booster.predict(Xva[:20])
        self.assertTrue(np.array_equal(p1, p2))

    def test_output_dir_write_once_and_artifacts(self):
        X, y = make_blobs(n_per_class=20, n_features=6, seed=4)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "synthetic_test"
            Xtr, ytr, Xva, yva = shuffled_split(X, y, 240)
            outcome = train_model(
                Xtr, ytr, Xva, yva,
                small_config(max_boost_rounds=10, eval_block_rounds=10,
                             early_stopping_patience_rounds=10),
                output_dir=out_dir,
            )
            self.assertTrue((out_dir / "checkpoints" / "best_model.txt").is_file())
            self.assertTrue((out_dir / "metrics" / "training_history.csv").is_file())
            self.assertTrue((out_dir / "metrics" / "best_validation_metrics.json").is_file())
            self.assertTrue((out_dir / "metrics" / "best_confusion_matrix.csv").is_file())
            # Reloading the saved best booster reproduces predictions.
            import lightgbm as lgb

            reloaded = lgb.Booster(model_file=str(out_dir / "checkpoints" / "best_model.txt"))
            self.assertEqual(reloaded.num_trees(), outcome.best_round * NUM_CLASSES)
            # Write-once: a second run into the same directory must refuse.
            with self.assertRaises(FileExistsError):
                prepare_experiment_output_dir(out_dir)
            with self.assertRaises(FileExistsError):
                train_model(
                    Xtr, ytr, Xva, yva,
                    small_config(max_boost_rounds=10, eval_block_rounds=10,
                                 early_stopping_patience_rounds=10),
                    output_dir=out_dir,
                )


def _fake_metrics_result(macro_f1, num_samples):
    zeros = np.zeros(NUM_CLASSES, dtype=np.float64)
    return MetricsResult(
        accuracy=0.0,
        macro_precision=float(macro_f1),
        macro_recall=float(macro_f1),
        macro_f1=float(macro_f1),
        weighted_precision=float(macro_f1),
        weighted_recall=float(macro_f1),
        weighted_f1=float(macro_f1),
        log_loss=1.0,
        per_class_precision=zeros.copy(),
        per_class_recall=zeros.copy(),
        per_class_f1=zeros.copy(),
        per_class_support=np.zeros(NUM_CLASSES, dtype=np.int64),
        confusion_matrix=np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
        confusion_matrix_normalized=np.zeros((NUM_CLASSES, NUM_CLASSES)),
        num_samples=int(num_samples),
        num_classes=NUM_CLASSES,
    )


class GuardTests(unittest.TestCase):
    def test_cli_refuses_before_any_data_loading(self):
        # G1: without --execute-real-training the CLI must refuse (exit 2)
        # and never reach run_real_experiment (which loads real data).
        with patch.object(train_module, "run_real_experiment") as mock_run:
            self.assertEqual(main([]), 2)
            self.assertEqual(main(["--experiment", "weighted"]), 2)
            mock_run.assert_not_called()

    def test_reports_preflight_before_dataset_loading(self):
        # H2: an existing reports destination must refuse before the
        # dataset loader is ever invoked.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reports_root = tmp / "reports"
            (reports_root / "exp1").mkdir(parents=True)
            cfg = small_config(
                experiment_name="exp1",
                output_root=tmp / "out",
                reports_root=reports_root,
            )
            with patch.object(
                train_module, "load_real_datasets",
                side_effect=AssertionError("dataset loader invoked"),
            ) as mock_load:
                with self.assertRaises(FileExistsError):
                    run_real_experiment(cfg)
                mock_load.assert_not_called()

    def test_protected_output_target_refused(self):
        # M3: outputs must never target protected historical directories.
        target = (
            PROJECT_ROOT
            / "data/processed/deepshield_work/model_outputs/resmlp/evil_exp"
        )
        with self.assertRaises(ValueError):
            prepare_experiment_output_dir(target)
        self.assertFalse(target.exists())


class PredictionConsistencyTests(unittest.TestCase):
    def test_chunked_and_full_predictions_equivalent(self):
        # G2: predict_proba_in_chunks and evaluate_in_chunks must agree
        # with direct full-array prediction/metrics.
        X, y = make_blobs(n_per_class=30, n_features=6, seed=7)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 300)
        outcome = train_model(
            Xtr, ytr, Xva, yva,
            small_config(max_boost_rounds=10, eval_block_rounds=10,
                         early_stopping_patience_rounds=10),
        )
        booster = outcome.best_booster
        full_proba = booster.predict(Xva)
        self.assertTrue(
            np.allclose(full_proba, predict_proba_in_chunks(booster, Xva, chunk_size=37), atol=1e-6)
        )
        res_chunked = evaluate_in_chunks(
            lambda c: booster.predict(c), Xva, yva,
            num_classes=NUM_CLASSES, chunk_size=37,
        )
        res_full = compute_metrics(
            yva, np.argmax(full_proba, axis=1), num_classes=NUM_CLASSES, y_proba=full_proba
        )
        self.assertEqual(res_chunked.macro_f1, res_full.macro_f1)
        self.assertEqual(res_chunked.accuracy, res_full.accuracy)
        self.assertTrue(np.array_equal(res_chunked.confusion_matrix, res_full.confusion_matrix))
        self.assertAlmostEqual(res_chunked.log_loss, res_full.log_loss, places=5)

    def test_final_booster_tree_count_matches_rounds(self):
        X, y = make_blobs(n_per_class=20, n_features=6, seed=8)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 200)
        outcome = train_model(
            Xtr, ytr, Xva, yva,
            small_config(max_boost_rounds=20, eval_block_rounds=10,
                         early_stopping_patience_rounds=20),
        )
        self.assertEqual(
            outcome.final_booster.num_trees(), outcome.rounds_completed * NUM_CLASSES
        )
        self.assertEqual(
            outcome.best_booster.num_trees(), outcome.best_round * NUM_CLASSES
        )


class StoppingIntegrationTests(unittest.TestCase):
    def test_integration_early_stopping_and_best_checkpoint(self):
        # G4+G3: with a scripted macro-F1 sequence (best at block 2, then
        # decline), training must stop at 40 rounds, the saved best model
        # must be the round-20 snapshot, and its saved predictions must
        # reproduce the best booster — not the final booster.
        X, y = make_blobs(n_per_class=20, n_features=6, seed=5)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 200)
        cfg = small_config(
            max_boost_rounds=100, eval_block_rounds=10,
            early_stopping_patience_rounds=20,
        )
        scripted = [
            _fake_metrics_result(m, len(yva)) for m in (0.50, 0.60, 0.59, 0.585, 0.58, 0.58)
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "synthetic_test"
            with patch.object(
                train_module, "evaluate_in_chunks", side_effect=scripted
            ) as mock_eval:
                outcome = train_model(Xtr, ytr, Xva, yva, cfg, output_dir=out_dir)
            self.assertTrue(outcome.stopped_early)
            self.assertEqual(outcome.rounds_completed, 40)
            self.assertEqual(outcome.best_round, 20)
            self.assertEqual(outcome.best_macro_f1, 0.60)
            self.assertEqual(len(outcome.history), 4)
            self.assertEqual(mock_eval.call_count, 4)
            self.assertEqual(outcome.best_booster.num_trees(), 20 * NUM_CLASSES)
            self.assertEqual(outcome.final_booster.num_trees(), 40 * NUM_CLASSES)
            self.assertLess(outcome.best_round, outcome.rounds_completed)

            import lightgbm as lgb

            reloaded = lgb.Booster(model_file=str(out_dir / "checkpoints" / "best_model.txt"))
            self.assertEqual(reloaded.num_trees(), 20 * NUM_CLASSES)
            self.assertTrue(
                np.allclose(reloaded.predict(Xva), outcome.best_booster.predict(Xva))
            )
            self.assertFalse(
                np.allclose(reloaded.predict(Xva), outcome.final_booster.predict(Xva))
            )

    def test_history_persisted_after_each_block(self):
        # H3: interrupting after block 1 must leave a 1-row history CSV.
        X, y = make_blobs(n_per_class=20, n_features=6, seed=6)
        Xtr, ytr, Xva, yva = shuffled_split(X, y, 200)
        real_eval = train_module.evaluate_in_chunks
        state = {"calls": 0}

        def flaky(fn, X_, y_, **kwargs):
            state["calls"] += 1
            if state["calls"] == 2:
                raise RuntimeError("simulated interruption")
            return real_eval(fn, X_, y_, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "synthetic_test"
            with patch.object(train_module, "evaluate_in_chunks", side_effect=flaky):
                with self.assertRaises(RuntimeError):
                    train_model(Xtr, ytr, Xva, yva, small_config(), output_dir=out_dir)
            history = pd.read_csv(out_dir / "metrics" / "training_history.csv")
            self.assertEqual(len(history), 1)
            self.assertEqual(int(history.loc[0, "iteration_end"]), 10)


if __name__ == "__main__":
    unittest.main()
