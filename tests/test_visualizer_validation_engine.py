"""Synthetic tests for the V2.2 validation engine (fake predictor/data)."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.visualizer.validation_engine import ValidationEngine

NAMES = ["BENIGN", "Bot", "DDoS", "Web Attack - Brute Force", "Web Attack - XSS"]
MAPPING = {n: i for i, n in enumerate(NAMES)}


class FakePredictor:
    def __init__(self, num_classes=5):
        self._k = num_classes

    def predict_proba(self, X):
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._k - 1)
        proba = np.full((len(X), self._k), 0.2 / (self._k - 1), dtype=float)
        proba[np.arange(len(X)), intended] = 0.8
        return proba


def make_integrity():
    return SimpleNamespace(
        features=("f0", "f1", "f2"),
        class_names=tuple(NAMES),
        label_mapping=dict(MAPPING),
    )


def chunks_from_pairs(pairs, size):
    def factory():
        for start in range(0, len(pairs), size):
            batch = pairs[start:start + size]
            X = np.array([[p, 0, 0] for _, p in batch], dtype=np.float32)
            y = np.array([t for t, _ in batch], dtype=np.int64)
            yield X, y
    return factory


PAIRS = [
    (0, 0), (0, 1), (1, 1), (1, 0), (2, 2),
    (3, 4), (4, 3), (4, 4), (2, 0), (1, 1),
]


class ValidationEngineTests(unittest.TestCase):
    def _engine(self, pairs=PAIRS, chunk=3, expected=None, predictor=None):
        return ValidationEngine(
            predictor or FakePredictor(),
            make_integrity(),
            chunk_size=chunk,
            expected_rows=len(pairs) if expected is None else expected,
            chunk_factory=chunks_from_pairs(pairs, chunk),
        )

    def test_aggregate_confusion_and_metrics(self):
        summary = self._engine().run()
        self.assertEqual(summary.status, "completed")
        self.assertEqual(summary.total_rows, len(PAIRS))
        expected_cm = np.zeros((5, 5), dtype=int)
        for t, p in PAIRS:
            expected_cm[t, p] += 1
        self.assertEqual(summary.confusion_matrix, expected_cm.tolist())
        self.assertEqual(summary.correct_predictions, int(np.trace(expected_cm)))
        self.assertEqual(
            summary.incorrect_predictions, len(PAIRS) - int(np.trace(expected_cm))
        )
        self.assertAlmostEqual(summary.accuracy, float(np.trace(expected_cm) / len(PAIRS)))
        # Independent per-class check via sklearn on the same pairs.
        from sklearn.metrics import precision_recall_fscore_support

        y_true = np.array([t for t, _ in PAIRS])
        y_pred = np.array([p for _, p in PAIRS])
        mp, mr, mf, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=np.arange(5), average="macro", zero_division=0
        )
        self.assertAlmostEqual(summary.macro_precision, float(mp))
        self.assertAlmostEqual(summary.macro_recall, float(mr))
        self.assertAlmostEqual(summary.macro_f1, float(mf))
        p_true = np.where(y_true == y_pred, 0.8, 0.2 / 4)
        self.assertAlmostEqual(summary.log_loss, float(-np.log(p_true).mean()))

    def test_attack_and_benign_error_counts(self):
        summary = self._engine().run()
        # Attacks->BENIGN: (1,0) and (2,0). BENIGN->attacks: (0,1) only.
        self.assertEqual(summary.attacks_misclassified_as_benign, 2)
        self.assertEqual(summary.benign_misclassified_as_attacks, 1)
        self.assertEqual(summary.total_attack_samples, 8)
        self.assertAlmostEqual(summary.attack_detection_rate, 6 / 8)
        self.assertAlmostEqual(summary.benign_false_positive_rate, 1 / 2)
        self.assertEqual(summary.benign_support, 2)
        self.assertAlmostEqual(summary.benign_recall, 0.5)

    def test_multi_chunk_matches_single_batch(self):
        one = self._engine(chunk=100).run()
        many = self._engine(chunk=2).run()
        self.assertEqual(one.confusion_matrix, many.confusion_matrix)
        self.assertAlmostEqual(one.macro_f1, many.macro_f1)
        self.assertAlmostEqual(one.log_loss, many.log_loss)
        self.assertEqual(many.chunks_processed, 5)

    def test_zero_support_class_safe(self):
        summary = self._engine(pairs=[(0, 0), (1, 1)]).run()
        self.assertEqual(len(summary.per_class_metrics), 5)
        for entry in summary.per_class_metrics[2:]:
            self.assertEqual(entry["support"], 0)
            self.assertEqual(entry["precision"], 0.0)
            self.assertEqual(entry["recall"], 0.0)
            self.assertEqual(entry["f1_score"], 0.0)
        # Normalized rows for zero-support classes are all-zero, no NaN.
        for row in summary.confusion_matrix_normalized[2:]:
            self.assertTrue(all(v == 0.0 for v in row))

    def test_progress_states_and_completion(self):
        events = []
        engine = self._engine()
        summary = engine.run(on_progress=lambda p: events.append(p))
        self.assertTrue(all(p.status == "running" for p in events[:-1]))
        self.assertEqual(events[-1].status, "completed")
        self.assertEqual(events[-1].rows_processed, len(PAIRS))
        self.assertEqual(summary.status, "completed")
        self.assertGreater(summary.throughput_rows_per_second, 0)

    def test_cancellation_between_chunks(self):
        engine = self._engine(chunk=2)

        def cancel_on_first(progress):
            if progress.chunks_processed == 1:
                engine.request_cancel()

        summary = engine.run(on_progress=cancel_on_first)
        self.assertEqual(summary.status, "cancelled")
        self.assertEqual(summary.total_rows, 2)
        self.assertEqual(summary.chunks_processed, 1)

    def test_concurrent_run_prevented(self):
        engine = self._engine()
        outcome = {}

        def reenter(progress):
            if "tried" not in outcome:
                outcome["tried"] = True
                try:
                    engine.run()
                    outcome["error"] = None
                except RuntimeError as exc:
                    outcome["error"] = str(exc)

        summary = engine.run(on_progress=reenter)
        self.assertEqual(summary.status, "completed")
        self.assertIn("already in progress", outcome["error"])

    def test_error_propagates_and_records_error_status(self):
        def bad_factory():
            yield np.zeros((1, 3), dtype=np.float32), np.array([0])
            raise RuntimeError("synthetic stream failure")

        engine = ValidationEngine(
            FakePredictor(), make_integrity(), chunk_size=10,
            expected_rows=10, chunk_factory=bad_factory,
        )
        with self.assertRaises(RuntimeError):
            engine.run()
        self.assertEqual(engine.last_summary.status, "error")
        self.assertIn("synthetic stream failure", engine.last_summary.error)
        self.assertFalse(engine.is_running)

    def test_row_count_mismatch_rejected(self):
        engine = self._engine(expected=len(PAIRS) + 3)
        with self.assertRaises(ValueError):
            engine.run()
        self.assertEqual(engine.last_summary.status, "error")


if __name__ == "__main__":
    unittest.main()
