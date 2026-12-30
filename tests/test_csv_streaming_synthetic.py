"""Synthetic-only tests for Phase 6.4 bounded CSV streaming detection.

Temporary synthetic metadata, parameters, CSVs, and a fake booster only.
The real checkpoint, genuine preprocessing parameters, and all real
datasets are never loaded or accessed.

Run: .venv/bin/python -m pytest tests/test_csv_streaming_synthetic.py -q
"""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import numpy as np

from src.inference import config as cfg
from src.inference import csv_streaming
from src.inference import iter_detect_csv
from src.inference.detection import DetectionResult
from src.inference.model import FrozenModelIdentity
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import load_raw_record_transformer
from src.inference.schema import FeatureSchema, load_feature_schema

# Mini retention schema using real names so Phase 6.3 rules apply:
# retained(4) + constant(1) + duplicate-dropped(1) = 6 raw names.
RETAINED = ["Flow Duration", "Destination Port", "Fwd Header Length", "Init_Win_bytes_forward"]
CONSTANTS = ["Bwd PSH Flags"]
DUP_KEPT = "Fwd Header Length"
DUP_REMOVED = "Fwd Header Length.1"
RAW78 = [*RETAINED, *CONSTANTS, DUP_REMOVED]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}

MEDIANS = np.array([10.0, 100.0, 1000.0, -5.0])
CENTERS = MEDIANS.copy()
SCALES = np.array([2.0, 10.0, 100.0, 1.0])


def record65(flow=14.0, port=120.0, fwd=900.0, win=-9.0):
    return {
        "Flow Duration": flow,
        "Destination Port": port,
        "Fwd Header Length": fwd,
        "Init_Win_bytes_forward": win,
    }


def record78(flow=14.0, port=120.0, fwd=900.0, win=-9.0, const=0.0, dup=None):
    rec = record65(flow=flow, port=port, fwd=fwd, win=win)
    rec["Bwd PSH Flags"] = const
    rec["Fwd Header Length.1"] = fwd if dup is None else dup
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


def write_params(path: Path) -> Path:
    np.savez(path, medians=MEDIANS.copy(), centers=CENTERS.copy(), scales=SCALES.copy())
    return path


class FakeBooster:
    """Intended class = round(X[:,0]) clipped, p=0.8 on it; records calls.

    ``inputs`` captures a copy of every matrix actually passed to
    ``predict`` so tests can assert the exact transformed values the
    detector received (e.g. missing-value imputation), not merely the
    resulting predicted class.
    """

    def __init__(self, num_classes=3, n_features=4):
        self._num_classes = num_classes
        self._n_features = n_features
        self.calls = []
        self.inputs = []

    def predict(self, X, num_iteration=None):
        self.calls.append((len(X), num_iteration))
        self.inputs.append(np.array(X, copy=True))
        n = len(X)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        proba = np.full((n, self._num_classes), 0.1)
        proba[np.arange(n), intended] = 0.8
        return proba


class CsvStreamingBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.metadata = write_metadata(self.tmp / "preprocessing_metadata.json")
        self.params = write_params(self.tmp / "preprocessing_parameters.npz")
        self.params_sha = sha256_of(self.params)
        self.schema = load_feature_schema(
            self.metadata,
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
        )
        self.transformer = self.make_transformer()
        self.booster = FakeBooster()
        self.detector = self.make_detector(self.booster)

    def make_transformer(self, **kw):
        kw.setdefault("expected_params_sha256", self.params_sha)
        kw.setdefault("expected_num_features", len(RETAINED))
        kw.setdefault("expected_num_classes", len(CLASS_NAMES))
        return load_raw_record_transformer(
            metadata_path=self.metadata, params_path=self.params, **kw
        )

    def make_detector(self, booster=None, schema=None, **kw):
        identity = FrozenModelIdentity(
            experiment="synthetic_exp",
            checkpoint_path="synthetic/checkpoints/best_model.txt",
            checkpoint_sha256="synthetic-sha",
            config_path="synthetic/configs/training_config.json",
            config_sha256="synthetic-config-sha",
            best_iteration=7,
            tree_count=10,
            schema=schema if schema is not None else self.schema,
        )
        return FrozenDetector._from_identity(
            booster if booster is not None else FakeBooster(), identity, **kw
        )

    def write_csv(self, name, header, rows):
        path = self.tmp / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def write_records(self, records, header=None, name="data.csv"):
        header = list(header) if header is not None else list(RETAINED)
        rows = [[rec[h] for h in header] for rec in records]
        return self.write_csv(name, header, rows)

    def stream(self, path, **kw):
        kw.setdefault("detector", self.detector)
        kw.setdefault("transformer", self.transformer)
        return iter_detect_csv(path, **kw)

    def collect(self, path, **kw):
        return list(self.stream(path, **kw))

    @staticmethod
    def flatten(batches):
        return [
            (first + offset, result)
            for first, batch in batches
            for offset, result in enumerate(batch)
        ]

    def class_names(self, batches):
        return [result.predicted_class_name for _, result in self.flatten(batches)]


class NormalOperationTests(CsvStreamingBase):
    def test_retained_schema_multiple_chunks_and_indices(self):
        # Flow 10 -> 0.0 -> BENIGN; 12 -> 1.0 -> Bot; 14 -> 2.0 -> DDoS.
        recs = [record65(flow=f) for f in (10.0, 12.0, 14.0, 10.0, 12.0)]
        path = self.write_records(recs)
        batches = self.collect(path, chunk_size=2)
        self.assertEqual([first for first, _ in batches], [0, 2, 4])
        self.assertEqual([len(batch) for _, batch in batches], [2, 2, 1])
        for _, batch in batches:
            self.assertIsInstance(batch, tuple)
            for result in batch:
                self.assertIsInstance(result, DetectionResult)
        self.assertEqual(
            [index for index, _ in self.flatten(batches)], [0, 1, 2, 3, 4]
        )
        self.assertEqual(
            self.class_names(batches), ["BENIGN", "Bot", "DDoS", "BENIGN", "Bot"]
        )

    def test_raw_schema_and_equivalence_with_retained(self):
        flows = (10.0, 12.0, 14.0)
        path65 = self.write_records(
            [record65(flow=f) for f in flows], name="r65.csv"
        )
        path78 = self.write_records(
            [record78(flow=f) for f in flows], header=RAW78, name="r78.csv"
        )
        results65 = [r for _, r in self.flatten(self.collect(path65, chunk_size=2))]
        results78 = [r for _, r in self.flatten(self.collect(path78, chunk_size=2))]
        self.assertEqual(results65, results78)

    def test_reordered_columns_both_schemas(self):
        header65 = list(reversed(RETAINED))
        path65 = self.write_records([record65(flow=12.0)], header=header65, name="a.csv")
        header78 = list(reversed(RAW78))
        path78 = self.write_records(
            [record78(flow=12.0)], header=header78, name="b.csv"
        )
        self.assertEqual(self.class_names(self.collect(path65)), ["Bot"])
        self.assertEqual(self.class_names(self.collect(path78)), ["Bot"])

    def test_exact_chunk_boundary_yields_no_empty_batch(self):
        path = self.write_records([record65() for _ in range(4)])
        batches = self.collect(path, chunk_size=2)
        self.assertEqual([(f, len(b)) for f, b in batches], [(0, 2), (2, 2)])

    def test_chunk_larger_than_file(self):
        path = self.write_records([record65(flow=10.0)])
        batches = self.collect(path, chunk_size=100)
        self.assertEqual([(f, len(b)) for f, b in batches], [(0, 1)])

    def test_top_k_zero_and_nonzero(self):
        path = self.write_records([record65(flow=12.0)])
        r0 = self.flatten(self.collect(path, top_k=0))[0][1]
        self.assertEqual(r0.top_predictions, ())
        r2 = self.flatten(self.collect(path, top_k=2))[0][1]
        self.assertEqual(len(r2.top_predictions), 2)
        self.assertEqual(r2.top_predictions[0].class_name, "Bot")

    def test_provenance_fields(self):
        path = self.write_records([record65(flow=12.0)])
        result = self.flatten(self.collect(path))[0][1]
        self.assertEqual(result.model_experiment, "synthetic_exp")
        self.assertEqual(result.best_iteration, 7)
        self.assertEqual(result.checkpoint_sha256, "synthetic-sha")
        self.assertTrue(result.is_attack_prediction)
        self.assertAlmostEqual(result.confidence, 0.8)


class HeaderValidationTests(CsvStreamingBase):
    def test_empty_file_rejected(self):
        path = self.tmp / "empty.csv"
        path.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_header_only_is_valid_empty_stream(self):
        path = self.write_csv("h.csv", RETAINED, [])
        self.assertEqual(self.collect(path), [])
        self.assertEqual(self.booster.calls, [])

    def test_missing_feature_rejected(self):
        header = RETAINED[:-1]
        path = self.write_records([record65()], header=header)
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_extra_feature_rejected(self):
        header = [*RETAINED, "Extra Feature"]
        rec = record65()
        rec["Extra Feature"] = 1.0
        path = self.write_records([rec], header=header)
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_label_column_rejected_both_schemas(self):
        rec = record65()
        rec["Label"] = "BENIGN"
        path65 = self.write_records([rec], header=[*RETAINED, "Label"], name="l65.csv")
        with self.assertRaises(ValueError):
            self.collect(path65)
        rec78 = record78()
        rec78["Label"] = "BENIGN"
        path78 = self.write_records(
            [rec78], header=[*RAW78, "Label"], name="l78.csv"
        )
        with self.assertRaises(ValueError):
            self.collect(path78)
        self.assertEqual(self.booster.calls, [])

    def test_partial_schema_rejected(self):
        # Retained schema plus one dropped constant is neither schema.
        header = [*RETAINED, "Bwd PSH Flags"]
        path = self.write_records([record78()], header=header)
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_whitespace_padded_header_rejected(self):
        header = [" Flow Duration", *RETAINED[1:]]
        path = self.write_csv("ws.csv", header, [[14.0, 120.0, 900.0, -9.0]])
        with self.assertRaises(ValueError):
            self.collect(path)

    def test_case_mismatched_header_rejected(self):
        header = ["flow duration", *RETAINED[1:]]
        path = self.write_csv("case.csv", header, [[14.0, 120.0, 900.0, -9.0]])
        with self.assertRaises(ValueError):
            self.collect(path)

    def test_duplicate_header_rejected(self):
        header = ["Destination Port", *RETAINED[1:], "Destination Port"]
        path = self.write_csv("dup.csv", header, [[120.0, 120.0, 900.0, -9.0, 120.0]])
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIn("Destination Port", str(ctx.exception))
        self.assertEqual(self.booster.calls, [])

    def test_duplicate_kept_dropped_collision_rejected(self):
        # The kept name appears twice *instead of* the dropped ".1" name.
        # (A pandas-based reader would mangle this into the legitimate
        # "Fwd Header Length.1" and silently accept it; csv.reader must not.)
        header = [*RETAINED, *CONSTANTS, DUP_KEPT]
        rec = record78()
        rows = [[rec[h] for h in header]]
        path = self.write_csv("collision.csv", header, rows)
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIn(DUP_KEPT, str(ctx.exception))
        self.assertEqual(self.booster.calls, [])


class RowValidationTests(CsvStreamingBase):
    def test_short_row_rejected_with_context(self):
        path = self.write_csv("short.csv", RETAINED, [[14.0, 120.0, 900.0]])
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIn("row 0", str(ctx.exception))

    def test_long_row_rejected(self):
        path = self.write_csv("long.csv", RETAINED, [[14.0, 120.0, 900.0, -9.0, 1.0]])
        with self.assertRaises(ValueError):
            self.collect(path)

    def test_blank_interior_line_rejected(self):
        path = self.tmp / "blank.csv"
        path.write_text(
            ",".join(RETAINED) + "\n14,120,900,-9\n\n12,120,900,-9\n",
            encoding="utf-8",
        )
        it = self.stream(path, chunk_size=1)
        first_first, first_batch = next(it)
        self.assertEqual((first_first, len(first_batch)), (0, 1))
        with self.assertRaises(ValueError):
            next(it)

    def test_non_numeric_value_rejected_with_column(self):
        path = self.write_csv("bad.csv", RETAINED, [["abc", 120.0, 900.0, -9.0]])
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIn("Flow Duration", str(ctx.exception))
        self.assertIn("row 0", str(ctx.exception))

    def test_quoted_thousands_and_bool_string_rejected(self):
        for cell in ("1,000", "True"):
            path = self.write_csv("bad2.csv", RETAINED, [[cell, 120.0, 900.0, -9.0]])
            with self.assertRaises(ValueError, msg=cell):
                self.collect(path)

    def test_empty_field_is_missing_and_imputed(self):
        # Empty Flow Duration -> None -> NaN -> median imputed. In this
        # fixture median == center (10.0), so the transformed value the
        # detector receives must be exactly 0.0. (A raw 0.0 substitution
        # would instead transform to (0-10)/2 = -5.0, which the class
        # assertion alone could not distinguish -- hence the captured
        # matrix assertion, not a predicted-class-only check.)
        path = self.write_csv("emptyfield.csv", RETAINED, [["", 120.0, 900.0, -9.0]])
        batches = self.collect(path)
        self.assertEqual(self.class_names(batches), ["BENIGN"])
        self.assertEqual(len(self.booster.inputs), 1)
        self.assertEqual(float(self.booster.inputs[0][0, 0]), 0.0)

    def test_missing_value_spellings_reach_detector_imputed_exactly(self):
        # Empty and whitespace-only fields are both missing (None ->
        # imputed median -> transformed exactly 0.0 in this fixture).
        for i, cell in enumerate(("", "   ", "\t")):
            path = self.write_csv(
                f"missing{i}.csv", RETAINED, [[cell, 120.0, 900.0, -9.0]]
            )
            batches = self.collect(path)
            self.assertEqual(self.class_names(batches), ["BENIGN"], msg=repr(cell))
            self.assertEqual(
                float(self.booster.inputs[-1][0, 0]), 0.0, msg=repr(cell)
            )

    def test_whitespace_padded_numeric_accepted(self):
        path = self.write_csv(
            "wsnum.csv", RETAINED, [[" 12 ", " 120", "900 ", " -9"]]
        )
        self.assertEqual(self.class_names(self.collect(path)), ["Bot"])

    def test_nan_inf_spellings_pass_through_transformer(self):
        # nan -> imputed; +/-inf -> NaN (Phase 6.3 D2) -> imputed. The
        # captured matrix proves each reached the detector transformed
        # to exactly 0.0 (median == center), beyond the class check.
        rows = [[v, 120.0, 900.0, -9.0] for v in ("nan", "inf", "-inf")]
        path = self.write_csv("naninf.csv", RETAINED, rows)
        self.assertEqual(
            self.class_names(self.collect(path)), ["BENIGN", "BENIGN", "BENIGN"]
        )
        self.assertEqual(len(self.booster.inputs), 1)
        for row in range(3):
            self.assertEqual(float(self.booster.inputs[0][row, 0]), 0.0)

    def test_duplicate_pair_mismatch_propagates(self):
        path = self.write_records(
            [record78(fwd=900.0, dup=901.0)], header=RAW78
        )
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_float32_overflow_propagates(self):
        path = self.write_csv("overflow.csv", RETAINED, [[1e300, 120.0, 900.0, -9.0]])
        with self.assertRaises(ValueError):
            self.collect(path)
        self.assertEqual(self.booster.calls, [])

    def test_failure_in_later_chunk_after_earlier_yield(self):
        recs = [record65(flow=10.0), record65(flow=12.0)]
        path = self.write_records(recs)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("abc,120,900,-9\n")
        it = self.stream(path, chunk_size=2)
        first, batch = next(it)
        self.assertEqual((first, len(batch)), (0, 2))
        self.assertEqual(len(self.booster.calls), 1)
        with self.assertRaises(ValueError) as ctx:
            next(it)
        self.assertIn("row 2", str(ctx.exception))


class ArgumentCompatibilityTests(CsvStreamingBase):
    def setUp(self):
        super().setUp()
        self.path = self.write_records([record65()])

    def test_invalid_chunk_sizes_rejected_eagerly(self):
        for bad in (0, -1, True, 1.5, "10", None, cfg.MAX_BATCH_ROWS + 1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                iter_detect_csv(
                    self.path,
                    detector=self.detector,
                    transformer=self.transformer,
                    chunk_size=bad,
                )

    def test_chunk_size_above_transformer_max_rejected(self):
        small = self.make_transformer(max_batch_rows=2)
        with self.assertRaises(ValueError):
            iter_detect_csv(
                self.path,
                detector=self.detector,
                transformer=small,
                chunk_size=3,
            )
        # Boundary itself is accepted.
        iter_detect_csv(
            self.path, detector=self.detector, transformer=small, chunk_size=2
        )

    def test_invalid_top_k_rejected_eagerly(self):
        for bad in (-1, 4, True, 1.5, "3"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                iter_detect_csv(
                    self.path,
                    detector=self.detector,
                    transformer=self.transformer,
                    top_k=bad,
                )
        for ok in (0, 3):
            iter_detect_csv(
                self.path,
                detector=self.detector,
                transformer=self.transformer,
                top_k=ok,
            )

    def test_wrong_detector_and_transformer_types(self):
        with self.assertRaises(TypeError):
            iter_detect_csv(
                self.path, detector=object(), transformer=self.transformer
            )
        with self.assertRaises(TypeError):
            iter_detect_csv(
                self.path, detector=self.detector, transformer=object()
            )
        with self.assertRaises(TypeError):
            iter_detect_csv(
                self.path, detector=self.transformer, transformer=self.detector
            )

    def test_feature_schema_mismatch_rejected_before_io_and_booster(self):
        reversed_schema = FeatureSchema(
            features=tuple(reversed(RETAINED)),
            class_names=tuple(CLASS_NAMES),
            label_mapping=dict(MAPPING),
        )
        booster = FakeBooster()
        detector = self.make_detector(booster, schema=reversed_schema)
        missing = self.tmp / "does_not_exist.csv"
        # Eager ValueError (not FileNotFoundError) proves rejection before I/O.
        with self.assertRaises(ValueError):
            iter_detect_csv(
                missing, detector=detector, transformer=self.transformer
            )
        self.assertEqual(booster.calls, [])

    def test_class_name_mismatch_rejected_before_booster(self):
        other_schema = FeatureSchema(
            features=tuple(RETAINED),
            class_names=("BENIGN", "Bot", "Other"),
            label_mapping={"BENIGN": 0, "Bot": 1, "Other": 2},
        )
        booster = FakeBooster()
        detector = self.make_detector(booster, schema=other_schema)
        with self.assertRaises(ValueError):
            iter_detect_csv(
                self.path, detector=detector, transformer=self.transformer
            )
        self.assertEqual(booster.calls, [])

    def test_detector_smaller_batch_cap_rejects_chunk(self):
        # M1: the CSV layer validates chunk_size against the global and
        # transformer caps only (never private detector attributes) and
        # preserves the detector's own fail-closed rejection. Eager
        # validation passes (3 <= transformer cap), then the detector
        # rejects the 3-row chunk against its max_batch_rows=2 before
        # any booster call, and no batch is yielded.
        booster = FakeBooster()
        detector = self.make_detector(booster, max_batch_rows=2, chunk_size=2)
        path = self.write_records(
            [record65() for _ in range(3)], name="cap.csv"
        )
        it = iter_detect_csv(
            path,
            detector=detector,
            transformer=self.transformer,
            chunk_size=3,
        )
        with self.assertRaises(ValueError):
            next(it)
        self.assertEqual(booster.calls, [])
        with self.assertRaises(StopIteration):
            next(it)


class EncodingParserTests(CsvStreamingBase):
    def test_utf8_bom_accepted(self):
        text = ",".join(RETAINED) + "\n12,120,900,-9\n"
        path = self.tmp / "bom.csv"
        path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
        self.assertEqual(self.class_names(self.collect(path)), ["Bot"])

    def test_invalid_utf8_wrapped_as_value_error(self):
        path = self.tmp / "badutf8.csv"
        path.write_bytes(
            (",".join(RETAINED) + "\n").encode("utf-8") + b"\xff,120,900,-9\n"
        )
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIsInstance(ctx.exception.__cause__, UnicodeDecodeError)
        self.assertEqual(self.booster.calls, [])

    def test_crlf_accepted(self):
        path = self.tmp / "crlf.csv"
        path.write_bytes(
            (",".join(RETAINED) + "\r\n12,120,900,-9\r\n").encode("utf-8")
        )
        self.assertEqual(self.class_names(self.collect(path)), ["Bot"])

    def test_malformed_quoting_wrapped_as_value_error(self):
        path = self.tmp / "quote.csv"
        path.write_text(
            ",".join(RETAINED) + '\n"unterminated,120,900,-9\n',
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIsInstance(ctx.exception.__cause__, csv.Error)

    def test_oversized_field_fails_closed(self):
        # A field larger than csv.field_size_limit() must fail closed
        # (wrapped ValueError from csv.Error), never be truncated or
        # partially parsed.
        path = self.tmp / "oversized.csv"
        oversized = "9" * (csv.field_size_limit() + 1)
        path.write_text(
            ",".join(RETAINED) + f"\n{oversized},120,900,-9\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            self.collect(path)
        self.assertIsInstance(ctx.exception.__cause__, csv.Error)
        self.assertEqual(self.booster.calls, [])


class LazyImportTests(unittest.TestCase):
    def test_plain_package_import_is_lazy(self):
        # M3: a fresh interpreter proves plain `import src.inference`
        # loads neither the CSV streaming module nor LightGBM. Pandas
        # is intentionally not asserted absent (pre-existing transitive
        # import via schema -> dataset loader).
        code = (
            "import sys\n"
            "import src.inference\n"
            "assert 'src.inference.csv_streaming' not in sys.modules, "
            "'csv_streaming loaded eagerly'\n"
            "assert 'lightgbm' not in sys.modules, 'lightgbm loaded eagerly'\n"
            "print('ok')\n"
        )
        project_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ok", proc.stdout)


class BoundednessLazinessTests(CsvStreamingBase):
    def test_returns_iterator_not_list_and_missing_file_is_lazy(self):
        missing = self.tmp / "missing.csv"
        it = self.stream(missing)  # must not raise or open yet
        self.assertIsInstance(it, Iterator)
        self.assertNotIsInstance(it, list)
        with self.assertRaises(FileNotFoundError):
            next(it)

    def test_directory_path_propagates_os_error(self):
        with self.assertRaises(OSError):
            self.collect(self.tmp)

    def test_no_io_or_prediction_before_first_next(self):
        path = self.write_records([record65(flow=12.0)])
        real_open = open
        handles = []

        def tracking_open(*args, **kwargs):
            fh = real_open(*args, **kwargs)
            handles.append(fh)
            return fh

        with mock.patch.object(csv_streaming, "open", tracking_open, create=True):
            it = self.stream(path)
            self.assertEqual(handles, [])
            self.assertEqual(self.booster.calls, [])
            first, batch = next(it)
            self.assertEqual(len(handles), 1)
            self.assertEqual((first, len(batch)), (0, 1))
            self.assertEqual(len(self.booster.calls), 1)

    def test_each_prediction_call_bounded_by_chunk_size(self):
        path = self.write_records([record65(flow=10.0) for _ in range(5)])
        self.collect(path, chunk_size=2)
        sizes = [n for n, _ in self.booster.calls]
        self.assertEqual(sizes, [2, 2, 1])
        self.assertTrue(all(n <= 2 for n in sizes))

    def test_later_chunk_not_read_before_preceding_yield(self):
        # Good chunk of 2, then a bad row: first next() must succeed
        # without touching the second chunk.
        path = self.write_records([record65(flow=10.0), record65(flow=12.0)])
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("abc,120,900,-9\n")
        it = self.stream(path, chunk_size=2)
        first, batch = next(it)
        self.assertEqual((first, [r.predicted_class_name for r in batch]),
                         (0, ["BENIGN", "Bot"]))
        with self.assertRaises(ValueError):
            next(it)

    def test_file_closed_at_eof(self):
        path = self.write_records([record65()])
        real_open = open
        handles = []

        def tracking_open(*args, **kwargs):
            fh = real_open(*args, **kwargs)
            handles.append(fh)
            return fh

        with mock.patch.object(csv_streaming, "open", tracking_open, create=True):
            self.collect(path)
            self.assertEqual(len(handles), 1)
            self.assertTrue(handles[0].closed)

    def test_file_closed_on_exception(self):
        path = self.write_csv("bad.csv", RETAINED, [["abc", 120.0, 900.0, -9.0]])
        real_open = open
        handles = []

        def tracking_open(*args, **kwargs):
            fh = real_open(*args, **kwargs)
            handles.append(fh)
            return fh

        with mock.patch.object(csv_streaming, "open", tracking_open, create=True):
            with self.assertRaises(ValueError):
                self.collect(path)
            self.assertEqual(len(handles), 1)
            self.assertTrue(handles[0].closed)

    def test_file_closed_on_explicit_generator_close(self):
        path = self.write_records([record65(), record65(), record65()])
        real_open = open
        handles = []

        def tracking_open(*args, **kwargs):
            fh = real_open(*args, **kwargs)
            handles.append(fh)
            return fh

        with mock.patch.object(csv_streaming, "open", tracking_open, create=True):
            it = self.stream(path, chunk_size=1)
            next(it)
            self.assertFalse(handles[0].closed)
            it.close()
            self.assertTrue(handles[0].closed)
            with self.assertRaises(StopIteration):
                next(it)


if __name__ == "__main__":
    unittest.main()
