"""Synthetic-only tests for the Phase 6.5 inference CLI.

Synthetic metadata/parameters, a fake booster, and injected loader seams
only. The genuine checkpoint and preprocessing parameters are never
loaded: every test injects prebuilt detector/transformer objects through
``main``'s internal loader parameters (never CLI arguments).

Run: .venv/bin/python -m pytest tests/test_inference_cli_synthetic.py -q
"""

import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from src.inference import config as cfg
from src.inference.cli import build_parser, main
from src.inference.model import FrozenModelIdentity
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import load_raw_record_transformer
from src.inference.schema import load_feature_schema

RETAINED = ["Flow Duration", "Destination Port", "Fwd Header Length", "Init_Win_bytes_forward"]
CONSTANTS = ["Bwd PSH Flags"]
RAW78 = [*RETAINED, *CONSTANTS, "Fwd Header Length.1"]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}
MEDIANS = np.array([10.0, 100.0, 1000.0, -5.0])
SCALES = np.array([2.0, 10.0, 100.0, 1.0])


def record65(flow=14.0, port=120.0, fwd=900.0, win=-9.0):
    return {
        "Flow Duration": flow,
        "Destination Port": port,
        "Fwd Header Length": fwd,
        "Init_Win_bytes_forward": win,
    }


def record78(flow=14.0, port=120.0, fwd=900.0, win=-9.0):
    rec = record65(flow=flow, port=port, fwd=fwd, win=win)
    rec["Bwd PSH Flags"] = 0.0
    rec["Fwd Header Length.1"] = fwd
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
        "removed_duplicate_features": [{"kept": "Fwd Header Length", "removed": "Fwd Header Length.1"}],
    }
    path.write_text(json.dumps(payload))
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeBooster:
    """Intended class = round(X[:,0]) clipped, p=0.8 on it; records calls."""

    def __init__(self, num_classes=3, fail_on_call=None):
        self._num_classes = num_classes
        self.calls = []
        self.fail_on_call = fail_on_call

    def predict(self, X, num_iteration=None):
        self.calls.append((len(X), num_iteration))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("synthetic booster failure")
        n = len(X)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self._num_classes - 1)
        proba = np.full((n, self._num_classes), 0.1)
        proba[np.arange(n), intended] = 0.8
        return proba


class Recorder:
    """Loader seam double: counts calls, optionally raises, else returns obj."""

    def __init__(self, obj=None, exc=None):
        self.obj = obj
        self.exc = exc
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return self.obj


class CliBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.metadata = write_metadata(self.tmp / "preprocessing_metadata.json")
        self.params = self.tmp / "preprocessing_parameters.npz"
        np.savez(self.params, medians=MEDIANS.copy(), centers=MEDIANS.copy(), scales=SCALES.copy())
        self.schema = load_feature_schema(
            self.metadata, expected_num_features=len(RETAINED), expected_num_classes=len(CLASS_NAMES)
        )
        self.transformer = load_raw_record_transformer(
            metadata_path=self.metadata,
            params_path=self.params,
            expected_params_sha256=sha256_of(self.params),
            expected_num_features=len(RETAINED),
            expected_num_classes=len(CLASS_NAMES),
        )
        self.booster = FakeBooster()
        self.detector = self.make_detector(self.booster)
        self.detector_loader = Recorder(self.detector)
        self.transformer_loader = Recorder(self.transformer)

    def make_detector(self, booster, **kw):
        identity = FrozenModelIdentity(
            experiment="synthetic_exp",
            checkpoint_path="synthetic/checkpoints/best_model.txt",
            checkpoint_sha256="synthetic-sha",
            config_path="synthetic/configs/training_config.json",
            config_sha256="synthetic-config-sha",
            best_iteration=7,
            tree_count=10,
            schema=self.schema,
        )
        return FrozenDetector._from_identity(booster, identity, **kw)

    def write_csv(self, name, header, rows):
        path = self.tmp / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def write_records(self, records, header=None, name="data.csv"):
        header = list(header) if header is not None else list(RETAINED)
        return self.write_csv(name, header, [[r[h] for h in header] for r in records])

    def run_cli(self, argv, detector_loader=None, transformer_loader=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                argv,
                detector_loader=detector_loader or self.detector_loader,
                transformer_loader=transformer_loader or self.transformer_loader,
            )
        return code, out.getvalue(), err.getvalue()


class CliArgumentTests(CliBase):
    def test_parser_defaults(self):
        args = build_parser().parse_args(["--input", "x.csv"])
        self.assertEqual(args.chunk_size, cfg.DEFAULT_CHUNK_SIZE)
        self.assertEqual(args.top_k, cfg.DEFAULT_TOP_K)
        self.assertEqual(args.format, "csv")
        self.assertIsNone(args.output)

    def test_required_input_and_help(self):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main([])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--input", err.getvalue())

        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--input", out.getvalue())
        self.assertIn("--chunk-size", out.getvalue())

    def test_module_invocation_help_subprocess(self):
        proc = subprocess.run(
            [sys.executable, "-m", "src.inference.cli", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--input", proc.stdout)

    def test_missing_input_preflight_before_loading(self):
        code, out, err = self.run_cli(["--input", str(self.tmp / "nope.csv")])
        self.assertEqual(code, 1)
        self.assertIn("not found", err)
        self.assertEqual(self.detector_loader.calls, 0)
        self.assertEqual(self.transformer_loader.calls, 0)
        self.assertEqual(out, "")

    def test_directory_input_preflight_before_loading(self):
        code, _, err = self.run_cli(["--input", str(self.tmp)])
        self.assertEqual(code, 1)
        self.assertIn("not a regular file", err)
        self.assertEqual(self.detector_loader.calls, 0)

    def test_invalid_chunk_and_topk_positivity_preflight(self):
        path = self.write_records([record65()])
        for argv in (
            ["--input", str(path), "--chunk-size", "0"],
            ["--input", str(path), "--chunk-size=-2"],
            ["--input", str(path), "--top-k=-1"],
        ):
            code, _, err = self.run_cli(argv)
            self.assertEqual(code, 1, msg=argv)
            self.assertIn("error:", err)
        self.assertEqual(self.detector_loader.calls, 0)

    def test_invalid_chunk_and_topk_caps_rejected(self):
        path = self.write_records([record65()])
        code, _, err = self.run_cli(
            ["--input", str(path), "--chunk-size", str(cfg.MAX_BATCH_ROWS + 1)]
        )
        self.assertEqual(code, 1)
        self.assertIn("chunk_size", err)
        code, _, err = self.run_cli(["--input", str(path), "--top-k", "99"])
        self.assertEqual(code, 1)
        self.assertIn("top_k", err)

    def test_custom_arguments_accepted(self):
        path = self.write_records([record65(flow=12.0)])
        code, out, _ = self.run_cli(
            ["--input", str(path), "--chunk-size", "1", "--top-k", "1"]
        )
        self.assertEqual(code, 0)
        self.assertIn("row 0: Bot", out)
        self.assertIn("top_k: Bot=0.8", out)


class CliDisplayTests(CliBase):
    def test_single_row_display_and_uncalibrated_wording(self):
        path = self.write_records([record65(flow=14.0)])  # -> DDoS
        code, out, err = self.run_cli(["--input", str(path)])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("row 0: DDoS (class 2, attack-class prediction)", out)
        self.assertIn("confidence_uncalibrated=0.8", out)
        self.assertIn("benign_probability=0.1", out)
        self.assertIn("attack_probability=0.9", out)
        self.assertIn("top_k:", out)
        self.assertIn("uncalibrated predicted-class probabilities", out)
        self.assertEqual(err, "")

    def test_benign_wording_and_probabilities(self):
        path = self.write_records([record65(flow=10.0)])  # -> BENIGN
        code, out, _ = self.run_cli(["--input", str(path)])
        self.assertEqual(code, 0)
        self.assertIn("row 0: BENIGN (class 0, BENIGN prediction)", out)
        self.assertIn("benign_probability=0.8", out)
        self.assertIn("attack_probability=0.2", out)

    def test_multiple_batches_counts_and_provenance(self):
        recs = [record65(flow=f) for f in (10.0, 12.0, 14.0, 10.0)]
        path = self.write_records(recs)
        code, out, _ = self.run_cli(["--input", str(path), "--chunk-size", "2"])
        self.assertEqual(code, 0)
        for idx in range(4):
            self.assertIn(f"row {idx}:", out)
        self.assertIn("Processed 4 row(s).", out)
        self.assertIn("BENIGN predictions: 2", out)
        self.assertIn("Attack-class predictions: 2", out)
        self.assertIn("  BENIGN: 2", out)
        self.assertIn("  Bot: 1", out)
        self.assertIn("  DDoS: 1", out)
        self.assertIn("Model experiment: synthetic_exp", out)
        self.assertIn("Best iteration: 7", out)
        self.assertIn("Checkpoint SHA-256: synthetic-sha", out)

    def test_raw78_schema_display(self):
        path = self.write_records([record78(flow=12.0)], header=RAW78)
        code, out, _ = self.run_cli(["--input", str(path)])
        self.assertEqual(code, 0)
        self.assertIn("row 0: Bot", out)

    def test_header_only_zero_rows_no_booster_call(self):
        path = self.write_csv("h.csv", RETAINED, [])
        code, out, err = self.run_cli(["--input", str(path)])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Processed 0 row(s).", out)
        self.assertIn("BENIGN predictions: 0", out)
        self.assertIn("Attack-class predictions: 0", out)
        self.assertEqual(self.booster.calls, [])


class CliExportTests(CliBase):
    EXPECTED_HEADER_TOP2 = [
        "row_index", "predicted_class", "predicted_class_index", "is_benign",
        "is_attack_prediction", "confidence_uncalibrated", "benign_probability",
        "attack_probability", "top1_class", "top1_probability", "top2_class",
        "top2_probability", "model_experiment", "best_iteration", "checkpoint_sha256",
    ]

    def _read_csv(self, path):
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.reader(fh))

    def test_csv_export_headers_values_indices_provenance(self):
        recs = [record65(flow=f) for f in (10.0, 12.0, 14.0, 10.0, 12.0)]
        path = self.write_records(recs)
        out_path = self.tmp / "results.csv"
        code, out, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path),
             "--chunk-size", "2", "--top-k", "2"]
        )
        self.assertEqual(code, 0, msg=err)
        rows = self._read_csv(out_path)
        self.assertEqual(rows[0], self.EXPECTED_HEADER_TOP2)
        data = rows[1:]
        self.assertEqual([r[0] for r in data], ["0", "1", "2", "3", "4"])
        self.assertEqual(
            [r[1] for r in data], ["BENIGN", "Bot", "DDoS", "BENIGN", "Bot"]
        )
        self.assertEqual([r[3] for r in data], ["true", "false", "false", "true", "false"])
        self.assertEqual([r[4] for r in data], ["false", "true", "true", "false", "true"])
        self.assertTrue(all(r[5] == "0.8" for r in data))
        for r in data:
            self.assertEqual(r[8], r[1])  # top1 class == predicted class
            self.assertEqual(r[12], "synthetic_exp")
            self.assertEqual(r[13], "7")
            self.assertEqual(r[14], "synthetic-sha")
        self.assertIn("processed 5 rows", err)  # progress on stderr in export mode
        self.assertIn("Per-class prediction counts:", err)  # summary on stderr

    def test_csv_export_topk_zero_has_no_top_columns(self):
        path = self.write_records([record65(flow=12.0)])
        out_path = self.tmp / "top0.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--top-k", "0"]
        )
        self.assertEqual(code, 0, msg=err)
        header = self._read_csv(out_path)[0]
        self.assertFalse(any(c.startswith("top") for c in header))
        self.assertIn("confidence_uncalibrated", header)

    def test_jsonl_export_validity(self):
        path = self.write_records([record65(flow=12.0), record65(flow=10.0)])
        out_path = self.tmp / "results.jsonl"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path),
             "--format", "jsonl", "--chunk-size", "1"]
        )
        self.assertEqual(code, 0, msg=err)
        lines = out_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        records = [json.loads(line) for line in lines]
        self.assertEqual([r["row_index"] for r in records], [0, 1])
        self.assertEqual(records[0]["predicted_class_name"], "Bot")
        self.assertEqual(records[1]["predicted_class_name"], "BENIGN")
        for r in records:
            self.assertEqual(r["model_experiment"], "synthetic_exp")
            self.assertEqual(r["checkpoint_sha256"], "synthetic-sha")
            self.assertEqual(len(r["probabilities"]), 3)
            self.assertIn("confidence", r)

    def test_existing_output_rejected_and_preserved(self):
        path = self.write_records([record65()])
        out_path = self.tmp / "exists.csv"
        out_path.write_text("sentinel\n", encoding="utf-8")
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path)]
        )
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)
        self.assertEqual(out_path.read_text(encoding="utf-8"), "sentinel\n")
        self.assertEqual(self.detector_loader.calls, 0)

    def test_same_input_output_path_rejected(self):
        path = self.write_records([record65()])
        before = path.read_text(encoding="utf-8")
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(path)]
        )
        self.assertEqual(code, 1)
        self.assertIn("same file", err)
        self.assertEqual(path.read_text(encoding="utf-8"), before)
        self.assertEqual(self.detector_loader.calls, 0)

    def test_no_output_created_on_invalid_header(self):
        path = self.write_csv("badheader.csv", ["Wrong", *RETAINED[1:]], [[1.0, 2.0, 3.0, 4.0]])
        out_path = self.tmp / "should_not_exist.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path)]
        )
        self.assertEqual(code, 1)
        self.assertFalse(out_path.exists())
        self.assertEqual(self.booster.calls, [])

    def test_header_only_csv_export_creates_header_file(self):
        path = self.write_csv("h.csv", RETAINED, [])
        out_path = self.tmp / "empty_results.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--top-k", "2"]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(self._read_csv(out_path), [self.EXPECTED_HEADER_TOP2])
        self.assertEqual(self.booster.calls, [])

    def test_header_only_jsonl_export_creates_empty_file(self):
        path = self.write_csv("h.csv", RETAINED, [])
        out_path = self.tmp / "empty.jsonl"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--format", "jsonl"]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(out_path.read_text(encoding="utf-8"), "")


class CliFailureTests(CliBase):
    def test_detector_loader_failure(self):
        path = self.write_records([record65()])
        out_path = self.tmp / "r.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path)],
            detector_loader=Recorder(exc=RuntimeError("detector boom")),
        )
        self.assertEqual(code, 1)
        self.assertIn("detector boom", err)
        self.assertEqual(self.transformer_loader.calls, 0)
        self.assertFalse(out_path.exists())

    def test_transformer_loader_failure(self):
        path = self.write_records([record65()])
        out_path = self.tmp / "r.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path)],
            transformer_loader=Recorder(exc=RuntimeError("transformer boom")),
        )
        self.assertEqual(code, 1)
        self.assertIn("transformer boom", err)
        self.assertFalse(out_path.exists())

    def test_malformed_csv_stdout_partial_and_no_summary(self):
        path = self.write_records([record65(flow=10.0)])
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("abc,120,900,-9\n")
        code, out, err = self.run_cli(
            ["--input", str(path), "--chunk-size", "1"]
        )
        self.assertEqual(code, 1)
        self.assertIn("row 0: BENIGN", out)
        self.assertIn("PARTIAL OUTPUT", err)
        self.assertNotIn("Processed", out)
        self.assertNotIn("Per-class prediction counts", out)

    def test_midstream_failure_preserves_completed_csv_rows(self):
        # Also proves incremental writing: with a failing second chunk,
        # the first chunk's rows are already complete in the file.
        recs = [record65(flow=10.0), record65(flow=12.0), record65(flow=14.0)]
        path = self.write_records(recs)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("abc,120,900,-9\n")
        out_path = self.tmp / "partial.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--chunk-size", "2"]
        )
        self.assertEqual(code, 1)
        self.assertIn("PARTIAL OUTPUT", err)
        self.assertIn("processing did not complete", err)
        self.assertNotIn("Per-class prediction counts", err)
        with open(out_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows), 3)  # header + first chunk of 2
        self.assertEqual([r[0] for r in rows[1:]], ["0", "1"])

    def test_inference_failure_midstream_partial_output(self):
        booster = FakeBooster(fail_on_call=2)
        detector = self.make_detector(booster)
        path = self.write_records([record65() for _ in range(3)])
        out_path = self.tmp / "partial2.csv"
        code, _, err = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--chunk-size", "1"],
            detector_loader=Recorder(detector),
        )
        self.assertEqual(code, 1)
        self.assertIn("synthetic booster failure", err)
        self.assertIn("PARTIAL OUTPUT", err)
        with open(out_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows), 2)  # header + 1 completed row

    def test_cleanup_after_failure_allows_reuse(self):
        path = self.write_records([record65(flow=12.0)])
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("abc,120,900,-9\n")
        out_path = self.tmp / "partial3.csv"
        code, _, _ = self.run_cli(
            ["--input", str(path), "--output", str(out_path), "--chunk-size", "1"]
        )
        self.assertEqual(code, 1)
        # Both handles were closed: files are fully readable and the
        # input can be consumed again by a fresh successful run.
        self.assertTrue(path.read_text(encoding="utf-8").startswith("Flow Duration"))
        good = self.write_records([record65(flow=12.0)], name="good.csv")
        out2 = self.tmp / "good.csv.out"
        code, _, err = self.run_cli(
            ["--input", str(good), "--output", str(out2)]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertTrue(out2.exists())


if __name__ == "__main__":
    unittest.main()
