"""Synthetic tests for src/preprocessing/run_pipeline.py (Phase 5.3).

Fake runners record invocations; no real preprocessing stage and no
real dataset is ever executed or accessed. Fixtures are tiny synthetic
files in TemporaryDirectory mirroring the approved provision layout.
"""

import csv
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

# Bare `pytest` does not put the repo root on sys.path (no
# pytest.ini/conftest bootstrap); ensure `src` is importable regardless
# of how pytest is invoked. All fixtures still pass --root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import run_pipeline as pipe


SOURCE_CONTENTS = {
    "data/processed/splits/train.csv": b"f0,Label\n1.0,BENIGN\n",
    "data/processed/splits/val.csv": b"f0,Label\n3.0,BENIGN\n",
    "reports/splits/split_report.md": b"# synthetic split report\n",
    "reports/splits/split_metadata.json": b'{"seed": 42}\n',
    "reports/splits/split_class_distribution.csv": b"label,train\nBENIGN,1\n",
}


class RecordingRunner:
    def __init__(self, exit_code=0, exc=None):
        self.calls = []
        self.timeouts = []
        self.exit_code = exit_code
        self.exc = exc

    def __call__(self, command, cwd, timeout=None):
        self.calls.append((list(command), Path(cwd)))
        self.timeouts.append(timeout)
        if self.exc is not None:
            raise self.exc
        return self.exit_code


class RunPipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.work = self.root / "data/processed/deepshield_work"
        for rel, content in SOURCE_CONTENTS.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self._write_manifest()

    def tearDown(self):
        self._tmp.cleanup()

    def _write_manifest(self):
        manifest = self.root / "HISTORICAL_PRESERVATION_MANIFEST.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["relative_path", "size_bytes", "sha256"])
            for rel, content in SOURCE_CONTENTS.items():
                writer.writerow(
                    [rel, len(content), hashlib.sha256(content).hexdigest()]
                )

    def _main(self, extra_args, runner):
        out = io.StringIO()
        with redirect_stdout(out):
            code = pipe.main(
                ["--root", str(self.root), "--work-dir", str(self.work),
                 *extra_args],
                runner=runner,
            )
        return code, out.getvalue()

    # 1 + 2. Dry-run (default and explicit) invokes no subprocess.
    def test_default_and_explicit_dry_run_invoke_nothing(self):
        for args in ([], ["--dry-run"]):
            with self.subTest(args=args):
                runner = RecordingRunner()
                code, out = self._main(args, runner)
                self.assertEqual(code, 0)
                self.assertEqual(runner.calls, [])
                self.assertIn("DRY RUN", out)
                self.assertFalse(self.work.exists())

    # 3. Explicit execute invokes only provisioning.
    def test_execute_invokes_only_provisioning(self):
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.calls), 1)
        command, _ = runner.calls[0]
        self.assertIn("provision_working_copies", " ".join(command))
        self.assertIn("PASS provision_working_copies", out)

    # 4. Protected stages are never executed (and are reported blocked).
    def test_protected_stages_never_executed(self):
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("BLOCKED-PROTECTED", out)
        for stage in pipe.STAGES:
            if stage.classification != pipe.SAFE:
                self.assertIn(stage.name, out)
        self.assertEqual(pipe.SAFE_STAGES, ("provision_working_copies",))

    # 5. --only rejects protected and unknown stages.
    def test_only_rejects_protected_and_unknown(self):
        for name in (
            "fit_preprocessing",
            "split_dataset",
            "calculate_class_weights",
            "no_such_stage",
        ):
            with self.subTest(stage=name):
                runner = RecordingRunner()
                code, out = self._main(["--execute", "--only", name], runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("REFUSED", out)

    def test_only_safe_stage_accepted(self):
        runner = RecordingRunner()
        code, _ = self._main(
            ["--execute", "--only", "provision_working_copies"], runner
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.calls), 1)

    # 6. Missing safe inputs fail preflight before any execution.
    def test_missing_safe_input_fails_preflight(self):
        (self.root / "data/processed/splits/val.csv").unlink()
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("missing approved source", out)

    def test_missing_manifest_fails_preflight(self):
        (self.root / "HISTORICAL_PRESERVATION_MANIFEST.csv").unlink()
        runner = RecordingRunner()
        code, _ = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])

    # 7. Existing output handling: refuse, preserve, execute nothing.
    def test_existing_output_refused_and_preserved(self):
        self.work.mkdir(parents=True)
        (self.work / "train.csv").write_bytes(b"pre-existing sentinel")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertEqual(
            (self.work / "train.csv").read_bytes(), b"pre-existing sentinel"
        )
        self.assertIn("already exists", out)

    # 8 + 13. Failure propagation; runner exceptions are controlled.
    def test_stage_failure_propagates_and_stops(self):
        runner = RecordingRunner(exit_code=3)
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 3)
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("FAIL provision_working_copies", out)
        self.assertIn("exit code 3", out)
        self.assertIn("Stopping on first failure", out)

    def test_runner_exception_is_controlled_failure(self):
        runner = RecordingRunner(exc=OSError("simulated runner failure"))
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 1)
        self.assertIn("runner error", out)
        self.assertNotIn("Traceback", out)

    # 9. Correct (registry) stage order.
    def test_registry_stage_order(self):
        self.assertEqual(
            [s.name for s in pipe.STAGES],
            [
                "clean_dataset",
                "conflict_analysis",
                "remove_conflicting_records",
                "split_dataset",
                "validate_splits",
                "provision_working_copies",
                "treat_invalid_values",
                "normalize_attack_labels",
                "fit_preprocessing",
                "calculate_class_weights",
            ],
        )

    # 10 + 12. Root/work-dir propagation and exact provisioning command.
    def test_provisioning_command_arguments_exact(self):
        runner = RecordingRunner()
        code, _ = self._main(["--execute"], runner)
        self.assertEqual(code, 0)
        command, cwd = runner.calls[0]
        resolved_root = self.root.resolve()
        self.assertEqual(
            command,
            [
                sys.executable,
                "-m",
                "src.preprocessing.provision_working_copies",
                "--root",
                str(resolved_root),
                "--work-dir",
                str(self.work),
                "--execute",
            ],
        )
        self.assertEqual(cwd, resolved_root)

    # 11. Invocation from an unrelated cwd still pins cwd=root.
    def test_unrelated_cwd_still_pins_root(self):
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                runner = RecordingRunner()
                code, _ = self._main(["--execute"], runner)
            finally:
                os.chdir(original)
        self.assertEqual(code, 0)
        _, cwd = runner.calls[0]
        self.assertEqual(cwd, self.root.resolve())

    # 14. Tests never point the runner at the real repository/dataset.
    def test_runner_targets_only_fixture_root(self):
        runner = RecordingRunner()
        code, _ = self._main(["--execute"], runner)
        self.assertEqual(code, 0)
        command, cwd = runner.calls[0]
        self.assertIn(str(self.root.resolve()), command)
        root_arg = command[command.index("--root") + 1]
        self.assertEqual(root_arg, str(self.root.resolve()))
        self.assertTrue(root_arg.startswith(str(Path(self._tmp.name))))


    # --- Safety corrections: symlink-safe preflight / paths / runner ---

    def test_symlinked_approved_source_refused(self):
        source = self.root / "data/processed/splits/train.csv"
        target = self.root / "elsewhere" / "train_real.csv"
        target.parent.mkdir(parents=True)
        target.write_bytes(SOURCE_CONTENTS["data/processed/splits/train.csv"])
        source.unlink()
        os.symlink(target, source)
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlink", out)
        self.assertFalse(self.work.exists())

    def test_symlinked_manifest_refused(self):
        manifest = self.root / "HISTORICAL_PRESERVATION_MANIFEST.csv"
        real_manifest = self.root / "manifest_real.csv"
        shutil.move(str(manifest), str(real_manifest))
        os.symlink(real_manifest, manifest)
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlinked manifest refused", out)

    def test_symlinked_destination_parent_refused(self):
        self.work.mkdir(parents=True)
        (self.work / "reports").mkdir()
        elsewhere = self.root / "elsewhere_reports"
        elsewhere.mkdir()
        os.symlink(elsewhere, self.work / "reports" / "splits")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlink", out)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_relative_work_dir_resolves_against_root_from_unrelated_cwd(self):
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                rel_work = self.root / "rel_work"
                rel_work.mkdir(parents=True)
                (rel_work / "train.csv").write_bytes(b"sentinel")
                runner = RecordingRunner()
                out = io.StringIO()
                with redirect_stdout(out):
                    code = pipe.main(
                        ["--root", str(self.root), "--work-dir", "rel_work",
                         "--execute"],
                        runner=runner,
                    )
                # Preflight saw the root-relative destination sentinel.
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertEqual(
                    (rel_work / "train.csv").read_bytes(), b"sentinel"
                )
                (rel_work / "train.csv").unlink()
                runner = RecordingRunner()
                out = io.StringIO()
                with redirect_stdout(out):
                    code = pipe.main(
                        ["--root", str(self.root), "--work-dir", "rel_work",
                         "--execute"],
                        runner=runner,
                    )
                self.assertEqual(code, 0)
                command, _ = runner.calls[0]
                self.assertEqual(
                    command[command.index("--work-dir") + 1],
                    str(self.root.resolve() / "rel_work"),
                )
                # '..' traversal in a relative work dir is refused.
                runner = RecordingRunner()
                out = io.StringIO()
                with redirect_stdout(out):
                    code = pipe.main(
                        ["--root", str(self.root),
                         "--work-dir", "../outside_rel", "--execute"],
                        runner=runner,
                    )
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("traversal refused", out.getvalue())
            finally:
                os.chdir(original)

    def test_runner_runtime_error_is_controlled_failure(self):
        runner = RecordingRunner(
            exc=RuntimeError("simulated runner runtime failure")
        )
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 1)
        self.assertIn("runner error", out)
        self.assertNotIn("Traceback", out)

    # --- Phase 5.4A: shared work-dir policy, structure, controlled errors ---

    def test_work_directory_regular_file_refused(self):
        self.work.parent.mkdir(parents=True, exist_ok=True)
        self.work.write_bytes(b"work-is-a-file sentinel")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("not a directory", out)
        self.assertEqual(self.work.read_bytes(), b"work-is-a-file sentinel")

    def test_destination_parent_regular_file_refused(self):
        self.work.mkdir(parents=True)
        (self.work / "reports").write_bytes(b"reports-is-a-file sentinel")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("not a directory", out)
        self.assertEqual(
            (self.work / "reports").read_bytes(),
            b"reports-is-a-file sentinel",
        )
        self.assertFalse((self.work / "train.csv").exists())

    def test_symlinked_work_ancestor_refused(self):
        real_base = self.root / "real_wbase"
        real_base.mkdir()
        link_base = self.root / "link_wbase"
        os.symlink(real_base, link_base)
        runner = RecordingRunner()
        out = io.StringIO()
        with redirect_stdout(out):
            code = pipe.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(link_base / "work"),
                    "--execute",
                ],
                runner=runner,
            )
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlink", out.getvalue())
        self.assertEqual(list(real_base.iterdir()), [])

    def test_relative_work_dir_effective_path_displayed(self):
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                runner = RecordingRunner()
                out = io.StringIO()
                with redirect_stdout(out):
                    code = pipe.main(
                        [
                            "--root", str(self.root),
                            "--work-dir", "rel_work",
                        ],
                        runner=runner,
                    )
                text = out.getvalue()
            finally:
                os.chdir(original)
            self.assertEqual(code, 0)
            self.assertEqual(runner.calls, [])
            self.assertIn(str(self.root.resolve() / "rel_work"), text)
            self.assertFalse((Path(elsewhere) / "rel_work").exists())

    def test_absolute_work_dir_with_dotdot_refused(self):
        # Shared Phase 5.4A policy: ANY '..' component is refused,
        # including in absolute paths (absolute paths without '..'
        # remain supported, as in every other test here).
        bad = self.root / "a" / ".." / "escape_work"
        runner = RecordingRunner()
        out = io.StringIO()
        with redirect_stdout(out):
            code = pipe.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(bad),
                    "--execute",
                ],
                runner=runner,
            )
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("traversal refused", out.getvalue())
        self.assertFalse((self.root / "escape_work").exists())

    def test_root_canonicalization_failure_is_controlled(self):
        runner = RecordingRunner()
        with patch.object(
            pipe.Path, "resolve",
            side_effect=OSError("simulated canonicalization failure"),
        ):
            code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("REFUSED", out)
        self.assertIn("canonicalize", out)

    def test_runner_non_integer_exit_is_controlled_failure(self):
        runner = RecordingRunner(exit_code=None)
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 1)
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("non-integer", out)
        self.assertNotIn("Traceback", out)

    def test_newline_in_work_dir_cannot_forge_log_output(self):
        weird_work = self.root / "work\nFAKE-PIPELINE-PASSED"
        runner = RecordingRunner()
        out = io.StringIO()
        with redirect_stdout(out):
            code = pipe.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(weird_work),
                    "--execute",
                ],
                runner=runner,
            )
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("work\\nFAKE-PIPELINE-PASSED", text)
        self.assertNotIn("\nFAKE-PIPELINE-PASSED", text)

    # --- Phase 5.4B: accurate dry-run, timeout, selection safety ---

    def test_dry_run_reports_performed_and_deferred_checks(self):
        runner = RecordingRunner()
        code, out = self._main([], runner)
        self.assertEqual(code, 0)
        self.assertEqual(runner.calls, [])
        self.assertFalse(self.work.exists())
        self.assertIn("CHECKS PERFORMED (dry-run preflight)", out)
        self.assertIn("SHA-256 versus manifest anchors", out)
        self.assertIn("exclusion scan", out)
        self.assertIn("DEFERRED UNTIL --execute", out)
        self.assertIn("hard-link promotion", out)
        self.assertIn("staged-copy SHA-256", out)
        self.assertIn("does not guarantee", out)
        self.assertIn("DRY RUN", out)

    def test_dry_run_missing_input_refused_without_subprocess(self):
        (self.root / "data/processed/splits/val.csv").unlink()
        runner = RecordingRunner()
        code, out = self._main([], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("missing approved source", out)
        self.assertFalse(self.work.exists())

    def test_dry_run_unreadable_approved_source_refused(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("chmod unreadability is not enforceable as root")
        source = self.root / "data/processed/splits/val.csv"
        os.chmod(source, 0)
        runner = RecordingRunner()
        try:
            code, out = self._main([], runner)
        finally:
            os.chmod(source, 0o644)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("unreadable", out)
        self.assertFalse(self.work.exists())

    def test_dry_run_manifest_problems_refused(self):
        def write_rows(rows):
            manifest = self.root / "HISTORICAL_PRESERVATION_MANIFEST.csv"
            with manifest.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["relative_path", "size_bytes", "sha256"])
                writer.writerows(rows)

        def good_rows():
            return [
                (rel, len(content), hashlib.sha256(content).hexdigest())
                for rel, content in SOURCE_CONTENTS.items()
            ]

        cases = {}
        bad_sha = good_rows()
        bad_sha[0] = (bad_sha[0][0], bad_sha[0][1], "not-a-sha")
        cases["malformed_sha"] = (bad_sha, "invalid manifest")
        cases["missing_anchor"] = (
            [r for r in good_rows() if not r[0].endswith("val.csv")],
            "no manifest anchor",
        )
        for label, (rows, needle) in cases.items():
            with self.subTest(case=label):
                write_rows(rows)
                runner = RecordingRunner()
                code, out = self._main([], runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn(needle, out)
                self.assertFalse(self.work.exists())

    def test_dry_run_scan_failure_refused(self):
        runner = RecordingRunner()
        with patch.object(
            pipe.Path, "iterdir",
            side_effect=OSError("simulated scan failure"),
        ):
            code, out = self._main([], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("exclusion scan failed", out)
        self.assertFalse(self.work.exists())

    def test_dry_run_existing_staging_refused(self):
        staging = self.work / pipe.prov.STAGING_NAME
        staging.mkdir(parents=True)
        runner = RecordingRunner()
        code, out = self._main([], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("staging", out)
        self.assertTrue(staging.is_dir())

    def test_protected_decoys_untouched_by_dry_run_and_execute(self):
        decoys = {
            "data/processed/splits/test.csv": b"PROTECTED_SENTINEL_DECOY",
            "data/processed/splits/split_assignments.npz": (
                b"PROTECTED_SENTINEL_DECOY"
            ),
            "data/processed/conflict_free_dataset.csv": (
                b"PROTECTED_SENTINEL_DECOY"
            ),
        }
        for rel, content in decoys.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for args in ([], ["--execute"]):
            with self.subTest(args=args):
                runner = RecordingRunner()
                code, out = self._main(args, runner)
                self.assertEqual(code, 0)
                self.assertNotIn("PROTECTED_SENTINEL_DECOY", out)
                for rel, content in decoys.items():
                    self.assertEqual((self.root / rel).read_bytes(), content)
                self.assertFalse((self.work / "test.csv").exists())
                self.assertFalse(
                    (self.work / "split_assignments.npz").exists()
                )

    def test_subprocess_timeout_is_controlled_failure(self):
        runner = RecordingRunner(
            exc=subprocess.TimeoutExpired(cmd="provision", timeout=7)
        )
        code, out = self._main(
            ["--execute", "--timeout-seconds", "7"], runner
        )
        self.assertEqual(code, 1)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(runner.timeouts, [7.0])
        self.assertIn("timed out", out)
        self.assertIn("Stopping on first failure", out)
        self.assertNotIn("PIPELINE PASSED", out)

    def test_default_timeout_forwarded_to_runner(self):
        runner = RecordingRunner()
        code, _ = self._main(["--execute"], runner)
        self.assertEqual(code, 0)
        self.assertEqual(
            runner.timeouts, [pipe.DEFAULT_STAGE_TIMEOUT_SECONDS]
        )

    def test_invalid_timeout_refused(self):
        runner = RecordingRunner()
        code, out = self._main(
            ["--execute", "--timeout-seconds=0"], runner
        )
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("--timeout-seconds", out)

    def test_invalid_stage_configuration_refused(self):
        registries = {
            "bogus_module": (
                pipe.StageSpec(
                    "provision_working_copies",
                    "src.bogus.module",
                    pipe.SAFE,
                    "bad module",
                ),
            ),
            "duplicate_name": (pipe.STAGES[5], pipe.STAGES[5]),
            "unknown_classification": (
                pipe.StageSpec(
                    "weird",
                    "src.preprocessing.provision_working_copies",
                    "weird-class",
                    "bad classification",
                ),
            ),
        }
        for label, registry in registries.items():
            with self.subTest(case=label):
                runner = RecordingRunner()
                with patch.object(pipe, "STAGES", registry):
                    code, out = self._main(["--execute"], runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("invalid stage configuration", out)
                self.assertNotIn("PIPELINE PASSED", out)

    def test_empty_safe_stage_selection_refused(self):
        no_safe = tuple(
            s for s in pipe.STAGES if s.classification != pipe.SAFE
        )
        for args in ([], ["--execute"]):
            with self.subTest(args=args):
                runner = RecordingRunner()
                with patch.object(pipe, "STAGES", no_safe):
                    code, out = self._main(args, runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("empty safe-stage selection", out)
                self.assertNotIn("PIPELINE PASSED", out)

    # --- Phase 5.5: real subprocess integration and timeout values ---

    def test_real_subprocess_provisions_synthetic_tree(self):
        # Synthetic protected decoys must remain untouched and absent
        # from every provisioned copy.
        decoys = {
            "data/processed/splits/test.csv": b"PROTECTED_SENTINEL_DECOY",
            "data/processed/splits/split_assignments.npz": (
                b"PROTECTED_SENTINEL_DECOY"
            ),
            "data/processed/conflict_free_dataset.csv": (
                b"PROTECTED_SENTINEL_DECOY"
            ),
        }
        for rel, content in decoys.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        # Make the real provisioning module importable from the
        # temporary root (subprocess cwd) via a symlink to the real
        # src tree; all writes still land in the temp root because
        # --root/--work-dir point there explicitly.
        real_src = Path(pipe.__file__).resolve().parent.parent
        os.symlink(real_src, self.root / "src", target_is_directory=True)
        out = io.StringIO()
        with patch.dict(
            os.environ, {"PYTHONDONTWRITEBYTECODE": "1"}
        ), redirect_stdout(out):
            code = pipe.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(self.work),
                    "--execute",
                ]
            )  # runner=None -> real default subprocess runner
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("PIPELINE PASSED", text)
        # Note: the child's own stdout inherits the real fd and is
        # not captured above; the destination contents below are
        # the proof that provisioning executed.
        for entry in pipe.prov.ALLOWLIST:
            dest = self.work / entry.dest_rel
            self.assertTrue(dest.is_file(), entry.dest_rel)
            self.assertEqual(
                dest.read_bytes(), SOURCE_CONTENTS[entry.source_rel]
            )
        self.assertFalse((self.work / pipe.prov.STAGING_NAME).exists())
        for rel, content in decoys.items():
            self.assertEqual((self.root / rel).read_bytes(), content)
        self.assertNotIn("PROTECTED_SENTINEL_DECOY", text)
        for path in self.work.rglob("*"):
            if path.is_file():
                self.assertNotIn(
                    b"PROTECTED_SENTINEL_DECOY", path.read_bytes()
                )

    def test_real_subprocess_timeout_kills_sleeping_stub(self):
        # Stub provisioning module in the temp root sleeps far longer
        # than the configured timeout; the real provisioning module
        # is never invoked (the stub shadows it via cwd module path).
        stub_dir = self.root / "src" / "preprocessing"
        stub_dir.mkdir(parents=True)
        (stub_dir / "provision_working_copies.py").write_text(
            "import time\ntime.sleep(30)\n", encoding="utf-8"
        )
        out = io.StringIO()
        start = time.monotonic()
        with patch.dict(
            os.environ, {"PYTHONDONTWRITEBYTECODE": "1"}
        ), redirect_stdout(out):
            code = pipe.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(self.work),
                    "--execute",
                    "--timeout-seconds", "0.5",
                ]
            )  # runner=None -> real default subprocess runner
        elapsed = time.monotonic() - start
        text = out.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("timed out", text)
        self.assertNotIn("PIPELINE PASSED", text)
        # subprocess.run(timeout=...) kills and reaps the child, so
        # the sleeping stub cannot outlive this call.
        self.assertLess(elapsed, 10)

    def test_invalid_timeout_values_refused(self):
        for value in ("-1", "nan", "inf", "-inf"):
            with self.subTest(value=value):
                runner = RecordingRunner()
                code, out = self._main(
                    ["--execute", f"--timeout-seconds={value}"], runner
                )
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("--timeout-seconds", out)
        runner = RecordingRunner()
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            self._main(["--execute", "--timeout-seconds", "abc"], runner)
        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(runner.calls, [])

    # --- Phase 5.5 completion: CLI, stage names, dangling links, hashes ---

    def test_invalid_cli_combinations_refused(self):
        combos = [
            ["--dry-run", "--execute"],
            ["--bogus-option"],
            ["--execute", "--only"],
            ["--execute", "--timeout-seconds"],
        ]
        for extra in combos:
            with self.subTest(extra=extra):
                runner = RecordingRunner()
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(
                    SystemExit
                ) as ctx:
                    self._main(extra, runner)
                self.assertEqual(ctx.exception.code, 2)
                self.assertEqual(runner.calls, [])
                self.assertFalse(self.work.exists())

    def test_only_rejects_every_non_safe_stage_in_both_modes(self):
        for stage in pipe.STAGES:
            if stage.classification == pipe.SAFE:
                continue
            for args in ([], ["--execute"]):
                with self.subTest(stage=stage.name, args=tuple(args)):
                    runner = RecordingRunner()
                    code, out = self._main(
                        [*args, "--only", stage.name], runner
                    )
                    self.assertEqual(code, 2)
                    self.assertEqual(runner.calls, [])
                    self.assertIn("REFUSED", out)

    def test_only_stage_name_validation(self):
        for name in (
            "Provision_Working_Copies",
            " provision_working_copies",
            "provision_working_copies ",
            "",
            "provision-working-copies",
        ):
            with self.subTest(name=name):
                runner = RecordingRunner()
                code, out = self._main(
                    ["--execute", "--only", name], runner
                )
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("REFUSED", out)
        runner = RecordingRunner()
        code, out = self._main(
            ["--execute", "--only", "bogus\nFAKE-PIPELINE-PASSED"],
            runner,
        )
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("bogus\\nFAKE-PIPELINE-PASSED", out)
        self.assertNotIn("\nFAKE-PIPELINE-PASSED", out)

    def test_relative_traversal_work_dir_variants_refused(self):
        for value in (
            "../escape_work_xyz",
            "a/../../escape_work_xyz",
            "..",
            "rel/..",
        ):
            with self.subTest(value=value):
                runner = RecordingRunner()
                out = io.StringIO()
                with redirect_stdout(out):
                    code = pipe.main(
                        ["--root", str(self.root), "--work-dir", value,
                         "--execute"],
                        runner=runner,
                    )
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("traversal refused", out.getvalue())
                self.assertFalse(
                    (self.root.parent / "escape_work_xyz").exists()
                )
                self.assertFalse((self.root / "escape_work_xyz").exists())

    def test_dangling_symlink_destination_refused(self):
        self.work.mkdir(parents=True)
        target = self.work / "no_such_target"
        os.symlink(target, self.work / "train.csv")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlink", out)
        self.assertEqual(
            os.readlink(self.work / "train.csv"), str(target)
        )
        self.assertFalse(target.exists())
        self.assertFalse((self.work / "val.csv").exists())

    def test_dangling_symlink_staging_refused(self):
        self.work.mkdir(parents=True)
        target = self.work / "no_such_staging_target"
        staging = self.work / pipe.prov.STAGING_NAME
        os.symlink(target, staging)
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("staging", out)
        self.assertIn("symlink", out)
        self.assertTrue(staging.is_symlink())
        self.assertFalse(target.exists())
        self.assertFalse((self.work / "train.csv").exists())

    def test_source_hash_mismatch_same_size_refused_both_modes(self):
        source = self.root / "data/processed/splits/train.csv"
        data = bytearray(source.read_bytes())
        data[0] ^= 0xFF
        source.write_bytes(bytes(data))
        for args in ([], ["--execute"]):
            with self.subTest(args=tuple(args)):
                runner = RecordingRunner()
                code, out = self._main(args, runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("hash/size mismatch", out)
                self.assertFalse(self.work.exists())

    def test_existing_destination_directory_refused(self):
        dest_dir = self.work / "train.csv"
        dest_dir.mkdir(parents=True)
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("already exists", out)
        self.assertTrue(dest_dir.is_dir())
        self.assertEqual(list(dest_dir.iterdir()), [])

    def test_symlinked_destination_file_refused(self):
        self.work.mkdir(parents=True)
        sentinel = self.root / "elsewhere" / "dest_sentinel.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b"dest-target-sentinel")
        os.symlink(sentinel, self.work / "train.csv")
        runner = RecordingRunner()
        code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("symlink", out)
        self.assertEqual(sentinel.read_bytes(), b"dest-target-sentinel")
        self.assertFalse((self.work / "val.csv").exists())

    def test_runner_bool_and_string_exit_codes_refused(self):
        for value in (True, "0"):
            with self.subTest(value=repr(value)):
                runner = RecordingRunner(exit_code=value)
                code, out = self._main(["--execute"], runner)
                self.assertEqual(code, 1)
                self.assertEqual(len(runner.calls), 1)
                self.assertIn("non-integer", out)
                self.assertNotIn("PIPELINE PASSED", out)
                self.assertNotIn("Traceback", out)

    def test_preflight_unexpected_error_controlled_and_log_safe(self):
        runner = RecordingRunner()
        with patch.object(
            pipe.prov,
            "_work_symlink_problem",
            side_effect=OSError("boom\nFAKE-PIPELINE-PASSED"),
        ):
            code, out = self._main(["--execute"], runner)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("PREFLIGHT REFUSED", out)
        self.assertIn("boom\\nFAKE-PIPELINE-PASSED", out)
        self.assertNotIn("\nFAKE-PIPELINE-PASSED", out)
        self.assertNotIn("Traceback", out)

    def test_stage_configuration_empty_name_and_module_refused(self):
        registries = {
            "empty_name": (
                pipe.StageSpec(
                    "",
                    "src.preprocessing.provision_working_copies",
                    pipe.SAFE,
                    "empty name",
                ),
            ),
            "empty_module": (
                pipe.StageSpec(
                    "provision_working_copies", "", pipe.SAFE,
                    "empty module",
                ),
            ),
        }
        for label, registry in registries.items():
            with self.subTest(case=label):
                runner = RecordingRunner()
                with patch.object(pipe, "STAGES", registry):
                    code, out = self._main(["--execute"], runner)
                self.assertEqual(code, 2)
                self.assertEqual(runner.calls, [])
                self.assertIn("invalid stage configuration", out)
                self.assertNotIn("PIPELINE PASSED", out)

    def test_real_subprocess_nonzero_exit_propagates(self):
        stub_dir = self.root / "src" / "preprocessing"
        stub_dir.mkdir(parents=True)
        (stub_dir / "provision_working_copies.py").write_text(
            "import sys\nsys.exit(7)\n", encoding="utf-8"
        )
        out = io.StringIO()
        with patch.dict(
            os.environ, {"PYTHONDONTWRITEBYTECODE": "1"}
        ), redirect_stdout(out):
            code = pipe.main(
                ["--root", str(self.root), "--work-dir", str(self.work),
                 "--execute"]
            )  # runner=None -> real default subprocess runner
        text = out.getvalue()
        self.assertEqual(code, 7)
        self.assertIn("FAIL provision_working_copies", text)
        self.assertIn("exit code 7", text)
        self.assertIn("Stopping on first failure", text)
        self.assertNotIn("PIPELINE PASSED", text)


if __name__ == "__main__":
    unittest.main()
