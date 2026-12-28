"""Synthetic tests for src/preprocessing/provision_working_copies.py.

All fixtures are tiny synthetic files created in TemporaryDirectory.
No real dataset is read; decoy "protected" files contain sentinel
strings that must never be copied or appear in utility output.
"""

import csv
import hashlib
import io
import os
import shutil
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

# Bare `pytest` does not put the repo root on sys.path (no
# pytest.ini/conftest bootstrap); ensure `src` is importable regardless
# of how pytest is invoked. All fixtures still pass --root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import provision_working_copies as prov


PROTECTED_SENTINEL = "PROTECTED_SENTINEL_XYZ"
UNKNOWN_SENTINEL = "UNKNOWN_SENTINEL_XYZ"

SOURCE_CONTENTS = {
    "data/processed/splits/train.csv": b"f0,Label\n1.0,BENIGN\n2.0,Bot\n",
    "data/processed/splits/val.csv": b"f0,Label\n3.0,BENIGN\n",
    "reports/splits/split_report.md": b"# synthetic split report\n",
    "reports/splits/split_metadata.json": b'{"seed": 42}\n',
    "reports/splits/split_class_distribution.csv": b"label,train\nBENIGN,1\n",
}
DECOY_CONTENTS = {
    "data/processed/splits/test.csv": f"{PROTECTED_SENTINEL}-test".encode(),
    "data/processed/splits/split_assignments.npz": (
        f"{PROTECTED_SENTINEL}-npz".encode()
    ),
    "data/processed/conflict_free_dataset.csv": (
        f"{PROTECTED_SENTINEL}-conflict-free".encode()
    ),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ProvisionWorkingCopiesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.work = self.root / "data/processed/deepshield_work"
        for rel, content in SOURCE_CONTENTS.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for rel, content in DECOY_CONTENTS.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self._write_manifest()

    def tearDown(self):
        self._tmp.cleanup()

    def _write_manifest(self, mutate_content=None, drop=()):
        rows = []
        for rel, content in SOURCE_CONTENTS.items():
            if rel in drop:
                continue
            data = mutate_content(rel, content) if mutate_content else content
            rows.append((rel, len(data), _sha256(data)))
        manifest = self.root / prov.MANIFEST_NAME
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["relative_path", "size_bytes", "sha256"])
            writer.writerows(rows)

    def _run(self, *extra_args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(self.work),
                 *extra_args]
            )
        return code, out.getvalue()

    def _dest(self, dest_rel):
        return self.work / dest_rel

    # 1. Default dry-run writes nothing.
    def test_dry_run_writes_nothing(self):
        code, out = self._run()
        self.assertEqual(code, 0)
        self.assertIn("DRY RUN", out)
        self.assertFalse(self.work.exists())

    # 2. Approved five-file provisioning.
    def test_execute_provisions_five_approved_files(self):
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        for entry in prov.ALLOWLIST:
            dest = self._dest(entry.dest_rel)
            self.assertTrue(dest.is_file(), entry.dest_rel)
            self.assertEqual(
                dest.read_bytes(), SOURCE_CONTENTS[entry.source_rel]
            )
        self.assertFalse((self.work / prov.STAGING_NAME).exists())

    # 3. Manifest hash verification (source corrupted after manifest).
    def test_incorrect_source_hash_refused(self):
        self._write_manifest(
            mutate_content=lambda rel, c: c + b"tampered"
            if rel.endswith("train.csv") else c
        )
        # Manifest now anchors tampered bytes; source no longer matches.
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertFalse(self._dest("train.csv").exists())

    def test_missing_manifest_anchor_refused(self):
        self._write_manifest(drop=("data/processed/splits/val.csv",))
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertFalse(self.work.exists())

    # 4. Staged-file verification (corrupt the staged copy).
    def test_staged_hash_mismatch_aborts_before_promotion(self):
        real_copy = prov._copy_file

        def corrupting_copy(src, dst):
            real_copy(src, dst)
            dst.write_bytes(dst.read_bytes() + b"corrupt")

        with patch.object(prov, "_copy_file", side_effect=corrupting_copy):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("staged hash mismatch", out)
        self.assertFalse(self._dest("train.csv").exists())
        self.assertTrue((self.work / prov.STAGING_NAME).is_dir())

    # 5. Existing destination refusal (preflight, nothing else written).
    def test_existing_destination_refused(self):
        self.work.mkdir(parents=True)
        self._dest("train.csv").write_bytes(b"pre-existing sentinel")
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertEqual(
            self._dest("train.csv").read_bytes(), b"pre-existing sentinel"
        )
        self.assertFalse(self._dest("val.csv").exists())

    # 6. Missing source refusal.
    def test_missing_source_refused(self):
        (self.root / "data/processed/splits/val.csv").unlink()
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertFalse(self.work.exists())

    # 8. Existing staging-directory refusal.
    def test_existing_staging_dir_refused(self):
        staging = self.work / prov.STAGING_NAME
        staging.mkdir(parents=True)
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertFalse(self._dest("train.csv").exists())
        self.assertTrue(staging.is_dir())

    # 9. Interrupted staging recovery: failure mid-copy preserves staging,
    #    blocks rerun, and succeeds after manual staging removal.
    def test_interrupted_staging_recovery(self):
        calls = {"n": 0}
        real_copy = prov._copy_file

        def failing_copy(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated interruption")
            real_copy(src, dst)

        with patch.object(prov, "_copy_file", side_effect=failing_copy):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("not promoted", out)
        staging = self.work / prov.STAGING_NAME
        self.assertTrue(staging.is_dir())
        self.assertFalse(self._dest("train.csv").exists())
        # Rerun is blocked while staging remains.
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        # Manual inspection/removal, then execute succeeds.
        shutil.rmtree(staging)
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertTrue(self._dest("train.csv").is_file())

    # 10. Verify-only success and tampered destination failure.
    def test_verify_only_success_and_tamper_failure(self):
        code, _ = self._run("--verify-only")
        self.assertEqual(code, 1)  # nothing provisioned yet
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        code, _ = self._run("--verify-only")
        self.assertEqual(code, 0)
        self._dest("val.csv").write_bytes(b"tampered destination")
        code, out = self._run("--verify-only")
        self.assertEqual(code, 1)
        self.assertIn("differs from source", out)

    # 11 + 14. Protected exclusion; sentinel contents never copied/output.
    def test_protected_artifacts_excluded_and_sentinel_absent(self):
        code, out = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertNotIn(PROTECTED_SENTINEL, out)
        self.assertFalse(self._dest("test.csv").exists())
        self.assertFalse(self._dest("split_assignments.npz").exists())
        self.assertFalse(
            self._dest("source_conflict_free_dataset.csv").exists()
        )
        for path in self.work.rglob("*"):
            if path.is_file():
                self.assertNotIn(
                    PROTECTED_SENTINEL.encode(), path.read_bytes()
                )
        self.assertIn("EXCLUDED-PROTECTED", out)

    # 12. Unknown artifact default-deny.
    def test_unknown_artifact_default_deny(self):
        unknown = self.root / "data/processed/splits/mystery.csv"
        unknown.write_bytes(UNKNOWN_SENTINEL.encode())
        code, out = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertIn("EXCLUDED-UNKNOWN", out)
        self.assertNotIn(UNKNOWN_SENTINEL, out)
        self.assertFalse(self._dest("mystery.csv").exists())

    # 13. Allowlist/denylist disjointness; no override flag exists.
    def test_allowlist_denylist_disjoint_and_no_override(self):
        allow = {entry.source_rel for entry in prov.ALLOWLIST}
        self.assertTrue(allow.isdisjoint(prov.DENYLIST))
        self.assertEqual(len(prov.ALLOWLIST), 5)
        dests = {
            "data/processed/splits/test.csv",
            "data/processed/splits/split_assignments.npz",
            "data/processed/conflict_free_dataset.csv",
        }
        self.assertEqual(set(prov.DENYLIST), dests)
        option_strings = {
            opt for action in prov.build_parser()._actions
            for opt in action.option_strings
        }
        self.assertFalse(
            any("protect" in opt or "include" in opt for opt in option_strings)
        )


    # --- Filesystem-safety hardening (Phase 5.2) ---

    def test_symlinked_source_file_refused(self):
        source = self.root / "data/processed/splits/train.csv"
        target = self.root / "elsewhere" / "train_real.csv"
        target.parent.mkdir(parents=True)
        target.write_bytes(SOURCE_CONTENTS[
            "data/processed/splits/train.csv"])
        source.unlink()
        os.symlink(target, source)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertFalse(self.work.exists())

    def test_symlinked_source_parent_directory_refused(self):
        splits_dir = self.root / "data/processed/splits"
        real_dir = self.root / "real_splits"
        shutil.move(str(splits_dir), str(real_dir))
        os.symlink(real_dir, splits_dir)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertFalse(self.work.exists())

    def test_symlinked_work_directory_refused(self):
        real_work = self.root / "real_work"
        real_work.mkdir()
        os.symlink(real_work, self.work)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertEqual(list(real_work.iterdir()), [])

    def test_symlinked_destination_parent_refused(self):
        self.work.mkdir(parents=True)
        (self.work / "reports").mkdir()
        elsewhere = self.root / "elsewhere_reports"
        elsewhere.mkdir()
        os.symlink(elsewhere, self.work / "reports" / "splits")
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertFalse(self._dest("train.csv").exists())

    def test_dangling_symlink_destination_treated_as_existing(self):
        self.work.mkdir(parents=True)
        dangling_target = self.work / "no_such_target"
        os.symlink(dangling_target, self.work / "train.csv")
        code, _ = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertEqual(
            os.readlink(self.work / "train.csv"), str(dangling_target)
        )
        self.assertFalse(self._dest("val.csv").exists())

    def test_destination_appearing_during_promotion_is_never_overwritten(self):
        real_copy = prov._copy_file
        created = []

        def racing_copy(src, dst):
            real_copy(src, dst)
            if not created:
                created.append(True)
                (self.work / "train.csv").write_bytes(b"concurrent sentinel")

        with patch.object(prov, "_copy_file", side_effect=racing_copy):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertEqual(
            self._dest("train.csv").read_bytes(), b"concurrent sentinel"
        )
        self.assertIn("not promoted", out)
        self.assertTrue((self.work / prov.STAGING_NAME).is_dir())

    def _rewrite_manifest(self, rows):
        manifest = self.root / prov.MANIFEST_NAME
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["relative_path", "size_bytes", "sha256"])
            writer.writerows(rows)

    def _manifest_rows(self):
        return [
            (rel, len(content), _sha256(content))
            for rel, content in SOURCE_CONTENTS.items()
        ]

    def test_duplicate_approved_manifest_entry_refused(self):
        rows = self._manifest_rows()
        rows.append(rows[0])
        self._rewrite_manifest(rows)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("duplicate", out)
        self.assertFalse(self.work.exists())

    def test_malformed_manifest_size_and_sha_refused(self):
        for field, bad in (("size", "not-a-size"), ("sha", "not-a-sha")):
            with self.subTest(field=field):
                rows = [
                    (rel, bad if (field == "size" and rel.endswith("train.csv")) else size,
                     bad if (field == "sha" and rel.endswith("train.csv")) else sha)
                    for rel, size, sha in self._manifest_rows()
                ]
                self._rewrite_manifest(rows)
                code, out = self._run("--execute")
                self.assertEqual(code, 2)
                self.assertIn("REFUSED", out)
                self.assertFalse(self.work.exists())

    def test_protected_manifest_rows_are_not_processed(self):
        rows = self._manifest_rows()
        rows.append(("data/processed/splits/test.csv", "bogus-size", "bogus-sha"))
        rows.append(("data/processed/conflict_free_dataset.csv", -1, "x"))
        self._rewrite_manifest(rows)
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertTrue(self._dest("train.csv").is_file())


    # --- Bookkeeping / cleanup fault injection ---

    def test_unlink_failure_after_link_still_reports_promoted(self):
        real_unlink = os.unlink

        def failing_unlink(path, *a, **kw):
            if str(path).endswith("train.csv") and "provision_staging" in str(path):
                raise OSError("simulated unlink failure")
            return real_unlink(path, *a, **kw)

        with patch.object(prov.os, "unlink", side_effect=failing_unlink):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("CLEANUP FAILURES", out)
        self.assertIn("promoted (5)", out)
        self.assertIn("train.csv", out)
        # Destination created by the successful link is intact.
        self.assertEqual(
            self._dest("train.csv").read_bytes(),
            SOURCE_CONTENTS["data/processed/splits/train.csv"],
        )
        for entry in prov.ALLOWLIST:
            self.assertTrue(self._dest(entry.dest_rel).is_file())
        self.assertTrue((self.work / prov.STAGING_NAME).is_dir())
        self.assertNotIn("EXECUTE PASSED", out)

    def test_staging_rmtree_failure_is_leftover_not_success(self):
        with patch.object(
            prov.shutil, "rmtree", side_effect=OSError("simulated cleanup failure")
        ):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("LEFTOVER STAGING", out)
        self.assertIn("promoted (5)", out)
        self.assertNotIn("EXECUTE PASSED", out)
        for entry in prov.ALLOWLIST:
            self.assertTrue(self._dest(entry.dest_rel).is_file())
        self.assertTrue((self.work / prov.STAGING_NAME).is_dir())

    # --- Verify-only ancestor safety ---

    def test_verify_only_detects_symlinked_work_ancestor(self):
        real_base = self.root / "real_base"
        real_work = real_base / "work"
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(real_work),
                 "--execute"]
            )
        self.assertEqual(code, 0)
        link_parent = self.root / "linkdir"
        os.symlink(real_base, link_parent)
        before = sorted(
            str(p.relative_to(real_work))
            for p in real_work.rglob("*") if p.is_file()
        )
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root),
                 "--work-dir", str(link_parent / "work"), "--verify-only"]
            )
        self.assertEqual(code, 1)
        self.assertIn("symlink", out.getvalue())
        after = sorted(
            str(p.relative_to(real_work))
            for p in real_work.rglob("*") if p.is_file()
        )
        self.assertEqual(before, after)
        self.assertFalse((real_work / prov.STAGING_NAME).exists())

    # --- Manifest path safety ---

    def test_symlinked_manifest_refused_before_opening(self):
        sentinel = "MANIFEST_SENTINEL_SHOULD_NOT_BE_READ"
        target = self.root / "elsewhere_manifest.csv"
        target.write_text(f"{sentinel}\n")
        manifest = self.root / prov.MANIFEST_NAME
        manifest.unlink()
        os.symlink(target, manifest)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out.lower())
        self.assertIn("manifest", out.lower())
        self.assertNotIn(sentinel, out)
        self.assertFalse(self.work.exists())

    # --- Unknown-name scanning through symlinked components ---

    def test_unknown_scan_does_not_descend_symlinked_component(self):
        real_data = self.root / "real_data"
        shutil.move(str(self.root / "data"), str(real_data))
        (real_data / "processed/splits/mystery2.csv").write_bytes(b"x")
        os.symlink(real_data, self.root / "data")
        code, out = self._run()
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertNotIn("mystery2", out)

    # --- Filesystem errors -> controlled failures ---

    def test_unreadable_source_produces_controlled_failure(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("chmod unreadability is not enforceable as root")
        source = self.root / "data/processed/splits/train.csv"
        os.chmod(source, 0)
        try:
            code, out = self._run("--execute")
        finally:
            os.chmod(source, 0o644)
        self.assertEqual(code, 2)
        self.assertIn("unreadable", out)
        self.assertFalse(self._dest("train.csv").exists())


    # --- Outside-root ancestor + controlled path errors (final fixes) ---

    def test_outside_root_symlinked_ancestor_refused(self):
        outside_parent = self.root.parent
        real_outside = outside_parent / "outside_real"
        real_work = real_outside / "work"
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(real_work),
                 "--execute"]
            )
        self.assertEqual(code, 0)
        link = outside_parent / "outside_link"
        os.symlink(real_outside, link)
        linked_work = link / "work"
        # Verify-only must detect the symlinked ancestor and write nothing.
        before = sorted(
            str(p.relative_to(real_work))
            for p in real_work.rglob("*") if p.is_file()
        )
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(linked_work),
                 "--verify-only"]
            )
        self.assertEqual(code, 1)
        self.assertIn("symlink", out.getvalue())
        after = sorted(
            str(p.relative_to(real_work))
            for p in real_work.rglob("*") if p.is_file()
        )
        self.assertEqual(before, after)
        # Execute preflight must likewise refuse a fresh linked work dir.
        real_work2 = outside_parent / "outside_real2" / "work"
        real_work2.mkdir(parents=True)
        link2 = outside_parent / "outside_link2"
        os.symlink(outside_parent / "outside_real2", link2)
        out_io = io.StringIO()
        with redirect_stdout(out_io):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(link2 / "work"),
                 "--execute"]
            )
        self.assertEqual(code, 2)
        self.assertIn("symlink", out_io.getvalue())
        self.assertEqual(list(real_work2.iterdir()), [])

    def test_root_canonicalization_failure_is_controlled(self):
        with patch.object(
            prov.Path, "resolve",
            side_effect=OSError("simulated canonicalization failure"),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                code = prov.main(
                    ["--root", str(self.root), "--work-dir", str(self.work),
                     "--execute"]
                )
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out.getvalue())
        self.assertIn("canonicalize", out.getvalue())
        self.assertFalse(self.work.exists())

    def test_exclusion_scan_failure_is_controlled_refusal(self):
        def boom(*args, **kwargs):
            raise OSError("simulated scan failure")

        with patch.object(prov.Path, "iterdir", side_effect=boom):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("SCAN-ERROR", out)
        self.assertIn("REFUSED", out)
        self.assertFalse(self.work.exists())

    def test_unknown_names_is_dir_oserror_fails_closed(self):
        with patch.object(
            prov.Path, "is_dir",
            side_effect=OSError("simulated directory metadata failure"),
        ):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("SCAN-ERROR", out)
        self.assertIn("REFUSED", out)
        self.assertNotIn("Traceback", out)
        self.assertFalse(self.work.exists())

    # --- Phase 5.4A: directory structure, normalization, errors, logs ---

    def test_work_directory_regular_file_refused(self):
        self.work.parent.mkdir(parents=True, exist_ok=True)
        self.work.write_bytes(b"work-is-a-file sentinel")
        for extra in ([], ["--execute"]):
            with self.subTest(extra=extra):
                code, out = self._run(*extra)
                self.assertEqual(code, 2)
                self.assertIn("not a directory", out)
                self.assertEqual(
                    self.work.read_bytes(), b"work-is-a-file sentinel"
                )

    def test_destination_parent_regular_file_refused(self):
        self.work.mkdir(parents=True)
        (self.work / "reports").write_bytes(b"reports-is-a-file sentinel")
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("not a directory", out)
        self.assertEqual(
            (self.work / "reports").read_bytes(),
            b"reports-is-a-file sentinel",
        )
        # Preflight refuses everything; nothing is partially provisioned.
        self.assertFalse((self.work / "train.csv").exists())
        self.assertFalse((self.work / "val.csv").exists())

    def test_symlinked_ancestor_during_directory_creation_refused(self):
        real_base = self.root / "real_base"
        real_base.mkdir()
        link_base = self.root / "link_base"
        os.symlink(real_base, link_base)
        work = link_base / "work"
        with self.assertRaises(ValueError) as ctx:
            prov._ensure_safe_dir(work, work / "sub")
        self.assertIn("symlink", str(ctx.exception))
        # Creation must not have traversed the link into the real tree.
        self.assertEqual(list(real_base.iterdir()), [])

    def test_relative_work_dir_is_root_relative_not_cwd_relative(self):
        original = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                out = io.StringIO()
                with redirect_stdout(out):
                    code = prov.main(
                        [
                            "--root", str(self.root),
                            "--work-dir", "rel_work",
                            "--execute",
                        ]
                    )
                text = out.getvalue()
            finally:
                os.chdir(original)
            self.assertEqual(code, 0)
            self.assertTrue((self.root / "rel_work" / "train.csv").is_file())
            self.assertFalse((Path(elsewhere) / "rel_work").exists())
            # Effective work-dir path is displayed.
            self.assertIn(str(self.root.resolve() / "rel_work"), text)

    def test_absolute_work_dir_with_dotdot_refused(self):
        # Policy (Phase 5.4A): ANY '..' component, absolute or
        # relative, is refused; absolute paths without '..' remain
        # supported (covered by all other tests using absolute paths).
        bad = self.root / "a" / ".." / "escape_work"
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(bad),
                    "--execute",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("traversal refused", out.getvalue())
        self.assertFalse((self.root / "escape_work").exists())
        self.assertFalse((self.root / "a" / "escape_work").exists())

    def test_malformed_csv_error_is_controlled_refusal(self):
        manifest = self.root / prov.MANIFEST_NAME
        manifest.write_bytes(
            b"relative_path,size_bytes,sha256\n"
            b"data/processed/splits/train.csv,1,\x00bad\n"
        )
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("invalid manifest", out)
        self.assertFalse(self.work.exists())

    def test_invalid_manifest_encoding_is_controlled_refusal(self):
        manifest = self.root / prov.MANIFEST_NAME
        manifest.write_bytes(
            b"relative_path,size_bytes,sha256\n\xff\xfe invalid\n"
        )
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("invalid manifest", out)
        self.assertFalse(self.work.exists())

    def test_allowlist_denylist_overlap_detected(self):
        overlap = prov.ProvisionEntry(prov.DENYLIST[0], "overlap.csv")
        with patch.object(
            prov, "ALLOWLIST", prov.ALLOWLIST + (overlap,)
        ):
            with self.assertRaises(AssertionError):
                prov.validate_allowlist_denylist()
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertIn("overlap", out)
        self.assertFalse(self.work.exists())

    def test_staging_directory_permissions_restrictive(self):
        real_copy = prov._copy_file
        staging = self.work / prov.STAGING_NAME
        modes = []

        def recording_copy(src, dst):
            modes.append(stat.S_IMODE(staging.stat().st_mode))
            return real_copy(src, dst)

        with patch.object(prov, "_copy_file", side_effect=recording_copy):
            code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertTrue(modes)
        for mode in modes:
            self.assertEqual(mode & 0o077, 0)

    def test_newline_in_work_dir_cannot_forge_log_output(self):
        weird_work = self.root / "work\nFAKE-EXECUTE-PASSED"
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                [
                    "--root", str(self.root),
                    "--work-dir", str(weird_work),
                ]
            )
        text = out.getvalue()
        self.assertEqual(code, 0)
        # The newline is escaped onto a single log line...
        self.assertIn("work\\nFAKE-EXECUTE-PASSED", text)
        self.assertTrue(text.splitlines()[0] != "FAKE-EXECUTE-PASSED")
        # ...and never appears as a raw forged line.
        self.assertNotIn("\nFAKE-EXECUTE-PASSED", text)

    # --- Phase 5.5: partial promotion, rerun, staging symlink, verify ---

    def test_partial_promotion_link_failure_on_third_file(self):
        real_link = os.link
        calls = {"n": 0}

        def failing_link(src, dst, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("simulated link failure on third promotion")
            return real_link(src, dst, *args, **kwargs)

        with patch.object(prov.os, "link", side_effect=failing_link):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("PROVISIONING FAILED during promotion", out)
        self.assertIn("promoted (2)", out)
        self.assertIn("train.csv", out)
        self.assertIn("val.csv", out)
        self.assertNotIn("EXECUTE PASSED", out)
        # Exactly the first two destinations were promoted, intact.
        for entry in prov.ALLOWLIST[:2]:
            dest = self._dest(entry.dest_rel)
            self.assertTrue(dest.is_file(), entry.dest_rel)
            self.assertEqual(
                dest.read_bytes(), SOURCE_CONTENTS[entry.source_rel]
            )
        # Remaining destinations were not created...
        for entry in prov.ALLOWLIST[2:]:
            self.assertFalse(
                self._dest(entry.dest_rel).exists(), entry.dest_rel
            )
        # ...and their staged copies remain in preserved staging
        # (promoted staged copies were unlinked after linking).
        staging = self.work / prov.STAGING_NAME
        self.assertTrue(staging.is_dir())
        self.assertFalse((staging / "train.csv").exists())
        for entry in prov.ALLOWLIST[2:]:
            self.assertTrue(
                (staging / entry.dest_rel).is_file(), entry.dest_rel
            )

    def test_rerun_after_success_refused_and_destinations_preserved(self):
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        snapshot = {
            entry.dest_rel: self._dest(entry.dest_rel).read_bytes()
            for entry in prov.ALLOWLIST
        }
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("already exists", out)
        for entry in prov.ALLOWLIST:
            self.assertEqual(
                self._dest(entry.dest_rel).read_bytes(),
                snapshot[entry.dest_rel],
            )
        self.assertFalse((self.work / prov.STAGING_NAME).exists())
        code, _ = self._run("--verify-only")
        self.assertEqual(code, 0)

    def test_staging_symlink_refused_and_target_untouched(self):
        elsewhere = self.root / "elsewhere_staging"
        elsewhere.mkdir()
        self.work.mkdir(parents=True)
        staging = self.work / prov.STAGING_NAME
        os.symlink(elsewhere, staging)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("staging", out)
        self.assertIn("symlink", out)
        self.assertTrue(staging.is_symlink())
        self.assertEqual(os.readlink(staging), str(elsewhere))
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertFalse((self.work / "train.csv").exists())

    def test_verify_only_bad_destinations(self):
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        val_dest = self._dest("val.csv")
        val_rel = "data/processed/splits/val.csv"
        with self.subTest(case="destination_is_directory"):
            val_dest.unlink()
            val_dest.mkdir()
            try:
                code, out = self._run("--verify-only")
                self.assertEqual(code, 1)
                self.assertIn("val.csv", out)
            finally:
                val_dest.rmdir()
                val_dest.write_bytes(SOURCE_CONTENTS[val_rel])
        with self.subTest(case="unreadable_destination"):
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                self.skipTest(
                    "chmod unreadability is not enforceable as root"
                )
            os.chmod(val_dest, 0)
            try:
                code, out = self._run("--verify-only")
            finally:
                os.chmod(val_dest, 0o644)
            self.assertEqual(code, 1)
            self.assertIn("unreadable destination", out)
        code, _ = self._run("--verify-only")
        self.assertEqual(code, 0)

    # --- Phase 5.5 completion: CLI, traversal, dangling links, aliasing ---

    def test_invalid_cli_combinations_refused(self):
        combos = [
            ("--execute", "--verify-only"),
            ("--dry-run", "--execute"),
            ("--dry-run", "--verify-only"),
            ("--bogus-option",),
            ("--execute", "--work-dir"),
        ]
        for extra in combos:
            with self.subTest(extra=extra):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(
                    SystemExit
                ) as ctx:
                    self._run(*extra)
                self.assertEqual(ctx.exception.code, 2)
                self.assertFalse(self.work.exists())

    def test_relative_work_dir_traversal_variants_refused(self):
        for value in (
            "../escape_work_xyz",
            "a/../../escape_work_xyz",
            "..",
            "rel/..",
        ):
            with self.subTest(value=value):
                out = io.StringIO()
                with redirect_stdout(out):
                    code = prov.main(
                        ["--root", str(self.root), "--work-dir", value,
                         "--execute"]
                    )
                self.assertEqual(code, 2)
                self.assertIn("traversal refused", out.getvalue())
                self.assertFalse(
                    (self.root.parent / "escape_work_xyz").exists()
                )
                self.assertFalse((self.root / "escape_work_xyz").exists())

    def test_dangling_symlinked_source_refused(self):
        source = self.root / "data/processed/splits/train.csv"
        source.unlink()
        os.symlink(self.root / "no_such_source.csv", source)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertFalse(self.work.exists())

    def test_dangling_symlinked_staging_refused(self):
        self.work.mkdir(parents=True)
        target = self.work / "no_such_staging_target"
        staging = self.work / prov.STAGING_NAME
        os.symlink(target, staging)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("staging", out)
        self.assertIn("symlink", out)
        self.assertTrue(staging.is_symlink())
        self.assertEqual(os.readlink(staging), str(target))
        self.assertFalse(target.exists())
        self.assertFalse(self._dest("train.csv").exists())

    def test_dangling_symlinked_work_dir_refused(self):
        target = self.root / "no_such_work_target"
        os.symlink(target, self.work)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertTrue(self.work.is_symlink())
        self.assertFalse(target.exists())

    def test_symlinked_destination_file_refused_and_target_preserved(self):
        self.work.mkdir(parents=True)
        sentinel = self.root / "elsewhere" / "dest_sentinel.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b"dest-target-sentinel")
        os.symlink(sentinel, self.work / "train.csv")
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("symlink", out)
        self.assertEqual(sentinel.read_bytes(), b"dest-target-sentinel")
        self.assertFalse(self._dest("val.csv").exists())

    def test_hardlinked_destination_refused_and_decoy_preserved(self):
        self.work.mkdir(parents=True)
        decoy = self.root / "data/processed/splits/test.csv"
        os.link(decoy, self.work / "train.csv")
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("already exists", out)
        self.assertEqual(
            decoy.read_bytes(),
            DECOY_CONTENTS["data/processed/splits/test.csv"],
        )
        self.assertFalse(self._dest("val.csv").exists())

    def test_same_size_source_tamper_refused(self):
        source = self.root / "data/processed/splits/train.csv"
        data = bytearray(source.read_bytes())
        data[0] ^= 0xFF
        source.write_bytes(bytes(data))
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("hash/size mismatch", out)
        self.assertFalse(self.work.exists())

    def test_existing_destination_directory_refused(self):
        dest_dir = self._dest("train.csv")
        dest_dir.mkdir(parents=True)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("already exists", out)
        self.assertTrue(dest_dir.is_dir())
        self.assertEqual(list(dest_dir.iterdir()), [])
        self.assertFalse(self._dest("val.csv").exists())
        self.assertFalse((self.work / prov.STAGING_NAME).exists())

    def test_missing_empty_and_directory_manifest_refused(self):
        manifest = self.root / prov.MANIFEST_NAME
        original = manifest.read_bytes()
        for case in ("missing", "empty", "directory"):
            with self.subTest(case=case):
                try:
                    if case == "missing":
                        manifest.unlink()
                    elif case == "empty":
                        manifest.write_bytes(b"")
                    else:
                        manifest.unlink()
                        manifest.mkdir()
                    code, out = self._run("--execute")
                    self.assertEqual(code, 2)
                    self.assertIn("REFUSED", out)
                    self.assertFalse(self.work.exists())
                finally:
                    if manifest.is_dir():
                        manifest.rmdir()
                    manifest.write_bytes(original)

    def test_fifo_source_refused_without_blocking(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable on this platform")
        source = self.root / "data/processed/splits/val.csv"
        source.unlink()
        os.mkfifo(source)
        code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("missing source", out)
        self.assertFalse(self.work.exists())

    def test_unknown_subdirectory_default_deny(self):
        unknown_dir = self.root / "data/processed/splits/mystery_dir"
        unknown_dir.mkdir()
        (unknown_dir / "secret.txt").write_bytes(
            UNKNOWN_SENTINEL.encode()
        )
        code, out = self._run("--execute")
        self.assertEqual(code, 0)
        self.assertIn("EXCLUDED-UNKNOWN", out)
        self.assertIn("mystery_dir", out)
        self.assertNotIn(UNKNOWN_SENTINEL, out)
        self.assertFalse(self._dest("mystery_dir").exists())
        for path in self.work.rglob("*"):
            if path.is_file():
                self.assertNotIn(
                    UNKNOWN_SENTINEL.encode(), path.read_bytes()
                )

    def test_work_ancestor_regular_file_refused(self):
        blocker = self.root / "blocker_file"
        blocker.write_bytes(b"blocker sentinel")
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root),
                 "--work-dir", str(blocker / "work"), "--execute"]
            )
        self.assertEqual(code, 2)
        self.assertIn("not a directory", out.getvalue())
        self.assertEqual(blocker.read_bytes(), b"blocker sentinel")

    def test_copy_file_no_clobber_and_no_follow(self):
        fixtures = self.root / "copy_fixtures"
        fixtures.mkdir()
        source = fixtures / "source.txt"
        source.write_bytes(b"copy-source")
        with self.subTest(case="existing_destination"):
            dest = fixtures / "existing.txt"
            dest.write_bytes(b"existing sentinel")
            with self.assertRaises(FileExistsError):
                prov._copy_file(source, dest)
            self.assertEqual(dest.read_bytes(), b"existing sentinel")
        with self.subTest(case="symlinked_destination"):
            target = fixtures / "target.txt"
            target.write_bytes(b"target sentinel")
            link = fixtures / "link.txt"
            os.symlink(target, link)
            with self.assertRaises(OSError):
                prov._copy_file(source, link)
            self.assertEqual(target.read_bytes(), b"target sentinel")
            self.assertTrue(link.is_symlink())
        with self.subTest(case="symlinked_source"):
            real = fixtures / "real.txt"
            real.write_bytes(b"real source")
            slink = fixtures / "source_link.txt"
            os.symlink(real, slink)
            dest = fixtures / "from_link.txt"
            with self.assertRaises(OSError):
                prov._copy_file(slink, dest)
            self.assertFalse(os.path.lexists(dest))
        with self.subTest(case="missing_source_creates_nothing"):
            dest = fixtures / "from_missing.txt"
            with self.assertRaises(OSError):
                prov._copy_file(fixtures / "missing.txt", dest)
            self.assertFalse(os.path.lexists(dest))

    def test_verify_only_symlinked_destination_file(self):
        code, _ = self._run("--execute")
        self.assertEqual(code, 0)
        sentinel = self.root / "elsewhere_verify.txt"
        sentinel.write_bytes(b"verify-target sentinel")
        val_dest = self._dest("val.csv")
        val_dest.unlink()
        os.symlink(sentinel, val_dest)
        code, out = self._run("--verify-only")
        self.assertEqual(code, 1)
        self.assertIn("symlink", out)
        self.assertEqual(sentinel.read_bytes(), b"verify-target sentinel")

    def test_verify_only_no_hash_through_symlinked_work_ancestor(self):
        real_base = self.root / "real_base2"
        real_work = real_base / "work"
        out = io.StringIO()
        with redirect_stdout(out):
            code = prov.main(
                ["--root", str(self.root), "--work-dir", str(real_work),
                 "--execute"]
            )
        self.assertEqual(code, 0)
        link_base = self.root / "link_base2"
        os.symlink(real_base, link_base)
        hashed = []
        real_sha = prov.sha256_file

        def recording(path):
            hashed.append(str(path))
            return real_sha(path)

        with patch.object(prov, "sha256_file", side_effect=recording):
            out = io.StringIO()
            with redirect_stdout(out):
                code = prov.main(
                    ["--root", str(self.root),
                     "--work-dir", str(link_base / "work"),
                     "--verify-only"]
                )
        self.assertEqual(code, 1)
        self.assertIn("symlink", out.getvalue())
        # Sources (under the canonical root) may be hashed; no
        # destination may be reached through the refused ancestor.
        self.assertTrue(hashed)
        self.assertFalse(
            any(p.startswith(str(link_base)) for p in hashed)
        )

    def test_copy_failure_message_cannot_forge_log_output(self):
        def failing_copy(src, dst):
            raise OSError("boom\nFAKE-EXECUTE-PASSED")

        with patch.object(prov, "_copy_file", side_effect=failing_copy):
            code, out = self._run("--execute")
        self.assertEqual(code, 2)
        self.assertIn("boom\\nFAKE-EXECUTE-PASSED", out)
        self.assertNotIn("\nFAKE-EXECUTE-PASSED", out)
        self.assertTrue((self.work / prov.STAGING_NAME).is_dir())
        self.assertFalse(self._dest("train.csv").exists())


if __name__ == "__main__":
    unittest.main()
