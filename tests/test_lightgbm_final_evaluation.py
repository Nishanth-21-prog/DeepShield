"""Synthetic-only tests for Phase F1 of the guarded LightGBM final evaluator.

Every test uses temporary synthetic files/metadata and injected expected
hashes/counts. The real test CSV and the real Experiment 1 checkpoint are
never accessed. Run from the repository root with:
    .venv/bin/python -m unittest tests.test_lightgbm_final_evaluation -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.evaluation.final_lightgbm_test_evaluation as final_eval
from src.models.lightgbm.dataset import load_split_arrays

# Synthetic contract used by most tests (small, fast, no real data).
N_FEATURES = 3
FEATURES = ["f0", "f1", "f2"]
CLASS_NAMES = ["BENIGN", "Bot", "DDoS"]
LABEL_MAPPING = {name: i for i, name in enumerate(CLASS_NAMES)}
N_TEST_ROWS = 11
BEST_ITERATION = 7


_counter = 0


def _unique(tmp: Path, stem: str, suffix: str) -> Path:
    global _counter
    _counter += 1
    return tmp / f"{stem}_{_counter}{suffix}"


def make_metadata(tmp: Path, *, verified=True, features=FEATURES,
                  label_mapping=LABEL_MAPPING, test_rows=N_TEST_ROWS) -> Path:
    path = _unique(tmp, "preprocessing_metadata", ".json")
    payload = {
        "verified": verified,
        "features": list(features),
        "label_mapping": dict(label_mapping),
        "inverse_label_mapping": {
            str(idx): name for name, idx in label_mapping.items()
        },
        "expected_rows": {"train": 100, "val": 50, "test": test_rows},
    }
    path.write_text(json.dumps(payload))
    return path


def make_config(tmp: Path, *, experiment="synthetic_exp",
                use_class_weights=False, num_class=3) -> Path:
    path = _unique(tmp, "training_config", ".json")
    path.write_text(json.dumps({
        "experiment_name": experiment,
        "use_class_weights": use_class_weights,
        "num_class": num_class,
    }))
    return path


def make_checkpoint(tmp: Path, content=b"synthetic checkpoint bytes") -> tuple[Path, str]:
    path = _unique(tmp, "best_model", ".txt")
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def make_validation_metrics(tmp: Path, *, experiment="synthetic_exp",
                            best_round=BEST_ITERATION) -> Path:
    path = _unique(tmp, "best_validation_metrics", ".json")
    path.write_text(json.dumps({
        "experiment": experiment,
        "best_round": best_round,
        "test_data_used": False,
    }))
    return path


def preflight_kwargs(tmp: Path, **overrides):
    checkpoint, sha = make_checkpoint(tmp)
    kwargs = dict(
        checkpoint_path=checkpoint,
        config_path=make_config(tmp),
        validation_metrics_path=make_validation_metrics(tmp),
        metadata_path=make_metadata(tmp),
        expected_checkpoint_sha256=sha,
        expected_experiment="synthetic_exp",
        expected_best_iteration=BEST_ITERATION,
        expected_feature_count=N_FEATURES,
        expected_class_count=len(CLASS_NAMES),
        expected_test_rows=N_TEST_ROWS,
    )
    kwargs.update(overrides)
    return kwargs


class PreflightIdentityTests(unittest.TestCase):
    def test_correct_checkpoint_identity_passes(self):
        with tempfile.TemporaryDirectory() as td:
            result = final_eval.run_preflight(**preflight_kwargs(Path(td)))
        self.assertEqual(result["experiment"], "synthetic_exp")
        self.assertEqual(result["best_iteration"], BEST_ITERATION)
        self.assertEqual(result["features"], FEATURES)
        self.assertEqual(result["class_names"], CLASS_NAMES)
        self.assertEqual(result["expected_test_rows"], N_TEST_ROWS)
        self.assertEqual(len(result["checkpoint_sha256"]), 64)

    def test_incorrect_checkpoint_hash_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs = preflight_kwargs(
                Path(td), expected_checkpoint_sha256="0" * 64
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)

    def test_missing_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            kwargs = preflight_kwargs(Path(td))
            kwargs["checkpoint_path"] = Path(td) / "does_not_exist.txt"
            with self.assertRaises(FileNotFoundError):
                final_eval.run_preflight(**kwargs)

    def test_incorrect_experiment_name_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs = preflight_kwargs(
                tmp, config_path=make_config(tmp, experiment="wrong_exp")
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)

    def test_incorrect_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Weighted config must be refused for the frozen unweighted model.
            kwargs = preflight_kwargs(
                tmp, config_path=make_config(tmp, use_class_weights=True)
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)
            # Wrong class count in config.
            kwargs = preflight_kwargs(
                tmp, config_path=make_config(tmp, num_class=99)
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)
            # Missing config file.
            kwargs = preflight_kwargs(Path(td))
            kwargs["config_path"] = Path(td) / "missing_config.json"
            with self.assertRaises(FileNotFoundError):
                final_eval.run_preflight(**kwargs)

    def test_wrong_best_iteration_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs = preflight_kwargs(
                tmp,
                validation_metrics_path=make_validation_metrics(
                    tmp, best_round=BEST_ITERATION + 1
                ),
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)


class MetadataContractTests(unittest.TestCase):
    def test_incorrect_feature_count_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs = preflight_kwargs(
                tmp, metadata_path=make_metadata(tmp, features=["f0", "f1"])
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)

    def test_incorrect_class_count_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs = preflight_kwargs(
                tmp,
                metadata_path=make_metadata(
                    tmp, label_mapping={"BENIGN": 0, "Bot": 1}
                ),
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)

    def test_incorrect_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Unverified metadata.
            kwargs = preflight_kwargs(
                tmp, metadata_path=make_metadata(tmp, verified=False)
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)
            # Wrong expected test row count in metadata.
            kwargs = preflight_kwargs(
                tmp, metadata_path=make_metadata(tmp, test_rows=N_TEST_ROWS + 1)
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)
            # Duplicate feature names.
            kwargs = preflight_kwargs(
                tmp,
                metadata_path=make_metadata(tmp, features=["f0", "f0", "f2"]),
            )
            with self.assertRaises(ValueError):
                final_eval.run_preflight(**kwargs)
            # Missing metadata file.
            kwargs = preflight_kwargs(Path(td))
            kwargs["metadata_path"] = Path(td) / "missing_metadata.json"
            with self.assertRaises(FileNotFoundError):
                final_eval.run_preflight(**kwargs)


class CliGateTests(unittest.TestCase):
    def test_cli_refuses_without_authorization_flag(self):
        # Without the flag: exit 2 and the integrated evaluation (which
        # would run preflight/checkpoint/test access) is never invoked.
        with patch.object(final_eval, "run_final_evaluation") as mock_run:
            self.assertEqual(final_eval.main([]), 2)
            mock_run.assert_not_called()

    def test_cli_with_flag_invokes_integrated_evaluation(self):
        # Phase F4: with the flag, main delegates to run_final_evaluation
        # (mocked here so no real paths are touched) and reports success.
        fake_payload = {
            "accuracy": 0.9, "macro_f1": 0.8, "log_loss": 0.1, "total_rows": 11,
        }
        with patch.object(
            final_eval, "run_final_evaluation", return_value=fake_payload
        ) as mock_run:
            self.assertEqual(
                final_eval.main(["--execute-final-test-evaluation"]), 0
            )
            mock_run.assert_called_once_with()


class StateMachineTests(unittest.TestCase):
    """Phase F2: persistent one-time state, atomicity, locking (tempdirs)."""

    def _create(self, tmp: Path, name="out"):
        out = tmp / name
        final_eval.create_started_state(
            out,
            experiment="synthetic_exp",
            checkpoint_sha256="a" * 64,
            config_sha256="b" * 64,
        )
        return out

    def _preflight_result(self):
        return {
            "experiment": "synthetic_exp",
            "checkpoint_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "evaluation_version": final_eval.EVALUATION_VERSION,
        }

    def test_initial_state_is_started_with_identity_metadata(self):
        from datetime import datetime

        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "STARTED")
            self.assertEqual(state["experiment"], "synthetic_exp")
            self.assertEqual(state["checkpoint_sha256"], "a" * 64)
            self.assertEqual(state["config_sha256"], "b" * 64)
            self.assertEqual(state["dataset_split"], "test")
            self.assertEqual(
                state["evaluation_version"], final_eval.EVALUATION_VERSION
            )
            started = datetime.fromisoformat(state["started_at"])
            self.assertIsNotNone(started.tzinfo)

    def test_atomic_state_file_contains_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            raw = (out / "evaluation_state.json").read_text(encoding="utf-8")
            parsed = json.loads(raw)  # must be valid JSON
            self.assertEqual(parsed["state"], "STARTED")
            leftovers = [p.name for p in out.iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

    def test_started_to_interrupted_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            before = final_eval.load_state(out)
            after = final_eval.transition_to_interrupted(out, error="boom")
            self.assertEqual(after["state"], "INTERRUPTED")
            self.assertEqual(after["started_at"], before["started_at"])
            self.assertIn("interrupted_at", after)
            self.assertEqual(after["failure_reason"], "boom")

    def test_started_to_completed_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            after = final_eval.transition_to_completed(out)
            self.assertEqual(after["state"], "COMPLETED")
            self.assertIn("completed_at", after)

    def test_invalid_transitions_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with self.assertRaises(ValueError):
                final_eval.transition_state(out, "STARTED")
            with self.assertRaises(ValueError):
                final_eval.transition_state(out, "BOGUS")
            final_eval.transition_to_interrupted(out, error="x")
            with self.assertRaises(ValueError):
                final_eval.transition_to_completed(out)
            with self.assertRaises(ValueError):
                final_eval.transition_to_interrupted(out, error="again")
            self.assertEqual(final_eval.load_state(out)["state"], "INTERRUPTED")

    def test_transition_without_state_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                final_eval.transition_to_completed(Path(td) / "missing")

    def test_existing_states_block_second_run(self):
        for target in ("STARTED", "INTERRUPTED", "COMPLETED"):
            with tempfile.TemporaryDirectory() as td:
                out = self._create(Path(td))
                if target == "INTERRUPTED":
                    final_eval.transition_to_interrupted(out, error="x")
                elif target == "COMPLETED":
                    final_eval.transition_to_completed(out)
                with self.assertRaises(FileExistsError, msg=target):
                    self._create(Path(td))
                with self.assertRaises(FileExistsError, msg=target):
                    final_eval.assert_no_existing_evaluation(out)

    def test_existing_empty_directory_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )

    def test_corrupt_existing_state_blocks_and_fails_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            (out / "evaluation_state.json").write_text("{not json")
            with self.assertRaises(ValueError):
                final_eval.load_state(out)
            with self.assertRaises(FileExistsError):
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )

    def test_simulated_crash_leaving_started_blocks_rerun(self):
        # Simulate an uncatchable crash: STARTED persisted, no cleanup.
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")
            with self.assertRaises(FileExistsError):
                self._create(Path(td))

    def test_guard_persists_interrupted_on_caught_exception(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with self.assertRaises(RuntimeError):
                with final_eval.evaluation_state_guard(
                    out, self._preflight_result()
                ):
                    raise RuntimeError("synthetic failure")
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "INTERRUPTED")
            self.assertIn("synthetic failure", state["failure_reason"])

    def test_guard_normal_exit_does_not_auto_complete(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with final_eval.evaluation_state_guard(out, self._preflight_result()):
                pass
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_failure_to_persist_interruption_never_completed(self):
        real_atomic = final_eval.atomic_write_json

        def flaky_atomic(path, payload):
            if payload.get("state") == "INTERRUPTED":
                raise OSError("simulated persistence failure")
            return real_atomic(path, payload)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(final_eval, "atomic_write_json", flaky_atomic):
                with self.assertRaises(RuntimeError):
                    with final_eval.evaluation_state_guard(
                        out, self._preflight_result()
                    ):
                        raise RuntimeError("synthetic failure")
            # Durable STARTED remains; crucially never COMPLETED.
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_concurrent_claims_exactly_one_succeeds(self):
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"

            def claim():
                try:
                    final_eval.create_started_state(
                        out, experiment="synthetic_exp",
                        checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                    )
                    return "ok"
                except FileExistsError:
                    return "blocked"

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: claim(), range(8)))
            self.assertEqual(results.count("ok"), 1)
            self.assertEqual(results.count("blocked"), 7)
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_no_test_loader_exists_in_f2(self):
        for name in ("load_test_csv", "load_test_data", "stream_test_evaluation",
                     "load_testing_data", "evaluate_test_set"):
            self.assertFalse(hasattr(final_eval, name), msg=name)


def _mp_claim_worker(output_dir_str, barrier, queue):
    """Multiprocessing worker: race to claim the evaluation directory."""
    import src.evaluation.final_lightgbm_test_evaluation as fe

    barrier.wait(timeout=30)
    try:
        fe.create_started_state(
            Path(output_dir_str),
            experiment="synthetic_exp",
            checkpoint_sha256="a" * 64,
            config_sha256="b" * 64,
        )
        queue.put("ok")
    except FileExistsError:
        queue.put("blocked")
    except Exception as exc:  # noqa: BLE001
        queue.put(f"error:{type(exc).__name__}:{exc}")


def _mp_transition_worker(output_dir_str, target, queue):
    """Multiprocessing worker: attempt a transition on an existing state."""
    import src.evaluation.final_lightgbm_test_evaluation as fe

    try:
        fe.transition_state(Path(output_dir_str), target)
        queue.put("ok")
    except Exception as exc:  # noqa: BLE001
        queue.put(f"{type(exc).__name__}:{exc}")


class InitialCreationFailureTests(unittest.TestCase):
    """F2.1: every failure after the directory claim must leave it blocked."""

    def _assert_blocked_no_valid_state(self, out: Path):
        self.assertTrue(out.is_dir())
        # No valid STARTED may be present (state file absent or unreadable).
        self.assertIsNone(final_eval.load_state(out))
        with self.assertRaises(FileExistsError):
            final_eval.create_started_state(
                out, experiment="synthetic_exp",
                checkpoint_sha256="a" * 64, config_sha256="b" * 64,
            )

    def _attempt_create(self, out: Path):
        final_eval.create_started_state(
            out, experiment="synthetic_exp",
            checkpoint_sha256="a" * 64, config_sha256="b" * 64,
        )

    def test_state_construction_failure_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval, "build_started_state",
                side_effect=RuntimeError("synthetic construction failure"),
            ):
                with self.assertRaises(RuntimeError):
                    self._attempt_create(out)
            self._assert_blocked_no_valid_state(out)

    def test_tempfile_creation_failure_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval.tempfile, "mkstemp",
                side_effect=OSError("synthetic mkstemp failure"),
            ):
                with self.assertRaises(OSError):
                    self._attempt_create(out)
            self._assert_blocked_no_valid_state(out)

    def test_serialization_failure_blocks_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval.json, "dump",
                side_effect=TypeError("synthetic serialization failure"),
            ):
                with self.assertRaises(TypeError):
                    self._attempt_create(out)
            self._assert_blocked_no_valid_state(out)
            self.assertEqual(list(out.glob(".*.tmp*")), [])

    def test_fsync_failure_blocks_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval.os, "fsync",
                side_effect=OSError("synthetic fsync failure"),
            ):
                with self.assertRaises(OSError):
                    self._attempt_create(out)
            self._assert_blocked_no_valid_state(out)
            self.assertEqual(list(out.glob(".*.tmp*")), [])

    def test_replace_failure_blocks_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval.os, "replace",
                side_effect=OSError("synthetic replace failure"),
            ):
                with self.assertRaises(OSError):
                    self._attempt_create(out)
            self._assert_blocked_no_valid_state(out)
            self.assertEqual(list(out.glob(".*.tmp*")), [])


class HardeningConcurrencyTests(unittest.TestCase):
    """F2.1: unique temp files, flock transitions, cross-process claims."""

    def test_concurrent_atomic_writes_never_corrupt(self):
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "evaluation_state.json"

            def write(i):
                final_eval.atomic_write_json(
                    target,
                    {"state": "STARTED", "writer": i, "blob": "x" * 5000},
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(write, range(40)))
            parsed = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(parsed["blob"], "x" * 5000)
            self.assertIn(parsed["writer"], range(40))
            self.assertEqual(list(Path(td).glob(".*.tmp*")), [])

    def test_concurrent_transitions_exactly_one_succeeds(self):
        import threading

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            final_eval.create_started_state(
                out, experiment="synthetic_exp",
                checkpoint_sha256="a" * 64, config_sha256="b" * 64,
            )
            barrier = threading.Barrier(2)
            results = {}

            def attempt(name, fn):
                barrier.wait(timeout=30)
                try:
                    fn()
                    results[name] = "ok"
                except ValueError as exc:
                    results[name] = f"rejected:{exc}"

            threads = [
                threading.Thread(
                    target=attempt,
                    args=("completed", lambda: final_eval.transition_to_completed(out)),
                ),
                threading.Thread(
                    target=attempt,
                    args=("interrupted",
                          lambda: final_eval.transition_to_interrupted(out, error="race")),
                ),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            outcomes = sorted(
                "ok" if v == "ok" else "rejected" for v in results.values()
            )
            self.assertEqual(outcomes, ["ok", "rejected"])
            state = final_eval.load_state(out)  # still valid JSON/state
            self.assertIn(state["state"], ("INTERRUPTED", "COMPLETED"))
            # Lock file persists (never unlinked).
            self.assertTrue((out / ".evaluation_state.lock").is_file())

    def test_multiprocessing_claim_exactly_one_succeeds(self):
        import multiprocessing as mp

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            ctx = mp.get_context("fork")
            barrier = ctx.Barrier(4)
            queue = ctx.Queue()
            procs = [
                ctx.Process(
                    target=_mp_claim_worker,
                    args=(str(out), barrier, queue),
                )
                for _ in range(4)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            results = [queue.get(timeout=10) for _ in range(4)]
            self.assertEqual(results.count("ok"), 1, results)
            self.assertEqual(results.count("blocked"), 3, results)
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_second_process_cannot_transition_after_completion(self):
        import multiprocessing as mp

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            final_eval.create_started_state(
                out, experiment="synthetic_exp",
                checkpoint_sha256="a" * 64, config_sha256="b" * 64,
            )
            final_eval.transition_to_completed(out)
            ctx = mp.get_context("fork")
            queue = ctx.Queue()
            proc = ctx.Process(
                target=_mp_transition_worker,
                args=(str(out), "INTERRUPTED", queue),
            )
            proc.start()
            proc.join(timeout=60)
            result = queue.get(timeout=10)
            self.assertTrue(result.startswith("ValueError:"), result)
            self.assertEqual(final_eval.load_state(out)["state"], "COMPLETED")

    def test_guard_keyboard_interrupt_persists_interrupted(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            preflight = {
                "experiment": "synthetic_exp",
                "checkpoint_sha256": "a" * 64,
                "config_sha256": "b" * 64,
                "evaluation_version": final_eval.EVALUATION_VERSION,
            }
            with self.assertRaises(KeyboardInterrupt):
                with final_eval.evaluation_state_guard(out, preflight):
                    raise KeyboardInterrupt("synthetic ctrl-c")
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "INTERRUPTED")
            self.assertIn("KeyboardInterrupt", state["failure_reason"])

    def test_guard_system_exit_preserved_and_persists_interrupted(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            preflight = {
                "experiment": "synthetic_exp",
                "checkpoint_sha256": "a" * 64,
                "config_sha256": "b" * 64,
                "evaluation_version": final_eval.EVALUATION_VERSION,
            }
            with self.assertRaises(SystemExit) as cm:
                with final_eval.evaluation_state_guard(out, preflight):
                    raise SystemExit(7)
            self.assertEqual(cm.exception.code, 7)  # original preserved
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "INTERRUPTED")
            self.assertIn("SystemExit", state["failure_reason"])


class DirectoryFsyncTests(unittest.TestCase):
    """F2.2: errno-classified directory fsync + recorded durability status."""

    def test_successful_directory_fsync_returns_true(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(final_eval._fsync_directory(Path(td)))

    def test_unsupported_fsync_errors_return_false(self):
        import errno as errno_mod

        for err in (errno_mod.EINVAL, errno_mod.ENOSYS,
                    errno_mod.EOPNOTSUPP, errno_mod.EPERM):
            with tempfile.TemporaryDirectory() as td:
                with patch.object(
                    final_eval.os, "fsync",
                    side_effect=OSError(err, "unsupported"),
                ):
                    self.assertFalse(
                        final_eval._fsync_directory(Path(td)), msg=str(err)
                    )

    def test_genuine_io_errors_propagate_from_fsync(self):
        import errno as errno_mod

        for err in (errno_mod.EIO, errno_mod.ENOSPC):
            with tempfile.TemporaryDirectory() as td:
                with patch.object(
                    final_eval.os, "fsync",
                    side_effect=OSError(err, "genuine failure"),
                ):
                    with self.assertRaises(OSError, msg=str(err)):
                        final_eval._fsync_directory(Path(td))

    def test_genuine_io_error_from_open_propagates(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            with patch.object(
                final_eval.os, "open",
                side_effect=OSError(errno_mod.EIO, "open failure"),
            ):
                with self.assertRaises(OSError):
                    final_eval._fsync_directory(Path(td))

    def test_descriptor_closed_on_success_and_failure(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            # Success path.
            with patch.object(final_eval.os, "open", return_value=999) as mock_open, \
                 patch.object(final_eval.os, "fsync") as mock_fsync, \
                 patch.object(final_eval.os, "close") as mock_close:
                self.assertTrue(final_eval._fsync_directory(Path(td)))
                mock_open.assert_called_once()
                mock_close.assert_called_once_with(999)
            # Unsupported-error path.
            with patch.object(final_eval.os, "open", return_value=998), \
                 patch.object(
                     final_eval.os, "fsync",
                     side_effect=OSError(errno_mod.EINVAL, "unsupported"),
                 ), \
                 patch.object(final_eval.os, "close") as mock_close:
                self.assertFalse(final_eval._fsync_directory(Path(td)))
                mock_close.assert_called_once_with(998)
            # Genuine-error path.
            with patch.object(final_eval.os, "open", return_value=997), \
                 patch.object(
                     final_eval.os, "fsync",
                     side_effect=OSError(errno_mod.EIO, "io error"),
                 ), \
                 patch.object(final_eval.os, "close") as mock_close:
                with self.assertRaises(OSError):
                    final_eval._fsync_directory(Path(td))
                mock_close.assert_called_once_with(997)

    def test_unsupported_fsync_reflected_as_unconfirmed_in_state(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(final_eval, "_fsync_directory", return_value=False):
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "STARTED")
            self.assertIs(state["directory_fsync_confirmed"], False)

    def test_successful_fsync_reflected_as_confirmed_in_state(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(final_eval, "_fsync_directory", return_value=True):
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )
            state = final_eval.load_state(out)
            self.assertIs(state["directory_fsync_confirmed"], True)

    def test_genuine_fsync_failure_never_produces_completed(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            final_eval.create_started_state(
                out, experiment="synthetic_exp",
                checkpoint_sha256="a" * 64, config_sha256="b" * 64,
            )
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=OSError(errno_mod.EIO, "genuine failure"),
            ):
                with self.assertRaises(OSError):
                    final_eval.transition_to_completed(out)
            # Previous valid state remains intact: still STARTED, not COMPLETED.
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_genuine_fsync_failure_on_create_blocks_directory(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=OSError(errno_mod.EIO, "genuine failure"),
            ):
                with self.assertRaises(OSError):
                    final_eval.create_started_state(
                        out, experiment="synthetic_exp",
                        checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                    )
            self.assertTrue(out.is_dir())
            self.assertIsNone(final_eval.load_state(out))
            with self.assertRaises(FileExistsError):
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )


class PreReplaceSemanticsTests(unittest.TestCase):
    """F2.3/F2.5: field describes _persist_state's pre-serialization fsync.

    ``directory_fsync_confirmed`` means: whether the parent-directory
    fsync performed by ``_persist_state`` before serializing this state
    succeeded. ``_fsync_directory`` call order per transition:
    #1 _persist_state pre-serialization probe (recorded in the field),
    #2 atomic_write pre-replacement gate probe (not recorded),
    #3 atomic_write post-replacement best-effort probe (in-memory only).
    """

    def _create(self, tmp: Path):
        out = tmp / "out"
        final_eval.create_started_state(
            out, experiment="synthetic_exp",
            checkpoint_sha256="a" * 64, config_sha256="b" * 64,
        )
        return out

    def test_pre_success_post_unsupported_persists_true(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[True, True, False],
            ):
                result = final_eval.transition_to_completed(out)
            self.assertTrue(result["directory_fsync_confirmed"])
            persisted = final_eval.load_state(out)
            self.assertEqual(persisted["state"], "COMPLETED")
            self.assertIs(persisted["directory_fsync_confirmed"], True)

    def test_pre_unsupported_post_success_persists_false(self):
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[False, False, True],
            ):
                result = final_eval.transition_to_completed(out)
            self.assertEqual(result["state"], "COMPLETED")
            persisted = final_eval.load_state(out)
            self.assertIs(persisted["directory_fsync_confirmed"], False)

    def test_genuine_pre_replace_eio_aborts_and_preserves_state(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=OSError(errno_mod.EIO, "genuine pre-replace failure"),
            ):
                with self.assertRaises(OSError):
                    final_eval.transition_to_completed(out)
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")

    def test_post_replace_genuine_failure_keeps_valid_completed_state(self):
        import errno as errno_mod

        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            # pre probes succeed; post-replace probe raises genuine EIO,
            # which atomic_write_json reports as unconfirmed (False) in
            # memory only -- the persisted COMPLETED state stays valid.
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[True, True, OSError(errno_mod.EIO, "post failure")],
            ):
                result = final_eval.transition_to_completed(out)
            self.assertEqual(result["state"], "COMPLETED")
            persisted = final_eval.load_state(out)  # valid JSON, valid state
            self.assertEqual(persisted["state"], "COMPLETED")
            self.assertIs(persisted["directory_fsync_confirmed"], True)

    def test_exactly_one_replacement_per_persistence_no_rewrite(self):
        real_replace = final_eval.os.replace
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            with patch.object(
                final_eval.os, "replace", side_effect=real_replace
            ) as mock_replace:
                final_eval.create_started_state(
                    out, experiment="synthetic_exp",
                    checkpoint_sha256="a" * 64, config_sha256="b" * 64,
                )
                # Creation performs exactly one atomic replacement even
                # though the initial field value (False) differs from the
                # confirmed pre-serialization result (True): no rewrite.
                self.assertEqual(mock_replace.call_count, 1)
                self.assertIs(
                    final_eval.load_state(out)["directory_fsync_confirmed"], True
                )
            with patch.object(
                final_eval.os, "replace", side_effect=real_replace
            ) as mock_replace:
                final_eval.transition_to_completed(out)
                self.assertEqual(mock_replace.call_count, 1)

    def test_case_a_pre_serialization_true_gate2_unsupported_field_true(self):
        # #1 succeeds, #2 (pre-replacement gate) unsupported, #3 succeeds.
        # Field describes #1 only -> True; transition succeeds.
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[True, False, True],
            ):
                result = final_eval.transition_to_completed(out)
            self.assertEqual(result["state"], "COMPLETED")
            self.assertIs(
                final_eval.load_state(out)["directory_fsync_confirmed"], True
            )

    def test_case_b_pre_serialization_unsupported_gate2_true_field_false(self):
        # #1 unsupported, #2 succeeds, #3 succeeds. Field describes #1 -> False.
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[False, True, True],
            ):
                result = final_eval.transition_to_completed(out)
            self.assertEqual(result["state"], "COMPLETED")
            self.assertIs(
                final_eval.load_state(out)["directory_fsync_confirmed"], False
            )

    def test_case_c_gate2_genuine_eio_aborts_no_replace_state_intact(self):
        import errno as errno_mod

        real_replace = final_eval.os.replace
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=[
                    True,
                    OSError(errno_mod.EIO, "genuine gate failure"),
                ],
            ), patch.object(
                final_eval.os, "replace", side_effect=real_replace
            ) as mock_replace:
                with self.assertRaises(OSError):
                    final_eval.transition_to_completed(out)
                mock_replace.assert_not_called()
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")
            self.assertEqual(list(out.glob(".*.tmp*")), [])

    def test_case_d_probe1_genuine_eio_aborts_before_serialization(self):
        import errno as errno_mod

        real_replace = final_eval.os.replace
        real_dump = final_eval.json.dump
        with tempfile.TemporaryDirectory() as td:
            out = self._create(Path(td))
            with patch.object(
                final_eval, "_fsync_directory",
                side_effect=OSError(errno_mod.EIO, "genuine probe failure"),
            ), patch.object(
                final_eval.json, "dump", side_effect=real_dump
            ) as mock_dump, patch.object(
                final_eval.os, "replace", side_effect=real_replace
            ) as mock_replace:
                with self.assertRaises(OSError):
                    final_eval.transition_to_completed(out)
                mock_dump.assert_not_called()
                mock_replace.assert_not_called()
            self.assertEqual(final_eval.load_state(out)["state"], "STARTED")
            self.assertEqual(list(out.glob(".*.tmp*")), [])


class _FakeBooster:
    """Deterministic booster: intended class = round(X[:,0]); p=0.8 on it."""

    def __init__(self, num_classes=15, mode="onehot08"):
        self.num_classes = num_classes
        self.mode = mode
        self.calls = []  # (rows, num_iteration)

    def predict(self, X, num_iteration=None):
        import numpy as np

        self.calls.append((len(X), num_iteration))
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, self.num_classes - 1)
        if self.mode == "bad_shape":
            return np.zeros((len(X), self.num_classes - 1))
        proba = np.full(
            (len(X), self.num_classes), 0.2 / (self.num_classes - 1), dtype=float
        )
        proba[np.arange(len(X)), intended] = 0.8
        if self.mode == "negative":
            proba[0, 0] = -0.1
        elif self.mode == "nan":
            proba[0, 0] = np.nan
        elif self.mode == "inf":
            proba[0, 0] = np.inf
        elif self.mode == "bad_sum":
            proba = proba * 2.0
        return proba


class _PlainFakeBooster:
    """Booster whose predict() does not accept num_iteration."""

    def predict(self, X):
        import numpy as np

        proba = np.full((len(X), 15), 0.2 / 14, dtype=float)
        intended = np.clip(np.rint(X[:, 0]).astype(int), 0, 14)
        proba[np.arange(len(X)), intended] = 0.8
        return proba


class StreamingEngineTests(unittest.TestCase):
    """Phase F3: streaming reader + injected-booster engine (tempdirs only)."""

    FEATURES3 = ["f0", "f1", "f2"]
    MAPPING15 = {f"class_{i}": i for i in range(15)}

    def _write_pairs_csv(self, tmp: Path, pairs, name="data.csv"):
        path = tmp / name
        lines = [",".join([*self.FEATURES3, "Label"])]
        for true_cls, pred_cls in pairs:
            lines.append(f"{pred_cls},0,0,class_{true_cls}")
        path.write_text("\n".join(lines) + "\n")
        return path

    def _write_raw(self, tmp: Path, header, rows, name="raw.csv"):
        path = tmp / name
        lines = [",".join(header)]
        lines.extend(",".join(str(v) for v in row) for row in rows)
        path.write_text("\n".join(lines) + "\n")
        return path

    def test_multiple_chunks_partial_and_known_metrics(self):
        import numpy as np
        from sklearn.metrics import precision_recall_fscore_support

        pairs = [(0, 0), (0, 1), (1, 1), (2, 2), (2, 0), (14, 14), (3, 4)]
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), pairs)
            booster = _FakeBooster()
            result = final_eval.run_streaming_evaluation(
                booster, self.FEATURES3, self.MAPPING15, path,
                expected_rows=len(pairs), chunk_size=2, best_iteration=7,
            )
        self.assertEqual([c[0] for c in booster.calls], [2, 2, 2, 1])
        self.assertTrue(all(c[1] == 7 for c in booster.calls))
        self.assertEqual(result["total_rows"], len(pairs))
        self.assertEqual(result["best_iteration"], 7)
        self.assertEqual(result["chunk_size"], 2)
        y_true = np.array([p[0] for p in pairs])
        y_pred = np.array([p[1] for p in pairs])
        labels = np.arange(15)
        _, _, f1s, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        mp, mr, mf1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        _, _, wf1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        self.assertAlmostEqual(result["macro_f1"], float(mf1), places=12)
        self.assertAlmostEqual(result["macro_precision"], float(mp), places=12)
        self.assertAlmostEqual(result["weighted_f1"], float(wf1), places=12)
        expected_cm = np.bincount(
            y_true * 15 + y_pred, minlength=225
        ).reshape(15, 15)
        self.assertEqual(result["confusion_matrix"], expected_cm.tolist())
        p_true = np.where(y_true == y_pred, 0.8, 0.2 / 14)
        self.assertAlmostEqual(
            result["log_loss"], float(-np.log(p_true).mean()), places=12
        )
        self.assertAlmostEqual(
            result["accuracy"], float((y_true == y_pred).mean()), places=12
        )
        json.dumps(result)  # must be JSON-serializable

    def test_plain_booster_without_num_iteration_kwarg(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), [(0, 0), (1, 1)])
            result = final_eval.run_streaming_evaluation(
                _PlainFakeBooster(), self.FEATURES3, self.MAPPING15, path,
                expected_rows=2, chunk_size=10, best_iteration=200,
            )
        self.assertEqual(result["total_rows"], 2)
        self.assertEqual(result["accuracy"], 1.0)

    def test_fixed_15_class_dimensions_when_classes_absent(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), [(0, 0), (1, 1)])
            result = final_eval.run_streaming_evaluation(
                _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                expected_rows=2, chunk_size=10,
            )
        self.assertEqual(len(result["confusion_matrix"]), 15)
        self.assertTrue(all(len(r) == 15 for r in result["confusion_matrix"]))
        self.assertEqual(len(result["confusion_matrix_normalized"]), 15)
        self.assertEqual(len(result["per_class_metrics"]), 15)
        self.assertEqual(result["per_class_metrics"][14]["support"], 0)

    def test_robust_macro_excludes_support_below_10(self):
        pairs = [(0, 0)] * 12 + [(1, 1)] * 9 + [(2, 2)] * 5 + [(2, 0)] * 5
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), pairs)
            result = final_eval.run_streaming_evaluation(
                _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                expected_rows=len(pairs), chunk_size=7,
            )
        # Class 0: P=12/17, R=1 -> F1=24/29. Class 2: P=1, R=5/10 -> F1=2/3.
        expected_robust = (24 / 29 + 2 / 3) / 2  # class 1 (support 9) excluded
        self.assertAlmostEqual(
            result["robust_macro_f1_support_ge_10"], expected_robust, places=12
        )
        self.assertLess(result["macro_f1"], result["robust_macro_f1_support_ge_10"])

    def test_invalid_prediction_shape_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), [(0, 0)])
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(mode="bad_shape"), self.FEATURES3,
                    self.MAPPING15, path, expected_rows=1,
                )

    def test_invalid_probability_values_rejected(self):
        for mode in ("negative", "nan", "inf", "bad_sum"):
            with tempfile.TemporaryDirectory() as td:
                path = self._write_pairs_csv(Path(td), [(0, 0), (1, 1)])
                with self.assertRaises(ValueError, msg=mode):
                    final_eval.run_streaming_evaluation(
                        _FakeBooster(mode=mode), self.FEATURES3,
                        self.MAPPING15, path, expected_rows=2,
                    )

    def test_invalid_labels_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_raw(
                Path(td), [*self.FEATURES3, "Label"], [[0, 0, 0, "UNKNOWN"]]
            )
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                    expected_rows=1,
                )

    def test_missing_label_column_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_raw(Path(td), self.FEATURES3, [[0, 0, 0]])
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                    expected_rows=1,
                )

    def test_missing_extra_reordered_features_rejected(self):
        cases = [
            ([*"f0 f1".split(), "Label"], [[0, 0, "class_0"]]),
            ([*self.FEATURES3, "f3", "Label"], [[0, 0, 0, 0, "class_0"]]),
            (["f1", "f0", "f2", "Label"], [[0, 0, 0, "class_0"]]),
        ]
        for i, (header, rows) in enumerate(cases):
            with tempfile.TemporaryDirectory() as td:
                path = self._write_raw(Path(td), header, rows, name=f"c{i}.csv")
                with self.assertRaises(ValueError, msg=str(header)):
                    final_eval.run_streaming_evaluation(
                        _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                        expected_rows=1,
                    )

    def test_non_numeric_features_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_raw(
                Path(td), [*self.FEATURES3, "Label"],
                [["abc", 0, 0, "class_0"]],
            )
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                    expected_rows=1,
                )

    def test_nan_and_inf_features_rejected(self):
        for bad in ("nan", "inf", "-inf"):
            with tempfile.TemporaryDirectory() as td:
                path = self._write_raw(
                    Path(td), [*self.FEATURES3, "Label"],
                    [[bad, 0, 0, "class_0"]],
                )
                with self.assertRaises(ValueError, msg=bad):
                    final_eval.run_streaming_evaluation(
                        _FakeBooster(), self.FEATURES3, self.MAPPING15, path,
                        expected_rows=1,
                    )

    def test_empty_and_unexpected_row_counts_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            empty = self._write_raw(tmp, [*self.FEATURES3, "Label"], [], "empty.csv")
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, empty,
                    expected_rows=3,
                )
            fewer = self._write_pairs_csv(tmp, [(0, 0)], "fewer.csv")
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, fewer,
                    expected_rows=5,
                )
            more = self._write_pairs_csv(tmp, [(0, 0)] * 3, "more.csv")
            with self.assertRaises(ValueError):
                final_eval.run_streaming_evaluation(
                    _FakeBooster(), self.FEATURES3, self.MAPPING15, more,
                    expected_rows=1, chunk_size=2,
                )

    def test_reader_is_streaming_and_bounded(self):
        import inspect

        self.assertTrue(inspect.isgeneratorfunction(final_eval.iter_evaluation_chunks))
        with tempfile.TemporaryDirectory() as td:
            path = self._write_pairs_csv(Path(td), [(0, 0)] * 7)
            sizes = [
                len(X) for X, _ in final_eval.iter_evaluation_chunks(
                    path, self.FEATURES3, self.MAPPING15, chunk_size=3
                )
            ]
            self.assertEqual(sizes, [3, 3, 1])
            booster = _FakeBooster()
            final_eval.run_streaming_evaluation(
                booster, self.FEATURES3, self.MAPPING15, path,
                expected_rows=7, chunk_size=3,
            )
            self.assertLessEqual(max(c[0] for c in booster.calls), 3)


class _IntegrationFakeBooster(_FakeBooster):
    """Fake booster exposing LightGBM identity introspection for F4 tests."""

    def __init__(self, num_classes=5, trees=10, n_features=3, **kwargs):
        super().__init__(num_classes=num_classes, **kwargs)
        self._trees = trees
        self._n_features = n_features

    def num_trees(self):
        return self._trees

    def num_feature(self):
        return self._n_features

    def num_class(self):
        return self.num_classes


class FinalIntegrationTests(unittest.TestCase):
    """Phase F4: end-to-end integration on temporary synthetic data only."""

    NAMES5 = ["BENIGN", "Bot", "DDoS",
              "Web Attack - Brute Force", "Web Attack - XSS"]
    MAP5 = {name: i for i, name in enumerate(NAMES5)}
    PAIRS = [(0, 0), (0, 1), (1, 1), (2, 2), (3, 4), (4, 3), (4, 4)]

    def _setup(self, tmp: Path, *, pairs=None, booster=None,
               config_experiment="synthetic_exp", best_round=7):
        pairs = self.PAIRS if pairs is None else pairs
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = ckpt_dir / "best_model.txt"
        checkpoint.write_bytes(b"synthetic checkpoint bytes")
        sha = hashlib.sha256(b"synthetic checkpoint bytes").hexdigest()
        config = tmp / "training_config.json"
        config.write_text(json.dumps({
            "experiment_name": config_experiment,
            "use_class_weights": False,
            "num_class": 5,
        }))
        val_metrics = tmp / "best_validation_metrics.json"
        val_metrics.write_text(json.dumps({
            "experiment": "synthetic_exp",
            "best_round": best_round,
            "test_data_used": False,
        }))
        metadata = tmp / "preprocessing_metadata.json"
        metadata.write_text(json.dumps({
            "verified": True,
            "features": ["f0", "f1", "f2"],
            "label_mapping": dict(self.MAP5),
            "inverse_label_mapping": {
                str(v): k for k, v in self.MAP5.items()
            },
            "expected_rows": {"train": 10, "val": 10, "test": len(pairs)},
        }))
        csv_path = tmp / "test_synthetic.csv"
        lines = ["f0,f1,f2,Label"]
        for true_cls, pred_cls in pairs:
            lines.append(f"{pred_cls},0,0,{self.NAMES5[true_cls]}")
        csv_path.write_text("\n".join(lines) + "\n")
        if booster is None:
            booster = _IntegrationFakeBooster(num_classes=5)
        loader_calls = []

        def loader(path):
            loader_calls.append(Path(path))
            return booster

        kwargs = dict(
            checkpoint_path=checkpoint,
            config_path=config,
            validation_metrics_path=val_metrics,
            metadata_path=metadata,
            test_csv_path=csv_path,
            output_dir=tmp / "out",
            expected_checkpoint_sha256=sha,
            expected_experiment="synthetic_exp",
            expected_best_iteration=7,
            expected_tree_count=10,
            expected_feature_count=3,
            expected_class_count=5,
            expected_test_rows=len(pairs),
            chunk_size=3,
            booster_loader=loader,
        )
        return kwargs, loader_calls, booster

    def test_synthetic_end_to_end_success(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(tmp)
            result = final_eval.run_final_evaluation(**kwargs)
            out = tmp / "out"
            state = final_eval.load_state(out)
            self.assertEqual(state["state"], "COMPLETED")
            self.assertEqual(result["total_rows"], len(self.PAIRS))
            for name in final_eval.FINAL_REPORT_FILENAMES:
                self.assertTrue((out / name).is_file(), msg=name)
            metrics = json.loads((out / "final_metrics.json").read_text())
            self.assertIs(metrics["test_data_used"], True)
            self.assertEqual(metrics["dataset_split"], "test")
            self.assertEqual(metrics["total_rows_evaluated"], len(self.PAIRS))
            self.assertEqual(metrics["best_iteration"], 7)
            self.assertEqual(metrics["tree_count"], 10)
            self.assertEqual(
                [p["class_name"] for p in metrics["per_class_metrics"]],
                self.NAMES5,
            )
            summary = json.loads(
                (out / "evaluation_summary.json").read_text()
            )
            self.assertIs(summary["held_out_test_split"], True)
            # Loader received only the synthetic temp checkpoint.
            self.assertEqual(loader_calls, [tmp / "ckpt" / "best_model.txt"])

    def test_wrong_sha_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(tmp)
            kwargs["expected_checkpoint_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(loader_calls, [])
            self.assertFalse((tmp / "out").exists())

    def test_wrong_tree_count_rejected_after_started(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            booster = _IntegrationFakeBooster(num_classes=5, trees=999)
            kwargs, _, _ = self._setup(tmp, booster=booster)
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")

    def test_wrong_feature_and_class_counts_rejected(self):
        for booster in (
            _IntegrationFakeBooster(num_classes=5, n_features=99),
            _IntegrationFakeBooster(num_classes=99, n_features=3),
        ):
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                kwargs, _, _ = self._setup(tmp, booster=booster)
                with self.assertRaises(ValueError):
                    final_eval.run_final_evaluation(**kwargs)
                self.assertEqual(
                    final_eval.load_state(tmp / "out")["state"], "INTERRUPTED"
                )

    def test_wrong_config_and_best_iteration_rejected_in_preflight(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(
                tmp, config_experiment="wrong_exp"
            )
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(loader_calls, [])
            self.assertFalse((tmp / "out").exists())
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(tmp, best_round=999)
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(loader_calls, [])
            self.assertFalse((tmp / "out").exists())

    def test_final_model_candidate_rejected_by_loader(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(tmp)
            kwargs["checkpoint_path"] = tmp / "ckpt" / "final_model.txt"
            kwargs["checkpoint_path"].write_bytes(b"synthetic checkpoint bytes")
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(loader_calls, [])

    def test_row_count_mismatch_results_interrupted_no_reports(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            kwargs["expected_test_rows"] = len(self.PAIRS) + 5
            # Metadata expected_rows must agree with the injected expectation.
            meta = json.loads(kwargs["metadata_path"].read_text())
            meta["expected_rows"]["test"] = len(self.PAIRS) + 5
            kwargs["metadata_path"].write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")
            self.assertFalse((tmp / "out" / "final_metrics.json").exists())

    def test_invalid_metrics_structure_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            with patch.object(
                final_eval, "run_streaming_evaluation",
                return_value={"bogus": 1},
            ):
                with self.assertRaises(ValueError):
                    final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")

    def test_report_serialization_failure_interrupted(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            real_dumps = final_eval.json.dumps

            def flaky_dumps(obj, **kw):
                if isinstance(obj, dict) and "accuracy" in obj:
                    raise TypeError("synthetic serialization failure")
                return real_dumps(obj, **kw)

            with patch.object(final_eval.json, "dumps", flaky_dumps):
                with self.assertRaises(TypeError):
                    final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")
            self.assertFalse((tmp / "out" / "final_metrics.json").exists())

    def test_report_atomic_write_failure_interrupted(self):
        real_replace = final_eval.os.replace

        def flaky_replace(src, dst):
            if str(dst).endswith("final_metrics.json"):
                raise OSError("synthetic report replace failure")
            return real_replace(src, dst)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            with patch.object(final_eval.os, "replace", flaky_replace):
                with self.assertRaises(OSError):
                    final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")
            self.assertFalse((tmp / "out" / "final_metrics.json").exists())

    def test_report_verification_failure_never_completed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            with patch.object(
                final_eval, "verify_reports",
                side_effect=RuntimeError("synthetic verification failure"),
            ):
                with self.assertRaises(RuntimeError):
                    final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "INTERRUPTED")

    def test_missing_report_fails_verification(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            result = final_eval.run_final_evaluation(**kwargs)
            (tmp / "out" / "confusion_matrix.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                final_eval.verify_reports(
                    tmp / "out", result, expected_class_count=5
                )

    def test_completed_only_after_verification_order(self):
        events = []
        real_verify = final_eval.verify_reports
        real_complete = final_eval.transition_to_completed

        def verify_spy(*a, **kw):
            events.append("verify")
            return real_verify(*a, **kw)

        def complete_spy(*a, **kw):
            events.append("complete")
            return real_complete(*a, **kw)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = self._setup(tmp)
            with patch.object(final_eval, "verify_reports", verify_spy), \
                 patch.object(
                     final_eval, "transition_to_completed", complete_spy
                 ):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(events, ["verify", "complete"])
            self.assertEqual(final_eval.load_state(tmp / "out")["state"],
                             "COMPLETED")

    def test_existing_output_directory_blocks_new_run(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, loader_calls, _ = self._setup(tmp)
            final_eval.run_final_evaluation(**kwargs)
            calls_before = len(loader_calls)
            with self.assertRaises(FileExistsError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(len(loader_calls), calls_before)


class F42HardeningTests(unittest.TestCase):
    """F4.2: strengthened verification, summary semantics, failure paths."""

    def _run_success(self, tmp: Path):
        kwargs, _, _ = FinalIntegrationTests()._setup(tmp)
        result = final_eval.run_final_evaluation(**kwargs)
        return tmp / "out", result

    def test_tampered_macro_recall_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out, result = self._run_success(Path(td))
            path = out / "final_metrics.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["macro_recall"] = float(payload["macro_recall"]) + 0.1
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                final_eval.verify_reports(
                    out, result, expected_class_count=5
                )

    def test_tampered_per_class_f1_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out, result = self._run_success(Path(td))
            path = out / "final_metrics.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["per_class_metrics"][1]["f1_score"] += 0.25
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                final_eval.verify_reports(
                    out, result, expected_class_count=5
                )

    def test_loader_failure_after_started_becomes_interrupted(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = FinalIntegrationTests()._setup(tmp)

            def failing_loader(path):
                raise RuntimeError("synthetic loader failure")

            kwargs["booster_loader"] = failing_loader
            with self.assertRaises(RuntimeError):
                final_eval.run_final_evaluation(**kwargs)
            self.assertEqual(
                final_eval.load_state(tmp / "out")["state"], "INTERRUPTED"
            )

    def test_completed_transition_failure_not_completed_and_summary_honest(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, _, _ = FinalIntegrationTests()._setup(tmp)
            with patch.object(
                final_eval, "transition_to_completed",
                side_effect=RuntimeError("synthetic completion failure"),
            ):
                with self.assertRaises(RuntimeError):
                    final_eval.run_final_evaluation(**kwargs)
            # Authoritative state: INTERRUPTED (never falsely COMPLETED).
            self.assertEqual(
                final_eval.load_state(tmp / "out")["state"], "INTERRUPTED"
            )
            # Summary must not claim successful completion either.
            summary = json.loads(
                (tmp / "out" / "evaluation_summary.json").read_text()
            )
            self.assertEqual(
                summary["evaluation_state"],
                "REPORTS_VERIFIED_PENDING_COMPLETION",
            )
            self.assertNotEqual(summary["evaluation_state"], "COMPLETED")

    def test_summary_state_is_pending_even_on_success_state_file_authoritative(self):
        with tempfile.TemporaryDirectory() as td:
            out, _ = self._run_success(Path(td))
            summary = json.loads((out / "evaluation_summary.json").read_text())
            self.assertEqual(
                summary["evaluation_state"],
                "REPORTS_VERIFIED_PENDING_COMPLETION",
            )
            # The authoritative state file is the one that says COMPLETED.
            self.assertEqual(final_eval.load_state(out)["state"], "COMPLETED")


class PreservationRegressionTests(unittest.TestCase):
    def test_baseline_final_evaluator_unchanged(self):
        # Hash recorded at Phase F1 implementation time; the historical
        # baseline evaluator must not be modified by this work.
        path = (
            Path(__file__).resolve().parents[1]
            / "src/evaluation/final_test_evaluation.py"
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "cc2d4f1f2abb2a91100f2b1ab58fca74eac8d06c63dd78d00269f2e9f1ff6b95",
        )

    def test_lightgbm_training_loader_still_refuses_test_csv(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            path.write_text("f0,Label\n1.0,a\n")
            with self.assertRaises(ValueError):
                load_split_arrays(path, ["f0"], {"a": 0}, 1)


if __name__ == "__main__":
    unittest.main()
