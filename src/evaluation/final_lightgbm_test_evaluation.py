"""Guarded final LightGBM test evaluator (Phases F1-F4, implemented).

Implemented:

- Frozen Experiment 1 identity constants (checkpoint path/SHA-256, config,
  best iteration 200, expected tree count 3,000,
  65 features, 15 classes, 423,559 expected test rows).
- Explicit CLI authorization flag ``--execute-final-test-evaluation``.
  This flag is an authorization, not a dry run: when passed, the CLI
  executes the full guarded evaluation described below.
- Preflight validation, runnable on injected/synthetic paths:
  checkpoint SHA-256, configuration identity (experiment name, class
  weighting disabled, class count), saved best-iteration check, and
  preprocessing-metadata contract (verified, feature count/order source,
  label mapping, expected test rows).
- Persistent one-time execution state machine (STARTED -> INTERRUPTED |
  COMPLETED): atomic JSON persistence with uniquely-named temp files,
  best-effort directory fsync, an ``flock``-guarded transition lock,
  write-once directory claim via ``os.mkdir``, no resume/rerun.
- Streaming inference/metrics engine (Phase F3: injected booster,
  chunked reader, bounded-memory accumulation) and Phase F4
  integration: frozen checkpoint loading/verification, the state
  machine, and atomic report generation behind the authorization
  flag. Synthetic tests exercise the full flow on temporary data.

The real final evaluation of the frozen selected model
(``lightgbm_unweighted_run2``) has been executed exactly once under
separate explicit approval and completed (evaluation state
COMPLETED; 423,559 test rows, 338 errors; see
``reports/final_evaluation/lightgbm_unweighted_run2/``). The
write-once state machine now refuses any rerun against that output
directory. The LightGBM training loader's test-data refusal is
unchanged, and the historical baseline evaluator is untouched.

Importing this module loads no data and creates no files. The CLI
refuses without the authorization flag (exit 2, nothing loaded);
with the flag it runs the full one-time evaluation: preflight,
durable STARTED state, frozen-checkpoint load/verification,
streaming test evaluation, atomic reports, read-back verification,
then COMPLETED.
"""

from __future__ import annotations

import argparse
import csv
import errno
import io
import fcntl
import hashlib
import inspect
import json
import math
import os
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_EXPERIMENT = "lightgbm_unweighted_run2"
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/model_outputs/lightgbm"
    / EXPECTED_EXPERIMENT
    / "checkpoints/best_model.txt"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "c809362412ae3ced2c762ccb4d7dd021bf759f86d3c27684f1e41f84b914f140"
)
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/model_outputs/lightgbm"
    / EXPECTED_EXPERIMENT
    / "configs/training_config.json"
)
DEFAULT_VALIDATION_METRICS_PATH = (
    PROJECT_ROOT
    / "reports/lightgbm_results"
    / EXPECTED_EXPERIMENT
    / "best_validation_metrics.json"
)
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT
    / "data/processed/deepshield_work/preprocessed/preprocessing_metadata.json"
)
DEFAULT_TEST_CSV_PATH = (
    PROJECT_ROOT / "data/processed/deepshield_work/preprocessed/test.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "reports/final_evaluation" / EXPECTED_EXPERIMENT
)

EXPECTED_BEST_ITERATION = 200
EXPECTED_TREE_COUNT = 3000
EXPECTED_FEATURE_COUNT = 65
EXPECTED_CLASS_COUNT = 15
EXPECTED_TEST_ROWS = 423_559

EVALUATION_VERSION = "1.0.0"
STATE_FILENAME = "evaluation_state.json"
CHUNK_SIZE = 50_000

__all__ = [
    "EXPECTED_EXPERIMENT",
    "EXPECTED_CHECKPOINT_SHA256",
    "EXPECTED_BEST_ITERATION",
    "EXPECTED_TREE_COUNT",
    "EXPECTED_FEATURE_COUNT",
    "EXPECTED_CLASS_COUNT",
    "EXPECTED_TEST_ROWS",
    "DEFAULT_CHECKPOINT_PATH",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_VALIDATION_METRICS_PATH",
    "DEFAULT_METADATA_PATH",
    "DEFAULT_TEST_CSV_PATH",
    "DEFAULT_OUTPUT_DIR",
    "sha256_file",
    "validate_checkpoint_identity",
    "validate_config_identity",
    "validate_best_iteration",
    "load_and_validate_metadata",
    "run_preflight",
    "VALID_STATES",
    "ALLOWED_TRANSITIONS",
    "utc_now_iso",
    "atomic_write_json",
    "build_started_state",
    "load_state",
    "assert_no_existing_evaluation",
    "create_started_state",
    "create_started_state_from_preflight",
    "transition_state",
    "transition_to_interrupted",
    "transition_to_completed",
    "evaluation_state_guard",
    "iter_evaluation_chunks",
    "run_streaming_evaluation",
    "load_and_verify_checkpoint",
    "validate_streaming_result",
    "generate_reports",
    "verify_reports",
    "run_final_evaluation",
    "FINAL_REPORT_FILENAMES",
    "main",
]

# Streaming-engine tolerances (Phase F3).
PROBA_ROW_SUM_ATOL = 1e-3
LOG_LOSS_EPS = 1e-15


def sha256_file(path) -> str:
    """SHA-256 of a file, read in blocks. Hashing only; never loads a model."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_checkpoint_identity(checkpoint_path, expected_sha256) -> str:
    """Resolve, check existence, and hash-verify the frozen checkpoint path.

    Returns the actual SHA-256. Raises FileNotFoundError if missing and
    ValueError on hash mismatch. Does not load/execute the model.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Frozen checkpoint not found: {checkpoint_path}")
    actual = sha256_file(checkpoint_path)
    if actual != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {actual} != expected "
            f"{expected_sha256}. Refusing."
        )
    return actual


def validate_config_identity(config_path, expected_experiment,
                             expected_class_count) -> dict:
    """Validate the experiment configuration identifies the frozen model."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("experiment_name") != expected_experiment:
        raise ValueError(
            f"Configuration experiment_name {config.get('experiment_name')!r} "
            f"!= expected {expected_experiment!r}; refusing."
        )
    if config.get("use_class_weights") is not False:
        raise ValueError(
            "Selected Experiment 1 config must have use_class_weights=false."
        )
    if "num_class" in config and config["num_class"] != expected_class_count:
        raise ValueError(
            f"Configuration num_class {config['num_class']!r} "
            f"!= {expected_class_count}."
        )
    return config


def validate_best_iteration(validation_metrics_path, expected_experiment,
                            expected_best_iteration) -> None:
    """Check saved validation metrics record the expected best iteration."""
    if validation_metrics_path is None:
        return
    path = Path(validation_metrics_path)
    if not path.is_file():
        raise FileNotFoundError(f"Validation metrics not found: {path}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("experiment") != expected_experiment:
        raise ValueError(
            f"Validation metrics experiment {saved.get('experiment')!r} "
            f"!= expected {expected_experiment!r}."
        )
    if saved.get("best_round") != expected_best_iteration:
        raise ValueError(
            f"Validation best_round {saved.get('best_round')!r} "
            f"!= expected {expected_best_iteration}."
        )
    if saved.get("test_data_used") is not False:
        raise ValueError("Saved validation metrics do not confirm test_data_used=false.")


def load_and_validate_metadata(metadata_path, expected_feature_count,
                               expected_class_count, expected_test_rows):
    """Validate preprocessing metadata contract. Returns (features,
    class_names_in_index_order, label_mapping). Never fits anything."""
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Preprocessing metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("verified") is not True:
        raise ValueError("Preprocessing metadata is not verified.")
    features = metadata.get("features")
    if not isinstance(features, list) or len(features) != expected_feature_count:
        got = len(features) if isinstance(features, list) else type(features).__name__
        raise ValueError(
            f"Expected {expected_feature_count} features in metadata, got {got}."
        )
    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names in preprocessing metadata.")
    label_mapping = metadata.get("label_mapping")
    if not isinstance(label_mapping, dict) or len(label_mapping) != expected_class_count:
        raise ValueError(f"Expected {expected_class_count} classes in label_mapping.")
    ordered = sorted(label_mapping.items(), key=lambda item: item[1])
    if [idx for _, idx in ordered] != list(range(expected_class_count)):
        raise ValueError("Label mapping indices must be contiguous 0..K-1.")
    inverse = metadata.get("inverse_label_mapping")
    if inverse is not None:
        expected_inverse = {str(idx): name for name, idx in ordered}
        if inverse != expected_inverse:
            raise ValueError(
                "Metadata inverse_label_mapping disagrees with label_mapping."
            )
    if metadata.get("expected_rows", {}).get("test") != expected_test_rows:
        raise ValueError(
            f"Metadata expected test rows "
            f"{metadata.get('expected_rows', {}).get('test')!r} "
            f"!= {expected_test_rows}."
        )
    class_names = [name for name, _ in ordered]
    return features, class_names, label_mapping


def run_preflight(
    *,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    config_path=DEFAULT_CONFIG_PATH,
    validation_metrics_path=DEFAULT_VALIDATION_METRICS_PATH,
    metadata_path=DEFAULT_METADATA_PATH,
    expected_checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256,
    expected_experiment=EXPECTED_EXPERIMENT,
    expected_best_iteration=EXPECTED_BEST_ITERATION,
    expected_feature_count=EXPECTED_FEATURE_COUNT,
    expected_class_count=EXPECTED_CLASS_COUNT,
    expected_test_rows=EXPECTED_TEST_ROWS,
) -> dict:
    """Run all F1 preflight checks (no dataset access, no model loading).

    Defaults target the frozen Experiment 1 artifacts; synthetic tests
    inject temporary paths and expected values. Returns a summary dict
    consumed by the state machine and streaming evaluation.
    """
    checkpoint_sha256 = validate_checkpoint_identity(
        checkpoint_path, expected_checkpoint_sha256
    )
    config = validate_config_identity(
        config_path, expected_experiment, expected_class_count
    )
    config_sha256 = sha256_file(Path(config_path))
    validate_best_iteration(
        validation_metrics_path, expected_experiment, expected_best_iteration
    )
    features, class_names, label_mapping = load_and_validate_metadata(
        metadata_path, expected_feature_count, expected_class_count,
        expected_test_rows,
    )
    return {
        "experiment": expected_experiment,
        "checkpoint_path": str(Path(checkpoint_path)),
        "checkpoint_sha256": checkpoint_sha256,
        "config_path": str(Path(config_path)),
        "config_sha256": config_sha256,
        "config": config,
        "best_iteration": int(expected_best_iteration),
        "expected_tree_count": int(EXPECTED_TREE_COUNT),
        "features": features,
        "class_names": class_names,
        "label_mapping": {k: int(v) for k, v in label_mapping.items()},
        "expected_test_rows": int(expected_test_rows),
        "evaluation_version": EVALUATION_VERSION,
    }


# ---------------------------------------------------------------------------
# Phase F2: persistent one-time execution state machine.
#
# States: STARTED -> INTERRUPTED | COMPLETED. No other transitions.
# The output directory creation (os.mkdir) is the atomic claim: exactly one
# process can create it. The persisted STARTED marker inside it is the
# primary one-time guard -- even an uncatchable crash (which may never write
# INTERRUPTED) leaves STARTED in place and blocks any rerun. There is no
# resume, no force/rerun option, and no automatic deletion/reset.
# ---------------------------------------------------------------------------

VALID_STATES = ("STARTED", "INTERRUPTED", "COMPLETED")
ALLOWED_TRANSITIONS = {
    "STARTED": {"INTERRUPTED", "COMPLETED"},
    "INTERRUPTED": set(),
    "COMPLETED": set(),
}
_REQUIRED_STATE_FIELDS = (
    "experiment",
    "checkpoint_sha256",
    "config_sha256",
    "dataset_split",
    "evaluation_version",
    "started_at",
    "state",
    "directory_fsync_confirmed",
)


def utc_now_iso() -> str:
    """Timezone-aware ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


# Errnos meaning "directory fsync is not available here" (as opposed to a
# genuine I/O failure, which must propagate rather than be swallowed).
_UNSUPPORTED_DIR_FSYNC_ERRNOS = frozenset(
    {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM}
)


def _fsync_directory(dir_path) -> bool:
    """Fsync a directory. True on success, False only if unsupported.

    Atomic visibility vs. durability: fsyncing the *file* plus atomic
    rename guarantees readers see the old or the new complete file.
    Fsyncing the *parent directory* additionally persists the directory
    entry (creation/rename) across a power loss. Unsupported operations
    (EINVAL/ENOSYS/EOPNOTSUPP/EPERM) return False -- unconfirmed, never
    claimed as confirmed. Genuine I/O errors (e.g. EIO, ENOSPC) propagate.
    The descriptor is always closed when it was opened. No absolute
    protection against arbitrary hardware/filesystem failure is claimed.
    """
    try:
        fd = os.open(dir_path, os.O_RDONLY)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            return False
        raise
    try:
        os.fsync(fd)
        return True
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            return False
        raise
    finally:
        os.close(fd)


def atomic_write_json(path, payload) -> bool:
    """Persist JSON atomically via a uniquely-named temp file + replace.

    The temp file is created with ``tempfile.mkstemp`` inside the target
    directory (same filesystem, collision-proof name), flushed and
    file-fsynced. The parent directory is then fsynced *before* the
    replace: a genuine directory-fsync failure aborts here, leaving the
    previous destination untouched. After ``os.replace``, a second
    best-effort directory fsync persists the rename entry; its result is
    reported (not raised, since the replace already happened) as False
    when unsupported or genuinely failed. On any pre-replace failure the
    temp file is removed and the previous destination is untouched.
    Returns True only if both directory fsyncs succeeded. For state
    payloads, note this function's pre-replace fsync result is *not*
    recorded into the payload (see ``_persist_state`` for the field's
    precise pre-serialization semantics); it serves only as a gate.
    """
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        pre_replace_confirmed = _fsync_directory(path.parent)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        post_replace_confirmed = _fsync_directory(path.parent)
    except OSError:
        post_replace_confirmed = False
    return bool(pre_replace_confirmed and post_replace_confirmed)


def _persist_state(state_path, state: dict) -> dict:
    """Persist a state payload exactly once, recording pre-serialization fsync.

    Precise semantics: ``directory_fsync_confirmed`` means whether the
    parent-directory fsync performed by ``_persist_state`` *before
    serialization of this state* succeeded. It describes that specific
    completed operation only. It does NOT describe the later directory
    fsync inside ``atomic_write_json`` immediately before ``os.replace``
    (that second fsync acts only as a genuine-error abort gate; its
    result is not recorded), and it does not claim durability of the
    rename that persists the file containing the field itself. The
    post-replace directory fsync inside ``atomic_write_json`` remains
    best-effort and its outcome is returned to that caller in memory
    only; it never triggers a corrective rewrite. A genuine fsync error
    at either pre-replace gate raises before replacement, leaving the
    previous valid state untouched. Exactly one atomic replacement per
    call. Returns the persisted payload.
    """
    pre_serialization_confirmed = _fsync_directory(Path(state_path).parent)
    state = {
        **state,
        "directory_fsync_confirmed": bool(pre_serialization_confirmed),
    }
    atomic_write_json(state_path, state)
    return state


def build_started_state(experiment, checkpoint_sha256, config_sha256,
                        evaluation_version=EVALUATION_VERSION) -> dict:
    return {
        "experiment": experiment,
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": config_sha256,
        "dataset_split": "test",
        "evaluation_version": evaluation_version,
        "started_at": utc_now_iso(),
        "state": "STARTED",
        # Set by _persist_state: True iff the parent-directory fsync it
        # performs before serializing this state succeeded. Describes
        # that operation only (see _persist_state); never assumed.
        "directory_fsync_confirmed": False,
    }


def load_state(output_dir) -> dict | None:
    """Load and validate evaluation_state.json, or None if no state file.

    Raises ValueError on corrupt JSON, missing identity fields, or an
    unknown state value.
    """
    state_path = Path(output_dir) / STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt evaluation state file {state_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Evaluation state must be a JSON object: {state_path}")
    missing = [f for f in _REQUIRED_STATE_FIELDS if f not in payload]
    if missing:
        raise ValueError(f"Evaluation state missing required fields: {missing}")
    if payload["state"] not in VALID_STATES:
        raise ValueError(f"Unknown evaluation state: {payload['state']!r}")
    if payload["dataset_split"] != "test":
        raise ValueError("Evaluation state dataset_split must be 'test'.")
    return payload


def assert_no_existing_evaluation(output_dir) -> None:
    """Refuse (FileExistsError) if an evaluation was already claimed.

    The output directory itself is the guard: its mere existence blocks --
    even if empty or the state file is corrupt (still blocked, never
    silently taken over).
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return
    detail = "output directory already exists"
    try:
        existing = load_state(output_dir)
    except ValueError:
        existing = None
        detail = "output directory exists with an unreadable/corrupt state"
    if existing is not None:
        detail = f"existing evaluation state is {existing['state']}"
    raise FileExistsError(
        f"Refusing final evaluation: {detail} under {output_dir}. "
        "One-time execution is already claimed; manual inspection and a "
        "separately approved recovery procedure are required. No resume."
    )


def create_started_state(output_dir, *, experiment, checkpoint_sha256,
                         config_sha256,
                         evaluation_version=EVALUATION_VERSION) -> Path:
    """Atomically claim the output directory and persist STARTED state.

    Race protection: ``os.mkdir`` is the single atomic claim -- of two
    concurrent processes exactly one succeeds; the other gets
    FileExistsError. The persisted STARTED marker then remains the durable
    guard. Returns the state file path.
    """
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(output_dir)
    except FileExistsError:
        # Lost the race or a previous run already claimed it: always block.
        assert_no_existing_evaluation(output_dir)  # always raises FileExistsError
        raise FileExistsError(
            f"Refusing final evaluation: output directory already exists: {output_dir}."
        )
    # Best-effort: persist the new directory entry itself before proceeding.
    _fsync_directory(output_dir.parent)
    state = build_started_state(
        experiment, checkpoint_sha256, config_sha256, evaluation_version
    )
    state_path = output_dir / STATE_FILENAME
    _persist_state(state_path, state)
    return state_path


def create_started_state_from_preflight(output_dir, preflight_result) -> Path:
    """Create STARTED state from a successful F1 ``run_preflight`` result."""
    return create_started_state(
        output_dir,
        experiment=preflight_result["experiment"],
        checkpoint_sha256=preflight_result["checkpoint_sha256"],
        config_sha256=preflight_result["config_sha256"],
        evaluation_version=preflight_result.get(
            "evaluation_version", EVALUATION_VERSION
        ),
    )


STATE_LOCK_FILENAME = ".evaluation_state.lock"


@contextmanager
def _state_transition_lock(output_dir: Path):
    """Exclusive ``flock`` around a complete transition (load-check-write).

    The lock file is persistent inside the evaluation directory and is
    never unlinked. This serializes *cooperating* processes/threads that
    use ``transition_state``; a writer that bypasses this API (e.g. calls
    ``atomic_write_json`` directly) is not protected against.
    """
    lock_path = Path(output_dir) / STATE_LOCK_FILENAME
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def transition_state(output_dir, target_state, *, error=None) -> dict:
    """Transition STARTED -> INTERRUPTED/COMPLETED only; persist atomically.

    The whole load -> validate -> persist sequence runs under an exclusive
    file lock, so two cooperating processes cannot both transition the
    same STARTED state (the loser re-reads the terminal state under the
    lock and is rejected). Any other transition (including from
    INTERRUPTED/COMPLETED, or to STARTED) raises ValueError. Returns the
    new state payload.
    """
    if target_state not in VALID_STATES:
        raise ValueError(f"Unknown target state: {target_state!r}")
    output_dir = Path(output_dir)
    with _state_transition_lock(output_dir):
        current = load_state(output_dir)
        if current is None:
            raise FileNotFoundError(
                f"No evaluation state exists under {output_dir}; "
                "nothing to transition."
            )
        if target_state not in ALLOWED_TRANSITIONS[current["state"]]:
            raise ValueError(
                f"Invalid state transition {current['state']} -> {target_state}. "
                "Only STARTED -> INTERRUPTED/COMPLETED are allowed."
            )
        new_state = dict(current)
        new_state["state"] = target_state
        if target_state == "INTERRUPTED":
            new_state["interrupted_at"] = utc_now_iso()
            new_state["failure_reason"] = (
                str(error) if error is not None else None
            )
        elif target_state == "COMPLETED":
            new_state["completed_at"] = utc_now_iso()
        return _persist_state(output_dir / STATE_FILENAME, new_state)


def transition_to_interrupted(output_dir, error=None) -> dict:
    return transition_state(output_dir, "INTERRUPTED", error=error)


def transition_to_completed(output_dir) -> dict:
    return transition_state(output_dir, "COMPLETED")


@contextmanager
def evaluation_state_guard(output_dir, preflight_result):
    """Claim STARTED state; on body exception, best-effort INTERRUPTED.

    Normal exit does NOT auto-complete (a later phase decides completion
    after outputs are verified). If persisting INTERRUPTED itself fails,
    the original exception still propagates and the durable STARTED marker
    remains -- never a false COMPLETED.
    """
    create_started_state_from_preflight(output_dir, preflight_result)
    try:
        yield output_dir
    except BaseException as exc:
        # Best-effort INTERRUPTED for catchable terminations, including
        # KeyboardInterrupt/SystemExit; the original always propagates.
        try:
            transition_to_interrupted(output_dir, error=f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# Phase F3: streaming inference + metric accumulation engine.
#
# The booster is *injected* (loaded and verified by the Phase F4
# integration in this module); the F3 engine itself never loads a
# checkpoint. Data are read in bounded
# chunks, predictions are scored chunk-by-chunk into a confusion-matrix
# accumulator plus a log-loss sum, and chunk feature/probability arrays
# are released before the next chunk. Metric definitions match
# src/models/lightgbm/metrics.py (fixed labels 0..K-1, zero_division=0,
# log-loss clipping eps=1e-15). The integrated CLI reaches this engine
# via ``run_final_evaluation`` behind the authorization flag.
# ---------------------------------------------------------------------------


def iter_evaluation_chunks(csv_path, features, label_mapping,
                             chunk_size=CHUNK_SIZE):
    """Yield ``(X_chunk float32 (n, F), y_chunk int64 (n,))`` streaming.

    Validates exact header ``features + ["Label"]`` (missing/extra/
    reordered columns rejected), numeric finite features, known labels
    within the mapping. Malformed rows raise; nothing is skipped/repaired.
    The full CSV is never loaded: pandas reads at most ``chunk_size`` rows
    per iteration. ``features`` order is preserved exactly.
    """
    csv_path = Path(csv_path)
    features = list(features)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    with open(csv_path, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh), [])
    expected_header = [*features, "Label"]
    if header != expected_header:
        missing = sorted(set(expected_header) - set(header))
        extra = sorted(set(header) - set(expected_header))
        raise ValueError(
            f"Evaluation CSV header mismatch (missing={missing}, "
            f"extra={extra}, order={'matches' if not missing and not extra else 'differs'})."
        )
    dtype_map = {feature: np.float32 for feature in features}
    num_classes = len(label_mapping)
    reader = pd.read_csv(
        csv_path,
        usecols=expected_header,
        dtype=dtype_map,
        chunksize=chunk_size,
    )
    try:
        for chunk in reader:
            X_chunk = chunk[features].to_numpy(dtype=np.float32, copy=False)
            if X_chunk.shape[1] != len(features):
                raise ValueError("Evaluation chunk feature count mismatch.")
            if not np.isfinite(X_chunk).all():
                raise ValueError(
                    "Non-finite (NaN/inf) feature values in evaluation chunk."
                )
            encoded = chunk["Label"].map(label_mapping)
            if encoded.isna().any():
                unknown = chunk.loc[encoded.isna(), "Label"].unique().tolist()[:5]
                raise ValueError(f"Unknown evaluation label(s): {unknown}")
            y_chunk = encoded.to_numpy(dtype=np.int64)
            if len(y_chunk) and (y_chunk.min() < 0 or y_chunk.max() >= num_classes):
                raise ValueError("Evaluation label index out of range.")
            yield X_chunk, y_chunk
            del X_chunk, y_chunk, chunk
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            close()


def _predict_proba(booster, X_chunk, best_iteration):
    """Call booster.predict, passing num_iteration when supported."""
    predict = booster.predict
    if best_iteration is None:
        return np.asarray(predict(X_chunk))
    try:
        params = inspect.signature(predict).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_num_iteration = (
        "num_iteration" in params
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    )
    if accepts_num_iteration:
        return np.asarray(predict(X_chunk, num_iteration=int(best_iteration)))
    return np.asarray(predict(X_chunk))


def _metrics_from_accumulation(cm, log_loss_sum, total_rows, num_classes):
    """Derive the metric suite from accumulated CM + log-loss sum."""
    support = cm.sum(axis=1).astype(np.int64)
    tp = np.diag(cm).astype(np.float64)
    predicted_totals = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(
        tp, predicted_totals, out=np.zeros_like(tp), where=predicted_totals > 0
    )
    recall = np.divide(
        tp, support.astype(np.float64),
        out=np.zeros_like(tp), where=support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    support_f = support.astype(np.float64)
    robust_mask = support >= 10
    robust_macro_f1 = (
        float(f1[robust_mask].mean()) if np.any(robust_mask) else 0.0
    )
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    cm_norm = np.divide(
        cm.astype(np.float64), row_sums,
        out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0,
    )
    return {
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": float(tp.sum() / total_rows) if total_rows else 0.0,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(np.average(precision, weights=support_f)),
        "weighted_recall": float(np.average(recall, weights=support_f)),
        "weighted_f1": float(np.average(f1, weights=support_f)),
        "robust_macro_f1_support_ge_10": robust_macro_f1,
        "log_loss": float(log_loss_sum / total_rows) if total_rows else 0.0,
        "cm_norm": cm_norm,
    }


def run_streaming_evaluation(
    booster,
    features,
    label_mapping,
    csv_path,
    *,
    expected_rows,
    chunk_size=CHUNK_SIZE,
    best_iteration=EXPECTED_BEST_ITERATION,
    proba_row_sum_atol=PROBA_ROW_SUM_ATOL,
) -> dict:
    """Stream ``csv_path`` through an injected booster; return metrics dict.

    The booster is supplied already loaded (this function never loads a
    checkpoint, fits, trains, or modifies it). Memory is bounded by one
    chunk of features/probabilities plus the KxK confusion accumulator
    and scalar sums; no full-dataset arrays are retained. Raises
    ValueError on any malformed chunk, invalid prediction shape/values,
    probability rows not summing to ~1 (atol ``proba_row_sum_atol``), or
    a total row count != ``expected_rows`` (excess detected mid-stream,
    shortage/empty at end).
    """
    if booster is None or not hasattr(booster, "predict"):
        raise ValueError("An injected booster with predict() is required.")
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be a non-empty list of unique names.")
    ordered = sorted(label_mapping.items(), key=lambda item: item[1])
    num_classes = len(label_mapping)
    if num_classes == 0 or [idx for _, idx in ordered] != list(range(num_classes)):
        raise ValueError("label_mapping indices must be contiguous 0..K-1.")
    class_names = [name for name, _ in ordered]
    if expected_rows is None or int(expected_rows) < 0:
        raise ValueError(f"expected_rows must be >= 0, got {expected_rows!r}")
    expected_rows = int(expected_rows)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    log_loss_sum = 0.0
    rows_seen = 0
    chunks = iter_evaluation_chunks(
        csv_path, features, label_mapping, chunk_size=chunk_size
    )
    with closing(chunks) as chunk_iter:
        for X_chunk, y_chunk in chunk_iter:
            proba = _predict_proba(booster, X_chunk, best_iteration)
            if proba.ndim != 2 or proba.shape != (len(X_chunk), num_classes):
                raise ValueError(
                    f"Prediction shape {proba.shape} "
                    f"!= ({len(X_chunk)}, {num_classes})."
                )
            if not np.isfinite(proba).all():
                raise ValueError("Non-finite predicted probabilities.")
            if np.any(proba < 0):
                raise ValueError("Negative predicted probabilities.")
            row_sums = proba.sum(axis=1)
            if np.any(np.abs(row_sums - 1.0) > proba_row_sum_atol):
                raise ValueError(
                    "Probability rows do not sum to approximately 1 "
                    f"(atol={proba_row_sum_atol})."
                )
            y_pred = np.argmax(proba, axis=1).astype(np.int64)
            cm += np.bincount(
                y_chunk * num_classes + y_pred,
                minlength=num_classes * num_classes,
            ).reshape(num_classes, num_classes)
            picked = np.clip(
                proba[np.arange(len(y_chunk)), y_chunk], LOG_LOSS_EPS, 1.0
            )
            log_loss_sum += float(-np.log(picked).sum())
            rows_seen += len(y_chunk)
            if rows_seen > expected_rows:
                raise ValueError(
                    f"Evaluated rows exceed expected {expected_rows}."
                )
            del X_chunk, y_chunk, proba, y_pred, row_sums, picked

    if rows_seen != expected_rows:
        raise ValueError(
            f"Evaluated row count {rows_seen} != expected {expected_rows}."
        )
    metrics = _metrics_from_accumulation(cm, log_loss_sum, rows_seen, num_classes)
    return {
        "total_rows": int(rows_seen),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "robust_macro_f1_support_ge_10": metrics["robust_macro_f1_support_ge_10"],
        "log_loss": metrics["log_loss"],
        "total_errors": int(rows_seen - int(np.trace(cm))),
        "per_class_metrics": [
            {
                "class_index": int(i),
                "precision": float(metrics["precision"][i]),
                "recall": float(metrics["recall"][i]),
                "f1_score": float(metrics["f1"][i]),
                "support": int(metrics["support"][i]),
            }
            for i in range(num_classes)
        ],
        "class_names": list(class_names),
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_matrix_normalized": metrics["cm_norm"].tolist(),
        "best_iteration": (
            None if best_iteration is None else int(best_iteration)
        ),
        "chunk_size": int(chunk_size),
        "num_classes": int(num_classes),
        "feature_count": int(len(features)),
    }


# ---------------------------------------------------------------------------
# Phase F4: checkpoint loading/verification, report generation, integration.
# ---------------------------------------------------------------------------

FINAL_REPORT_FILENAMES = (
    "final_metrics.json",
    "confusion_matrix.csv",
    "normalized_confusion_matrix.csv",
    "per_class_metrics.csv",
    "evaluation_summary.json",
)


def _default_booster_loader(checkpoint_path):
    return lgb.Booster(model_file=str(checkpoint_path))


def _booster_count(booster, method_name):
    method = getattr(booster, method_name, None)
    if method is None:
        return None
    value = method() if callable(method) else method
    return int(value)


def load_and_verify_checkpoint(
    checkpoint_path,
    *,
    expected_checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256,
    expected_tree_count=EXPECTED_TREE_COUNT,
    expected_feature_count=EXPECTED_FEATURE_COUNT,
    expected_class_count=EXPECTED_CLASS_COUNT,
    booster_loader=None,
):
    """Verify frozen identity (path name + SHA-256), then load booster.

    Fails closed on any mismatch *before* the loader is invoked. The
    checkpoint file must be named ``best_model.txt`` (``final_model.txt``
    is always rejected). After loading, tree count must match exactly,
    and feature/class counts must match wherever the booster API exposes
    them (``num_feature()`` / ``num_class()``). Returns ``(booster, info)``.
    The model is never fitted, trained, calibrated, or modified.
    """
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.name != "best_model.txt":
        raise ValueError(
            f"Refusing checkpoint {checkpoint_path.name!r}: only the frozen "
            "best_model.txt may be evaluated (final_model.txt is rejected)."
        )
    actual_sha256 = validate_checkpoint_identity(
        checkpoint_path, expected_checkpoint_sha256
    )
    booster = (booster_loader or _default_booster_loader)(checkpoint_path)
    tree_count = _booster_count(booster, "num_trees")
    if tree_count != expected_tree_count:
        raise ValueError(
            f"Booster tree count {tree_count} != expected {expected_tree_count}."
        )
    num_feature = _booster_count(booster, "num_feature")
    if num_feature is not None and num_feature != expected_feature_count:
        raise ValueError(
            f"Booster feature count {num_feature} != {expected_feature_count}."
        )
    num_class = _booster_count(booster, "num_class")
    if num_class is not None and num_class != expected_class_count:
        raise ValueError(
            f"Booster class count {num_class} != {expected_class_count}."
        )
    return booster, {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_sha256,
        "tree_count": int(tree_count),
        "num_feature": num_feature,
        "num_class": num_class,
    }


_REQUIRED_RESULT_KEYS = (
    "total_rows",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "robust_macro_f1_support_ge_10",
    "log_loss",
    "per_class_metrics",
    "confusion_matrix",
    "confusion_matrix_normalized",
    "best_iteration",
    "chunk_size",
)


def validate_streaming_result(result, *, expected_rows, expected_class_count):
    """Fail closed unless the streaming result is structurally complete."""
    if not isinstance(result, dict):
        raise ValueError("Streaming result must be a dict.")
    missing = [k for k in _REQUIRED_RESULT_KEYS if k not in result]
    if missing:
        raise ValueError(f"Streaming result missing required keys: {missing}")
    if result["total_rows"] != expected_rows:
        raise ValueError(
            f"Streaming total_rows {result['total_rows']} != expected "
            f"{expected_rows}."
        )
    per_class = result["per_class_metrics"]
    cm = result["confusion_matrix"]
    cm_norm = result["confusion_matrix_normalized"]
    if len(per_class) != expected_class_count:
        raise ValueError("Per-class metrics length mismatch.")
    for matrix, name in ((cm, "confusion_matrix"), (cm_norm, "normalized")):
        if len(matrix) != expected_class_count or any(
            len(row) != expected_class_count for row in matrix
        ):
            raise ValueError(f"{name} shape mismatch.")
    if sum(int(r["support"]) for r in per_class) != expected_rows:
        raise ValueError("Per-class support does not sum to total rows.")
    if sum(sum(int(v) for v in row) for row in cm) != expected_rows:
        raise ValueError("Confusion matrix total does not equal total rows.")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                "weighted_precision", "weighted_recall", "weighted_f1",
                "robust_macro_f1_support_ge_10", "log_loss"):
        if not math.isfinite(float(result[key])):
            raise ValueError(f"Non-finite streaming metric: {key}")
    return result


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes via mkstemp in same dir + fsync + replace; no overwrite."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {path}")
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)


def _csv_bytes(header, rows) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def generate_reports(output_dir, result, *, preflight_result, loader_info,
                       started_at=None):
    """Write all final report files atomically; return written filenames.

    All contents are serialized in memory first (a serialization failure
    writes nothing), then each file is written atomically, refusing to
    overwrite. Raises on any failure; callers must not mark COMPLETED.
    """
    output_dir = Path(output_dir)
    class_names = list(preflight_result["class_names"])
    num_classes = len(class_names)
    completed_at = utc_now_iso()
    per_class_rows = []
    per_class_payload = []
    for i, entry in enumerate(result["per_class_metrics"]):
        per_class_rows.append([
            int(entry["class_index"]),
            class_names[i],
            int(entry["support"]),
            float(entry["precision"]),
            float(entry["recall"]),
            float(entry["f1_score"]),
        ])
        per_class_payload.append({
            "class_index": int(entry["class_index"]),
            "class_name": class_names[i],
            "support": int(entry["support"]),
            "precision": float(entry["precision"]),
            "recall": float(entry["recall"]),
            "f1_score": float(entry["f1_score"]),
        })
    metrics_payload = {
        "experiment": preflight_result["experiment"],
        "checkpoint_path": loader_info["checkpoint_path"],
        "checkpoint_sha256": loader_info["checkpoint_sha256"],
        "config_path": preflight_result["config_path"],
        "config_sha256": preflight_result["config_sha256"],
        "best_iteration": int(result["best_iteration"]),
        "tree_count": int(loader_info["tree_count"]),
        "dataset_split": "test",
        "test_data_used": True,
        "total_rows_evaluated": int(result["total_rows"]),
        "feature_count": int(result["feature_count"]),
        "num_classes": int(result["num_classes"]),
        "accuracy": float(result["accuracy"]),
        "macro_precision": float(result["macro_precision"]),
        "macro_recall": float(result["macro_recall"]),
        "macro_f1": float(result["macro_f1"]),
        "weighted_precision": float(result["weighted_precision"]),
        "weighted_recall": float(result["weighted_recall"]),
        "weighted_f1": float(result["weighted_f1"]),
        "robust_macro_f1_support_ge_10": float(
            result["robust_macro_f1_support_ge_10"]
        ),
        "log_loss": float(result["log_loss"]),
        "total_errors": int(result["total_errors"]),
        "per_class_metrics": per_class_payload,
        "chunk_size": int(result["chunk_size"]),
        "evaluation_version": EVALUATION_VERSION,
        "evaluation_completed_at": completed_at,
        "class_mapping": preflight_result["label_mapping"],
    }
    summary_payload = {
        "experiment": preflight_result["experiment"],
        # Written before the authoritative COMPLETED transition (which
        # happens only after every report verifies), so the summary must
        # not claim completion yet. The state file is authoritative.
        "evaluation_state": "REPORTS_VERIFIED_PENDING_COMPLETION",
        "dataset_split": "test",
        "held_out_test_split": True,
        "test_data_used": True,
        "started_at": started_at,
        "completed_at": completed_at,
        "checkpoint_path": loader_info["checkpoint_path"],
        "checkpoint_sha256": loader_info["checkpoint_sha256"],
        "evaluation_version": EVALUATION_VERSION,
        "report_filenames": list(FINAL_REPORT_FILENAMES),
        "total_rows_evaluated": int(result["total_rows"]),
    }
    contents = {
        "final_metrics.json": (
            json.dumps(metrics_payload, indent=2) + "\n"
        ).encode("utf-8"),
        "confusion_matrix.csv": _csv_bytes(
            ["actual", *class_names],
            [
                [class_names[i], *result["confusion_matrix"][i]]
                for i in range(num_classes)
            ],
        ),
        "normalized_confusion_matrix.csv": _csv_bytes(
            ["actual", *class_names],
            [
                [class_names[i], *result["confusion_matrix_normalized"][i]]
                for i in range(num_classes)
            ],
        ),
        "per_class_metrics.csv": _csv_bytes(
            ["class_index", "class_name", "support", "precision", "recall", "f1"],
            per_class_rows,
        ),
        "evaluation_summary.json": (
            json.dumps(summary_payload, indent=2) + "\n"
        ).encode("utf-8"),
    }
    written = []
    for filename in FINAL_REPORT_FILENAMES:
        _write_bytes_atomic(output_dir / filename, contents[filename])
        written.append(filename)
    return written


def verify_reports(output_dir, result, *, expected_class_count) -> None:
    """Read back every report and check it agrees with the streaming result.

    Raises (FileNotFoundError/ValueError) on any missing, unreadable, or
    disagreeing report. Callers must transition to COMPLETED only after
    this succeeds for every required file.
    """
    output_dir = Path(output_dir)
    for filename in FINAL_REPORT_FILENAMES:
        path = output_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required report missing/empty: {path}")
    metrics = json.loads(
        (output_dir / "final_metrics.json").read_text(encoding="utf-8")
    )
    if metrics.get("test_data_used") is not True:
        raise ValueError("final_metrics.json does not record test_data_used=true.")
    if metrics.get("dataset_split") != "test":
        raise ValueError("final_metrics.json dataset_split must be 'test'.")
    if metrics.get("total_rows_evaluated") != result["total_rows"]:
        raise ValueError("final_metrics.json row total disagrees with result.")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                "weighted_precision", "weighted_recall", "weighted_f1",
                "robust_macro_f1_support_ge_10", "log_loss"):
        if not math.isclose(float(metrics[key]), float(result[key]),
                            rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"final_metrics.json {key} disagrees with result.")
    payload_per_class = metrics.get("per_class_metrics") or []
    if len(payload_per_class) != expected_class_count:
        raise ValueError("final_metrics.json per-class length mismatch.")
    for i, entry in enumerate(payload_per_class):
        expected = result["per_class_metrics"][i]
        if int(entry["class_index"]) != i:
            raise ValueError("final_metrics.json per-class ordering mismatch.")
        if int(entry["support"]) != int(expected["support"]):
            raise ValueError("final_metrics.json per-class support mismatch.")
        for key in ("precision", "recall", "f1_score"):
            if not math.isclose(float(entry[key]), float(expected[key]),
                                rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"final_metrics.json per-class {key} disagrees at class {i}."
                )
    summary = json.loads(
        (output_dir / "evaluation_summary.json").read_text(encoding="utf-8")
    )
    if summary.get("held_out_test_split") is not True:
        raise ValueError("evaluation_summary.json must mark held-out test split.")
    if summary.get("total_rows_evaluated") != result["total_rows"]:
        raise ValueError("evaluation_summary.json row total disagrees.")
    if summary.get("evaluation_state") != "REPORTS_VERIFIED_PENDING_COMPLETION":
        raise ValueError(
            "evaluation_summary.json must record the pre-transition "
            "reports-verified state, not a premature COMPLETED claim."
        )
    if list(summary.get("report_filenames") or []) != list(FINAL_REPORT_FILENAMES):
        raise ValueError("evaluation_summary.json report filenames mismatch.")

    with open(output_dir / "per_class_metrics.csv", newline="",
              encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if len(rows) != expected_class_count + 1:
        raise ValueError("per_class_metrics.csv row count mismatch.")
    class_names = list(result["class_names"])
    for i, row in enumerate(rows[1:]):
        expected = result["per_class_metrics"][i]
        if int(row[0]) != i or row[1] != class_names[i]:
            raise ValueError("per_class_metrics.csv class identity/order mismatch.")
        if int(row[2]) != int(expected["support"]):
            raise ValueError("per_class_metrics.csv support mismatch.")
        for col, key in ((3, "precision"), (4, "recall"), (5, "f1_score")):
            if not math.isclose(float(row[col]), float(expected[key]),
                                rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"per_class_metrics.csv {key} disagrees at class {i}."
                )
    if sum(int(r[2]) for r in rows[1:]) != result["total_rows"]:
        raise ValueError("per_class_metrics.csv support sum mismatch.")

    for filename, matrix in (
        ("confusion_matrix.csv", result["confusion_matrix"]),
        ("normalized_confusion_matrix.csv",
         result["confusion_matrix_normalized"]),
    ):
        with open(output_dir / filename, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        if len(rows) != expected_class_count + 1:
            raise ValueError(f"{filename} row count mismatch.")
        for i, row in enumerate(rows[1:]):
            if len(row) != expected_class_count + 1:
                raise ValueError(f"{filename} column count mismatch.")
            for j, cell in enumerate(row[1:]):
                expected = float(matrix[i][j])
                if not math.isclose(float(cell), expected,
                                    rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(
                        f"{filename} cell [{i}][{j}] disagrees with result."
                    )


def run_final_evaluation(
    *,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    config_path=DEFAULT_CONFIG_PATH,
    validation_metrics_path=DEFAULT_VALIDATION_METRICS_PATH,
    metadata_path=DEFAULT_METADATA_PATH,
    test_csv_path=DEFAULT_TEST_CSV_PATH,
    output_dir=DEFAULT_OUTPUT_DIR,
    expected_checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256,
    expected_experiment=EXPECTED_EXPERIMENT,
    expected_best_iteration=EXPECTED_BEST_ITERATION,
    expected_tree_count=EXPECTED_TREE_COUNT,
    expected_feature_count=EXPECTED_FEATURE_COUNT,
    expected_class_count=EXPECTED_CLASS_COUNT,
    expected_test_rows=EXPECTED_TEST_ROWS,
    chunk_size=CHUNK_SIZE,
    booster_loader=None,
) -> dict:
    """Authorized one-time final evaluation (synthetic-injectable in tests).

    Sequence: F1 preflight (incl. checkpoint SHA-256, before any load) →
    claim directory + persist STARTED → load/verify frozen checkpoint →
    F3 streaming engine → validate result structure/rows → atomic reports
    → read-back verification → COMPLETED. Any failure after STARTED is
    persisted INTERRUPTED by the guard and re-raised; COMPLETED is never
    written before every report verifies.
    """
    preflight_result = run_preflight(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        validation_metrics_path=validation_metrics_path,
        metadata_path=metadata_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_experiment=expected_experiment,
        expected_best_iteration=expected_best_iteration,
        expected_feature_count=expected_feature_count,
        expected_class_count=expected_class_count,
        expected_test_rows=expected_test_rows,
    )
    with evaluation_state_guard(output_dir, preflight_result):
        booster, loader_info = load_and_verify_checkpoint(
            checkpoint_path,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_tree_count=expected_tree_count,
            expected_feature_count=expected_feature_count,
            expected_class_count=expected_class_count,
            booster_loader=booster_loader,
        )
        result = run_streaming_evaluation(
            booster,
            preflight_result["features"],
            preflight_result["label_mapping"],
            test_csv_path,
            expected_rows=expected_test_rows,
            chunk_size=chunk_size,
            best_iteration=expected_best_iteration,
        )
        validate_streaming_result(
            result,
            expected_rows=expected_test_rows,
            expected_class_count=expected_class_count,
        )
        started_at = load_state(output_dir)["started_at"]
        generate_reports(
            output_dir, result,
            preflight_result=preflight_result,
            loader_info=loader_info,
            started_at=started_at,
        )
        verify_reports(
            output_dir, result, expected_class_count=expected_class_count
        )
        transition_to_completed(output_dir)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Guarded final LightGBM test evaluation (Exp 1, frozen). "
            "Refuses without --execute-final-test-evaluation."
        )
    )
    parser.add_argument(
        "--execute-final-test-evaluation",
        action="store_true",
        help="Required acknowledgement for the future final test "
        "evaluation. Pass ONLY after separate explicit execution approval.",
    )
    args = parser.parse_args(argv)
    if not args.execute_final_test_evaluation:
        print(
            "Refusing to start: final test evaluation was NOT explicitly "
            "requested (--execute-final-test-evaluation missing). "
            "No checkpoint was loaded and no test data was accessed."
        )
        return 2
    # Authorized path: preflight (incl. checkpoint SHA-256) -> durable
    # STARTED -> load/verify frozen checkpoint -> streaming evaluation ->
    # atomic reports -> read-back verification -> COMPLETED. Failures after
    # STARTED are persisted INTERRUPTED by the guard and reported here.
    try:
        payload = run_final_evaluation()
    except Exception as exc:  # noqa: BLE001 - CLI boundary reporting
        print(
            f"FINAL TEST EVALUATION FAILED: {type(exc).__name__}: {exc}"
        )
        return 1
    print(
        json.dumps(
            {
                "experiment": EXPECTED_EXPERIMENT,
                "accuracy": payload["accuracy"],
                "macro_f1": payload["macro_f1"],
                "log_loss": payload["log_loss"],
                "total_rows": payload["total_rows"],
                "status": "COMPLETED",
                "output_dir": str(DEFAULT_OUTPUT_DIR),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
