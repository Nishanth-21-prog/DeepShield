"""Safe preprocessing pipeline orchestrator (Phase 5.3 v1).

Coordinates preprocessing stages through one explicit, dry-run-first
CLI. In this version the ONLY executable stage is
``provision_working_copies`` (invoked through its own CLI, preserving
its allowlist/denylist/path-safety protections). Every other stage is
statically classified protected/blocked in the registry — protected
stages are never probed, stat'ed, or executed here, and there is no
override option. Full-pipeline orchestration (treat/normalize/fit and
upstream stages) requires separate future authorization because those
stages process protected final-test artifacts as written.

Execution model: stages run as subprocesses
(``sys.executable -m <module>``) with cwd pinned to the selected
project root, stop-on-first-failure, per-stage status reporting.
The runner is injectable for synthetic testing.

Work-directory handling is shared with the provisioning utility
(``provision_working_copies.normalize_work_dir``, Phase 5.4A):
relative ``--work-dir`` values are interpreted relative to the
canonical root (never the caller's cwd), any ``..`` component —
relative or absolute — is refused, and absolute paths without
``..`` are permitted subject to symlink/structure validation.
Normalization is lexical only; symlinks are never followed by it.

Python: CPython 3.14.10, Linux x86_64.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.preprocessing import provision_working_copies as prov

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = prov.MANIFEST_NAME

# Per-stage subprocess timeout (Phase 5.4B); overridable via
# --timeout-seconds. Applies to the default subprocess runner only;
# injected runners receive the same value through the seam.
DEFAULT_STAGE_TIMEOUT_SECONDS = 300.0

# Runner seam: (command, cwd, timeout_seconds) -> exit code.
Runner = Callable[["list[str]", Path, float], int]

SAFE = "safe"
PROTECTED = "protected"
BLOCKED_DEPENDENCY = "blocked-dependency"


@dataclass(frozen=True)
class StageSpec:
    name: str
    module: str
    classification: str  # SAFE | PROTECTED | BLOCKED_DEPENDENCY
    reason: str


# Static registry in pipeline order. Protected entries are metadata
# only: this orchestrator never stats or executes their paths.
STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        "clean_dataset",
        "src.preprocessing.clean_dataset",
        PROTECTED,
        "reads raw corpus containing all rows (incl. future test rows)",
    ),
    StageSpec(
        "conflict_analysis",
        "src.analysis.label_conflict_analysis",
        PROTECTED,
        "reads raw corpus containing all rows",
    ),
    StageSpec(
        "remove_conflicting_records",
        "src.preprocessing.remove_conflicting_records",
        PROTECTED,
        "reads/writes complete dataset containing test rows",
    ),
    StageSpec(
        "split_dataset",
        "src.preprocessing.split_dataset",
        PROTECTED,
        "creates the protected test split and assignments",
    ),
    StageSpec(
        "validate_splits",
        "src.analysis.validate_splits",
        PROTECTED,
        "reads complete dataset and all splits incl. test",
    ),
    StageSpec(
        "provision_working_copies",
        "src.preprocessing.provision_working_copies",
        SAFE,
        "provisions approved train/val copies only (Phase 5.2 utility)",
    ),
    StageSpec(
        "treat_invalid_values",
        "src.preprocessing.treat_invalid_values",
        PROTECTED,
        "processes test.csv in place",
    ),
    StageSpec(
        "normalize_attack_labels",
        "src.preprocessing.normalize_attack_labels",
        PROTECTED,
        "requires complete source dataset, assignments, and test.csv",
    ),
    StageSpec(
        "fit_preprocessing",
        "src.preprocessing.fit_preprocessing",
        PROTECTED,
        "transforms test.csv as written (CWD-relative base)",
    ),
    StageSpec(
        "calculate_class_weights",
        "src.preprocessing.calculate_class_weights",
        BLOCKED_DEPENDENCY,
        "train-only, but requires fit_preprocessing output (blocked)",
    ),
)

_STAGE_BY_NAME = {stage.name: stage for stage in STAGES}
SAFE_STAGES = tuple(s.name for s in STAGES if s.classification == SAFE)

_KNOWN_CLASSIFICATIONS = frozenset({SAFE, PROTECTED, BLOCKED_DEPENDENCY})
# Orchestrator v1 can execute exactly one module (through the fixed
# provisioning command below); any other SAFE module is a
# configuration error, never a dynamically constructed command.
_EXECUTABLE_STAGE_MODULES = frozenset(
    {"src.preprocessing.provision_working_copies"}
)


def _validate_stage_configuration(
    stages: tuple[StageSpec, ...] | None = None,
) -> list[str]:
    """Validate the static stage registry before any selection or
    execution (Phase 5.4B). Returns problems (empty when valid):
    duplicate/empty names, unknown classifications, empty modules,
    and SAFE stages whose module is not executable in v1."""
    if stages is None:
        stages = STAGES
    problems: list[str] = []
    seen: set[str] = set()
    for stage in stages:
        name = stage.name or ""
        if not name.strip():
            problems.append("stage with empty name")
        elif name in seen:
            problems.append(
                f"duplicate stage name: {prov.safe_log_path(name)}"
            )
        seen.add(name)
        if stage.classification not in _KNOWN_CLASSIFICATIONS:
            problems.append(
                f"stage {prov.safe_log_path(name)}: unknown "
                f"classification {prov.safe_log_path(stage.classification)}"
            )
        if not (stage.module or "").strip():
            problems.append(
                f"stage {prov.safe_log_path(name)}: empty module"
            )
        elif (
            stage.classification == SAFE
            and stage.module not in _EXECUTABLE_STAGE_MODULES
        ):
            problems.append(
                f"safe stage {prov.safe_log_path(name)}: module not "
                f"executable in orchestrator v1: "
                f"{prov.safe_log_path(stage.module)}"
            )
    return problems


def _default_runner(command: list[str], cwd: Path, timeout: float) -> int:
    return subprocess.run(
        command, cwd=str(cwd), check=False, timeout=timeout
    ).returncode


def _provision_command(
    root: Path,
    work_dir: Path,
    module: str = "src.preprocessing.provision_working_copies",
) -> list[str]:
    return [
        sys.executable,
        "-m",
        module,
        "--root",
        str(root),
        "--work-dir",
        str(work_dir),
        "--execute",
    ]


# Checks that preflight deliberately does NOT perform: they happen
# inside the provisioning subprocess at execution time (or describe
# the race window between preflight and execution).
_DEFERRED_CHECKS: tuple[str, ...] = (
    "staged-copy SHA-256 verification during provisioning",
    "no-clobber hard-link promotion and staging cleanup",
    "provisioning subprocess re-verification of sources, manifest, "
    "destinations and staging immediately before execution",
)


def _preflight_safe_stage(
    root: Path, work_dir: Path
) -> tuple[list[str], list[str], list[str]]:
    """Perform every safe-stage prerequisite check that can be done
    in-process without writes and without touching protected
    artifacts (Phase 5.4B). Returns ``(problems, performed,
    deferred)``: problems are refusal reasons; performed labels the
    checks actually run here; deferred labels checks left to the
    provisioning subprocess at execution.

    Checks run: work-dir symlink/structure validation; source-dir
    exclusion scan (entry *names* only via the provisioning helper —
    protected files are never statted/opened/hashed); manifest
    presence, symlink validation and anchor parsing (approved
    entries only); approved-source existence, readability, size and
    SHA-256 versus manifest anchors; destination symlink/structure/
    existing-destination checks; staging path checks. Symlink chains
    are validated (Phase 5.2 helpers) before any is_file()/lexists()
    call on the checked path, so nothing is ever followed."""
    problems: list[str] = []
    performed: list[str] = []

    performed.append("work-directory symlink-chain validation")
    work_problem = prov._work_symlink_problem(root, work_dir)
    # When the work-dir chain itself is refused (symlink/structure),
    # work-dependent destination/staging checks below are skipped:
    # lexists()/is_symlink() on those paths would follow the refused
    # ancestor. Source/manifest checks (under the canonical root)
    # still run and are unaffected.
    work_blocked = False
    if work_problem:
        problems.append(work_problem)
        work_blocked = True
    else:
        performed.append("work-directory structure validation")
        structure_problem = prov._work_structure_problem(root, work_dir)
        if structure_problem:
            problems.append(f"invalid work directory: {structure_problem}")
            work_blocked = True

    performed.append(
        "source-directory exclusion scan (entry names only; "
        "protected files not opened)"
    )
    try:
        _unknown, scan_errors = prov._unknown_names(root)
    except (OSError, ValueError) as exc:
        problems.append(
            f"exclusion scan failed: {prov.safe_log_path(exc)}"
        )
    else:
        for error in scan_errors:
            problems.append(f"exclusion scan failed: {error}")

    performed.append("manifest presence and symlink validation")
    anchors: dict[str, tuple[int, str]] | None = None
    manifest_bad = prov._symlink_in_chain(root, (MANIFEST_NAME,))
    if manifest_bad is not None:
        problems.append(
            f"symlinked manifest refused: {prov.safe_log_path(manifest_bad)}"
        )
    elif not (root / MANIFEST_NAME).is_file():
        problems.append(f"missing manifest: {MANIFEST_NAME}")
    else:
        approved = {entry.source_rel for entry in prov.ALLOWLIST}
        try:
            anchors = prov.load_manifest_anchors(
                root / MANIFEST_NAME, approved
            )
        except (ValueError, UnicodeError, csv.Error) as exc:
            problems.append(f"invalid manifest: {prov.safe_log_path(exc)}")
        except OSError as exc:
            problems.append(f"unreadable manifest: {prov.safe_log_path(exc)}")
        else:
            performed.append(
                "manifest parsing and approved-entry anchor validation"
            )

    def check_destination(entry: prov.ProvisionEntry) -> None:
        if work_blocked:
            return
        dest_problem = prov._dest_symlink_problem(work_dir, entry.dest_rel)
        if dest_problem:
            problems.append(f"{entry.dest_rel}: {dest_problem}")
        else:
            parent_problem = prov._dest_parent_structure_problem(
                work_dir, entry.dest_rel
            )
            if parent_problem:
                problems.append(
                    f"{entry.dest_rel}: invalid destination parent: "
                    f"{parent_problem}"
                )
            elif os.path.lexists(work_dir / entry.dest_rel):
                problems.append(
                    f"destination already exists (refusing): "
                    f"{entry.dest_rel}"
                )

    if anchors is not None:
        performed.append(
            "approved-source existence, readability, size and "
            "SHA-256 versus manifest anchors"
        )
        try:
            plan = prov._build_plan(root, work_dir, anchors)
        except (OSError, ValueError) as exc:
            problems.append(
                f"cannot inspect approved sources: {prov.safe_log_path(exc)}"
            )
        else:
            for item in plan:
                label = item.entry.source_rel
                if item.source_symlink_problem:
                    problems.append(
                        f"{label}: {item.source_symlink_problem}"
                    )
                elif item.source_error:
                    problems.append(f"{label}: {item.source_error}")
                elif not item.source.is_file():
                    problems.append(f"missing approved source: {label}")
                elif item.anchor_sha256 is None:
                    problems.append(
                        f"no manifest anchor for approved source: {label}"
                    )
                elif item.source_sha256 != item.anchor_sha256 or (
                    item.source_size != item.anchor_size
                ):
                    problems.append(
                        "approved source hash/size mismatch vs "
                        f"manifest: {label}"
                    )
                check_destination(item.entry)
    else:
        # Manifest unavailable/invalid: still report basic approved
        # source existence and destination problems (hash/anchor
        # verification above was not performed).
        for entry in prov.ALLOWLIST:
            source_bad = prov._symlink_in_chain(
                root, Path(entry.source_rel).parts
            )
            if source_bad is not None:
                problems.append(
                    f"{entry.source_rel}: symlinked source path "
                    f"component refused: {prov.safe_log_path(source_bad)}"
                )
            elif not (root / entry.source_rel).is_file():
                problems.append(
                    f"missing approved source: {entry.source_rel}"
                )
            check_destination(entry)

    performed.append("staging path validation")
    staging = work_dir / prov.STAGING_NAME
    if not work_blocked and staging.is_symlink():
        problems.append(
            f"staging path is a symlink (refused): "
            f"{prov.safe_log_path(staging)}"
        )
    elif not work_blocked and os.path.lexists(staging):
        problems.append(
            "staging directory already exists "
            f"(inspect before removing): {prov.safe_log_path(staging)}"
        )

    return problems, performed, list(_DEFERRED_CHECKS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "DeepShield preprocessing orchestrator (v1: safe "
            "train/val provisioning only; dry-run by default)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan only; execute nothing (default).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Execute the selected safe stage(s).",
    )
    parser.add_argument(
        "--only",
        metavar="STAGE",
        default=None,
        help=(
            "Run only this registered safe stage "
            f"(available: {', '.join(SAFE_STAGES)})."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root (default: derived from this file).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help=(
            "Working-copy directory (default: "
            "<root>/data/processed/deepshield_work; relative paths are "
            "root-relative and any '..' component is refused)."
        ),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_STAGE_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Per-stage subprocess timeout in seconds "
            f"(default: {DEFAULT_STAGE_TIMEOUT_SECONDS:g}; must be "
            "positive and finite)."
        ),
    )
    return parser


def main(
    argv: list[str] | None = None, *, runner: Runner | None = None
) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = Path(args.root).resolve()
    except (OSError, RuntimeError) as exc:
        print(
            "REFUSED: cannot canonicalize root path: "
            f"{prov.safe_log_path(exc)}"
        )
        return 2
    try:
        # Shared Phase 5.4A policy: relative paths are root-relative
        # (never caller-cwd-relative), any '..' component is refused,
        # and normalization never follows symlinks — so preflight here
        # and the subprocess (cwd=root) interpret the identical path.
        work_dir = prov.normalize_work_dir(root, args.work_dir)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: {prov.safe_log_path(exc)}")
        return 2
    timeout = args.timeout_seconds
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        print(
            "REFUSED: --timeout-seconds must be a positive finite "
            f"number: {prov.safe_log_path(timeout)}"
        )
        return 2
    run = runner if runner is not None else _default_runner
    mode = "EXECUTE" if args.execute else "DRY-RUN"

    print(f"DeepShield preprocessing pipeline ({mode}, orchestrator v1)")
    print(f"  root: {prov.safe_log_path(root)}")
    print(f"  work-dir: {prov.safe_log_path(work_dir)}")

    config_problems = _validate_stage_configuration()
    if config_problems:
        print("REFUSED: invalid stage configuration:")
        for problem in config_problems:
            print(f"  - {prov.safe_log_path(problem)}")
        return 2

    if args.only is not None:
        stage = _STAGE_BY_NAME.get(args.only)
        if stage is None:
            print(
                "REFUSED: unknown stage: "
                f"{prov.safe_log_path(args.only)}"
            )
            return 2
        if stage.classification != SAFE:
            print(
                f"REFUSED: stage {stage.name} is {stage.classification} "
                f"({stage.reason}); no override exists in orchestrator v1"
            )
            return 2
        selected = [stage]
    else:
        selected = [s for s in STAGES if s.classification == SAFE]

    if not selected:
        print(
            "REFUSED: empty safe-stage selection (no safe stage "
            "selected or executed)"
        )
        return 2

    for stage in STAGES:
        if stage.classification == SAFE:
            marker = "SELECTED" if stage in selected else "SAFE (not selected)"
            print(f"  [{marker}] {stage.name}: {stage.reason}")
        else:
            print(
                f"  [BLOCKED-{stage.classification.upper()}] {stage.name}: "
                f"{stage.reason}"
            )

    try:
        problems, performed, deferred = _preflight_safe_stage(
            root, work_dir
        )
    except (OSError, ValueError) as exc:
        print(
            "PREFLIGHT REFUSED (nothing executed): "
            f"{prov.safe_log_path(exc)}"
        )
        return 2
    if problems:
        print("PREFLIGHT REFUSED (nothing executed):")
        for problem in problems:
            print(f"  - {problem}")
        return 2

    if not args.execute:
        print("CHECKS PERFORMED (dry-run preflight):")
        for check in performed:
            print(f"  - {check}")
        print("DEFERRED UNTIL --execute:")
        for check in deferred:
            print(f"  - {check}")
        print(
            "DRY RUN — nothing executed, no subprocess invoked, and "
            "no files or directories created. A passing dry-run does "
            "not guarantee that execution will succeed; deferred "
            "checks run only during --execute."
        )
        return 0

    print("PREFLIGHT CHECKS PERFORMED:")
    for check in performed:
        print(f"  - {check}")
    print("DEFERRED TO PROVISIONING SUBPROCESS (re-verified at execution):")
    for check in deferred:
        print(f"  - {check}")

    for stage in selected:
        command = _provision_command(root, work_dir, stage.module)
        print(
            f"RUN {stage.name}: {prov.safe_log_path(' '.join(command))} "
            f"(cwd={prov.safe_log_path(root)})"
        )
        try:
            code = run(command, root, timeout)
        except subprocess.TimeoutExpired:
            print(
                f"  FAIL {stage.name}: timed out after "
                f"{timeout:g} seconds (exit 1)"
            )
            print("Stopping on first failure; no further stages executed.")
            return 1
        except Exception as exc:  # ordinary errors -> controlled failure
            print(
                f"  FAIL {stage.name}: runner error: "
                f"{prov.safe_log_path(exc)} (exit 1)"
            )
            return 1
        if isinstance(code, bool) or not isinstance(code, int):
            print(
                f"  FAIL {stage.name}: runner returned non-integer exit "
                f"code: {prov.safe_log_path(code)} (exit 1)"
            )
            return 1
        if code != 0:
            print(f"  FAIL {stage.name}: exit code {code}")
            print("Stopping on first failure; no further stages executed.")
            return code
        print(f"  PASS {stage.name}: exit code 0")
    print("PIPELINE PASSED: selected safe stage(s) completed.")
    print("Protected stages were not accessed or executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["STAGES", "SAFE_STAGES", "StageSpec", "build_parser", "main"]
