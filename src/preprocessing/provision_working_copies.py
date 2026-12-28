"""Safe training/validation working-copy provisioning (Phase 5.2).

Provisions ONLY the approved training/validation artifacts and split
reports into ``data/processed/deepshield_work/`` (the manual step that
previously had no script). Protected final-test artifacts are
hard-excluded by a default-deny allowlist/denylist: this utility never
opens, hashes, copies, or parses them, and no CLI option can include
them. Full preprocessing (treat/normalize/fit) still requires those
protected inputs and remains restricted; this utility does not claim
full-pipeline reproducibility.

Safety: symlinks in source/destination/staging/manifest path chains
are refused before any access; promotion uses hard-link creation
(``os.link``) so an existing destination — including a dangling
symlink or a file created concurrently — is never overwritten, and a
destination created by a successful link is recorded as promoted even
if the subsequent staging unlink fails. Verification (--verify-only)
is intended immediately after provisioning, *before* any downstream
preprocessing transforms the copies.

Work-directory policy (Phase 5.4A, shared with the pipeline
orchestrator): a relative ``--work-dir`` is interpreted relative to
the canonical root (never the caller's cwd); ANY ``..`` component —
relative or absolute — is refused; absolute paths without ``..`` are
permitted, including outside the root, subject to the symlink and
directory-structure validation below. Normalization is purely lexical
(no ``resolve()``/symlink following and no ``~`` expansion); the root
itself is canonicalized in ``main`` before normalization. Staging
directories are created with restrictive permissions (mode 0o700,
subject to platform support).

Python: CPython 3.14.10, Linux x86_64 (matches the locked environment).
Modes: dry-run by default; --execute required for writes; --verify-only
for read-only verification of already-provisioned copies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = PROJECT_ROOT / "data/processed/deepshield_work"
MANIFEST_NAME = "HISTORICAL_PRESERVATION_MANIFEST.csv"
STAGING_NAME = ".provision_staging"
CHUNK_SIZE = 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class ProvisionEntry:
    """One allowlisted source -> destination mapping (paths relative
    to the repository root for sources, to the work dir for dests)."""

    source_rel: str
    dest_rel: str


# Approved training/validation artifacts and split-report metadata only.
ALLOWLIST: tuple[ProvisionEntry, ...] = (
    ProvisionEntry("data/processed/splits/train.csv", "train.csv"),
    ProvisionEntry("data/processed/splits/val.csv", "val.csv"),
    ProvisionEntry(
        "reports/splits/split_report.md", "reports/splits/split_report.md"
    ),
    ProvisionEntry(
        "reports/splits/split_metadata.json",
        "reports/splits/split_metadata.json",
    ),
    ProvisionEntry(
        "reports/splits/split_class_distribution.csv",
        "reports/splits/split_class_distribution.csv",
    ),
)

# Protected artifacts: never opened, hashed, copied, or parsed here.
# Rationale: test.csv contains frozen final test rows;
# split_assignments.npz holds row-level assignments for all rows;
# conflict_free_dataset.csv is the complete dataset containing them.
DENYLIST: tuple[str, ...] = (
    "data/processed/splits/test.csv",
    "data/processed/splits/split_assignments.npz",
    "data/processed/conflict_free_dataset.csv",
)


def validate_allowlist_denylist() -> None:
    """Runtime defense-in-depth: ALLOWLIST and DENYLIST must be disjoint.

    Raises AssertionError listing any overlap. Called at import time
    and again at the start of ``main`` (fail-closed refusal there).
    """
    denied = set(DENYLIST)
    source_overlap = sorted({e.source_rel for e in ALLOWLIST} & denied)
    dest_overlap = sorted({e.dest_rel for e in ALLOWLIST} & denied)
    if source_overlap or dest_overlap:
        raise AssertionError(
            "ALLOWLIST and DENYLIST overlap: "
            f"sources={source_overlap} destinations={dest_overlap}"
        )


validate_allowlist_denylist()


def safe_log_path(value: object) -> str:
    """Single-line representation of a path/message for logging.

    Newline and other control characters are escaped so a crafted
    path or filename cannot forge additional log lines, while normal
    printable paths are preserved verbatim for diagnosis.
    """
    pieces: list[str] = []
    for char in str(value):
        if char == "\n":
            pieces.append("\\n")
        elif char == "\r":
            pieces.append("\\r")
        elif char == "\t":
            pieces.append("\\t")
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            pieces.append(f"\\x{ord(char):02x}")
        else:
            pieces.append(char)
    return "".join(pieces)


# Source directories scanned (names only) for unknown default-deny files.
SOURCE_DIRS: dict[str, set[str]] = {
    "data/processed/splits": {
        "train.csv",
        "val.csv",
        "test.csv",
        "split_assignments.npz",
    },
    "reports/splits": {
        "split_report.md",
        "split_metadata.json",
        "split_class_distribution.csv",
    },
}


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 (never parses file contents)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(source: Path, destination: Path) -> None:
    """Copy seam (kept module-level for synthetic fault-injection tests).

    No-clobber/no-follow staging copy: the destination is created with
    O_EXCL (and O_NOFOLLOW where available) so a pre-existing or
    concurrently planted staged path — including a symlink — is never
    truncated or followed, and a symlinked source (planted after the
    plan-time symlink check) is refused instead of followed. A fresh
    staging tree makes the legitimately-expected state "destination
    does not exist", so O_EXCL cannot reject a valid copy. Staged-file
    hash verification afterwards remains the integrity check."""
    source_flags = os.O_RDONLY
    dest_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        source_flags |= os.O_NOFOLLOW
        dest_flags |= os.O_NOFOLLOW
    source_fd = os.open(source, source_flags)
    try:
        dest_fd = os.open(destination, dest_flags, 0o666)
    except BaseException:
        os.close(source_fd)
        raise
    with os.fdopen(source_fd, "rb") as source_handle, os.fdopen(
        dest_fd, "wb"
    ) as dest_handle:
        shutil.copyfileobj(source_handle, dest_handle, length=CHUNK_SIZE)


def load_manifest_anchors(
    manifest_path: Path, approved: set[str] | frozenset[str]
) -> dict[str, tuple[int, str]]:
    """Return {relative_path: (size_bytes, sha256)} for APPROVED entries only.

    Non-approved rows (including protected artifacts) are skipped
    without inspecting their size/digest fields. Raises ValueError on
    a duplicate approved entry, an invalid size, or a malformed
    SHA-256 digest among approved entries. The caller must validate
    the manifest path (no symlinks) before calling this.
    """
    anchors: dict[str, tuple[int, str]] = {}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        for required in ("relative_path", "size_bytes", "sha256"):
            if required not in fields:
                raise ValueError(f"manifest missing column: {required}")
        for row in reader:
            rel = (row.get("relative_path") or "").strip()
            if rel not in approved:
                continue
            if rel in anchors:
                raise ValueError(
                    f"duplicate manifest entry for approved file: {rel}"
                )
            raw_size = (row.get("size_bytes") or "").strip()
            try:
                size = int(raw_size)
            except ValueError as exc:
                raise ValueError(
                    f"invalid manifest size for {rel}: {raw_size!r}"
                ) from exc
            if size < 0:
                raise ValueError(f"invalid manifest size for {rel}: {size}")
            digest = (row.get("sha256") or "").strip()
            if not _SHA256_RE.fullmatch(digest):
                raise ValueError(f"malformed SHA-256 for {rel}: {digest!r}")
            anchors[rel] = (size, digest.lower())
    return anchors


def _symlink_in_chain(base: Path, rel_parts: tuple[str, ...]) -> Path | None:
    """Return the first symlinked component at/under base, if any."""
    current = base
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            return current
    return None


def _source_symlink_problem(root: Path, source_rel: str) -> str | None:
    bad = _symlink_in_chain(root, Path(source_rel).parts)
    return (
        f"symlinked source path component refused: {safe_log_path(bad)}"
        if bad
        else None
    )


def _dest_symlink_problem(work_dir: Path, dest_rel: str) -> str | None:
    if work_dir.is_symlink():
        return f"work directory is a symlink (refused): {safe_log_path(work_dir)}"
    bad = _symlink_in_chain(work_dir, Path(dest_rel).parts)
    return (
        f"symlinked destination path component refused: {safe_log_path(bad)}"
        if bad
        else None
    )


def _work_symlink_problem(root: Path, work_dir: Path) -> str | None:
    """Complete work-dir ancestor check used by both execute preflight
    and verify-only. Inside the root: every component relative to the
    canonical root. Outside the root: every existing component from
    the filesystem anchor through the complete work-dir path."""
    if work_dir.is_symlink():
        return f"work directory is a symlink (refused): {safe_log_path(work_dir)}"
    try:
        rel = work_dir.relative_to(root)
    except ValueError:
        absolute = work_dir.absolute()
        bad = _symlink_in_chain(Path(absolute.anchor), absolute.parts[1:])
        return (
            f"symlinked work-directory path component refused: {safe_log_path(bad)}"
            if bad
            else None
        )
    bad = _symlink_in_chain(root, rel.parts)
    return (
        f"symlinked work-directory path component refused: {safe_log_path(bad)}"
        if bad
        else None
    )


def normalize_work_dir(root: Path, work_dir: Path | None) -> Path:
    """Return the effective work directory under the shared Phase 5.4A
    policy (see module docstring). ``root`` must already be the
    canonical root. Raises ValueError on any ``..`` traversal.

    Normalization is purely lexical: no ``resolve()`` (symlinks are
    never followed here; they are refused later by the symlink and
    structure checks on the returned path) and no ``~`` expansion.
    """
    if work_dir is None:
        return root / "data/processed/deepshield_work"
    candidate = Path(work_dir)
    if ".." in candidate.parts:
        raise ValueError(
            "--work-dir with '..' traversal refused: "
            f"{safe_log_path(candidate)}"
        )
    if candidate.is_absolute():
        return candidate
    return root / candidate


def _component_structure_problem(
    base: Path, rel_parts: tuple[str, ...]
) -> str | None:
    """First existing component at/under ``base`` that cannot be a
    directory on the way to a target: a symlinked component, or an
    existing non-directory (e.g. regular file). Nonexistent trailing
    components are fine (they will be created component-by-component).
    Symlink problems are normally reported by the symlink helpers
    first; this keeps the structural check self-contained."""
    current = base
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            return f"symlinked path component refused: {safe_log_path(current)}"
        if os.path.lexists(current) and not current.is_dir():
            return f"path component is not a directory: {safe_log_path(current)}"
    return None


def _work_structure_problem(root: Path, work_dir: Path) -> str | None:
    """Directory-structure counterpart of ``_work_symlink_problem``:
    inside the root, every component relative to the canonical root;
    outside, every component from the filesystem anchor. Detects an
    existing regular file (or other non-directory) anywhere the work
    directory itself or its parents must be a directory."""
    try:
        rel = work_dir.relative_to(root)
    except ValueError:
        absolute = work_dir.absolute()
        return _component_structure_problem(
            Path(absolute.anchor), absolute.parts[1:]
        )
    return _component_structure_problem(root, rel.parts)


def _dest_parent_structure_problem(
    work_dir: Path, dest_rel: str
) -> str | None:
    """Non-directory component on the destination's parent chain
    under the work dir (e.g. ``<work>/reports`` existing as a file)."""
    parent_parts = Path(dest_rel).parts[:-1]
    if not parent_parts:
        return None
    return _component_structure_problem(work_dir, parent_parts)


def _create_directory_chain(path: Path, *, final_mode: int | None = None) -> None:
    """Create ``path`` component-by-component from its anchor (or from
    ``.`` for a relative path), refusing any symlinked component and
    any existing non-directory component. Never uses ``parents=True``,
    so creation cannot silently traverse an unchecked ancestor.
    ``final_mode`` (when given) is passed to ``mkdir`` only when
    creating the final component. Raises ValueError on refusal;
    ``mkdir`` OSErrors propagate to the caller's controlled handling.
    """
    if path.is_absolute():
        current = Path(path.anchor)
        parts = path.parts[1:]
    else:
        current = Path(".")
        parts = path.parts
    for index, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            raise ValueError(
                f"symlinked path component refused: {safe_log_path(current)}"
            )
        if os.path.lexists(current):
            if not current.is_dir():
                raise ValueError(
                    "path component is not a directory: "
                    f"{safe_log_path(current)}"
                )
            continue
        if index == len(parts) - 1 and final_mode is not None:
            current.mkdir(mode=final_mode)
        else:
            current.mkdir()
        if current.is_symlink() or not current.is_dir():
            raise ValueError(
                f"path component is not a directory: {safe_log_path(current)}"
            )


def _ensure_safe_dir(
    work_dir: Path, target: Path, *, mode: int | None = None
) -> None:
    """Create target (at/under work_dir) component-by-component,
    refusing any symlinked or non-directory component encountered
    before creation. The work-dir chain itself (including ancestors
    above the work dir) is created/validated component-by-component
    via ``_create_directory_chain`` — no recursive ``parents=True``
    creation anywhere. ``mode`` applies only when creating the final
    target component (used for the staging directory)."""
    if work_dir.is_symlink():
        raise ValueError(
            f"work directory is a symlink (refused): {safe_log_path(work_dir)}"
        )
    rel = target.relative_to(work_dir)
    _create_directory_chain(work_dir)
    current = work_dir
    for index, part in enumerate(rel.parts):
        current = current / part
        if current.is_symlink():
            raise ValueError(
                f"symlinked path component refused: {safe_log_path(current)}"
            )
        if os.path.lexists(current):
            if not current.is_dir():
                raise ValueError(
                    "path component is not a directory: "
                    f"{safe_log_path(current)}"
                )
            continue
        if index == len(rel.parts) - 1 and mode is not None:
            current.mkdir(mode=mode)
        else:
            current.mkdir()
        if current.is_symlink() or not current.is_dir():
            raise ValueError(
                f"path component is not a directory: {safe_log_path(current)}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Provision approved training/validation working copies "
            "(dry-run by default; protected test artifacts excluded)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the plan only; write nothing (default).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Actually provision the allowlisted files (refuses overwrites).",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only verification of sources and provisioned copies.",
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
    return parser


def _unknown_names(root: Path) -> tuple[list[str], list[str]]:
    """(unknown filenames, scan errors) for source dirs (names only).
    Every component from the canonical root is checked first; symlinked
    directories are never descended. OSError while scanning a directory
    is collected as a scan error (fail-closed in main) rather than
    raising or being silently ignored."""
    unknown: list[str] = []
    errors: list[str] = []
    for rel_dir, expected in SOURCE_DIRS.items():
        try:
            if _symlink_in_chain(root, Path(rel_dir).parts):
                continue
            directory = root / rel_dir
            if directory.is_symlink() or not directory.is_dir():
                continue
            children = sorted(directory.iterdir())
        except OSError as exc:
            errors.append(f"cannot scan {rel_dir}: {safe_log_path(exc)}")
            continue
        for child in children:
            if child.name not in expected:
                unknown.append(f"{rel_dir}/{child.name}")
    return unknown, errors


@dataclass
class _PlanEntry:
    entry: ProvisionEntry
    source: Path
    destination: Path
    source_size: int | None
    source_sha256: str | None
    anchor_size: int | None
    anchor_sha256: str | None
    source_symlink_problem: str | None
    source_error: str | None


def _inspect_source(
    source: Path,
) -> tuple[int | None, str | None, str | None]:
    """(size, sha256, error) for an approved source; OSError -> error
    string instead of raising."""
    try:
        if not source.is_file():
            return None, None, None
        return source.stat().st_size, sha256_file(source), None
    except OSError as exc:
        return (
            None,
            None,
            f"unreadable source: {safe_log_path(source)} ({safe_log_path(exc)})",
        )


def _build_plan(
    root: Path, work_dir: Path, anchors: dict[str, tuple[int, str]]
) -> list[_PlanEntry]:
    plan: list[_PlanEntry] = []
    for entry in ALLOWLIST:
        source = root / entry.source_rel
        anchor = anchors.get(entry.source_rel)
        symlink_problem = _source_symlink_problem(root, entry.source_rel)
        if symlink_problem is None:
            size, digest, error = _inspect_source(source)
        else:
            size, digest, error = None, None, None
        plan.append(
            _PlanEntry(
                entry=entry,
                source=source,
                destination=work_dir / entry.dest_rel,
                source_size=size,
                source_sha256=digest,
                anchor_size=anchor[0] if anchor else None,
                anchor_sha256=anchor[1] if anchor else None,
                source_symlink_problem=symlink_problem,
                source_error=error,
            )
        )
    return plan


def _preflight_problems(
    root: Path,
    work_dir: Path,
    plan: list[_PlanEntry],
    staging: Path,
    *,
    check_destinations: bool,
) -> list[str]:
    problems: list[str] = []
    work_problem = _work_symlink_problem(root, work_dir)
    # When the work-dir chain itself is refused (symlink/structure),
    # destination/staging filesystem checks below are skipped entirely:
    # lexists()/is_file() on those paths would follow the refused
    # ancestor. Source checks (under the canonical root) still run.
    work_blocked = False
    if work_problem:
        problems.append(work_problem)
        work_blocked = True
    elif check_destinations:
        structure_problem = _work_structure_problem(root, work_dir)
        if structure_problem:
            problems.append(
                f"invalid work directory: {structure_problem}"
            )
            work_blocked = True
    for item in plan:
        label = item.entry.source_rel
        if item.source_symlink_problem:
            problems.append(f"{label}: {item.source_symlink_problem}")
            continue
        if item.source_error:
            problems.append(f"{label}: {item.source_error}")
            continue
        if not item.source.is_file():
            problems.append(f"missing source: {label}")
            continue
        if item.anchor_sha256 is None:
            problems.append(f"no manifest anchor for source: {label}")
        elif item.source_sha256 != item.anchor_sha256 or (
            item.source_size != item.anchor_size
        ):
            problems.append(f"source hash/size mismatch vs manifest: {label}")
        if check_destinations and not work_blocked:
            dest_problem = _dest_symlink_problem(work_dir, item.entry.dest_rel)
            if dest_problem:
                problems.append(f"{item.entry.dest_rel}: {dest_problem}")
            else:
                parent_problem = _dest_parent_structure_problem(
                    work_dir, item.entry.dest_rel
                )
                if parent_problem:
                    problems.append(
                        f"{item.entry.dest_rel}: invalid destination "
                        f"parent: {parent_problem}"
                    )
                elif os.path.lexists(item.destination):
                    problems.append(
                        "destination already exists (refusing to overwrite): "
                        f"{item.entry.dest_rel}"
                    )
    if check_destinations and not work_blocked and staging.is_symlink():
        problems.append(
            f"staging path is a symlink (refused): {safe_log_path(staging)}"
        )
    elif check_destinations and not work_blocked and os.path.lexists(staging):
        problems.append(
            "staging directory already exists (inspect before removing): "
            f"{safe_log_path(staging)}"
        )
    return problems


def _report_exclusions(root: Path) -> list[str]:
    """Print exclusion report; return scan errors (fail-closed)."""
    for rel in DENYLIST:
        print(f"  [EXCLUDED-PROTECTED] {rel} — not accessed")
    unknown, errors = _unknown_names(root)
    for rel in unknown:
        print(
            f"  [EXCLUDED-UNKNOWN] {safe_log_path(rel)}"
            " — default-deny; not accessed"
        )
    for error in errors:
        print(f"  [SCAN-ERROR] {safe_log_path(error)}")
    return errors


def _run_verify_only(
    root: Path, work_dir: Path, plan: list[_PlanEntry]
) -> int:
    failures: list[str] = []
    work_problem = _work_symlink_problem(root, work_dir)
    if work_problem:
        failures.append(work_problem)
    for item in plan:
        label = item.entry.source_rel
        if item.source_symlink_problem:
            failures.append(f"{label}: {item.source_symlink_problem}")
            continue
        if item.source_error:
            failures.append(f"{label}: {item.source_error}")
            continue
        if not item.source.is_file():
            failures.append(f"{label}: source missing")
            continue
        if item.source_sha256 != item.anchor_sha256 or (
            item.source_size != item.anchor_size
        ):
            failures.append(f"{label}: source differs from manifest anchor")
            continue
        if work_problem:
            # Refused work chain (e.g. symlinked ancestor): never stat
            # or hash destinations through it. The work problem above
            # already fails verification.
            continue
        dest_problem = _dest_symlink_problem(work_dir, item.entry.dest_rel)
        if dest_problem:
            failures.append(f"{label}: {dest_problem}")
            continue
        if not item.destination.is_file():
            failures.append(f"{label}: destination missing (not provisioned)")
            continue
        try:
            dest_size = item.destination.stat().st_size
            dest_sha = sha256_file(item.destination)
        except OSError as exc:
            failures.append(
                f"{label}: unreadable destination ({safe_log_path(exc)})"
            )
            continue
        if dest_size != item.source_size or dest_sha != item.source_sha256:
            failures.append(
                f"{label}: destination differs from source "
                "(verification is intended before downstream preprocessing "
                "transforms the copies; transformed copies will differ)"
            )
    if failures:
        print("VERIFY-ONLY FAILED:")
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print(
        f"VERIFY-ONLY PASSED: {len(plan)} approved files match manifest "
        "anchors and provisioned copies (pre-transform state)."
    )
    return 0


def _link_no_clobber(staged: Path, destination: Path) -> None:
    """Create destination via hard link without overwriting anything.
    Raises FileExistsError if the destination exists in any form,
    including a dangling symlink. Caller records promotion immediately
    after this returns, *before* unlinking the staged file."""
    if os.path.lexists(destination):
        raise FileExistsError(
            f"destination already exists: {safe_log_path(destination)}"
        )
    os.link(staged, destination)


def _run_execute(work_dir: Path, plan: list[_PlanEntry], staging: Path) -> int:
    print("EXECUTE: staging approved files...")
    promoted: list[str] = []
    cleanup_failures: list[str] = []
    try:
        if os.path.lexists(staging):
            raise FileExistsError(
                f"staging already exists: {safe_log_path(staging)}"
            )
        _ensure_safe_dir(work_dir, staging, mode=0o700)
        for item in plan:
            staged = staging / item.entry.dest_rel
            _ensure_safe_dir(work_dir, staged.parent)
            _copy_file(item.source, staged)
            if sha256_file(staged) != item.source_sha256:
                raise ValueError(
                    f"staged hash mismatch for {item.entry.dest_rel}"
                )
    except (OSError, ValueError) as exc:
        remaining = [
            item.entry.dest_rel
            for item in plan
            if item.entry.dest_rel not in promoted
        ]
        print(f"PROVISIONING FAILED during staging: {safe_log_path(exc)}")
        print(f"  promoted ({len(promoted)}): {promoted}")
        print(f"  not promoted ({len(remaining)}): {remaining}")
        print(
            "  Multi-file promotion is NOT atomic; staging preserved at "
            f"{safe_log_path(staging)} for inspection."
        )
        return 2

    print("EXECUTE: all staged hashes verified; promoting (no-clobber)...")
    try:
        for item in plan:
            _ensure_safe_dir(work_dir, item.destination.parent)
            staged = staging / item.entry.dest_rel
            _link_no_clobber(staged, item.destination)
            # Record promotion immediately: the destination now exists
            # even if unlinking the staged file fails below.
            promoted.append(item.entry.dest_rel)
            try:
                os.unlink(staged)
            except OSError as exc:
                cleanup_failures.append(
                    f"{item.entry.dest_rel}: {safe_log_path(exc)}"
                )
    except (OSError, ValueError) as exc:
        remaining = [
            item.entry.dest_rel
            for item in plan
            if item.entry.dest_rel not in promoted
        ]
        print(f"PROVISIONING FAILED during promotion: {safe_log_path(exc)}")
        print(f"  promoted ({len(promoted)}): {promoted}")
        print(f"  not promoted ({len(remaining)}): {remaining}")
        if cleanup_failures:
            print(f"  staging cleanup failures: {cleanup_failures}")
        print(
            "  Multi-file promotion is NOT atomic; staging preserved at "
            f"{safe_log_path(staging)} for inspection."
        )
        return 2

    if cleanup_failures:
        print("PROVISIONING COMPLETE WITH STAGING CLEANUP FAILURES")
        print(f"  promoted ({len(promoted)}): {promoted}")
        print(f"  staging cleanup failures: {cleanup_failures}")
        print(f"  staging preserved at {safe_log_path(staging)} for manual inspection.")
        return 2

    try:
        shutil.rmtree(staging)
    except OSError as exc:
        print("PROVISIONING COMPLETE WITH LEFTOVER STAGING")
        print(f"  promoted ({len(promoted)}): {promoted}")
        print(f"  staging cleanup failed: {safe_log_path(exc)}")
        print(f"  staging preserved at {safe_log_path(staging)} for manual inspection.")
        return 2

    print(f"EXECUTE PASSED: provisioned {len(promoted)} approved files.")
    print("Protected artifacts were not accessed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_allowlist_denylist()
    except AssertionError as exc:
        print(f"REFUSED: {safe_log_path(exc)}")
        return 2
    try:
        root = Path(args.root).resolve()
    except (OSError, RuntimeError) as exc:
        print(f"REFUSED: cannot canonicalize root path: {safe_log_path(exc)}")
        return 2
    try:
        work_dir = normalize_work_dir(root, args.work_dir)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: {safe_log_path(exc)}")
        return 2
    manifest_path = root / MANIFEST_NAME
    staging = work_dir / STAGING_NAME

    mode = "EXECUTE" if args.execute else (
        "VERIFY-ONLY" if args.verify_only else "DRY-RUN"
    )
    print(f"DeepShield provisioning plan ({mode} — scope: train/val only)")
    print(f"  root: {safe_log_path(root)}")
    print(f"  work-dir: {safe_log_path(work_dir)}")
    try:
        scan_errors = _report_exclusions(root)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: exclusion scan failed (fail-closed): {safe_log_path(exc)}")
        return 2
    if scan_errors:
        print("REFUSED: exclusion scan failed (fail-closed):")
        for error in scan_errors:
            print(f"  - {safe_log_path(error)}")
        return 2

    # Validate the manifest path (file and parent components under the
    # canonical root) BEFORE opening it; refuse symlinked paths.
    manifest_bad = _symlink_in_chain(root, (MANIFEST_NAME,))
    if manifest_bad is not None or manifest_path.is_symlink():
        print(
            "REFUSED: symlinked manifest path refused: "
            f"{safe_log_path(manifest_path)}"
        )
        return 2
    if not manifest_path.is_file():
        print(f"REFUSED: manifest not found: {safe_log_path(manifest_path)}")
        return 2
    approved = {entry.source_rel for entry in ALLOWLIST}
    try:
        anchors = load_manifest_anchors(manifest_path, approved)
    except (ValueError, UnicodeError, csv.Error) as exc:
        print(f"REFUSED: invalid manifest: {safe_log_path(exc)}")
        return 2
    except OSError as exc:
        print(f"REFUSED: unreadable manifest: {safe_log_path(exc)}")
        return 2
    try:
        plan = _build_plan(root, work_dir, anchors)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: cannot inspect approved sources: {safe_log_path(exc)}")
        return 2

    if args.verify_only:
        try:
            return _run_verify_only(root, work_dir, plan)
        except (OSError, ValueError) as exc:
            print(f"VERIFY-ONLY FAILED: {safe_log_path(exc)}")
            return 1

    try:
        problems = _preflight_problems(
            root, work_dir, plan, staging, check_destinations=True
        )
    except (OSError, ValueError) as exc:
        print(
            "PREFLIGHT REFUSED (nothing written): "
            f"{safe_log_path(exc)}"
        )
        return 2
    for item in plan:
        state = "REFUSE" if any(
            item.entry.dest_rel in problem or item.entry.source_rel in problem
            for problem in problems
        ) else "COPY"
        print(
            f"  [{state}] {item.entry.source_rel} -> {item.entry.dest_rel}"
        )
    if problems:
        print("PREFLIGHT REFUSED (nothing written):")
        for problem in problems:
            print(f"  - {problem}")
        return 2
    if not args.execute:
        print(
            "DRY RUN — nothing written. Re-run with --execute to provision "
            "the approved files above."
        )
        return 0

    return _run_execute(work_dir, plan, staging)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALLOWLIST",
    "DENYLIST",
    "ProvisionEntry",
    "build_parser",
    "load_manifest_anchors",
    "main",
    "normalize_work_dir",
    "safe_log_path",
    "sha256_file",
    "validate_allowlist_denylist",
]
