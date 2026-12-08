"""DeepShield: Deterministic, leakage-safe stratified group splitting."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.validate_splits import (
    CHUNK_SIZE,
    EXPECTED_COLUMNS,
    EXPECTED_FEATURES,
    EXPECTED_RECORDS,
    EXPECTED_UNIQUE_GROUPS,
    canonicalize_features,
    hash_features,
    validate_split_files,
)


# --------------------------------------------------
# PATHS & SPLIT CONFIGURATION
# --------------------------------------------------

INPUT_DATASET = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"

SPLITS_DIR = PROJECT_ROOT / "data/processed/splits"
TRAIN_OUT = SPLITS_DIR / "train.csv"
VAL_OUT = SPLITS_DIR / "val.csv"
TEST_OUT = SPLITS_DIR / "test.csv"
ASSIGNMENTS_OUT = SPLITS_DIR / "split_assignments.npz"

TRAIN_TMP = SPLITS_DIR / "train.csv.tmp"
VAL_TMP = SPLITS_DIR / "val.csv.tmp"
TEST_TMP = SPLITS_DIR / "test.csv.tmp"
ASSIGNMENTS_TMP = SPLITS_DIR / "split_assignments.tmp.npz"

REPORTS_DIR = PROJECT_ROOT / "reports/splits"
REPORT_MD = REPORTS_DIR / "split_report.md"
REPORT_CSV = REPORTS_DIR / "split_class_distribution.csv"
REPORT_JSON = REPORTS_DIR / "split_metadata.json"

SEED = 42
RATIOS = (0.70, 0.15, 0.15)
SPLIT_NAMES = ("train", "val", "test")

NUM_STARTS = 16
MAX_LOCAL_ITERS = 500

RARE_TARGETS = {
    "Heartbleed": (7, 2, 2),
    "Web Attack \ufffd Sql Injection": (15, 3, 3),
    "Infiltration": (25, 6, 5),
}

# ~1.05 GB outputs + ~2.10 GB 2-batch shard validation + 1.00 GB safety margin
REQUIRED_FREE_BYTES = 4_450_000_000


# --------------------------------------------------
# BALANCING OBJECTIVE & OPTIMIZER
# --------------------------------------------------

def compute_class_targets(label, total_records):
    """Return integer target record counts (train, val, test) for a class."""
    if label in RARE_TARGETS:
        targets = RARE_TARGETS[label]
        if sum(targets) != total_records:
            raise ValueError(
                f"Rare-class override sum mismatch for {label!r}: "
                f"sum={sum(targets)} vs actual={total_records}."
            )
        return targets

    t_val = round(RATIOS[1] * total_records)
    t_test = round(RATIOS[2] * total_records)
    t_train = total_records - t_val - t_test
    if min(t_train, t_val, t_test) < 1:
        raise ValueError(f"Degenerate target counts for {label!r}: {(t_train, t_val, t_test)}")
    return (t_train, t_val, t_test)


def objective_j(counts, targets):
    """Per-class relative squared deviation from target counts."""
    return sum(((counts[s] - targets[s]) / targets[s]) ** 2 for s in range(3))


def allocate_singletons(targets, dup_counts, num_singletons):
    """Deterministically allocate all singletons to splits, handling overshoot."""
    if num_singletons == 0:
        return (0, 0, 0)

    d_plus = [max(0, targets[s] - dup_counts[s]) for s in range(3)]
    total_d = sum(d_plus)
    if total_d < num_singletons:
        raise RuntimeError(
            f"Singleton deficit invariant violated: sum(d+)={total_d} < S={num_singletons}"
        )

    alloc = [math.floor(num_singletons * d_plus[s] / total_d) for s in range(3)]
    leftover = num_singletons - sum(alloc)

    while leftover > 0:
        candidates = [s for s in range(3) if alloc[s] < d_plus[s]]
        best_s = min(
            candidates,
            key=lambda s: (
                objective_j(
                    (
                        dup_counts[0] + alloc[0] + (1 if s == 0 else 0),
                        dup_counts[1] + alloc[1] + (1 if s == 1 else 0),
                        dup_counts[2] + alloc[2] + (1 if s == 2 else 0),
                    ),
                    targets,
                ),
                s,
            ),
        )
        alloc[best_s] += 1
        leftover -= 1

    return (alloc[0], alloc[1], alloc[2])


def _evaluate_assignment(sizes, assign, targets, num_singletons):
    """Compute final counts, group counts, J_c, and evaluation concentration."""
    dup_rec = [0, 0, 0]
    dup_grp = [0, 0, 0]
    max_g = [0, 0, 0]

    for idx, split_id in enumerate(assign):
        sz = sizes[idx]
        dup_rec[split_id] += sz
        dup_grp[split_id] += 1
        if sz > max_g[split_id]:
            max_g[split_id] = sz

    sing_alloc = allocate_singletons(targets, dup_rec, num_singletons)
    final_rec = tuple(dup_rec[s] + sing_alloc[s] for s in range(3))
    final_grp = tuple(dup_grp[s] + sing_alloc[s] for s in range(3))

    valid_non_empty = all(final_grp[s] >= 1 for s in range(3))
    j_val = objective_j(final_rec, targets)

    eval_dom = max(
        (
            max(max_g[s], 1 if sing_alloc[s] > 0 else 0) / final_rec[s]
            if final_rec[s] > 0
            else 1.0
        )
        for s in (1, 2)
    )
    max_rel_err = max(
        abs(final_rec[s] - targets[s]) / targets[s] for s in range(3)
    )

    return {
        "valid_non_empty": valid_non_empty,
        "j_val": j_val,
        "eval_dom": eval_dom,
        "max_rel_err": max_rel_err,
        "dup_rec": tuple(dup_rec),
        "dup_grp": tuple(dup_grp),
        "sing_alloc": sing_alloc,
        "final_rec": final_rec,
        "final_grp": final_grp,
        "max_g": tuple(
            max(max_g[s], 1 if sing_alloc[s] > 0 else 0) for s in range(3)
        ),
    }


def _evaluate_aggregates(dup_rec, dup_grp, max_g, targets, num_singletons):
    """Evaluate an assignment from split aggregates without rescanning all groups."""
    sing_alloc = allocate_singletons(targets, dup_rec, num_singletons)
    final_rec = tuple(dup_rec[s] + sing_alloc[s] for s in range(3))
    final_grp = tuple(dup_grp[s] + sing_alloc[s] for s in range(3))

    valid_non_empty = all(final_grp[s] >= 1 for s in range(3))
    j_val = objective_j(final_rec, targets)

    eval_dom = max(
        (
            max(max_g[s], 1 if sing_alloc[s] > 0 else 0) / final_rec[s]
            if final_rec[s] > 0
            else 1.0
        )
        for s in (1, 2)
    )
    max_rel_err = max(
        abs(final_rec[s] - targets[s]) / targets[s] for s in range(3)
    )

    return {
        "valid_non_empty": valid_non_empty,
        "j_val": j_val,
        "eval_dom": eval_dom,
        "max_rel_err": max_rel_err,
        "dup_rec": tuple(dup_rec),
        "dup_grp": tuple(dup_grp),
        "sing_alloc": sing_alloc,
        "final_rec": final_rec,
        "final_grp": final_grp,
        "max_g": tuple(
            max(max_g[s], 1 if sing_alloc[s] > 0 else 0) for s in range(3)
        ),
    }


def _max_after_removal(size_counts, removed_size, descending_sizes):
    """Return the largest remaining group size after removing one group."""
    if size_counts[removed_size] > 1:
        return max(removed_size, next(
            (sz for sz in descending_sizes if size_counts[sz] > 0), 0
        ))
    current_max = next(
        (sz for sz in descending_sizes if size_counts[sz] > 0), 0
    )
    if current_max != removed_size:
        return current_max
    return next(
        (sz for sz in descending_sizes if sz != removed_size and size_counts[sz] > 0),
        0,
    )


def _greedy_init(sizes, order, targets, total_records, dup_total, start_rng, start_id):
    """Construct an initial whole-group assignment for multi-record groups."""
    assign = [0] * len(sizes)
    dup_rec = [0, 0, 0]
    dup_targets = [targets[s] * (dup_total / total_records) for s in range(3)]

    for pos in order:
        sz = sizes[pos]
        eligible = [s for s in range(3) if dup_rec[s] + sz <= targets[s]]

        if not eligible:
            # Minimize overshoot if no split fits within target.
            chosen = min(
                range(3),
                key=lambda s: (
                    (dup_rec[s] + sz - targets[s]) / targets[s],
                    s,
                ),
            )
        else:
            # Prefer splits proportional to duplicate targets; randomize ties for starts > 0.
            def _key(s):
                rem_frac = (dup_targets[s] - dup_rec[s]) / max(1.0, dup_targets[s])
                jitter = float(start_rng.uniform(-0.05, 0.05)) if start_id > 0 else 0.0
                return (-(rem_frac + jitter), s)

            chosen = min(eligible, key=_key)

        assign[pos] = chosen
        dup_rec[chosen] += sz

    return assign


def _local_search(sizes, assign, targets, num_singletons):
    """Improve assignments using aggregate O(1)-ish candidate evaluations."""
    dup_rec = [0, 0, 0]
    dup_grp = [0, 0, 0]
    size_counts = [Counter(), Counter(), Counter()]
    members_by_split_size = [{}, {}, {}]

    for idx, (size, split_id) in enumerate(zip(sizes, assign)):
        dup_rec[split_id] += size
        dup_grp[split_id] += 1
        size_counts[split_id][size] += 1
        members_by_split_size[split_id].setdefault(size, set()).add(idx)

    descending_sizes = sorted(set(sizes), reverse=True)

    def current_max(counter):
        return next((sz for sz in descending_sizes if counter[sz] > 0), 0)

    max_g = [current_max(counter) for counter in size_counts]
    cur_eval = _evaluate_aggregates(
        dup_rec, dup_grp, max_g, targets, num_singletons
    )

    for _ in range(MAX_LOCAL_ITERS):
        if cur_eval["valid_non_empty"] and cur_eval["j_val"] <= 1e-12:
            break

        # One representative per split and group size is sufficient:
        # all such groups have identical effects on the objective.
        reps_by_split = [
            {size: min(indices) for size, indices in members.items()}
            for members in members_by_split_size
        ]

        best_move = None
        best_score = (
            0 if cur_eval["valid_non_empty"] else 1,
            cur_eval["j_val"],
            cur_eval["eval_dom"],
            cur_eval["max_rel_err"],
        )

        # Test one-group moves without rescanning every group.
        for u in range(3):
            for size_u, idx_u in sorted(reps_by_split[u].items()):
                for v in range(3):
                    if u == v:
                        continue
                    cand_rec = dup_rec.copy()
                    cand_grp = dup_grp.copy()
                    cand_max = max_g.copy()
                    cand_rec[u] -= size_u
                    cand_rec[v] += size_u
                    cand_grp[u] -= 1
                    cand_grp[v] += 1
                    cand_max[u] = _max_after_removal(
                        size_counts[u], size_u, descending_sizes
                    )
                    cand_max[v] = max(cand_max[v], size_u)
                    cand = _evaluate_aggregates(
                        cand_rec, cand_grp, cand_max, targets, num_singletons
                    )

                    if not cand["valid_non_empty"]:
                        continue

                    cand_score = (
                        0,
                        cand["j_val"],
                        cand["eval_dom"],
                        cand["max_rel_err"],
                    )
                    improves = (
                        not cur_eval["valid_non_empty"]
                        or cand["j_val"] < cur_eval["j_val"] - 1e-12
                        or (
                            abs(cand["j_val"] - cur_eval["j_val"]) <= 1e-12
                            and (
                                cand["eval_dom"] < cur_eval["eval_dom"] - 1e-12
                                or (
                                    abs(cand["eval_dom"] - cur_eval["eval_dom"]) <= 1e-12
                                    and cand["max_rel_err"]
                                    < cur_eval["max_rel_err"] - 1e-12
                                )
                            )
                        )
                    )
                    if cand_score < best_score and improves:
                        best_score = cand_score
                        best_move = ("move", idx_u, u, v, size_u, cand)

        # Test 1-for-1 swaps, again using aggregate statistics only.
        for u in range(3):
            for v in range(u + 1, 3):
                for size_u, idx_u in sorted(reps_by_split[u].items()):
                    for size_v, idx_v in sorted(reps_by_split[v].items()):
                        if size_u == size_v:
                            continue

                        cand_rec = dup_rec.copy()
                        cand_grp = dup_grp.copy()
                        cand_max = max_g.copy()
                        cand_rec[u] += size_v - size_u
                        cand_rec[v] += size_u - size_v
                        cand_max[u] = max(
                            _max_after_removal(
                                size_counts[u], size_u, descending_sizes
                            ),
                            size_v,
                        )
                        cand_max[v] = max(
                            _max_after_removal(
                                size_counts[v], size_v, descending_sizes
                            ),
                            size_u,
                        )
                        cand = _evaluate_aggregates(
                            cand_rec, cand_grp, cand_max, targets, num_singletons
                        )

                        if not cand["valid_non_empty"]:
                            continue

                        cand_score = (
                            0,
                            cand["j_val"],
                            cand["eval_dom"],
                            cand["max_rel_err"],
                        )
                        improves = (
                            not cur_eval["valid_non_empty"]
                            or cand["j_val"] < cur_eval["j_val"] - 1e-12
                            or (
                                abs(cand["j_val"] - cur_eval["j_val"]) <= 1e-12
                                and (
                                    cand["eval_dom"] < cur_eval["eval_dom"] - 1e-12
                                    or (
                                        abs(cand["eval_dom"] - cur_eval["eval_dom"]) <= 1e-12
                                        and cand["max_rel_err"]
                                        < cur_eval["max_rel_err"] - 1e-12
                                    )
                                )
                            )
                        )
                        if cand_score < best_score and improves:
                            best_score = cand_score
                            best_move = (
                                "swap", idx_u, idx_v, u, v, size_u, size_v, cand
                            )

        if best_move is None:
            break

        if best_move[0] == "move":
            _, idx, u, v, size_u, cur_eval = best_move
            assign[idx] = v
            size_counts[u][size_u] -= 1
            size_counts[v][size_u] += 1
            members_by_split_size[u][size_u].remove(idx)
            if not members_by_split_size[u][size_u]:
                del members_by_split_size[u][size_u]
            members_by_split_size[v].setdefault(size_u, set()).add(idx)
            dup_rec[u] -= size_u
            dup_rec[v] += size_u
            dup_grp[u] -= 1
            dup_grp[v] += 1
        else:
            _, idx_u, idx_v, u, v, size_u, size_v, cur_eval = best_move
            assign[idx_u], assign[idx_v] = v, u
            size_counts[u][size_u] -= 1
            size_counts[u][size_v] += 1
            size_counts[v][size_v] -= 1
            size_counts[v][size_u] += 1
            members_by_split_size[u][size_u].remove(idx_u)
            if not members_by_split_size[u][size_u]:
                del members_by_split_size[u][size_u]
            members_by_split_size[u].setdefault(size_v, set()).add(idx_v)
            members_by_split_size[v][size_v].remove(idx_v)
            if not members_by_split_size[v][size_v]:
                del members_by_split_size[v][size_v]
            members_by_split_size[v].setdefault(size_u, set()).add(idx_u)
            dup_rec[u] += size_v - size_u
            dup_rec[v] += size_u - size_v

        max_g = [current_max(counter) for counter in size_counts]

    return assign, cur_eval


def _shuffle_within_size_tiers(sizes, rng):
    """Return index permutation preserving descending size order with seeded ties."""
    tier_buckets = defaultdict(list)
    for idx, sz in enumerate(sizes):
        tier_buckets[sz].append(idx)

    order = []
    for sz in sorted(tier_buckets.keys(), reverse=True):
        idxs = np.array(tier_buckets[sz], dtype=np.int64)
        perm = rng.permutation(idxs)
        order.extend(perm.tolist())
    return order


def optimize_all_classes(dup_groups, singletons, sorted_labels, total_records, seed=SEED):
    """Deterministically assign every feature group and singleton across all classes."""
    master_rng = np.random.default_rng(seed)

    row_split = np.empty(total_records, dtype=np.uint8)
    row_group = np.empty(total_records, dtype=np.int32)
    next_gid = 0

    per_class_summary = []

    for label in sorted_labels:
        d_groups = dup_groups.get(label, [])
        s_rows = singletons.get(label, np.empty(0, dtype=np.int32))

        dup_total = sum(g[0] for g in d_groups)
        num_singletons = int(len(s_rows))
        class_total = dup_total + num_singletons
        targets = compute_class_targets(label, class_total)

        class_seed = int(master_rng.integers(0, 2**32 - 1))
        class_rng = np.random.default_rng(class_seed)

        if not d_groups:
            perm_s = class_rng.permutation(s_rows)
            pos = 0
            for s in range(3):
                cnt = targets[s]
                seg = perm_s[pos : pos + cnt]
                row_split[seg] = s
                gids = np.arange(next_gid, next_gid + cnt, dtype=np.int32)
                row_group[seg] = gids
                next_gid += cnt
                pos += cnt

            per_class_summary.append({
                "label": label,
                "total_records": class_total,
                "unique_groups": num_singletons,
                "targets": targets,
                "actual_records": targets,
                "actual_groups": targets,
                "j_val": 0.0,
                "max_group_sizes": (1, 1, 1),
                "eval_dominance": max(1.0 / targets[1], 1.0 / targets[2]),
            })
            continue

        sizes = [g[0] for g in d_groups]
        best_score = None
        best_assign = None
        best_eval = None

        for start_id in range(NUM_STARTS):
            start_rng = np.random.default_rng(int(class_rng.integers(0, 2**32 - 1)))
            if start_id == 0:
                order = list(range(len(sizes)))
            else:
                order = _shuffle_within_size_tiers(sizes, start_rng)

            init_assign = _greedy_init(
                sizes=sizes,
                order=order,
                targets=targets,
                total_records=class_total,
                dup_total=dup_total,
                start_rng=start_rng,
                start_id=start_id,
            )
            opt_assign, opt_eval = _local_search(
                sizes=sizes,
                assign=init_assign,
                targets=targets,
                num_singletons=num_singletons,
            )

            score = (
                0 if opt_eval["valid_non_empty"] else 1,
                opt_eval["j_val"],
                opt_eval["eval_dom"],
                opt_eval["max_rel_err"],
                start_id,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_assign = opt_assign
                best_eval = opt_eval

        if not best_eval["valid_non_empty"]:
            raise RuntimeError(f"Failed to preserve non-empty splits for {label!r}.")

        for idx, split_id in enumerate(best_assign):
            rows_np = d_groups[idx][2]
            row_split[rows_np] = split_id
            row_group[rows_np] = next_gid
            next_gid += 1

        perm_s = class_rng.permutation(s_rows)
        sing_alloc = best_eval["sing_alloc"]
        pos = 0
        for s in range(3):
            cnt = sing_alloc[s]
            if cnt > 0:
                seg = perm_s[pos : pos + cnt]
                row_split[seg] = s
                row_group[seg] = np.arange(next_gid, next_gid + cnt, dtype=np.int32)
                next_gid += cnt
                pos += cnt

        per_class_summary.append({
            "label": label,
            "total_records": class_total,
            "unique_groups": len(d_groups) + num_singletons,
            "targets": targets,
            "actual_records": best_eval["final_rec"],
            "actual_groups": best_eval["final_grp"],
            "j_val": best_eval["j_val"],
            "max_group_sizes": best_eval["max_g"],
            "eval_dominance": best_eval["eval_dom"],
        })

    if next_gid != EXPECTED_UNIQUE_GROUPS:
        raise RuntimeError(
            f"Group ID count mismatch: {next_gid} vs expected {EXPECTED_UNIQUE_GROUPS}."
        )

    return row_split, row_group, per_class_summary


# --------------------------------------------------
# REPORT GENERATION
# --------------------------------------------------

def write_split_reports(per_class_summary, validation_result, repro_sha256):
    """Write human-readable Markdown report, CSV distribution table, and JSON metadata."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    tot_rec = [0, 0, 0]
    tot_grp = [0, 0, 0]
    for item in sorted(per_class_summary, key=lambda x: -x["total_records"]):
        ar = item["actual_records"]
        ag = item["actual_groups"]
        tr = item["targets"]
        mg = item["max_group_sizes"]
        n_c = item["total_records"]
        for s in range(3):
            tot_rec[s] += ar[s]
            tot_grp[s] += ag[s]
        rows.append({
            "label": item["label"],
            "total_records": n_c,
            "unique_groups": item["unique_groups"],
            "target_train": tr[0],
            "target_val": tr[1],
            "target_test": tr[2],
            "train_records": ar[0],
            "val_records": ar[1],
            "test_records": ar[2],
            "train_pct": ar[0] / n_c * 100.0,
            "val_pct": ar[1] / n_c * 100.0,
            "test_pct": ar[2] / n_c * 100.0,
            "train_groups": ag[0],
            "val_groups": ag[1],
            "test_groups": ag[2],
            "dev_train": ar[0] - tr[0],
            "dev_val": ar[1] - tr[1],
            "dev_test": ar[2] - tr[2],
            "max_group_train": mg[0],
            "max_group_val": mg[1],
            "max_group_test": mg[2],
            "max_eval_group_share_pct": item["eval_dominance"] * 100.0,
            "objective_J": item["j_val"],
        })

    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(REPORT_CSV, index=False)

    tot_all = sum(tot_rec)
    metadata = {
        "input_dataset": str(INPUT_DATASET.relative_to(PROJECT_ROOT)),
        "seed": SEED,
        "ratios": RATIOS,
        "rare_class_overrides": RARE_TARGETS,
        "num_starts": NUM_STARTS,
        "max_local_iters": MAX_LOCAL_ITERS,
        "total_records": tot_all,
        "total_unique_groups": sum(tot_grp),
        "split_records": {"train": tot_rec[0], "val": tot_rec[1], "test": tot_rec[2]},
        "split_groups": {"train": tot_grp[0], "val": tot_grp[1], "test": tot_grp[2]},
        "assignments_sha256": repro_sha256,
        "resolved_cross_collisions": validation_result["resolved_cross_collisions"],
        "within_split_collisions": validation_result["within_split_collisions"],
        "multiset_collision_buckets": validation_result["multiset_collision_buckets"],
        "validation_checks": validation_result["checks"],
    }
    REPORT_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    md = [
        "# DeepShield Leakage-Safe Dataset Split Report",
        "",
        f"**Source dataset:** `{INPUT_DATASET.relative_to(PROJECT_ROOT)}`  ",
        f"**Seed:** `{SEED}` | **Target ratios:** `70% / 15% / 15%`  ",
        f"**Assignments SHA-256:** `{repro_sha256}`",
        "",
        "## 1. Overall Split Summary",
        "",
        "| Split | Records | Share (%) | Unique Groups | Missing Values |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, name in enumerate(SPLIT_NAMES):
        st = validation_result["split_stats"][name]
        md.append(
            f"| `{name}` | {st['row_count']:,} | {st['row_count'] / tot_all * 100:.4f}% | "
            f"{st['unique_groups']:,} | {st['missing_total']:,} |"
        )
    md.extend([
        f"| **Total** | **{tot_all:,}** | **100.0000%** | **{sum(tot_grp):,}** | **5,026** |",
        "",
        "## 2. Independent Validation Checks",
        "",
        "| Validation Check | Status |",
        "|---|:---:|",
    ])
    for check_name, passed in validation_result["checks"].items():
        md.append(f"| {check_name} | {'PASSED' if passed else 'FAILED'} |")

    md.extend([
        "",
        "## 3. Per-Class Split Distribution & Large-Group Dominance",
        "",
        "| Label | Total | Train (%) | Val (%) | Test (%) | Max Grp (Tr/Va/Te) | Max Eval Share |",
        "|---|---:|---:|---:|---:|---|---:|",
    ])
    for r in rows:
        md.append(
            f"| `{r['label']}` | {r['total_records']:,} | "
            f"{r['train_records']:,} ({r['train_pct']:.2f}%) | "
            f"{r['val_records']:,} ({r['val_pct']:.2f}%) | "
            f"{r['test_records']:,} ({r['test_pct']:.2f}%) | "
            f"{r['max_group_train']:,} / {r['max_group_val']:,} / {r['max_group_test']:,} | "
            f"{r['max_eval_group_share_pct']:.2f}% |"
        )

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():
    if not INPUT_DATASET.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_DATASET}")

    for existing in (
        TRAIN_OUT, VAL_OUT, TEST_OUT, ASSIGNMENTS_OUT,
        TRAIN_TMP, VAL_TMP, TEST_TMP, ASSIGNMENTS_TMP,
    ):
        if existing.exists():
            raise FileExistsError(
                f"Output or temporary split file already exists: {existing}\n"
                "Inspect existing files before proceeding."
            )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(SPLITS_DIR).free
    if free_bytes < REQUIRED_FREE_BYTES:
        raise RuntimeError(
            f"Insufficient free disk space in {SPLITS_DIR}: "
            f"{free_bytes:,} bytes free, need >= {REQUIRED_FREE_BYTES:,} bytes."
        )

    header = pd.read_csv(INPUT_DATASET, nrows=0).columns.tolist()
    if len(header) != EXPECTED_COLUMNS or "Label" not in header:
        raise ValueError("Input dataset schema invalid.")
    features = [c for c in header if c != "Label"]
    if len(features) != EXPECTED_FEATURES:
        raise ValueError("Input dataset feature count invalid.")

    # --------------------------------------------------
    # PASS 1: STREAMING HASH SCREENING & LABEL INDEXING
    # --------------------------------------------------

    print("Pass 1: Hashing canonicalized 78-feature vectors...")
    hash_chunks = []
    raw_label_chunks = []
    label_counts = Counter()
    total_records = 0

    for chunk in pd.read_csv(
        INPUT_DATASET,
        chunksize=CHUNK_SIZE,
        dtype=str,
        na_filter=False,
    ):
        if chunk.columns.tolist() != header:
            raise ValueError("Input chunk schema changed during Pass 1.")

        canon_arr, _ = canonicalize_features(chunk, features)
        hashes = hash_features(canon_arr, features)
        hash_chunks.append(hashes)

        labels = chunk["Label"].astype(str)
        if labels.str.strip().eq("").any():
            raise ValueError("Blank label detected in input dataset.")
        lbl_list = labels.tolist()
        label_counts.update(lbl_list)
        raw_label_chunks.append(lbl_list)

        total_records += len(chunk)
        print(f"  Pass 1 scanned: {total_records:,}", end="\r")

    if total_records != EXPECTED_RECORDS:
        raise RuntimeError(f"Expected {EXPECTED_RECORDS:,} rows, got {total_records:,}.")

    print(f"  Pass 1 complete: {total_records:,} records.          ")

    sorted_labels = sorted(label_counts.keys())
    label_to_id = {lbl: i for i, lbl in enumerate(sorted_labels)}

    all_hashes = np.concatenate(hash_chunks)
    del hash_chunks

    all_label_ids = np.empty(total_records, dtype=np.uint8)
    offset = 0
    for lbl_list in raw_label_chunks:
        n = len(lbl_list)
        all_label_ids[offset : offset + n] = [label_to_id[l] for l in lbl_list]
        offset += n
    del raw_label_chunks

    uniq_h, cnts = np.unique(all_hashes, return_counts=True)
    repeated_mask = cnts > 1
    repeated_arr = uniq_h[repeated_mask]
    repeated_set = set(repeated_arr.tolist())
    del uniq_h, cnts, repeated_mask

    # --------------------------------------------------
    # PASS 2: EXACT 624-BYTE VERIFICATION OF CANDIDATES
    # --------------------------------------------------

    print(f"Pass 2: Verifying {len(repeated_set):,} repeated candidate hashes...")
    exact_candidates = {}
    singleton_rows_by_lid = defaultdict(list)

    offset = 0
    for chunk in pd.read_csv(
        INPUT_DATASET,
        chunksize=CHUNK_SIZE,
        dtype=str,
        na_filter=False,
    ):
        n = len(chunk)
        chunk_hashes = all_hashes[offset : offset + n]
        in_rep = np.isin(chunk_hashes, repeated_arr)

        if (~in_rep).any():
            for pos in np.flatnonzero(~in_rep):
                r_idx = offset + int(pos)
                singleton_rows_by_lid[int(all_label_ids[r_idx])].append(r_idx)

        if in_rep.any():
            _, u64 = canonicalize_features(chunk, features)
            for pos in np.flatnonzero(in_rep):
                r_idx = offset + int(pos)
                key_bytes = u64[pos].tobytes()
                lid = int(all_label_ids[r_idx])
                entry = exact_candidates.get(key_bytes)
                if entry is None:
                    exact_candidates[key_bytes] = ({lid}, [r_idx])
                else:
                    entry[0].add(lid)
                    entry[1].append(r_idx)

        offset += n
        print(f"  Pass 2 scanned: {offset:,}", end="\r")

    print(f"  Pass 2 complete: {offset:,} records.          ")

    dup_groups = defaultdict(list)
    for key_bytes, (lid_set, r_list) in exact_candidates.items():
        if len(lid_set) != 1:
            raise RuntimeError("Unexpected cross-label exact feature conflict detected.")
        lid = next(iter(lid_set))
        lbl = sorted_labels[lid]
        if len(r_list) == 1:
            singleton_rows_by_lid[lid].append(r_list[0])
        else:
            digest = hashlib.blake2b(key_bytes, digest_size=16).digest()
            dup_groups[lbl].append((len(r_list), digest, np.array(r_list, dtype=np.int32)))

    del exact_candidates, repeated_set, repeated_arr

    for lbl in dup_groups:
        dup_groups[lbl].sort(key=lambda item: (-item[0], item[1]))

    singletons = {}
    for lid, lbl in enumerate(sorted_labels):
        arr_s = np.array(singleton_rows_by_lid[lid], dtype=np.int32)
        if arr_s.size:
            order = np.lexsort((arr_s, all_hashes[arr_s]))
            arr_s = arr_s[order]
        singletons[lbl] = arr_s

    del singleton_rows_by_lid, all_hashes

    # --------------------------------------------------
    # GROUP OPTIMIZATION & REPRODUCIBILITY CHECK
    # --------------------------------------------------

    print("Optimizing per-class whole-group split assignments...")
    row_split, row_group, per_class_summary = optimize_all_classes(
        dup_groups=dup_groups,
        singletons=singletons,
        sorted_labels=sorted_labels,
        total_records=total_records,
        seed=SEED,
    )
    repro_sha256 = hashlib.sha256(row_split.tobytes()).hexdigest()

    rs_verify, _, _ = optimize_all_classes(
        dup_groups=dup_groups,
        singletons=singletons,
        sorted_labels=sorted_labels,
        total_records=total_records,
        seed=SEED,
    )
    repro_sha256_verify = hashlib.sha256(rs_verify.tobytes()).hexdigest()
    del rs_verify

    # --------------------------------------------------
    # PASS 3: STREAMING WRITE TO .TMP & VALIDATION GATE
    # --------------------------------------------------

    tmp_files = [TRAIN_TMP, VAL_TMP, TEST_TMP, ASSIGNMENTS_TMP]
    try:
        print("Pass 3: Writing train, val, and test splits to temporary files...")
        offset = 0
        wrote_header = [False, False, False]
        out_tmps = [TRAIN_TMP, VAL_TMP, TEST_TMP]

        for chunk in pd.read_csv(
            INPUT_DATASET,
            chunksize=CHUNK_SIZE,
            dtype=str,
            na_filter=False,
        ):
            n = len(chunk)
            chunk_splits = row_split[offset : offset + n]
            for s in range(3):
                mask = chunk_splits == s
                if mask.any():
                    chunk.loc[mask].to_csv(
                        out_tmps[s],
                        mode="w" if not wrote_header[s] else "a",
                        header=not wrote_header[s],
                        index=False,
                    )
                    wrote_header[s] = True
            offset += n
            print(f"  Pass 3 written: {offset:,}", end="\r")

        print(f"  Pass 3 complete: {offset:,} records.          ")

        np.savez_compressed(
            ASSIGNMENTS_TMP,
            row_index=np.arange(total_records, dtype=np.int32),
            group_id=row_group,
            split=row_split,
            label_id=all_label_ids,
            labels=np.array(sorted_labels, dtype=str),
        )

        # Free large optimization buffers before independent on-disk validation.
        del dup_groups, singletons

        print("Running independent on-disk validation on temporary split files...")
        validation_result = validate_split_files(
            source_path=INPUT_DATASET,
            split_paths=[TRAIN_TMP, VAL_TMP, TEST_TMP],
            assignments_path=ASSIGNMENTS_TMP,
            temp_parent_dir=SPLITS_DIR,
            expected_reproducibility_sha256=repro_sha256,
            recompute_reproducibility_sha256_fn=lambda: repro_sha256_verify,
        )

        print("\n========== SPLIT VALIDATION CHECKS ==========")
        for check_name, passed in validation_result["checks"].items():
            print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")

        if not all(validation_result["checks"].values()):
            raise RuntimeError("Split validation failed; temporary files will be removed.")

        TRAIN_TMP.replace(TRAIN_OUT)
        VAL_TMP.replace(VAL_OUT)
        TEST_TMP.replace(TEST_OUT)
        ASSIGNMENTS_TMP.replace(ASSIGNMENTS_OUT)

        write_split_reports(per_class_summary, validation_result, repro_sha256)

        print("\nSPLITTING & VALIDATION PASSED")
        print(f"Splits written to: {SPLITS_DIR.relative_to(PROJECT_ROOT)}")
        print(f"Reports written to: {REPORTS_DIR.relative_to(PROJECT_ROOT)}")

    except Exception:
        for tmp_path in tmp_files:
            tmp_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
