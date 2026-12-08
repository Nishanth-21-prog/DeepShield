"""DeepShield: Independent on-disk validation for leakage-safe dataset splits."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
import re
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS & CONSTANTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DATASET = PROJECT_ROOT / "data/processed/conflict_free_dataset.csv"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data/processed/splits"
DEFAULT_ASSIGNMENTS = DEFAULT_SPLITS_DIR / "split_assignments.npz"

CHUNK_SIZE = 50_000
EXACT_INT_LIMIT = 1 << 53  # 9,007,199,254,740,992
CANONICAL_NAN_U64 = np.uint64(0x7FF8000000000000)

SHARD_COUNT = 32
BATCH_COUNT = 2
SHARDS_PER_BATCH = SHARD_COUNT // BATCH_COUNT  # 16

EXPECTED_RECORDS = 2_823_723
EXPECTED_UNIQUE_GROUPS = 2_520_966
EXPECTED_COLUMNS = 79
EXPECTED_FEATURES = 78
EXPECTED_MISSING_VALUES = 5_026
EXPECTED_MISSING_RECORDS = 2_513
EXPECTED_MISSING_PER_FEATURE = {
    "Flow Bytes/s": 2_513,
    "Flow Packets/s": 2_513,
}
EXPECTED_LABEL_COUNT = 15

MISSING_TOKENS = {"", "nan", "na", "null", "none"}
INF_TOKENS = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
PLAIN_INT_RE = re.compile(r"^[+-]?0*(\d+)(?:\.0+)?$")
SPECIAL_NUM_RE = re.compile(r"[eEiI]")

MIN_SHARD_TEMP_BYTES = 2_500_000_000  # ~2.1 GB peak + headroom


# --------------------------------------------------
# PRE-PARSER PRECISION GUARD & CANONICALIZATION
# --------------------------------------------------

def _validate_token_with_decimal(token, column_name):
    """Validate suspicious numeric string tokens with exact Decimal arithmetic."""
    cleaned = token.strip()
    lower = cleaned.lower()

    if lower in MISSING_TOKENS:
        return ""
    if lower in INF_TOKENS:
        raise ValueError(
            f"Unexpected infinite token {token!r} in column {column_name!r}."
        )

    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(
            f"Invalid numeric token {token!r} in column {column_name!r}."
        ) from exc

    if not dec.is_finite():
        raise ValueError(
            f"Non-finite numeric token {token!r} in column {column_name!r}."
        )

    if dec == dec.to_integral_value():
        if dec < -EXACT_INT_LIMIT or dec > EXACT_INT_LIMIT:
            raise ValueError(
                f"Integer-valued token {token!r} in column {column_name!r} "
                f"exceeds exact float64 representability (|x| > 2^53)."
            )

    return cleaned


def validate_and_parse_feature_series(series, column_name):
    """Validate every non-missing token via Decimal pre-float64 and return <f8 array."""
    stripped = series.astype(str).str.strip()
    lower = stripped.str.lower()

    inf_mask = lower.isin(INF_TOKENS)
    if inf_mask.any():
        bad = stripped.loc[inf_mask].iloc[0]
        raise ValueError(
            f"Unexpected infinite token {bad!r} in column {column_name!r}."
        )

    missing_mask = lower.isin(MISSING_TOKENS)

    # Validate every unique non-missing token exactly with Decimal before float64 cast.
    unique_tokens = pd.unique(stripped.loc[~missing_mask])
    if len(unique_tokens):
        max_len = max(len(str(tok)) for tok in unique_tokens)
        with localcontext() as ctx:
            ctx.prec = max(64, max_len + 16)
            for raw_tok in unique_tokens:
                _validate_token_with_decimal(raw_tok, column_name)

    normalized_str = stripped.mask(missing_mask, np.nan)
    numeric = pd.to_numeric(normalized_str, errors="raise").to_numpy(
        dtype="<f8",
        na_value=np.nan,
        copy=True,
    )

    if np.isinf(numeric).any():
        raise ValueError(
            f"Unexpected infinite value after float64 conversion in {column_name!r}."
        )

    return numeric


def canonicalize_features(chunk, features):
    """Validate and canonicalize 78 feature columns into <f8 and canonical <u8."""
    cols = [
        validate_and_parse_feature_series(chunk[col], col)
        for col in features
    ]
    arr = np.ascontiguousarray(np.column_stack(cols), dtype="<f8")
    u64 = arr.view("<u8")

    # Normalize -0.0 -> +0.0 and NaN -> canonical quiet-NaN bit pattern.
    u64[u64 == np.uint64(0x8000000000000000)] = np.uint64(0)
    u64[np.isnan(arr)] = CANONICAL_NAN_U64

    return arr, u64


def hash_features(canon_arr, features):
    """Hash canonicalized 78 feature columns without row position (index=False)."""
    df = pd.DataFrame(canon_arr, columns=features)
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def hash_features_and_labels(canon_arr, features, labels_series):
    """Hash canonicalized 78 features + Label without row position (index=False)."""
    df = pd.DataFrame(canon_arr, columns=features)
    df["Label"] = labels_series.to_numpy()
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


# --------------------------------------------------
# SEQUENTIAL SHARDED SEMANTIC MULTISET VALIDATION
# --------------------------------------------------

def _stream_into_batch_shards(
    csv_paths,
    features,
    expected_columns,
    batch_id,
    shard_handles,
):
    """Stream CSV files and write records belonging to batch_id into 16 shards."""
    header_struct = struct.Struct("<QH")

    for path in csv_paths:
        for chunk in pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            dtype=str,
            na_filter=False,
        ):
            if chunk.columns.tolist() != expected_columns:
                raise ValueError(f"Schema mismatch while reading {path}.")

            canon_arr, u64 = canonicalize_features(chunk, features)
            labels_str = chunk["Label"].astype(str)
            row_hashes = hash_features_and_labels(canon_arr, features, labels_str)

            batch_mask = (row_hashes & np.uint64(1)) == np.uint64(batch_id)
            if not batch_mask.any():
                continue

            positions = np.flatnonzero(batch_mask)
            label_list = labels_str.tolist()

            for pos in positions:
                h_val = int(row_hashes[pos])
                shard_idx = (h_val >> 1) & (SHARDS_PER_BATCH - 1)
                lbl_bytes = label_list[pos].encode("utf-8")
                if len(lbl_bytes) > 65535:
                    raise ValueError(
                        f"Label exceeds maximum uint16 shard length (65535 bytes): "
                        f"{len(lbl_bytes)} bytes."
                    )
                feat_bytes = u64[pos].tobytes()
                shard_handles[shard_idx].write(
                    header_struct.pack(h_val, len(lbl_bytes))
                    + feat_bytes
                    + lbl_bytes
                )


def _iter_shard_records(shard_path):
    """Yield (uint64_hash, canonical_624B_plus_label_bytes) from a shard file."""
    header_struct = struct.Struct("<QH")
    header_size = header_struct.size
    feat_size = EXPECTED_FEATURES * 8  # 624 bytes

    with open(shard_path, "rb") as fh:
        while True:
            hdr = fh.read(header_size)
            if not hdr:
                break
            if len(hdr) != header_size:
                raise RuntimeError(f"Corrupted shard header in {shard_path}.")
            h_val, lbl_len = header_struct.unpack(hdr)
            payload_len = feat_size + lbl_len
            payload = fh.read(payload_len)
            if len(payload) != payload_len:
                raise RuntimeError(f"Corrupted shard payload in {shard_path}.")
            yield h_val, payload


def verify_semantic_multiset(
    source_path,
    split_paths,
    features,
    expected_columns,
    temp_parent_dir,
):
    """Prove exact semantic identity of source vs combined splits via 2-batch shards."""
    free_bytes = shutil.disk_usage(temp_parent_dir).free
    if free_bytes < MIN_SHARD_TEMP_BYTES:
        raise RuntimeError(
            f"Insufficient disk space in {temp_parent_dir} for shard validation: "
            f"{free_bytes:,} bytes free, need >= {MIN_SHARD_TEMP_BYTES:,}."
        )

    total_records_verified = 0
    resolved_collision_buckets = 0

    with tempfile.TemporaryDirectory(
        dir=temp_parent_dir,
        prefix=".audit_shards_",
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        for batch_id in range(BATCH_COUNT):
            src_paths = [
                tmp_dir / f"src_b{batch_id}_s{s}.bin"
                for s in range(SHARDS_PER_BATCH)
            ]
            spl_paths = [
                tmp_dir / f"spl_b{batch_id}_s{s}.bin"
                for s in range(SHARDS_PER_BATCH)
            ]

            src_handles = [open(p, "wb") for p in src_paths]
            try:
                _stream_into_batch_shards(
                    [source_path],
                    features,
                    expected_columns,
                    batch_id,
                    src_handles,
                )
            finally:
                for fh in src_handles:
                    fh.close()

            spl_handles = [open(p, "wb") for p in spl_paths]
            try:
                _stream_into_batch_shards(
                    split_paths,
                    features,
                    expected_columns,
                    batch_id,
                    spl_handles,
                )
            finally:
                for fh in spl_handles:
                    fh.close()

            for s in range(SHARDS_PER_BATCH):
                buckets = defaultdict(Counter)
                for h_val, payload in _iter_shard_records(src_paths[s]):
                    buckets[h_val][payload] += 1
                    total_records_verified += 1

                for h_val, payload in _iter_shard_records(spl_paths[s]):
                    if h_val not in buckets or buckets[h_val][payload] <= 0:
                        raise RuntimeError(
                            f"Semantic mismatch in shard b{batch_id}_s{s}: "
                            f"split record missing or over-represented in source."
                        )
                    buckets[h_val][payload] -= 1

                for h_val, payload_counts in buckets.items():
                    if len(payload_counts) > 1:
                        resolved_collision_buckets += 1
                    for cnt in payload_counts.values():
                        if cnt != 0:
                            raise RuntimeError(
                                f"Semantic mismatch in shard b{batch_id}_s{s}: "
                                f"unmatched source record count={cnt} for hash={h_val}."
                            )

                src_paths[s].unlink(missing_ok=True)
                spl_paths[s].unlink(missing_ok=True)

    return total_records_verified, resolved_collision_buckets


# --------------------------------------------------
# CROSS-SPLIT & WITHIN-SPLIT EXACT GROUP CHECKS
# --------------------------------------------------

def _collect_split_stats_and_hashes(split_path, features, expected_columns):
    """Scan one split CSV on disk, validating schema, missingness, and hashes."""
    row_count = 0
    missing_total = 0
    missing_by_feature = Counter()
    label_counts = Counter()
    blank_labels = 0
    hash_chunks = []

    for chunk in pd.read_csv(
        split_path,
        chunksize=CHUNK_SIZE,
        dtype=str,
        na_filter=False,
    ):
        if chunk.columns.tolist() != expected_columns:
            raise ValueError(f"Schema mismatch in {split_path}.")

        row_count += len(chunk)

        labels = chunk["Label"].astype(str)
        blank_or_missing = labels.str.strip().eq("")
        blank_labels += int(blank_or_missing.sum())
        label_counts.update(labels.tolist())

        canon_arr, _ = canonicalize_features(chunk, features)

        na_mask = np.isnan(canon_arr)
        missing_total += int(na_mask.sum())
        col_na = na_mask.sum(axis=0)
        for idx, cnt in enumerate(col_na):
            if cnt > 0:
                missing_by_feature[features[idx]] += int(cnt)

        hash_chunks.append(hash_features(canon_arr, features))

    all_hashes = (
        np.concatenate(hash_chunks)
        if hash_chunks
        else np.empty(0, dtype=np.uint64)
    )
    return {
        "row_count": row_count,
        "missing_total": missing_total,
        "missing_by_feature": missing_by_feature,
        "label_counts": label_counts,
        "blank_labels": blank_labels,
        "hashes": all_hashes,
    }


def _resolve_exact_keys_for_hashes(split_paths, features, target_hash_set):
    """Collect exact 624-byte feature keys per split for a candidate hash set."""
    if not target_hash_set:
        return {}, Counter()

    target_arr = np.array(sorted(target_hash_set), dtype=np.uint64)
    key_splits = defaultdict(set)
    within_split_keys = Counter()

    for split_idx, path in enumerate(split_paths):
        seen_in_this_split = set()
        for chunk in pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            dtype=str,
            na_filter=False,
        ):
            canon_arr, u64 = canonicalize_features(chunk, features)
            hashes = hash_features(canon_arr, features)
            positions = np.flatnonzero(np.isin(hashes, target_arr))
            for pos in positions:
                key_bytes = u64[pos].tobytes()
                key_splits[key_bytes].add(split_idx)
                seen_in_this_split.add(key_bytes)
        within_split_keys[split_idx] = len(seen_in_this_split)

    return key_splits, within_split_keys


def _count_exact_unique_groups_in_split(split_path, features, uniq_hashes, counts):
    """Count exact unique 624-byte feature groups inside one split file."""
    repeated_mask = counts > 1
    singleton_hashes = int((~repeated_mask).sum())
    if not repeated_mask.any():
        return singleton_hashes, 0

    rep_arr = uniq_hashes[repeated_mask]
    exact_keys = set()

    for chunk in pd.read_csv(
        split_path,
        chunksize=CHUNK_SIZE,
        dtype=str,
        na_filter=False,
    ):
        canon_arr, u64 = canonicalize_features(chunk, features)
        hashes = hash_features(canon_arr, features)
        positions = np.flatnonzero(np.isin(hashes, rep_arr))
        for pos in positions:
            exact_keys.add(u64[pos].tobytes())

    collisions_within = len(exact_keys) - int(repeated_mask.sum())
    return singleton_hashes + len(exact_keys), max(0, collisions_within)


# --------------------------------------------------
# MASTER VALIDATION ENTRYPOINT
# --------------------------------------------------

def validate_split_files(
    source_path=SOURCE_DATASET,
    split_paths=None,
    assignments_path=DEFAULT_ASSIGNMENTS,
    temp_parent_dir=None,
    expected_reproducibility_sha256=None,
    recompute_reproducibility_sha256_fn=None,
):
    """Independently validate written split files against source_path."""
    if split_paths is None:
        split_paths = [
            DEFAULT_SPLITS_DIR / "train.csv",
            DEFAULT_SPLITS_DIR / "val.csv",
            DEFAULT_SPLITS_DIR / "test.csv",
        ]

    for p in [source_path, *split_paths]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Required dataset file missing: {p}")

    if temp_parent_dir is None:
        temp_parent_dir = Path(split_paths[0]).parent

    src_header = pd.read_csv(source_path, nrows=0).columns.tolist()
    if len(src_header) != EXPECTED_COLUMNS or "Label" not in src_header:
        raise ValueError("Source dataset schema invalid.")
    features = [c for c in src_header if c != "Label"]
    if len(features) != EXPECTED_FEATURES:
        raise ValueError("Source dataset feature count invalid.")

    # Read source label counts for exact per-label conservation check.
    src_labels = Counter()
    for chunk in pd.read_csv(
        source_path,
        usecols=["Label"],
        chunksize=CHUNK_SIZE,
        dtype=str,
        na_filter=False,
    ):
        src_labels.update(chunk["Label"].astype(str).tolist())

    split_names = ("train", "val", "test")
    split_stats = {}
    unique_hashes_by_split = {}
    unique_counts_by_split = {}

    for name, path in zip(split_names, split_paths):
        print(f"Validating {name} file on disk: {Path(path).name}")
        st = _collect_split_stats_and_hashes(path, features, src_header)
        split_stats[name] = st
        uh, uc = np.unique(st["hashes"], return_counts=True)
        unique_hashes_by_split[name] = uh
        unique_counts_by_split[name] = uc

    total_rows = sum(split_stats[n]["row_count"] for n in split_names)
    total_missing = sum(split_stats[n]["missing_total"] for n in split_names)
    combined_missing_by_feat = Counter()
    combined_labels = Counter()
    blank_labels = 0
    for n in split_names:
        combined_missing_by_feat.update(split_stats[n]["missing_by_feature"])
        combined_labels.update(split_stats[n]["label_counts"])
        blank_labels += split_stats[n]["blank_labels"]

    all_classes_present_in_all_splits = all(
        set(split_stats[n]["label_counts"].keys()) == set(src_labels.keys())
        for n in split_names
    )

    # Cross-split feature hash intersection + exact 624-byte collision resolution.
    h_tr = unique_hashes_by_split["train"]
    h_va = unique_hashes_by_split["val"]
    h_te = unique_hashes_by_split["test"]

    cross_hashes = set(np.intersect1d(h_tr, h_va, assume_unique=True).tolist())
    cross_hashes.update(np.intersect1d(h_tr, h_te, assume_unique=True).tolist())
    cross_hashes.update(np.intersect1d(h_va, h_te, assume_unique=True).tolist())

    resolved_cross_collisions = 0
    cross_split_exact_leaks = 0
    if cross_hashes:
        key_splits, _ = _resolve_exact_keys_for_hashes(
            split_paths, features, cross_hashes
        )
        for splits_for_key in key_splits.values():
            if len(splits_for_key) > 1:
                cross_split_exact_leaks += 1
            else:
                resolved_cross_collisions += 1

    # Exact unique feature group counts inside each split.
    exact_groups_per_split = {}
    within_collisions = 0
    for name, path in zip(split_names, split_paths):
        eg, wc = _count_exact_unique_groups_in_split(
            path,
            features,
            unique_hashes_by_split[name],
            unique_counts_by_split[name],
        )
        exact_groups_per_split[name] = eg
        within_collisions += wc

    total_unique_groups = sum(exact_groups_per_split.values())

    # 2-batch 32-shard exact semantic multiset validation.
    print("Running 2-batch 32-shard exact semantic multiset validation...")
    verified_multiset_rows, multiset_collisions = verify_semantic_multiset(
        source_path=source_path,
        split_paths=split_paths,
        features=features,
        expected_columns=src_header,
        temp_parent_dir=temp_parent_dir,
    )

    # Optional split_assignments.npz verification.
    assignments_ok = True
    if assignments_path is not None:
        ap = Path(assignments_path)
        if not ap.exists():
            assignments_ok = False
        else:
            data = np.load(ap, allow_pickle=False)
            row_split = data["split"]
            row_group = data["group_id"]
            if len(row_split) != EXPECTED_RECORDS or len(row_group) != EXPECTED_RECORDS:
                assignments_ok = False
            else:
                # Verify every group_id maps to exactly one split without python dicts.
                order = np.argsort(row_group, kind="mergesort")
                sorted_g = row_group[order]
                sorted_s = row_split[order]
                diff_g = np.flatnonzero(sorted_g[1:] != sorted_g[:-1]) + 1
                starts = np.concatenate(([0], diff_g))
                ends = np.concatenate((diff_g, [len(sorted_g)]))
                if len(starts) != EXPECTED_UNIQUE_GROUPS:
                    assignments_ok = False
                else:
                    # Group is undivided iff min(split) == max(split) within each run.
                    split_min = np.minimum.reduceat(sorted_s, starts)
                    split_max = np.maximum.reduceat(sorted_s, starts)
                    if not np.array_equal(split_min, split_max):
                        assignments_ok = False

                counts_match = (
                    int((row_split == 0).sum()) == split_stats["train"]["row_count"]
                    and int((row_split == 1).sum()) == split_stats["val"]["row_count"]
                    and int((row_split == 2).sum()) == split_stats["test"]["row_count"]
                )
                assignments_ok = assignments_ok and counts_match

    repro_ok = True
    if (
        expected_reproducibility_sha256 is not None
        and recompute_reproducibility_sha256_fn is not None
    ):
        repro_ok = (
            recompute_reproducibility_sha256_fn() == expected_reproducibility_sha256
        )

    checks = {
        "Record conservation": total_rows == EXPECTED_RECORDS,
        "Per-label conservation": combined_labels == src_labels,
        "All 15 labels in every split": (
            len(src_labels) == EXPECTED_LABEL_COUNT
            and all_classes_present_in_all_splits
        ),
        "No blank labels": blank_labels == 0,
        "Missing value conservation": (
            total_missing == EXPECTED_MISSING_VALUES
            and dict(combined_missing_by_feat) == EXPECTED_MISSING_PER_FEATURE
        ),
        "Zero cross-split feature leakage": cross_split_exact_leaks == 0,
        "Unique feature-group conservation": (
            total_unique_groups == EXPECTED_UNIQUE_GROUPS
        ),
        "Exact semantic multiset identity": verified_multiset_rows == EXPECTED_RECORDS,
        "Split assignments consistent": assignments_ok,
        "Deterministic reproducibility": repro_ok,
    }

    return {
        "checks": checks,
        "split_stats": {
            n: {
                "row_count": split_stats[n]["row_count"],
                "unique_groups": exact_groups_per_split[n],
                "missing_total": split_stats[n]["missing_total"],
                "label_counts": dict(split_stats[n]["label_counts"]),
            }
            for n in split_names
        },
        "source_label_counts": dict(src_labels),
        "resolved_cross_collisions": resolved_cross_collisions,
        "within_split_collisions": within_collisions,
        "multiset_collision_buckets": multiset_collisions,
    }


def test_validate_and_parse_feature_series():
    """Focused in-memory tests for pre-parser Decimal validation and canonicalization."""
    accepted = pd.Series([
        "9007199254740992",
        "1e15",
        "1.23e-05",
        "-0.0",
        "NaN",
        "",
    ])
    parsed = validate_and_parse_feature_series(accepted, "TestFeature")
    assert parsed.dtype == np.dtype("<f8")
    assert parsed[0] == float(1 << 53)
    assert parsed[1] == 1e15
    assert parsed[2] == 1.23e-05
    assert parsed[3] == 0.0 and np.signbit(parsed[3])
    assert np.isnan(parsed[4]) and np.isnan(parsed[5])

    # Confirm canonicalize_features normalizes -0.0 -> +0.0 and NaN -> CANONICAL_NAN_U64.
    canon_df = pd.DataFrame({"TestFeature": ["-0.0", "NaN", ""]})
    canon_arr, canon_u64 = canonicalize_features(canon_df, ["TestFeature"])
    assert canon_arr.dtype == np.dtype("<f8")
    assert canon_u64[0, 0] == np.uint64(0)
    assert canon_u64[1, 0] == CANONICAL_NAN_U64
    assert canon_u64[2, 0] == CANONICAL_NAN_U64

    rejected_tokens = [
        "9007199254740993",
        "0000000000000009007199254740993",
        "9.007199254740993e15",
        "inf",
        "-Infinity",
    ]
    for tok in rejected_tokens:
        try:
            validate_and_parse_feature_series(pd.Series([tok]), "TestFeature")
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for token {tok!r}")


def main():
    print("Starting independent DeepShield split validation...\n")
    result = validate_split_files()

    print("\n========== SPLIT VALIDATION REPORT ==========")
    for name in ("train", "val", "test"):
        st = result["split_stats"][name]
        print(
            f"{name:>5s}: {st['row_count']:>10,} records | "
            f"{st['unique_groups']:>10,} unique groups | "
            f"{st['missing_total']:>5,} missing values"
        )

    print(
        f"\nResolved cross-split hash collisions: "
        f"{result['resolved_cross_collisions']:,}"
    )
    print(
        f"Resolved within-split hash collisions: "
        f"{result['within_split_collisions']:,}"
    )
    print(
        f"Resolved semantic multiset collision buckets: "
        f"{result['multiset_collision_buckets']:,}"
    )

    print("\n========== VALIDATION CHECKS ==========")
    for check_name, passed in result["checks"].items():
        print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")

    if not all(result["checks"].values()):
        raise RuntimeError("Split validation FAILED.")

    print("\nSPLIT VALIDATION PASSED")


if __name__ == "__main__":
    main()
