
"""DeepShield: Analyze and verify same-label duplicate network flows."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data/raw/CIC-IDS2017/MachineLearningCSV/MachineLearningCVE"
)

CONFLICT_REPORT = PROJECT_ROOT / "reports/exact_label_conflicts.csv"

REPORT_DIR = PROJECT_ROOT / "reports/duplicate_analysis"

DATABASE = REPORT_DIR / "duplicate_analysis.db"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 50_000

EXPECTED_RAW_RECORDS = 2_830_743
EXPECTED_RECORDS = 2_823_723
EXPECTED_FEATURES = 78
EXPECTED_CONFLICT_GROUPS = 698
EXPECTED_CONFLICT_RECORDS = 7_020

METADATA_COLUMNS = {
    "feature_hash",
    "total_records",
    "number_of_labels",
    "labels",
}


# --------------------------------------------------
# FEATURE NORMALIZATION
# --------------------------------------------------

def normalize_features(df, features):
    """Normalize features consistently with conflict removal."""

    result = df[features].copy()

    for column in features:
        result[column] = pd.to_numeric(
            result[column],
            errors="raise"
        ).astype("float64")

    result.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    return result


def row_key(values):
    """Create a canonical exact representation of a feature row."""

    result = []

    for value in values:
        if not np.isfinite(value):
            result.append(None)
        else:
            number = float(value)
            result.append(0.0 if number == 0.0 else number)

    return tuple(result)
def serialize_row_key(values):
    """Serialize an exact feature key for SQLite storage."""

    return json.dumps(
        values,
        separators=(",", ":"),
        allow_nan=False
    )


# --------------------------------------------------
# LOAD VERIFIED CONFLICT GROUPS
# --------------------------------------------------

def load_conflict_groups(features):
    """Load verified conflicting groups and their candidate hashes."""

    if not CONFLICT_REPORT.exists():
        raise FileNotFoundError(
            f"Conflict report not found: {CONFLICT_REPORT}"
        )

    report = pd.read_csv(CONFLICT_REPORT)

    report_features = [
        column
        for column in report.columns
        if column not in METADATA_COLUMNS
    ]

    if report_features != features:
        raise ValueError(
            "Conflict report feature names or order do not match."
        )

    if len(report) != EXPECTED_CONFLICT_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_CONFLICT_GROUPS} conflict groups, "
            f"found {len(report)}"
        )

    normalized = normalize_features(report, features)

    conflict_keys = {
        row_key(values)
        for values in normalized.itertuples(
            index=False,
            name=None
        )
    }

    if len(conflict_keys) != EXPECTED_CONFLICT_GROUPS:
        raise ValueError(
            "Duplicate or invalid groups found in conflict report."
        )

    conflict_hashes = set(
        pd.util.hash_pandas_object(
            normalized,
            index=False
        ).astype("uint64").astype(str)
    )

    print(f"Verified conflict groups: {len(conflict_keys)}")
    print(f"Conflict candidate hashes: {len(conflict_hashes)}")

    return conflict_keys, conflict_hashes


# --------------------------------------------------
# LOAD AND VALIDATE DATASET FEATURES
# --------------------------------------------------

def load_features():
    """Load feature names and validate the dataset structure."""

    cleaned_dataset = (
        PROJECT_ROOT / "data/processed/cleaned_dataset.csv"
    )

    if not cleaned_dataset.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {cleaned_dataset}"
        )

    columns = pd.read_csv(
        cleaned_dataset,
        nrows=0
    ).columns.tolist()

    if "Label" not in columns:
        raise ValueError("Label column is missing.")

    features = [
        column for column in columns
        if column != "Label"
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"found {len(features)}"
        )

    print(f"Dataset features validated: {len(features)}")

    return features


# --------------------------------------------------
# SQLITE DATABASE
# --------------------------------------------------

def initialize_database():
    """Create temporary SQLite tables for duplicate analysis."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if DATABASE.exists():
        raise FileExistsError(
            f"Analysis database already exists: {DATABASE}\n"
            "Inspect it before deleting or replacing it."
        )

    connection = sqlite3.connect(DATABASE)

    try:
        connection.execute("""
            CREATE TABLE hash_stats (
                feature_hash TEXT NOT NULL,
                label TEXT NOT NULL,
                source_file TEXT NOT NULL,
                total_records INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (
                    feature_hash,
                    label,
                    source_file
                )
            )
        """)

        connection.execute("""
            CREATE TABLE exact_groups (
                feature_key TEXT NOT NULL,
                feature_hash TEXT NOT NULL,
                label TEXT NOT NULL,
                source_file TEXT NOT NULL,
                total_records INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (
                    feature_key,
                    label,
                    source_file
                )
            )
        """)

        connection.commit()

    except Exception:
        connection.close()
        DATABASE.unlink(missing_ok=True)
        raise

    print(f"SQLite database initialized: {DATABASE}")

    return connection


# --------------------------------------------------
# FIRST PASS: SCAN AND AGGREGATE HASHES
# --------------------------------------------------

def scan_candidate_hashes(
    connection,
    features,
    conflict_groups,
    conflict_hashes
):
    """Scan raw CSV files and aggregate hash, label and source counts."""

    files = sorted(RAW_DIR.glob("*.csv"))

    if len(files) != 8:
        raise RuntimeError(
            f"Expected 8 raw CSV files, found {len(files)}"
        )

    total_scanned = 0
    excluded_records = 0

    print("\nStarting first-pass duplicate scan...\n")

    for file in files:

        print(f"\nProcessing: {file.name}")

        for chunk in pd.read_csv(
            file,
            chunksize=CHUNK_SIZE
        ):

            chunk.columns = chunk.columns.str.strip()

            chunk["Label"] = (
                chunk["Label"].astype("string").str.strip()
            )

            normalized = normalize_features(chunk, features)

            hashes = pd.util.hash_pandas_object(
                normalized,
                index=False
            ).astype("uint64").astype(str)

            keep_mask = np.ones(len(chunk), dtype=bool)

            # Hashes identify candidates only.
            # Exact feature comparison decides exclusion.
            candidates = np.flatnonzero(
                hashes.isin(conflict_hashes).to_numpy()
            )

            for position in candidates:

                key = row_key(
                    normalized.iloc[position].to_numpy()
                )

                if key in conflict_groups:
                    keep_mask[position] = False

            excluded_records += int((~keep_mask).sum())

            # Aggregate by hash, label and source file.
            chunk_data = pd.DataFrame({
                "feature_hash": hashes.loc[keep_mask].to_numpy(),
                "label": (
                    chunk.loc[keep_mask, "Label"]
                    .astype(str)
                    .to_numpy()
                ),
                "source_file": file.name
            })

            grouped = (
                chunk_data
                .groupby(
                    [
                        "feature_hash",
                        "label",
                        "source_file"
                    ],
                    sort=False
                )
                .size()
                .reset_index(name="total_records")
            )

            rows = list(
                grouped.itertuples(
                    index=False,
                    name=None
                )
            )

            connection.executemany("""
                INSERT INTO hash_stats (
                    feature_hash,
                    label,
                    source_file,
                    total_records
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT (
                    feature_hash,
                    label,
                    source_file
                )
                DO UPDATE SET
                    total_records =
                        total_records + excluded.total_records
            """, rows)

            total_scanned += len(chunk)

        connection.commit()

        print(f"Completed: {file.name}")

    print("\n========== FIRST-PASS VALIDATION ==========")

    print(f"Raw records scanned: {total_scanned:,}")
    print(f"Conflicting records excluded: {excluded_records:,}")
    print(
        f"Remaining records: "
        f"{total_scanned - excluded_records:,}"
    )

    if total_scanned != EXPECTED_RAW_RECORDS:
        raise RuntimeError("Raw record count validation failed.")

    if excluded_records != EXPECTED_CONFLICT_RECORDS:
        raise RuntimeError("Conflict removal count validation failed.")

    if total_scanned - excluded_records != EXPECTED_RECORDS:
        raise RuntimeError("Remaining record count validation failed.")

    print("\nFIRST-PASS VALIDATION PASSED")



# --------------------------------------------------
# SECOND PASS: EXACT DUPLICATE VERIFICATION
# --------------------------------------------------

def verify_exact_duplicates(
    connection,
    features,
    conflict_groups
):
    """Verify candidate hashes using exact feature-value comparison."""

    files = sorted(RAW_DIR.glob("*.csv"))

    # Retrieve hashes that appear more than once.
    candidate_hashes = {
        row[0]
        for row in connection.execute("""
            SELECT feature_hash
            FROM hash_stats
            GROUP BY feature_hash
            HAVING SUM(total_records) > 1
        """)
    }

    if not candidate_hashes:
        raise RuntimeError("No duplicate candidate hashes found.")

    print("\n========== SECOND PASS ==========")
    print(f"Candidate hashes: {len(candidate_hashes):,}")

    total_scanned = 0
    candidate_records = 0
    excluded_records = 0
    exact_candidate_records = 0

    for file in files:

        print(f"\nVerifying: {file.name}")

        for chunk in pd.read_csv(
            file,
            chunksize=CHUNK_SIZE
        ):

            chunk.columns = chunk.columns.str.strip()

            chunk["Label"] = (
                chunk["Label"].astype("string").str.strip()
            )

            normalized = normalize_features(chunk, features)

            hashes = pd.util.hash_pandas_object(
                normalized,
                index=False
            ).astype("uint64").astype(str)

            total_scanned += len(chunk)

            # Only inspect records belonging to candidate hashes.
            positions = np.flatnonzero(
                hashes.isin(candidate_hashes).to_numpy()
            )

            candidate_records += len(positions)

            exact_rows = []

            for position in positions:

                feature_values = (
                    normalized.iloc[position].to_numpy()
                )

                key = row_key(feature_values)

                # Exclude previously verified conflicting groups.
                if key in conflict_groups:
                    excluded_records += 1
                    continue

                exact_candidate_records += 1

                feature_key = serialize_row_key(key)

                exact_rows.append((
                    feature_key,
                    str(hashes.iloc[position]),
                    str(chunk.iloc[position]["Label"]),
                    file.name
                ))

            if not exact_rows:
                continue

            # Aggregate exact feature keys by label and source.
            exact_df = pd.DataFrame(
                exact_rows,
                columns=[
                    "feature_key",
                    "feature_hash",
                    "label",
                    "source_file"
                ]
            )

            grouped = (
                exact_df
                .groupby(
                    [
                        "feature_key",
                        "feature_hash",
                        "label",
                        "source_file"
                    ],
                    sort=False
                )
                .size()
                .reset_index(name="total_records")
            )

            rows = list(
                grouped.itertuples(
                    index=False,
                    name=None
                )
            )

            connection.executemany("""
                INSERT INTO exact_groups (
                    feature_key,
                    feature_hash,
                    label,
                    source_file,
                    total_records
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (
                    feature_key,
                    label,
                    source_file
                )
                DO UPDATE SET
                    total_records =
                        total_records + excluded.total_records
            """, rows)

        connection.commit()

        print(f"Completed: {file.name}")

    print("\n========== SECOND-PASS VALIDATION ==========")

    print(f"Raw records scanned: {total_scanned:,}")
    print(f"Hash candidate records: {candidate_records:,}")
    print(f"Conflicting records excluded: {excluded_records:,}")
    print(f"Exact candidate records: {exact_candidate_records:,}")

    if total_scanned != EXPECTED_RAW_RECORDS:
        raise RuntimeError(
            "Second-pass raw record count validation failed."
        )

    if excluded_records != EXPECTED_CONFLICT_RECORDS:
        raise RuntimeError(
            "Second-pass conflict exclusion validation failed."
        )

    if total_scanned - excluded_records != EXPECTED_RECORDS:
        raise RuntimeError(
            "Second-pass remaining record count validation failed."
        )

    print("\nSECOND-PASS VALIDATION PASSED")

    print(
        "\nExact feature groups stored in SQLite:",
        connection.execute(
            "SELECT COUNT(*) FROM exact_groups"
        ).fetchone()[0]
    )



def main():
    print("========== DeepShield Duplicate Analysis ==========")

    features = load_features()

    conflict_groups, conflict_hashes = load_conflict_groups(
        features
    )

    connection = initialize_database()

    try:
        # First pass: identify repeated hash candidates.
        scan_candidate_hashes(
            connection,
            features,
            conflict_groups,
            conflict_hashes
        )

        # Second pass: verify exact feature equality.
        verify_exact_duplicates(
            connection,
            features,
            conflict_groups
        )

    finally:
        connection.close()

    print("\nFirst and second passes completed successfully.")


if __name__ == "__main__":
    main()





