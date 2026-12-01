"""Generate duplicate-analysis reports from the existing SQLite database."""

import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports/duplicate_analysis"
DATABASE = REPORT_DIR / "duplicate_analysis.db"


def main():
    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    connection = sqlite3.connect(DATABASE)

    try:
        grouped = pd.read_sql_query(
            """
            SELECT
                feature_key,
                label,
                SUM(total_records) AS total_records,
                COUNT(DISTINCT source_file) AS source_files
            FROM exact_groups
            GROUP BY feature_key, label
            """,
            connection,
        )

        duplicates = grouped[
            grouped["total_records"] > 1
        ].copy()

        if duplicates.empty:
            raise RuntimeError("No duplicate groups found.")

        # 1. Overall summary
        summary = pd.DataFrame([{
            "exact_feature_label_groups": len(grouped),
            "duplicate_groups": len(duplicates),
            "records_in_duplicate_groups":
                int(duplicates["total_records"].sum()),
            "duplicate_records_beyond_first":
                int((duplicates["total_records"] - 1).sum()),
            "cross_file_duplicate_groups":
                int((duplicates["source_files"] > 1).sum()),
        }])

        summary.to_csv(
            REPORT_DIR / "duplicate_summary.csv",
            index=False,
        )

        # 2. Duplicates by label
        by_label = (
            duplicates.groupby("label")
            .agg(
                duplicate_groups=("label", "size"),
                records=("total_records", "sum"),
                records_beyond_first=(
                    "total_records",
                    lambda values: (values - 1).sum(),
                ),
                cross_file_groups=(
                    "source_files",
                    lambda values: (values > 1).sum(),
                ),
            )
            .reset_index()
            .sort_values(
                "records_beyond_first",
                ascending=False,
            )
        )

        by_label.to_csv(
            REPORT_DIR / "duplicates_by_label.csv",
            index=False,
        )

        # 3. Duplicates by source file
        by_file = pd.read_sql_query(
            """
            WITH global_groups AS (
                SELECT
                    feature_key,
                    label,
                    COUNT(DISTINCT source_file) AS source_files
                FROM exact_groups
                GROUP BY feature_key, label
            )
            SELECT
                e.source_file,
                SUM(e.total_records) AS candidate_records,
                COUNT(*) AS groups_present,
                SUM(
                    CASE WHEN e.total_records > 1
                    THEN 1 ELSE 0 END
                ) AS duplicate_groups_within_file,
                SUM(
                    CASE WHEN e.total_records > 1
                    THEN e.total_records - 1 ELSE 0 END
                ) AS repeated_records_within_file,
                SUM(
                    CASE WHEN g.source_files > 1
                    THEN 1 ELSE 0 END
                ) AS cross_file_groups_present
            FROM exact_groups e
            JOIN global_groups g
                ON e.feature_key = g.feature_key
                AND e.label = g.label
            GROUP BY e.source_file
            ORDER BY e.source_file
            """,
            connection,
        )

        by_file.to_csv(
            REPORT_DIR / "duplicates_by_file.csv",
            index=False,
        )

        # 4. Distribution by number of source files
        by_source_count = (
            duplicates.groupby("source_files")
            .agg(
                duplicate_groups=("label", "size"),
                total_records=("total_records", "sum"),
                records_beyond_first=(
                    "total_records",
                    lambda values: (values - 1).sum(),
                ),
            )
            .reset_index()
            .sort_values("source_files")
        )

        by_source_count.to_csv(
            REPORT_DIR / "cross_file_distribution.csv",
            index=False,
        )

        print("========== REPORT GENERATION ==========")
        print(f"Exact groups: {len(grouped):,}")
        print(f"Duplicate groups: {len(duplicates):,}")

        print("\nGenerated reports:")
        for filename in (
            "duplicate_summary.csv",
            "duplicates_by_label.csv",
            "duplicates_by_file.csv",
            "cross_file_distribution.csv",
        ):
            path = REPORT_DIR / filename
            print(f"{filename}: {path.stat().st_size:,} bytes")

        print("\nREPORT GENERATION PASSED")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
