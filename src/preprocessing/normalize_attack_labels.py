from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data/processed/deepshield_work"
REPORTS = WORK / "reports/splits"
STAGE = WORK / ".normalization_staging"

CHUNK_SIZE = 50_000

MAPPING = {
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd XSS": "Web Attack - XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
}

CSV_FILES = {
    "source_conflict_free_dataset.csv": WORK / "source_conflict_free_dataset.csv",
    "train.csv": WORK / "train.csv",
    "val.csv": WORK / "val.csv",
    "test.csv": WORK / "test.csv",
}

NPZ_NAME = "split_assignments.npz"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_csv(src, dst):
    before = Counter()
    after = Counter()
    rows = 0
    columns = None

    for i, chunk in enumerate(pd.read_csv(
        src, chunksize=CHUNK_SIZE, dtype=str, na_filter=False
    )):
        if "Label" not in chunk.columns:
            raise ValueError(f"Missing Label column in {src}")

        if columns is None:
            columns = chunk.columns.tolist()

        labels = chunk["Label"]
        before.update(labels.tolist())

        chunk["Label"] = labels.replace(MAPPING)
        after.update(chunk["Label"].tolist())

        rows += len(chunk)

        chunk.to_csv(
            dst,
            mode="w" if i == 0 else "a",
            header=(i == 0),
            index=False,
        )

    return rows, columns, before, after


def main():
    if not WORK.is_dir():
        raise FileNotFoundError(WORK)

    if STAGE.exists():
        raise FileExistsError(
            f"Staging directory already exists: {STAGE}. "
            "Inspect it before removing anything."
        )

    if set(CSV_FILES) - {p.name for p in WORK.iterdir()}:
        raise FileNotFoundError("One or more working CSV files are missing.")

    STAGE.mkdir()

    try:
        print("1. Normalizing staged CSV copies...")
        csv_results = {}

        for name, source in CSV_FILES.items():
            staged = STAGE / name
            result = normalize_csv(source, staged)
            csv_results[name] = result

            rows, columns, before, after = result
            print(f"  {name}: {rows:,} records")

            for old, new in MAPPING.items():
                if before[old] != after[new]:
                    raise ValueError(
                        f"Unexpected count for {new!r} in {name}"
                    )

                if after[old] != 0:
                    raise ValueError(f"Old label remains in {name}: {old!r}")

        # Validate source and split label conservation.
        source_counts = csv_results["source_conflict_free_dataset.csv"][3]

        combined_split_counts = Counter()
        for name in ("train.csv", "val.csv", "test.csv"):
            combined_split_counts.update(csv_results[name][3])

        if source_counts != combined_split_counts:
            raise ValueError("Source and split label counts differ.")

        # Verify all non-label columns and schema are unchanged.
        print("2. Checking schemas and record counts...")
        for name, result in csv_results.items():
            rows, columns, before, after = result
            original_header = pd.read_csv(CSV_FILES[name], nrows=0).columns.tolist()
            if columns != original_header:
                raise ValueError(f"Column schema changed in {name}")

        # Update NPZ label strings while preserving every other array.
        print("3. Updating staged assignment label names...")
        original_npz = WORK / NPZ_NAME

        with np.load(original_npz, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}

        required = {"row_index", "group_id", "split", "label_id", "labels"}
        if set(arrays) != required:
            raise ValueError("Unexpected NPZ structure.")

        old_labels = arrays["labels"].astype(str)
        new_labels = np.array(
            [MAPPING.get(label, label) for label in old_labels],
            dtype=str,
        )

        if len(set(new_labels.tolist())) != len(new_labels):
            raise ValueError("Label normalization created duplicate class names.")

        if set(new_labels.tolist()) != set(source_counts):
            raise ValueError("NPZ labels do not match normalized source labels.")

        arrays["labels"] = new_labels

        if not np.array_equal(arrays["row_index"], np.arange(len(arrays["row_index"]))):
            raise ValueError("Unexpected row_index sequence.")

        if not (
            len(arrays["row_index"])
            == len(arrays["group_id"])
            == len(arrays["split"])
            == len(arrays["label_id"])
            == 2_823_723
        ):
            raise ValueError("Assignment array lengths are inconsistent.")

        if arrays["label_id"].min() < 0 or arrays["label_id"].max() >= len(new_labels):
            raise ValueError("Invalid label_id in assignments.")

        np.savez_compressed(STAGE / NPZ_NAME, **arrays)

        # Preserve and update reports.
        print("4. Updating staged reports...")
        for report in REPORTS.iterdir():
            if not report.is_file():
                continue

            staged_report = STAGE / report.name
            if report.suffix.lower() == ".json":
                metadata = json.loads(report.read_text(encoding="utf-8"))

                overrides = metadata.get("rare_class_overrides", {})
                metadata["rare_class_overrides"] = {
                    MAPPING.get(k, k): v for k, v in overrides.items()
                }

                metadata["label_normalization"] = {
                    "mapping": MAPPING,
                    "note": "Original replacement characters were normalized; original punctuation is not inferred.",
                }

                staged_report.write_text(
                    json.dumps(metadata, indent=2) + "\n",
                    encoding="utf-8",
                )
            else:
                text = report.read_text(encoding="utf-8")
                for old, new in MAPPING.items():
                    text = text.replace(old, new)
                staged_report.write_text(text, encoding="utf-8")

        # Independent staged checks.
        print("5. Validating staged outputs...")
        for name, source in CSV_FILES.items():
            staged = STAGE / name
            if sha256(source) == sha256(staged):
                raise ValueError(f"Expected label changes but no change found in {name}")

            rows = sum(
                len(chunk)
                for chunk in pd.read_csv(
                    staged, usecols=["Label"], chunksize=CHUNK_SIZE,
                    dtype=str, na_filter=False
                )
            )
            if rows != csv_results[name][0]:
                raise ValueError(f"Record count changed in {name}")

        with np.load(STAGE / NPZ_NAME, allow_pickle=False) as check:
            for key in ("row_index", "group_id", "split", "label_id"):
                if not np.array_equal(arrays[key], check[key]):
                    raise ValueError(f"Assignment array changed: {key}")

            if not np.array_equal(new_labels, check["labels"]):
                raise ValueError("NPZ labels verification failed.")

        # Promote only after all checks pass.
        print("6. Promoting validated staged files...")
        for name in CSV_FILES:
            os.replace(STAGE / name, WORK / name)

        os.replace(STAGE / NPZ_NAME, WORK / NPZ_NAME)

        for report in REPORTS.iterdir():
            staged_report = STAGE / report.name
            if staged_report.exists():
                os.replace(staged_report, report)

        shutil.rmtree(STAGE)

        print("\nPRIORITY 1 NORMALIZATION PASSED")
        print("Records preserved. Original datasets untouched.")
        print("Normalized labels:")
        for old, new in MAPPING.items():
            print(f"  {old!r} -> {new!r}")

    except Exception:
        print("\nFAILED: staged files retained for inspection.")
        raise


if __name__ == "__main__":
    main()
