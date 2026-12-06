from pathlib import Path
import os
import shutil
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data/processed/deepshield_work"
STAGE = WORK / ".invalid_value_staging"
CHUNK_SIZE = 50_000

FILES = ["train.csv", "val.csv", "test.csv"]

INVALID_NEGATIVE_FEATURES = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Fwd Header Length",
    "Fwd Header Length.1",
    "Bwd Header Length",
    "min_seg_size_forward",
]

def main():
    if STAGE.exists():
        raise FileExistsError(f"Staging directory exists: {STAGE}")

    for name in FILES:
        if not (WORK / name).is_file():
            raise FileNotFoundError(WORK / name)

    STAGE.mkdir()
    summary = {}

    try:
        for name in FILES:
            source = WORK / name
            output = STAGE / name
            counts = {feature: 0 for feature in INVALID_NEGATIVE_FEATURES}
            rows = 0

            for index, chunk in enumerate(pd.read_csv(
                source, chunksize=CHUNK_SIZE
            )):
                missing = set(INVALID_NEGATIVE_FEATURES) - set(chunk.columns)
                if missing:
                    raise ValueError(f"Missing columns: {sorted(missing)}")

                for feature in INVALID_NEGATIVE_FEATURES:
                    values = pd.to_numeric(chunk[feature], errors="raise")
                    mask = values < 0
                    counts[feature] += int(mask.sum())
                    chunk.loc[mask, feature] = np.nan

                rows += len(chunk)
                chunk.to_csv(
                    output,
                    mode="w" if index == 0 else "a",
                    header=(index == 0),
                    index=False,
                )

            summary[name] = {"rows": rows, "converted": counts}
            print(f"{name}: {rows:,} rows processed")

        # Validate staged outputs.
        print("\nValidating staged datasets...")
        for name in FILES:
            staged = STAGE / name
            remaining = {feature: 0 for feature in INVALID_NEGATIVE_FEATURES}
            rows = 0

            for chunk in pd.read_csv(staged, chunksize=CHUNK_SIZE):
                rows += len(chunk)
                for feature in INVALID_NEGATIVE_FEATURES:
                    remaining[feature] += int(
                        (pd.to_numeric(chunk[feature], errors="raise") < 0).sum()
                    )

            if rows != summary[name]["rows"]:
                raise ValueError(f"Row count changed: {name}")

            if any(remaining.values()):
                raise ValueError(f"Negative values remain in {name}: {remaining}")

            print(f"  {name}: row count preserved; invalid negatives = 0")

        # Confirm the initial-window sentinel values were preserved.
        for name in FILES:
            original = pd.read_csv(
                WORK / name,
                usecols=[
                    "Init_Win_bytes_forward",
                    "Init_Win_bytes_backward",
                ],
            )
            staged = pd.read_csv(
                STAGE / name,
                usecols=[
                    "Init_Win_bytes_forward",
                    "Init_Win_bytes_backward",
                ],
            )
            if not original.equals(staged):
                raise ValueError(f"Initial-window values changed: {name}")

        # Preserve original split CSVs before promotion.
        backup = WORK / ".pre_invalid_value_backup"
        if backup.exists():
            raise FileExistsError(f"Backup already exists: {backup}")

        backup.mkdir()
        for name in FILES:
            shutil.copy2(WORK / name, backup / name)

        try:
            for name in FILES:
                os.replace(STAGE / name, WORK / name)
        except Exception:
            for name in FILES:
                if (backup / name).exists():
                    shutil.copy2(backup / name, WORK / name)
            raise

        shutil.rmtree(STAGE)

        print("\nPRIORITY 2 TRANSFORMATION PASSED")
        print("Original split CSVs backed up.")
        print("Initial-window -1 sentinel values preserved.")
        print("Invalid negative values converted to missing values.")
        print("\nConversion counts:")
        for name, data in summary.items():
            print(f"\n{name}")
            for feature, count in data["converted"].items():
                if count:
                    print(f"  {feature}: {count:,}")

    except Exception:
        print(f"\nFAILED. Staged files retained at: {STAGE}")
        raise

if __name__ == "__main__":
    main()
