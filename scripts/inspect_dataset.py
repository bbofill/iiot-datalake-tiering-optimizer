"""Quick standalone inspector for the NASA CMAPSS Turbofan telemetry dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_ROOT / "CMAPSSData" / "train_FD001.txt"


def main() -> None:
    cols = (
        ["unit_number", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(DATA_FILE, sep=r"\s+", header=None, names=cols)
    print(f"Dataset path: {DATA_FILE}")
    print(f"Shape: {df.shape} | Unique turbines: {df['unit_number'].nunique()}")
    print(df.head())


if __name__ == "__main__":
    main()
