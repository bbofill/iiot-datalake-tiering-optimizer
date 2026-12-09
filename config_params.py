"""Calibrated system and empirical Parquet parameters for the Cloud Data Lake model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_CONFIG_PATH = Path(__file__).with_name("config_params.json")

with _CONFIG_PATH.open("r", encoding="utf-8") as _fh:
    _RAW: dict[str, Any] = json.load(_fh)

METADATA: dict[str, Any] = _RAW["metadata"]
TIERS: list[dict[str, Any]] = _RAW["tiers"]
PARTITIONS: list[dict[str, Any]] = _RAW["partitions"]
CALIBRATION: dict[str, Any] = _RAW["calibration"]
CODEC_LOOKUP: list[dict[str, Any]] = _RAW["codec_lookup"]

N_PARTITIONS: int = len(PARTITIONS)
N_TIERS: int = len(TIERS)

PARTITION_IDS: list[str] = [p["id"] for p in PARTITIONS]
PARTITION_NAMES: list[str] = [p["name"] for p in PARTITIONS]
TIER_IDS: list[str] = [t["id"] for t in TIERS]
TIER_NAMES: list[str] = [t["name"] for t in TIERS]

# Partition vectors (length N)
D: np.ndarray = np.array([p["D"] for p in PARTITIONS], dtype=float)
f: np.ndarray = np.array([p["f"] for p in PARTITIONS], dtype=float)
T: np.ndarray = np.array([p["T"] for p in PARTITIONS], dtype=float)

# Tier vectors (length 3)
S: np.ndarray = np.array([t["S"] for t in TIERS], dtype=float)
c_stor: np.ndarray = np.array([t["c_stor"] for t in TIERS], dtype=float)
c_acc: np.ndarray = np.array([t["c_acc"] for t in TIERS], dtype=float)
L: np.ndarray = np.array([t["L"] for t in TIERS], dtype=float)
B: np.ndarray = np.array([t["B"] for t in TIERS], dtype=float)

# Calibrated empirical constants
ALPHA: float = float(CALIBRATION["alpha"])
BETA: float = float(CALIBRATION["beta"])
R_MAX: float = float(CALIBRATION["r_max"])


def get_params() -> dict[str, Any]:
    """Return a structured dictionary with all calibrated arrays and constants."""
    return {
        "N": N_PARTITIONS,
        "M": N_TIERS,
        "D": D.copy(),
        "f": f.copy(),
        "T": T.copy(),
        "S": S.copy(),
        "c_stor": c_stor.copy(),
        "c_acc": c_acc.copy(),
        "L": L.copy(),
        "B": B.copy(),
        "alpha": ALPHA,
        "beta": BETA,
        "r_max": R_MAX,
        "tier_names": list(TIER_NAMES),
        "partition_names": list(PARTITION_NAMES),
    }


def project_r_to_codec(r_val: float) -> dict[str, Any]:
    """Map a continuous compression factor r_ij* to the closest discrete Parquet codec."""
    return min(CODEC_LOOKUP, key=lambda item: abs(item["ratio"] - float(r_val)))
