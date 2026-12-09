"""Tests for system parameters, NASA CMAPSS scaling, and empirical Parquet calibration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config_params as cp  # noqa: E402
from src.calibration import (  # noqa: E402
    _mark_pareto_frontier,
    calibrate_alpha_beta,
    get_system_parameters,
)


class TestConfigAndCalibration(unittest.TestCase):
    """Validate parameter homogeneity, theoretical feasibility, and empirical curve_fit."""

    def test_total_monthly_volume_is_10_tb(self) -> None:
        self.assertEqual(cp.N_PARTITIONS, 5)
        self.assertEqual(cp.N_TIERS, 3)
        self.assertAlmostEqual(float(np.sum(cp.D)), 10.0, places=9)
        self.assertTrue(np.all(cp.D > 0.0))
        self.assertTrue(np.all(cp.f > 0.0))

    def test_tier_monotonicity_and_positive_parameters(self) -> None:
        # Storage cost decreases Hot -> Warm -> Cold; access cost and latency increase
        self.assertTrue(cp.c_stor[0] > cp.c_stor[1] > cp.c_stor[2] > 0.0)
        self.assertTrue(0.0 <= cp.c_acc[0] < cp.c_acc[1] < cp.c_acc[2])
        self.assertTrue(0.0 <= cp.L[0] < cp.L[1] < cp.L[2])
        self.assertTrue(cp.B[0] > cp.B[1] > cp.B[2] > 0.0)
        self.assertTrue(np.all(cp.S > 0.0))

    def test_section_8_1_theoretical_feasibility_and_slater(self) -> None:
        min_compressed = float(np.sum(cp.D) / cp.R_MAX)
        total_capacity = float(np.sum(cp.S))
        self.assertGreaterEqual(total_capacity, min_compressed)

        min_hot_times = cp.L[0] + cp.D / cp.B[0]
        for i in range(cp.N_PARTITIONS):
            self.assertGreater(
                float(cp.T[i]),
                float(min_hot_times[i]),
                msg=f"Partition P{i+1} violates strict Slater SLA condition",
            )

    def test_calibrated_constants_and_codec_projection(self) -> None:
        self.assertGreater(cp.ALPHA, 0.0)
        self.assertGreater(cp.BETA, 0.0)
        self.assertGreater(cp.R_MAX, 5.0)

        none_proj = cp.project_r_to_codec(1.0)
        self.assertEqual(none_proj["codec"], "NONE")
        self.assertAlmostEqual(float(none_proj["ratio"]), 1.0, places=6)

        max_proj = cp.project_r_to_codec(cp.R_MAX)
        self.assertEqual(max_proj["label"], "ZSTD_19")
        self.assertAlmostEqual(float(max_proj["ratio"]), cp.R_MAX, places=6)

    def test_sensor_analysis_and_deterministic_curve_fit(self) -> None:
        sensor_csv = REPO_ROOT / "results" / "sensor_analysis.csv"
        bench_csv = REPO_ROOT / "results" / "parquet_benchmark.csv"
        self.assertTrue(sensor_csv.exists())
        self.assertTrue(bench_csv.exists())

        s_df = pd.read_csv(sensor_csv)
        self.assertEqual(len(s_df), 21)
        self.assertEqual(int(s_df["is_constant"].sum()), 6)
        self.assertEqual(int((~s_df["is_constant"]).sum()), 15)

        b_df = pd.read_csv(bench_csv)
        self.assertEqual(len(b_df), 22)
        b_df["is_pareto_cpu"] = _mark_pareto_frontier(b_df, "rel_cpu_cost")
        b_df["is_pareto_read"] = _mark_pareto_frontier(b_df, "rel_read_time")

        cal = calibrate_alpha_beta(b_df, get_system_parameters(), lifetime_reads=100.0)
        self.assertAlmostEqual(cal["alpha"], cp.ALPHA, places=9)
        self.assertAlmostEqual(cal["beta"], cp.BETA, places=9)
        self.assertAlmostEqual(cal["r_max"], cp.R_MAX, places=9)
        self.assertGreater(cal["alpha_r2"], 0.70)
        self.assertGreater(cal["beta_r2"], 0.95)


if __name__ == "__main__":
    unittest.main()
