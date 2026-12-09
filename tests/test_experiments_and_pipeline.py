"""Tests for baselines, discrete Parquet MILP refinement, and repository hygiene."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config_params as cp  # noqa: E402
from src.experiments import (  # noqa: E402
    evaluate_baselines,
    solve_discrete_parquet_milp,
    solve_fixed_compression_lp,
)
from src.model import DataLakeOptimizationModel  # noqa: E402


class TestExperimentsAndPipeline(unittest.TestCase):
    """Validate discrete Parquet MILP projection, baselines, and clean artifact structure."""

    def setUp(self) -> None:
        self.model = DataLakeOptimizationModel()

    def test_fixed_compression_lp_feasibility_regimes(self) -> None:
        # Uncompressed Data Lake (r=1.0) cannot simultaneously meet capacities and SLAs
        lp_none = solve_fixed_compression_lp(self.model, 1.0)
        self.assertFalse(lp_none["feasible"])

        # Uniform LZ4 is globally feasible
        lz4_ratio = next(c["ratio"] for c in cp.CODEC_LOOKUP if c["label"] == "LZ4")
        lp_lz4 = solve_fixed_compression_lp(self.model, lz4_ratio)
        self.assertTrue(lp_lz4["feasible"])
        self.assertLess(lp_lz4["evaluation"]["max_primal_violation"], 1e-6)
        self.assertGreater(lp_lz4["evaluation"]["total_cost_eur_month"], 183.408679)

    def test_naive_vs_sla_safe_discrete_parquet_milp(self) -> None:
        opt_path = REPO_ROOT / "results" / "optimal_solution.json"
        self.assertTrue(opt_path.exists())
        opt_data = json.loads(opt_path.read_text(encoding="utf-8"))
        x_star = np.asarray(opt_data["optimal_solution"]["x_star"], dtype=float)
        r_star = np.asarray(opt_data["optimal_solution"]["r_star"], dtype=float)
        c_star = float(opt_data["optimal_solution"]["C_star_eur_month"])

        # Naive nearest-codec rounding violates SLA on P2 (+5.35s)
        ev_cont = self.model.evaluate_solution(x_star, r_star)
        self.assertGreater(ev_cont["discrete_projection"]["max_sla_violation_s"], 5.0)
        self.assertFalse(ev_cont["discrete_projection"]["feasible_within_1e-2"])

        # Exact MILP SLA-Safe eliminates SLA and capacity violations completely
        milp_all = solve_discrete_parquet_milp(self.model, pareto_filter="none")
        self.assertTrue(milp_all["feasible"])
        self.assertLess(milp_all["max_capacity_violation_TB"], 1e-7)
        self.assertLess(milp_all["max_sla_violation_s"], 1e-7)
        self.assertGreaterEqual(milp_all["model_cost_eur_month"], c_star)
        self.assertLess(
            milp_all["model_cost_eur_month"],
            ev_cont["discrete_projection"]["total_cost_eur_month"],
        )

        # Strict Pareto-5 MILP also has zero theoretical AND empirical SLA violation
        milp_pareto = solve_discrete_parquet_milp(self.model, pareto_filter="strict")
        self.assertTrue(milp_pareto["feasible"])
        self.assertLess(milp_pareto["max_sla_violation_s"], 1e-7)
        self.assertLess(milp_pareto["empirical_max_sla_violation_s"], 1e-7)

        # Baselines evaluation includes optimum and naive/MILP scenarios coherently
        scenarios = evaluate_baselines(self.model, c_star, x_star, r_star)
        ids = {s["scenario_id"] for s in scenarios}
        self.assertIn("B1_HOT_NONE", ids)
        self.assertIn("B7_UNIFORM_LZ4", ids)
        self.assertIn("OPT_DISC_SAFE_ALL", ids)
        self.assertIn("OPT_CONT_GLOBAL", ids)

    def test_persisted_artifacts_and_no_persona_filenames(self) -> None:
        expected_results = [
            "sensor_analysis.csv",
            "parquet_benchmark.csv",
            "optimal_solution.json",
            "multistart_runs.csv",
            "solver_comparison.csv",
            "optimal_allocation.csv",
            "kkt_multipliers.csv",
            "baselines_comparison.csv",
            "discrete_refinement.json",
            "sensitivity_s1.csv",
            "sensitivity_sla_global.csv",
            "sensitivity_t2.csv",
            "sensitivity_joint_grid.csv",
            "experiments_summary.json",
        ]
        for fname in expected_results:
            fpath = REPO_ROOT / "results" / fname
            self.assertTrue(fpath.exists(), msg=f"Missing result artifact: {fname}")
            self.assertGreater(fpath.stat().st_size, 0)

        for idx in range(1, 9):
            matches = list((REPO_ROOT / "results" / "figures").glob(f"fig{idx}_*.png"))
            self.assertEqual(len(matches), 1, msg=f"Expected 1 figure for fig{idx}_*.png")
            self.assertGreater(matches[0].stat().st_size, 10_000)

        # Ensure no file in root, src/, docs/ (excluding references/), results/, scripts/, tests/ has 'persona' in its filename
        for folder in (
            REPO_ROOT,
            REPO_ROOT / "src",
            REPO_ROOT / "docs",
            REPO_ROOT / "results",
            REPO_ROOT / "scripts",
            REPO_ROOT / "tests",
        ):
            for item in folder.iterdir():
                if item.is_file():
                    self.assertNotIn(
                        "persona",
                        item.name.lower(),
                        msg=f"Found non-refactored filename containing 'persona': {item}",
                    )


if __name__ == "__main__":
    unittest.main()
