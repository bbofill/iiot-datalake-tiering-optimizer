"""Tests for analytical derivatives, multi-start solvers, KKT conditions, and duality."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kkt import (  # noqa: E402
    compute_dual_lower_bound,
    extract_and_verify_kkt,
    verify_shadow_prices_fd,
)
from src.model import DataLakeOptimizationModel  # noqa: E402
from src.pgd import project_simplex_rows, solve_pgd  # noqa: E402
from src.solvers import (  # noqa: E402
    generate_multistart_points,
    solve_datalake_optimization,
    solve_slsqp,
)


class TestModelAndKKT(unittest.TestCase):
    """Validate analytical calculus, solver convergence, KKT residuals, and zero duality gap."""

    def setUp(self) -> None:
        self.model = DataLakeOptimizationModel()

    def test_analytical_gradient_and_jacobians_match_finite_differences(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.dirichlet(np.ones(self.model.M), size=self.model.N)
        r = rng.uniform(1.2, self.model.r_max - 0.2, size=(self.model.N, self.model.M))
        z = self.model.pack(x, r)
        eps = 1e-6

        grad_exact = self.model.gradient(z)
        jac_cap_exact = self.model.jac_cap(z)
        jac_lat_exact = self.model.jac_lat(z)

        grad_fd = np.zeros_like(z)
        jac_cap_fd = np.zeros_like(jac_cap_exact)
        jac_lat_fd = np.zeros_like(jac_lat_exact)

        for k in range(self.model.n_vars):
            zp = z.copy()
            zm = z.copy()
            zp[k] += eps
            zm[k] -= eps
            grad_fd[k] = (self.model.objective(zp) - self.model.objective(zm)) / (2.0 * eps)
            jac_cap_fd[:, k] = (self.model.g_cap(zp) - self.model.g_cap(zm)) / (2.0 * eps)
            jac_lat_fd[:, k] = (self.model.g_lat(zp) - self.model.g_lat(zm)) / (2.0 * eps)

        np.testing.assert_allclose(grad_exact, grad_fd, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jac_cap_exact, jac_cap_fd, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jac_lat_exact, jac_lat_fd, rtol=1e-6, atol=1e-6)

    def test_simplex_projection_exactness(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.normal(0.0, 3.0, size=(8, 3))
        proj = project_simplex_rows(mat)
        self.assertTrue(np.all(proj >= -1e-15))
        np.testing.assert_allclose(np.sum(proj, axis=1), np.ones(8), atol=1e-12)

    def test_global_optimum_kkt_and_duality_certificate(self) -> None:
        res = solve_datalake_optimization(n_starts=4, seed=42, method="both", verify_kkt=True)
        self.assertTrue(res["feasible"])
        self.assertAlmostEqual(res["cost_opt"], 183.408679, places=4)

        x_opt = res["x_opt"]
        r_opt = res["r_opt"]
        # Conservation sum_j x_{ij} = 1 and box bounds
        np.testing.assert_allclose(np.sum(x_opt, axis=1), np.ones(self.model.N), atol=1e-8)
        self.assertTrue(np.all(x_opt >= -1e-9) and np.all(x_opt <= 1.0 + 1e-9))
        self.assertTrue(np.all(r_opt >= 1.0 - 1e-9) and np.all(r_opt <= self.model.r_max + 1e-9))

        kkt = res["kkt"]
        self.assertTrue(kkt["kkt_satisfied"])
        self.assertTrue(kkt["stationarity"]["passed"])
        self.assertTrue(kkt["primal_feasibility"]["passed"])
        self.assertTrue(kkt["dual_feasibility"]["passed"])
        self.assertTrue(kkt["complementary_slackness"]["passed"])

        duality = res["duality"]
        self.assertTrue(duality["globally_optimal_certified"])
        self.assertLess(abs(duality["abs_duality_gap_eur"]), 1e-4)

        # Active shadow prices: Hot capacity lambda_1* ~ 205.31, P2 SLA mu_2* ~ 0.1159
        lam = kkt["multipliers"]["lambda"]
        mu = kkt["multipliers"]["mu"]
        self.assertAlmostEqual(lam[0], 205.3074, places=2)
        self.assertAlmostEqual(lam[1], 0.0, places=4)
        self.assertAlmostEqual(lam[2], 0.0, places=4)
        self.assertAlmostEqual(mu[1], 0.1159, places=3)

        # Cross-verify shadow prices against finite differences
        z_best = self.model.pack(x_opt, r_opt)
        fd_checks = verify_shadow_prices_fd(self.model, res["cost_opt"], z_best, lam, mu)
        s1_check = next(item for item in fd_checks if item["parameter"].startswith("S_1"))
        t2_check = next(item for item in fd_checks if item["parameter"].startswith("T_2"))
        self.assertLess(s1_check["rel_error_pct"], 0.1)
        self.assertLess(t2_check["rel_error_pct"], 1.0)

    def test_pgd_and_slsqp_consistency(self) -> None:
        starts = generate_multistart_points(self.model, n_starts=3, seed=42)
        slsqp_res = solve_slsqp(self.model, starts[0]["z0"])
        pgd_res = solve_pgd(self.model, starts[0]["z0"])
        self.assertTrue(slsqp_res["success"])
        self.assertTrue(pgd_res["success"])
        self.assertLess(slsqp_res["max_primal_viol"], 1e-6)
        self.assertLess(pgd_res["max_primal_viol"], 1e-5)
        self.assertAlmostEqual(slsqp_res["cost"], 183.408679, places=4)

        # Verify independent least-squares KKT dual recovery on SLSQP solution
        kkt_lsq = extract_and_verify_kkt(
            self.model, slsqp_res["x"], slsqp_res["r"], multipliers=None, tol=5e-4
        )
        self.assertTrue(kkt_lsq["kkt_satisfied"])
        duality = compute_dual_lower_bound(
            self.model,
            kkt_lsq["multipliers"]["nu"],
            kkt_lsq["multipliers"]["lambda"],
            kkt_lsq["multipliers"]["mu"],
            primal_cost=slsqp_res["cost"],
        )
        self.assertTrue(duality["globally_optimal_certified"])


if __name__ == "__main__":
    unittest.main()
