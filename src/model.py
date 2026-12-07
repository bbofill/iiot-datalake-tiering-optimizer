"""Mathematical optimization model for the IIoT Cloud Data Lake tiering problem."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config_params as cp  # noqa: E402


class DataLakeOptimizationModel:
    """Biconvex nonlinear optimization model for multi-tier Parquet storage.

    Decision vector layout ``z`` of length ``2 * N * M``:
        - ``z[:N*M]`` flattened ``x`` (N x M) in ``[0, 1]``
        - ``z[N*M:]`` flattened ``r`` (N x M) in ``[1, r_max]``
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        cost_scale: float = 100.0,
    ) -> None:
        base = cp.get_params()
        if params is not None:
            for key, val in params.items():
                base[key] = val

        self.N: int = int(base["N"])
        self.M: int = int(base["M"])
        self.n_vars: int = 2 * self.N * self.M

        self.D: np.ndarray = np.asarray(base["D"], dtype=float).copy()
        self.f: np.ndarray = np.asarray(base["f"], dtype=float).copy()
        self.T: np.ndarray = np.asarray(base["T"], dtype=float).copy()
        self.S: np.ndarray = np.asarray(base["S"], dtype=float).copy()
        self.c_stor: np.ndarray = np.asarray(base["c_stor"], dtype=float).copy()
        self.c_acc: np.ndarray = np.asarray(base["c_acc"], dtype=float).copy()
        self.L: np.ndarray = np.asarray(base["L"], dtype=float).copy()
        self.B: np.ndarray = np.asarray(base["B"], dtype=float).copy()

        self.alpha: float = float(base["alpha"])
        self.beta: float = float(base["beta"])
        self.r_max: float = float(base["r_max"])
        self.cost_scale: float = float(cost_scale)

        self.tier_names: list[str] = list(base.get("tier_names", cp.TIER_NAMES))
        self.partition_names: list[str] = list(base.get("partition_names", cp.PARTITION_NAMES))
        self.tier_ids: list[str] = list(cp.TIER_IDS[: self.M])
        self.partition_ids: list[str] = list(cp.PARTITION_IDS[: self.N])

        # Constant equality Jacobian for sum_j x_{ij} = 1
        self.A_cov: np.ndarray = np.zeros((self.N, self.n_vars), dtype=float)
        for i in range(self.N):
            self.A_cov[i, i * self.M : (i + 1) * self.M] = 1.0

        self.lb: np.ndarray = np.concatenate(
            [np.zeros(self.N * self.M), np.ones(self.N * self.M)]
        )
        self.ub: np.ndarray = np.concatenate(
            [np.ones(self.N * self.M), np.full(self.N * self.M, self.r_max)]
        )

    def unpack(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split decision vector ``z`` into ``(x, r)`` matrices of shape ``(N, M)``."""
        arr = np.asarray(z, dtype=float)
        nm = self.N * self.M
        return arr[:nm].reshape(self.N, self.M), arr[nm:].reshape(self.N, self.M)

    def pack(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Flatten ``(x, r)`` matrices into a 1D decision vector ``z``."""
        return np.concatenate([np.asarray(x, dtype=float).ravel(), np.asarray(r, dtype=float).ravel()])

    def cost_components(self, z: np.ndarray) -> tuple[float, float, float]:
        """Return ``(total_cost, storage_cost, access_cost)`` in EUR/month."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        stor = float(np.sum(self.c_stor[None, :] * (self.D[:, None] * x / r_safe)))
        acc = float(
            np.sum(
                (self.f * self.D)[:, None]
                * self.c_acc[None, :]
                * x
                * (1.0 + self.alpha * (r - 1.0) ** 2)
            )
        )
        return stor + acc, stor, acc

    def objective(self, z: np.ndarray) -> float:
        """Total monthly cost C(x, r) in EUR/month."""
        total, _, _ = self.cost_components(z)
        return total

    def objective_scaled(self, z: np.ndarray) -> float:
        """Scaled objective C(x, r) / cost_scale for numerical conditioning."""
        return self.objective(z) / self.cost_scale

    def gradient(self, z: np.ndarray) -> np.ndarray:
        """Exact analytical gradient [dC/dx, dC/dr] of C(x, r)."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        gx = (
            self.c_stor[None, :] * (self.D[:, None] / r_safe)
            + (self.f * self.D)[:, None]
            * self.c_acc[None, :]
            * (1.0 + self.alpha * (r - 1.0) ** 2)
        )
        gr = (
            -self.c_stor[None, :] * (self.D[:, None] * x / (r_safe ** 2))
            + 2.0 * self.alpha * (self.f * self.D)[:, None] * self.c_acc[None, :] * x * (r - 1.0)
        )
        return np.concatenate([gx.ravel(), gr.ravel()])

    def gradient_scaled(self, z: np.ndarray) -> np.ndarray:
        """Scaled analytical gradient for C(x, r) / cost_scale."""
        return self.gradient(z) / self.cost_scale

    def h_cov(self, z: np.ndarray) -> np.ndarray:
        """Coverage equality residuals: sum_j x_{ij} - 1 = 0."""
        x, _ = self.unpack(z)
        return np.sum(x, axis=1) - 1.0

    def g_cap(self, z: np.ndarray) -> np.ndarray:
        """Capacity inequality residuals (TB): sum_i D_i x_{ij} / r_{ij} - S_j <= 0."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        return np.sum(self.D[:, None] * x / r_safe, axis=0) - self.S

    def g_cap_scaled(self, z: np.ndarray) -> np.ndarray:
        """Dimensionless capacity residuals g_cap / S <= 0."""
        return self.g_cap(z) / self.S

    def jac_cap(self, z: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian of g_cap with respect to z, shape (M, 2*N*M)."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        nm = self.N * self.M
        jac = np.zeros((self.M, self.n_vars), dtype=float)
        for j in range(self.M):
            for i in range(self.N):
                idx = i * self.M + j
                jac[j, idx] = self.D[i] / r_safe[i, j]
                jac[j, nm + idx] = -self.D[i] * x[i, j] / (r_safe[i, j] ** 2)
        return jac

    def jac_cap_scaled(self, z: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian of g_cap / S."""
        return self.jac_cap(z) / self.S[:, None]

    def g_lat(self, z: np.ndarray) -> np.ndarray:
        """SLA latency residuals (s): sum_j x_{ij} [L_j + (D_i/B_j)(1 + beta(r_{ij}-1)^2)] - T_i <= 0."""
        x, r = self.unpack(z)
        lat_matrix = self.L[None, :] + (self.D[:, None] / self.B[None, :]) * (
            1.0 + self.beta * (r - 1.0) ** 2
        )
        return np.sum(x * lat_matrix, axis=1) - self.T

    def g_lat_scaled(self, z: np.ndarray) -> np.ndarray:
        """Dimensionless SLA latency residuals g_lat / T <= 0."""
        return self.g_lat(z) / self.T

    def jac_lat(self, z: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian of g_lat with respect to z, shape (N, 2*N*M)."""
        x, r = self.unpack(z)
        nm = self.N * self.M
        jac = np.zeros((self.N, self.n_vars), dtype=float)
        for i in range(self.N):
            for j in range(self.M):
                idx = i * self.M + j
                jac[i, idx] = self.L[j] + (self.D[i] / self.B[j]) * (
                    1.0 + self.beta * (r[i, j] - 1.0) ** 2
                )
                jac[i, nm + idx] = (
                    2.0 * x[i, j] * (self.D[i] / self.B[j]) * self.beta * (r[i, j] - 1.0)
                )
        return jac

    def jac_lat_scaled(self, z: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian of g_lat / T."""
        return self.jac_lat(z) / self.T[:, None]

    def max_primal_violation(self, z: np.ndarray) -> float:
        """Return worst raw violation across equality, capacity, SLA, and box bounds."""
        x, r = self.unpack(z)
        cov_v = float(np.max(np.abs(self.h_cov(z))))
        cap_v = float(np.max(np.maximum(0.0, self.g_cap(z))))
        lat_v = float(np.max(np.maximum(0.0, self.g_lat(z))))
        bnd_v = float(
            max(
                np.max(np.maximum(0.0, -x)),
                np.max(np.maximum(0.0, x - 1.0)),
                np.max(np.maximum(0.0, 1.0 - r)),
                np.max(np.maximum(0.0, r - self.r_max)),
            )
        )
        return max(cov_v, cap_v, lat_v, bnd_v)

    def max_scaled_violation(self, z: np.ndarray) -> float:
        """Return worst dimensionless violation across coverage, capacity/S, SLA/T, and bounds."""
        x, r = self.unpack(z)
        cov_v = float(np.max(np.abs(self.h_cov(z))))
        cap_v = float(np.max(np.maximum(0.0, self.g_cap_scaled(z))))
        lat_v = float(np.max(np.maximum(0.0, self.g_lat_scaled(z))))
        bnd_v = float(
            max(
                np.max(np.maximum(0.0, -x)),
                np.max(np.maximum(0.0, x - 1.0)),
                np.max(np.maximum(0.0, (1.0 - r) / self.r_max)),
                np.max(np.maximum(0.0, (r - self.r_max) / self.r_max)),
            )
        )
        return max(cov_v, cap_v, lat_v, bnd_v)

    def check_theoretical_feasibility(self) -> dict[str, Any]:
        """Check Section 8.1 necessary conditions for a non-empty feasible set."""
        total_capacity = float(np.sum(self.S))
        min_compressed = float(np.sum(self.D) / self.r_max)
        cap_ok = total_capacity >= min_compressed

        t_min_hot = self.L[0] + self.D / self.B[0]
        sla_checks = [
            {
                "partition": self.partition_ids[i],
                "T_sla": float(self.T[i]),
                "T_min_hot": float(t_min_hot[i]),
                "feasible": bool(self.T[i] >= t_min_hot[i]),
                "strict_slater": bool(self.T[i] > t_min_hot[i]),
            }
            for i in range(self.N)
        ]
        sla_ok = all(item["feasible"] for item in sla_checks)
        return {
            "total_capacity_TB": total_capacity,
            "min_compressed_volume_TB": min_compressed,
            "capacity_feasible": bool(cap_ok),
            "sla_checks": sla_checks,
            "all_sla_feasible": bool(sla_ok),
            "feasible": bool(cap_ok and sla_ok),
        }

    def evaluate_solution(
        self, x: np.ndarray, r: np.ndarray, active_tol: float = 1e-6
    ) -> dict[str, Any]:
        """Compute full economic, physical, SLA, and discrete-codec projection metrics."""
        x_arr = np.asarray(x, dtype=float)
        r_arr = np.asarray(r, dtype=float)
        z = self.pack(x_arr, r_arr)

        total_cost, stor_cost, acc_cost = self.cost_components(z)
        phys_vol_mat = self.D[:, None] * x_arr / r_arr
        tier_phys_vol = np.sum(phys_vol_mat, axis=0)
        tier_raw_vol = np.sum(self.D[:, None] * x_arr, axis=0)
        tier_util_pct = 100.0 * tier_phys_vol / self.S
        tier_slack_tb = self.S - tier_phys_vol

        lat_mat = self.L[None, :] + (self.D[:, None] / self.B[None, :]) * (
            1.0 + self.beta * (r_arr - 1.0) ** 2
        )
        part_lat = np.sum(x_arr * lat_mat, axis=1)
        part_slack_s = self.T - part_lat
        part_util_pct = 100.0 * part_lat / self.T

        # Discrete Apache Parquet codec projection for active assignments
        r_discrete = np.ones_like(r_arr)
        codec_grid: list[list[str]] = [["-" for _ in range(self.M)] for _ in range(self.N)]
        active_allocations: list[dict[str, Any]] = []
        for i in range(self.N):
            for j in range(self.M):
                if x_arr[i, j] > active_tol:
                    proj = cp.project_r_to_codec(float(r_arr[i, j]))
                    r_discrete[i, j] = float(proj["ratio"])
                    codec_grid[i][j] = str(proj["label"])
                    active_allocations.append(
                        {
                            "partition_id": self.partition_ids[i],
                            "partition_name": self.partition_names[i],
                            "tier_id": self.tier_ids[j],
                            "tier_name": self.tier_names[j],
                            "x_ij": float(x_arr[i, j]),
                            "raw_TB": float(self.D[i] * x_arr[i, j]),
                            "compressed_TB": float(phys_vol_mat[i, j]),
                            "r_ij_continuous": float(r_arr[i, j]),
                            "projected_codec": str(proj["label"]),
                            "projected_ratio": float(proj["ratio"]),
                            "codec_gap": float(abs(r_arr[i, j] - proj["ratio"])),
                        }
                    )
                else:
                    proj = cp.project_r_to_codec(float(r_arr[i, j]))
                    r_discrete[i, j] = float(proj["ratio"])

        z_disc = self.pack(x_arr, r_discrete)
        disc_total, disc_stor, disc_acc = self.cost_components(z_disc)
        disc_cap_viol = float(np.max(np.maximum(0.0, self.g_cap(z_disc))))
        disc_lat_viol = float(np.max(np.maximum(0.0, self.g_lat(z_disc))))

        return {
            "total_cost_eur_month": total_cost,
            "storage_cost_eur_month": stor_cost,
            "access_cost_eur_month": acc_cost,
            "tier_raw_volume_TB": tier_raw_vol.tolist(),
            "tier_compressed_volume_TB": tier_phys_vol.tolist(),
            "tier_capacity_TB": self.S.tolist(),
            "tier_utilization_pct": tier_util_pct.tolist(),
            "tier_slack_TB": tier_slack_tb.tolist(),
            "partition_latency_s": part_lat.tolist(),
            "partition_sla_s": self.T.tolist(),
            "partition_sla_utilization_pct": part_util_pct.tolist(),
            "partition_sla_slack_s": part_slack_s.tolist(),
            "max_coverage_error": float(np.max(np.abs(self.h_cov(z)))),
            "max_capacity_violation_TB": float(np.max(np.maximum(0.0, self.g_cap(z)))),
            "max_sla_violation_s": float(np.max(np.maximum(0.0, self.g_lat(z)))),
            "max_primal_violation": self.max_primal_violation(z),
            "active_allocations": active_allocations,
            "codec_grid": codec_grid,
            "discrete_projection": {
                "r_discrete": r_discrete.tolist(),
                "total_cost_eur_month": disc_total,
                "storage_cost_eur_month": disc_stor,
                "access_cost_eur_month": disc_acc,
                "cost_delta_eur_month": disc_total - total_cost,
                "cost_delta_pct": 100.0 * (disc_total - total_cost) / max(total_cost, 1e-12),
                "max_capacity_violation_TB": disc_cap_viol,
                "max_sla_violation_s": disc_lat_viol,
                "feasible_within_1e-2": bool(disc_cap_viol < 1e-2 and disc_lat_viol < 1e-2),
            },
        }
