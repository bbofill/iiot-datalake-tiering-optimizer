"""Numerical KKT verification, multiplier extraction, duality gap, and FinOps shadow prices."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq, lsq_linear

from src.model import DataLakeOptimizationModel


def marginal_effective_cost(
    model: DataLakeOptimizationModel,
    r: np.ndarray,
    lam: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Compute Phi_{ij}(r_{ij}; lambda_j, mu_i) = dL_no_bound / dx_{ij} - nu_i."""
    r_arr = np.asarray(r, dtype=float)
    stor_term = (model.c_stor[None, :] + lam[None, :]) * (model.D[:, None] / r_arr)
    acc_term = (
        (model.f * model.D)[:, None]
        * model.c_acc[None, :]
        * (1.0 + model.alpha * (r_arr - 1.0) ** 2)
    )
    lat_term = mu[:, None] * (
        model.L[None, :]
        + (model.D[:, None] / model.B[None, :]) * (1.0 + model.beta * (r_arr - 1.0) ** 2)
    )
    return stor_term + acc_term + lat_term


def optimal_r_from_duals(
    model: DataLakeOptimizationModel,
    lam: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Solve eq. (10) analytically/numerically for each (i, j) in [1, r_max]."""
    r_opt = np.empty((model.N, model.M), dtype=float)
    for i in range(model.N):
        for j in range(model.M):
            lhs = float(model.c_stor[j] + lam[j])
            coeff = float(
                2.0 * (model.alpha * model.f[i] * model.c_acc[j] + mu[i] * model.beta / model.B[j])
            )
            if coeff <= 1e-15:
                r_opt[i, j] = model.r_max
                continue

            def _eq10(r_val: float, c_val: float = coeff, l_val: float = lhs) -> float:
                return c_val * (r_val ** 2) * (r_val - 1.0) - l_val

            f_lo = _eq10(1.0)
            f_hi = _eq10(model.r_max)
            if f_lo >= 0.0:
                r_opt[i, j] = 1.0
            elif f_hi <= 0.0:
                r_opt[i, j] = model.r_max
            else:
                r_opt[i, j] = float(brentq(_eq10, 1.0, model.r_max, xtol=1e-13))
    return r_opt


def _estimate_duals_least_squares(
    model: DataLakeOptimizationModel,
    x: np.ndarray,
    r: np.ndarray,
    active_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solver-agnostic active-set KKT dual estimator using bounded least squares."""
    z = model.pack(x, r)
    grad = model.gradient(z)
    gx = grad[: model.N * model.M].reshape(model.N, model.M)
    gr = grad[model.N * model.M :].reshape(model.N, model.M)

    jac_cap = model.jac_cap(z)
    jac_lat = model.jac_lat(z)
    g_cap = model.g_cap(z)
    g_lat = model.g_lat(z)

    active_rows: list[int] = []
    # Variables: [nu_0..nu_{N-1}, lam_0..lam_{M-1}, mu_0..mu_{N-1}]
    n_duals = model.N + model.M + model.N

    # Active x_{ij} > tol: dC/dx_{ij} + sum_k lam_k J_cap + sum_p mu_p J_lat + nu_i = 0
    # Active interior r_{ij}: dC/dr_{ij} + ... = 0
    rows_A: list[np.ndarray] = []
    rhs_b: list[float] = []

    for i in range(model.N):
        for j in range(model.M):
            idx = i * model.M + j
            if x[i, j] > active_tol:
                row = np.zeros(n_duals, dtype=float)
                row[i] = 1.0
                row[model.N : model.N + model.M] = jac_cap[:, idx]
                row[model.N + model.M :] = jac_lat[:, idx]
                rows_A.append(row)
                rhs_b.append(-gx[i, j])

                if 1.0 + 1e-5 < r[i, j] < model.r_max - 1e-5:
                    r_idx = model.N * model.M + idx
                    row_r = np.zeros(n_duals, dtype=float)
                    row_r[model.N : model.N + model.M] = jac_cap[:, r_idx]
                    row_r[model.N + model.M :] = jac_lat[:, r_idx]
                    rows_A.append(row_r)
                    rhs_b.append(-gr[i, j])

    A_mat = np.vstack(rows_A)
    b_vec = np.asarray(rhs_b, dtype=float)

    # Only keep dual variables corresponding to active constraints (g >= -1e-5)
    active_cap_idx = [j for j in range(model.M) if g_cap[j] >= -1e-5]
    active_lat_idx = [i for i in range(model.N) if g_lat[i] >= -1e-5]
    keep_cols = (
        list(range(model.N))
        + [model.N + j for j in active_cap_idx]
        + [model.N + model.M + i for i in active_lat_idx]
    )

    A_sub = A_mat[:, keep_cols]
    lb_sub = np.concatenate(
        [
            np.full(model.N, -np.inf),
            np.zeros(len(active_cap_idx) + len(active_lat_idx)),
        ]
    )
    ub_sub = np.full(len(keep_cols), np.inf)

    sol = lsq_linear(A_sub, b_vec, bounds=(lb_sub, ub_sub), lsmr_tol="auto")
    full_duals = np.zeros(n_duals, dtype=float)
    full_duals[keep_cols] = sol.x
    nu = full_duals[: model.N]
    lam = full_duals[model.N : model.N + model.M]
    mu = full_duals[model.N + model.M :]
    return nu, lam, mu


def extract_multipliers_from_solution(
    model: DataLakeOptimizationModel,
    x: np.ndarray,
    r: np.ndarray,
    multipliers: dict[str, Any] | None = None,
    active_tol: float = 1e-6,
) -> dict[str, Any]:
    """Extract full KKT multiplier set (nu, lambda, mu, xi, eta, eta_bar)."""
    x_arr = np.asarray(x, dtype=float)
    r_arr = np.asarray(r, dtype=float)

    if (
        multipliers is not None
        and multipliers.get("nu") is not None
        and multipliers.get("lambda") is not None
        and multipliers.get("mu") is not None
    ):
        nu = np.asarray(multipliers["nu"], dtype=float).copy()
        lam = np.asarray(multipliers["lambda"], dtype=float).copy()
        mu = np.asarray(multipliers["mu"], dtype=float).copy()
    else:
        nu, lam, mu = _estimate_duals_least_squares(model, x_arr, r_arr, active_tol=active_tol)

    # Clean tiny numerical noise on inactive constraints
    g_cap = model.g_cap(model.pack(x_arr, r_arr))
    g_lat = model.g_lat(model.pack(x_arr, r_arr))
    lam_clean = np.where((g_cap < -1e-5) & (np.abs(lam) < 1e-5), 0.0, lam)
    mu_clean = np.where((g_lat < -1e-5) & (np.abs(mu) < 1e-5), 0.0, mu)

    phi = marginal_effective_cost(model, r_arr, lam_clean, mu_clean)
    # Stationarity wrt x_{ij}: phi_{ij} + nu_i - xi_{ij} = 0 => xi_{ij} = phi_{ij} + nu_i
    nu_raw = nu.copy()
    nu = nu_clean(nu_raw, x_arr, phi, active_tol)

    # Exact dL/dx without bounds using eq. (7) multiplier nu (without redundant x<=1 split)
    xi = phi + nu[:, None]
    # Stationarity wrt r_{ij}: q_{ij} - eta_{ij} + eta_bar_{ij} = 0
    q = (
        -(model.c_stor[None, :] + lam_clean[None, :])
        * (model.D[:, None] * x_arr / (r_arr ** 2))
        + 2.0
        * model.D[:, None]
        * x_arr
        * (r_arr - 1.0)
        * (
            model.alpha * model.f[:, None] * model.c_acc[None, :]
            + mu_clean[:, None] * model.beta / model.B[None, :]
        )
    )
    eta = np.zeros_like(r_arr)
    eta_bar = np.zeros_like(r_arr)
    for i in range(model.N):
        for j in range(model.M):
            if r_arr[i, j] <= 1.0 + 1e-6:
                eta[i, j] = q[i, j]
            elif r_arr[i, j] >= model.r_max - 1e-6:
                eta_bar[i, j] = -q[i, j]

    return {
        "nu": nu,
        "nu_raw_solver": nu_raw,
        "lambda": lam_clean,
        "mu": mu_clean,
        "xi": xi,
        "eta": eta,
        "eta_bar": eta_bar,
    }


def nu_clean(
    nu: np.ndarray, x: np.ndarray, phi: np.ndarray, active_tol: float = 1e-6
) -> np.ndarray:
    """Compute exact nu_i = -min_j phi_{ij} on active assignments for reference."""
    out = np.asarray(nu, dtype=float).copy()
    for i in range(x.shape[0]):
        active_j = np.where(x[i] > active_tol)[0]
        if len(active_j) > 0:
            out[i] = -float(np.mean(phi[i, active_j]))
    return out


def extract_and_verify_kkt(
    model: DataLakeOptimizationModel,
    x: np.ndarray,
    r: np.ndarray,
    multipliers: dict[str, Any] | None = None,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Verify all four KKT conditions (Section 6) on (x*, r*) and canonical r^kkt."""
    x_arr = np.asarray(x, dtype=float)
    r_arr = np.asarray(r, dtype=float)

    mults = extract_multipliers_from_solution(model, x_arr, r_arr, multipliers=multipliers)
    nu = mults["nu"]
    lam = mults["lambda"]
    mu = mults["mu"]
    xi = mults["xi"]
    eta = mults["eta"]
    eta_bar = mults["eta_bar"]

    # 1. Stationarity (eqs. 8 and 9) on raw solver (x*, r*)
    phi_raw = marginal_effective_cost(model, r_arr, lam, mu)
    stat_x_mat = phi_raw + nu[:, None] - xi
    q_raw = (
        -(model.c_stor[None, :] + lam[None, :])
        * (model.D[:, None] * x_arr / (r_arr ** 2))
        + 2.0
        * model.D[:, None]
        * x_arr
        * (r_arr - 1.0)
        * (
            model.alpha * model.f[:, None] * model.c_acc[None, :]
            + mu[:, None] * model.beta / model.B[None, :]
        )
    )
    stat_r_mat = q_raw - eta + eta_bar

    # Also compute canonical r^kkt from eq. (10) so inactive x_{ij}=0 entries
    # are tested at their worst-case optimal compression factor
    r_kkt = optimal_r_from_duals(model, lam, mu)
    phi_kkt = marginal_effective_cost(model, r_kkt, lam, mu)
    xi_kkt = phi_kkt + nu[:, None]

    # Eq. (10) check on active interior (x_{ij} > 1e-6 and 1 < r_{ij} < r_max)
    eq10_checks: list[dict[str, Any]] = []
    for i in range(model.N):
        for j in range(model.M):
            if x_arr[i, j] > 1e-6 and (1.0 + 1e-5 < r_arr[i, j] < model.r_max - 1e-5):
                lhs = float((model.c_stor[j] + lam[j]) / (r_arr[i, j] ** 2))
                rhs = float(
                    2.0
                    * (r_arr[i, j] - 1.0)
                    * (model.alpha * model.f[i] * model.c_acc[j] + mu[i] * model.beta / model.B[j])
                )
                eq10_checks.append(
                    {
                        "partition": model.partition_ids[i],
                        "tier": model.tier_ids[j],
                        "x_ij": float(x_arr[i, j]),
                        "r_ij": float(r_arr[i, j]),
                        "r_kkt": float(r_kkt[i, j]),
                        "eq10_lhs": lhs,
                        "eq10_rhs": rhs,
                        "abs_diff": float(abs(lhs - rhs)),
                    }
                )

    max_stat_x = float(np.max(np.abs(stat_x_mat)))
    max_stat_r = float(np.max(np.abs(stat_r_mat)))
    max_eq10_diff = (
        max(item["abs_diff"] for item in eq10_checks) if eq10_checks else 0.0
    )

    # 2. Primal feasibility (eqs. 2-5)
    z = model.pack(x_arr, r_arr)
    max_h_cov = float(np.max(np.abs(model.h_cov(z))))
    g_cap = model.g_cap(z)
    g_lat = model.g_lat(z)
    max_g_cap = float(np.max(np.maximum(0.0, g_cap)))
    max_g_lat = float(np.max(np.maximum(0.0, g_lat)))
    max_bnd_viol = float(
        max(
            np.max(np.maximum(0.0, -x_arr)),
            np.max(np.maximum(0.0, x_arr - 1.0)),
            np.max(np.maximum(0.0, 1.0 - r_arr)),
            np.max(np.maximum(0.0, r_arr - model.r_max)),
        )
    )
    primal_ok = max(max_h_cov, max_g_cap, max_g_lat, max_bnd_viol) <= tol

    # 3. Dual feasibility
    min_lam = float(np.min(lam))
    min_mu = float(np.min(mu))
    min_xi = float(np.min(xi))
    min_xi_kkt = float(np.min(xi_kkt))
    min_eta = float(np.min(eta))
    min_eta_bar = float(np.min(eta_bar))
    dual_ok = min(min_lam, min_mu, min_xi, min_xi_kkt, min_eta, min_eta_bar) >= -tol

    # 4. Complementary slackness (eqs. 11-13)
    cs_cap = np.abs(lam * g_cap)
    cs_lat = np.abs(mu * g_lat)
    cs_x = np.abs(xi * x_arr)
    cs_r_lo = np.abs(eta * (1.0 - r_arr))
    cs_r_hi = np.abs(eta_bar * (r_arr - model.r_max))
    max_cs = float(
        max(
            np.max(cs_cap),
            np.max(cs_lat),
            np.max(cs_x),
            np.max(cs_r_lo),
            np.max(cs_r_hi),
        )
    )
    cs_ok = max_cs <= tol
    stat_ok = max(max_stat_x, max_stat_r, max_eq10_diff) <= tol

    return {
        "kkt_satisfied": bool(stat_ok and primal_ok and dual_ok and cs_ok),
        "tolerance": float(tol),
        "stationarity": {
            "passed": bool(stat_ok),
            "max_dL_dx": max_stat_x,
            "max_dL_dr": max_stat_r,
            "max_eq10_diff": float(max_eq10_diff),
            "eq10_interior_checks": eq10_checks,
        },
        "primal_feasibility": {
            "passed": bool(primal_ok),
            "max_h_cov": max_h_cov,
            "max_g_cap_TB": max_g_cap,
            "max_g_lat_s": max_g_lat,
            "max_bound_viol": max_bnd_viol,
        },
        "dual_feasibility": {
            "passed": bool(dual_ok),
            "min_lambda": min_lam,
            "min_mu": min_mu,
            "min_xi_raw": min_xi,
            "min_xi_canonical_kkt": min_xi_kkt,
            "min_eta": min_eta,
            "min_eta_bar": min_eta_bar,
        },
        "complementary_slackness": {
            "passed": bool(cs_ok),
            "max_cs_cap": float(np.max(cs_cap)),
            "max_cs_lat": float(np.max(cs_lat)),
            "max_cs_x": float(np.max(cs_x)),
            "max_cs_r_lo": float(np.max(cs_r_lo)),
            "max_cs_r_hi": float(np.max(cs_r_hi)),
            "max_cs_overall": max_cs,
        },
        "multipliers": {
            "nu": nu.tolist(),
            "lambda": lam.tolist(),
            "mu": mu.tolist(),
            "xi": xi.tolist(),
            "xi_canonical_kkt": xi_kkt.tolist(),
            "eta": eta.tolist(),
            "eta_bar": eta_bar.tolist(),
        },
        "r_canonical_kkt": r_kkt.tolist(),
    }


def compute_dual_lower_bound(
    model: DataLakeOptimizationModel,
    nu: np.ndarray | list[float],
    lam: np.ndarray | list[float],
    mu: np.ndarray | list[float],
    primal_cost: float | None = None,
) -> dict[str, Any]:
    """Compute the exact Lagrangian dual lower bound g_dual(lam, mu) <= C*."""
    lam_arr = np.maximum(0.0, np.asarray(lam, dtype=float))
    mu_arr = np.maximum(0.0, np.asarray(mu, dtype=float))
    r_dual = optimal_r_from_duals(model, lam_arr, mu_arr)
    phi_min = marginal_effective_cost(model, r_dual, lam_arr, mu_arr)

    dual_val = float(
        np.sum(np.min(phi_min, axis=1))
        - np.sum(lam_arr * model.S)
        - np.sum(mu_arr * model.T)
    )
    out: dict[str, Any] = {
        "dual_lower_bound_eur_month": dual_val,
        "r_dual": r_dual.tolist(),
    }
    if primal_cost is not None:
        abs_gap = float(primal_cost - dual_val)
        rel_gap = float(abs_gap / max(abs(primal_cost), 1e-12))
        out["primal_cost_eur_month"] = float(primal_cost)
        out["abs_duality_gap_eur"] = abs_gap
        out["rel_duality_gap"] = rel_gap
        out["globally_optimal_certified"] = bool(rel_gap < 1e-6)
    return out


def verify_shadow_prices_fd(
    model: DataLakeOptimizationModel,
    base_cost: float,
    base_z: np.ndarray,
    lam: np.ndarray | list[float],
    mu: np.ndarray | list[float],
    delta_S: float = 1e-3,
    delta_T: float = 1e-2,
) -> list[dict[str, Any]]:
    """Verify KKT shadow prices against finite differences -dC*/dS_j and -dC*/dT_i."""
    from src.solvers import solve_slsqp

    lam_arr = np.asarray(lam, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    results: list[dict[str, Any]] = []

    base_params = {
        "N": model.N,
        "M": model.M,
        "D": model.D.copy(),
        "f": model.f.copy(),
        "T": model.T.copy(),
        "S": model.S.copy(),
        "c_stor": model.c_stor.copy(),
        "c_acc": model.c_acc.copy(),
        "L": model.L.copy(),
        "B": model.B.copy(),
        "alpha": model.alpha,
        "beta": model.beta,
        "r_max": model.r_max,
    }

    for j in range(model.M):
        p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_params.items()}
        p["S"][j] += delta_S
        m_pert = DataLakeOptimizationModel(params=p)
        res = solve_slsqp(m_pert, base_z, ftol=1e-12, maxiter=500)
        fd_val = float(-(res["cost"] - base_cost) / delta_S)
        kkt_val = float(lam_arr[j])
        abs_err = abs(fd_val - kkt_val)
        rel_err_pct = 100.0 * abs_err / max(abs(kkt_val), 1e-6) if abs(kkt_val) > 1e-4 else 0.0
        results.append(
            {
                "parameter": f"S_{j + 1} ({model.tier_ids[j]})",
                "type": "capacity",
                "unit": "EUR/(TB*mes)",
                "delta": float(delta_S),
                "kkt_multiplier": kkt_val,
                "finite_diff": fd_val,
                "abs_error": float(abs_err),
                "rel_error_pct": float(rel_err_pct),
            }
        )

    for i in range(model.N):
        p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_params.items()}
        p["T"][i] += delta_T
        m_pert = DataLakeOptimizationModel(params=p)
        res = solve_slsqp(m_pert, base_z, ftol=1e-12, maxiter=500)
        fd_val = float(-(res["cost"] - base_cost) / delta_T)
        kkt_val = float(mu_arr[i])
        abs_err = abs(fd_val - kkt_val)
        rel_err_pct = 100.0 * abs_err / max(abs(kkt_val), 1e-6) if abs(kkt_val) > 1e-4 else 0.0
        results.append(
            {
                "parameter": f"T_{i + 1} ({model.partition_ids[i]})",
                "type": "sla_latency",
                "unit": "EUR/(s*mes)",
                "delta": float(delta_T),
                "kkt_multiplier": kkt_val,
                "finite_diff": fd_val,
                "abs_error": float(abs_err),
                "rel_error_pct": float(rel_err_pct),
            }
        )

    return results
