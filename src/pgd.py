"""Augmented-Lagrangian Projected Gradient Descent (AL-PGD) baseline solver."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.model import DataLakeOptimizationModel


def project_simplex_rows(matrix: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of each row onto the unit simplex {x >= 0, sum x = 1}.

    Implements the O(M log M) sorting algorithm of Duchi et al. (2008).
    """
    arr = np.asarray(matrix, dtype=float)
    n_rows, n_cols = arr.shape
    u = np.sort(arr, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, n_cols + 1)[None, :]
    cond = u - cssv / ind > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(n_rows), rho] / (rho + 1.0)
    return np.maximum(arr - theta[:, None], 0.0)


def _eval_augmented_lagrangian(
    model: DataLakeOptimizationModel,
    x: np.ndarray,
    r: np.ndarray,
    lam_scaled: np.ndarray,
    mu_scaled: np.ndarray,
    rho: float,
) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Evaluate PHR Augmented Lagrangian and exact gradients wrt (x, r)."""
    r_safe = np.maximum(r, 0.1)
    cost = float(
        np.sum(
            model.c_stor[None, :] * (model.D[:, None] * x / r_safe)
            + (model.f * model.D)[:, None]
            * model.c_acc[None, :]
            * x
            * (1.0 + model.alpha * (r - 1.0) ** 2)
        )
    )
    g_cap_s = (np.sum(model.D[:, None] * x / r_safe, axis=0) - model.S) / model.S
    lat_mat = model.L[None, :] + (model.D[:, None] / model.B[None, :]) * (
        1.0 + model.beta * (r - 1.0) ** 2
    )
    g_lat_s = (np.sum(x * lat_mat, axis=1) - model.T) / model.T

    p_cap = np.maximum(0.0, lam_scaled + rho * g_cap_s)
    p_lat = np.maximum(0.0, mu_scaled + rho * g_lat_s)
    al_val = cost + (0.5 / rho) * (
        float(np.sum(p_cap ** 2 - lam_scaled ** 2))
        + float(np.sum(p_lat ** 2 - mu_scaled ** 2))
    )

    gx = model.c_stor[None, :] * (model.D[:, None] / r_safe) + (
        model.f * model.D
    )[:, None] * model.c_acc[None, :] * (1.0 + model.alpha * (r - 1.0) ** 2)
    gr = (
        -model.c_stor[None, :] * (model.D[:, None] * x / (r_safe ** 2))
        + 2.0
        * model.alpha
        * (model.f * model.D)[:, None]
        * model.c_acc[None, :]
        * x
        * (r - 1.0)
    )

    w_cap = p_cap / model.S
    gx = gx + w_cap[None, :] * (model.D[:, None] / r_safe)
    gr = gr - w_cap[None, :] * (model.D[:, None] * x / (r_safe ** 2))

    w_lat = p_lat / model.T
    gx = gx + w_lat[:, None] * lat_mat
    gr = gr + w_lat[:, None] * (
        2.0 * x * (model.D[:, None] / model.B[None, :]) * model.beta * (r - 1.0)
    )
    return al_val, gx, gr, cost, g_cap_s, g_lat_s


def solve_pgd(
    model: DataLakeOptimizationModel,
    z0: np.ndarray,
    rho_init: float = 200.0,
    rho_growth: float = 1.6,
    rho_max: float = 1e7,
    max_outer: int = 35,
    max_inner: int = 300,
    pg_tol: float = 1e-6,
    viol_tol: float = 1e-7,
) -> dict[str, Any]:
    """Solve the optimization problem using pure first-order Augmented-Lagrangian PGD.

    At each inner iteration, takes a Barzilai-Borwein step with Armijo backtracking along
    the projected arc ``(Pi_simplex(x - s * gx), clip(r - s * gr, 1, r_max))``.
    """
    x0, r0 = model.unpack(z0)
    x = project_simplex_rows(x0)
    r = np.clip(r0, 1.0, model.r_max)

    lam_scaled = np.zeros(model.M, dtype=float)
    mu_scaled = np.zeros(model.N, dtype=float)
    rho = float(rho_init)

    history: list[dict[str, float]] = [
        {
            "iter": 0,
            "cost": model.objective(model.pack(x, r)),
            "max_primal_viol": model.max_primal_violation(model.pack(x, r)),
        }
    ]

    total_inner_iters = 0
    outer_iters = 0
    t0 = time.perf_counter()

    al_val, gx, gr, cost, gc_s, gl_s = _eval_augmented_lagrangian(
        model, x, r, lam_scaled, mu_scaled, rho
    )
    pg_norm = np.inf
    viol_raw = model.max_primal_violation(model.pack(x, r))

    for outer in range(max_outer):
        outer_iters = outer + 1
        step = 1e-3
        al_val, gx, gr, cost, gc_s, gl_s = _eval_augmented_lagrangian(
            model, x, r, lam_scaled, mu_scaled, rho
        )

        for _ in range(max_inner):
            total_inner_iters += 1
            s = step
            xn, rn = x, r
            al_n, gx_n, gr_n, cost_n, gc_n, gl_n = al_val, gx, gr, cost, gc_s, gl_s
            dx = np.zeros_like(x)
            dr = np.zeros_like(r)

            for _ in range(30):
                xn = project_simplex_rows(x - s * gx)
                rn = np.clip(r - s * gr, 1.0, model.r_max)
                dx = xn - x
                dr = rn - r
                al_n, gx_n, gr_n, cost_n, gc_n, gl_n = _eval_augmented_lagrangian(
                    model, xn, rn, lam_scaled, mu_scaled, rho
                )
                dir_deriv = float(np.sum(gx * dx) + np.sum(gr * dr))
                if al_n <= al_val + 1e-4 * dir_deriv:
                    break
                s *= 0.5

            dgx = gx_n - gx
            dgr = gr_n - gr
            denom = float(np.sum(dx * dgx) + np.sum(dr * dgr))
            num = float(np.sum(dx * dx) + np.sum(dr * dr))
            if denom > 1e-16:
                step = float(np.clip(num / denom, 1e-7, 1.0))
            else:
                step = float(min(s * 1.5, 1.0))

            pg_norm = float(np.sqrt(num) / max(s, 1e-12))
            x, r = xn, rn
            al_val, gx, gr, cost, gc_s, gl_s = al_n, gx_n, gr_n, cost_n, gc_n, gl_n

            z_cur = model.pack(x, r)
            viol_raw = model.max_primal_violation(z_cur)
            history.append(
                {
                    "iter": total_inner_iters,
                    "cost": float(cost),
                    "max_primal_viol": float(viol_raw),
                }
            )
            if pg_norm < pg_tol:
                break

        lam_scaled = np.maximum(0.0, lam_scaled + rho * gc_s)
        mu_scaled = np.maximum(0.0, mu_scaled + rho * gl_s)
        viol_scaled = float(
            max(np.max(np.maximum(0.0, gc_s)), np.max(np.maximum(0.0, gl_s)))
        )
        if viol_scaled > 1e-6:
            rho = min(rho * rho_growth, rho_max)
        if viol_raw < viol_tol and pg_norm < 1e-5:
            break

    elapsed_s = time.perf_counter() - t0
    z_opt = model.pack(x, r)
    viol_final = model.max_primal_violation(z_opt)

    return {
        "solver": "AL-PGD",
        "success": bool(viol_final < 1e-5),
        "status": 0 if viol_final < 1e-5 else 1,
        "message": "Converged (AL-PGD)" if viol_final < 1e-5 else "Max outer iters reached",
        "cost": float(model.objective(z_opt)),
        "z": z_opt,
        "x": x,
        "r": r,
        "nit": int(total_inner_iters),
        "outer_iters": int(outer_iters),
        "time_s": float(elapsed_s),
        "max_primal_viol": float(viol_final),
        "pg_norm": float(pg_norm),
        "history": history,
        "multipliers": {
            "nu": None,
            "lambda": lam_scaled / model.S,
            "mu": mu_scaled / model.T,
        },
    }


def solve_pgd_multistart(
    model: DataLakeOptimizationModel,
    starts: list[dict[str, Any]],
    global_tol: float = 1e-3,
) -> dict[str, Any]:
    """Run AL-PGD across all shared multi-start initializations."""
    runs: list[dict[str, Any]] = []
    for st in starts:
        res = solve_pgd(model, st["z0"])
        res["start_id"] = st["start_id"]
        res["start_label"] = st["label"]
        runs.append(res)

    feasible_runs = [r for r in runs if r["success"] and r["max_primal_viol"] < 1e-5]
    pool = feasible_runs if feasible_runs else runs
    best = min(pool, key=lambda r: r["cost"])

    costs = np.array([r["cost"] for r in pool], dtype=float)
    times = np.array([r["time_s"] for r in runs], dtype=float)
    nits = np.array([r["nit"] for r in runs], dtype=float)
    global_hits = sum(1 for r in pool if abs(r["cost"] - best["cost"]) <= global_tol)

    return {
        "solver": "AL-PGD",
        "runs": runs,
        "best": best,
        "n_starts": len(starts),
        "n_success": sum(1 for r in runs if r["success"]),
        "n_feasible": len(feasible_runs),
        "global_hits": int(global_hits),
        "best_cost": float(best["cost"]),
        "worst_cost": float(np.max(costs)),
        "mean_cost": float(np.mean(costs)),
        "std_cost": float(np.std(costs)),
        "total_time_s": float(np.sum(times)),
        "mean_time_s": float(np.mean(times)),
        "mean_nit": float(np.mean(nits)),
    }
