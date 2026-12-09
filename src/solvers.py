"""Multi-start SLSQP and trust-constr solvers for the Data Lake optimization model."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import BFGS, Bounds, LinearConstraint, NonlinearConstraint, minimize

from src.model import DataLakeOptimizationModel


def generate_multistart_points(
    model: DataLakeOptimizationModel,
    n_starts: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate deterministic diverse initial points for multi-start optimization.

    Uses Dirichlet simplex draws for ``x`` and uniform draws in ``[1, r_max]`` for ``r``
    so all runs cover distinct basins of the biconvex landscape while remaining strictly
    reproducible. When ``n_starts >= 10``, all 10 starts come from the shared seeded
    generator so SLSQP, trust-constr, and AL-PGD are benchmarked on identical initial
    conditions.
    """
    rng = np.random.default_rng(seed)
    starts: list[dict[str, Any]] = []
    for idx in range(n_starts):
        x0 = rng.dirichlet(np.ones(model.M), size=model.N)
        r0 = rng.uniform(1.0, model.r_max, size=(model.N, model.M))
        starts.append(
            {
                "start_id": idx,
                "label": f"MS_{idx:02d}",
                "z0": model.pack(x0, r0),
            }
        )
    return starts


def solve_slsqp(
    model: DataLakeOptimizationModel,
    z0: np.ndarray,
    ftol: float = 1e-10,
    maxiter: int = 1000,
) -> dict[str, Any]:
    """Solve the scaled problem from ``z0`` using Sequential Least Squares Programming."""
    nm = model.N * model.M
    bounds = [(0.0, 1.0)] * nm + [(1.0, model.r_max)] * nm
    constraints = [
        {
            "type": "eq",
            "fun": model.h_cov,
            "jac": lambda z: model.A_cov,
        },
        {
            "type": "ineq",
            "fun": lambda z: -model.g_cap_scaled(z),
            "jac": lambda z: -model.jac_cap_scaled(z),
        },
        {
            "type": "ineq",
            "fun": lambda z: -model.g_lat_scaled(z),
            "jac": lambda z: -model.jac_lat_scaled(z),
        },
    ]

    history: list[dict[str, float]] = [
        {
            "iter": 0,
            "cost": model.objective(z0),
            "max_primal_viol": model.max_primal_violation(z0),
        }
    ]

    def _callback(xk: np.ndarray) -> None:
        history.append(
            {
                "iter": len(history),
                "cost": model.objective(xk),
                "max_primal_viol": model.max_primal_violation(xk),
            }
        )

    t0 = time.perf_counter()
    res = minimize(
        model.objective_scaled,
        np.asarray(z0, dtype=float),
        jac=model.gradient_scaled,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        callback=_callback,
        options={"ftol": ftol, "maxiter": maxiter},
    )
    elapsed_s = time.perf_counter() - t0

    z_opt = np.clip(res.x, model.lb, model.ub)
    x_opt, r_opt = model.unpack(z_opt)
    cost = model.objective(z_opt)
    viol = model.max_primal_violation(z_opt)

    return {
        "solver": "SLSQP",
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "cost": float(cost),
        "z": z_opt,
        "x": x_opt,
        "r": r_opt,
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "njev": int(getattr(res, "njev", 0)),
        "time_s": float(elapsed_s),
        "max_primal_viol": float(viol),
        "history": history,
        "multipliers": None,
    }


def solve_trust_constr(
    model: DataLakeOptimizationModel,
    z0: np.ndarray,
    gtol: float = 1e-9,
    xtol: float = 1e-11,
    maxiter: int = 1000,
) -> dict[str, Any]:
    """Solve the scaled problem from ``z0`` using trust-region interior-point SQP."""
    bounds = Bounds(model.lb, model.ub)
    lin_cov = LinearConstraint(model.A_cov, np.ones(model.N), np.ones(model.N))
    cap_con = NonlinearConstraint(
        model.g_cap_scaled,
        -np.inf,
        0.0,
        jac=model.jac_cap_scaled,
        hess=BFGS(),
    )
    lat_con = NonlinearConstraint(
        model.g_lat_scaled,
        -np.inf,
        0.0,
        jac=model.jac_lat_scaled,
        hess=BFGS(),
    )

    history: list[dict[str, float]] = [
        {
            "iter": 0,
            "cost": model.objective(z0),
            "max_primal_viol": model.max_primal_violation(z0),
        }
    ]

    def _callback(xk: np.ndarray, state: Any) -> bool:
        history.append(
            {
                "iter": len(history),
                "cost": float(state.fun * model.cost_scale),
                "max_primal_viol": model.max_primal_violation(xk),
            }
        )
        return False

    t0 = time.perf_counter()
    res = minimize(
        model.objective_scaled,
        np.asarray(z0, dtype=float),
        jac=model.gradient_scaled,
        hess=BFGS(),
        method="trust-constr",
        bounds=bounds,
        constraints=[lin_cov, cap_con, lat_con],
        callback=_callback,
        options={"gtol": gtol, "xtol": xtol, "maxiter": maxiter},
    )
    elapsed_s = time.perf_counter() - t0

    z_opt = np.clip(res.x, model.lb, model.ub)
    x_opt, r_opt = model.unpack(z_opt)
    cost = model.objective(z_opt)
    viol = model.max_primal_violation(z_opt)

    # Unscale dual multipliers from scaled objective/constraints back to physical EUR units
    nu = model.cost_scale * np.asarray(res.v[0], dtype=float)
    lam = model.cost_scale * np.asarray(res.v[1], dtype=float) / model.S
    mu = model.cost_scale * np.asarray(res.v[2], dtype=float) / model.T

    return {
        "solver": "trust-constr",
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "cost": float(cost),
        "z": z_opt,
        "x": x_opt,
        "r": r_opt,
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "njev": int(getattr(res, "njev", 0)),
        "time_s": float(elapsed_s),
        "max_primal_viol": float(viol),
        "optimality": float(getattr(res, "optimality", np.nan)),
        "history": history,
        "multipliers": {
            "nu": nu,
            "lambda": lam,
            "mu": mu,
        },
    }


def run_multistart_solver(
    model: DataLakeOptimizationModel,
    solver_name: str,
    starts: list[dict[str, Any]],
    global_tol: float = 1e-3,
) -> dict[str, Any]:
    """Run a named solver across all multi-start points and aggregate diagnostics."""
    solver_fn = {"SLSQP": solve_slsqp, "trust-constr": solve_trust_constr}[solver_name]

    runs: list[dict[str, Any]] = []
    for st in starts:
        res = solver_fn(model, st["z0"])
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
        "solver": solver_name,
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


def solve_datalake_optimization(
    params: dict[str, Any] | None = None,
    n_starts: int = 10,
    seed: int = 42,
    method: str = "both",
    verify_kkt: bool = True,
) -> dict[str, Any]:
    """High-level multi-start NLP optimization entry point with KKT and duality verification.

    Parameters
    ----------
    params : dict | None
        Optional parameter overrides (e.g. modified ``T`` or ``S`` vectors).
    n_starts : int
        Number of multi-start initializations.
    seed : int
        Random seed for deterministic initializations.
    method : {"SLSQP", "trust-constr", "both"}
        Which SciPy NLP solver(s) to run.
    verify_kkt : bool
        If True, extract/verify KKT multipliers and duality gap for the best solution.
    """
    from src.kkt import compute_dual_lower_bound, extract_and_verify_kkt

    model = DataLakeOptimizationModel(params=params)
    feasibility = model.check_theoretical_feasibility()
    if not feasibility["feasible"]:
        return {
            "feasible": False,
            "feasibility": feasibility,
            "best": None,
        }

    starts = generate_multistart_points(model, n_starts=n_starts, seed=seed)
    results_by_solver: dict[str, Any] = {}
    if method in ("SLSQP", "both"):
        results_by_solver["SLSQP"] = run_multistart_solver(model, "SLSQP", starts)
    if method in ("trust-constr", "both"):
        results_by_solver["trust-constr"] = run_multistart_solver(
            model, "trust-constr", starts
        )

    candidates = [agg["best"] for agg in results_by_solver.values()]
    best = min(candidates, key=lambda r: r["cost"])

    # Prefer trust-constr multipliers if it reached the same best cost within 1e-4 EUR
    tc_agg = results_by_solver.get("trust-constr")
    mults = best.get("multipliers")
    if tc_agg is not None and abs(tc_agg["best"]["cost"] - best["cost"]) < 1e-4:
        best = tc_agg["best"]
        mults = best.get("multipliers")

    evaluation = model.evaluate_solution(best["x"], best["r"])
    kkt_report = (
        extract_and_verify_kkt(model, best["x"], best["r"], multipliers=mults)
        if verify_kkt
        else None
    )
    duality = None
    if kkt_report is not None:
        duality = compute_dual_lower_bound(
            model,
            nu=kkt_report["multipliers"]["nu"],
            lam=kkt_report["multipliers"]["lambda"],
            mu=kkt_report["multipliers"]["mu"],
            primal_cost=best["cost"],
        )

    return {
        "feasible": True,
        "feasibility": feasibility,
        "model": model,
        "best": best,
        "x_opt": best["x"],
        "r_opt": best["r"],
        "cost_opt": best["cost"],
        "evaluation": evaluation,
        "kkt": kkt_report,
        "duality": duality,
        "solvers": results_by_solver,
    }
