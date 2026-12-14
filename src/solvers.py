"""Resolució numèrica multi-start amb els solvers de segon ordre de SciPy."""

import time
import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, LinearConstraint, minimize


def generate_multistart_points(model, n_starts=10, seed=42):
    """Genera n_starts punts inicials aleatoris però reproduïbles (seed=42)."""
    rng = np.random.default_rng(seed)
    starts = []
    for k in range(n_starts):
        x0 = rng.dirichlet(np.ones(model.M), size=model.N)  # Files sumen 1
        r0 = rng.uniform(1.1, model.r_max - 0.1, size=(model.N, model.M))
        starts.append({"start_id": f"MS_{k:02d}", "z0": model.pack(x0, r0)})
    return starts


def solve_slsqp(model, z0):
    """Resol des d'un punt inicial amb SLSQP (ràpid, programació quadràtica seqüencial)."""
    t0 = time.perf_counter()
    jac_cov = model.jac_cov()
    constraints = [
        {"type": "eq", "fun": model.eq_cov, "jac": lambda z: jac_cov},
        {"type": "ineq", "fun": lambda z: -model.g_cap(z), "jac": lambda z: -model.jac_cap(z)},
        {"type": "ineq", "fun": lambda z: -model.g_lat(z), "jac": lambda z: -model.jac_lat(z)},
    ]
    res = minimize(
        model.objective,
        z0,
        method="SLSQP",
        jac=model.gradient,
        bounds=model.bounds(),
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    z = res.x
    x, r = model.unpack(z)
    viol = model.max_violation(z)
    return {
        "solver": "SLSQP",
        "success": bool(res.success and viol < 1e-5),
        "cost": model.cost(z),
        "z": z,
        "x": x,
        "r": r,
        "nit": int(res.nit),
        "time_s": time.perf_counter() - t0,
        "max_primal_viol": viol,
    }


def solve_trust_constr(model, z0):
    """Resol des d'un punt inicial amb trust-constr i extreu els multiplicadors."""
    t0 = time.perf_counter()
    n = model.N * model.M
    bounds = Bounds([0.0] * n + [1.0] * n, [1.0] * n + [model.r_max] * n)
    lin_cov = LinearConstraint(model.jac_cov(), np.ones(model.N), np.ones(model.N))
    con_cap = NonlinearConstraint(model.g_cap, -np.inf, 0.0, jac=model.jac_cap)
    con_lat = NonlinearConstraint(model.g_lat, -np.inf, 0.0, jac=model.jac_lat)

    res = minimize(
        model.objective,
        z0,
        method="trust-constr",
        jac=model.gradient,
        bounds=bounds,
        constraints=[lin_cov, con_cap, con_lat],
        options={"gtol": 1e-9, "xtol": 1e-9, "maxiter": 800},
    )
    z = res.x
    x, r = model.unpack(z)
    viol = model.max_violation(z)

    # Desem els multiplicadors de Lagrange desescalant-los a €/TB i €/s
    nu = np.asarray(res.v[0], dtype=float) * model.cost_scale
    lam = np.maximum(0.0, np.asarray(res.v[1], dtype=float) * model.cost_scale / model.S)
    mu = np.maximum(0.0, np.asarray(res.v[2], dtype=float) * model.cost_scale / model.T)

    return {
        "solver": "trust-constr",
        "success": bool(res.success and viol < 1e-5),
        "cost": model.cost(z),
        "z": z,
        "x": x,
        "r": r,
        "nit": int(res.nit),
        "time_s": time.perf_counter() - t0,
        "max_primal_viol": viol,
        "multipliers": {"nu": nu, "lambda": lam, "mu": mu},
    }


def solve_datalake_optimization(model=None, n_starts=10, seed=42):
    """Executa multi-start amb SLSQP i trust-constr i retorna el millor òptim global."""
    from src.model import DataLakeModel

    if model is None:
        model = DataLakeModel()
    starts = generate_multistart_points(model, n_starts=n_starts, seed=seed)

    slsqp_runs = [solve_slsqp(model, st["z0"]) | {"start_id": st["start_id"]} for st in starts]
    tc_runs = [solve_trust_constr(model, st["z0"]) | {"start_id": st["start_id"]} for st in starts]

    best_tc = min([r for r in tc_runs if r["success"]], key=lambda r: r["cost"])
    best_slsqp = min([r for r in slsqp_runs if r["success"]], key=lambda r: r["cost"])

    slsqp_hits = sum(1 for r in slsqp_runs if r["success"] and abs(r["cost"] - best_tc["cost"]) <= 1e-3)
    tc_hits = sum(1 for r in tc_runs if r["success"] and abs(r["cost"] - best_tc["cost"]) <= 1e-3)

    return {
        "model": model,
        "starts": starts,
        "slsqp_runs": slsqp_runs,
        "tc_runs": tc_runs,
        "best": best_tc,
        "best_slsqp": best_slsqp,
        "slsqp_hits": slsqp_hits,
        "tc_hits": tc_hits,
    }
