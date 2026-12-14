"""Algorisme propi de Gradient Descendent Projectat amb penalitzacions (PGD)."""

import time
import numpy as np


def project_simplex(matrix):
    """Projecta cada fila de x perquè tots els valors siguin >= 0 i sumin 1 (100%)."""
    arr = np.asarray(matrix, dtype=float)
    n_rows, n_cols = arr.shape
    u = np.sort(arr, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, n_cols + 1)[None, :]
    rho = np.sum(u - cssv / ind > 0.0, axis=1) - 1
    theta = cssv[np.arange(n_rows), rho] / (rho + 1.0)
    return np.maximum(arr - theta[:, None], 0.0)


def _eval_penalized_cost(model, x, r, lam, mu, rho):
    """Calcula el cost mensual més les penalitzacions per superar espai o temps."""
    r_safe = np.maximum(r, 0.1)
    cost = model.cost(model.pack(x, r))
    gc = model.g_cap(model.pack(x, r), normalized=True)
    gl = model.g_lat(model.pack(x, r), normalized=True)

    # Càstig quadràtic quan superem la capacitat (gc > 0) o el temps SLA (gl > 0)
    p_cap = np.maximum(0.0, lam + rho * gc)
    p_lat = np.maximum(0.0, mu + rho * gl)
    total = cost + (0.5 / rho) * (np.sum(p_cap ** 2 - lam ** 2) + np.sum(p_lat ** 2 - mu ** 2))

    # Gradients del cost base + gradients de les penalitzacions
    gx, gr = model.unpack(model.gradient(model.pack(x, r), scaled=False))
    lat_mat = model.L[None, :] + (model.D[:, None] / model.B[None, :]) * (1.0 + model.beta * (r - 1.0) ** 2)

    w_cap = p_cap / model.S
    gx = gx + w_cap[None, :] * (model.D[:, None] / r_safe)
    gr = gr - w_cap[None, :] * (model.D[:, None] * x / (r_safe ** 2))

    w_lat = p_lat / model.T
    gx = gx + w_lat[:, None] * lat_mat
    gr = gr + w_lat[:, None] * (2.0 * x * (model.D[:, None] / model.B[None, :]) * model.beta * (r - 1.0))
    return float(total), gx, gr, gc, gl, cost


def solve_pgd(model, z0, max_outer=35, max_inner=300):
    """Resol el problema amb PGD: bucle intern de descens + bucle extern de càstig."""
    x0, r0 = model.unpack(z0)
    x = project_simplex(x0)
    r = np.clip(r0, 1.0, model.r_max)

    lam = np.zeros(model.M)
    mu = np.zeros(model.N)
    rho = 200.0
    history = [{"iter": 0, "cost": model.cost(model.pack(x, r))}]

    t0 = time.perf_counter()
    total_iters = 0

    for _ in range(max_outer):
        step = 1e-3
        val, gx, gr, gc, gl, cost = _eval_penalized_cost(model, x, r, lam, mu, rho)

        # Fase 1: passos de gradient descendent amb projecció al 100%
        for _ in range(max_inner):
            total_iters += 1
            s = step
            for _ in range(25):
                xn = project_simplex(x - s * gx)
                rn = np.clip(r - s * gr, 1.0, model.r_max)
                val_n, gx_n, gr_n, gc_n, gl_n, cost_n = _eval_penalized_cost(model, xn, rn, lam, mu, rho)
                if val_n <= val:
                    break
                s *= 0.5  # Si no baixa el cost, reduïm la mida de pas

            dx, dr = xn - x, rn - r
            denom = float(np.sum(dx * (gx_n - gx)) + np.sum(dr * (gr_n - gr)))
            num = float(np.sum(dx ** 2) + np.sum(dr ** 2))
            step = float(np.clip(num / denom, 1e-7, 1.0)) if denom > 1e-16 else min(s * 1.5, 1.0)

            x, r = xn, rn
            val, gx, gr, gc, gl, cost = val_n, gx_n, gr_n, gc_n, gl_n, cost_n
            history.append({"iter": total_iters, "cost": cost})
            if np.sqrt(num) / max(s, 1e-12) < 1e-6:
                break

        # Fase 2: si encara hi ha infraccions, pugem el càstig rho i repetim
        lam = np.maximum(0.0, lam + rho * gc)
        mu = np.maximum(0.0, mu + rho * gl)
        if max(np.max(np.maximum(0.0, gc)), np.max(np.maximum(0.0, gl))) > 1e-6:
            rho = min(rho * 1.6, 1e7)

        z_cur = model.pack(x, r)
        if model.max_violation(z_cur) < 1e-7 and np.sqrt(num) / max(s, 1e-12) < 1e-5:
            break

    z_opt = model.pack(x, r)
    viol = model.max_violation(z_opt)
    return {
        "solver": "AL-PGD",
        "success": bool(viol < 1e-5),
        "cost": model.cost(z_opt),
        "z": z_opt,
        "x": x,
        "r": r,
        "nit": total_iters,
        "time_s": time.perf_counter() - t0,
        "max_primal_viol": viol,
        "history": history,
    }


def run_pgd_multistart(model, starts):
    """Executa PGD sobre els mateixos punts inicials per comparar amb SciPy."""
    runs = []
    for st in starts:
        res = solve_pgd(model, st["z0"])
        res["start_id"] = st["start_id"]
        runs.append(res)
    feasible = [r for r in runs if r["success"]]
    pool = feasible if feasible else runs
    best = min(pool, key=lambda r: r["cost"])
    hits = sum(1 for r in pool if abs(r["cost"] - best["cost"]) <= 1e-3)
    return {"solver": "AL-PGD", "runs": runs, "best": best, "global_hits": hits}
