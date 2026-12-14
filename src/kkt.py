"""Verificació numèrica de les 4 condicions KKT i lectura dels preus ombra."""

import numpy as np


def verify_kkt(model, x, r, lam, mu, tol=1e-4):
    """Comprova estacionarietat, viabilitat primària, viabilitat dual i complementarietat."""
    z = model.pack(x, r)

    # 1. Estacionarietat: calculem les derivades del Lagrangià sense els límits de caixa
    grad_c = model.gradient(z, scaled=False)
    jac_cap = model.jac_cap(z, normalized=False)
    jac_lat = model.jac_lat(z, normalized=False)
    grad_l_raw = grad_c + lam @ jac_cap + mu @ jac_lat
    gx_raw, gr_raw = model.unpack(grad_l_raw)

    # Per a cada partició i, recuperem nu_i (multiplicador de sum x_ij = 1) des de la capa activa
    nu = np.zeros(model.N)
    for i in range(model.N):
        j_act = int(np.argmax(x[i]))
        nu[i] = -gx_raw[i, j_act]

    # Multiplicadors de caixa: xi >= 0 (x >= 0), eta >= 0 (r >= 1), eta_bar >= 0 (r <= r_max)
    xi = np.maximum(0.0, gx_raw + nu[:, None])
    eta = np.maximum(0.0, gr_raw)
    eta_bar = np.maximum(0.0, -gr_raw)

    stat_x = float(np.max(np.abs(gx_raw + nu[:, None] - xi)))
    stat_r = float(np.max(np.abs(gr_raw - eta + eta_bar)))

    # 2. Viabilitat primària (totes les restriccions complertes)
    primal_viol = model.max_violation(z)

    # 3. Viabilitat dual (tots els multiplicadors de desigualtat >= 0)
    min_dual = float(min(np.min(lam), np.min(mu), np.min(xi), np.min(eta), np.min(eta_bar)))

    # 4. Complementarietat fluixa (multiplicador * restricció == 0)
    cap_raw = model.g_cap(z, normalized=False)
    lat_raw = model.g_lat(z, normalized=False)
    comp_cap = float(np.max(np.abs(lam * cap_raw)))
    comp_lat = float(np.max(np.abs(mu * lat_raw)))
    comp_box = float(max(np.max(np.abs(xi * x)), np.max(np.abs(eta * (1.0 - r))), np.max(np.abs(eta_bar * (r - model.r_max)))))
    max_comp = max(comp_cap, comp_lat, comp_box)

    passed = (stat_x < tol) and (stat_r < tol) and (primal_viol < tol) and (min_dual >= -tol) and (max_comp < tol)

    return {
        "kkt_satisfied": bool(passed),
        "stationarity_x": stat_x,
        "stationarity_r": stat_r,
        "primal_violation": primal_viol,
        "min_dual_multiplier": min_dual,
        "max_complementarity": max_comp,
        "multipliers": {"nu": nu, "lambda": lam, "mu": mu},
        "cap_usage_TB": np.sum(model.D[:, None] * x / r, axis=0),
        "lat_usage_s": np.sum(x * (model.L[None, :] + (model.D[:, None] / model.B[None, :]) * (1.0 + model.beta * (r - 1.0) ** 2)), axis=1),
    }
