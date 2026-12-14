"""Script d'execució de l'etapa d'optimització (SLSQP, trust-constr, KKT i PGD)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config_params as cp
from src.kkt import verify_kkt
from src.pgd import run_pgd_multistart
from src.solvers import solve_datalake_optimization

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"


def run_optimization_stage(verbose=True):
    """Executa multi-start, comprova KKT, compara amb PGD i genera les figures 3 i 4."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    opt = solve_datalake_optimization(n_starts=10, seed=42)
    model = opt["model"]
    best = opt["best"]
    pgd = run_pgd_multistart(model, opt["starts"])

    kkt = verify_kkt(model, best["x"], best["r"], best["multipliers"]["lambda"], best["multipliers"]["mu"])
    stor_c, acc_c, tot_c = model.cost_breakdown(best["z"])

    # Guardem la taula de multi-start i comparativa de solvers
    ms_rows = []
    for s_run, t_run, p_run in zip(opt["slsqp_runs"], opt["tc_runs"], pgd["runs"]):
        ms_rows.append({
            "start_id": s_run["start_id"],
            "slsqp_cost": s_run["cost"], "slsqp_nit": s_run["nit"], "slsqp_ms": s_run["time_s"] * 1000,
            "tc_cost": t_run["cost"], "tc_nit": t_run["nit"], "tc_ms": t_run["time_s"] * 1000,
            "pgd_cost": p_run["cost"], "pgd_nit": p_run["nit"], "pgd_ms": p_run["time_s"] * 1000,
        })
    pd.DataFrame(ms_rows).to_csv(RESULTS_DIR / "multistart_runs.csv", index=False)

    # Taula resum dels 3 solvers
    comp_rows = []
    for name, runs, hits in [("SLSQP", opt["slsqp_runs"], opt["slsqp_hits"]), ("trust-constr", opt["tc_runs"], opt["tc_hits"]), ("AL-PGD", pgd["runs"], pgd["global_hits"])]:
        costs = [r["cost"] for r in runs]
        comp_rows.append({
            "solver": name,
            "best_cost": min(costs), "mean_cost": np.mean(costs), "worst_cost": max(costs),
            "global_hits": f"{hits}/{len(runs)}",
            "mean_nit": np.mean([r["nit"] for r in runs]),
            "mean_time_ms": np.mean([r["time_s"] * 1000 for r in runs]),
        })
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "solver_comparison.csv", index=False)

    # Taula d'assignació òptima i preus ombra KKT
    alloc_rows = []
    for i, pid in enumerate(cp.PARTITION_IDS):
        for j, tid in enumerate(cp.TIER_IDS):
            xij, rij = float(best["x"][i, j]), float(best["r"][i, j])
            if xij > 1e-4:
                alloc_rows.append({
                    "partition": pid, "tier": tid, "x_ij": xij,
                    "raw_TB": cp.D[i] * xij, "compressed_TB": cp.D[i] * xij / rij,
                    "r_ij": rij, "closest_codec": cp.project_r_to_codec(rij)["codec"],
                })
    pd.DataFrame(alloc_rows).to_csv(RESULTS_DIR / "optimal_allocation.csv", index=False)

    kkt_rows = [{"name": f"Cap_{t}", "multiplier": float(kkt["multipliers"]["lambda"][j]), "unit": "EUR/TB·mes"} for j, t in enumerate(cp.TIER_IDS)]
    kkt_rows += [{"name": f"SLA_{p}", "multiplier": float(kkt["multipliers"]["mu"][i]), "unit": "EUR/s·mes"} for i, p in enumerate(cp.PARTITION_IDS)]
    pd.DataFrame(kkt_rows).to_csv(RESULTS_DIR / "kkt_multipliers.csv", index=False)

    summary = {
        "optimal_solution": {"C_star_eur_month": tot_c, "storage_eur": stor_c, "access_eur": acc_c, "x": best["x"].tolist(), "r": best["r"].tolist()},
        "kkt": {"satisfied": kkt["kkt_satisfied"], "lambda": kkt["multipliers"]["lambda"].tolist(), "mu": kkt["multipliers"]["mu"].tolist()},
    }
    (RESULTS_DIR / "optimal_solution.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figura 3: Multi-start (cost final de cada solver per arrencada)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    idx = np.arange(len(opt["starts"]))
    w = 0.26
    ax.bar(idx - w, [r["cost"] for r in opt["slsqp_runs"]], w, label="SLSQP", color="#2563eb")
    ax.bar(idx, [r["cost"] for r in opt["tc_runs"]], w, label="trust-constr", color="#16a34a")
    ax.bar(idx + w, [r["cost"] for r in pgd["runs"]], w, label="PGD (propi)", color="#f59e0b")
    ax.axhline(tot_c, color="black", ls="--", lw=1, label=f"Òptim global = {tot_c:.2f} €")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"MS{k}" for k in idx])
    ax.set_ylim(180, max(r["cost"] for r in pgd["runs"]) + 2)
    ax.set_ylabel("Cost mensual (€/mes)")
    ax.set_title("Comparativa Multi-Start: SLSQP vs. trust-constr vs. PGD")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_solver_convergence_multistart.png")
    plt.close(fig)

    # Figura 4: Assignació òptima i ocupació de restriccions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    x_mat = best["x"] * 100.0
    ax1.barh(cp.PARTITION_IDS, x_mat[:, 0], color="#ef4444", label="T1 Hot")
    ax1.barh(cp.PARTITION_IDS, x_mat[:, 1], left=x_mat[:, 0], color="#f59e0b", label="T2 Warm")
    ax1.barh(cp.PARTITION_IDS, x_mat[:, 2], left=x_mat[:, 0] + x_mat[:, 1], color="#3b82f6", label="T3 Cold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Assignació per capa (%)")
    ax1.set_title("Repartiment òptim per partició")
    ax1.legend()

    labels = [f"Cap {t}" for t in cp.TIER_IDS] + [f"SLA {p}" for p in cp.PARTITION_IDS]
    pcts = list(kkt["cap_usage_TB"] / model.S * 100.0) + list(kkt["lat_usage_s"] / model.T * 100.0)
    bar_cols = ["#dc2626" if v > 99.5 else "#64748b" for v in pcts]
    ax2.barh(labels, pcts, color=bar_cols)
    ax2.axvline(100.0, color="black", ls="--", lw=1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Ús del límit (%)")
    ax2.set_title("Colls d'ampolla actius (100% = saturat)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_optimal_allocation_kkt.png")
    plt.close(fig)

    if verbose:
        print(f"Optimització completa: C*={tot_c:.2f} EUR/mes, KKT={kkt['kkt_satisfied']}")
    return summary
