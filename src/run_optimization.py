"""Stage 2: Multi-start biconvex NLP optimization, KKT validation, and AL-PGD benchmark.

Generates:
- results/optimal_solution.json
- results/multistart_runs.csv
- results/solver_comparison.csv
- results/optimal_allocation.csv
- results/kkt_multipliers.csv
- results/figures/fig3_solver_convergence_multistart.png
- results/figures/fig4_optimal_allocation_kkt.png
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config_params as cp  # noqa: E402
from src.kkt import (  # noqa: E402
    compute_dual_lower_bound,
    extract_and_verify_kkt,
    verify_shadow_prices_fd,
)
from src.model import DataLakeOptimizationModel  # noqa: E402
from src.pgd import solve_pgd_multistart  # noqa: E402
from src.solvers import generate_multistart_points, run_multistart_solver  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _save_figures(
    model: DataLakeOptimizationModel,
    slsqp_agg: dict[str, Any],
    tc_agg: dict[str, Any],
    pgd_agg: dict[str, Any],
    best_x: np.ndarray,
    best_r: np.ndarray,
    evaluation: dict[str, Any],
    kkt_report: dict[str, Any],
) -> None:
    """Generate fig3 (multi-start & convergence) and fig4 (allocation & KKT bottlenecks)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c_star = min(slsqp_agg["best_cost"], tc_agg["best_cost"], pgd_agg["best_cost"])

    # ------------------------------------------------------------------
    # Figure 3: Multi-start landscape & convergence trajectories
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    start_ids = np.arange(len(slsqp_agg["runs"]))
    width = 0.25
    slsqp_costs = [r["cost"] for r in slsqp_agg["runs"]]
    tc_costs = [r["cost"] for r in tc_agg["runs"]]
    pgd_costs = [r["cost"] for r in pgd_agg["runs"]]

    ax1.bar(
        start_ids - width,
        slsqp_costs,
        width=width,
        color="#2563eb",
        alpha=0.88,
        label="SLSQP",
    )
    ax1.bar(
        start_ids,
        tc_costs,
        width=width,
        color="#059669",
        alpha=0.88,
        label="trust-constr",
    )
    ax1.bar(
        start_ids + width,
        pgd_costs,
        width=width,
        color="#d97706",
        alpha=0.88,
        label="AL-PGD",
    )
    ax1.axhline(
        c_star,
        color="#111827",
        linestyle="--",
        linewidth=1.1,
        label=f"Global C* = {c_star:.2f} €/mes",
    )
    y_min = min(slsqp_costs + tc_costs + pgd_costs) - 0.5
    y_max = max(slsqp_costs + tc_costs + pgd_costs) + 0.7
    ax1.set_ylim(y_min, y_max)
    ax1.set_xticks(start_ids)
    ax1.set_xticklabels([f"MS{i}" for i in start_ids])
    ax1.set_xlabel("Punt inicial (Multi-Start)")
    ax1.set_ylabel("Cost mensual final (€/mes)")
    ax1.set_title("A) Cost final per punt inicial (10 execucions)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Annotate local minimum hit by SLSQP if present
    for idx, val in enumerate(slsqp_costs):
        if val - c_star > 0.5:
            ax1.annotate(
                f"Mín. local\n{val:.2f}€",
                xy=(idx - width, val),
                xytext=(idx - 0.4, val + 0.25),
                ha="center",
                fontsize=7.5,
                color="#991b1b",
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.8),
            )
            break

    # Panel B: Convergence curve for representative global run (start 0)
    for agg, color, label in [
        (slsqp_agg, "#2563eb", "SLSQP"),
        (tc_agg, "#059669", "trust-constr"),
        (pgd_agg, "#d97706", "AL-PGD"),
    ]:
        rep = agg["best"]
        hist = rep["history"]
        iters = [h["iter"] for h in hist]
        gaps = [max(abs(h["cost"] - c_star), 1e-9) for h in hist]
        ax2.semilogy(
            iters,
            gaps,
            linewidth=1.9,
            color=color,
            label=f"{label} ({rep['nit']} it., {rep['time_s'] * 1000:.1f} ms)",
        )

    ax2.set_xlabel("Iteració")
    ax2.set_ylabel(r"Diferència $|C^{(k)} - C^*|$ (€/mes, escala log)")
    ax2.set_title("B) Convergència a l'òptim global (millor execució)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Resolució Numèrica Biconvexa: Multi-Start i Comparativa de Solvers",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig3_solver_convergence_multistart.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Optimal allocation, discrete codecs, and KKT bottlenecks
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)

    tier_colors = ["#ef4444", "#f59e0b", "#3b82f6"]
    tier_short = ["T1: Hot", "T2: Warm", "T3: Cold"]
    y_pos = np.arange(model.N)
    left = np.zeros(model.N)

    for j in range(model.M):
        vals = 100.0 * best_x[:, j]
        ax1.barh(
            y_pos,
            vals,
            left=left,
            height=0.58,
            color=tier_colors[j],
            alpha=0.88,
            edgecolor="white",
            label=tier_short[j],
        )
        for i in range(model.N):
            if vals[i] >= 15.0:
                codec_lbl = evaluation["codec_grid"][i][j]
                txt = f"{vals[i]:.1f}%\n(r={best_r[i, j]:.2f}, {codec_lbl})"
                ax1.text(
                    left[i] + vals[i] / 2.0,
                    y_pos[i],
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    color="white" if j in (0, 2) else "#111827",
                    fontweight="bold",
                )
        left += vals

    # Annotate narrow positive splits (< 15%) cleanly to the right of the 100% bar
    for i in range(model.N):
        for j in range(model.M):
            pct = 100.0 * best_x[i, j]
            if 0.01 < pct < 15.0:
                codec_lbl = evaluation["codec_grid"][i][j]
                ax1.text(
                    101.8,
                    y_pos[i],
                    f"{tier_short[j]}: {pct:.1f}%\n(r={best_r[i, j]:.2f}, {codec_lbl})",
                    va="center",
                    ha="left",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#92400e" if j == 1 else "#1f2937",
                )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{model.partition_ids[i]} ({model.D[i]:.1f} TB)" for i in range(model.N)])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xlabel("Assignació per capa (%)")
    ax1.set_title("A) Repartiment òptim x* i factor de compressió r*", pad=24)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel B: Utilization of capacity and SLA constraints + shadow prices
    labels_b = [f"Cap. {t}" for t in model.tier_ids] + [f"SLA {p}" for p in model.partition_ids]
    utils_b = (
        evaluation["tier_utilization_pct"] + evaluation["partition_sla_utilization_pct"]
    )
    lam = kkt_report["multipliers"]["lambda"]
    mu = kkt_report["multipliers"]["mu"]
    shadow_vals = list(lam) + list(mu)
    shadow_units = ["€/TB·mes"] * model.M + ["€/s·mes"] * model.N

    bar_colors = ["#dc2626" if u >= 99.9 else "#64748b" for u in utils_b]
    y_b = np.arange(len(labels_b))
    ax2.barh(y_b, utils_b, height=0.6, color=bar_colors, alpha=0.88)
    ax2.axvline(100.0, color="#111827", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 185)
    ax2.set_xlabel("Ús de la restricció (% del límit)")
    ax2.set_title("B) Colls d'ampolla actius i preus ombra KKT", pad=24)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    for idx, (u, sh, unit) in enumerate(zip(utils_b, shadow_vals, shadow_units)):
        if sh > 1e-4:
            if idx < model.M:
                annot = f"{u:.1f}%  [λ_{idx + 1}={sh:.2f} {unit}]"
            else:
                annot = f"{u:.1f}%  [μ_{idx - model.M + 1}={sh:.4f} {unit}]"
            color = "#991b1b"
            weight = "bold"
        else:
            annot = f"{u:.1f}%  (marge)"
            color = "#334155"
            weight = "normal"
        x_txt = max(u + 1.8, 102.2) if u > 90.0 else u + 1.8
        ax2.text(x_txt, y_b[idx], annot, va="center", fontsize=8.0, color=color, fontweight=weight)

    fig.suptitle(
        f"Solució Òptima Global (C* = {evaluation['total_cost_eur_month']:.2f} €/mes) i Diagnòstic KKT",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig4_optimal_allocation_kkt.png", dpi=300)
    plt.close(fig)


def run_optimization_stage(verbose: bool = True) -> dict[str, Any]:
    """Execute Stage 2 multi-start optimization, KKT validation, and figure generation."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model = DataLakeOptimizationModel()
    feasibility = model.check_theoretical_feasibility()
    if not feasibility["feasible"]:
        raise RuntimeError(f"Model parameters are theoretically infeasible: {feasibility}")

    starts = generate_multistart_points(model, n_starts=10, seed=42)

    slsqp_agg = run_multistart_solver(model, "SLSQP", starts)
    tc_agg = run_multistart_solver(model, "trust-constr", starts)
    pgd_agg = solve_pgd_multistart(model, starts)

    # Select global best across all three solvers (prefer trust-constr on ties to retain exact duals)
    best_overall = min(
        [tc_agg["best"], slsqp_agg["best"], pgd_agg["best"]],
        key=lambda r: r["cost"],
    )
    if abs(tc_agg["best"]["cost"] - best_overall["cost"]) <= 1e-4:
        ref_run = tc_agg["best"]
    else:
        ref_run = best_overall

    best_x = ref_run["x"]
    best_r = ref_run["r"]
    best_z = ref_run["z"]
    evaluation = model.evaluate_solution(best_x, best_r)

    # KKT verification on trust-constr duals AND independent least-squares duals from SLSQP
    kkt_tc = extract_and_verify_kkt(
        model, best_x, best_r, multipliers=ref_run.get("multipliers"), tol=1e-5
    )
    kkt_slsqp_est = extract_and_verify_kkt(
        model, slsqp_agg["best"]["x"], slsqp_agg["best"]["r"], multipliers=None, tol=1e-5
    )

    duality = compute_dual_lower_bound(
        model,
        nu=kkt_tc["multipliers"]["nu"],
        lam=kkt_tc["multipliers"]["lambda"],
        mu=kkt_tc["multipliers"]["mu"],
        primal_cost=evaluation["total_cost_eur_month"],
    )

    shadow_fd = verify_shadow_prices_fd(
        model,
        base_cost=evaluation["total_cost_eur_month"],
        base_z=best_z,
        lam=kkt_tc["multipliers"]["lambda"],
        mu=kkt_tc["multipliers"]["mu"],
    )

    # Export multi-start runs CSV
    ms_rows: list[dict[str, Any]] = []
    for agg in (slsqp_agg, tc_agg, pgd_agg):
        for r in agg["runs"]:
            ms_rows.append(
                {
                    "solver": r["solver"],
                    "start_id": r["start_id"],
                    "start_label": r["start_label"],
                    "success": r["success"],
                    "cost_eur_month": r["cost"],
                    "nit": r["nit"],
                    "time_ms": r["time_s"] * 1000.0,
                    "max_primal_viol": r["max_primal_viol"],
                    "is_global_opt": abs(r["cost"] - evaluation["total_cost_eur_month"]) <= 1e-3,
                    "message": r["message"],
                }
            )
    pd.DataFrame(ms_rows).to_csv(RESULTS_DIR / "multistart_runs.csv", index=False)

    # Export solver summary comparison CSV
    comp_rows: list[dict[str, Any]] = []
    for agg in (slsqp_agg, tc_agg, pgd_agg):
        best_r_sol = agg["best"]
        kkt_s = extract_and_verify_kkt(
            model,
            best_r_sol["x"],
            best_r_sol["r"],
            multipliers=best_r_sol.get("multipliers") if agg["solver"] == "trust-constr" else None,
            tol=1e-4,
        )
        comp_rows.append(
            {
                "solver": agg["solver"],
                "best_cost_eur_month": agg["best_cost"],
                "worst_cost_eur_month": agg["worst_cost"],
                "mean_cost_eur_month": agg["mean_cost"],
                "std_cost_eur_month": agg["std_cost"],
                "global_hits": f"{agg['global_hits']}/{agg['n_starts']}",
                "success_runs": f"{agg['n_success']}/{agg['n_starts']}",
                "best_nit": best_r_sol["nit"],
                "mean_nit": agg["mean_nit"],
                "best_time_ms": best_r_sol["time_s"] * 1000.0,
                "mean_time_ms": agg["mean_time_s"] * 1000.0,
                "total_time_ms": agg["total_time_s"] * 1000.0,
                "max_primal_viol": best_r_sol["max_primal_viol"],
                "max_kkt_stationarity": max(
                    kkt_s["stationarity"]["max_dL_dx"],
                    kkt_s["stationarity"]["max_dL_dr"],
                ),
            }
        )
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "solver_comparison.csv", index=False)

    # Export optimal allocation CSV (all N x M pairs)
    alloc_rows: list[dict[str, Any]] = []
    for i in range(model.N):
        for j in range(model.M):
            r_val = float(best_r[i, j])
            codec = cp.project_r_to_codec(r_val)
            alloc_rows.append(
                {
                    "partition_id": model.partition_ids[i],
                    "partition_name": model.partition_names[i],
                    "tier_id": model.tier_ids[j],
                    "tier_name": model.tier_names[j],
                    "x_ij": float(best_x[i, j]),
                    "D_i_TB": float(model.D[i]),
                    "raw_assigned_TB": float(model.D[i] * best_x[i, j]),
                    "r_ij_continuous": r_val,
                    "r_ij_kkt_canonical": float(kkt_tc["r_canonical_kkt"][i][j]),
                    "compressed_TB": float(model.D[i] * best_x[i, j] / r_val),
                    "projected_codec": codec["label"],
                    "projected_ratio": float(codec["ratio"]),
                }
            )
    pd.DataFrame(alloc_rows).to_csv(RESULTS_DIR / "optimal_allocation.csv", index=False)

    # Export KKT shadow prices + finite-difference verification CSV
    pd.DataFrame(shadow_fd).to_csv(RESULTS_DIR / "kkt_multipliers.csv", index=False)

    # Export master JSON for downstream analysis & reporting
    payload = {
        "metadata": {
            "solver_reference": ref_run["solver"],
            "n_starts": len(starts),
            "seed": 42,
        },
        "feasibility": feasibility,
        "optimal_solution": {
            "C_star_eur_month": evaluation["total_cost_eur_month"],
            "storage_cost_eur_month": evaluation["storage_cost_eur_month"],
            "access_cost_eur_month": evaluation["access_cost_eur_month"],
            "x_star": best_x.tolist(),
            "r_star": best_r.tolist(),
            "r_canonical_kkt": kkt_tc["r_canonical_kkt"],
            "evaluation": evaluation,
        },
        "kkt_verification": kkt_tc,
        "kkt_slsqp_independent_cross_check": {
            "kkt_satisfied": kkt_slsqp_est["kkt_satisfied"],
            "lambda": kkt_slsqp_est["multipliers"]["lambda"],
            "mu": kkt_slsqp_est["multipliers"]["mu"],
            "nu": kkt_slsqp_est["multipliers"]["nu"],
        },
        "duality_certificate": duality,
        "shadow_price_finite_differences": shadow_fd,
        "solver_comparison": comp_rows,
    }
    with (RESULTS_DIR / "optimal_solution.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    # Generate figures
    _save_figures(model, slsqp_agg, tc_agg, pgd_agg, best_x, best_r, evaluation, kkt_tc)

    if verbose:
        print("=== Stage 2: Numerical Optimization & KKT Validation ===")
        print(f"Optimal monthly cost C*: {evaluation['total_cost_eur_month']:.6f} EUR/month")
        print(
            f"  Storage cost: {evaluation['storage_cost_eur_month']:.4f} EUR/month | "
            f"Access/CPU cost: {evaluation['access_cost_eur_month']:.4f} EUR/month"
        )
        print(
            f"  Discrete Parquet projection cost: "
            f"{evaluation['discrete_projection']['total_cost_eur_month']:.4f} EUR/month "
            f"(+{evaluation['discrete_projection']['cost_delta_pct']:.2f}%)"
        )
        print("\nSolver comparison (10 multi-starts):")
        print(pd.DataFrame(comp_rows).to_string(index=False))
        print("\nKKT verification:")
        print(f"  KKT satisfied: {kkt_tc['kkt_satisfied']}")
        print(f"  Max |dL/dx|: {kkt_tc['stationarity']['max_dL_dx']:.3e}")
        print(f"  Max |dL/dr|: {kkt_tc['stationarity']['max_dL_dr']:.3e}")
        print(f"  Max eq(10) diff: {kkt_tc['stationarity']['max_eq10_diff']:.3e}")
        print(f"  Max primal violation: {evaluation['max_primal_violation']:.3e}")
        print(f"  Max complementary slackness: {kkt_tc['complementary_slackness']['max_cs_overall']:.3e}")
        print(f"  Duality gap (EUR): {duality['abs_duality_gap_eur']:.3e} (certified={duality['globally_optimal_certified']})")
        print("\nShadow prices vs finite differences:")
        print(pd.DataFrame(shadow_fd).to_string(index=False))

    assert kkt_tc["kkt_satisfied"], "KKT conditions failed!"
    assert duality["globally_optimal_certified"], "Global optimality duality check failed!"
    return payload


def main() -> None:
    run_optimization_stage(verbose=True)


if __name__ == "__main__":
    main()
