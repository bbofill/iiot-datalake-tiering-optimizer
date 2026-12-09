"""Stage 3: Baselines, SLA-aware discrete MILP refinement, sensitivity sweeps, and FinOps figures.

Generates:
- results/baselines_comparison.csv
- results/discrete_refinement.json
- results/sensitivity_s1.csv
- results/sensitivity_sla_global.csv
- results/sensitivity_t2.csv
- results/sensitivity_joint_grid.csv
- results/experiments_summary.json
- results/figures/fig5_baselines_monthly_bill.png
- results/figures/fig6_tier_distribution_discrete_refinement.png
- results/figures/fig7_sensitivity_s1_capacity.png
- results/figures/fig8_sensitivity_sla_finops.png
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config_params as cp  # noqa: E402
from src.experiments import (  # noqa: E402
    evaluate_baselines,
    find_exact_s1_feasibility_threshold,
    run_joint_s1_tau_grid,
    run_s1_capacity_sweep,
    run_sla_global_sweep,
    run_t2_sla_sweep,
    solve_discrete_parquet_milp,
)
from src.model import DataLakeOptimizationModel  # noqa: E402
from src.solvers import solve_datalake_optimization  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _configure_plot_style() -> None:
    """Configure Matplotlib/Seaborn plot defaults (300 DPI)."""
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.linestyle": ":",
            "grid.alpha": 0.45,
            "figure.dpi": 300,
        }
    )


def _plot_fig5_baselines(
    baselines_df: pd.DataFrame,
    c_star: float,
    out_path: Path,
) -> None:
    """Figure 5: Monthly bill comparison (Optimum vs Baselines) and Cap/SLA feasibility map."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=300
    )

    # Order scenarios from highest to lowest monthly cost, capping axis for extreme Cold values
    plot_order = [
        "B5_COLD_ZSTD19",
        "B4_COLD_NONE",
        "B3_WARM_NONE",
        "B6_TIERING_NONE",
        "B7_UNIFORM_SNAPPY",
        "B7_UNIFORM_LZ4",
        "B1_HOT_NONE",
        "B2_HOT_ZSTD19",
        "OPT_DISC_PARETO",
        "OPT_DISC_SAFE_ALL",
        "OPT_CONT_GLOBAL",
    ]
    sub = (
        baselines_df.set_index("scenario_id")
        .loc[plot_order]
        .reset_index()
    )

    short_labels = {
        "B5_COLD_ZSTD19": "100% Cold · ZSTD_19",
        "B4_COLD_NONE": "100% Cold · Sense compr.",
        "B3_WARM_NONE": "100% Warm · Sense compr.",
        "B6_TIERING_NONE": "Tiering estàtic · Sense compr.",
        "B7_UNIFORM_SNAPPY": "LP Còdec únic (SNAPPY)",
        "B7_UNIFORM_LZ4": "LP Còdec únic (LZ4)",
        "B1_HOT_NONE": "100% Hot · Sense compr.",
        "B2_HOT_ZSTD19": "100% Hot · ZSTD_19",
        "OPT_DISC_PARETO": "Òptim Discret Pareto",
        "OPT_DISC_SAFE_ALL": "Òptim Discret SLA-Safe",
        "OPT_CONT_GLOBAL": "Òptim Global Continu (C*)",
    }
    y_labels = [short_labels[sid] for sid in sub["scenario_id"]]
    y_pos = np.arange(len(sub))

    # Cap horizontal axis at 1,180 EUR/month and annotate truncated Cold bars
    x_cap = 1180.0
    stor_vals = sub["storage_cost_eur_month"].to_numpy()
    acc_vals = sub["access_cost_eur_month"].to_numpy()
    tot_vals = sub["total_cost_eur_month"].to_numpy()
    feas_flags = sub["feasible"].to_numpy()

    stor_disp = np.minimum(stor_vals, x_cap)
    acc_disp = np.minimum(acc_vals, np.maximum(0.0, x_cap - stor_disp))

    ax1.barh(
        y_pos,
        stor_disp,
        height=0.62,
        color="#2563eb",
        alpha=0.90,
        edgecolor="white",
        label="Emmagatzematge físic (€/mes)",
    )
    ax1.barh(
        y_pos,
        acc_disp,
        left=stor_disp,
        height=0.62,
        color="#f59e0b",
        alpha=0.90,
        edgecolor="white",
        label="Accés i CPU descompressió (€/mes)",
    )

    ax1.axvline(
        c_star,
        color="#059669",
        linestyle="--",
        linewidth=1.5,
        label=f"Òptim C* = {c_star:.2f} €/mes",
    )

    for idx, (tot, feas) in enumerate(zip(tot_vals, feas_flags)):
        disp_end = min(tot, x_cap)
        status_tag = " [FACTIBLE]" if feas else " [INFACTIBLE]"
        tag_color = "#065f46" if feas else "#991b1b"
        savings_pct = 100.0 * (tot - c_star) / tot if tot > c_star + 1e-6 else 0.0
        sav_txt = f" (-{savings_pct:.1f}%)" if savings_pct > 0.5 else ""

        if tot > x_cap:
            ax1.text(
                x_cap - 15,
                y_pos[idx],
                " // ",
                va="center",
                ha="right",
                fontsize=11,
                fontweight="bold",
                color="white",
            )
            ax1.text(
                x_cap + 14,
                y_pos[idx],
                f"{tot:,.1f} €{sav_txt}{status_tag}",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=tag_color,
            )
        else:
            ax1.text(
                disp_end + 14,
                y_pos[idx],
                f"{tot:.2f} €{sav_txt}{status_tag}",
                va="center",
                fontsize=8.2,
                fontweight="bold" if idx >= len(sub) - 3 else "normal",
                color=tag_color,
            )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, x_cap + 430)
    ax1.set_xlabel("Factura mensual total (€/mes, barres truncades > 1.180 €)")
    ax1.set_title("A) Desglossament de factura mensual i estalvi de C* davant baselines")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel B: Heatmap of Constraint Compliance Ratio (Capacity & SLA utilization %)
    # Columns: Cap T1, Cap T2, Cap T3, SLA P1, SLA P2, SLA P3, SLA P4, SLA P5
    cap_limits = np.array(cp.S, dtype=float)
    sla_limits = np.array(cp.T, dtype=float)

    util_matrix = np.zeros((len(sub), 8), dtype=float)
    annot_matrix: list[list[str]] = []
    for row_idx, row in sub.iterrows():
        c_util = 100.0 * np.asarray(row["tier_compressed_TB"], dtype=float) / cap_limits
        s_util = 100.0 * np.asarray(row["partition_latency_s"], dtype=float) / sla_limits
        vec = np.concatenate([c_util, s_util])
        util_matrix[row_idx] = vec
        row_ann: list[str] = []
        for val in vec:
            if val > 999:
                row_ann.append(f"{val/100:.0f}x")
            else:
                row_ann.append(f"{val:.0f}%")
        annot_matrix.append(row_ann)

    # Color mapping: <= 100% green/teal gradient, > 100% red alert
    safe_ratio = np.maximum(util_matrix / 100.0, 1e-6)
    color_score = np.where(
        util_matrix <= 100.05,
        util_matrix / 100.0,
        1.0 + np.minimum(1.0, np.log10(safe_ratio)),
    )
    cmap = sns.diverging_palette(150, 15, s=85, l=52, center="light", as_cmap=True)

    sns.heatmap(
        color_score,
        ax=ax2,
        cmap=cmap,
        vmin=0.0,
        vmax=2.0,
        center=1.0,
        annot=np.asarray(annot_matrix),
        fmt="",
        annot_kws={"size": 7.6, "weight": "bold"},
        cbar=False,
        linewidths=0.8,
        linecolor="white",
        yticklabels=False,
        xticklabels=["Cap\nT1", "Cap\nT2", "Cap\nT3", "SLA\nP1", "SLA\nP2", "SLA\nP3", "SLA\nP4", "SLA\nP5"],
    )
    ax2.axvline(3.0, color="#111827", linewidth=1.6)
    ax2.set_title("B) Saturació Capacitat i SLA (≤100% ok, >100% viola)", fontsize=10.4)
    ax2.set_xlabel("Restriccions de Capacitat física (T1–T3) i Latència màxima SLA (P1–P5)")

    fig.suptitle(
        "Avaluació Econòmica i Operativa: Solució Òptima enfront d'Estratègies Base (10 TB/mes)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig6_distribution_and_refinement(
    model: DataLakeOptimizationModel,
    x_star: np.ndarray,
    r_star: np.ndarray,
    milp_safe: dict[str, Any],
    milp_pareto: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 6: Data distribution across tiers (raw vs compressed) & SLA-safe discrete Parquet refinement."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    ev_cont = model.evaluate_solution(x_star, r_star)
    tier_names = [
        "T1: Hot\n($S_1=1.2$ TB)",
        "T2: Warm\n($S_2=2.5$ TB)",
        "T3: Cold\n($S_3=10.0$ TB)",
    ]
    p_colors = ["#ef4444", "#f97316", "#eab308", "#10b981", "#3b82f6"]

    # Panel A: Grouped stacked bars per Tier — Raw volume D_i x_{ij}^* vs Physical compressed D_i x_{ij}^* / r_{ij}^*
    x_idx = np.arange(model.M)
    width = 0.34

    bottom_raw = np.zeros(model.M)
    bottom_comp = np.zeros(model.M)
    raw_mat = model.D[:, None] * x_star
    comp_mat = raw_mat / r_star

    for i in range(model.N):
        ax1.bar(
            x_idx - width / 2,
            raw_mat[i],
            width=width,
            bottom=bottom_raw,
            color=p_colors[i],
            alpha=0.92,
            edgecolor="white",
            label=f"{model.partition_ids[i]} ({model.D[i]:.1f} TB, f={model.f[i]:g})",
        )
        ax1.bar(
            x_idx + width / 2,
            comp_mat[i],
            width=width,
            bottom=bottom_comp,
            color=p_colors[i],
            alpha=0.58,
            edgecolor="#1f2937",
            hatch="//",
        )
        bottom_raw += raw_mat[i]
        bottom_comp += comp_mat[i]

    # Plot tier physical capacities S_j over the compressed bar
    for j in range(model.M):
        ax1.plot(
            [x_idx[j] + 0.02, x_idx[j] + width + 0.02],
            [model.S[j], model.S[j]],
            color="#111827",
            linestyle="--",
            linewidth=1.8,
        )
        ax1.text(
            x_idx[j] - width / 2,
            bottom_raw[j] + 0.14,
            f"Brut\n{bottom_raw[j]:.2f} TB",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1e293b",
        )
        ax1.text(
            x_idx[j] + width / 2,
            bottom_comp[j] + 0.14,
            f"Físic\n{bottom_comp[j]:.2f} TB",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#334155",
        )

    ax1.plot([], [], color="#111827", linestyle="--", linewidth=1.8, label="Límit físic $S_j$ (sobre barra comprimida)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(tier_names)
    ax1.set_ylim(0, 7.2)
    ax1.set_ylabel("Volum mensual assignat (TB/mes)")
    ax1.set_title("A) Volum brut vs. físic comprimit per capa (Òptim Continu)")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Continuous optimum vs naive rounding vs SLA-safe MILP refinement
    disc_naive = ev_cont["discrete_projection"]
    r_naive = np.asarray(disc_naive["r_discrete"], dtype=float)
    ev_naive = model.evaluate_solution(x_star, r_naive)

    p_idx = np.arange(model.N)
    bar_w = 0.22

    u_cont = np.asarray(ev_cont["partition_sla_utilization_pct"])
    u_naive = np.asarray(ev_naive["partition_sla_utilization_pct"])
    u_safe = np.asarray(milp_safe["evaluation"]["partition_sla_utilization_pct"])
    u_par = np.asarray(milp_pareto["evaluation"]["partition_sla_utilization_pct"])

    ax2.bar(
        p_idx - 1.5 * bar_w,
        u_cont,
        width=bar_w,
        color="#059669",
        alpha=0.90,
        label=f"Continu C* ({ev_cont['total_cost_eur_month']:.2f} € · Factible)",
    )
    ax2.bar(
        p_idx - 0.5 * bar_w,
        u_naive,
        width=bar_w,
        color="#dc2626",
        alpha=0.88,
        label=f"Discret ingenu ({disc_naive['total_cost_eur_month']:.2f} € · Viola P2 +5.4s)",
    )
    ax2.bar(
        p_idx + 0.5 * bar_w,
        u_safe,
        width=bar_w,
        color="#2563eb",
        alpha=0.90,
        label=f"MILP SLA-Safe ({milp_safe['model_cost_eur_month']:.2f} € · Factible)",
    )
    ax2.bar(
        p_idx + 1.5 * bar_w,
        u_par,
        width=bar_w,
        color="#7c3aed",
        alpha=0.88,
        label=f"MILP Pareto-5 ({milp_pareto['model_cost_eur_month']:.2f} € · Empíric {milp_pareto['empirical_pyarrow_cost_eur_month']:.1f} €)",
    )

    ax2.axhline(100.0, color="#111827", linestyle="--", linewidth=1.3, label="Frontera màxima SLA (100%)")
    ax2.annotate(
        f"Violació SLA P2: {u_naive[1]:.1f}%\n(40.35 s > 35.0 s amb ZSTD_2)",
        xy=(1 - 0.5 * bar_w, u_naive[1]),
        xytext=(0.12, 125.0),
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
    )

    ax2.set_xticks(p_idx)
    ax2.set_xticklabels([f"{pid}\n(T={t:.0f}s)" for pid, t in zip(model.partition_ids, model.T)])
    ax2.set_ylim(0, 142)
    ax2.set_ylabel("Ús del pressupost de temps SLA (%)")
    ax2.set_title("B) Refinament de discretització Parquet: correcció de violació SLA")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Distribució Multi-Tier de Dades i Refinament Pràctic de Còdecs Apache Parquet",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig7_s1_sensitivity(
    s1_df: pd.DataFrame,
    s1_min_exact: float,
    out_path: Path,
) -> None:
    """Figure 7: Parametric sensitivity wrt Hot tier capacity S_1 (Cost, Shadow Prices, Tier Regimes)."""
    feas = s1_df[s1_df["feasible"]].copy().sort_values("S_1_TB")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    s_vals = feas["S_1_TB"].to_numpy()
    c_vals = feas["total_cost_eur_month"].to_numpy()
    lam1_vals = feas["lambda_1_hot"].to_numpy()

    # Panel A: Optimal monthly cost C*(S_1) + Shadow price lambda_1*(S_1)
    ax1.axvspan(0.25, s1_min_exact, color="#fee2e2", alpha=0.75, label=f"Regió infactible ($S_1 < {s1_min_exact:.2f}$ TB)")
    ax1.plot(s_vals, c_vals, color="#1d4ed8", marker="o", markersize=4.5, linewidth=2.3, label="Cost òptim $C^*(S_1)$ [€/mes]")
    ax1.axvline(1.20, color="#111827", linestyle="--", linewidth=1.2, label="Disseny base $S_1 = 1.20$ TB ($C^* = 183.41$ €)")

    # Plot tangent line at S1 = 1.20 TB with slope -lambda_1^* = -205.31 EUR/TB
    base_row = feas.iloc[(feas["S_1_TB"] - 1.20).abs().argsort().iloc[0]]
    s_tan = np.linspace(0.75, 1.42, 40)
    c_tan = base_row["total_cost_eur_month"] - base_row["lambda_1_hot"] * (s_tan - base_row["S_1_TB"])
    ax1.plot(
        s_tan,
        c_tan,
        color="#059669",
        linestyle="-.",
        linewidth=1.6,
        label=f"Tangent KKT: $-\\lambda_1^* = -{base_row['lambda_1_hot']:.1f}$ €/TB",
    )

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(
        s_vals,
        lam1_vals,
        color="#dc2626",
        marker="s",
        markersize=4.0,
        linewidth=1.9,
        linestyle=":",
        label="Preu ombra $\\lambda_1^*(S_1)$ [€/TB·mes]",
    )
    ax1_r.set_ylabel("Preu ombra de capacitat $\\lambda_1^*$ (€/TB·mes)", color="#dc2626")
    ax1_r.tick_params(axis="y", colors="#dc2626")
    ax1_r.set_ylim(-30, max(lam1_vals) * 1.08)

    ax1.set_xlim(0.25, 3.50)
    ax1.set_ylim(105, max(c_vals) * 1.08)
    ax1.set_xlabel("Capacitat física contractada a la Capa Hot $S_1$ (TB)")
    ax1.set_ylabel("Cost mensual òptim $C^*$ (€/mes)", color="#1d4ed8")
    ax1.set_title("A) Corba de cost $C^*(S_1)$ i preu ombra marginal $\\lambda_1^*$")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.9, frameon=True)

    # Panel B: Structural Transition of Raw Data Allocation across Tiers + Active Duals
    ax2.axvspan(0.25, s1_min_exact, color="#fee2e2", alpha=0.75)
    ax2.stackplot(
        s_vals,
        feas["raw_hot_TB"],
        feas["raw_warm_TB"],
        feas["raw_cold_TB"],
        colors=["#ef4444", "#f59e0b", "#3b82f6"],
        alpha=0.82,
        labels=["T1: Hot (TB bruts)", "T2: Warm (TB bruts)", "T3: Cold (TB bruts)"],
    )
    ax2.axvline(1.20, color="#111827", linestyle="--", linewidth=1.2, label="Base $S_1 = 1.20$ TB")
    ax2.axvline(1.2427, color="#065f46", linestyle=":", linewidth=1.3, label="Fi desbordament a Warm ($S_1 = 1.24$ TB)")
    ax2.axvline(2.8816, color="#1e3a8a", linestyle=":", linewidth=1.3, label="Marge lliure Hot ($\\lambda_1^* = 0, S_1 \\geq 2.88$ TB)")

    ax2.set_xlim(0.25, 3.50)
    ax2.set_ylim(0, 10.6)
    ax2.set_xlabel("Capacitat física contractada a la Capa Hot $S_1$ (TB)")
    ax2.set_ylabel("Repartiment dels 10 TB/mes bruts per capa (TB)")
    ax2.set_title("B) Transició de règims d'emmagatzematge segons $S_1$")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Anàlisi de Sensibilitat Paramètrica respecte a la Capacitat de la Capa Ràpida ($S_1$)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig8_sla_and_finops_surface(
    sla_global_df: pd.DataFrame,
    t2_df: pd.DataFrame,
    joint_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 8: SLA Latency Sensitivity (T_2 and global tau) & 2D FinOps trade-off surface."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Active bottleneck T_2 sweep (P2 Operational SLA, base = 35 s, T_min = 20.05 s)
    f_t2 = t2_df[t2_df["feasible"]].copy().sort_values("T_2_s")
    ax1.axvspan(18.5, 20.05, color="#fee2e2", alpha=0.75, label="Infactible ($T_2 \\leq 20.05$ s)")
    ax1.plot(
        f_t2["T_2_s"],
        f_t2["total_cost_eur_month"],
        color="#1d4ed8",
        marker="o",
        markersize=4.2,
        linewidth=2.2,
        label="Cost $C^*(T_2)$ [€/mes]",
    )
    ax1.axvline(35.0, color="#111827", linestyle="--", linewidth=1.2, label="SLA base $T_2 = 35$ s")

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.semilogy(
        f_t2["T_2_s"],
        np.maximum(f_t2["mu_2"], 1e-4),
        color="#dc2626",
        marker="^",
        markersize=4.0,
        linewidth=1.8,
        linestyle=":",
        label="Preu ombra $\\mu_2^*$ (log)",
    )
    ax1_r.set_ylabel("Preu ombra SLA $\\mu_2^*$ (€/s·mes, log)", color="#dc2626")
    ax1_r.tick_params(axis="y", colors="#dc2626")

    ax1.set_xlim(18.5, 50.0)
    ax1.set_xlabel("Límit SLA Partició P2: $T_2$ (segons)")
    ax1.set_ylabel("Cost mensual òptim $C^*$ (€/mes)", color="#1d4ed8")
    ax1.set_title("A) Sensibilitat de l'SLA actiu $T_2$ (P2)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: Global SLA scaling factor tau (T_i = tau * T_{i,base}) and activation of mu_1, mu_2, mu_3
    f_tau = sla_global_df[sla_global_df["feasible"]].copy().sort_values("tau_sla_factor")
    tau_min_theory = float(np.max((cp.L[0] + cp.D / cp.B[0]) / cp.T))  # P1: 10.05 / 15.0 = 0.67
    ax2.axvspan(58.0, tau_min_theory * 100.0, color="#fee2e2", alpha=0.75, label=f"Infactible ($\\tau \\leq {tau_min_theory*100:.0f}\\%$)")

    ax2.plot(
        f_tau["tau_sla_factor"] * 100.0,
        f_tau["mu_1"],
        color="#ef4444",
        marker="o",
        markersize=4.0,
        linewidth=2.0,
        label="$\\mu_1^*$ (P1 Temps real)",
    )
    ax2.plot(
        f_tau["tau_sla_factor"] * 100.0,
        f_tau["mu_2"],
        color="#f59e0b",
        marker="s",
        markersize=4.0,
        linewidth=2.0,
        label="$\\mu_2^*$ (P2 Operatiu)",
    )
    ax2.plot(
        f_tau["tau_sla_factor"] * 100.0,
        f_tau["mu_3"],
        color="#10b981",
        marker="^",
        markersize=4.0,
        linewidth=1.8,
        label="$\\mu_3^*$ (P3 Diagnòstic)",
    )
    ax2.axvline(100.0, color="#111827", linestyle="--", linewidth=1.2, label="SLA nominal (100%)")

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(
        f_tau["tau_sla_factor"] * 100.0,
        f_tau["total_cost_eur_month"],
        color="#1e3a8a",
        linestyle="-.",
        linewidth=2.0,
        label="Cost total $C^*(\\tau)$",
    )
    ax2_r.set_ylabel("Cost mensual $C^*(\\tau)$ (€/mes)", color="#1e3a8a")
    ax2_r.tick_params(axis="y", colors="#1e3a8a")

    ax2.set_xlim(58, 160)
    ax2.set_xlabel("Factor global de marge SLA $\\tau$ (% sobre $T_{\\mathrm{base}}$)")
    ax2.set_ylabel("Multiplicadors de latència $\\mu_i^*$ (€/s·mes)")
    ax2.set_title("B) Cascada de colls d'ampolla SLA ($\\tau \\cdot T_i$)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True)

    # Panel C: 2D Joint FinOps Surface C*(S_1, tau)
    piv = joint_df.pivot(index="tau_sla_factor", columns="S_1_TB", values="total_cost_eur_month")
    piv = piv.sort_index(ascending=False)
    annot_grid = piv.map(lambda v: "" if pd.isna(v) else f"{v:.0f}€")

    sns.heatmap(
        piv,
        ax=ax3,
        cmap="YlGnBu_r",
        annot=annot_grid,
        fmt="",
        annot_kws={"size": 7.6, "weight": "bold"},
        cbar_kws={"label": "Cost òptim $C^*$ (€/mes)"},
        linewidths=0.6,
        linecolor="white",
    )
    for row_i in range(piv.shape[0]):
        for col_j in range(piv.shape[1]):
            if pd.isna(piv.iloc[row_i, col_j]):
                ax3.add_patch(
                    plt.Rectangle(
                        (col_j, row_i),
                        1.0,
                        1.0,
                        facecolor="#fee2e2",
                        edgecolor="white",
                        lw=0.6,
                        zorder=2,
                    )
                )
                ax3.text(
                    col_j + 0.5,
                    row_i + 0.5,
                    "INF",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#991b1b",
                    zorder=3,
                )
    ax3.set_xticklabels([f"{c:.2f}" for c in piv.columns], rotation=35)
    ax3.set_yticklabels([f"{int(round(r * 100))}%" for r in piv.index], rotation=0)
    ax3.set_xlabel("Capacitat Capa Hot $S_1$ (TB)")
    ax3.set_ylabel("Escala global d'SLA $\\tau$ (% de $T_{\\mathrm{base}}$)")
    ax3.set_title("C) Superfície conjunta FinOps $C^*(S_1, \\tau)$")

    fig.suptitle(
        "Sensibilitat dels Acords de Nivell de Servei (SLA) i Governança FinOps Conjunta",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_experiments_stage(plots_only: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Execute Stage 3 baselines, discrete MILP refinement, sensitivity sweeps, and figures."""
    if plots_only:
        regenerate_figures_from_saved()
        return {"mode": "plots_only"}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    model = DataLakeOptimizationModel()

    # Load Stage 2 optimal solution (or re-solve deterministically if absent)
    opt_json_path = RESULTS_DIR / "optimal_solution.json"
    if opt_json_path.exists():
        with opt_json_path.open("r", encoding="utf-8") as fh:
            opt_data = json.load(fh)
        x_star = np.asarray(opt_data["optimal_solution"]["x_star"], dtype=float)
        r_star = np.asarray(opt_data["optimal_solution"]["r_star"], dtype=float)
        c_star = float(opt_data["optimal_solution"]["C_star_eur_month"])
    else:
        opt_res = solve_datalake_optimization(n_starts=10, seed=42, method="both")
        x_star = opt_res["x_opt"]
        r_star = opt_res["r_opt"]
        c_star = float(opt_res["cost_opt"])

    # 1. Baselines & Discrete Parquet Refinements
    baselines = evaluate_baselines(model, opt_cost=c_star, x_star=x_star, r_star=r_star)
    baselines_df = pd.DataFrame(baselines)
    csv_cols = [
        "scenario_id",
        "name",
        "category",
        "total_cost_eur_month",
        "storage_cost_eur_month",
        "access_cost_eur_month",
        "savings_vs_this_eur_month",
        "savings_vs_this_pct",
        "cost_ratio_vs_opt",
        "feasible",
        "max_capacity_violation_TB",
        "max_sla_violation_s",
        "n_tiers_capacity_met",
        "n_sla_partitions_met",
        "violations_summary",
    ]
    baselines_df[csv_cols].to_csv(RESULTS_DIR / "baselines_comparison.csv", index=False)

    milp_safe_all = solve_discrete_parquet_milp(model, pareto_filter="none")
    milp_safe_union = solve_discrete_parquet_milp(model, pareto_filter="union")
    milp_safe_pareto = solve_discrete_parquet_milp(model, pareto_filter="strict")

    ev_base = model.evaluate_solution(x_star, r_star)
    naive_disc = dict(ev_base["discrete_projection"])
    bench_lookup = pd.read_csv(RESULTS_DIR / "parquet_benchmark.csv").set_index("label")
    emp_naive_cost = 0.0
    for i_p in range(model.N):
        for j_t in range(model.M):
            if x_star[i_p, j_t] > 1e-6:
                lbl = ev_base["codec_grid"][i_p][j_t]
                rk = float(bench_lookup.loc[lbl, "compression_ratio"])
                rcpu = float(bench_lookup.loc[lbl, "rel_cpu_cost"])
                emp_naive_cost += (
                    model.c_stor[j_t] * model.D[i_p] * x_star[i_p, j_t] / rk
                    + model.f[i_p] * model.c_acc[j_t] * model.D[i_p] * x_star[i_p, j_t] * rcpu
                )
    naive_disc["empirical_pyarrow_cost_eur_month"] = float(emp_naive_cost)

    refinement_payload = {
        "continuous_optimum_eur_month": c_star,
        "naive_nearest_projection": naive_disc,
        "sla_safe_milp_all22": {
            k: v
            for k, v in milp_safe_all.items()
            if k not in ("x", "r", "evaluation")
        },
        "sla_safe_milp_pareto_union11": {
            k: v
            for k, v in milp_safe_union.items()
            if k not in ("x", "r", "evaluation")
        },
        "sla_safe_milp_pareto_strict5": {
            k: v
            for k, v in milp_safe_pareto.items()
            if k not in ("x", "r", "evaluation")
        },
    }
    with (RESULTS_DIR / "discrete_refinement.json").open("w", encoding="utf-8") as fh:
        json.dump(refinement_payload, fh, indent=2, ensure_ascii=False)

    # 2. Parametric Sensitivity Sweeps
    s1_min_exact = find_exact_s1_feasibility_threshold()
    s1_df = run_s1_capacity_sweep(n_starts=6)
    s1_df.to_csv(RESULTS_DIR / "sensitivity_s1.csv", index=False)

    sla_global_df = run_sla_global_sweep(n_starts=6)
    sla_global_df.to_csv(RESULTS_DIR / "sensitivity_sla_global.csv", index=False)

    t2_df = run_t2_sla_sweep(n_starts=6)
    t2_df.to_csv(RESULTS_DIR / "sensitivity_t2.csv", index=False)

    joint_df = run_joint_s1_tau_grid(n_starts=4)
    joint_df.to_csv(RESULTS_DIR / "sensitivity_joint_grid.csv", index=False)

    # 3. High-Resolution Figures (300 DPI)
    _plot_fig5_baselines(
        baselines_df=baselines_df,
        c_star=c_star,
        out_path=FIGURES_DIR / "fig5_baselines_monthly_bill.png",
    )
    _plot_fig6_distribution_and_refinement(
        model=model,
        x_star=x_star,
        r_star=r_star,
        milp_safe=milp_safe_all,
        milp_pareto=milp_safe_pareto,
        out_path=FIGURES_DIR / "fig6_tier_distribution_discrete_refinement.png",
    )
    _plot_fig7_s1_sensitivity(
        s1_df=s1_df,
        s1_min_exact=s1_min_exact,
        out_path=FIGURES_DIR / "fig7_sensitivity_s1_capacity.png",
    )
    _plot_fig8_sla_and_finops_surface(
        sla_global_df=sla_global_df,
        t2_df=t2_df,
        joint_df=joint_df,
        out_path=FIGURES_DIR / "fig8_sensitivity_sla_finops.png",
    )

    # 4. Master JSON Summary
    s1_feas = s1_df[s1_df["feasible"]]
    unconstrained_cost = float(s1_feas["total_cost_eur_month"].min())

    summary_payload: dict[str, Any] = {
        "reference_optimum_eur_month": c_star,
        "exact_s1_min_feasible_TB": s1_min_exact,
        "section_8_1_global_min_compressed_TB": float(np.sum(cp.D) / cp.R_MAX),
        "unconstrained_hot_capacity_cost_eur_month": unconstrained_cost,
        "max_additional_savings_from_expanding_S1_eur_month": float(c_star - unconstrained_cost),
        "sla_unconstrained_cost_eur_month": float(sla_global_df["total_cost_eur_month"].min()),
        "max_additional_savings_from_relaxing_all_SLAs_eur_month": float(
            c_star - float(sla_global_df["total_cost_eur_month"].min())
        ),
        "baselines_overview": baselines_df[csv_cols].to_dict(orient="records"),
        "discrete_refinement": refinement_payload,
    }
    with (RESULTS_DIR / "experiments_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, ensure_ascii=False)

    if verbose:
        print("=== Stage 3: Baselines, Sensitivity Analysis & Discrete MILP Refinement ===")
        print(f"Reference continuous global optimum C*: {c_star:.4f} EUR/month")
        print(f"Exact physical Hot capacity threshold S_{{1,min}}: {s1_min_exact:.4f} TB")
        print("\n1. Baselines & Refinements Table:")
        print(
            baselines_df[
                [
                    "scenario_id",
                    "total_cost_eur_month",
                    "savings_vs_this_pct",
                    "feasible",
                    "violations_summary",
                ]
            ].to_string(index=False)
        )
        print("\n2. Discrete Parquet Refinement Summary:")
        print(
            f"  Naive nearest: {refinement_payload['naive_nearest_projection']['total_cost_eur_month']:.4f} EUR/mes "
            f"(max SLA viol = {refinement_payload['naive_nearest_projection']['max_sla_violation_s']:.3f} s)"
        )
        print(
            f"  MILP SLA-Safe (22 codecs): {milp_safe_all['model_cost_eur_month']:.4f} EUR/mes "
            f"(Empirical PyArrow = {milp_safe_all['empirical_pyarrow_cost_eur_month']:.4f} EUR/mes, SLA viol = {milp_safe_all['max_sla_violation_s']:.3e} s)"
        )
        print(
            f"  MILP Pareto-Strict (5 codecs): {milp_safe_pareto['model_cost_eur_month']:.4f} EUR/mes "
            f"(Empirical PyArrow = {milp_safe_pareto['empirical_pyarrow_cost_eur_month']:.4f} EUR/mes, SLA viol = {milp_safe_pareto['max_sla_violation_s']:.3e} s)"
        )

    return summary_payload


def regenerate_figures_from_saved() -> None:
    """Quickly regenerate Figures 5-8 from persisted CSV/JSON outputs."""
    _configure_plot_style()
    model = DataLakeOptimizationModel()
    with (RESULTS_DIR / "optimal_solution.json").open("r", encoding="utf-8") as fh:
        opt_data = json.load(fh)
    x_star = np.asarray(opt_data["optimal_solution"]["x_star"], dtype=float)
    r_star = np.asarray(opt_data["optimal_solution"]["r_star"], dtype=float)
    c_star = float(opt_data["optimal_solution"]["C_star_eur_month"])

    baselines = evaluate_baselines(model, opt_cost=c_star, x_star=x_star, r_star=r_star)
    baselines_df = pd.DataFrame(baselines)
    milp_safe_all = solve_discrete_parquet_milp(model, pareto_filter="none")
    milp_safe_pareto = solve_discrete_parquet_milp(model, pareto_filter="strict")

    with (RESULTS_DIR / "experiments_summary.json").open("r", encoding="utf-8") as fh:
        s1_min_exact = float(json.load(fh)["exact_s1_min_feasible_TB"])
    s1_df = pd.read_csv(RESULTS_DIR / "sensitivity_s1.csv")
    sla_global_df = pd.read_csv(RESULTS_DIR / "sensitivity_sla_global.csv")
    t2_df = pd.read_csv(RESULTS_DIR / "sensitivity_t2.csv")
    joint_df = pd.read_csv(RESULTS_DIR / "sensitivity_joint_grid.csv")

    _plot_fig5_baselines(baselines_df, c_star, FIGURES_DIR / "fig5_baselines_monthly_bill.png")
    _plot_fig6_distribution_and_refinement(
        model, x_star, r_star, milp_safe_all, milp_safe_pareto, FIGURES_DIR / "fig6_tier_distribution_discrete_refinement.png"
    )
    _plot_fig7_s1_sensitivity(s1_df, s1_min_exact, FIGURES_DIR / "fig7_sensitivity_s1_capacity.png")
    _plot_fig8_sla_and_finops_surface(
        sla_global_df, t2_df, joint_df, FIGURES_DIR / "fig8_sensitivity_sla_finops.png"
    )


def main() -> None:
    run_experiments_stage(plots_only=("--plots-only" in sys.argv), verbose=True)


if __name__ == "__main__":
    main()
