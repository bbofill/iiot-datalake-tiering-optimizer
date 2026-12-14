"""Experiments: baselines, refinament discret a còdecs reals i sensibilitat."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import config_params as cp
from src.model import DataLakeModel
from src.solvers import solve_datalake_optimization

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"


def _eval_fixed(model, x, r, label):
    """Avalua una estratègia fixa (cost, emmagatzematge, accés i violacions)."""
    z = model.pack(x, r)
    stor, acc, tot = model.cost_breakdown(z)
    cap_use = np.sum(model.D[:, None] * x / r, axis=0)
    lat_use = np.sum(x * (model.L[None, :] + (model.D[:, None] / model.B[None, :]) * (1.0 + model.beta * (r - 1.0) ** 2)), axis=1)
    cap_v = float(np.max(np.maximum(0.0, cap_use - model.S)))
    lat_v = float(np.max(np.maximum(0.0, lat_use - model.T)))
    return {"strategy": label, "storage_eur": stor, "access_eur": acc, "total_eur": tot, "feasible": (cap_v < 1e-4 and lat_v < 1e-4), "cap_viol_TB": cap_v, "sla_viol_s": lat_v}


def solve_fixed_codec_lp(model, ratio, label):
    """Optimitza només el repartiment x amb Programació Lineal per a un còdec fix."""
    r = np.full((model.N, model.M), ratio)
    c_mat = model.c_stor[None, :] * (model.D[:, None] / r) + (model.f * model.D)[:, None] * model.c_acc[None, :] * (1.0 + model.alpha * (r - 1.0) ** 2)
    A_eq = model.jac_cov()[:, : model.N * model.M]
    b_eq = np.ones(model.N)

    A_ub = []
    b_ub = []
    for j in range(model.M):
        row = np.zeros(model.N * model.M)
        for i in range(model.N):
            row[i * model.M + j] = model.D[i] / ratio
        A_ub.append(row)
        b_ub.append(model.S[j])
    for i in range(model.N):
        row = np.zeros(model.N * model.M)
        for j in range(model.M):
            row[i * model.M + j] = model.L[j] + (model.D[i] / model.B[j]) * (1.0 + model.beta * (ratio - 1.0) ** 2)
        A_ub.append(row)
        b_ub.append(model.T[i])

    res = linprog(c_mat.ravel(), A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        return {"strategy": label, "storage_eur": np.nan, "access_eur": np.nan, "total_eur": np.nan, "feasible": False, "cap_viol_TB": np.nan, "sla_viol_s": np.nan}
    return _eval_fixed(model, res.x.reshape(model.N, model.M), r, label)


def evaluate_baselines(model, x_opt, r_opt, c_opt):
    """Compara l'òptim global contra estratègies fixes (Hot, Warm, Cold, 1 còdec)."""
    N, M = model.N, model.M
    ones = np.ones((N, M))
    x_hot = np.zeros((N, M)); x_hot[:, 0] = 1.0
    x_warm = np.zeros((N, M)); x_warm[:, 1] = 1.0
    x_cold = np.zeros((N, M)); x_cold[:, 2] = 1.0
    x_stat = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=float)

    rows = [
        _eval_fixed(model, x_hot, ones, "B1: 100% Hot (NONE)"),
        _eval_fixed(model, x_hot, np.full((N, M), cp.R_MAX), "B2: 100% Hot (ZSTD_19)"),
        _eval_fixed(model, x_warm, ones, "B3: 100% Warm (NONE)"),
        _eval_fixed(model, x_cold, ones, "B4: 100% Cold (NONE)"),
        _eval_fixed(model, x_cold, np.full((N, M), cp.R_MAX), "B5: 100% Cold (ZSTD_19)"),
        _eval_fixed(model, x_stat, ones, "B6: Tiering estàtic (NONE)"),
        solve_fixed_codec_lp(model, 2.3809128885612485, "B7a: LP Còdec únic SNAPPY"),
        solve_fixed_codec_lp(model, 2.7075956711460134, "B7b: LP Còdec únic LZ4"),
        _eval_fixed(model, x_opt, r_opt, "OPT-Cont: Òptim global"),
    ]
    df = pd.DataFrame(rows)
    df["saving_vs_opt_pct"] = (c_opt - df["total_eur"]) / df["total_eur"] * 100.0
    df.to_csv(RESULTS_DIR / "baselines_comparison.csv", index=False)
    return df


def solve_discrete_milp(model):
    """Tria un còdec real (de la frontera de Pareto) per a cada parell sense violar SLAs."""
    df_b = pd.read_csv(RESULTS_DIR / "parquet_benchmark.csv")
    pareto = df_b[df_b["is_pareto_read"]].sort_values("compression_ratio").reset_index(drop=True)
    K = len(pareto)
    N, M = model.N, model.M
    n_vars = N * M * K

    # Variables x_{i,j,k} (fracció de partició i a capa j amb còdec k) i y_{i,j,k} (binària)
    c_x = np.zeros(n_vars)
    ratios = pareto["compression_ratio"].to_numpy()
    for i in range(N):
        for j in range(M):
            for k in range(K):
                idx = (i * M + j) * K + k
                r = ratios[k]
                c_x[idx] = model.c_stor[j] * (model.D[i] / r) + model.f[i] * model.c_acc[j] * model.D[i] * (1.0 + model.alpha * (r - 1.0) ** 2)

    c_full = np.concatenate([c_x, np.zeros(n_vars)])
    integrality = np.concatenate([np.zeros(n_vars), np.ones(n_vars)])
    bounds = Bounds(np.zeros(2 * n_vars), np.ones(2 * n_vars))

    A_rows, lb_rows, ub_rows = [], [], []
    # 1. Cobertura: sum_{j,k} x_{i,j,k} = 1
    for i in range(N):
        row = np.zeros(2 * n_vars)
        row[i * M * K : (i + 1) * M * K] = 1.0
        A_rows.append(row); lb_rows.append(1.0); ub_rows.append(1.0)
    # 2. Un sol còdec per parell (i,j): sum_k y_{i,j,k} = 1 i x_{i,j,k} <= y_{i,j,k}
    for i in range(N):
        for j in range(M):
            row = np.zeros(2 * n_vars)
            base = (i * M + j) * K
            row[n_vars + base : n_vars + base + K] = 1.0
            A_rows.append(row); lb_rows.append(1.0); ub_rows.append(1.0)
            for k in range(K):
                r_link = np.zeros(2 * n_vars)
                r_link[base + k] = 1.0
                r_link[n_vars + base + k] = -1.0
                A_rows.append(r_link); lb_rows.append(-np.inf); ub_rows.append(0.0)
    # 3. Capacitat S_j
    for j in range(M):
        row = np.zeros(2 * n_vars)
        for i in range(N):
            for k in range(K):
                row[(i * M + j) * K + k] = model.D[i] / ratios[k]
        A_rows.append(row); lb_rows.append(-np.inf); ub_rows.append(model.S[j])
    # 4. Temps SLA T_i
    for i in range(N):
        row = np.zeros(2 * n_vars)
        for j in range(M):
            for k in range(K):
                row[(i * M + j) * K + k] = model.L[j] + (model.D[i] / model.B[j]) * (1.0 + model.beta * (ratios[k] - 1.0) ** 2)
        A_rows.append(row); lb_rows.append(-np.inf); ub_rows.append(model.T[i])

    res = milp(c=c_full, integrality=integrality, bounds=bounds, constraints=LinearConstraint(np.array(A_rows), lb_rows, ub_rows))
    x_sol = res.x[:n_vars].reshape(N, M, K)
    y_sol = res.x[n_vars:].reshape(N, M, K)

    alloc = []
    for i in range(N):
        for j in range(M):
            frac = float(np.sum(x_sol[i, j]))
            if frac > 1e-4:
                k_sel = int(np.argmax(y_sol[i, j]))
                alloc.append({"partition": cp.PARTITION_IDS[i], "tier": cp.TIER_IDS[j], "x_ij": frac, "codec": str(pareto.loc[k_sel, "label"]), "ratio": float(ratios[k_sel])})

    out = {"model_cost_eur_month": float(res.fun), "allocations": alloc}
    (RESULTS_DIR / "discrete_refinement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_sensitivity_sweeps(model):
    """Executa els escombrats 1D sobre la capacitat Hot (S_1) i els límits SLA (T_2, tau)."""
    # 1. Sensibilitat sobre S_1 (capacitat Hot)
    s1_vals = [0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 2.00, 2.50, 3.00]
    s1_rows = []
    for s1 in s1_vals:
        p = cp.get_params(); p["S"][0] = s1
        m = DataLakeModel(p)
        try:
            opt = solve_datalake_optimization(m, n_starts=5, seed=42)
            b = opt["best"]
            s1_rows.append({"S1_TB": s1, "feasible": True, "cost_eur": b["cost"], "lambda_1": float(b["multipliers"]["lambda"][0])})
        except Exception:
            s1_rows.append({"S1_TB": s1, "feasible": False, "cost_eur": np.nan, "lambda_1": np.nan})
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(RESULTS_DIR / "sensitivity_s1.csv", index=False)

    # 2. Sensibilitat sobre T_2 (SLA P2) i factor global tau
    t2_vals = [20.5, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0]
    t2_rows = []
    for t2 in t2_vals:
        p = cp.get_params(); p["T"][1] = t2
        m = DataLakeModel(p)
        opt = solve_datalake_optimization(m, n_starts=5, seed=42)
        b = opt["best"]
        t2_rows.append({"T2_s": t2, "cost_eur": b["cost"], "mu_2": float(b["multipliers"]["mu"][1])})
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(RESULTS_DIR / "sensitivity_t2.csv", index=False)

    tau_vals = [0.70, 0.80, 0.90, 1.00, 1.10, 1.30, 1.60]
    tau_rows = []
    for tau in tau_vals:
        p = cp.get_params(); p["T"] = p["T"] * tau
        m = DataLakeModel(p)
        opt = solve_datalake_optimization(m, n_starts=5, seed=42)
        tau_rows.append({"tau": tau, "cost_eur": opt["best"]["cost"]})
    df_tau = pd.DataFrame(tau_rows)
    df_tau.to_csv(RESULTS_DIR / "sensitivity_sla_global.csv", index=False)

    return df_s1, df_t2, df_tau


def plot_experiments_figures(df_base, x_opt, r_opt, milp_res, df_s1, df_t2, df_tau):
    """Genera les figures 5 a 8 de forma clara i directa."""
    # Figura 5: Comparativa amb baselines
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=200)
    sub = df_base[df_base["total_eur"] < 1500].sort_values("total_eur")
    cols = ["#16a34a" if f else "#ef4444" for f in sub["feasible"]]
    ax.barh(sub["strategy"], sub["total_eur"], color=cols)
    ax.set_xlabel("Factura mensual (€/mes)")
    ax.set_title("Òptim vs. Escenaris Base (verd = factible, vermell = incompleix)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_baselines_monthly_bill.png")
    plt.close(fig)

    # Figura 6: Volum brut vs físic comprimit per capa
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    raw_t = np.sum(cp.D[:, None] * x_opt, axis=0)
    comp_t = np.sum(cp.D[:, None] * x_opt / r_opt, axis=0)
    idx = np.arange(3)
    ax.bar(idx - 0.18, raw_t, 0.35, label="Volum brut (TB)", color="#94a3b8")
    ax.bar(idx + 0.18, comp_t, 0.35, label="Volum físic comprimit (TB)", color="#2563eb")
    ax.set_xticks(idx)
    ax.set_xticklabels(cp.TIER_NAMES)
    ax.set_ylabel("Volum (TB/mes)")
    ax.set_title(f"Compressió per capa (MILP discret real = {milp_res['model_cost_eur_month']:.2f} €/mes)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_tier_distribution_discrete_refinement.png")
    plt.close(fig)

    # Figura 7: Sensibilitat de S_1 (Hot)
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    ok = df_s1[df_s1["feasible"]]
    ax.plot(ok["S1_TB"], ok["cost_eur"], "o-", color="#2563eb", lw=2, label="Cost òptim (€/mes)")
    ax.axvline(1.20, color="#dc2626", ls="--", label="Disseny base (1.20 TB)")
    ax.set_xlabel("Capacitat física capa Hot S₁ (TB)")
    ax.set_ylabel("Cost mensual (€/mes)")
    ax.set_title("Sensibilitat respecte a la capacitat de Hot (S₁)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_sensitivity_s1_capacity.png")
    plt.close(fig)

    # Figura 8: Sensibilitat dels SLAs (T_2 i factor global tau)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    ax1.plot(df_t2["T2_s"], df_t2["cost_eur"], "o-", color="#0ea5e9", lw=2)
    ax1.axvline(35.0, color="#dc2626", ls="--", label="SLA base P2 (35 s)")
    ax1.set_title("Sensibilitat a l'SLA de P2 (T₂)")
    ax1.set_xlabel("Límit T₂ (s)"); ax1.set_ylabel("Cost (€/mes)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(df_tau["tau"] * 100, df_tau["cost_eur"], "s-", color="#16a34a", lw=2)
    ax2.axvline(100.0, color="#dc2626", ls="--", label="SLA base (100%)")
    ax2.set_title("Sensibilitat global dels SLAs (τ)")
    ax2.set_xlabel("Factor SLA (%)"); ax2.set_ylabel("Cost (€/mes)")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_sensitivity_sla_finops.png")
    plt.close(fig)


def run_experiments_stage(plots_only=False, verbose=True):
    """Executa tots els experiments (Persona 3)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    opt = solve_datalake_optimization(n_starts=5, seed=42)
    model = opt["model"]
    best = opt["best"]

    df_base = evaluate_baselines(model, best["x"], best["r"], best["cost"])
    milp_res = solve_discrete_milp(model)
    df_s1, df_t2, df_tau = run_sensitivity_sweeps(model)
    plot_experiments_figures(df_base, best["x"], best["r"], milp_res, df_s1, df_t2, df_tau)

    if verbose:
        print(f"Experiments complets: MILP={milp_res['model_cost_eur_month']:.2f} EUR/mes")
    return {"milp_cost": milp_res["model_cost_eur_month"]}
