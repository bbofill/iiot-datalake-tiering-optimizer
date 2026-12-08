"""Persona 3: Baseline scenarios, SLA-aware discrete Parquet refinement, and sensitivity sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import config_params as cp
from src.model import DataLakeOptimizationModel
from src.solvers import solve_datalake_optimization

REPO_ROOT = Path(__file__).resolve().parent.parent


def solve_fixed_compression_lp(
    model: DataLakeOptimizationModel,
    r_fixed: float | np.ndarray,
) -> dict[str, Any]:
    """Solve the exact Linear Program over x when compression r is fixed."""
    if np.ndim(r_fixed) == 0:
        r_mat = np.full((model.N, model.M), float(r_fixed), dtype=float)
    else:
        r_mat = np.asarray(r_fixed, dtype=float).reshape(model.N, model.M)

    c_mat = (
        model.c_stor[None, :] * (model.D[:, None] / r_mat)
        + (model.f * model.D)[:, None]
        * model.c_acc[None, :]
        * (1.0 + model.alpha * (r_mat - 1.0) ** 2)
    )

    n_x = model.N * model.M
    a_eq = np.zeros((model.N, n_x), dtype=float)
    for i in range(model.N):
        a_eq[i, i * model.M : (i + 1) * model.M] = 1.0
    b_eq = np.ones(model.N, dtype=float)

    a_ub_rows: list[np.ndarray] = []
    b_ub_vals: list[float] = []

    for j in range(model.M):
        row = np.zeros(n_x, dtype=float)
        for i in range(model.N):
            row[i * model.M + j] = model.D[i] / r_mat[i, j]
        a_ub_rows.append(row)
        b_ub_vals.append(float(model.S[j]))

    lat_mat = model.L[None, :] + (model.D[:, None] / model.B[None, :]) * (
        1.0 + model.beta * (r_mat - 1.0) ** 2
    )
    for i in range(model.N):
        row = np.zeros(n_x, dtype=float)
        row[i * model.M : (i + 1) * model.M] = lat_mat[i]
        a_ub_rows.append(row)
        b_ub_vals.append(float(model.T[i]))

    res = linprog(
        c_mat.ravel(),
        A_ub=np.asarray(a_ub_rows, dtype=float),
        b_ub=np.asarray(b_ub_vals, dtype=float),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        return {
            "feasible": False,
            "message": str(res.message),
            "x": None,
            "r": r_mat,
            "evaluation": None,
        }

    x_opt = np.clip(res.x.reshape(model.N, model.M), 0.0, 1.0)
    ev = model.evaluate_solution(x_opt, r_mat)
    return {
        "feasible": True,
        "message": str(res.message),
        "x": x_opt,
        "r": r_mat,
        "evaluation": ev,
    }


def solve_discrete_parquet_milp(
    model: DataLakeOptimizationModel,
    pareto_filter: str = "none",
    benchmark_csv: Path | None = None,
) -> dict[str, Any]:
    """Solve an exact MILP selecting 1 real Apache Parquet codec per (i, j) while respecting SLAs.

    Addresses the naive nearest-codec projection SLA violation identified by Persona 2
    (+5.35 s violation on P2 when rounding r_{2,1}^*=3.85 up to ZSTD_2 r=4.32).

    Parameters
    ----------
    model : DataLakeOptimizationModel
        Calibrated optimization model instance.
    pareto_filter : {"none", "union", "strict"}
        - "none": all 22 benchmarked Parquet configurations.
        - "union": codecs on either CPU or Read Pareto frontier (11 configs).
        - "strict": codecs simultaneously Pareto-optimal in CPU and Read latency (5 configs).
    benchmark_csv : Path | None
        Optional path to ``results/parquet_benchmark.csv`` for empirical cost cross-evaluation.
    """
    csv_path = benchmark_csv or (REPO_ROOT / "results" / "parquet_benchmark.csv")
    bench_df = pd.read_csv(csv_path)

    if pareto_filter == "union":
        mask = (bench_df["is_pareto_cpu"] | bench_df["is_pareto_read"]).to_numpy()
    elif pareto_filter == "strict":
        mask = (bench_df["is_pareto_cpu"] & bench_df["is_pareto_read"]).to_numpy()
    elif pareto_filter == "none":
        mask = np.ones(len(bench_df), dtype=bool)
    else:
        raise ValueError(f"Unknown pareto_filter={pareto_filter!r}")

    sub = bench_df.loc[mask].reset_index(drop=True)
    ratios = sub["compression_ratio"].to_numpy(dtype=float)
    labels = sub["label"].astype(str).tolist()
    rel_cpu = sub["rel_cpu_cost"].to_numpy(dtype=float)
    rel_read = sub["rel_read_time"].to_numpy(dtype=float)
    n_k = len(sub)

    c_mod = np.zeros((model.N, model.M, n_k), dtype=float)
    c_emp = np.zeros((model.N, model.M, n_k), dtype=float)
    cap_ijk = np.zeros((model.N, model.M, n_k), dtype=float)
    lat_mod = np.zeros((model.N, model.M, n_k), dtype=float)
    lat_emp = np.zeros((model.N, model.M, n_k), dtype=float)

    for i in range(model.N):
        for j in range(model.M):
            for k in range(n_k):
                rk = ratios[k]
                stor_term = model.c_stor[j] * model.D[i] / rk
                c_mod[i, j, k] = stor_term + model.f[i] * model.c_acc[j] * model.D[i] * (
                    1.0 + model.alpha * (rk - 1.0) ** 2
                )
                c_emp[i, j, k] = stor_term + model.f[i] * model.c_acc[j] * model.D[i] * rel_cpu[k]
                cap_ijk[i, j, k] = model.D[i] / rk
                lat_mod[i, j, k] = model.L[j] + (model.D[i] / model.B[j]) * (
                    1.0 + model.beta * (rk - 1.0) ** 2
                )
                lat_emp[i, j, k] = model.L[j] + (model.D[i] / model.B[j]) * rel_read[k]

    n_w = model.N * model.M * n_k
    obj = np.concatenate([c_mod.ravel(), np.zeros(n_w, dtype=float)])
    integrality = np.concatenate([np.zeros(n_w, dtype=float), np.ones(n_w, dtype=float)])

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1. Partition coverage: sum_{j,k} w_{i,j,k} = 1
    for i in range(model.N):
        row = np.zeros(2 * n_w, dtype=float)
        for j in range(model.M):
            start = (i * model.M + j) * n_k
            row[start : start + n_k] = 1.0
        rows.append(row)
        lbs.append(1.0)
        ubs.append(1.0)

    # 2. Tier capacity: sum_{i,k} (D_i / r_k) w_{i,j,k} <= S_j
    for j in range(model.M):
        row = np.zeros(2 * n_w, dtype=float)
        for i in range(model.N):
            start = (i * model.M + j) * n_k
            row[start : start + n_k] = cap_ijk[i, j]
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(model.S[j]))

    # 3. Partition SLA latency: sum_{j,k} lat_{i,j,k} w_{i,j,k} <= T_i
    for i in range(model.N):
        row = np.zeros(2 * n_w, dtype=float)
        for j in range(model.M):
            start = (i * model.M + j) * n_k
            row[start : start + n_k] = lat_mod[i, j]
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(model.T[i]))

    # 4. Single codec selection per (i, j): sum_k y_{i,j,k} = 1
    for i in range(model.N):
        for j in range(model.M):
            row = np.zeros(2 * n_w, dtype=float)
            start = n_w + (i * model.M + j) * n_k
            row[start : start + n_k] = 1.0
            rows.append(row)
            lbs.append(1.0)
            ubs.append(1.0)

    # 5. Coupling w_{i,j,k} <= y_{i,j,k}
    for idx in range(n_w):
        row = np.zeros(2 * n_w, dtype=float)
        row[idx] = 1.0
        row[n_w + idx] = -1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(0.0)

    res = milp(
        c=obj,
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(np.asarray(rows, dtype=float), lbs, ubs),
    )
    if not res.success:
        return {"feasible": False, "message": str(res.message)}

    w_sol = np.clip(res.x[:n_w].reshape(model.N, model.M, n_k), 0.0, 1.0)
    y_sol = res.x[n_w:].reshape(model.N, model.M, n_k)

    x_disc = np.sum(w_sol, axis=2)
    r_disc = np.ones((model.N, model.M), dtype=float)
    codec_grid: list[list[str]] = [["-" for _ in range(model.M)] for _ in range(model.N)]
    allocations: list[dict[str, Any]] = []

    for i in range(model.N):
        for j in range(model.M):
            k_sel = int(np.argmax(y_sol[i, j]))
            r_disc[i, j] = float(ratios[k_sel])
            if x_disc[i, j] > 1e-6:
                codec_grid[i][j] = labels[k_sel]
                allocations.append(
                    {
                        "partition_id": model.partition_ids[i],
                        "tier_id": model.tier_ids[j],
                        "x_ij": float(x_disc[i, j]),
                        "raw_TB": float(model.D[i] * x_disc[i, j]),
                        "compressed_TB": float(model.D[i] * x_disc[i, j] / ratios[k_sel]),
                        "codec": labels[k_sel],
                        "ratio": float(ratios[k_sel]),
                    }
                )

    ev = model.evaluate_solution(x_disc, r_disc)
    emp_total_cost = float(np.sum(w_sol * c_emp))
    emp_part_lat = np.sum(w_sol * lat_emp, axis=(1, 2))
    emp_max_sla_viol = float(np.max(np.maximum(0.0, emp_part_lat - model.T)))

    return {
        "feasible": True,
        "pareto_filter": pareto_filter,
        "n_codecs_candidate": n_k,
        "x": x_disc,
        "r": r_disc,
        "codec_grid": codec_grid,
        "active_allocations": allocations,
        "model_cost_eur_month": float(ev["total_cost_eur_month"]),
        "storage_cost_eur_month": float(ev["storage_cost_eur_month"]),
        "access_cost_eur_month": float(ev["access_cost_eur_month"]),
        "empirical_pyarrow_cost_eur_month": emp_total_cost,
        "max_capacity_violation_TB": float(ev["max_capacity_violation_TB"]),
        "max_sla_violation_s": float(ev["max_sla_violation_s"]),
        "empirical_max_sla_violation_s": emp_max_sla_viol,
        "evaluation": ev,
    }


def evaluate_baselines(
    model: DataLakeOptimizationModel,
    opt_cost: float,
    x_star: np.ndarray,
    r_star: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate unoptimized baseline strategies, uniform-codec LPs, and discrete projections."""
    scenarios: list[dict[str, Any]] = []

    def _record(
        scenario_id: str,
        name: str,
        category: str,
        description: str,
        x_mat: np.ndarray,
        r_mat: np.ndarray,
    ) -> None:
        ev = model.evaluate_solution(x_mat, r_mat)
        cap_viols = np.maximum(0.0, np.asarray(ev["tier_compressed_volume_TB"]) - model.S)
        sla_viols = np.maximum(0.0, np.asarray(ev["partition_latency_s"]) - model.T)
        n_cap_viol = int(np.sum(cap_viols > 1e-4))
        n_sla_viol = int(np.sum(sla_viols > 1e-3))
        is_feas = bool(n_cap_viol == 0 and n_sla_viol == 0)

        total = float(ev["total_cost_eur_month"])
        savings_eur = total - opt_cost
        savings_pct = 100.0 * savings_eur / total if total > 1e-12 else 0.0

        violated_items: list[str] = []
        for j in range(model.M):
            if cap_viols[j] > 1e-4:
                violated_items.append(f"Cap.{model.tier_ids[j]}(+{cap_viols[j]:.2f}TB)")
        for i in range(model.N):
            if sla_viols[i] > 1e-3:
                violated_items.append(f"SLA.{model.partition_ids[i]}(+{sla_viols[i]:.1f}s)")

        scenarios.append(
            {
                "scenario_id": scenario_id,
                "name": name,
                "category": category,
                "description": description,
                "total_cost_eur_month": total,
                "storage_cost_eur_month": float(ev["storage_cost_eur_month"]),
                "access_cost_eur_month": float(ev["access_cost_eur_month"]),
                "savings_vs_this_eur_month": float(savings_eur),
                "savings_vs_this_pct": float(savings_pct),
                "cost_ratio_vs_opt": float(total / opt_cost),
                "feasible": is_feas,
                "max_capacity_violation_TB": float(ev["max_capacity_violation_TB"]),
                "max_sla_violation_s": float(ev["max_sla_violation_s"]),
                "n_sla_partitions_met": int(model.N - n_sla_viol),
                "n_tiers_capacity_met": int(model.M - n_cap_viol),
                "violations_summary": "Cumple todo (Factible)" if is_feas else ", ".join(violated_items),
                "tier_raw_TB": ev["tier_raw_volume_TB"],
                "tier_compressed_TB": ev["tier_compressed_volume_TB"],
                "partition_latency_s": ev["partition_latency_s"],
            }
        )

    # B1: 100% Hot, No compression (NONE, r=1)
    x_hot = np.zeros((model.N, model.M), dtype=float)
    x_hot[:, 0] = 1.0
    _record(
        "B1_HOT_NONE",
        "100% Hot · Sin compresión (NONE)",
        "Baseline ingenuo",
        "Todo el Data Lake (10 TB) en NVMe/S3 Standard sin comprimir (r=1.0).",
        x_hot,
        np.ones((model.N, model.M), dtype=float),
    )

    # B2: 100% Hot, Maximum compression (ZSTD_19, r=r_max)
    _record(
        "B2_HOT_ZSTD19",
        "100% Hot · Compresión máx. (ZSTD_19)",
        "Baseline ingenuo",
        "Todo el Data Lake en capa Hot aplicando ZSTD nivel 19 (r=5.5648).",
        x_hot,
        np.full((model.N, model.M), model.r_max, dtype=float),
    )

    # B3: 100% Warm, No compression (NONE, r=1)
    x_warm = np.zeros((model.N, model.M), dtype=float)
    x_warm[:, 1] = 1.0
    _record(
        "B3_WARM_NONE",
        "100% Warm · Sin compresión (NONE)",
        "Baseline ingenuo",
        "Todo el Data Lake en S3 Infrequent Access sin comprimir (r=1.0).",
        x_warm,
        np.ones((model.N, model.M), dtype=float),
    )

    # B4: 100% Cold, No compression (NONE, r=1)
    x_cold = np.zeros((model.N, model.M), dtype=float)
    x_cold[:, 2] = 1.0
    _record(
        "B4_COLD_NONE",
        "100% Cold · Sin compresión (NONE)",
        "Baseline ingenuo",
        "Todo el Data Lake archivado en Glacier sin comprimir (r=1.0).",
        x_cold,
        np.ones((model.N, model.M), dtype=float),
    )

    # B5: 100% Cold, Maximum compression (ZSTD_19, r=r_max)
    _record(
        "B5_COLD_ZSTD19",
        "100% Cold · Compresión máx. (ZSTD_19)",
        "Baseline ingenuo",
        "Todo el Data Lake en Glacier con compresión máxima ZSTD_19 (r=5.5648).",
        x_cold,
        np.full((model.N, model.M), model.r_max, dtype=float),
    )

    # B6: Rule-based Greedy Tiering by age without compression (respecting S_j)
    # Fill Hot (1.2 TB) with P1 (0.5) + 0.7 TB of P2; Warm (2.5 TB) with 0.3 TB of P2 + P3 (1.5) + 0.7 TB of P4; Cold with 2.3 TB of P4 + P5 (4.0)
    x_greedy_nocomp = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.7, 0.3, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.7 / 3.0, 2.3 / 3.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    _record(
        "B6_TIERING_NONE",
        "Tiering por antigüedad · Sin compresión",
        "Heurística estática",
        " llenado secuencial Hot->Warm->Cold por antigüedad respetando S_j con r=1.0.",
        x_greedy_nocomp,
        np.ones((model.N, model.M), dtype=float),
    )

    # B7: Best feasible uniform-codec policies (SNAPPY and LZ4 via exact LP)
    for codec_lbl in ("SNAPPY", "LZ4"):
        c_info = next(item for item in cp.CODEC_LOOKUP if item["label"] == codec_lbl)
        lp_res = solve_fixed_compression_lp(model, float(c_info["ratio"]))
        if lp_res["feasible"]:
            _record(
                f"B7_UNIFORM_{codec_lbl}",
                f"Tiering LP · Códec único ({codec_lbl})",
                "Baseline factible (1 códec)",
                f"Reparto óptimo por capas fijando un único códec corporativo {codec_lbl} (r={c_info['ratio']:.2f}).",
                lp_res["x"],
                lp_res["r"],
            )

    # P2 Naive nearest-codec discrete projection
    r_naive = np.asarray(
        model.evaluate_solution(x_star, r_star)["discrete_projection"]["r_discrete"],
        dtype=float,
    )
    _record(
        "OPT_DISC_NAIVE",
        "Proyección discreta ingenua (Persona 2)",
        "Refinamiento Parquet",
        "Redondeo al códec más cercano sin reajustar fronteras SLA (viola SLA P2 en +5.35 s).",
        x_star,
        r_naive,
    )

    # P3 Refinement A: SLA-safe MILP discrete projection across all 22 codecs
    milp_all = solve_discrete_parquet_milp(model, pareto_filter="none")
    if milp_all["feasible"]:
        _record(
            "OPT_DISC_SAFE_ALL",
            "Óptimo Discreto SLA-Safe (MILP Parquet)",
            "Refinamiento Parquet",
            "Selección discreta exacta de códecs Parquet y reajuste LP de x garantizando 100% SLA.",
            milp_all["x"],
            milp_all["r"],
        )

    # P3 Refinement B: SLA-safe MILP restricted to strictly Pareto-efficient codecs
    milp_pareto = solve_discrete_parquet_milp(model, pareto_filter="strict")
    if milp_pareto["feasible"]:
        _record(
            "OPT_DISC_PARETO",
            "Óptimo Discreto Pareto-Estricto (5 códecs)",
            "Refinamiento Parquet",
            "Selección discreta restringida a la frontera Pareto estricta (NONE, LZ4, ZSTD_11/18/19).",
            milp_pareto["x"],
            milp_pareto["r"],
        )

    # Continuous Global Optimum C*
    _record(
        "OPT_CONT_GLOBAL",
        "Óptimo Global Continuo (Modelo Biconvexo)",
        "Óptimo de referencia",
        "Solución óptima global certificada por dualidad Lagrangiana (C* = 183.41 €/mes).",
        x_star,
        r_star,
    )

    return scenarios


def find_exact_s1_feasibility_threshold(
    lo: float = 0.36,
    hi: float = 0.39,
    tol: float = 5e-4,
) -> float:
    """Locate the exact physical Hot capacity threshold S_{1,min} via bisection."""
    left, right = float(lo), float(hi)
    while right - left > tol:
        mid = 0.5 * (left + right)
        params = cp.get_params()
        params["S"][0] = mid
        res = solve_datalake_optimization(
            params=params,
            n_starts=6,
            seed=42,
            method="trust-constr",
            verify_kkt=False,
        )
        ok = bool(res["feasible"] and res["best"] is not None and res["best"]["max_primal_viol"] < 1e-5)
        if ok:
            right = mid
        else:
            left = mid
    return right


def run_s1_capacity_sweep(
    s1_values: np.ndarray | list[float] | None = None,
    n_starts: int = 6,
) -> pd.DataFrame:
    """Sweep Hot tier capacity S_1 (TB) and track C*, allocations, and KKT shadow prices."""
    if s1_values is None:
        s1_grid = np.array(
            [
                0.30,
                0.35,
                0.38,
                0.40,
                0.45,
                0.50,
                0.55,
                0.60,
                0.70,
                0.80,
                0.90,
                1.00,
                1.10,
                1.20,
                1.30,
                1.40,
                1.50,
                1.65,
                1.80,
                2.00,
                2.25,
                2.50,
                2.75,
                3.00,
                3.50,
            ],
            dtype=float,
        )
    else:
        s1_grid = np.asarray(s1_values, dtype=float)

    rows: list[dict[str, Any]] = []
    for s1 in s1_grid:
        params = cp.get_params()
        params["S"][0] = float(s1)
        res = solve_datalake_optimization(params=params, n_starts=n_starts, seed=42, method="both")

        is_feas = bool(
            res["feasible"]
            and res["best"] is not None
            and res["best"]["max_primal_viol"] < 1e-5
        )
        if not is_feas:
            rows.append(
                {
                    "S_1_TB": float(s1),
                    "feasible": False,
                    "total_cost_eur_month": np.nan,
                    "storage_cost_eur_month": np.nan,
                    "access_cost_eur_month": np.nan,
                    "lambda_1_hot": np.nan,
                    "lambda_2_warm": np.nan,
                    "lambda_3_cold": np.nan,
                    "mu_1": np.nan,
                    "mu_2": np.nan,
                    "mu_3": np.nan,
                    "mu_4": np.nan,
                    "mu_5": np.nan,
                    "raw_hot_TB": np.nan,
                    "raw_warm_TB": np.nan,
                    "raw_cold_TB": np.nan,
                    "comp_hot_TB": np.nan,
                    "comp_warm_TB": np.nan,
                    "comp_cold_TB": np.nan,
                    "hot_util_pct": np.nan,
                    "warm_util_pct": np.nan,
                    "kkt_satisfied": False,
                }
            )
            continue

        ev = res["evaluation"]
        mults = res["kkt"]["multipliers"]
        lam = mults["lambda"]
        mu = mults["mu"]
        rows.append(
            {
                "S_1_TB": float(s1),
                "feasible": True,
                "total_cost_eur_month": float(ev["total_cost_eur_month"]),
                "storage_cost_eur_month": float(ev["storage_cost_eur_month"]),
                "access_cost_eur_month": float(ev["access_cost_eur_month"]),
                "lambda_1_hot": float(lam[0]),
                "lambda_2_warm": float(lam[1]),
                "lambda_3_cold": float(lam[2]),
                "mu_1": float(mu[0]),
                "mu_2": float(mu[1]),
                "mu_3": float(mu[2]),
                "mu_4": float(mu[3]),
                "mu_5": float(mu[4]),
                "raw_hot_TB": float(ev["tier_raw_volume_TB"][0]),
                "raw_warm_TB": float(ev["tier_raw_volume_TB"][1]),
                "raw_cold_TB": float(ev["tier_raw_volume_TB"][2]),
                "comp_hot_TB": float(ev["tier_compressed_volume_TB"][0]),
                "comp_warm_TB": float(ev["tier_compressed_volume_TB"][1]),
                "comp_cold_TB": float(ev["tier_compressed_volume_TB"][2]),
                "hot_util_pct": float(ev["tier_utilization_pct"][0]),
                "warm_util_pct": float(ev["tier_utilization_pct"][1]),
                "kkt_satisfied": bool(res["kkt"]["kkt_satisfied"]),
            }
        )

    return pd.DataFrame(rows)


def run_sla_global_sweep(
    tau_values: np.ndarray | list[float] | None = None,
    n_starts: int = 6,
) -> pd.DataFrame:
    """Sweep global SLA multiplier tau where T_i(tau) = tau * T_{i,base}."""
    if tau_values is None:
        tau_grid = np.array(
            [
                0.60,
                0.65,
                0.68,
                0.70,
                0.72,
                0.75,
                0.80,
                0.85,
                0.90,
                0.95,
                1.00,
                1.05,
                1.10,
                1.20,
                1.35,
                1.50,
                1.75,
                2.00,
            ],
            dtype=float,
        )
    else:
        tau_grid = np.asarray(tau_values, dtype=float)

    rows: list[dict[str, Any]] = []
    for tau in tau_grid:
        params = cp.get_params()
        params["T"] = cp.T * float(tau)
        res = solve_datalake_optimization(params=params, n_starts=n_starts, seed=42, method="both")

        is_feas = bool(
            res["feasible"]
            and res["best"] is not None
            and res["best"]["max_primal_viol"] < 1e-5
        )
        if not is_feas:
            rows.append(
                {
                    "tau_sla_factor": float(tau),
                    "T1_s": float(cp.T[0] * tau),
                    "T2_s": float(cp.T[1] * tau),
                    "feasible": False,
                    "total_cost_eur_month": np.nan,
                    "storage_cost_eur_month": np.nan,
                    "access_cost_eur_month": np.nan,
                    "lambda_1_hot": np.nan,
                    "mu_1": np.nan,
                    "mu_2": np.nan,
                    "mu_3": np.nan,
                    "mu_4": np.nan,
                    "mu_5": np.nan,
                    "sum_mu_T_eur_month": np.nan,
                    "raw_hot_TB": np.nan,
                    "raw_warm_TB": np.nan,
                    "raw_cold_TB": np.nan,
                }
            )
            continue

        ev = res["evaluation"]
        mults = res["kkt"]["multipliers"]
        lam = mults["lambda"]
        mu = np.asarray(mults["mu"], dtype=float)
        t_vec = cp.T * float(tau)
        # By chain rule: -dC*/dtau = sum_i mu_i^* * T_{i,base}
        d_cost_d_tau = float(np.sum(mu * cp.T))

        rows.append(
            {
                "tau_sla_factor": float(tau),
                "T1_s": float(t_vec[0]),
                "T2_s": float(t_vec[1]),
                "feasible": True,
                "total_cost_eur_month": float(ev["total_cost_eur_month"]),
                "storage_cost_eur_month": float(ev["storage_cost_eur_month"]),
                "access_cost_eur_month": float(ev["access_cost_eur_month"]),
                "lambda_1_hot": float(lam[0]),
                "mu_1": float(mu[0]),
                "mu_2": float(mu[1]),
                "mu_3": float(mu[2]),
                "mu_4": float(mu[3]),
                "mu_5": float(mu[4]),
                "dC_dtau_sensitivity": d_cost_d_tau,
                "raw_hot_TB": float(ev["tier_raw_volume_TB"][0]),
                "raw_warm_TB": float(ev["tier_raw_volume_TB"][1]),
                "raw_cold_TB": float(ev["tier_raw_volume_TB"][2]),
            }
        )

    return pd.DataFrame(rows)


def run_t2_sla_sweep(
    t2_values: np.ndarray | list[float] | None = None,
    n_starts: int = 6,
) -> pd.DataFrame:
    """Sweep active bottleneck SLA T_2 (Partition P2, base=35.0 s, T_min_hot=20.05 s)."""
    if t2_values is None:
        t2_grid = np.array(
            [
                19.5,
                20.0,
                20.1,
                20.25,
                20.5,
                21.0,
                22.0,
                23.5,
                25.0,
                27.5,
                30.0,
                32.5,
                35.0,
                36.5,
                38.0,
                40.0,
                45.0,
                50.0,
            ],
            dtype=float,
        )
    else:
        t2_grid = np.asarray(t2_values, dtype=float)

    rows: list[dict[str, Any]] = []
    for t2 in t2_grid:
        params = cp.get_params()
        params["T"][1] = float(t2)
        res = solve_datalake_optimization(params=params, n_starts=n_starts, seed=42, method="both")

        is_feas = bool(
            res["feasible"]
            and res["best"] is not None
            and res["best"]["max_primal_viol"] < 1e-5
        )
        if not is_feas:
            rows.append(
                {
                    "T_2_s": float(t2),
                    "feasible": False,
                    "total_cost_eur_month": np.nan,
                    "lambda_1_hot": np.nan,
                    "mu_2": np.nan,
                    "r_21_hot": np.nan,
                    "x_21_hot": np.nan,
                    "x_41_hot": np.nan,
                }
            )
            continue

        ev = res["evaluation"]
        mults = res["kkt"]["multipliers"]
        rows.append(
            {
                "T_2_s": float(t2),
                "feasible": True,
                "total_cost_eur_month": float(ev["total_cost_eur_month"]),
                "lambda_1_hot": float(mults["lambda"][0]),
                "mu_2": float(mults["mu"][1]),
                "r_21_hot": float(res["r_opt"][1, 0]),
                "x_21_hot": float(res["x_opt"][1, 0]),
                "x_41_hot": float(res["x_opt"][3, 0]),
            }
        )

    return pd.DataFrame(rows)


def run_joint_s1_tau_grid(
    s1_grid: np.ndarray | list[float] | None = None,
    tau_grid: np.ndarray | list[float] | None = None,
    n_starts: int = 4,
) -> pd.DataFrame:
    """Evaluate a 2D FinOps trade-off surface over (S_1, tau_SLA)."""
    s1_vals = (
        np.array([0.45, 0.60, 0.80, 1.00, 1.20, 1.50, 2.00, 2.50, 3.00], dtype=float)
        if s1_grid is None
        else np.asarray(s1_grid, dtype=float)
    )
    tau_vals = (
        np.array([0.70, 0.80, 0.90, 1.00, 1.15, 1.35, 1.60], dtype=float)
        if tau_grid is None
        else np.asarray(tau_grid, dtype=float)
    )

    rows: list[dict[str, Any]] = []
    for tau in tau_vals:
        for s1 in s1_vals:
            params = cp.get_params()
            params["S"][0] = float(s1)
            params["T"] = cp.T * float(tau)
            res = solve_datalake_optimization(
                params=params,
                n_starts=n_starts,
                seed=42,
                method="SLSQP",
                verify_kkt=True,
            )
            ok = bool(
                res["feasible"]
                and res["best"] is not None
                and res["best"]["max_primal_viol"] < 1e-4
            )
            rows.append(
                {
                    "S_1_TB": float(s1),
                    "tau_sla_factor": float(tau),
                    "feasible": ok,
                    "total_cost_eur_month": float(res["cost_opt"]) if ok else np.nan,
                    "lambda_1_hot": float(res["kkt"]["multipliers"]["lambda"][0]) if ok else np.nan,
                    "mu_2": float(res["kkt"]["multipliers"]["mu"][1]) if ok else np.nan,
                }
            )

    return pd.DataFrame(rows)
