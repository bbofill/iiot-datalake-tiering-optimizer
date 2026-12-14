"""Calibratge empíric: anàlisi de NASA CMAPSS, benchmark Parquet i ajust d'alpha i beta."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import curve_fit

import config_params as cp

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "CMAPSSData" / "train_FD001.txt"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def analyze_cmapss():
    """Analitza els 21 sensors de NASA CMAPSS FD001 i els desa a CSV."""
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"sensor_{k}" for k in range(1, 22)]
    df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=cols)

    rows = []
    for k in range(1, 22):
        s = df[f"sensor_{k}"]
        mean, std = float(s.mean()), float(s.std())
        cv = (std / abs(mean) * 100.0) if abs(mean) > 1e-12 else 0.0
        rows.append({"sensor": f"sensor_{k}", "mean": mean, "std": std, "cv_pct": cv, "is_constant": std < 1e-6})

    df_sensors = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_sensors.to_csv(RESULTS_DIR / "sensor_analysis.csv", index=False)
    return df, df_sensors


def run_parquet_benchmark(df_raw):
    """Mesura mida i temps de lectura en 22 còdecs Parquet sobre una mostra escalada 5x."""
    rng = np.random.default_rng(42)
    sample = pd.concat([df_raw] * 5, ignore_index=True)
    for k in range(1, 22):
        std = float(df_raw[f"sensor_{k}"].std())
        if std > 1e-6:
            sample[f"sensor_{k}"] += rng.normal(0.0, 0.05 * std, size=len(sample))
    table = pa.Table.from_pandas(sample, preserve_index=False)

    configs = [("NONE", None), ("SNAPPY", None), ("LZ4", None)] + [("ZSTD", lvl) for lvl in range(1, 20)]
    tmp_file = RESULTS_DIR / "_tmp_bench.parquet"
    records = []

    for codec, lvl in configs:
        name = codec if lvl is None else f"{codec}_{lvl}"
        t0 = time.perf_counter()
        pq.write_table(table, tmp_file, compression=codec, compression_level=lvl, use_dictionary=False)
        write_ms = (time.perf_counter() - t0) * 1000.0
        size_mb = tmp_file.stat().st_size / 1e6

        pq.read_table(tmp_file, use_threads=False)  # Escalfament
        read_times = []
        for _ in range(7):
            t1 = time.perf_counter()
            pq.read_table(tmp_file, use_threads=False)
            read_times.append((time.perf_counter() - t1) * 1000.0)
        read_ms = float(np.median(read_times))
        cpu_amort = read_ms + write_ms / 100.0
        records.append({"label": name, "size_mb": size_mb, "write_ms": write_ms, "read_median_ms": read_ms, "amortized_cpu_ms": cpu_amort})

    tmp_file.unlink(missing_ok=True)
    df_bench = pd.DataFrame(records)
    base = df_bench.loc[df_bench["label"] == "NONE"].iloc[0]
    df_bench["compression_ratio"] = base["size_mb"] / df_bench["size_mb"]
    df_bench["rel_cpu_cost"] = df_bench["amortized_cpu_ms"] / base["amortized_cpu_ms"]
    df_bench["rel_read_time"] = df_bench["read_median_ms"] / base["read_median_ms"]
    df_bench.to_csv(RESULTS_DIR / "parquet_benchmark.csv", index=False)
    return df_bench


def _pareto_mask(ratios, costs):
    """Marca com a eficients els còdecs que no són superats per cap altre en ràtio i cost."""
    mask = np.ones(len(ratios), dtype=bool)
    for i in range(len(ratios)):
        for j in range(len(ratios)):
            if i != j and ratios[j] >= ratios[i] and costs[j] <= costs[i] and (ratios[j] > ratios[i] or costs[j] < costs[i]):
                mask[i] = False
                break
    return mask


def fit_alpha_beta(df_bench):
    """Ajusta alpha (CPU) i beta (latència) amb curve_fit sobre la frontera de Pareto."""
    r = df_bench["compression_ratio"].to_numpy()
    cpu = df_bench["rel_cpu_cost"].to_numpy()
    read = df_bench["rel_read_time"].to_numpy()

    p_cpu = _pareto_mask(r, cpu)
    p_read = _pareto_mask(r, read)
    df_bench["is_pareto_cpu"] = p_cpu
    df_bench["is_pareto_read"] = p_read

    quad = lambda x, coef: 1.0 + coef * (x - 1.0) ** 2
    alpha, _ = curve_fit(quad, r[p_cpu], cpu[p_cpu], p0=[0.15])
    beta, _ = curve_fit(quad, r[p_read], read[p_read], p0=[0.10])

    r2 = lambda y, y_hat: float(1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))
    r2_a = r2(cpu[p_cpu], quad(r[p_cpu], alpha[0]))
    r2_b = r2(read[p_read], quad(r[p_read], beta[0]))

    return float(alpha[0]), float(beta[0]), float(np.max(r)), r2_a, r2_b


def plot_calibration_figures(df_sensors, df_bench, alpha, beta, r2_a, r2_b):
    """Genera les figures 1 (sensors i particions) i 2 (ajust alpha i beta)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figura 1: Sensors CMAPSS i perfil de les 5 particions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)
    colors = ["#2563eb" if not c else "#94a3b8" for c in df_sensors["is_constant"]]
    ax1.barh(df_sensors["sensor"], df_sensors["cv_pct"], color=colors)
    ax1.invert_yaxis()
    ax1.set_title("Variabilitat dels 21 sensors (NASA CMAPSS)")
    ax1.set_xlabel("Coeficient de variació (%)")
    ax1.grid(axis="x", alpha=0.3)

    ax2.bar(cp.PARTITION_IDS, cp.D, color="#3b82f6", alpha=0.8, label="Volum D (TB/mes)")
    ax2.set_ylabel("Volum mensual (TB)")
    ax2_t = ax2.twinx()
    ax2_t.plot(cp.PARTITION_IDS, cp.f, color="#ea580c", marker="o", lw=2, label="Freqüència f (lect./mes)")
    ax2_t.set_ylabel("Lectures / mes")
    ax2.set_title("Perfil de les 5 particions (10 TB/mes)")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_sensor_analysis.png")
    plt.close(fig)

    # Figura 2: Ajust d'alpha i beta sobre la frontera de Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)
    r_grid = np.linspace(1.0, df_bench["compression_ratio"].max(), 100)

    for ax, col, mask_col, coef, r2_val, title in [
        (ax1, "rel_cpu_cost", "is_pareto_cpu", alpha, r2_a, f"Ajust d'alpha = {alpha:.4f} (R² = {r2_a:.3f})"),
        (ax2, "rel_read_time", "is_pareto_read", beta, r2_b, f"Ajust de beta = {beta:.4f} (R² = {r2_b:.3f})"),
    ]:
        dom = df_bench[~df_bench[mask_col]]
        par = df_bench[df_bench[mask_col]]
        ax.scatter(dom["compression_ratio"], dom[col], color="#94a3b8", label="Còdecs dominats")
        ax.scatter(par["compression_ratio"], par[col], color="#2563eb", s=50, label="Frontera de Pareto")
        ax.plot(r_grid, 1.0 + coef * (r_grid - 1.0) ** 2, color="#dc2626", lw=2, label="Ajust quadràtic")
        ax.set_title(title)
        ax.set_xlabel("Factor de compressió r")
        ax.set_ylabel("Factor relatiu")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_parquet_calibration.png")
    plt.close(fig)


def run_calibration(live_benchmark=False, verbose=True):
    """Executa el bloc complet de calibratge (Persona 1)."""
    df_raw, df_sensors = analyze_cmapss()
    bench_csv = RESULTS_DIR / "parquet_benchmark.csv"
    if live_benchmark or not bench_csv.exists():
        df_bench = run_parquet_benchmark(df_raw)
    else:
        df_bench = pd.read_csv(bench_csv)

    alpha, beta, r_max, r2_a, r2_b = fit_alpha_beta(df_bench)
    df_bench.to_csv(bench_csv, index=False)

    # Actualitzem config_params.json amb els valors calibrats
    cfg_path = ROOT / "config_params.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["calibration"].update({"alpha": alpha, "beta": beta, "r_max": r_max, "alpha_r2": r2_a, "beta_r2": r2_b})
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    plot_calibration_figures(df_sensors, df_bench, alpha, beta, r2_a, r2_b)
    if verbose:
        print(f"Calibratge complet: alpha={alpha:.4f} (R2={r2_a:.3f}), beta={beta:.4f} (R2={r2_b:.3f}), r_max={r_max:.4f}")
    return {"calibration": {"alpha": alpha, "beta": beta, "r_max": r_max}}
