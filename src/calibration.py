"""Stage 1: System Parameters, NASA CMAPSS Scaling, and PyArrow Parquet Calibration.

Generates:
- results/sensor_analysis.csv
- results/parquet_benchmark.csv
- results/figures/fig1_sensor_analysis.png
- results/figures/fig2_parquet_calibration.png
- config_params.json
- config_params.py
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

# Configure Matplotlib cache directory before importing pyplot
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import curve_fit

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "CMAPSSData" / "train_FD001.txt"
RESULTS_DIR = REPO_ROOT / "results"
SAMPLES_DIR = RESULTS_DIR / "parquet_samples"
FIGURES_DIR = RESULTS_DIR / "figures"


def get_system_parameters() -> dict[str, Any]:
    """Return definitive homogeneous system parameters for the 3 tiers and 5 partitions."""
    tiers = [
        {
            "id": "T1",
            "name": "Hot (NVMe / S3 Standard)",
            "S": 1.2,
            "c_stor": 23.0,
            "c_acc": 0.50,
            "L": 0.05,
            "B": 0.050,
        },
        {
            "id": "T2",
            "name": "Warm (S3 Infrequent Access)",
            "S": 2.5,
            "c_stor": 12.5,
            "c_acc": 10.0,
            "L": 0.50,
            "B": 0.020,
        },
        {
            "id": "T3",
            "name": "Cold (S3 Glacier Archive)",
            "S": 10.0,
            "c_stor": 3.6,
            "c_acc": 30.0,
            "L": 5.00,
            "B": 0.005,
        },
    ]

    partitions = [
        {
            "id": "P1",
            "name": "Tiempo Real (0-24h)",
            "D": 0.5,
            "f": 60.0,
            "T": 15.0,
        },
        {
            "id": "P2",
            "name": "Operativo (1-3d)",
            "D": 1.0,
            "f": 30.0,
            "T": 35.0,
        },
        {
            "id": "P3",
            "name": "Diagnostico Semanal (3-7d)",
            "D": 1.5,
            "f": 12.0,
            "T": 100.0,
        },
        {
            "id": "P4",
            "name": "Tendencias Mensuales (1-4sem)",
            "D": 3.0,
            "f": 4.0,
            "T": 250.0,
        },
        {
            "id": "P5",
            "name": "Archivo Historico (>1mes)",
            "D": 4.0,
            "f": 0.1,
            "T": 1500.0,
        },
    ]

    total_d = sum(p["D"] for p in partitions)
    if not np.isclose(total_d, 10.0):
        raise ValueError(f"Expected sum(D_i) == 10.0 TB/mes, got {total_d}")

    l1 = tiers[0]["L"]
    b1 = tiers[0]["B"]
    for p in partitions:
        min_hot_time = l1 + p["D"] / b1
        if p["T"] <= min_hot_time:
            raise ValueError(
                f"Partition {p['id']} SLA T_i={p['T']}s is not strictly above "
                f"Hot minimum time {min_hot_time:.2f}s"
            )

    return {
        "metadata": {
            "fleet_turbines": 5000,
            "n_sensors": 21,
            "total_tb_month": total_d,
            "units": {
                "volume_capacity": "TB (decimal, 1 TB = 1000 GB)",
                "bandwidth": "TB/s",
                "latency_sla": "s",
                "storage_cost": "EUR/(TB*mes)",
                "access_cost": "EUR/TB",
                "read_frequency": "lecturas/mes",
            },
        },
        "tiers": tiers,
        "partitions": partitions,
    }


def load_and_analyze_cmapss(data_path: Path, results_dir: Path, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load NASA CMAPSS FD001, compute 21-sensor statistics, and calculate fleet scaling."""
    cols = (
        ["unit_number", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=cols)

    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    records = []
    for col in sensor_cols:
        s = df[col]
        mean_val = float(s.mean())
        std_val = float(s.std())
        cv_val = float(std_val / abs(mean_val)) if abs(mean_val) > 1e-12 else 0.0
        records.append(
            {
                "sensor": col,
                "mean": mean_val,
                "std": std_val,
                "cv": cv_val,
                "min": float(s.min()),
                "max": float(s.max()),
                "n_unique": int(s.nunique()),
                "is_constant": bool(std_val < 1e-6),
            }
        )

    sensor_df = pd.DataFrame(records)
    sensor_df.to_csv(results_dir / "sensor_analysis.csv", index=False)

    # Raw in-memory footprint (excluding pandas index)
    raw_bytes = int(df.memory_usage(index=False, deep=True).sum())
    bytes_per_row = raw_bytes / len(df)
    target_bytes_month = params["metadata"]["total_tb_month"] * 1e12  # 10 TB decimal
    total_rows_month = target_bytes_month / bytes_per_row
    fleet_turbines = params["metadata"]["fleet_turbines"]
    rows_per_turbine_month = total_rows_month / fleet_turbines
    seconds_per_month = 30.0 * 86400.0
    sampling_hz = rows_per_turbine_month / seconds_per_month

    scaling_info = {
        "fd001_rows": int(len(df)),
        "fd001_cols": int(df.shape[1]),
        "fd001_units": int(df["unit_number"].nunique()),
        "bytes_per_row": float(bytes_per_row),
        "fd001_raw_mb": float(raw_bytes / 1e6),
        "target_tb_month": float(params["metadata"]["total_tb_month"]),
        "total_rows_month": float(total_rows_month),
        "rows_per_turbine_month": float(rows_per_turbine_month),
        "sampling_hz_per_turbine": float(sampling_hz),
        "n_constant_sensors": int(sensor_df["is_constant"].sum()),
        "n_dynamic_sensors": int((~sensor_df["is_constant"]).sum()),
        "constant_sensors": sensor_df.loc[sensor_df["is_constant"], "sensor"].tolist(),
    }

    return df, sensor_df, scaling_info


def generate_scaled_partition_samples(
    df_raw: pd.DataFrame,
    sensor_df: pd.DataFrame,
    params: dict[str, Any],
    n_rep: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic scaled CMAPSS fleet sample and profile proportional partitions."""
    rng = np.random.default_rng(seed)
    dynamic_sensors = sensor_df.loc[~sensor_df["is_constant"], "sensor"].tolist()
    std_map = dict(zip(sensor_df["sensor"], sensor_df["std"]))

    n_units_base = int(df_raw["unit_number"].nunique())
    chunks = []
    for rep in range(n_rep):
        d = df_raw.copy()
        d["unit_number"] = d["unit_number"] + rep * n_units_base
        for col in dynamic_sensors:
            jitter = rng.normal(0.0, 0.05 * std_map[col], size=len(d))
            d[col] = np.round(d[col].to_numpy() + jitter, 4)
        chunks.append(d)

    df_scaled = pd.concat(chunks, ignore_index=True)

    # Profile proportional partition slices to verify uniform compressibility
    total_rows = len(df_scaled)
    total_d = params["metadata"]["total_tb_month"]
    partition_rows = []
    offset = 0
    for idx, p in enumerate(params["partitions"]):
        frac = p["D"] / total_d
        n_rows = int(round(frac * total_rows)) if idx < len(params["partitions"]) - 1 else total_rows - offset
        sub = df_scaled.iloc[offset : offset + n_rows]
        offset += n_rows
        partition_rows.append(
            {
                "partition_id": p["id"],
                "partition_name": p["name"],
                "D_TB": p["D"],
                "fraction": frac,
                "sample_rows": len(sub),
                "f_reads_month": p["f"],
                "T_sla_s": p["T"],
            }
        )

    return df_scaled, pd.DataFrame(partition_rows)


def _mark_pareto_frontier(bench_df: pd.DataFrame, y_col: str) -> pd.Series:
    """Return boolean Series marking non-dominated codecs (higher ratio, lower y_col)."""
    ordered = bench_df.sort_values(["compression_ratio", y_col], ascending=[False, True])
    pareto_indices = []
    min_y = np.inf
    for idx, row in ordered.iterrows():
        if float(row[y_col]) < min_y:
            pareto_indices.append(idx)
            min_y = float(row[y_col])
    mask = pd.Series(False, index=bench_df.index)
    mask.loc[pareto_indices] = True
    return mask


def run_parquet_benchmark(
    df_sample: pd.DataFrame,
    params: dict[str, Any],
    samples_dir: Path,
    results_dir: Path,
    n_reads: int = 7,
    lifetime_reads: float = 100.0,
) -> tuple[pd.DataFrame, float]:
    """Benchmark NONE, LZ4, SNAPPY, and ZSTD (levels 1-19) in Apache Parquet."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df_sample, preserve_index=False)

    configs: list[tuple[str, int | None]] = [
        ("NONE", None),
        ("LZ4", None),
        ("SNAPPY", None),
    ] + [("ZSTD", lvl) for lvl in range(1, 20)]

    rows = []
    for codec, lvl in configs:
        label = f"{codec}_{lvl}" if lvl is not None else codec
        out_path = samples_dir / f"cmapss_scaled_{label.lower()}.parquet"

        w_wall_0 = time.perf_counter()
        w_cpu_0 = time.process_time()
        pq.write_table(
            table,
            out_path,
            compression=codec,
            compression_level=lvl,
            use_dictionary=False,
        )
        write_cpu_ms = (time.process_time() - w_cpu_0) * 1000.0
        write_wall_ms = (time.perf_counter() - w_wall_0) * 1000.0
        size_bytes = out_path.stat().st_size

        # Warm-up read
        _ = pq.read_table(out_path, use_threads=False)

        read_walls, read_cpus = [], []
        for _ in range(n_reads):
            r_wall_0 = time.perf_counter()
            r_cpu_0 = time.process_time()
            _ = pq.read_table(out_path, use_threads=False)
            read_cpus.append((time.process_time() - r_cpu_0) * 1000.0)
            read_walls.append((time.perf_counter() - r_wall_0) * 1000.0)

        read_wall_ms = float(np.median(read_walls))
        read_cpu_ms = float(np.median(read_cpus))
        amortized_cpu_ms = read_cpu_ms + write_cpu_ms / lifetime_reads

        rows.append(
            {
                "label": label,
                "codec": codec,
                "level": lvl if lvl is not None else 0,
                "size_bytes": size_bytes,
                "size_mb": size_bytes / 1e6,
                "write_wall_ms": write_wall_ms,
                "write_cpu_ms": write_cpu_ms,
                "read_wall_ms": read_wall_ms,
                "read_cpu_ms": read_cpu_ms,
                "amortized_cpu_ms": amortized_cpu_ms,
            }
        )

    bench_df = pd.DataFrame(rows)
    base_row = bench_df.loc[bench_df["codec"] == "NONE"].iloc[0]
    bench_df["compression_ratio"] = base_row["size_bytes"] / bench_df["size_bytes"]
    bench_df["rel_read_time"] = bench_df["read_wall_ms"] / base_row["read_wall_ms"]
    bench_df["rel_cpu_cost"] = bench_df["amortized_cpu_ms"] / base_row["amortized_cpu_ms"]
    bench_df["is_pareto_cpu"] = _mark_pareto_frontier(bench_df, "rel_cpu_cost")
    bench_df["is_pareto_read"] = _mark_pareto_frontier(bench_df, "rel_read_time")

    bench_df.to_csv(results_dir / "parquet_benchmark.csv", index=False)
    return bench_df, float(lifetime_reads)


def quad_model(r: np.ndarray, coeff: float) -> np.ndarray:
    """Quadratic penalty model 1 + coeff * (r - 1)^2."""
    return 1.0 + coeff * np.square(r - 1.0)


def _fit_single_coeff(r_vals: np.ndarray, y_vals: np.ndarray) -> dict[str, float]:
    """Fit 1 + c*(r - 1)^2 via curve_fit and compute R^2, RMSE, and SE."""
    popt, pcov = curve_fit(quad_model, r_vals, y_vals, p0=[0.1], bounds=(0.0, np.inf))
    coeff = float(popt[0])
    se = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else 0.0
    y_pred = quad_model(r_vals, coeff)
    ss_res = float(np.sum(np.square(y_vals - y_pred)))
    ss_tot = float(np.sum(np.square(y_vals - np.mean(y_vals))))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean(np.square(y_vals - y_pred))))
    return {"coeff": coeff, "se": se, "r2": r2, "rmse": rmse}


def calibrate_alpha_beta(
    bench_df: pd.DataFrame,
    params: dict[str, Any],
    lifetime_reads: float,
) -> dict[str, Any]:
    """Calibrate alpha and beta on the Pareto-efficient codec frontier (plus all-22 reference)."""
    pf_cpu = bench_df[bench_df["is_pareto_cpu"]]
    pf_read = bench_df[bench_df["is_pareto_read"]]

    fit_alpha = _fit_single_coeff(
        pf_cpu["compression_ratio"].to_numpy(dtype=float),
        pf_cpu["rel_cpu_cost"].to_numpy(dtype=float),
    )
    fit_beta = _fit_single_coeff(
        pf_read["compression_ratio"].to_numpy(dtype=float),
        pf_read["rel_read_time"].to_numpy(dtype=float),
    )

    fit_alpha_all = _fit_single_coeff(
        bench_df["compression_ratio"].to_numpy(dtype=float),
        bench_df["rel_cpu_cost"].to_numpy(dtype=float),
    )
    fit_beta_all = _fit_single_coeff(
        bench_df["compression_ratio"].to_numpy(dtype=float),
        bench_df["rel_read_time"].to_numpy(dtype=float),
    )

    r_max = float(bench_df["compression_ratio"].max())

    # Section 8.1 Feasibility checks
    total_s = sum(t["S"] for t in params["tiers"])
    total_d = sum(p["D"] for p in params["partitions"])
    min_compressed_vol = total_d / r_max
    cap_feasible = total_s >= min_compressed_vol

    l1 = params["tiers"][0]["L"]
    b1 = params["tiers"][0]["B"]
    sla_checks = []
    for p in params["partitions"]:
        t_min = l1 + p["D"] / b1
        sla_checks.append(
            {
                "id": p["id"],
                "T_sla": p["T"],
                "T_min_hot": t_min,
                "feasible": p["T"] >= t_min,
            }
        )

    return {
        "alpha": fit_alpha["coeff"],
        "alpha_se": fit_alpha["se"],
        "alpha_r2": fit_alpha["r2"],
        "alpha_rmse": fit_alpha["rmse"],
        "alpha_all22": fit_alpha_all["coeff"],
        "alpha_all22_r2": fit_alpha_all["r2"],
        "beta": fit_beta["coeff"],
        "beta_se": fit_beta["se"],
        "beta_r2": fit_beta["r2"],
        "beta_rmse": fit_beta["rmse"],
        "beta_all22": fit_beta_all["coeff"],
        "beta_all22_r2": fit_beta_all["r2"],
        "r_max": r_max,
        "pareto_cpu_count": int(len(pf_cpu)),
        "pareto_read_count": int(len(pf_read)),
        "lifetime_reads_amortization": lifetime_reads,
        "feasibility": {
            "total_capacity_TB": total_s,
            "min_compressed_volume_TB": min_compressed_vol,
            "capacity_feasible": cap_feasible,
            "sla_checks": sla_checks,
            "all_sla_feasible": all(c["feasible"] for c in sla_checks),
        },
    }


def generate_figures(
    sensor_df: pd.DataFrame,
    params: dict[str, Any],
    bench_df: pd.DataFrame,
    calibration: dict[str, Any],
    figures_dir: Path,
) -> None:
    """Create high-resolution figures for sensor/partition profiling and curve_fit calibration."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: 21-Sensor Variability & Scaled Fleet Partitions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    sensors_short = [s.replace("sensor_", "S") for s in sensor_df["sensor"]]
    cv_pct = sensor_df["cv"] * 100.0
    colors = ["#95a5a6" if c else "#2b6cb0" for c in sensor_df["is_constant"]]
    ax1.barh(sensors_short, cv_pct, color=colors, edgecolor="#1a202c", linewidth=0.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, cv_pct.max() * 1.12)
    ax1.set_xlabel("Coeficiente de variación CV (%)")
    ax1.set_title("Variabilidad de los 21 sensores (NASA CMAPSS FD001)")
    from matplotlib.patches import Patch

    ax1.legend(
        handles=[
            Patch(facecolor="#2b6cb0", label="Sensor dinámico (15)"),
            Patch(facecolor="#95a5a6", label="Sensor constante (6)"),
        ],
        loc="upper right",
        frameon=True,
    )

    p_ids = [p["id"] for p in params["partitions"]]
    d_vals = [p["D"] for p in params["partitions"]]
    f_vals = [p["f"] for p in params["partitions"]]
    t_vals = [p["T"] for p in params["partitions"]]

    x_idx = np.arange(len(p_ids))
    bars = ax2.bar(x_idx, d_vals, width=0.52, color="#3182ce", alpha=0.85, label="Volumen $D_i$ (TB/mes)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{pid}\n(T={t:.0f}s)" for pid, t in zip(p_ids, t_vals)])
    ax2.set_ylabel("Volumen mensual $D_i$ (TB)", color="#2b6cb0")
    ax2.set_ylim(0, max(d_vals) * 1.25)
    for bar, d in zip(bars, d_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, d + 0.1, f"{d:.1f} TB", ha="center", va="bottom", fontsize=9)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x_idx, f_vals, color="#dd6b20", marker="o", linewidth=2.2, label="Frecuencia $f_i$ (lect./mes)")
    ax2_r.set_ylabel("Frecuencia mensual $f_i$ (lecturas/mes)", color="#dd6b20")
    ax2_r.set_ylim(0, max(f_vals) * 1.18)

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper center", frameon=True)
    ax2.set_title("Perfil de las N=5 particiones (10 TB/mes, 5.000 turbinas)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_sensor_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Empirical Calibration of alpha and beta
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    r_grid = np.linspace(1.0, calibration["r_max"] * 1.03, 200)

    codec_styles = {
        "NONE": ("#1a202c", "s", "NONE (Pareto)"),
        "LZ4": ("#38a169", "^", "LZ4 (Pareto)"),
        "SNAPPY": ("#3182ce", "D", "SNAPPY (Pareto)"),
        "ZSTD": ("#805ad5", "o", "ZSTD (Frontera Pareto)"),
    }

    for ax, y_col, pareto_col, coeff_key, r2_key, title, ylabel, sym in [
        (
            ax1,
            "rel_cpu_cost",
            "is_pareto_cpu",
            "alpha",
            "alpha_r2",
            r"Ajuste empírico de $\alpha$ (Coste CPU amortizado)",
            "Factor de coste CPU relativo",
            r"\alpha",
        ),
        (
            ax2,
            "rel_read_time",
            "is_pareto_read",
            "beta",
            "beta_r2",
            r"Ajuste empírico de $\beta$ (Latencia de descompresión)",
            "Factor de tiempo de lectura relativo",
            r"\beta",
        ),
    ]:
        dom = bench_df[~bench_df[pareto_col]]
        if not dom.empty:
            ax.scatter(
                dom["compression_ratio"],
                dom[y_col],
                c="#a0aec0",
                marker="o",
                s=30,
                alpha=0.5,
                label="Códecs dominados (Snappy, Zstd)",
                zorder=2,
            )

        pf = bench_df[bench_df[pareto_col]]
        for codec, (col, marker, label) in codec_styles.items():
            sub = pf[pf["codec"] == codec]
            if sub.empty:
                continue
            ax.scatter(
                sub["compression_ratio"],
                sub[y_col],
                c=col,
                marker=marker,
                s=65 if codec != "ZSTD" else 52,
                edgecolors="#1a202c",
                linewidths=0.5,
                alpha=0.95,
                label=label,
                zorder=4,
            )

        # Annotate key Pareto points without overlap
        for _, pt in pf.iterrows():
            lbl = str(pt["label"])
            if lbl in ("NONE", "LZ4", "ZSTD_6", "ZSTD_12", "ZSTD_17", "ZSTD_19"):
                short = lbl.replace("ZSTD_", "Z")
                if short == "Z6":
                    offset = (-18, -12)
                elif short == "Z12" and y_col == "rel_cpu_cost":
                    continue
                elif short == "Z12":
                    offset = (-10, -13)
                elif short == "Z19" and y_col == "rel_cpu_cost":
                    offset = (-18, 4)
                else:
                    offset = (4, 5)
                ax.annotate(
                    short,
                    (float(pt["compression_ratio"]), float(pt[y_col])),
                    textcoords="offset points",
                    xytext=offset,
                    fontsize=8,
                    color="#2d3748",
                )

        c_val = calibration[coeff_key]
        r2_val = calibration[r2_key]
        ax.plot(
            r_grid,
            quad_model(r_grid, c_val),
            color="#e53e3e",
            linewidth=2.3,
            label=rf"Frontera Pareto: $1 + {sym}(r-1)^2$ (${sym}={c_val:.4f}$, $R^2={r2_val:.3f}$)",
            zorder=3,
        )
        if y_col == "rel_read_time":
            ax.set_ylim(0.85, 4.6)
        ax.set_xlabel("Factor de compresión $r = \\mathrm{Size}_{\\mathrm{NONE}} / \\mathrm{Size}_{\\mathrm{codec}}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_parquet_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_config(
    params: dict[str, Any],
    calibration: dict[str, Any],
    bench_df: pd.DataFrame,
    base_dir: Path,
) -> None:
    """Export clean config_params.json and importable config_params.py."""
    codec_lookup = [
        {
            "label": str(row["label"]),
            "codec": str(row["codec"]),
            "level": int(row["level"]) if int(row["level"]) > 0 else None,
            "ratio": float(row["compression_ratio"]),
            "rel_cpu_cost": float(row["rel_cpu_cost"]),
            "rel_read_time": float(row["rel_read_time"]),
        }
        for _, row in bench_df.iterrows()
    ]

    payload = {
        "metadata": params["metadata"],
        "tiers": params["tiers"],
        "partitions": params["partitions"],
        "calibration": {
            k: v for k, v in calibration.items() if k != "feasibility"
        },
        "feasibility": calibration["feasibility"],
        "codec_lookup": codec_lookup,
    }

    json_path = base_dir / "config_params.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    py_content = '''"""Calibrated system and empirical Parquet parameters for the Cloud Data Lake model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_CONFIG_PATH = Path(__file__).with_name("config_params.json")

with _CONFIG_PATH.open("r", encoding="utf-8") as _fh:
    _RAW: dict[str, Any] = json.load(_fh)

METADATA: dict[str, Any] = _RAW["metadata"]
TIERS: list[dict[str, Any]] = _RAW["tiers"]
PARTITIONS: list[dict[str, Any]] = _RAW["partitions"]
CALIBRATION: dict[str, Any] = _RAW["calibration"]
CODEC_LOOKUP: list[dict[str, Any]] = _RAW["codec_lookup"]

N_PARTITIONS: int = len(PARTITIONS)
N_TIERS: int = len(TIERS)

PARTITION_IDS: list[str] = [p["id"] for p in PARTITIONS]
PARTITION_NAMES: list[str] = [p["name"] for p in PARTITIONS]
TIER_IDS: list[str] = [t["id"] for t in TIERS]
TIER_NAMES: list[str] = [t["name"] for t in TIERS]

# Partition vectors (length N)
D: np.ndarray = np.array([p["D"] for p in PARTITIONS], dtype=float)
f: np.ndarray = np.array([p["f"] for p in PARTITIONS], dtype=float)
T: np.ndarray = np.array([p["T"] for p in PARTITIONS], dtype=float)

# Tier vectors (length 3)
S: np.ndarray = np.array([t["S"] for t in TIERS], dtype=float)
c_stor: np.ndarray = np.array([t["c_stor"] for t in TIERS], dtype=float)
c_acc: np.ndarray = np.array([t["c_acc"] for t in TIERS], dtype=float)
L: np.ndarray = np.array([t["L"] for t in TIERS], dtype=float)
B: np.ndarray = np.array([t["B"] for t in TIERS], dtype=float)

# Calibrated empirical constants
ALPHA: float = float(CALIBRATION["alpha"])
BETA: float = float(CALIBRATION["beta"])
R_MAX: float = float(CALIBRATION["r_max"])


def get_params() -> dict[str, Any]:
    """Return a structured dictionary with all calibrated arrays and constants."""
    return {
        "N": N_PARTITIONS,
        "M": N_TIERS,
        "D": D.copy(),
        "f": f.copy(),
        "T": T.copy(),
        "S": S.copy(),
        "c_stor": c_stor.copy(),
        "c_acc": c_acc.copy(),
        "L": L.copy(),
        "B": B.copy(),
        "alpha": ALPHA,
        "beta": BETA,
        "r_max": R_MAX,
        "tier_names": list(TIER_NAMES),
        "partition_names": list(PARTITION_NAMES),
    }


def project_r_to_codec(r_val: float) -> dict[str, Any]:
    """Map a continuous compression factor r_ij* to the closest discrete Parquet codec."""
    return min(CODEC_LOOKUP, key=lambda item: abs(item["ratio"] - float(r_val)))
'''
    (base_dir / "config_params.py").write_text(py_content, encoding="utf-8")


def run_calibration(live_benchmark: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Execute Stage 1 calibration pipeline.

    Parameters
    ----------
    live_benchmark : bool
        If True (or if ``results/parquet_benchmark.csv`` does not exist), run a fresh
        22-codec PyArrow disk read/write timing benchmark. If False, fit deterministically
        from the persisted benchmark table so downstream optimization numbers remain
        bit-for-bit reproducible across hardware runs.
    verbose : bool
        If True, print summary diagnostics to stdout.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    params = get_system_parameters()
    df_raw, sensor_df, scaling_info = load_and_analyze_cmapss(DATA_PATH, RESULTS_DIR, params)
    df_scaled, part_profile_df = generate_scaled_partition_samples(
        df_raw, sensor_df, params, n_rep=5, seed=42
    )

    bench_csv = RESULTS_DIR / "parquet_benchmark.csv"
    lifetime_reads = 100.0
    if live_benchmark or not bench_csv.exists():
        bench_df, lifetime_reads = run_parquet_benchmark(
            df_scaled, params, SAMPLES_DIR, RESULTS_DIR, n_reads=7, lifetime_reads=lifetime_reads
        )
        bench_mode = "live PyArrow disk benchmark"
    else:
        bench_df = pd.read_csv(bench_csv)
        bench_df["is_pareto_cpu"] = _mark_pareto_frontier(bench_df, "rel_cpu_cost")
        bench_df["is_pareto_read"] = _mark_pareto_frontier(bench_df, "rel_read_time")
        bench_mode = "persisted benchmark table (deterministic)"

    calibration = calibrate_alpha_beta(bench_df, params, lifetime_reads)
    generate_figures(sensor_df, params, bench_df, calibration, FIGURES_DIR)
    export_config(params, calibration, bench_df, REPO_ROOT)

    if verbose:
        print(f"=== Stage 1: Data Scaling & Empirical Parquet Calibration ({bench_mode}) ===")
        print(
            f"Rows: {scaling_info['fd001_rows']}, Cols: {scaling_info['fd001_cols']}, "
            f"Units: {scaling_info['fd001_units']}"
        )
        print(
            f"Constant sensors ({scaling_info['n_constant_sensors']}): "
            f"{scaling_info['constant_sensors']}"
        )
        print(
            f"Bytes/row: {scaling_info['bytes_per_row']:.1f}, "
            f"Total rows for 10 TB/month: {scaling_info['total_rows_month']:.3e}"
        )
        print(
            f"Rows/turbine/month: {scaling_info['rows_per_turbine_month']:.3e} "
            f"(~{scaling_info['sampling_hz_per_turbine']:.2f} Hz)"
        )
        print("\nScaled benchmark sample & partitions:")
        print(f"Scaled sample shape: {df_scaled.shape}")
        print(part_profile_df.to_string(index=False))

        print("\nEmpirical calibration (curve_fit on Pareto frontier):")
        print(
            f"  alpha = {calibration['alpha']:.6f} +/- {calibration['alpha_se']:.6f} "
            f"(R2={calibration['alpha_r2']:.4f}, RMSE={calibration['alpha_rmse']:.4f}, n={calibration['pareto_cpu_count']})"
        )
        print(
            f"  beta  = {calibration['beta']:.6f} +/- {calibration['beta_se']:.6f} "
            f"(R2={calibration['beta_r2']:.4f}, RMSE={calibration['beta_rmse']:.4f}, n={calibration['pareto_read_count']})"
        )
        print(
            f"  r_max = {calibration['r_max']:.4f}, "
            f"lifetime_reads = {calibration['lifetime_reads_amortization']:.0f}"
        )

        feas = calibration["feasibility"]
        print("\nTheoretical feasibility checks:")
        print(
            f"  Global capacity: sum(S)={feas['total_capacity_TB']:.2f} TB >= "
            f"sum(D)/r_max={feas['min_compressed_volume_TB']:.2f} TB -> {feas['capacity_feasible']}"
        )
        print(f"  All partition SLAs strictly feasible: {feas['all_sla_feasible']}")

    return {
        "params": params,
        "scaling_info": scaling_info,
        "calibration": calibration,
        "benchmark_mode": bench_mode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: NASA CMAPSS scaling and Apache Parquet empirical calibration."
    )
    parser.add_argument(
        "--live-benchmark",
        action="store_true",
        help="Run a fresh 22-codec PyArrow disk read/write benchmark instead of fitting persisted timings.",
    )
    args = parser.parse_args()
    run_calibration(live_benchmark=args.live_benchmark, verbose=True)


if __name__ == "__main__":
    main()
