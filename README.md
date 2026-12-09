# IIoT Cloud Data Lake Storage Tiering & Apache Parquet Compression Optimizer

End-to-end empirical calibration, biconvex nonlinear optimization, Karush–Kuhn–Tucker (KKT) & Lagrangian duality certification, discrete Mixed-Integer Linear Programming (`MILP`) codec refinement, and FinOps sensitivity framework for multi-tier Industrial IoT (IIoT) Cloud Data Lakes.

---

## 1. Project Overview

Modern predictive-maintenance platforms ingest massive telemetry streams into columnar **Apache Parquet** Cloud Data Lakes across heterogeneous storage tiers (**Hot** NVMe/S3 Standard, **Warm** Infrequent Access, and **Cold** Glacier Archive). Storing raw uncompressed data in fast tiers inflates monthly storage bills, whereas aggressive archival and compression introduce severe CPU decompression overhead and retrieval latencies that breach operational Service Level Agreements (**SLAs**).

Starting from the public **NASA CMAPSS** Turbofan Engine Degradation dataset (`21` physical sensors) synthetically scaled to an industrial fleet of **5,000 turbines generating 10.0 TB/month**, this repository solves the joint continuous/discrete allocation and compression problem:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{N} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right]$$

subject to partition conservation ($\sum_{j=1}^3 x_{ij} = 1$), physical tier capacities ($\sum_{i=1}^N D_i x_{ij} / r_{ij} \le S_j$), per-partition SLA retrieval limits ($\sum_{j=1}^3 x_{ij}\left[L_j + \frac{D_i}{B_j}(1 + \beta(r_{ij}-1)^2)\right] \le T_i$), and variable bounds ($x_{ij} \in [0, 1]$, $r_{ij} \in [1, r_{\max}]$).

### Architecture & Pipeline Flow

```text
CMAPSSData/train_FD001.txt
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1 · Empirical Calibration (src/calibration.py)     │
│  • 21-sensor variability & 10 TB/month fleet scaling     │
│  • 22-codec PyArrow Parquet benchmark (NONE..ZSTD_19)    │
│  • Pareto-frontier curve_fit -> alpha, beta, r_max       │
└──────────────────────────┬───────────────────────────────┘
                           ▼
             config_params.py / config_params.json
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2 · Biconvex NLP & KKT (src/run_optimization.py)   │
│  • Analytical gradients/Jacobians & dimensionless scale  │
│  • 10x Multi-Start: SLSQP, trust-constr (BFGS), AL-PGD   │
│  • Full KKT check, finite-diff duals & zero duality gap  │
└──────────────────────────┬───────────────────────────────┘
                           ▼
               results/optimal_solution.json
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 3 · Baselines, MILP & FinOps (src/run_experiments) │
│  • Naive & single-codec LP baselines (B1..B7)            │
│  • SLA-Safe & Pareto-Strict discrete Parquet MILP        │
│  • 1D & 2D sensitivity sweeps over S_1 and SLA T_i       │
└──────────────────────────────────────────────────────────┘
```

---

## 2. Repository Structure

```text
iiot-datalake-tiering-optimizer/
├── main.py                              # Unified CLI pipeline entrypoint (--step all|calibration|optimization|experiments)
├── config_params.py                     # Clean Python interface exposing calibrated vectors & codec lookup
├── config_params.json                   # Serialized system parameters, calibration metrics & 22-codec catalog
├── requirements.txt                     # Pinned runtime & test dependencies
├── pyproject.toml                       # Package metadata & pytest configuration
├── CMAPSSData/
│   └── train_FD001.txt                  # NASA CMAPSS Turbofan degradation dataset (20,631 rows x 26 cols)
├── src/
│   ├── __init__.py                      # Public package exports
│   ├── calibration.py                   # Stage 1: CMAPSS scaling, PyArrow benchmark & Pareto curve_fit
│   ├── model.py                         # DataLakeOptimizationModel (exact derivatives & dimensionless scaling)
│   ├── solvers.py                       # Multi-start SLSQP and trust-constr NLP solvers
│   ├── kkt.py                           # KKT verifier, Eq. (10) solver, Lagrangian dual bound & FD shadow prices
│   ├── pgd.py                           # First-order Augmented-Lagrangian Projected Gradient Descent (AL-PGD)
│   ├── experiments.py                   # Baselines, fixed-codec LP, SLA-safe discrete Parquet MILP & sweeps
│   ├── run_optimization.py              # Stage 2 reproducible runner & Figures 3-4 generator
│   └── run_experiments.py               # Stage 3 reproducible runner & Figures 5-8 generator
├── scripts/
│   └── inspect_dataset.py               # Quick standalone NASA CMAPSS dataset inspector
├── tests/
│   ├── test_config_and_calibration.py   # Unit tests for parameters, Slater feasibility & curve_fit
│   ├── test_model_and_kkt.py            # Derivative finite-diff checks, solver convergence, KKT & duality
│   └── test_experiments_and_pipeline.py # LP/MILP feasibility tests & artifact integrity checks
├── docs/
│   ├── 01_data_and_calibration.md       # Detailed report: System parameters, scaling & PyArrow calibration
│   ├── 02_numerical_optimization_kkt.md # Detailed report: Multi-start solvers, KKT, duality & AL-PGD
│   ├── 03_experiments_and_sensitivity.md# Detailed report: Baselines, MILP discretization & FinOps sensitivity
│   ├── 04_executive_report.md           # Unified executive synthesis, conclusions & future work
│   └── references/                      # Project specification & theoretical reference PDFs
└── results/
    ├── sensor_analysis.csv              # 21-sensor statistical profile
    ├── parquet_benchmark.csv            # 22-codec PyArrow compression & timing measurements
    ├── optimal_solution.json            # Master global optimum, KKT residuals & duality certificate
    ├── multistart_runs.csv              # Per-initialization diagnostics across SLSQP, trust-constr & AL-PGD
    ├── solver_comparison.csv            # Aggregated performance & accuracy across all 3 solvers
    ├── optimal_allocation.csv           # Continuous & projected discrete allocation table (N x M)
    ├── kkt_multipliers.csv              # KKT shadow prices vs. central finite-difference derivatives
    ├── baselines_comparison.csv         # Cost & constraint compliance across B1..B7, MILP & C*
    ├── discrete_refinement.json         # Naive rounding vs. SLA-Safe & Pareto-Strict MILP solutions
    ├── sensitivity_s1.csv               # Parametric sweep over Hot tier capacity S_1
    ├── sensitivity_sla_global.csv       # Parametric sweep over global SLA factor tau
    ├── sensitivity_t2.csv               # Parametric sweep over active bottleneck SLA T_2
    ├── sensitivity_joint_grid.csv       # 2D FinOps surface C*(S_1, tau)
    ├── experiments_summary.json         # Executive metrics summary
    └── figures/                         # 8 publication-grade figures (300 DPI PNG)
```

---

## 3. Installation & Usage

### Install Dependencies

```bash
python3 -m pip install -r requirements.txt
```

### Run the End-to-End Pipeline

```bash
# Run all stages deterministically (Calibration -> Optimization & KKT -> Baselines, MILP & Sensitivity)
python3 main.py

# Run individual stages
python3 main.py --step calibration
python3 main.py --step optimization
python3 main.py --step experiments

# Optional flags
python3 main.py --step calibration --live-benchmark   # Re-run live 22-codec PyArrow disk I/O benchmark
python3 main.py --step experiments --plots-only       # Fast regeneration of Figures 5-8 from saved CSV/JSON
```

### Run Automated Tests

Compatible with both built-in `unittest` (zero extra dependencies) and `pytest`:

```bash
python3 -m unittest discover -s tests -v
# or, if pytest is installed:
pytest
```

---

## 4. Key Technical & FinOps Findings

1. **Pareto-Frontier Empirical Calibration (`PyArrow` + `curve_fit`)**:
   - Benchmarking `NONE`, `LZ4`, `SNAPPY`, and `ZSTD` (levels `1–19`) on scaled CMAPSS telemetry shows that `LZ4` ($r = 2.71$) strictly dominates `SNAPPY` ($r = 2.38$), and mid/high Zstd levels (`ZSTD_11`, $10.7\text{ ms}$) decompress faster than `ZSTD_1` ($14.0\text{ ms}$).
   - Fitting over the rational Pareto-efficient codec frontier yields **$\alpha = 0.1666 \pm 0.0142$** ($R^2 = 0.7364$), **$\beta = 0.0923 \pm 0.0013$** ($R^2 = 0.9976$), and **$r_{\max} = 5.5648$** (`ZSTD_19`).
2. **Certified Global Optimum of the Biconvex NLP**:
   - Multi-start experimentation confirms true biconvex local minima (`SLSQP` hits a local minimum of `184.59 €/month` in `2/10` runs), while `trust-constr` reaches **`C* = 183.4087 €/month`** in **`10/10` runs**, matched independently by first-order `AL-PGD`.
   - Exact Lagrangian duality certifies global optimality with a duality gap of **$\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$**.
3. **Substantial Savings vs. Unoptimized & Single-Codec Baselines**:
   - No uncompressed policy (`r = 1.0`) is physically feasible under simultaneous capacity and SLA limits.
   - Compared against the best feasible single-codec corporate policy (`LP Tiering + LZ4`, `285.62 €/month`), joint optimization saves **`35.79%` (`102.21 €/month`)**. Compared against an uncapped `100% Hot` deployment (`275.20 €/month`), it saves **`33.35%`** while requiring **$8.3\times$ less NVMe/SSD capacity** (`1.20 TB` vs. `10.00 TB`).
4. **SLA-Safe Discrete Apache Parquet Refinement (`MILP`)**:
   - Naive nearest-codec rounding violates `P2`'s active $35.0\text{ s}$ SLA by `+5.35 s`. The exact `MILP SLA-Safe` stage selects real Parquet codecs and re-balances partition splits with **`0.000 s` SLA violation** at **`189.50 €/month`** (`193.04 €/month` empirical `pyarrow` cost under strict 5-codec Pareto filtering).
5. **Actionable FinOps Shadow Prices**:
   - Hot capacity is saturated (`100%` of `1.20 TB`) with shadow price **$\lambda_1^* = 205.31\text{ €/TB·month}$**, whereas active SLA pressure on `P2` is only **$\mu_2^* = 0.1159\text{ €/s·month}$**. Expanding `Hot` quota by just **`+0.20 TB` (`1.20 -> 1.40 TB`)** reduces the monthly bill by an additional **`16.48%`** (`183.41 -> 153.18 €/month`) and eliminates all SLA bottlenecks.

---

## 5. Visual Gallery & Detailed Documentation

- **Detailed Technical Reports**:
  1. [Data, Fleet Scaling & Empirical Parquet Calibration](docs/01_data_and_calibration.md)
  2. [Biconvex Numerical Optimization, KKT Validation & AL-PGD](docs/02_numerical_optimization_kkt.md)
  3. [Baselines, Discrete MILP Refinement & FinOps Sensitivity](docs/03_experiments_and_sensitivity.md)
  4. [Executive Synthesis, Conclusions & Future Work](docs/04_executive_report.md)
- **Generated High-Resolution Figures (`results/figures/`)**:
  - `fig1_sensor_analysis.png` — NASA CMAPSS 21-sensor variability & 10 TB/month partition profile
  - `fig2_parquet_calibration.png` — Empirical Pareto-frontier `curve_fit` for $\alpha$ and $\beta$
  - `fig3_solver_convergence_multistart.png` — 10-run multi-start basin analysis & solver convergence
  - `fig4_optimal_allocation_kkt.png` — Optimal tier allocation $(x^*, r^*)$ & active KKT shadow prices
  - `fig5_baselines_monthly_bill.png` — Monthly bill breakdown & constraint compliance heatmap
  - `fig6_tier_distribution_discrete_refinement.png` — Raw vs. compressed tier volumes & `MILP` SLA correction
  - `fig7_sensitivity_s1_capacity.png` — Parametric cost curve $C^*(S_1)$, KKT tangent & regime transitions
  - `fig8_sensitivity_sla_finops.png` — Active SLA $T_2$ sweep, multiplier cascade & 2D FinOps surface
