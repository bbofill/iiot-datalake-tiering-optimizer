"""Cloud Data Lake IIoT Tiering & Parquet Compression Optimization Package."""

from src.calibration import (
    calibrate_alpha_beta,
    get_system_parameters,
    load_and_analyze_cmapss,
    run_calibration,
)
from src.experiments import (
    evaluate_baselines,
    find_exact_s1_feasibility_threshold,
    run_joint_s1_tau_grid,
    run_s1_capacity_sweep,
    run_sla_global_sweep,
    run_t2_sla_sweep,
    solve_discrete_parquet_milp,
    solve_fixed_compression_lp,
)
from src.kkt import (
    compute_dual_lower_bound,
    extract_and_verify_kkt,
    extract_multipliers_from_solution,
    optimal_r_from_duals,
    verify_shadow_prices_fd,
)
from src.model import DataLakeOptimizationModel
from src.pgd import project_simplex_rows, solve_pgd, solve_pgd_multistart
from src.solvers import (
    generate_multistart_points,
    run_multistart_solver,
    solve_datalake_optimization,
    solve_slsqp,
    solve_trust_constr,
)

__all__ = [
    "DataLakeOptimizationModel",
    "calibrate_alpha_beta",
    "compute_dual_lower_bound",
    "evaluate_baselines",
    "extract_and_verify_kkt",
    "extract_multipliers_from_solution",
    "find_exact_s1_feasibility_threshold",
    "generate_multistart_points",
    "get_system_parameters",
    "load_and_analyze_cmapss",
    "optimal_r_from_duals",
    "project_simplex_rows",
    "run_calibration",
    "run_joint_s1_tau_grid",
    "run_multistart_solver",
    "run_s1_capacity_sweep",
    "run_sla_global_sweep",
    "run_t2_sla_sweep",
    "solve_datalake_optimization",
    "solve_discrete_parquet_milp",
    "solve_fixed_compression_lp",
    "solve_pgd",
    "solve_pgd_multistart",
    "solve_slsqp",
    "solve_trust_constr",
    "verify_shadow_prices_fd",
]
