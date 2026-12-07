"""Persona 2: Numerical Optimization, KKT Validation, and Projected Gradient Descent."""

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
    "compute_dual_lower_bound",
    "extract_and_verify_kkt",
    "extract_multipliers_from_solution",
    "generate_multistart_points",
    "optimal_r_from_duals",
    "project_simplex_rows",
    "run_multistart_solver",
    "solve_datalake_optimization",
    "solve_pgd",
    "solve_pgd_multistart",
    "solve_slsqp",
    "solve_trust_constr",
    "verify_shadow_prices_fd",
]
