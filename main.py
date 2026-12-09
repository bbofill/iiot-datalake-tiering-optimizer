"""CLI runner for the IIoT Cloud Data Lake storage tiering and Parquet compression model.

Usage:
    python3 main.py                           # Run full pipeline
    python3 main.py --step calibration        # Fit alpha and beta from benchmark CSV
    python3 main.py --step calibration --live-benchmark   # Re-run PyArrow disk benchmark
    python3 main.py --step optimization       # Multi-start solvers, KKT check, and AL-PGD
    python3 main.py --step experiments        # Baselines, discrete MILP, and sensitivity sweeps
    python3 main.py --step experiments --plots-only       # Redraw Figures 5-8 from saved CSV/JSON
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

from src.calibration import run_calibration
from src.run_experiments import run_experiments_stage
from src.run_optimization import run_optimization_stage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Run calibration, nonlinear optimization, and sensitivity experiments.",
    )
    parser.add_argument(
        "--step",
        choices=("all", "calibration", "optimization", "experiments"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--live-benchmark",
        action="store_true",
        help="Run a live 22-codec PyArrow disk timing benchmark during calibration instead of deterministic table fitting.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="In experiments stage, quickly regenerate Figures 5-8 from persisted CSV/JSON files.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed stage tables and print concise execution timings only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    verbose = not args.quiet
    t_start = time.perf_counter()

    if args.step in ("all", "calibration"):
        t0 = time.perf_counter()
        cal = run_calibration(live_benchmark=args.live_benchmark, verbose=verbose)
        print(
            f"[1/3 Calibration] Done in {time.perf_counter() - t0:.2f}s "
            f"(alpha={cal['calibration']['alpha']:.6f}, beta={cal['calibration']['beta']:.6f}, "
            f"r_max={cal['calibration']['r_max']:.4f})\n"
        )

    if args.step in ("all", "optimization"):
        t0 = time.perf_counter()
        opt = run_optimization_stage(verbose=verbose)
        c_star = opt["optimal_solution"]["C_star_eur_month"]
        gap = opt["duality_certificate"]["abs_duality_gap_eur"]
        print(
            f"[2/3 Optimization & KKT] Done in {time.perf_counter() - t0:.2f}s "
            f"(C*={c_star:.6f} EUR/month, duality_gap={gap:.3e} EUR)\n"
        )

    if args.step in ("all", "experiments"):
        t0 = time.perf_counter()
        exp = run_experiments_stage(plots_only=args.plots_only, verbose=verbose)
        mode_info = (
            "plots regenerated"
            if args.plots_only
            else f"S1_min={exp['exact_s1_min_feasible_TB']:.4f} TB"
        )
        print(
            f"[3/3 Experiments & Sensitivity] Done in {time.perf_counter() - t0:.2f}s "
            f"({mode_info})\n"
        )

    print(f"Pipeline '{args.step}' finished successfully in {time.perf_counter() - t_start:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
