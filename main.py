"""Punt d'entrada principal per executar les 3 etapes del projecte."""

import argparse
import time

from src.calibration import run_calibration
from src.experiments import run_experiments_stage
from src.run_optimization import run_optimization_stage


def main():
    parser = argparse.ArgumentParser(description="Optimitzador del Cloud Data Lake IIoT.")
    parser.add_argument(
        "--step",
        choices=("all", "calibration", "optimization", "experiments"),
        default="all",
        help="Etapa a executar (per defecte: all).",
    )
    parser.add_argument("--live-benchmark", action="store_true", help="Repeteix el benchmark en disc amb pyarrow.")
    args = parser.parse_args()

    t_total = time.perf_counter()

    if args.step in ("all", "calibration"):
        run_calibration(live_benchmark=args.live_benchmark, verbose=True)

    if args.step in ("all", "optimization"):
        run_optimization_stage(verbose=True)

    if args.step in ("all", "experiments"):
        run_experiments_stage(verbose=True)

    print(f"Tot executat en {time.perf_counter() - t_total:.2f} s.")


if __name__ == "__main__":
    main()
