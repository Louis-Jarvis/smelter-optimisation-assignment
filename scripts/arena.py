"""Compare four hill-climbing solvers on the bundled pot arrangement."""

import argparse
import sys

from loguru import logger
from matplotlib import pyplot as plt

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.objective import SquaredProgressObjective
from smelter_optimisation.plotting import plot_best_so_far
from smelter_optimisation.solver import (
    NextAscentSolver,
    RandomRestartSolver,
    SmeltingOptimisationSolver,
    SteepestAscentSolver,
    SweepNextAscentSolver,
)
from smelter_optimisation.utils import calc_crucible_value, load_initial_solution, load_quality_tiers


def make_solvers() -> tuple[tuple[str, SmeltingOptimisationSolver], ...]:
    """Construct the four solvers used by the arena and benchmark."""
    neighbourhood = SwapTwoPotsRule()
    return (
        ("Next ascent", NextAscentSolver(neighbourhood)),
        ("Steepest ascent", SteepestAscentSolver(neighbourhood)),
        ("Sweep next ascent", SweepNextAscentSolver(neighbourhood)),
        ("Next ascent with random restarts", RandomRestartSolver(neighbourhood, seed=0)),
    )


def main() -> None:
    """Run the solvers with a shared starting arrangement and evaluation budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500, help="Candidate evaluations per solver (default: 500)")
    parser.add_argument(
        "--compare-objectives", action="store_true", help="Compare original and squared-progress scoring"
    )
    parser.add_argument("--plot", nargs="?", const="", metavar="FILE", help="Show score curves or save to FILE")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be non-negative")

    logger.remove()
    logger.add(sys.stdout, level=args.log_level, format="{message}")

    initial_solution = load_initial_solution()
    runs = make_solvers()
    if args.compare_objectives:
        runs = (
            ("Original objective", NextAscentSolver(SwapTwoPotsRule())),
            (
                "Squared-progress objective",
                NextAscentSolver(SwapTwoPotsRule(), objective=SquaredProgressObjective(load_quality_tiers())),
            ),
        )
    results = []
    for label, solver in runs:
        result = solver.optimise(initial_solution, max_iter=args.budget)
        results.append((label, result))
        monetary_value = sum(calc_crucible_value(crucible) for crucible in result.best_solution)
        best_score = f"{result.best_value:.6f}" if args.compare_objectives else f"{result.best_value:.2f}"
        logger.info(
            f"{label}\n"
            f"  Monetary value: ${monetary_value:.2f}\n"
            f"  Starting value: ${result.initial_value:.2f}\n"
            f"  Best value found: ${best_score}\n"
            f"  Candidate evaluations: {result.evaluation_count}\n"
            f"  Elapsed time: {result.elapsed_seconds:.3f} s\n"
            f"  Stopping reason: {result.stopping_reason}"
        )

    if args.plot is not None:
        fig, ax = plt.subplots()
        for label, result in results:
            plot_best_so_far(result, ax)
            ax.lines[-1].set_label(label)
        ax.set(xlabel="Candidate evaluations", ylabel="Best search score")
        ax.legend()
        if args.plot:
            fig.savefig(args.plot)
        else:
            plt.show()


if __name__ == "__main__":
    main()
