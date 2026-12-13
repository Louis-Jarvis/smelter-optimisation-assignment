"""Compare three hill-climbing solvers on the bundled pot arrangement."""

import argparse
from time import perf_counter

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver
from smelter_optimisation.utils import load_initial_solution


def main() -> None:
    """Run the solvers with a shared starting arrangement and evaluation budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500, help="Candidate evaluations per solver (default: 500)")
    parser.add_argument("--plot", nargs="?", const="", metavar="FILE", help="Show score curves or save to FILE")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be non-negative")

    initial_solution = load_initial_solution()
    neighbourhood = SwapTwoPotsRule()
    runs = (
        ("Next ascent", NextAscentSolver(neighbourhood)),
        ("Steepest ascent", SteepestAscentSolver(neighbourhood)),
        ("Next ascent with random restarts", RandomRestartSolver(neighbourhood, seed=0)),
    )
    for label, solver in runs:
        start = perf_counter()
        solver.optimise(initial_solution, max_iter=args.budget)
        elapsed = perf_counter() - start
        print(
            f"{label}\n"
            f"  Starting value: ${solver.objective_value_history[0]:.2f}\n"
            f"  Best value found: ${solver.optimal_value:.2f}\n"
            f"  Candidate evaluations: {solver.evaluation_count}\n"
            f"  Elapsed time: {elapsed:.3f} s\n"
            f"  Stopping reason: {solver.stopping_reason}"
        )

    if args.plot is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for label, solver in runs:
            ax.plot(solver.best_so_far_history, label=label)
        ax.set(xlabel="Candidate evaluations", ylabel="Best value found")
        ax.legend()
        if args.plot:
            fig.savefig(args.plot)
        else:
            plt.show()


if __name__ == "__main__":
    main()
