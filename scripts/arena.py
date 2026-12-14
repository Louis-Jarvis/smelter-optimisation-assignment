"""Compare three hill-climbing solvers on the bundled pot arrangement."""

import argparse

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
    results = []
    for label, solver in runs:
        result = solver.optimise(initial_solution, max_iter=args.budget)
        results.append((label, result))
        print(
            f"{label}\n"
            f"  Starting value: ${result.initial_value:.2f}\n"
            f"  Best value found: ${result.best_value:.2f}\n"
            f"  Candidate evaluations: {result.evaluation_count}\n"
            f"  Elapsed time: {result.elapsed_seconds:.3f} s\n"
            f"  Stopping reason: {result.stopping_reason}"
        )

    if args.plot is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        from smelter_optimisation.plotting import plot_best_so_far

        for label, result in results:
            plot_best_so_far(result, ax)
            ax.lines[-1].set_label(label)
        ax.set(xlabel="Candidate evaluations", ylabel="Best value found")
        ax.legend()
        if args.plot:
            fig.savefig(args.plot)
        else:
            plt.show()


if __name__ == "__main__":
    main()
