"""Compare three hill-climbing solvers on the bundled pot arrangement."""

import argparse
from time import perf_counter

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver
from smelter_optimisation.utils import calc_crucible_value, load_initial_solution


def main() -> None:
    """Run the solvers with a shared starting arrangement and evaluation budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=500, help="Candidate evaluations per solver (default: 500)")
    parser.add_argument("--plot", nargs="?", const="", metavar="FILE", help="Show score curves or save to FILE")
    parser.add_argument("--max-spread", type=int, help="Maximum inclusive spread of pot identifiers")
    args = parser.parse_args()
    if args.max_spread is not None and args.max_spread < 0:
        parser.error("--max-spread must be non-negative")
    if args.budget < 0:
        parser.error("--budget must be non-negative")

    initial_solution = load_initial_solution()
    neighbourhood = SwapTwoPotsRule()
    runs = (
        ("Next ascent", NextAscentSolver(neighbourhood, max_spread=args.max_spread)),
        ("Steepest ascent", SteepestAscentSolver(neighbourhood, max_spread=args.max_spread)),
        ("Next ascent with random restarts", RandomRestartSolver(neighbourhood, seed=0, max_spread=args.max_spread)),
    )
    score_label = "value" if args.max_spread is None else "penalized score"
    for label, solver in runs:
        start = perf_counter()
        solver.optimise(initial_solution, max_iter=args.budget)
        elapsed = perf_counter() - start
        print(
            f"{label}\n"
            f"  Starting {score_label}: ${solver.objective_value_history[0]:.2f}\n"
            f"  Best {score_label} found: ${solver.optimal_value:.2f}\n"
            f"  Candidate evaluations: {solver.evaluation_count}\n"
            f"  Elapsed time: {elapsed:.3f} s\n"
            f"  Stopping reason: {solver.stopping_reason}"
        )

        if args.max_spread is not None:
            raw_value = sum(calc_crucible_value(c) for c in solver.optimal_solution)
            feasible = all(c.spread <= args.max_spread for c in solver.optimal_solution)
            print(f"  Raw total value: ${raw_value:.2f}")
            print(f"  Spread feasible (limit {args.max_spread}): {'Yes' if feasible else 'No'}")

    if args.plot is not None:
        # Defer graphical imports until explicitly plotting.
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for label, solver in runs:
            ax.plot(solver.best_so_far_history, label=label)
        ax.set(xlabel="Candidate evaluations", ylabel=f"Best {score_label} found")
        ax.legend()
        if args.plot:
            fig.savefig(args.plot)
        else:
            plt.show()


if __name__ == "__main__":
    main()
