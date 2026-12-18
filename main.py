"""Run the bundled smelter optimisation example."""

import argparse

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver
from smelter_optimisation.utils import calc_crucible_value, load_initial_solution, print_solution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Show best value found over time")
    parser.add_argument("--max-spread", type=int, help="Maximum inclusive spread of pot identifiers")
    args = parser.parse_args()
    if args.max_spread is not None and args.max_spread < 0:
        parser.error("--max-spread must be non-negative")

    solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule(), max_spread=args.max_spread)
    solver.optimise(load_initial_solution(), max_iter=500)

    label = "value" if args.max_spread is None else "penalized score"
    print(f"Starting {label}: ${solver.objective_value_history[0]:.2f}")
    print(f"Best {label} found: ${solver.optimal_value:.2f}")
    if args.max_spread is not None:
        raw_value = sum(calc_crucible_value(c) for c in solver.optimal_solution)
        feasible = all(c.spread <= args.max_spread for c in solver.optimal_solution)
        print(f"Raw total value: ${raw_value:.2f}")
        print(f"Spread feasible (limit {args.max_spread}): {'Yes' if feasible else 'No'}")
    print(f"Candidate evaluations: {solver.evaluation_count}")
    print(f"Stopping reason: {solver.stopping_reason}")
    print_solution(solver.optimal_solution)

    if args.plot:
        solver.plot_objective()


if __name__ == "__main__":
    main()
