"""Run the bundled smelter optimisation example."""

import argparse

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver
from smelter_optimisation.utils import load_initial_solution, print_solution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Show best value found over time")
    args = parser.parse_args()

    solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule())
    solver.optimise(load_initial_solution(), max_iter=500)

    print(f"Starting value: ${solver.objective_value_history[0]:.2f}")
    print(f"Best value found: ${solver.optimal_value:.2f}")
    print(f"Candidate evaluations: {solver.evaluation_count}")
    print(f"Stopping reason: {solver.stopping_reason}")
    print_solution(solver.optimal_solution)

    if args.plot:
        solver.plot_objective()


if __name__ == "__main__":
    main()
