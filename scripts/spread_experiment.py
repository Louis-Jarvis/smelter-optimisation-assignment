"""Run reproducible spread-constrained searches and emit verified results as JSON."""

import argparse
import json
import sys
from math import fsum, isclose
from time import perf_counter

from smelter_optimisation.config import NUM_CRUCIBLES, NUM_POTS, POTS_PER_CRUCIBLE, TOL
from smelter_optimisation.models import Crucible
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import RandomRestartSolver
from smelter_optimisation.utils import SPREAD_PENALTY, calc_crucible_value, load_initial_solution, quality_df


def verify_solution(solution: list[Crucible], initial: list[Crucible], limit: int) -> dict:
    """Independently check the partition and calculate its spread and price from the pots."""
    pots = [pot for crucible in solution for pot in crucible.pots]
    original_pots = {pot.index: pot for crucible in initial for pot in crucible.pots}
    if (
        len(solution) != NUM_CRUCIBLES
        or any(len(crucible.pots) != POTS_PER_CRUCIBLE for crucible in solution)
        or sorted(pot.index for pot in pots) != list(range(NUM_POTS))
        or any(pot != original_pots[pot.index] for pot in pots)
    ):
        raise ValueError("Invalid partition or altered pot composition")

    rows = []
    for crucible in solution:
        ordered = sorted(crucible.pots, key=lambda pot: pot.index)
        numbers = [pot.index + 1 for pot in ordered]
        avg_al = fsum(pot.alumnium_pct for pot in ordered) / POTS_PER_CRUCIBLE
        avg_fe = fsum(pot.iron_pct for pot in ordered) / POTS_PER_CRUCIBLE
        spread = numbers[-1] - numbers[0]
        raw_value = 0.0
        # Read the original quality table directly, keeping the existing row-zero convention.
        for i in range(len(quality_df) - 1, 0, -1):
            tier = quality_df.iloc[i]
            if avg_al >= tier["QualityMinAl"] - TOL and avg_fe <= tier["QualityMaxFe"] + TOL:
                raw_value = float(tier["QualityValue"])
                break
        penalty = (17 * 72.56 + 1) * max(0, spread - limit)
        score = raw_value - penalty
        if not (
            isclose(avg_al, crucible.avg_al, rel_tol=0, abs_tol=TOL)
            and isclose(avg_fe, crucible.avg_fe, rel_tol=0, abs_tol=TOL)
            and spread == crucible.spread
            and isclose(raw_value, calc_crucible_value(crucible), rel_tol=0, abs_tol=TOL)
            and isclose(score, calc_crucible_value(crucible, max_spread=limit), rel_tol=0, abs_tol=TOL)
        ):
            raise ValueError(f"Inconsistent independently computed score for pots {numbers}")

        rows.append(
            {
                "pots": numbers,
                "avg_al": avg_al,
                "avg_fe": avg_fe,
                "spread": spread,
                "raw_value": raw_value,
                "penalty": penalty,
                "penalized_score": score,
            }
        )

    raw_value = fsum(row["raw_value"] for row in rows)
    penalty = fsum(row["penalty"] for row in rows)
    maximum_spread = max(row["spread"] for row in rows)
    feasible = maximum_spread <= limit
    return {
        "raw_value": raw_value,
        "penalty": penalty,
        "penalized_score": raw_value - penalty,
        "maximum_observed_spread": maximum_spread,
        "feasible": feasible,
        "crucibles": sorted(rows, key=lambda row: row["pots"]),
    }


def main() -> None:
    """Run all three requested limits from the same initial partition for each seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", help="Random seed (repeat for multiple seeds)")
    parser.add_argument("--budget", type=int, default=5000, help="Candidate evaluations per run (default: 5000)")
    parser.add_argument("--max-restarts", type=int, default=20, help="Additional starts per run (default: 20)")
    args = parser.parse_args()
    if args.budget < 0 or args.max_restarts < 0:
        parser.error("--budget and --max-restarts must be non-negative")
    seeds = args.seed if args.seed is not None else [0]

    initial = load_initial_solution()
    cases = []
    for limit in (6, 8, 11):
        best = verify_solution(initial, initial, limit)
        if not best["feasible"]:
            raise ValueError(f"Initial partition exceeds spread {limit}")
        baseline_value = best["raw_value"]
        best_seed = None
        runs = []
        for seed in seeds:
            solver = RandomRestartSolver(SwapTwoPotsRule(), max_restarts=args.max_restarts, seed=seed, max_spread=limit)
            start = perf_counter()
            solver.optimise(initial, max_iter=args.budget)
            elapsed = perf_counter() - start
            result = verify_solution(solver.optimal_solution, initial, limit)
            if not isclose(result["penalized_score"], solver.optimal_value, rel_tol=0, abs_tol=TOL):
                raise ValueError(f"Solver score disagrees with independent score for spread {limit}, seed {seed}")
            if result["feasible"] and result["raw_value"] > best["raw_value"]:
                best = result
                best_seed = seed
            runs.append(
                {
                    "seed": seed,
                    "evaluation_count": solver.evaluation_count,
                    "restarts_completed": solver.restarts_completed,
                    "stopping_reason": solver.stopping_reason,
                    "elapsed_seconds": elapsed,
                    **{key: value for key, value in result.items() if key != "crucibles"},
                }
            )
            print(
                f"Spread {limit}, seed {seed}: score ${result['penalized_score']:.2f}, "
                f"{solver.evaluation_count} evaluations, {elapsed:.2f}s",
                file=sys.stderr,
            )
        cases.append(
            {
                "max_spread": limit,
                "baseline_raw_value": baseline_value,
                "best_seed": best_seed,
                "best": best,
                "runs": runs,
            }
        )

    print(
        json.dumps(
            {
                "seeds": seeds,
                "budget": args.budget,
                "max_restarts": args.max_restarts,
                "penalty_coefficient": SPREAD_PENALTY,
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
