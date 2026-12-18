from contextlib import nullcontext
from copy import deepcopy

import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver
from smelter_optimisation.utils import calc_crucible_value


@pytest.fixture
def two_crucibles():
    percentages = [90, 100, 100, 100, 100, 90]
    pots = [Pot(index, al, 100 - al) for index, al in enumerate(percentages)]
    return [Crucible(pots[:3]), Crucible(pots[3:])]


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
def test_spread_keeps_feasible_incumbent_and_scores_violating_candidates(two_crucibles, solver_type):
    original = deepcopy(two_crucibles)
    rule = SwapTwoPotsRule(num_crucibles=2)
    solver = solver_type(rule, max_spread=2)

    with pytest.warns(UserWarning, match=r"Max iterations \(9\) reached") if solver_type is RandomRestartSolver else nullcontext():
        solver.optimise(two_crucibles, max_iter=9)

    # The first unrestricted swap raises raw profit from zero to $72.56,
    # but takes the second crucible's spread from 2 to 5.
    assert solver.objective_value_history[:2] == pytest.approx([0.0, -3631.0])
    assert solver.optimal_value == 0.0
    assert solver.optimal_solution == two_crucibles == original
    assert solver.evaluation_count == 9
    assert len(solver.best_so_far_history) == 10
    assert solver.optimal_value == sum(
        calc_crucible_value(c, max_spread=2) for c in solver.optimal_solution
    )
    assert sorted(p.index for c in solver.optimal_solution for p in c.pots) == list(range(6))

    with pytest.warns(UserWarning, match=r"Max iterations \(0\) reached"):
        solver.optimise(two_crucibles, max_iter=0)
    assert solver.objective_value_history == [0.0]
    assert solver.evaluation_count == 0


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
@pytest.mark.parametrize("invalid", [-1, True, False, 6.5, 6.0, "6"])
def test_solvers_reject_invalid_spread(solver_type, invalid):
    with pytest.raises(ValueError, match="max_spread"):
        solver_type(SwapTwoPotsRule(num_crucibles=2), max_spread=invalid)


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
def test_impossible_spread_is_scored_without_claiming_feasibility(two_crucibles, solver_type):
    solver = solver_type(SwapTwoPotsRule(num_crucibles=2), max_spread=1)
    with pytest.warns(UserWarning, match=r"Max iterations \(0\) reached"):
        solver.optimise(two_crucibles, max_iter=0)

    assert solver.optimal_value == pytest.approx(-2469.04)
    assert solver.objective_value_history == [solver.optimal_value]


def test_restart_initial_scores_use_the_same_spread_and_reset(two_crucibles):
    solver = RandomRestartSolver(SwapTwoPotsRule(num_crucibles=2), max_restarts=1, seed=0, max_spread=2)
    histories = []
    for _ in range(2):
        with pytest.warns(UserWarning, match=r"Max iterations \(10\) reached"):
            solver.optimise(two_crucibles, max_iter=10)
        assert solver.restarts_completed == 1
        assert solver.evaluation_count == 10
        # Seed zero shuffles to [4, 2, 1] and [0, 5, 3]; excess is 4.
        assert solver.objective_value_history[10] == pytest.approx(-4865.52)
        assert solver.optimal_solution == two_crucibles
        assert solver.optimal_value == 0.0
        histories.append(solver.objective_value_history.copy())

    assert histories[0] == histories[1]


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
def test_spread_search_recovers_from_infeasible_start(two_crucibles, solver_type):
    first, second = two_crucibles
    initial = [Crucible([second[0], first[1], first[2]]), Crucible([first[0], second[1], second[2]])]
    original = deepcopy(initial)
    solver = solver_type(SwapTwoPotsRule(num_crucibles=2), max_spread=2)

    with pytest.warns(UserWarning, match=r"Max iterations \(1\) reached"):
        solver.optimise(initial, max_iter=1)

    assert solver.objective_value_history == pytest.approx([-3631.0, 0.0])
    assert solver.optimal_solution == two_crucibles
    assert solver.optimal_value == 0.0
    assert initial == original
