from itertools import combinations

import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, SteepestAscentSolver
from smelter_optimisation.utils import calc_crucible_value


@pytest.fixture
def tiny_arrangement():
    pots = [Pot(i, al, 100 - al) for i, al in enumerate([99.2, 99.8, 99.7, 99.2, 100, 100])]
    return [Crucible(pots[:3]), Crucible(pots[3:])]


def test_steepest_scans_all_swaps_before_moving_and_keeps_first_tie(tiny_arrangement):
    left, right = (crucible.pots for crucible in tiny_arrangement)
    next_ascent = NextAscentSolver(SwapTwoPotsRule(num_crucibles=2))
    steepest = SteepestAscentSolver(SwapTwoPotsRule(num_crucibles=2))

    next_ascent.optimise(tiny_arrangement)
    steepest.optimise(tiny_arrangement)

    assert next_ascent.best_so_far_history[2] == pytest.approx(101.88)
    assert next_ascent.evaluation_count == 17
    assert steepest.optimal_solution == [Crucible([left[0], right[0], left[2]]),
                                         Crucible([left[1], right[1], right[2]])]
    assert steepest.best_so_far_history[:10] == pytest.approx(
        (101.15, 101.15, 101.88, 101.88, 117.09, 117.09, 117.09, 117.09, 117.09, 117.09)
    )
    assert steepest.evaluation_count == 18
    assert steepest.stopping_reason == "local_optimum"


@pytest.mark.parametrize("solver_type, expected_score", [(NextAscentSolver, 101.88), (SteepestAscentSolver, 117.09)])
def test_budget_preserves_best_seen_and_feasibility(tiny_arrangement, solver_type, expected_score):
    solver = solver_type(SwapTwoPotsRule(num_crucibles=2))

    with pytest.warns(UserWarning, match=r"Max iterations \(4\) reached"):
        solver.optimise(tiny_arrangement, max_iter=4)

    assert solver.evaluation_count == 4
    assert solver.stopping_reason == "budget_exhausted"
    assert not solver.converged
    assert solver.optimal_value == pytest.approx(expected_score)
    assert sum(map(calc_crucible_value, solver.optimal_solution)) == solver.optimal_value
    assert [len(crucible.pots) for crucible in solver.optimal_solution] == [3, 3]
    assert sorted(pot.index for crucible in solver.optimal_solution for pot in crucible.pots) == list(range(6))
    history = solver.best_so_far_history
    assert isinstance(history, tuple)
    assert len(history) == solver.evaluation_count + 1
    assert history[0] == pytest.approx(101.15)
    assert history == tuple(sorted(history))
    assert history[-1] == solver.optimal_value


def test_tiny_solvers_against_exhaustive_optimum(tiny_arrangement):
    pots = [pot for crucible in tiny_arrangement for pot in crucible.pots]
    exact = max(
        calc_crucible_value(Crucible([pots[i] for i in group]))
        + calc_crucible_value(Crucible([pot for i, pot in enumerate(pots) if i not in group]))
        for group in combinations(range(len(pots)), 3)
    )

    for solver_type in (NextAscentSolver, SteepestAscentSolver):
        solver = solver_type(SwapTwoPotsRule(num_crucibles=2))
        solver.optimise(tiny_arrangement)
        assert solver.optimal_value == exact
