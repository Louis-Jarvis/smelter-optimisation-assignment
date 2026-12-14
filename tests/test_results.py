from unittest.mock import patch

import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver


@pytest.fixture
def initial():
    pots = [Pot(i, a, 100 - a) for i, a in enumerate([90, 100, 100, 100, 100, 90])]
    return [Crucible(pots[:3]), Crucible(pots[3:])]


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver])
def test_result_survives_later_run_and_reports_timing(initial, solver_type):
    solver = solver_type(SwapTwoPotsRule(num_crucibles=2))
    with patch("smelter_optimisation.solver.perf_counter", side_effect=[5, 7]):
        with pytest.warns(UserWarning):
            result = solver.optimise(initial, max_iter=1)
    assert result.elapsed_seconds == 2
    assert result.evaluation_count == len(result.history) == 1
    assert result.stopping_reason == "budget_exhausted"
    before = result.best_solution
    with pytest.warns(UserWarning):
        solver.optimise(initial, max_iter=0)
    initial[0].pots[0].index = 99
    assert result.best_solution == before
    assert result.initial_solution[0].pots[0].index == 0


def test_zero_budget_and_restart_accounting(initial):
    solver = RandomRestartSolver(SwapTwoPotsRule(num_crucibles=2), max_restarts=1, seed=2)
    with pytest.warns(UserWarning):
        zero = solver.optimise(initial, max_iter=0)
    assert zero.evaluation_count == 0 and not zero.converged
    assert zero.initial_value == zero.best_value == zero.final_value
    assert len(zero.restart_history) == 1


def test_steepest_acceptance_is_separate_from_candidate_record(initial):
    solver = SteepestAscentSolver(SwapTwoPotsRule(num_crucibles=2))
    with pytest.warns(UserWarning):
        result = solver.optimise(initial, max_iter=10)
    assert all(not r.accepted for r in result.history)
    assert result.accepted_move_count == len(result.acceptance_events)


def test_history_can_be_disabled_without_losing_timing(initial):
    solver = NextAscentSolver(SwapTwoPotsRule(num_crucibles=2))
    with patch("smelter_optimisation.solver.perf_counter", side_effect=[10, 13]):
        with pytest.warns(UserWarning):
            result = solver.optimise(initial, max_iter=1, record_history=False)
    assert result.history == ()
    assert result.evaluation_count == 1
    assert result.elapsed_seconds == 3


def test_restart_start_is_not_charged_and_is_recorded(initial):
    solver = RandomRestartSolver(SwapTwoPotsRule(num_crucibles=2), max_restarts=1, seed=2)
    first, second = initial
    optimal = [Crucible([first[1], first[2], second[0]]), Crucible([first[0], second[1], second[2]])]
    with pytest.warns(UserWarning):
        result = solver.optimise(optimal, max_iter=10)
    assert result.evaluation_count == 10
    assert len(result.history) == 10
    assert len(result.restart_history) == 2
    assert result.restart_history[1].evaluation_at_start == 9
    assert result.history[-1].run_index == 1
    assert not result.restart_history[-1].converged


def test_plot_data_includes_restart_start_events():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from smelter_optimisation.plotting import plot_best_so_far

    result = SimpleNamespace(initial_value=1, history=[SimpleNamespace(evaluation=1, candidate_value=2)],
                             restart_history=[SimpleNamespace(), SimpleNamespace(evaluation_at_start=1, initial_value=3)])
    ax = MagicMock()
    assert plot_best_so_far(result, ax) is ax
    assert ax.step.call_args.args[:2] == ([0, 1, 1], [1, 2, 3])
