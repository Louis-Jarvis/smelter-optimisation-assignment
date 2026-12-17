from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import NeighbourhoodRule, SwapTwoPotsRule
from smelter_optimisation.objective import QualityObjective
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SweepNextAscentSolver
from smelter_optimisation.utils import load_quality_tiers


@pytest.fixture
def two_crucibles():
    percentages = [90, 100, 100, 100, 100, 90]
    pots = [Pot(index, aluminium, 100 - aluminium) for index, aluminium in enumerate(percentages)]
    return [Crucible(pots[:3]), Crucible(pots[3:])]


@pytest.mark.parametrize("budget", [0, 1, 20])
def test_zero_restarts_matches_next_ascent(two_crucibles, budget):
    rule = SwapTwoPotsRule(num_crucibles=2)
    ascent = NextAscentSolver(rule)
    restart = RandomRestartSolver(rule, max_restarts=0, seed=1)
    if budget < 20:
        for solver in (ascent, restart):
            with pytest.warns(UserWarning, match=rf"Max iterations \({budget}\) reached") as warnings:
                solver.optimise(two_crucibles, max_iter=budget)
            assert len(warnings) == 1
    else:
        ascent.optimise(two_crucibles, max_iter=budget)
        restart.optimise(two_crucibles, max_iter=budget)

    assert restart.restarts_completed == 0
    assert restart.evaluation_count == ascent.evaluation_count
    assert restart.optimal_solution == ascent.optimal_solution
    assert restart.optimal_value == ascent.optimal_value
    assert restart.objective_value_history == ascent.objective_value_history
    assert restart.best_so_far_history == ascent.best_so_far_history
    assert restart.stopping_reason == ascent.stopping_reason
    assert restart.converged == ascent.converged


@pytest.mark.parametrize("budget", [9, 10, 11])
def test_restart_start_scores_do_not_consume_budget(two_crucibles, budget):
    first, second = two_crucibles
    optimal = [Crucible([first[1], first[2], second[0]]), Crucible([first[0], second[1], second[2]])]
    original = deepcopy(optimal)
    rule = SwapTwoPotsRule(num_crucibles=2)
    solver = RandomRestartSolver(rule, max_restarts=1, seed=2)

    with pytest.warns(UserWarning, match=rf"Max iterations \({budget}\) reached") as warnings:
        solver.optimise(optimal, max_iter=budget)

    assert len(warnings) == 1
    assert solver.restarts_completed == (0 if budget == 9 else 1)
    assert solver.evaluation_count == budget
    assert len(solver.objective_value_history) == budget + 1 + solver.restarts_completed
    assert solver.best_so_far_history == pytest.approx([72.56] * (budget + 1 + solver.restarts_completed))
    assert solver.optimal_solution == optimal == original
    assert solver.stopping_reason == "budget_exhausted"
    assert solver.converged is False
    if budget >= 10:
        assert solver.objective_value_history[10] == 0


def test_seeded_restarts_reset_and_preserve_pots_and_crucible_sizes(two_crucibles):
    class NoSwaps(NeighbourhoodRule):
        def __init__(self):
            self.starts = []

        def generate_neighbours(self, current_solution):
            self.starts.append(deepcopy(current_solution))
            return iter(())

    first, second = two_crucibles
    initial = [Crucible(first.pots[:2]), Crucible([first[2], *second.pots])]
    original = deepcopy(initial)
    rule = NoSwaps()
    solver = RandomRestartSolver(rule, max_restarts=2, seed=0)

    solver.optimise(initial, max_iter=3)

    assert solver.restarts_completed == 2
    assert solver.evaluation_count == 0
    assert solver.stopping_reason == "restart_limit"
    assert solver.converged is True
    assert len(rule.starts) == 3
    assert rule.starts[0] == original
    assert rule.starts[1] != original
    for arrangement in rule.starts:
        assert [len(crucible.pots) for crucible in arrangement] == [2, 4]
        assert sorted(pot.index for crucible in arrangement for pot in crucible.pots) == list(range(6))
    previous_starts = rule.starts.copy()
    previous_best = solver.optimal_solution
    previous_history = solver.best_so_far_history
    assert previous_history == pytest.approx([0.0, 72.56, 72.56])

    rule.starts.clear()
    solver.optimise(initial, max_iter=3)

    assert rule.starts == previous_starts
    assert initial == original
    assert solver.restarts_completed == 2
    assert solver.evaluation_count == 0
    assert solver.optimal_solution == previous_best
    assert solver.best_so_far_history == previous_history


def test_all_random_starts_complete_target_and_are_reproducible(two_crucibles):
    class NoMoves(SwapTwoPotsRule):
        def generate_moves(self, current_solution):
            return iter(())

    rule = NoMoves()
    solver = RandomRestartSolver(
        rule,
        seed=4,
        ascent_factory=lambda: SweepNextAscentSolver(rule),
        start_policy="random",
        target_completed=200,
    )
    first = solver.optimise(two_crucibles, max_iter=None)
    assert solver.starts_attempted == solver.completed_ascents == 200
    assert len(first.restart_history) == 200
    assert all(run.converged for run in first.restart_history)
    assert all(
        sorted(p.index for c in run.initial_solution for p in c.pots) == list(range(6)) for run in first.restart_history
    )
    starts = [run.initial_solution for run in first.restart_history]
    assert starts[0] != two_crucibles
    second = solver.optimise(two_crucibles, max_iter=None)
    assert [run.initial_solution for run in second.restart_history] == starts
    assert [run.cumulative_best_value for run in first.restart_history] == sorted(
        run.cumulative_best_value for run in first.restart_history
    )


def test_per_ascent_limit_does_not_count_as_completed(two_crucibles):
    rule = SwapTwoPotsRule(num_crucibles=2)
    solver = RandomRestartSolver(
        rule, ascent_factory=lambda: SweepNextAscentSolver(rule), target_completed=2, max_iter_per_ascent=0
    )
    result = solver.optimise(two_crucibles, max_iter=None)
    assert solver.starts_attempted == 1
    assert solver.completed_ascents == 0
    assert not result.restart_history[0].converged
    assert result.stopping_reason == "per_ascent_limit"


def test_factory_does_not_silently_ignore_an_objective():
    rule = SwapTwoPotsRule()
    with pytest.raises(ValueError, match="factory"):
        RandomRestartSolver(
            rule, objective=QualityObjective(load_quality_tiers()), ascent_factory=lambda: NextAscentSolver(rule)
        )


def test_restart_timing_keeps_child_and_wrapper_durations_separate(two_crucibles):
    class NoSwaps(NeighbourhoodRule):
        def generate_neighbours(self, current_solution):
            return iter(())

    rule = NoSwaps()
    child = NextAscentSolver(rule).optimise(two_crucibles, max_iter=1)
    child = replace(child, elapsed_seconds=0.5)

    class FixedAscent:
        def optimise(self, initial_solution, max_iter, *, record_history):
            return child

    solver = RandomRestartSolver(rule, max_restarts=1, ascent_factory=FixedAscent)
    with patch("smelter_optimisation.solver.perf_counter", side_effect=[10, 11, 12, 13]):
        result = solver.optimise(two_crucibles, max_iter=1)
    assert result.elapsed_seconds == 3
    assert [run.elapsed_seconds for run in result.restart_history] == [0.5, 0.5]
    assert [run.cumulative_elapsed_seconds for run in result.restart_history] == [1, 2]
