from random import Random

import pytest

from smelter_optimisation.evaluation import AdditiveEvaluator
from smelter_optimisation.models import Crucible, Pot, Solution
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.objective import AdditiveObjectiveFunction, QualityObjective
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver
from smelter_optimisation.utils import load_initial_solution, load_quality_tiers


class CountingObjective(AdditiveObjectiveFunction):
    def __init__(self):
        self.calls = 0

    def evaluate_crucible(self, crucible):
        self.calls += 1
        return sum(pot.index for pot in crucible.pots)


def test_cache_scores_two_crucibles_and_updates_only_after_acceptance():
    pots = [Pot(i, 99, 1) for i in range(6)]
    initial = Solution([Crucible(pots[:3]), Crucible(pots[3:])])
    objective = CountingObjective()
    evaluator = AdditiveEvaluator(initial, objective)
    assert objective.calls == 2
    move = next(SwapTwoPotsRule().generate_moves(initial))
    score, changed = evaluator.score(move)
    assert objective.calls == 4
    assert evaluator.solution == initial
    assert score == evaluator.value
    evaluator.accept(move, changed)
    assert objective.calls == 4
    assert evaluator.solution == move.apply(initial)
    assert evaluator.value == score


def test_random_swaps_match_full_scoring():
    rng = Random(7)
    initial = load_initial_solution()
    for objective in (QualityObjective(load_quality_tiers()), CountingObjective()):
        evaluator = AdditiveEvaluator(initial, objective)
        for _ in range(30):
            moves = list(SwapTwoPotsRule().generate_moves(evaluator.solution))
            move = rng.choice(moves)
            value, changed = evaluator.score(move)
            candidate = move.apply(evaluator.solution)
            assert value == pytest.approx(objective.evaluate(candidate))
            evaluator.accept(move, changed)
            assert evaluator.value == pytest.approx(objective.evaluate(candidate))


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
def test_incremental_and_full_search_agree(solver_type):
    initial = load_initial_solution()
    accelerated = solver_type(SwapTwoPotsRule(), incremental=True)
    reference = solver_type(SwapTwoPotsRule(), incremental=False)
    with pytest.warns(UserWarning):
        actual = accelerated.optimise(initial, max_iter=40)
    with pytest.warns(UserWarning):
        expected = reference.optimise(initial, max_iter=40)
    assert actual.history == expected.history
    assert actual.best_solution == expected.best_solution
    assert actual.stopping_reason == expected.stopping_reason


def test_custom_neighbourhood_and_overridden_full_score_use_full_evaluation():
    class NoSwaps(SwapTwoPotsRule):
        def generate_neighbours(self, current_solution):
            return iter(())

    class FullScoreOverride(CountingObjective):
        def evaluate(self, crucibles):
            return 123.0

    initial = load_initial_solution()
    custom_rule = NextAscentSolver(NoSwaps())
    assert custom_rule.optimise(initial, max_iter=1).evaluation_count == 0
    custom_score = NextAscentSolver(SwapTwoPotsRule(), objective=FullScoreOverride())
    with pytest.warns(UserWarning):
        result = custom_score.optimise(initial, max_iter=1)
    assert result.initial_value == result.best_value == 123.0
