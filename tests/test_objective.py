import math

import numpy as np
import pytest

from smelter_optimisation import ObjectiveFunction, QualityObjective, SquaredProgressObjective
from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver, RandomRestartSolver, SteepestAscentSolver
from smelter_optimisation.utils import calc_crucible_value, load_initial_solution, load_quality_tiers


class FirstPotObjective(ObjectiveFunction):
    """Score only the index of the first pot to exercise whole-arrangement rules."""

    def evaluate(self, crucibles):
        return float(crucibles[0].pots[0].index)


def test_default_quality_matches_existing_scoring():
    solution = load_initial_solution()
    objective = QualityObjective(load_quality_tiers())
    assert objective.evaluate(solution) == pytest.approx(sum(map(calc_crucible_value, solution)))
    assert objective.evaluate(solution) == pytest.approx(736.25)


@pytest.mark.parametrize("solver_type", [NextAscentSolver, SteepestAscentSolver, RandomRestartSolver])
def test_each_solver_accepts_a_non_additive_objective(solver_type):
    pots = [Pot(i, 99, 1) for i in range(6)]
    start = [Crucible(pots[:3]), Crucible(pots[3:])]
    solver = solver_type(SwapTwoPotsRule(num_crucibles=2), objective=FirstPotObjective())
    with pytest.warns(UserWarning):
        result = solver.optimise(start, max_iter=1)
    assert result.initial_value == 0
    assert result.best_value == 3


def test_non_finite_scores_are_rejected():
    class InvalidObjective(ObjectiveFunction):
        def evaluate(self, crucibles):
            return math.nan

    solver = NextAscentSolver(SwapTwoPotsRule(), objective=InvalidObjective())
    with pytest.raises(ValueError, match="finite"):
        solver.optimise(load_initial_solution(), max_iter=0)


def test_quality_tiers_obey_thresholds_and_order():
    objective = QualityObjective([(95, 5, 10), (99, 1, 20), (99.9, 0.3, 30)])

    def value(aluminium, iron):
        return objective.evaluate_crucible(Crucible([Pot(i, aluminium, iron) for i in range(3)]))

    assert value(99.9, 0.3) == 30
    assert value(99.9, 0.31) == 20
    assert value(98, 1) == 0
    with pytest.raises(ValueError, match="ordered"):
        QualityObjective([(95, 5, 10), (94, 1, 20)])
    with pytest.raises(ValueError, match="finite"):
        QualityObjective([(95, 5, float("nan"))])


def test_default_trace_matches_original_full_scoring():
    class OriginalScoring(ObjectiveFunction):
        def evaluate(self, crucibles):
            return np.sum([calc_crucible_value(crucible) for crucible in crucibles])

    initial = load_initial_solution()
    default = NextAscentSolver(SwapTwoPotsRule())
    reference = NextAscentSolver(SwapTwoPotsRule(), objective=OriginalScoring())
    with pytest.warns(UserWarning):
        first = default.optimise(initial, max_iter=50)
    with pytest.warns(UserWarning):
        second = reference.optimise(initial, max_iter=50)
    assert first.history == second.history
    assert first.best_solution == second.best_solution


def test_squared_progress_quality_tiers():
    objective = SquaredProgressObjective(load_quality_tiers())

    def crucible(aluminium, iron):
        return Crucible([Pot(i, aluminium, iron) for i in range(3)])

    assert objective.evaluate_crucible(crucible(99.10, 0.80)) == pytest.approx(21.25 + 0.0001 * 0.25)
    assert objective.evaluate_crucible(crucible(99.90, 0.30)) == pytest.approx(72.56 + 0.0001)
    assert objective.evaluate_crucible(crucible(95, 5)) == 0
    assert objective.evaluate_crucible(crucible(99.55, 0.515)) == pytest.approx(48.71 + 0.0001 / 9)


def test_squared_progress_preserves_monetary_priority_and_rewards_concentration():
    tiers = load_quality_tiers()
    objective = SquaredProgressObjective(tiers)

    def group(start, aluminium, iron):
        return Crucible([Pot(i, aluminium, iron) for i in range(start, start + 3)])

    balanced = [group(0, 99.55, 0.515), group(3, 99.55, 0.515)]
    concentrated = [group(0, 99.60, 0.505), group(3, 99.50, 0.525)]
    higher_value = [group(0, 99.65, 0.50), group(3, 99.50, 0.53)]
    monetary = QualityObjective(tiers)
    assert monetary.evaluate(balanced) == monetary.evaluate(concentrated)
    assert objective.evaluate(concentrated) > objective.evaluate(balanced)
    assert monetary.evaluate(higher_value) > monetary.evaluate(concentrated)
    assert objective.evaluate(higher_value) > objective.evaluate(concentrated)
    with pytest.raises(ValueError, match="17"):
        objective.evaluate(balanced * 9)
