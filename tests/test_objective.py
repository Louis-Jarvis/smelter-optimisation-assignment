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

    assert objective.evaluate_crucible(crucible(99.10, 0.80)) == pytest.approx(21.25 + 0.0001 * 0.25, rel=0, abs=1e-10)
    assert objective.evaluate_crucible(crucible(99.90, 0.30)) == pytest.approx(72.56 + 0.0001, rel=0, abs=1e-10)
    assert objective.evaluate_crucible(crucible(95, 5)) == 0
    assert objective.evaluate_crucible(crucible(99.55, 0.515)) == pytest.approx(48.71 + 0.0001 / 9, rel=0, abs=1e-10)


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


@pytest.mark.parametrize(
    ("tiers", "aluminium", "iron", "expected_progress"),
    [
        ([(95, 5, 0), (95, 4, 1)], 94, 4.5, 0),
        ([(95, 5, 0), (96, 5, 1)], 95.5, 6, 0),
        ([(95, 5, 0), (95, 4, 1)], 95, 4.5, 0.5),
        ([(95, 5, 0), (96, 5, 1)], 95.5, 5, 0.5),
        ([(95, 5, 0), (95, 4, 1)], 95 - 0.5e-6, 4.5, 0.5),
        ([(95, 5, 0), (95, 4, 1)], 95 - 2e-6, 4.5, 0),
        ([(95, 5, 0), (96, 5, 1)], 95.5, 5 + 0.5e-6, 0.5),
        ([(95, 5, 0), (96, 5, 1)], 95.5, 5 + 2e-6, 0),
    ],
)
def test_equal_threshold_progress_requires_satisfied_constraint(tiers, aluminium, iron, expected_progress):
    crucible = Crucible([Pot(i, aluminium, iron) for i in range(3)])
    score = SquaredProgressObjective(tiers).evaluate([crucible])
    assert score == pytest.approx(0.0001 * expected_progress**2, rel=0, abs=1e-10)


@pytest.mark.parametrize(
    ("aluminium", "iron", "expected_score"),
    [
        (94, 6, 0),
        (95, 5, 0),
        (95.5, 4.5, 0.000025),
        (96, 4, 1.0001),
        (96 - 0.5e-6, 4 + 0.5e-6, 1.0001),
        (96 - 2e-6, 4, 0.0001 * (1 - 2e-6) ** 2),
        (96, 4 + 2e-6, 0.0001 * (1 - 2e-6) ** 2),
    ],
)
def test_squared_progress_unpaid_and_highest_tier_boundaries(aluminium, iron, expected_score):
    objective = SquaredProgressObjective([(95, 5, 0), (96, 4, 1)])
    crucible = Crucible([Pot(i, aluminium, iron) for i in range(3)])
    assert objective.evaluate([crucible]) == pytest.approx(expected_score, rel=0, abs=1e-10)


def test_squared_progress_accepts_seventeen_crucibles():
    objective = SquaredProgressObjective([(95, 5, 0), (96, 4, 1)])
    crucibles = [Crucible([Pot(i, 96, 4) for i in range(start, start + 3)]) for start in range(0, 51, 3)]
    assert objective.evaluate(crucibles) == pytest.approx(17.0017, rel=0, abs=1e-10)


@pytest.mark.parametrize(
    ("tiers", "message"),
    [
        ([(95, 5, 0)], "paid tier"),
        ([(95, 5, 0), (96, 4, 1.001)], "whole cents"),
    ],
)
def test_squared_progress_rejects_unsupported_tiers(tiers, message):
    with pytest.raises(ValueError, match=message):
        SquaredProgressObjective(tiers)


def test_one_cent_improvement_outweighs_bonus_across_seventeen_crucibles():
    objective = SquaredProgressObjective([(95, 5, 0), (96, 4, 1), (97, 3, 1.01), (98, 2, 2)])
    # Just below the next tier: almost the maximum bonus on all 17 crucibles.
    lower_revenue = [Crucible([Pot(i, 97 - 2e-6, 3) for i in range(3)]) for _ in range(17)]
    # One extra cent of revenue, with progress reset to zero on every crucible.
    higher_revenue = [Crucible([Pot(i, 96, 4) for i in range(3)]) for _ in range(16)]
    higher_revenue.append(Crucible([Pot(i, 97, 3) for i in range(3)]))
    assert objective.evaluate(lower_revenue) < 17.0017
    assert objective.evaluate(higher_revenue) == pytest.approx(17.01, rel=0, abs=1e-10)
    assert objective.evaluate(higher_revenue) > objective.evaluate(lower_revenue)
