import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.objective import AdditiveObjectiveFunction, ObjectiveFunction
from smelter_optimisation.solver import SweepNextAscentSolver
from smelter_optimisation.utils import load_initial_solution


class FirstPosition(ObjectiveFunction):
    def evaluate(self, crucibles):
        return float(crucibles[0].pots[0].index * 10)


class ConstantValue(AdditiveObjectiveFunction):
    def evaluate_crucible(self, crucible):
        return 1.0


def test_sweep_continues_with_the_next_move_on_the_updated_arrangement():
    pots = [Pot(i, 99, 1) for i in range(6)]
    solver = SweepNextAscentSolver(SwapTwoPotsRule(), objective=FirstPosition())
    with pytest.warns(UserWarning):
        result = solver.optimise([Crucible(pots[:3]), Crucible(pots[3:])], max_iter=2)
    assert [record.candidate_value for record in result.history] == [30, 40]
    assert result.accepted_move_count == 2
    assert result.final_solution[0].pots[0].index == 4
    assert not result.converged


def test_complete_unchanged_sweep_proves_local_optimum_at_the_limit():
    solver = SweepNextAscentSolver(SwapTwoPotsRule(), objective=ConstantValue())
    result = solver.optimise(load_initial_solution(), max_iter=1224)
    assert result.evaluation_count == 1224
    assert result.converged and result.stopping_reason == "local_optimum"
    assert result.accepted_move_count == 0


def test_unlimited_sweep_result_has_no_improving_neighbour():
    pots = [Pot(i, 99, 1) for i in range(6)]
    objective = FirstPosition()
    solver = SweepNextAscentSolver(SwapTwoPotsRule(), objective=objective)
    result = solver.optimise([Crucible(pots[:3]), Crucible(pots[3:])], max_iter=None)
    assert result.converged
    assert all(
        objective.evaluate(n) <= result.final_value
        for n in SwapTwoPotsRule().generate_neighbours(result.final_solution)
    )


def test_sweep_cached_and_full_scores_match():
    initial = load_initial_solution()
    accelerated = SweepNextAscentSolver(SwapTwoPotsRule(), incremental=True)
    reference = SweepNextAscentSolver(SwapTwoPotsRule(), incremental=False)
    with pytest.warns(UserWarning):
        actual = accelerated.optimise(initial, max_iter=30)
    with pytest.warns(UserWarning):
        expected = reference.optimise(initial, max_iter=30)
    assert actual.history == expected.history
    assert actual.final_solution == expected.final_solution
