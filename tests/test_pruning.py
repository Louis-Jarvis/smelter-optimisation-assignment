import pytest

from smelter_optimisation.models import Crucible, Solution
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.objective import AdditiveObjectiveFunction, ObjectiveFunction, QualityObjective
from smelter_optimisation.solver import SweepNextAscentSolver
from smelter_optimisation.utils import load_initial_solution, load_quality_tiers


def test_pruned_and_full_sweeps_agree_and_reuse_rejections():
    initial = Solution(list(load_initial_solution())[:4])
    full = SweepNextAscentSolver(SwapTwoPotsRule(), prune_rejections=False)
    pruned = SweepNextAscentSolver(SwapTwoPotsRule(), prune_rejections=True)
    expected = full.optimise(initial, max_iter=None)
    actual = pruned.optimise(initial, max_iter=None)
    assert actual.converged and actual.final_solution == expected.final_solution
    assert [event.value for event in actual.acceptance_events] == [event.value for event in expected.acceptance_events]
    assert actual.skipped_move_count > 0
    assert actual.evaluation_count < expected.evaluation_count
    objective = QualityObjective(load_quality_tiers())
    assert all(
        objective.evaluate(neighbour) <= actual.final_value + 1e-6
        for neighbour in SwapTwoPotsRule().generate_neighbours(actual.final_solution)
    )
    again = pruned.optimise(initial, max_iter=None)
    assert again.skipped_move_count == actual.skipped_move_count
    assert again.final_solution == actual.final_solution


def test_pruning_rejects_unsupported_scoring():
    class NonAdditive(ObjectiveFunction):
        def evaluate(self, crucibles):
            return 1

    class Stateful(AdditiveObjectiveFunction):
        def evaluate_crucible(self, crucible: Crucible):
            return 1

    for objective in (NonAdditive(), Stateful()):
        with pytest.raises(ValueError, match="deterministic additive"):
            SweepNextAscentSolver(SwapTwoPotsRule(), objective=objective, prune_rejections=True)
    with pytest.raises(ValueError, match="deterministic additive"):
        SweepNextAscentSolver(SwapTwoPotsRule(), incremental=False, prune_rejections=True)


def test_reconfigured_or_inherited_stateful_objective_cannot_prune():
    class UnconfirmedQuality(QualityObjective):
        pass

    with pytest.raises(ValueError, match="deterministic additive"):
        SweepNextAscentSolver(
            SwapTwoPotsRule(), objective=UnconfirmedQuality(load_quality_tiers()), prune_rejections=True
        )
    solver = SweepNextAscentSolver(SwapTwoPotsRule(), prune_rejections=True)
    solver.objective = UnconfirmedQuality(load_quality_tiers())
    with pytest.raises(ValueError, match="deterministic additive"):
        solver.optimise(load_initial_solution(), max_iter=1)
