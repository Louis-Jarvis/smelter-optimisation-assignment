from copy import deepcopy

import pytest

from smelter_optimisation.models import Crucible, Pot, Solution
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver
from smelter_optimisation.utils import load_initial_solution


def test_solution_validates_shape_and_identity():
    pots = [Pot(i, 99, 1) for i in range(6)]
    with pytest.raises(ValueError, match="unique"):
        Solution([Crucible(pots[:3]), Crucible([pots[0], *pots[4:]])])
    with pytest.raises(ValueError, match="required number"):
        Solution([Crucible(pots[:3]), Crucible(pots[3:5])])
    with pytest.raises(ValueError, match="expected"):
        Solution([Crucible(pots[:3]), Crucible(pots[3:])], expected_pot_ids=range(7))


def test_solution_and_legacy_inputs_are_not_mutated():
    original = load_initial_solution()
    expected = deepcopy(list(original))
    exposed = original[0]
    exposed.pots[0].index = -1
    assert list(original) == expected
    solver = NextAscentSolver(SwapTwoPotsRule())
    with pytest.warns(UserWarning):
        solver.optimise(original, max_iter=1)
    assert list(original) == expected
    assert solver.best_solution == solver.optimal_solution
    legacy = deepcopy(expected)
    with pytest.warns(UserWarning):
        solver.optimise(legacy, max_iter=0)
    solver.optimal_solution[0].pots[0].index = -1
    assert legacy == expected


def test_public_exports_and_legacy_shapes():
    from smelter_optimisation import Crucible, Pot, Solution, load_initial_solution

    assert len(load_initial_solution()) == 17
    pots = [Pot(i, 99, 1) for i in range(3)]
    solution = Solution([Crucible(pots[:1]), Crucible(pots[1:])], pots_per_crucible=None)
    assert [len(group.pots) for group in solution] == [1, 2]
