from copy import deepcopy

import numpy as np
import pytest

from smelter_optimisation.models import Pot
from smelter_optimisation.neighbourhood_rule import SwapMove, SwapTwoPotsRule
from smelter_optimisation.utils import load_initial_solution
from smelter_optimisation.solver import NextAscentSolver


def test_generate_neighbours_swaps_every_pair_of_pots_between_crucibles():
    current_solution = np.array([[0, 1, 2], [3, 4, 5]])
    rule = SwapTwoPotsRule(num_crucibles=2, pots_per_crucible=3)

    neighbours = list(rule.generate_neighbours(current_solution))

    expected = [
        [[3, 1, 2], [0, 4, 5]],
        [[4, 1, 2], [3, 0, 5]],
        [[5, 1, 2], [3, 4, 0]],
        [[0, 3, 2], [1, 4, 5]],
        [[0, 4, 2], [3, 1, 5]],
        [[0, 5, 2], [3, 4, 1]],
        [[0, 1, 3], [2, 4, 5]],
        [[0, 1, 4], [3, 2, 5]],
        [[0, 1, 5], [3, 4, 2]],
    ]
    np.testing.assert_array_equal(current_solution, [[0, 1, 2], [3, 4, 5]])
    for neighbour in neighbours:
        assert sorted(neighbour.ravel()) == [0, 1, 2, 3, 4, 5]
    assert sorted(neighbour.tolist() for neighbour in neighbours) == sorted(expected)


def test_moves_cover_full_shape_and_share_only_unchanged_groups():
    initial = load_initial_solution()
    rule = SwapTwoPotsRule()
    moves = list(rule.generate_moves(initial))
    assert len(moves) == len(set(moves)) == 1224
    assert moves[0] == SwapMove(0, 0, 1, 0)
    changed = moves[0].apply(initial)
    assert changed._crucibles[2] is initial._crucibles[2]
    assert changed._crucibles[0] is not initial._crucibles[0]
    assert [p.index for c in initial for p in c.pots] == list(range(51))
    assert sorted(p.index for c in changed for p in c.pots) == list(range(51))
    exposed = changed[2]
    exposed.pots[0].index = -1
    assert initial[2].pots[0].index == changed[2].pots[0].index == 6


def test_moves_apply_to_current_solution_and_reject_invalid_positions():
    values = np.array([[0, 1, 2], [3, 4, 5]])
    move = SwapMove(0, 0, 1, 0)
    changed = move.apply(values)
    assert move.apply(changed).tolist() == values.tolist()
    with pytest.raises(ValueError):
        SwapMove(0, 0, 0, 1).apply(values)
    with pytest.raises(ValueError):
        SwapMove(0, -1, 1, 0).apply(values)


def test_object_array_neighbours_do_not_share_mutable_pots():
    pots = np.array([[Pot(i, 99, 1) for i in range(3)], [Pot(i, 99, 1) for i in range(3, 6)]], dtype=object)
    neighbour = SwapMove(0, 0, 1, 0).apply(pots)
    neighbour[1, 0].index = 99
    assert pots[0, 0].index == 0


def test_all_moves_match_a_simple_reference():
    solution = load_initial_solution()
    groups = [[pot.index for pot in crucible.pots] for crucible in solution]
    for move, candidate in zip(SwapTwoPotsRule().generate_moves(solution),
                               SwapTwoPotsRule().generate_neighbours(solution)):
        expected = [row.copy() for row in groups]
        a, i, b, j = move.crucible_a, move.pot_a, move.crucible_b, move.pot_b
        expected[a][i], expected[b][j] = expected[b][j], expected[a][i]
        assert [[pot.index for pot in c.pots] for c in candidate] == expected


def test_search_order_matches_original_swap_generator():
    class OriginalRule:
        def generate_neighbours(self, current):
            for a in range(len(current)):
                for b in range(a + 1, len(current)):
                    for i in range(len(current[a].pots)):
                        for j in range(len(current[b].pots)):
                            neighbour = deepcopy(current)
                            neighbour[a][i], neighbour[b][j] = neighbour[b][j], neighbour[a][i]
                            yield neighbour

    initial = load_initial_solution()
    reference = NextAscentSolver(OriginalRule())
    updated = NextAscentSolver(SwapTwoPotsRule())
    with pytest.warns(UserWarning):
        old_result = reference.optimise(initial, max_iter=50)
    with pytest.warns(UserWarning):
        new_result = updated.optimise(initial, max_iter=50)
    assert new_result.history == old_result.history
    assert new_result.best_solution == old_result.best_solution
