import numpy as np

from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule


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
