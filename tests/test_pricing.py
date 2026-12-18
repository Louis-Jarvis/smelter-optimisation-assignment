import numpy as np
import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.utils import calc_crucible_value


@pytest.mark.parametrize(
    ("aluminium", "iron", "expected_value"),
    [
        (99.90, 0.30, 72.56),
        (99.89, 0.30, 68.21),
        (99.90, 0.31, 68.21),
        (94.99, 1.00, 0.00),
    ],
)
def test_crucible_value_at_quality_boundaries(aluminium, iron, expected_value):
    crucible = Crucible([Pot(index, aluminium, iron) for index in range(3)])

    assert calc_crucible_value(crucible) == pytest.approx(expected_value)


def test_current_value_when_only_lowest_row_qualifies():
    # Characterise the existing result pending confirmation from the assignment.
    crucible = Crucible([Pot(index, 98.0, 1.0) for index in range(3)])

    assert calc_crucible_value(crucible) == 0.0


@pytest.mark.parametrize(
    ("limit", "expected_value"),
    [(None, 72.56), (6, -2396.48), (7, -1161.96), (8, 72.56), (11, 72.56)],
)
@pytest.mark.parametrize("indices", [(1, 5, 9), (9, 1, 5), (21, 25, 29)])
def test_spread_penalty_uses_excess_of_pot_identifiers(limit, expected_value, indices):
    crucible = Crucible([Pot(index, 100.0, 0.0) for index in indices])

    assert calc_crucible_value(crucible, max_spread=limit) == pytest.approx(expected_value)


def test_spread_penalty_applies_to_zero_value_crucible():
    crucible = Crucible([Pot(index, 90.0, 10.0) for index in (1, 5, 9)])

    assert calc_crucible_value(crucible) == 0.0
    assert calc_crucible_value(crucible, max_spread=6) == pytest.approx(-2469.04)


@pytest.mark.parametrize("invalid", [-1, 1.5, 2.0, True, False, "6"])
def test_invalid_spread_limit(invalid):
    crucible = Crucible([Pot(index, 100.0, 0.0) for index in range(3)])

    with pytest.raises(ValueError, match="max_spread"):
        calc_crucible_value(crucible, max_spread=invalid)


def test_unsigned_integer_spread_limit_above_crucible_spread():
    crucible = Crucible([Pot(index, 100.0, 0.0) for index in (1, 5, 9)])

    assert calc_crucible_value(crucible, max_spread=np.uint64(11)) == pytest.approx(72.56)
