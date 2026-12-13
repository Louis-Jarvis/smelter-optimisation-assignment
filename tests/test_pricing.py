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
