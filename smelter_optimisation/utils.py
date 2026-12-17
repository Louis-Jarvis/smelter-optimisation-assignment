"""Utility functions for smelter optimization operations.

This module provides essential utility functions including:

- Loading and handling pot and crucible data from CSV files
- Calculating crucible values based on quality thresholds
- Converting between different data representations
- Displaying a pretty print of the solution

The module works with Pot and Crucible objects, handling their aluminum and iron concentrations
to support optimisation of the smelting process.
"""

from importlib import resources

import pandas as pd

from smelter_optimisation.config import NUM_POTS, POTS_PER_CRUCIBLE
from smelter_optimisation.models import Crucible, Pot, Solution
from smelter_optimisation.objective import QualityObjective


def _get_data_path(filename: str) -> str:
    """Get the path to a data file in the package."""
    with resources.path("smelter_optimisation.data", filename) as path:
        return str(path)


def load_quality_tiers():
    """Load the bundled minimum aluminium, maximum iron and value rows."""
    path = resources.files("smelter_optimisation.data").joinpath("quality.csv")
    with path.open("r", encoding="utf-8") as source:
        table = pd.read_csv(source)
    return list(table[["QualityMinAl", "QualityMaxFe", "QualityValue"]].itertuples(index=False, name=None))


_quality_objective = QualityObjective(load_quality_tiers())


def calc_crucible_value(crucible: Crucible) -> float:
    """Return the historical quality value for one crucible."""
    return _quality_objective.evaluate_crucible(crucible)


def load_initial_solution() -> Solution:
    """Create an initial Crucible arrangement from csv of pots.

    Returns:
        Solution: Validated initial arrangement of all 51 pots.
    """
    initial_solution = pd.read_csv(_get_data_path("initial_solution.csv"))
    pot_al, pot_fe = initial_solution["PotAl"], initial_solution["PotFe"]

    sol = []

    for i in range(0, NUM_POTS, POTS_PER_CRUCIBLE):
        crucible_i = Crucible(
            [
                Pot(i, pot_al[i], pot_fe[i]),
                Pot(i + 1, pot_al[i + 1], pot_fe[i + 1]),
                Pot(i + 2, pot_al[i + 2], pot_fe[i + 2]),
            ]
        )

        sol.append(crucible_i)
    return Solution(sol, expected_pot_ids=range(NUM_POTS), pots_per_crucible=POTS_PER_CRUCIBLE)


def print_solution(solution: list[Crucible]) -> None:
    """Pretty print the solution to the console.

    Args:
        solution (list[Crucible]): the solution to print.

    Examples:
        >>> from smelter_optimisation.utils import print_solution
        >>> from smelter_optimisation.utils import load_initial_solution
        >>> print_solution(load_initial_solution()) # doctest: +SKIP
        Crucible: p=[0, 1, 2]
        Crucible: p=[3, 4, 5]
        Crucible: p=[6, 7, 8]
        ...
        Crucible: p=[45, 46, 47]
        Crucible: p=[48, 49, 50]

    """
    for crucible in solution:
        print(crucible)
