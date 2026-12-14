"""Logical data models for the smelting optimisiation problem.

Crucibles are composed of 3 pots - each containing a mix of Aluminium and Iron.
There are 51 pots altogether and these are poured into 17 crucibles.
Most importantly composition of each crucible determines the price that it will fetched.
"""

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Pot:
    """Container representing a a mixture of iron and aluminium ore.
    
    Args:
        index (int): Identifier for the pot.
        alumnium_pct (float): Percentage of aluminium in the ore.
        iron_pct (float): Percentage of iron in the ore.

    Examples:
        >>> from smelter_optimisation.models import Pot
        >>> pot = Pot(index=1, alumnium_pct=25.0, iron_pct=75.0)
        >>> pot.index
        1
        >>> pot.alumnium_pct
        25.0
        >>> pot.iron_pct
        75.0
    """

    index: int
    alumnium_pct: float
    iron_pct: float


@dataclass
class Crucible:
    """Container representing a crucible of 3 pots.

    Args:
        pots (List[Pot]): A list of 3 `Pot` objects.

    Examples:
        >>> from smelter_optimisation.models import Pot, Crucible
        >>> pot1 = Pot(index=1, alumnium_pct=25.0, iron_pct=75.0)
        >>> pot2 = Pot(index=2, alumnium_pct=30.0, iron_pct=70.0)
        >>> pot3 = Pot(index=3, alumnium_pct=20.0, iron_pct=80.0)
        >>> crucible = Crucible(pots=[pot1, pot2, pot3])
        >>> crucible.avg_al
        25.0
    """
    pots: List[Pot]

    @property
    def avg_al(self) -> float:
        """Average Alumnium % of the crucible.

        Returns:
            float: The average aluminum percentage.
        """
        return np.mean([pot.alumnium_pct for pot in self.pots])

    @property
    def avg_fe(self) -> float:
        """Average Iron % of the crucible.
        
        Returns:
            float: The average iron percentage.
        """
        return np.mean([pot.iron_pct for pot in self.pots])

    def __repr__(self) -> str:
        pot_num = [pot.index for pot in self.pots]
        return f"Crucible: p={pot_num}"

    def __getitem__(self, i) -> Pot:
        return self.pots[i]

    def __setitem__(self, i, pot: Pot) -> None:
        self.pots[i] = pot


class Solution:
    """Validated arrangement whose public contents are independent snapshots.

    ``expected_pot_ids`` can be supplied to check completeness against problem data.
    Legacy mutable pots and crucibles are copied at the boundary.
    """

    def __init__(self, crucibles, *, expected_pot_ids=None, pots_per_crucible=None, crucible_sizes=None):
        from copy import deepcopy

        groups = tuple(deepcopy(list(crucibles)))
        if not groups:
            raise ValueError("A solution must contain at least one crucible")
        size = pots_per_crucible if pots_per_crucible is not None else len(groups[0].pots)
        sizes = tuple(crucible_sizes) if crucible_sizes is not None else (size,) * len(groups)
        if len(sizes) != len(groups) or any(n <= 0 for n in sizes) or any(
            len(group.pots) != n for group, n in zip(groups, sizes)
        ):
            raise ValueError("All crucibles must have the required number of pots")
        ids = [pot.index for group in groups for pot in group.pots]
        if len(ids) != len(set(ids)):
            raise ValueError("Pot identifiers must be unique")
        if expected_pot_ids is not None and set(ids) != set(expected_pot_ids):
            raise ValueError("Arrangement does not match the expected pot identifiers")
        self._crucibles = groups

    @property
    def crucibles(self):
        """Return a copy so callers cannot mutate the stored snapshot."""
        from copy import deepcopy

        return deepcopy(self._crucibles)

    def __iter__(self):
        return iter(self.crucibles)

    def __len__(self):
        return len(self._crucibles)

    def __getitem__(self, index):
        return self.crucibles[index]

    def __eq__(self, other):
        if isinstance(other, Solution):
            return self._crucibles == other._crucibles
        if isinstance(other, (list, tuple)):
            return list(self._crucibles) == list(other)
        return NotImplemented
