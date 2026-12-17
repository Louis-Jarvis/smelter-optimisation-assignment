"""Logical data models for the smelting optimisiation problem.

Crucibles are composed of 3 pots - each containing a mix of Aluminium and Iron.
There are 51 pots altogether and these are poured into 17 crucibles.
Most importantly composition of each crucible determines the price that it will fetched.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import List

import numpy as np

from smelter_optimisation.config import POTS_PER_CRUCIBLE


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
    """A validated arrangement that protects its pots from mutation.

    Args:
        crucibles: Groups of pots to copy into the solution.
        expected_pot_ids: Optional complete set of pot identifiers.
        pots_per_crucible: Required group size; ``None`` accepts legacy shapes.

    Examples:
        >>> pots = [Pot(i, 99, 1) for i in range(3)]
        >>> solution = Solution([Crucible(pots)])
        >>> len(solution)
        1
    """

    def __init__(
        self,
        crucibles: Iterable[Crucible],
        *,
        expected_pot_ids: Iterable[int] | None = None,
        pots_per_crucible: int | None = POTS_PER_CRUCIBLE,
    ):
        groups = tuple(tuple((pot.index, pot.alumnium_pct, pot.iron_pct) for pot in group.pots)
                       for group in crucibles)
        if not groups:
            raise ValueError("A solution must contain at least one crucible")
        if any(not group for group in groups):
            raise ValueError("Crucibles must contain pots")
        if pots_per_crucible is not None and any(len(group) != pots_per_crucible for group in groups):
            raise ValueError("All crucibles must have the required number of pots")
        ids = [pot[0] for group in groups for pot in group]
        if len(ids) != len(set(ids)):
            raise ValueError("Pot identifiers must be unique")
        if expected_pot_ids is not None and set(ids) != set(expected_pot_ids):
            raise ValueError("Arrangement does not match the expected pot identifiers")
        self._crucibles = groups

    def _swapped(self, a: int, i: int, b: int, j: int) -> "Solution":
        """Share unchanged contents after a validated cross-crucible swap."""
        groups = list(self._crucibles)
        left, right = list(groups[a]), list(groups[b])
        left[i], right[j] = right[j], left[i]
        groups[a], groups[b] = tuple(left), tuple(right)
        # The swap preserves the validated pot IDs and group sizes, so reuse the
        # unchanged immutable groups without rebuilding and validating them.
        result = object.__new__(Solution)
        result._crucibles = tuple(groups)
        return result

    @property
    def crucibles(self):
        """Return a copy so callers cannot mutate the stored snapshot."""
        return tuple(Crucible([Pot(*pot) for pot in group]) for group in self._crucibles)

    def __iter__(self):
        return iter(self.crucibles)

    def __len__(self):
        return len(self._crucibles)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.crucibles[index]
        return Crucible([Pot(*pot) for pot in self._crucibles[index]])

    def __eq__(self, other):
        if isinstance(other, Solution):
            return self._crucibles == other._crucibles
        if isinstance(other, (list, tuple)):
            return list(self.crucibles) == list(other)
        return NotImplemented
