"""Generate neighbouring arrangements by swapping pots."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from smelter_optimisation.models import Crucible, Solution


def _size(group):
    return len(group.pots) if isinstance(group, Crucible) else len(group)


@dataclass(frozen=True)
class SwapMove:
    """Describe a swap between two pot positions in different crucibles.

    A move stores positions rather than pots or a resulting arrangement, so it
    can be applied to the current solution whenever the solver considers it.
    The original arrangement is left unchanged.

    Args:
        crucible_a: Index of the first crucible.
        pot_a: Position of the pot within the first crucible.
        crucible_b: Index of the second crucible; must be greater than crucible_a.
        pot_b: Position of the pot within the second crucible.
    """

    crucible_a: int
    pot_a: int
    crucible_b: int
    pot_b: int

    def apply(self, solution):
        """Return the arrangement after applying this swap to the current state."""
        first, second = self.crucible_a, self.crucible_b
        first_pot, second_pot = self.pot_a, self.pot_b
        if first < 0 or first_pot < 0 or second_pot < 0 or first >= second or second >= len(solution):
            raise ValueError("A swap needs two different crucibles and valid pot positions")
        if first_pot >= _size(solution[first]) or second_pot >= _size(solution[second]):
            raise ValueError("A pot position is outside its crucible")
        if isinstance(solution, np.ndarray):
            result = deepcopy(solution) if solution.dtype.hasobject else solution.copy()
            result[first][first_pot], result[second][second_pot] = result[second][second_pot], result[first][first_pot]
            return result
        legacy = not isinstance(solution, Solution)
        current = Solution(solution, pots_per_crucible=None) if legacy else solution
        result = current._swapped(first, first_pot, second, second_pot)
        return list(result) if legacy else result


class NeighbourhoodRule(ABC):
    """Define how a solver obtains candidate arrangements from its current one.

    Implementations yield neighbours in the order in which the solver will
    consider them. The solver decides whether to accept each candidate.
    """

    @abstractmethod
    def generate_neighbours(self, current_solution):
        """Yield arrangements adjacent to the current one."""


class SwapTwoPotsRule(NeighbourhoodRule):
    """Generate swaps between distinct crucibles in a stable order.

    Args:
        num_crucibles: Optional number of leading crucibles to include.
        pots_per_crucible: Optional number of leading pots per crucible to include.
    """

    def __init__(self, num_crucibles: int | None = None, pots_per_crucible: int | None = None) -> None:
        self.num_crucibles = num_crucibles
        self.pots_per_crucible = pots_per_crucible

    def generate_moves(self, solution):
        """Yield each unordered pair of crucibles and pot positions once."""
        count = len(solution) if self.num_crucibles is None else self.num_crucibles
        if count < 0 or count > len(solution):
            raise ValueError("The number of crucibles exceeds the arrangement")
        sizes = [_size(solution[index]) for index in range(count)]
        if self.pots_per_crucible is not None:
            if self.pots_per_crucible < 0 or any(size < self.pots_per_crucible for size in sizes):
                raise ValueError("The number of pots exceeds a crucible")
            sizes = [self.pots_per_crucible] * count
        for first in range(count):
            for second in range(first + 1, count):
                for first_pot in range(sizes[first]):
                    for second_pot in range(sizes[second]):
                        yield SwapMove(first, first_pot, second, second_pot)

    def generate_neighbours(self, current_solution):
        """Yield a fresh arrangement for each swap."""
        legacy = not isinstance(current_solution, (Solution, np.ndarray))
        current = Solution(current_solution, pots_per_crucible=None) if legacy else current_solution
        for move in self.generate_moves(current):
            result = move.apply(current)
            yield list(result) if legacy else result
