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
    """A swap between two pot positions in different crucibles."""

    crucible_a: int
    pot_a: int
    crucible_b: int
    pot_b: int

    def apply(self, solution):
        """Return the arrangement after applying this swap to the current state."""
        a, i, b, j = self.crucible_a, self.pot_a, self.crucible_b, self.pot_b
        if a < 0 or i < 0 or j < 0 or a >= b or b >= len(solution):
            raise ValueError("A swap needs two different crucibles and valid pot positions")
        if i >= _size(solution[a]) or j >= _size(solution[b]):
            raise ValueError("A pot position is outside its crucible")
        if isinstance(solution, np.ndarray):
            result = deepcopy(solution) if solution.dtype.hasobject else solution.copy()
            result[a][i], result[b][j] = result[b][j], result[a][i]
            return result
        legacy = not isinstance(solution, Solution)
        current = Solution(solution, pots_per_crucible=None) if legacy else solution
        result = current._swapped(a, i, b, j)
        return list(result) if legacy else result


class NeighbourhoodRule(ABC):
    """Interface to generate neighbouring solutions."""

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
        for a in range(count):
            for b in range(a + 1, count):
                for i in range(sizes[a]):
                    for j in range(sizes[b]):
                        yield SwapMove(a, i, b, j)

    def generate_neighbours(self, current_solution):
        """Yield a fresh arrangement for each swap."""
        legacy = not isinstance(current_solution, (Solution, np.ndarray))
        current = Solution(current_solution, pots_per_crucible=None) if legacy else current_solution
        for move in self.generate_moves(current):
            result = move.apply(current)
            yield list(result) if legacy else result
