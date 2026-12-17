"""Run-local scoring of swaps for additive objectives."""

import numpy as np

from smelter_optimisation.models import Solution
from smelter_optimisation.neighbourhood_rule import SwapMove
from smelter_optimisation.objective import AdditiveObjectiveFunction


class AdditiveEvaluator:
    """Remember the current crucible scores during one search."""

    def __init__(self, solution: Solution, objective: AdditiveObjectiveFunction) -> None:
        self.solution = solution
        self.objective = objective
        self.values = [objective.evaluate_crucible(crucible) for crucible in solution]

    @property
    def value(self) -> float:
        """Sum in the same order as a full objective evaluation."""
        return float(np.sum(self.values))

    def score(self, move: SwapMove):
        """Score the two changed crucibles without changing the current state."""
        first_crucible = self.solution[move.crucible_a]
        second_crucible = self.solution[move.crucible_b]
        first_pot = move.pot_a
        second_pot = move.pot_b
        first_crucible[first_pot], second_crucible[second_pot] = (
            second_crucible[second_pot],
            first_crucible[first_pot],
        )
        changed = (self.objective.evaluate_crucible(first_crucible), self.objective.evaluate_crucible(second_crucible))
        values = self.values.copy()
        values[move.crucible_a], values[move.crucible_b] = changed
        return float(np.sum(values)), changed

    def accept(self, move: SwapMove, changed) -> None:
        """Apply a scored swap and update only the affected cached values."""
        self.solution = move.apply(self.solution)
        self.values[move.crucible_a], self.values[move.crucible_b] = changed
