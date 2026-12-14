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
        a, i, b, j = move.crucible_a, move.pot_a, move.crucible_b, move.pot_b
        left, right = self.solution[a], self.solution[b]
        left[i], right[j] = right[j], left[i]
        changed = (self.objective.evaluate_crucible(left), self.objective.evaluate_crucible(right))
        values = self.values.copy()
        values[a], values[b] = changed
        return float(np.sum(values)), changed

    def accept(self, move: SwapMove, changed) -> None:
        """Apply a scored swap and update only the affected cached values."""
        self.solution = move.apply(self.solution)
        self.values[move.crucible_a], self.values[move.crucible_b] = changed
