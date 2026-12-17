"""Scoring rules for arrangements of crucibles."""

from abc import ABC, abstractmethod
from math import isfinite

import numpy as np

from smelter_optimisation.config import TOL
from smelter_optimisation.models import Crucible


class ObjectiveFunction(ABC):
    """Define how a solver scores a complete arrangement of crucibles.

    Subclasses implement ``evaluate`` and return a finite number. Solvers seek
    larger scores, so the rule can represent any goal expressed that way.
    """

    @abstractmethod
    def evaluate(self, crucibles: list[Crucible]) -> float:
        """Return a finite score for the whole arrangement."""
        raise NotImplementedError


class AdditiveObjectiveFunction(ObjectiveFunction):
    """Define a score that is the sum of separate crucible scores.

    Subclasses implement ``evaluate_crucible``; this class adds those values
    to score the whole arrangement. Use ``ObjectiveFunction`` directly when
    a crucible's score depends on other crucibles.
    """

    @abstractmethod
    def evaluate_crucible(self, crucible: Crucible) -> float:
        """Return the score for one crucible."""
        raise NotImplementedError

    def evaluate(self, crucibles: list[Crucible]) -> float:
        """Return the sum of the crucible scores."""
        return float(np.sum([self.evaluate_crucible(crucible) for crucible in crucibles]))


class QualityObjective(AdditiveObjectiveFunction):
    """Value crucibles using aluminium and iron quality tiers.

    Each tier contains a minimum average aluminium percentage, a maximum
    average iron percentage and a value, in that order. Provide tiers from
    lowest to highest quality: minimum aluminium and value cannot decrease,
    and maximum iron cannot increase. The first row is retained as a sentinel
    and is not paid; a crucible that matches no later row scores zero.

    Args:
        tiers (iterable): Rows of (minimum aluminium, maximum iron, value).
            Values must be finite numbers.
    """

    deterministic = True

    def __init__(self, tiers) -> None:
        self._tiers = tuple(tuple(map(float, row)) for row in tiers)
        if not self._tiers:
            raise ValueError("Quality tiers must contain finite aluminium, iron and value entries")
        for tier in self._tiers:
            if len(tier) != 3 or not all(isfinite(value) for value in tier):
                raise ValueError("Quality tiers must contain finite aluminium, iron and value entries")
        for previous, current in zip(self._tiers, self._tiers[1:], strict=False):
            previous_al, previous_fe, previous_value = previous
            min_al, max_fe, value = current
            if min_al < previous_al or max_fe > previous_fe or value < previous_value:
                raise ValueError("Quality tiers must be ordered from lowest to highest quality")

    def evaluate_crucible(self, crucible: Crucible) -> float:
        """Return the value of the highest qualifying paid tier."""
        # The first row retains its historical sentinel treatment pending confirmation.
        for min_al, max_fe, value in reversed(self._tiers[1:]):
            if crucible.avg_al >= min_al - TOL and crucible.avg_fe <= max_fe + TOL:
                return float(value)
        return 0.0
