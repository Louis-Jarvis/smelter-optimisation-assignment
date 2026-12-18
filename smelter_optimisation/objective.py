"""Scoring rules for arrangements of crucibles."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from math import isfinite

import numpy as np

from smelter_optimisation.config import TOL
from smelter_optimisation.models import Crucible

# Keep the largest supported arrangement bonus below one cent: 17 * LAMBDA < 0.01.
LAMBDA = 0.0001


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

    def __init__(self, tiers: Iterable[Sequence[float]]) -> None:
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
        # Row zero is the unpaid baseline; only subsequent rows award a price.
        for min_al, max_fe, value in reversed(self._tiers[1:]):
            if crucible.avg_al >= min_al - TOL and crucible.avg_fe <= max_fe + TOL:
                return float(value)
        return 0.0


class SquaredProgressObjective(QualityObjective):
    """Add a bounded squared-progress bonus to the bundled monetary score.

    The bonus is at most ``LAMBDA`` (0.0001) per crucible. Monetary priority
    is guaranteed for up to 17 crucibles when paid values are whole cents.
    The returned search score is not a monetary value.

    Args:
        tiers: Finite rows of (minimum aluminium %, maximum iron %, value),
            ordered from lowest to highest quality. The first row supplies
            the unpaid progress baseline; at least one paid row must follow.

    Raises:
        ValueError: If rows are invalid or unordered, fewer than two rows are
            supplied, or values are not whole cents (within 1e-7 cents).
    """

    def __init__(self, tiers: Iterable[Sequence[float]]) -> None:
        super().__init__(tiers)
        if len(self._tiers) < 2:
            raise ValueError("At least one paid tier and a starting row are required")
        if any(abs(value * 100 - round(value * 100)) > 1e-7 for _, _, value in self._tiers):
            raise ValueError("Tier values must be whole cents")

    def evaluate(self, crucibles: list[Crucible]) -> float:
        """Return the monetary sum plus bounded progress, without mutation.

        Raises:
            ValueError: If the arrangement contains more than 17 crucibles.
        """
        if len(crucibles) > 17:
            raise ValueError("Squared progress supports at most 17 crucibles")
        return super().evaluate(crucibles)

    def evaluate_crucible(self, crucible: Crucible) -> float:
        """Add squared progress towards the next quality tier to its price."""
        price = super().evaluate_crucible(crucible)
        # Row zero is an unpaid baseline when no paid tier qualifies.
        current = 0
        for index, (min_al, max_fe, _) in enumerate(self._tiers[1:], start=1):
            if crucible.avg_al >= min_al - TOL and crucible.avg_fe <= max_fe + TOL:
                current = index
        if current == len(self._tiers) - 1:
            # With no next tier, keep progress complete at the highest tier.
            return price + LAMBDA
        current_al, current_fe, _ = self._tiers[current]
        next_al, next_fe, _ = self._tiers[current + 1]
        # Equal thresholds have no interval to normalise. They are complete
        # only when satisfied, using the same tolerance as paid-tier scoring.
        if next_al == current_al:
            al_progress = float(crucible.avg_al >= next_al - TOL)
        else:
            al_progress = (crucible.avg_al - current_al) / (next_al - current_al)
        if next_fe == current_fe:
            fe_progress = float(crucible.avg_fe <= next_fe + TOL)
        else:
            fe_progress = (current_fe - crucible.avg_fe) / (current_fe - next_fe)
        # Both constraints must progress: the smaller fraction is the bottleneck.
        progress = min(max(al_progress, 0.0), max(fe_progress, 0.0), 1.0)
        return price + LAMBDA * progress**2
