"""Scoring rules for arrangements of crucibles."""

from abc import ABC, abstractmethod
from importlib import resources
from math import isfinite

import numpy as np
import pandas as pd

from smelter_optimisation.config import TOL
from smelter_optimisation.models import Crucible


class ObjectiveFunction(ABC):
    """Score an arrangement; larger values are better."""

    @abstractmethod
    def evaluate(self, crucibles: list[Crucible]) -> float:
        """Return a finite score for the whole arrangement."""


class AdditiveObjectiveFunction(ObjectiveFunction):
    """Score an arrangement by adding independent crucible scores."""

    @abstractmethod
    def evaluate_crucible(self, crucible: Crucible) -> float:
        """Return the score for one crucible."""

    def evaluate(self, crucibles: list[Crucible]) -> float:
        """Return the sum of the crucible scores."""
        return float(np.sum([self.evaluate_crucible(crucible) for crucible in crucibles]))


class QualityObjective(AdditiveObjectiveFunction):
    """Apply the bundled quality thresholds and prices to each crucible."""

    deterministic = True

    def __init__(self, tiers=None) -> None:
        if tiers is None:
            path = resources.files("smelter_optimisation.data").joinpath("quality.csv")
            with path.open("r", encoding="utf-8") as source:
                table = pd.read_csv(source)
            tiers = table[["QualityMinAl", "QualityMaxFe", "QualityValue"]].itertuples(index=False, name=None)
        self._tiers = tuple(tuple(map(float, row)) for row in tiers)
        if not self._tiers or any(len(row) != 3 or not all(map(isfinite, row)) for row in self._tiers):
            raise ValueError("Quality tiers must contain finite aluminium, iron and value entries")
        for previous, current in zip(self._tiers, self._tiers[1:]):
            if current[0] < previous[0] or current[1] > previous[1] or current[2] < previous[2]:
                raise ValueError("Quality tiers must be ordered from lowest to highest quality")

    def evaluate_crucible(self, crucible: Crucible) -> float:
        """Return the value of the highest qualifying paid tier."""
        # The first row retains its historical sentinel treatment pending confirmation.
        for min_al, max_fe, value in reversed(self._tiers[1:]):
            if crucible.avg_al >= min_al - TOL and crucible.avg_fe <= max_fe + TOL:
                return float(value)
        return 0.0
