from importlib.metadata import version

from smelter_optimisation.models import Crucible, Pot, Solution
from smelter_optimisation.neighbourhood_rule import SwapMove, SwapTwoPotsRule
from smelter_optimisation.objective import (
    AdditiveObjectiveFunction,
    ObjectiveFunction,
    QualityObjective,
    SquaredProgressObjective,
)
from smelter_optimisation.solver import (
    NextAscentSolver,
    RandomRestartSolver,
    SteepestAscentSolver,
    StoppingReason,
    SweepNextAscentSolver,
)
from smelter_optimisation.utils import load_initial_solution

__version__ = version("smelter_optimisation")

__all__ = [
    "ObjectiveFunction",
    "AdditiveObjectiveFunction",
    "QualityObjective",
    "SquaredProgressObjective",
    "Crucible",
    "Pot",
    "Solution",
    "SwapMove",
    "SwapTwoPotsRule",
    "NextAscentSolver",
    "SteepestAscentSolver",
    "StoppingReason",
    "SweepNextAscentSolver",
    "RandomRestartSolver",
    "load_initial_solution",
]
