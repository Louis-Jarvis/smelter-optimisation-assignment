"""Hill-climbing heuristics for smelter optimisation."""

import logging
import warnings
from abc import ABC, abstractmethod
from itertools import islice
from random import Random

import numpy as np

from smelter_optimisation.config import TOL
from smelter_optimisation.models import Crucible
from smelter_optimisation.neighbourhood_rule import NeighbourhoodRule
from smelter_optimisation.utils import calc_crucible_value, validate_max_spread

logger = logging.getLogger(__name__)


def _calc_delta_fx(x0, x_new, c1, c2, *, max_spread: int | None = None) -> float:
    # since the solution is additive we can calculate the change in
    delta_1 = calc_crucible_value(x_new[c1], max_spread=max_spread) - calc_crucible_value(x0[c1], max_spread=max_spread)
    delta_2 = calc_crucible_value(x_new[c2], max_spread=max_spread) - calc_crucible_value(x0[c2], max_spread=max_spread)
    return delta_1 + delta_2


class SmeltingOptimisationSolver(ABC):
    """Smelter optimisation problem solver heuristic."""

    @abstractmethod
    def optimise(self, initial_solution: list[Crucible]):
        pass

    @abstractmethod
    def plot_objective(self):
        pass


def _calculate_objective_value(crucibles: list[Crucible], max_spread: int | None = None) -> float:
    return np.sum([calc_crucible_value(crucible, max_spread=max_spread) for crucible in crucibles])


class _SolverWithResults(SmeltingOptimisationSolver):
    """Store and expose search results for the current run."""

    def __init__(self, max_spread: int | None = None) -> None:
        validate_max_spread(max_spread)
        self._max_spread = max_spread
        self._reset_results()

    def _reset_results(self) -> None:
        self.converged = False
        self.stopping_reason: str | None = None
        self.objective_value_history: list[float] = []
        self._num_iter = 0
        self._best_solution: list[Crucible] | None = None
        self._best_value: float | None = None

    @property
    def evaluation_count(self) -> int:
        """Number of candidates evaluated in the current run."""
        return self._num_iter

    @property
    def best_so_far_history(self) -> tuple[float, ...]:
        """Best score after each evaluation, including the starting score at zero."""
        return tuple(np.maximum.accumulate(self.objective_value_history))

    @property
    def optimal_solution(self) -> list[Crucible]:
        """The current best solution found by the solver.

        Returns:
            list[Crucible]: The optimal arrangement of crucibles.

        Raises:
            ValueError: If no solution has been found yet.

        Examples:
            >>> solver.optimal_solution  # doctest:+SKIP
            [Crucible: p=[0, 1, 2], Crucible: p=[3, 4, 5], ...]
        """
        if self._best_solution is None:
            raise ValueError("No solution found. Please run the solver first.")
        return self._best_solution

    @property
    def optimal_value(self) -> float:
        """The objective value of the current best solution (penalized if spread is enabled).

        Returns:
            float: The objective value of the optimal solution.

        Raises:
            ValueError: If no solution has been found yet.

        Examples:
            >>> solver.optimal_value  # doctest:+SKIP
            810.0
        """
        if self._best_value is None:
            raise ValueError("No solution found. Please run the solver first.")
        return self._best_value

    def plot_objective(self) -> None:
        """Plot best-so-far value against the number of candidate evaluations."""
        # Defer importing the graphical backend until explicitly plotting.
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

        ax.plot(self.best_so_far_history)

        label = "value" if self._max_spread is None else "penalized score"
        ax.set(xlabel="Candidate evaluations", ylabel=f"Best {label} found")

        plt.show()


class _AscentSolver(_SolverWithResults):
    """Share evaluation accounting and run state between swap strategies."""

    _first_improvement = False

    def __init__(
        self,
        neighbourhood: NeighbourhoodRule,
        verbose: bool = False,
        *,
        max_spread: int | None = None,
    ) -> None:
        self.neighbourhood_rule = neighbourhood
        self.verbose = verbose
        super().__init__(max_spread)

    def optimise(self, initial_solution: list[Crucible], max_iter: int = 5000) -> None:
        """Find an improved arrangement within the candidate evaluation budget.

        Args:
            initial_solution (list[Crucible]): an initial array of crucibles.
            max_iter (int, optional): maximum number of candidate evaluations. Defaults to 5000.

        Examples:
            >>> from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
            >>> from smelter_optimisation.solver import NextAscentSolver
            >>> from smelter_optimisation.utils import load_initial_solution
            >>>
            >>> xi = load_initial_solution()
            >>> solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule(), verbose=True)
            >>> solver.optimise(xi, max_iter=500)
        """
        self._climb(initial_solution, max_iter)
        if self.stopping_reason == "budget_exhausted":
            warnings.warn(f"Max iterations ({max_iter}) reached.", stacklevel=1)

    def _climb(self, initial_solution: list[Crucible], max_iter: int) -> None:
        self._reset_results()
        # Initial and candidate arrangements share the penalized objective.
        active_solution = self._best_solution = initial_solution
        active_value = best_value = self._best_value = _calculate_objective_value(initial_solution, self._max_spread)
        self.objective_value_history = [active_value]

        while self._num_iter < max_iter:
            logger.info("New neighbourhood")
            move = None
            move_value = active_value
            for neighbour in self.neighbourhood_rule.generate_neighbours(active_solution):
                if self._num_iter >= max_iter:
                    move = None
                    break

                value = _calculate_objective_value(neighbour, self._max_spread)
                self._num_iter += 1
                self.objective_value_history.append(value)

                if value > best_value:
                    self._best_solution = neighbour
                    best_value = self._best_value = value

                if value - active_value > TOL and value > move_value:
                    move = neighbour
                    move_value = value
                    if self._first_improvement:
                        break
            else:
                if move is None:
                    self.converged = True
                    self.stopping_reason = "local_optimum"
                    logger.info("Converged")
                    return

            if move is None:
                break
            if self.verbose:
                logger.info("Accept Swap: current best fx: %.4f", move_value)
            active_solution, active_value = move, move_value

        self.stopping_reason = "budget_exhausted"


class NextAscentSolver(_AscentSolver):
    """Take the first improving swap and start a new scan.

    Args:
        neighbourhood: Rule to generate neighbouring arrangements.
        verbose: Log accepted swaps when true.
        max_spread: Optional inclusive limit used to penalize excess spread.

    Attributes:
        stopping_reason: "local_optimum" after a complete scan without improvement,
            "budget_exhausted" when the limit prevents further scoring, or None before a run.
    """

    _first_improvement = True


class SteepestAscentSolver(_AscentSolver):
    """Scan every swap, then take the best improvement, keeping the first tie.

    Args:
        neighbourhood: Rule to generate neighbouring arrangements.
        verbose: Log accepted swaps when true.
        max_spread: Optional inclusive limit used to penalize excess spread.
    """


class RandomRestartSolver(_SolverWithResults):
    """Run next ascent from the initial arrangement and additional shuffled starts.

    Args:
        neighbourhood: Rule to generate neighbouring arrangements.
        max_restarts: Maximum number of additional starts.
        seed: Seed reset at the start of each optimisation.
        verbose: Log accepted swaps when true.
        max_spread: Optional inclusive limit used to penalize excess spread.

    Attributes:
        restarts_completed: Number of additional starts scored.
        stopping_reason: "restart_limit" when all allowed starts converge,
            "budget_exhausted" when the budget ends the search, or the next-ascent
            stopping reason when zero restarts are allowed.
    """

    def __init__(
        self,
        neighbourhood: NeighbourhoodRule,
        max_restarts: int = 3,
        seed: int | None = None,
        verbose: bool = False,
        *,
        max_spread: int | None = None,
    ) -> None:
        super().__init__(max_spread)
        # The delegated search scores every start with the same spread limit.
        self._ascent = NextAscentSolver(neighbourhood, verbose, max_spread=max_spread)
        self.max_restarts = max_restarts
        self.seed = seed
        self.restarts_completed = 0

    def optimise(self, initial_solution: list[Crucible], max_iter: int = 5000) -> None:
        """Find the best arrangement within the shared evaluation budget."""
        self._reset_results()
        self.restarts_completed = 0
        rng = Random(self.seed)
        start = initial_solution
        remaining = max_iter

        while True:
            self._ascent._climb(start, remaining)

            self._num_iter += self._ascent.evaluation_count
            self.objective_value_history.extend(self._ascent.objective_value_history)
            value = self._ascent.optimal_value
            if self._best_value is None or value > self._best_value:
                self._best_value = value
                self._best_solution = self._ascent.optimal_solution

            if not self._ascent.converged:
                break
            if self.restarts_completed >= self.max_restarts:
                self.converged = True
                self.stopping_reason = "restart_limit" if self.restarts_completed else self._ascent.stopping_reason
                return
            if self._num_iter >= max_iter:
                break

            pots = [pot for crucible in initial_solution for pot in crucible.pots]
            rng.shuffle(pots)
            shuffled_pots = iter(pots)
            start = [Crucible(list(islice(shuffled_pots, len(crucible.pots)))) for crucible in initial_solution]
            self.restarts_completed += 1
            self._num_iter += 1
            remaining = max_iter - self._num_iter

        self.stopping_reason = "budget_exhausted"
        warnings.warn(f"Max iterations ({max_iter}) reached.", stacklevel=1)
