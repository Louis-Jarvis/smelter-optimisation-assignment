"""Hill-climbing heuristics for smelter optimisation."""

import logging
import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from itertools import islice
from math import isfinite
from random import Random
from time import perf_counter
from typing import Callable, cast

import numpy as np
from matplotlib import pyplot as plt

from smelter_optimisation.config import TOL
from smelter_optimisation.evaluation import AdditiveEvaluator
from smelter_optimisation.models import Crucible, Solution
from smelter_optimisation.neighbourhood_rule import NeighbourhoodRule, SwapTwoPotsRule
from smelter_optimisation.objective import AdditiveObjectiveFunction, ObjectiveFunction, QualityObjective
from smelter_optimisation.plotting import plot_best_so_far
from smelter_optimisation.utils import load_quality_tiers

logger = logging.getLogger(__name__)


def _snapshot(crucibles):
    return Solution(crucibles, pots_per_crucible=None)


class StoppingReason(str, Enum):
    """Why a solver stopped searching."""

    LOCAL_OPTIMUM = "local_optimum"
    BUDGET_EXHAUSTED = "budget_exhausted"
    RESTART_LIMIT = "restart_limit"
    PER_ASCENT_LIMIT = "per_ascent_limit"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class CandidateRecord:
    """A candidate score and the state after its evaluation."""

    evaluation: int
    candidate_value: float
    current_value: float
    best_value: float
    accepted: bool
    run_index: int = 0


@dataclass(frozen=True)
class AcceptanceEvent:
    """Record the actual acceptance of a previously evaluated candidate."""

    evaluation: int
    value: float
    run_index: int = 0


@dataclass(frozen=True)
class RestartSummary:
    """Outcome of one restart, including its own elapsed duration."""

    initial_value: float
    final_value: float
    converged: bool
    evaluation_count: int
    elapsed_seconds: float
    evaluation_at_start: int
    accepted_move_count: int
    stopping_reason: str
    cumulative_elapsed_seconds: float = 0.0
    initial_solution: Solution | None = None
    final_solution: Solution | None = None
    best_value: float | None = None
    cumulative_best_value: float | None = None


@dataclass(frozen=True)
class SolverResult:
    """A self-contained snapshot of one optimisation call."""

    initial_solution: Solution
    initial_value: float
    best_solution: Solution
    best_value: float
    final_solution: Solution
    final_value: float
    history: tuple[CandidateRecord, ...]
    acceptance_events: tuple[AcceptanceEvent, ...]
    evaluation_count: int
    accepted_move_count: int
    stopping_reason: str
    converged: bool
    elapsed_seconds: float
    restart_history: tuple[RestartSummary, ...] = ()
    metadata: tuple[tuple[str, object], ...] = ()
    skipped_move_count: int = 0


class SmeltingOptimisationSolver(ABC):
    """Smelter optimisation problem solver heuristic."""

    @abstractmethod
    def optimise(
        self, initial_solution: list[Crucible], max_iter: int | None = 5000, *, record_history: bool = True
    ) -> SolverResult:
        pass


class _SolverWithResults(SmeltingOptimisationSolver):
    """Store and expose search results for the current run."""

    result: SolverResult

    def __init__(self) -> None:
        self._reset_results()

    def _reset_results(self) -> None:
        self.converged = False
        self.stopping_reason: str | None = None
        self.objective_value_history: list[float] = []
        self._num_iter = 0
        self._skipped_moves = 0
        self._best_solution: list[Crucible] | None = None
        self._best_value: float | None = None
        self._records = []
        self._acceptances = []
        self._final_solution = None
        self._final_value = None

    @property
    def evaluation_count(self) -> int:
        """Number of candidates evaluated in the current run."""
        return self._num_iter

    @property
    def best_so_far_history(self) -> tuple[float, ...]:
        """Best score after each evaluation, including the starting score at zero."""
        return tuple(np.maximum.accumulate(self.objective_value_history))

    @property
    def best_solution(self) -> Solution:
        """Return a protected snapshot of the best arrangement."""
        return _snapshot(self.optimal_solution)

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
        """The objective value of the current best solution.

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
        """Show the best score. Retained for existing callers."""
        plot_best_so_far(self.result)
        plt.show()


class _AscentSolver(_SolverWithResults):
    """Share evaluation accounting and run state between swap strategies."""

    _first_improvement = False

    def __init__(
        self,
        neighbourhood: NeighbourhoodRule,
        verbose: bool = False,
        *,
        objective: ObjectiveFunction | None = None,
        incremental: bool = True,
    ) -> None:
        self.incremental = incremental
        self.objective = objective if objective is not None else QualityObjective(load_quality_tiers())
        self.neighbourhood_rule = neighbourhood
        self.verbose = verbose
        super().__init__()

    def optimise(
        self, initial_solution: list[Crucible], max_iter: int | None = 5000, *, record_history: bool = True
    ) -> SolverResult:
        """Find an improved arrangement within the candidate evaluation budget.

        Args:
            initial_solution (list[Crucible]): an initial array of crucibles.
            max_iter (int, optional): maximum number of candidate evaluations. Defaults to 5000.
            record_history: Store each candidate score when true.

        Examples:
            >>> from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
            >>> from smelter_optimisation.solver import NextAscentSolver
            >>> from smelter_optimisation.utils import load_initial_solution
            >>>
            >>> xi = load_initial_solution()
            >>> solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule(), verbose=True)
            >>> solver.optimise(xi, max_iter=500)
        """
        started = perf_counter()
        self._climb(initial_solution, max_iter, record_history=record_history)
        result = self._result(initial_solution, 0.0)
        result = replace(
            result,
            elapsed_seconds=perf_counter() - started,
            metadata=(
                ("algorithm", type(self).__name__),
                ("max_iter", max_iter),
                ("neighbourhood", type(self.neighbourhood_rule).__name__),
                ("record_history", record_history),
                ("objective", type(self.objective).__name__),
            ),
        )
        self.result = result
        if self.stopping_reason == StoppingReason.BUDGET_EXHAUSTED:
            warnings.warn(f"Max iterations ({max_iter}) reached.", stacklevel=1)
        return result

    def _result(self, initial_solution, elapsed):
        return SolverResult(
            initial_solution=_snapshot(initial_solution),
            initial_value=self.objective_value_history[0],
            best_solution=_snapshot(self.optimal_solution),
            best_value=self.optimal_value,
            final_solution=_snapshot(self._final_solution),
            final_value=self._final_value,
            history=tuple(self._records),
            acceptance_events=tuple(self._acceptances),
            evaluation_count=self.evaluation_count,
            accepted_move_count=len(self._acceptances),
            stopping_reason=self.stopping_reason,
            converged=self.converged,
            elapsed_seconds=elapsed,
            skipped_move_count=self._skipped_moves,
        )

    @staticmethod
    def _score(value) -> float:
        value = float(value)
        if not isfinite(value):
            raise ValueError("Objective scores must be finite")
        return value

    def _climb(self, initial_solution: list[Crucible], max_iter: int | None, *, record_history: bool = True) -> None:
        self._reset_results()
        active_solution = (
            list(initial_solution) if isinstance(initial_solution, Solution) else deepcopy(initial_solution)
        )
        self._best_solution = active_solution
        score = self.objective.evaluate
        evaluator = None
        if (
            self.incremental
            and isinstance(self.objective, AdditiveObjectiveFunction)
            and type(self.objective).evaluate is AdditiveObjectiveFunction.evaluate
            and type(self.neighbourhood_rule) is SwapTwoPotsRule
        ):
            evaluator = AdditiveEvaluator(_snapshot(initial_solution), self.objective)
        initial_value = evaluator.value if evaluator is not None else score(initial_solution)
        active_value = self._score(initial_value)
        best_value = active_value
        self._best_value = active_value
        self.objective_value_history = [active_value]
        self._final_solution, self._final_value = active_solution, active_value

        while max_iter is None or self._num_iter < max_iter:
            logger.info("New neighbourhood")
            move = None
            move_value = active_value
            move_index = None
            move_changes = None
            candidates = (
                cast(SwapTwoPotsRule, self.neighbourhood_rule).generate_moves(evaluator.solution)
                if evaluator is not None
                else self.neighbourhood_rule.generate_neighbours(active_solution)
            )
            for candidate in candidates:
                if max_iter is not None and self._num_iter >= max_iter:
                    move = None
                    break

                changes = None
                if evaluator is not None:
                    value, changes = evaluator.score(candidate)
                    value = self._score(value)
                else:
                    value = self._score(score(candidate))
                self._num_iter += 1
                if record_history:
                    self.objective_value_history.append(value)

                if value > best_value:
                    self._best_solution = (
                        list(candidate.apply(evaluator.solution)) if evaluator is not None else candidate
                    )
                    best_value = value
                    self._best_value = value

                if value - active_value > TOL and value > move_value:
                    move = candidate
                    move_changes = changes
                    move_value = value
                    move_index = self._num_iter
                accepted = self._first_improvement and move_index == self._num_iter
                if record_history:
                    self._records.append(
                        CandidateRecord(
                            self._num_iter, value, value if accepted else active_value, best_value, accepted
                        )
                    )
                if accepted:
                    break
            else:
                if move is None:
                    self.converged = True
                    self.stopping_reason = StoppingReason.LOCAL_OPTIMUM
                    logger.info("Converged")
                    return

            if move is None:
                break
            if self.verbose:
                logger.info("Accept Swap: current best fx: %.4f", move_value)
            if evaluator is not None:
                evaluator.accept(move, move_changes)
                active_solution = list(evaluator.solution)
            else:
                active_solution = move
            active_value = move_value
            self._final_solution, self._final_value = active_solution, active_value
            assert move_index is not None
            self._acceptances.append(AcceptanceEvent(move_index, move_value))

        self.stopping_reason = StoppingReason.BUDGET_EXHAUSTED


class NextAscentSolver(_AscentSolver):
    """Take the first improving swap and start a new scan.

    Args:
        neighbourhood: Rule to generate neighbouring arrangements.
        verbose: Log accepted swaps when true.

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
    """


class SweepNextAscentSolver(_AscentSolver):
    """Accept improvements immediately and continue with the next swap.

    Args:
        neighbourhood: Rule that supplies swap moves.
        verbose: Log accepted swaps.
        objective: Scoring rule; defaults to the quality rule.
        incremental: Use cached scores when possible.
        prune_rejections: Skip previously rejected swaps when their inputs are unchanged.
    """

    def __init__(
        self,
        neighbourhood: NeighbourhoodRule,
        verbose: bool = False,
        *,
        objective: ObjectiveFunction | None = None,
        incremental: bool = True,
        prune_rejections: bool = False,
    ) -> None:
        super().__init__(neighbourhood, verbose, objective=objective, incremental=incremental)
        self.prune_rejections = prune_rejections
        self._validate_pruning()

    def _validate_pruning(self):
        if self.prune_rejections and not (
            self.incremental
            and type(self.neighbourhood_rule) is SwapTwoPotsRule
            and isinstance(self.objective, AdditiveObjectiveFunction)
            and type(self.objective).evaluate is AdditiveObjectiveFunction.evaluate
            and type(self.objective).__dict__.get("deterministic") is True
        ):
            raise ValueError("Rejection pruning requires deterministic additive scoring and the swap rule")

    def _climb(self, initial_solution, max_iter, *, record_history=True):
        self._validate_pruning()
        self._reset_results()
        active = _snapshot(initial_solution)
        score = self.objective.evaluate
        evaluator = None
        if (
            self.incremental
            and isinstance(self.objective, AdditiveObjectiveFunction)
            and type(self.objective).evaluate is AdditiveObjectiveFunction.evaluate
            and type(self.neighbourhood_rule) is SwapTwoPotsRule
        ):
            evaluator = AdditiveEvaluator(active, self.objective)
        active_value = self._score(evaluator.value if evaluator is not None else score(active))
        self._best_solution = list(active)
        self._best_value = active_value
        self._final_solution, self._final_value = list(active), active_value
        self.objective_value_history = [active_value]
        revisions = [0] * len(active)
        rejected = {}

        while max_iter is None or self._num_iter < max_iter:
            improved = False
            for move in self.neighbourhood_rule.generate_moves(active):
                versions = (revisions[move.crucible_a], revisions[move.crucible_b])
                if self.prune_rejections and rejected.get(move) == versions:
                    self._skipped_moves += 1
                    continue
                if max_iter is not None and self._num_iter >= max_iter:
                    self.stopping_reason = StoppingReason.BUDGET_EXHAUSTED
                    return
                changes = None
                if evaluator is not None:
                    value, changes = evaluator.score(move)
                    value = self._score(value)
                    candidate = None
                else:
                    candidate = move.apply(active)
                    value = self._score(score(candidate))
                self._num_iter += 1
                if record_history:
                    self.objective_value_history.append(value)
                accepted = value - active_value > TOL
                if accepted:
                    if evaluator is not None:
                        evaluator.accept(move, changes)
                        active = evaluator.solution
                    else:
                        active = candidate
                    active_value = value
                    self._final_solution, self._final_value = list(active), value
                    self._acceptances.append(AcceptanceEvent(self._num_iter, value))
                    revisions[move.crucible_a] += 1
                    revisions[move.crucible_b] += 1
                    if self.verbose:
                        logger.info("Accept Swap: current best fx: %.4f", value)
                    improved = True
                elif self.prune_rejections:
                    rejected[move] = versions
                if value > self._best_value:
                    self._best_value = value
                    best = active if accepted else (candidate if candidate is not None else move.apply(active))
                    self._best_solution = list(best)
                if record_history:
                    self._records.append(
                        CandidateRecord(
                            self._num_iter,
                            value,
                            active_value,
                            self._best_value,
                            accepted,
                        )
                    )
            if not improved:
                self.converged = True
                self.stopping_reason = StoppingReason.LOCAL_OPTIMUM
                return
        self.stopping_reason = StoppingReason.BUDGET_EXHAUSTED


class RandomRestartSolver(_SolverWithResults):
    """Run a chosen ascent solver from one or more reproducible starts.

    Args:
        neighbourhood: Rule used by the default next-ascent solver.
        max_restarts: Number of random starts after the first start.
        seed: Seed reset at the start of each optimisation.
        verbose: Log accepted swaps for the default solver.
        objective: Scoring rule for the default solver.
        incremental: Use cached scoring in the default solver when possible.
        ascent_factory: Optional zero-argument factory for a compatible ascent solver.
        start_policy: ``initial_then_random`` or ``random`` for all-random starts.
        target_completed: Optional number of converged ascents; replaces max_restarts as the stopping target.
        max_iter_per_ascent: Optional candidate-evaluation limit for each ascent.
    """

    def __init__(
        self,
        neighbourhood: NeighbourhoodRule,
        max_restarts: int = 3,
        seed: int | None = None,
        verbose: bool = False,
        *,
        objective: ObjectiveFunction | None = None,
        incremental: bool = True,
        ascent_factory: Callable[[], SmeltingOptimisationSolver] | None = None,
        start_policy: str = "initial_then_random",
        target_completed: int | None = None,
        max_iter_per_ascent: int | None = None,
    ) -> None:
        super().__init__()
        if max_restarts < 0 or (target_completed is not None and target_completed < 1):
            raise ValueError("Restart counts must be non-negative and the completed target must be positive")
        if ascent_factory is not None and objective is not None:
            raise ValueError("Configure the objective in the supplied ascent factory")
        if start_policy not in ("initial_then_random", "random"):
            raise ValueError("Unknown start policy")
        if max_iter_per_ascent is not None and max_iter_per_ascent < 0:
            raise ValueError("The per-ascent evaluation limit must be non-negative")
        self.neighbourhood = neighbourhood
        self.verbose = verbose
        self.objective = objective
        self.incremental = incremental
        self.ascent_factory = ascent_factory
        self.start_policy = start_policy
        self.target_completed = target_completed
        self.max_iter_per_ascent = max_iter_per_ascent
        self.max_restarts = max_restarts
        self.seed = seed
        self.restarts_completed = 0
        self.starts_attempted = 0
        self.completed_ascents = 0

    @staticmethod
    def _random_start(initial_solution, rng):
        pots = [pot for crucible in initial_solution for pot in crucible.pots]
        rng.shuffle(pots)
        shuffled = iter(pots)
        return [Crucible(list(islice(shuffled, len(crucible.pots)))) for crucible in initial_solution]

    def optimise(
        self, initial_solution: list[Crucible], max_iter: int | None = 5000, *, record_history: bool = True
    ) -> SolverResult:
        """Run ascents within the overall and per-ascent candidate limits."""
        if max_iter is not None and max_iter < 0:
            raise ValueError("The evaluation limit must be non-negative")
        started = perf_counter()
        self._reset_results()
        self.restarts_completed = self.starts_attempted = self.completed_ascents = 0
        rng = Random(self.seed)
        summaries, records, events = [], [], []
        first_result = None
        last_result = None
        global_best: float | None = None

        while True:
            random_start = self.start_policy == "random" or self.starts_attempted > 0
            start = self._random_start(initial_solution, rng) if random_start else initial_solution
            ascent = (
                self.ascent_factory()
                if self.ascent_factory is not None
                else NextAscentSolver(
                    self.neighbourhood, self.verbose, objective=self.objective, incremental=self.incremental
                )
            )
            remaining = None if max_iter is None else max_iter - self._num_iter
            limits = [limit for limit in (remaining, self.max_iter_per_ascent) if limit is not None]
            child_limit = min(limits) if limits else None
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"Max iterations .* reached\.", category=UserWarning)
                child = ascent.optimise(start, max_iter=child_limit, record_history=record_history)
            if first_result is None:
                first_result = child
            last_result = child
            run_index = self.starts_attempted
            self.starts_attempted += 1
            self.restarts_completed = self.starts_attempted - 1
            if child.converged:
                self.completed_ascents += 1
            global_best = child.initial_value if global_best is None else max(global_best, child.initial_value)
            for record in child.history:
                global_best = max(global_best, record.candidate_value)
                records.append(
                    replace(
                        record,
                        evaluation=record.evaluation + self._num_iter,
                        best_value=global_best,
                        run_index=run_index,
                    )
                )
            global_best = max(global_best, child.best_value)
            events.extend(
                replace(event, evaluation=event.evaluation + self._num_iter, run_index=run_index)
                for event in child.acceptance_events
            )
            summaries.append(
                RestartSummary(
                    child.initial_value,
                    child.final_value,
                    child.converged,
                    child.evaluation_count,
                    child.elapsed_seconds,
                    self._num_iter,
                    child.accepted_move_count,
                    child.stopping_reason,
                    perf_counter() - started,
                    child.initial_solution,
                    child.final_solution,
                    child.best_value,
                    global_best,
                )
            )
            self._num_iter += child.evaluation_count
            self.objective_value_history.append(child.initial_value)
            self.objective_value_history.extend(record.candidate_value for record in child.history)
            if self._best_value is None or child.best_value > self._best_value:
                self._best_value = child.best_value
                self._best_solution = list(child.best_solution)

            if not child.converged:
                self.stopping_reason = child.stopping_reason
                if child.stopping_reason == StoppingReason.BUDGET_EXHAUSTED:
                    self.stopping_reason = (
                        StoppingReason.BUDGET_EXHAUSTED
                        if remaining is not None and child_limit == remaining
                        else StoppingReason.PER_ASCENT_LIMIT
                    )
                break
            reached_target = (
                self.completed_ascents >= self.target_completed
                if self.target_completed is not None
                else self.starts_attempted >= self.max_restarts + 1
            )
            if reached_target:
                self.converged = True
                self.stopping_reason = (
                    StoppingReason.RESTART_LIMIT if self.restarts_completed else child.stopping_reason
                )
                break
            if max_iter is not None and self._num_iter >= max_iter:
                self.stopping_reason = StoppingReason.BUDGET_EXHAUSTED
                break

        if self.stopping_reason == StoppingReason.BUDGET_EXHAUSTED:
            warnings.warn(f"Max iterations ({max_iter}) reached.", stacklevel=1)
        assert self.stopping_reason is not None
        result = SolverResult(
            initial_solution=first_result.initial_solution,
            initial_value=first_result.initial_value,
            best_solution=_snapshot(self.optimal_solution),
            best_value=self.optimal_value,
            final_solution=last_result.final_solution,
            final_value=last_result.final_value,
            history=tuple(records),
            acceptance_events=tuple(events),
            evaluation_count=self.evaluation_count,
            accepted_move_count=len(events),
            stopping_reason=self.stopping_reason,
            converged=self.converged,
            elapsed_seconds=0.0,
            restart_history=tuple(summaries),
        )
        result = replace(
            result,
            elapsed_seconds=perf_counter() - started,
            metadata=(
                ("algorithm", type(self).__name__),
                ("max_iter", max_iter),
                ("seed", self.seed),
                ("max_restarts", self.max_restarts),
                ("record_history", record_history),
                ("start_policy", self.start_policy),
                ("starts_attempted", self.starts_attempted),
                ("completed_ascents", self.completed_ascents),
                ("target_completed", self.target_completed),
                ("max_iter_per_ascent", self.max_iter_per_ascent),
                ("ascent", type(ascent).__name__),
                ("neighbourhood", type(self.neighbourhood).__name__),
                (
                    "objective",
                    type(self.objective).__name__
                    if self.objective is not None
                    else ("factory-defined" if self.ascent_factory is not None else "QualityObjective"),
                ),
            ),
        )
        self.result = result
        return result
