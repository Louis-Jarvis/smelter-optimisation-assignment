# Solvers and results

## Run a solver

```python
from smelter_optimisation import NextAscentSolver, SwapTwoPotsRule, load_initial_solution

solver = NextAscentSolver(SwapTwoPotsRule())
result = solver.optimise(load_initial_solution(), max_iter=500)
assert result.evaluation_count == 500
print(f"${result.best_value:.2f}", result.stopping_reason)
```

This prints `$811.46 budget_exhausted` and emits the expected budget warning.
The input can be a `Solution` or a compatible list of `Crucible` objects.
`optimise` returns a snapshot of that call. The legacy `solver.optimal_value`
and `solver.optimal_solution` properties expose the best score and a mutable
copy of its crucibles. Their names do not imply a proven global optimum.

## Read a result

| Field | Meaning |
| --- | --- |
| `initial_solution`, `initial_value` | Starting snapshot and score |
| `best_solution`, `best_value` | Highest score seen, including candidates that were not accepted |
| `final_solution`, `final_value` | Last accepted state of the final ascent |
| `evaluation_count` | Scored candidates; initial and shuffled starting scores are excluded |
| `accepted_move_count`, `acceptance_events` | Accepted moves and their evaluation indices |
| `history` | Candidate records with candidate, current, and running-best scores |
| `stopping_reason`, `converged` | Why the search ended and whether its convergence condition was met |
| `elapsed_seconds` | Time measured inside the optimisation call |
| `restart_history` | Per-start scores, snapshots, counts, and durations |
| `skipped_move_count` | Rejected moves skipped by optional sweep pruning |
| `metadata` | Settings recorded as key/value pairs |

A steepest-ascent scan may end at the budget before it commits its best candidate.
In that case `best_solution` and `final_solution` differ. For restarts, the final
state belongs to the last ascent and the best state is retained across all starts.
`acceptance_events` records actual acceptance; a steepest candidate record's
`accepted` flag is not a complete record of later scan-level acceptance.

`record_history=False` avoids storing candidate history. Final scores and counts
remain available, but a full candidate curve cannot be reconstructed.

| Stopping reason | Interpretation |
| --- | --- |
| `local_optimum` | A full scan or sweep found no improvement beyond tolerance |
| `budget_exhausted` | The overall candidate budget ended the search |
| `restart_limit` | The requested restart or completed-ascent target was reached |
| `per_ascent_limit` | An ascent was truncated by its own limit |

A restart wrapper's `converged` describes its stopping condition. It does not
certify a global optimum. A truncated ascent stops the wrapper.

## Reproducible restarts

```python
from smelter_optimisation import RandomRestartSolver, SwapTwoPotsRule, load_initial_solution

solver = RandomRestartSolver(SwapTwoPotsRule(), seed=0, max_restarts=3)
result = solver.optimise(load_initial_solution(), max_iter=5000)
print(result.best_value, len(result.restart_history))
```

This allows an initial run and up to three shuffled starts within a shared
budget. A restart follows a converged ascent. Use a larger budget to allow more
starts; a 500-candidate run on the bundled input ends during its first ascent.

To select sweep next ascent and request a fixed number of completed searches:

```python
from smelter_optimisation import (
    RandomRestartSolver, SwapTwoPotsRule, SweepNextAscentSolver, load_initial_solution,
)


def make_ascent():
    return SweepNextAscentSolver(SwapTwoPotsRule())


solver = RandomRestartSolver(
    SwapTwoPotsRule(), ascent_factory=make_ascent, seed=0,
    start_policy="random", target_completed=3,
)
result = solver.optimise(load_initial_solution(), max_iter=None, record_history=False)
assert len(result.restart_history) == 3
assert all(run.converged for run in result.restart_history)
```

The factory configures each child's neighbourhood and objective. `max_iter=None`
removes the overall budget. An optional `max_iter_per_ascent` caps each child.
For plotting examples, see [plotting](plotting.md).

## Reference

::: smelter_optimisation.solver
    options:
      inherited_members: true
      show_source: false
