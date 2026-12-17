# Package architecture

The command-line scripts load the bundled arrangement and construct solvers.
Solvers request swaps, score the resulting arrangements, and return a
`SolverResult` with scores, counts, and snapshots.

```mermaid
flowchart TD
    Demo["main.py — next ascent demo"] --> Solver["Ascent solvers"]
    Arena["scripts/arena.py — four-way comparison"] --> Solver
    Arena --> Restart["RandomRestartSolver"]
    Restart -->|creates one per start| Solver
    CSV["initial_solution.csv"] --> Loader["load_initial_solution"]
    Loader --> Initial["Solution — validated pot inventory"]
    Initial --> Demo
    Initial --> Arena
    Solver -->|requests moves| Swap["SwapTwoPotsRule"]
    Swap --> Candidate["Candidate arrangement"]
    Candidate -->|scored by| Objective["ObjectiveFunction"]
    Tiers["quality.csv"] --> Quality["QualityObjective — default scoring"]
    Quality -->|implements| Objective
    Solver --> Result["SolverResult — best and final states, history, stopping reason"]
```

## Responsibilities

- `Pot` and `Crucible` expose composition data. `Solution` stores validated,
  immutable snapshots and exposes independent copies of mutable model objects.
- `SwapTwoPotsRule` generates moves in a stable order. It preserves pot inventory
  and group sizes. The solver decides which moves to accept.
- `ObjectiveFunction` scores an arrangement. `QualityObjective` uses the price
  tiers. Additive objectives allow unchanged crucible scores to be reused.
- The ascent solvers manage acceptance, evaluation counts, and stopping.
  `RandomRestartSolver` constructs an ascent solver for each start and combines results.
- `SolverResult` records the best arrangement scored and the final accepted
  state. Plotting functions consume that result.

## Read further

- [Mathematical model](mathematics.md) defines constraints, means, and pricing.
- [Worked example](worked-example.md) verifies a small global optimum.
- [Search strategies](solvers.md) explains acceptance, restarts, and pruning.
- [Swap architecture](swap-architecture.md) explains candidate construction and memory.
- [Objective architecture](objective-architecture.md) explains custom scoring and caching.
- [API reference](api_reference/solver.md) provides runnable library examples.
