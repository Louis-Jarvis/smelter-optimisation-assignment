# Search strategies

All solvers maximise a finite score using the same improvement tolerance,
`TOL = 1e-6`. Candidate ordering affects the path taken through arrangements.

| Solver | After an improving swap | End of search |
| --- | --- | --- |
| Next ascent | Accept immediately and restart the scan | Full scan without improvement, or budget |
| Steepest ascent | Finish the scan, then accept the best improvement; first tie wins | Full scan without improvement, or budget |
| Sweep next ascent | Accept immediately and continue with the next move | Full sweep without improvement, or budget |
| Random restarts | Run a chosen ascent solver from each starting arrangement | Restart target, overall budget, or truncated ascent |

A budget counts scored candidates, including rejected ones. Initial and shuffled
starting scores cost zero candidate evaluations. If a steepest-ascent scan is
interrupted, the best scored candidate can differ from the last accepted state.
Use `result.best_solution` for the best arrangement seen.

```mermaid
flowchart TD
    Start["Score the starting arrangement"] --> Budget{"Budget available?"}
    Budget -->|No| End["Return best seen; budget exhausted"]
    Budget -->|Yes| Score["Score the next candidate"]
    Score --> Strategy["Apply the strategy's acceptance rule"]
    Strategy --> Scan{"Scan complete?"}
    Scan -->|No| Budget
    Scan -->|Yes| Improved{"Any improvement in the scan?"}
    Improved -->|Yes| New["Start a new scan"]
    New --> Budget
    Improved -->|No| Local["Return local optimum"]
```

Initial scoring and scan bookkeeping are omitted from the candidate budget.
The [Arena](arena.md) compares the strategies; the
[API guide](api_reference/solver.md) shows result fields and restart setup.

## How sweep next ascent works

The sweep solver checks swaps in a fixed order. When a swap improves the
current arrangement, it keeps the improvement and checks the next swap against
the updated arrangement. After reaching the end, it starts another sweep. A
complete sweep without an improvement shows that no single swap can improve
the current arrangement; it does not prove the global best has been found.

```mermaid
flowchart TD
    A["Start a sweep"] --> B["Check the next swap"]
    B --> C{"Does it improve the score?"}
    C -->|Yes| D["Keep the new arrangement"]
    C -->|No| E{"More swaps?"}
    D --> E
    E -->|Yes| B
    E -->|No, an improvement was found| A
    E -->|No improvement in the sweep| F["Stop at a local optimum"]
```

The evaluation limit can stop a sweep early. In that case, the result reports
that the limit was reached rather than claiming a local optimum. Set
`max_iter=None` to let this solver continue until it completes a sweep with no
improvement.

## How random restarts use a chosen solver

A random restart runs an ascent solver from several arrangements and keeps the
best value found. By default the first run uses the supplied arrangement and
later runs shuffle its pots. Set `start_policy="random"` to shuffle every start;
a seed makes those starts repeatable.

```mermaid
flowchart TD
    A["Choose a starting arrangement"] --> B["Run the chosen ascent solver"]
    B --> C["Record the result and elapsed time"]
    C --> T{"Ascent truncated?"}
    T -->|Yes| E["Return the best value found"]
    T -->|No| D{"Target reached or overall budget spent?"}
    D -->|No| A
    D -->|Yes| E
```

Pass a zero-argument `ascent_factory` to choose a compatible solver and its
settings. The factory is responsible for its own scoring rule and neighbourhood.
For example, a factory can create a `SweepNextAscentSolver` for each start.
`target_completed=200` requests 200 searches that reach a local optimum;
`max_iter=None` removes the overall candidate limit. A truncated search is
reported but is not counted as a completed local optimum. An optional
`max_iter_per_ascent` limits each search separately.

Each run reports its start and final arrangement, scores, counts, convergence
and elapsed time. The wrapper also reports its overall elapsed time, which
includes orchestration; do not add the per-run durations to it. A restart start
is scored separately and does not consume a candidate evaluation.

## When the solver can skip a rejected swap

A rejected swap affects only two crucibles. If neither crucible has changed and
its scoring rule is deterministic and additive, that swap still cannot improve
the current arrangement. The sweep solver can remember that rejection and skip
it on a later sweep. When either crucible changes, it checks the swap again.

```mermaid
flowchart TD
    A["Previously rejected swap"] --> B{"Has either crucible changed?"}
    B -->|No| C["Skip the swap"]
    B -->|Yes| D["Score the swap again"]
```

Set `prune_rejections=True` to enable this optional behavior. It requires the
standard swap rule, incremental scoring and a deterministic additive scoring
rule; custom rules must explicitly declare `deterministic = True` on their
class. The rule and its configuration must remain fixed during a run. Skipped
moves do not count as candidate evaluations and are reported separately in
`skipped_move_count`. Near the improvement tolerance, floating-point rounding
can affect whether two otherwise equivalent searches make the same decision.
