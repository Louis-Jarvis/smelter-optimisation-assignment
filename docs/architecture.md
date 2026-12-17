# Package Architecture

`main.py` runs the next-ascent demo. The top-level script `scripts/arena.py` compares next ascent,
steepest ascent, and next ascent with random restarts from the same bundled
arrangement and with the same budget.

```mermaid
flowchart TD
    Demo["main.py · headless demo"] -->|runs| Next["solver.NextAscentSolver"]
    Arena["scripts/arena.py · Solver Arena"] -->|compares| Next
    Arena -->|compares| Steepest["solver.SteepestAscentSolver"]
    Arena -->|compares| Restart["solver.RandomRestartSolver"]
    Restart -->|runs each start through| Next
    Demo -->|loads initial arrangement| Data["utils.load_initial_solution"]
    Arena -->|loads initial arrangement| Data
    Initial["initial_solution.csv"] -->|supplies pot composition| Data
    Data -->|constructs| Models["models · Pot and Crucible"]
    Next -->|commits first improvement| Shared["Shared solver loop · evaluation, history, stopping"]
    Steepest -->|commits best swap after a scan| Shared
    Shared -->|generates candidates| Swap["neighbourhood_rule.SwapTwoPotsRule"]
    Swap -->|swaps pots across crucibles| Models
    Shared -->|scores each crucible| Value["utils.calc_crucible_value"]
    Quality["quality.csv"] -->|supplies thresholds and prices| Value
    Value -->|uses pot composition| Models
```

1. The [loader](api_reference/utils.md) reads `initial_solution.csv` to construct
   [pots and crucibles](api_reference/models.md).
2. The [solvers](api_reference/solver.md) request candidates from the
   [swap neighbourhood](api_reference/neighbourhood.md) and score each candidate
   by summing its crucible values, using thresholds and prices from `quality.csv`.
3. Next ascent takes the first swap that improves the score beyond the configured
   tolerance. Steepest ascent scans the full neighbourhood and takes the highest
   scoring improving swap, using the first occurrence to break ties.
4. The shared loop counts each candidate evaluation and stops at the budget or
   after a full scan finds no improvement. If the budget interrupts the scan,
   the solver returns the best arrangement it has scored. History starts at
   evaluation zero with the initial arrangement's score.
5. The restart solver starts another next-ascent run after local convergence
   if its restart limit and budget allow. Each shuffled starting score uses
   one evaluation. The solver combines all scores into one best-so-far curve
   and retains the best arrangement across runs.

## Worked example with an exact optimum

Start with two crucibles containing pots 0–2 and 3–5 respectively. The
aluminium percentages in pot order are 99.2, 99.8, 99.7, 99.2, 100 and 100.
Iron makes up the remainder of each pot. The starting value is
\$48.71 + \$52.44 = \$101.15.

To check the optimum, pair pot 0 with each of the ten possible pairs from
pots 1–5 and put the three remaining pots in the second crucible. This covers
every arrangement up to exchanging the two crucibles. The highest total is
\$44.53 + \$72.56 = **\$117.09**. Two arrangements reach it:

- `{0, 1, 3} | {2, 4, 5}`
- `{0, 2, 3} | {1, 4, 5}`

With enough budget, next ascent reaches the first arrangement in 17 candidate
evaluations and steepest ascent reaches the second in 18. Each count includes
the final scan for further improvements.

## How a swap is made

A swap records two pot positions in different crucibles. The same swap can be
applied to the latest arrangement each time the solver checks it. For a saved
solution, the changed crucibles get new contents; the other crucibles can be
safely shared because the saved contents cannot be changed in place.

```mermaid
flowchart LR
    A["Current arrangement"] --> M["Choose two pot positions"]
    M --> S["Swap the two pots"]
    S --> N["New arrangement"]
    A --> U["Unchanged crucibles"]
    U --> N
```

The swap rule checks each pair of different crucibles once. For the bundled
arrangement, 17 crucibles with three pots each give 1,224 possible swaps. See
the [swap architecture](swap-architecture.md) for an example, the class
responsibilities, and how the implementation uses memory.
