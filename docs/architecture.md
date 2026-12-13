# Package Architecture

`main.py` runs the next-ascent demo. The Solver Arena compares next ascent,
steepest ascent, and next ascent with random restarts from the same bundled
arrangement and with the same budget.

```mermaid
flowchart TD
    Demo["main.py · headless demo"] -->|runs| Next["solver.NextAscentSolver"]
    Arena["arena · Solver Arena"] -->|compares| Next
    Arena -->|compares| Steepest["solver.SteepestAscentSolver"]
    Arena -->|compares| Restart["solver.RandomRestartSolver"]
    Restart -->|runs each start through| Next
    Demo -->|loads initial arrangement| Data["utils.load_initial_solution"]
    Arena -->|loads initial arrangement| Data
    Data -->|constructs| Models["models · Pot and Crucible"]
    Next -->|commits first improvement| Shared["Shared solver loop · evaluation, history, stopping"]
    Steepest -->|commits best swap after a scan| Shared
    Shared -->|generates candidates| Swap["neighbourhood_rule.SwapTwoPotsRule"]
    Swap -->|swaps pots across crucibles| Models
    Shared -->|scores each crucible| Value["utils.calc_crucible_value"]
    Value -->|uses pot composition| Models
```

1. The [loader](api_reference/utils.md) reads the bundled quality and initial
   arrangement CSVs into [pots and crucibles](api_reference/models.md).
2. The [solvers](api_reference/solver.md) request candidates from the
   [swap neighbourhood](api_reference/neighbourhood.md) and score each candidate
   by summing its crucible values.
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
