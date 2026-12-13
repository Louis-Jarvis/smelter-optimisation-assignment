# Package Architecture

`main.py` loads the bundled dataset, runs the next-ascent solver, and prints the
best arrangement it found. It can also plot the best value found over time.

```mermaid
flowchart TD
    Demo["main.py · headless demo"] -->|loads initial arrangement| Data["utils.load_initial_solution"]
    Initial["initial_solution.csv"] -->|supplies pot composition| Data
    Data -->|constructs| Models["models · Pot and Crucible"]
    Demo -->|runs| Solver["solver.NextAscentSolver"]
    Solver -->|generates candidates| Swap["neighbourhood_rule.SwapTwoPotsRule"]
    Swap -->|swaps pots across crucibles| Models
    Solver -->|scores each crucible| Value["utils.calc_crucible_value"]
    Quality["quality.csv"] -->|supplies thresholds and prices| Value
    Value -->|uses pot composition| Models
    Solver -->|exposes best arrangement and run statistics| Demo
```

1. The [loader](api_reference/utils.md) reads `initial_solution.csv` to construct
   [pots and crucibles](api_reference/models.md).
2. The [solver](api_reference/solver.md) requests candidates from the
   [swap neighbourhood](api_reference/neighbourhood.md). Each candidate swaps
   two pots in different crucibles.
3. The solver scores an arrangement by summing its crucible values, using the
   thresholds and prices in `quality.csv`. It accepts the first candidate that improves the score by more than the configured
   tolerance, then starts a new neighbourhood scan. It stops when it exhausts
   the evaluation budget or a full scan finds no improvement.
