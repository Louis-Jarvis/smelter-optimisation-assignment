---
hide:
  - navigation
---

# Solver Arena

Compare next ascent, steepest ascent, and next ascent with random restarts on
the bundled pot arrangement.

## Run the comparison

After completing the [quick start](index.md#quick-start), run from the
repository root.

```bash
poetry run python -m scripts.arena --budget 500
```

Each solver reports the starting score, best score, candidate evaluations,
elapsed time, and stopping reason.

## Limit the spread between pots

Use the same maximum spread for all three solvers.

```bash
poetry run python -m scripts.arena --budget 500 --max-spread 6
```

Spread is the difference between the largest and smallest pot identifiers in
each crucible. The limit is inclusive. The arena reports the penalized score,
raw total value and whether the best arrangement satisfies the limit.
The neighbourhood still generates violating candidates, which receive a
penalty. See the [spread assignment](spread-results.md) for the formula,
headless experiment and reported results.

## Plot best value found

Add `--plot` to open a chart showing the best value found after each evaluation.
To save it without a display, supply a filename and use the Agg backend.

```bash
MPLBACKEND=Agg poetry run python -m scripts.arena --budget 500 \
  --plot comparison.png
```

## How to read the results

All three solvers use the same initial arrangement, swap ordering, and
evaluation budget. The restart variant uses seed 0 and can make up to three
additional starts. It only restarts after reaching a local optimum, and each
shuffled starting score uses one evaluation. A flat best-so-far line means
the solver has yet to improve on its best recorded result.

See [Package Architecture](architecture.md) for the search loop and a worked
example with an exact optimum.
