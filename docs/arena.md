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

## Output verbosity

The arena writes its summaries after each solver finishes, outside the measured solver time.
Use `--log-level WARNING` to suppress the summaries, or `--log-level INFO` (the default)
to show them. This setting controls arena output; the solvers use Python's standard logging.
