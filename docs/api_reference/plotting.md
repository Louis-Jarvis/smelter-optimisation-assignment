# Plotting results

These helpers accept a `SolverResult` and optionally an existing Matplotlib
axes object. Each returns the axes so the caller can save or customise the plot.

```python
from smelter_optimisation import NextAscentSolver, SwapTwoPotsRule, load_initial_solution
from smelter_optimisation.plotting import plot_best_so_far

result = NextAscentSolver(SwapTwoPotsRule()).optimise(load_initial_solution(), max_iter=500)
ax = plot_best_so_far(result)
ax.figure.savefig("best-so-far.png")
```

Use `MPLBACKEND=Agg` for a headless process. Keep candidate history enabled to
show the full candidate or best-so-far curve. `plot_local_optima` uses completed
ascents in `restart_history`; it is useful for a restart result.

::: smelter_optimisation.plotting
    options:
      show_source: false
