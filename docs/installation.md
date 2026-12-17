# Install and use the package

Use Python 3.10–3.12. The development CI tests Python 3.10 and 3.11.
The published NumPy dependency is below version 2, so use these Python versions
instead of Python 3.13 or later, despite the broader package metadata.
The distribution is named `smelter-optimisation`; Python imports use
`smelter_optimisation`.

## Create an environment

On macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install smelter-optimisation
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install smelter-optimisation
```

To reproduce the current release specifically, install
`smelter-optimisation==1.3.0`. Check your installed version with
`python -m pip show smelter-optimisation`.

## Run a search

Save this as `run_smelter.py` and run `python run_smelter.py`:

```python
from smelter_optimisation import NextAscentSolver, SwapTwoPotsRule, load_initial_solution

initial = load_initial_solution()
solver = NextAscentSolver(SwapTwoPotsRule())
result = solver.optimise(initial, max_iter=500)

print(f"Starting value: ${result.initial_value:.2f}")
print(f"Best value: ${result.best_value:.2f}")
print(f"Candidate evaluations: {result.evaluation_count}")
print(f"Stopping reason: {result.stopping_reason}")
```

Expected output for version 1.3.0:

```text
Starting value: $736.25
Best value: $811.46
Candidate evaluations: 500
Stopping reason: budget_exhausted
```

The solver also emits a `UserWarning` when it reaches the budget. The result
remains available. `max_iter` counts scored candidate swaps; it excludes the
initial score. The two CSV inputs are included in the installed package.

## Save a plot

Add this to the script after the search:

```python
from smelter_optimisation.plotting import plot_best_so_far

ax = plot_best_so_far(result)
ax.figure.savefig("search.png")
```

On a machine without a display, run `MPLBACKEND=Agg python run_smelter.py`
on macOS or Linux. In PowerShell, set `$env:MPLBACKEND = "Agg"` before running it.

The [API guide](api_reference/solver.md) explains the result fields.
For the `main.py` and `scripts.arena` commands, use a
[development checkout](development.md).
