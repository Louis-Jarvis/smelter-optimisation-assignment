# Solver Arena

Compare next ascent, steepest ascent, sweep next ascent, and next ascent with
random restarts on the bundled arrangement. Use a [development checkout](development.md)
and run from the repository root.

## Run the comparison

```bash
poetry run python -m scripts.arena --budget 500
```

For version 1.3.0, all four start at \$736.25 and spend 500 candidate evaluations:

| Solver | Best score | Stopping reason |
| --- | --- | --- |
| Next ascent | \$811.46 | `budget_exhausted` |
| Steepest ascent | \$780.78 | `budget_exhausted` |
| Sweep next ascent | \$822.46 | `budget_exhausted` |
| Next ascent with random restarts | \$811.46 | `budget_exhausted` |

The summaries also show elapsed time. Budget warnings are expected. The restart
solver uses seed 0 and permits three additional starts after local convergence.
At this budget it never reaches its first local optimum, so it never restarts.

## Plot the results

Add `--plot` to display the curves. To save a plot on macOS or Linux without a
display, run:

```bash
MPLBACKEND=Agg poetry run python -m scripts.arena --budget 500 --plot comparison.png
```

Use the PowerShell environment setting in the [development guide](development.md)
on Windows. Each curve shows the best score seen after each candidate evaluation,
including the initial score at zero. At budget 500 the next-ascent and restart
curves overlap. A flat segment can include rejected candidates or a scan that
has not yet found a better score; it alone does not establish convergence.

A complete neighbourhood has 1,224 swaps. The 500 budget interrupts steepest
ascent's first scan. Its reported best score can exceed its final accepted
score because it retains candidates seen before the scan ends.

## Compare larger runs

Increase `--budget` to study local convergence and restarts. A single fixed-seed
run illustrates a search path; comparisons of restart quality need several seeds
and recorded settings. The [solver guide](solvers.md) explains acceptance rules.

Summaries are written after each solver finishes, outside its measured solver
time. `--log-level WARNING` suppresses summaries; `--log-level INFO` shows them.
The solvers themselves use Python's standard logging.

## Automated benchmark reports

Algorithm and bundled-input changes run the four solvers with a shared budget of
500 candidate evaluations. Pull requests provide a report as a workflow artifact.
After changes reach `main`, the workflow also commits a timestamped report to the
[repository reports folder](https://github.com/Louis-Jarvis/smelter-optimisation-assignment/tree/main/reports).
Each directory name uses UTC in `YYYY-MM-DD-HH-MM-SS` format.

Each report records the source commit, runner, input data, objective, random seed,
scores, evaluation counts, elapsed times and stopping reasons. Times are single-run
observations and can vary with runner load. A report-commit failure leaves the
artifact available in the workflow run. Repository rules must allow GitHub Actions
to commit to `main` for automatic publication.
