# Local development

## Set up a checkout

Install Git, Python 3.10 or 3.11, and
[Poetry](https://python-poetry.org/docs/#installation). The lockfile was generated
with Poetry 1.7.1. Using that version gives a reproducible starting point.

```bash
git clone https://github.com/Louis-Jarvis/smelter-optimisation-assignment.git
cd smelter-optimisation-assignment
poetry env use python3.11
poetry install --with dev
poetry run python main.py
```

Use the path to your Python 3.10 or 3.11 executable for `poetry env use` if
`python3.11` is unavailable. Poetry installs the checkout and its locked
dependencies into `.venv/`, as configured in `poetry.toml`.
Run subsequent commands from the repository root.

The demo prints the starting value, best score, evaluation count, stopping
reason, and final best arrangement. The default 500-evaluation run starts at
\$736.25 and finds \$811.46. Its budget warning is expected.

## Compare and plot

```bash
poetry run python -m scripts.arena --budget 500
poetry run python main.py --plot
```

For a saved plot on macOS or Linux without a graphical display:

```bash
MPLBACKEND=Agg poetry run python -m scripts.arena --budget 500 --plot comparison.png
```

In PowerShell, set `$env:MPLBACKEND = "Agg"`, then run the same command without
the `MPLBACKEND=Agg` prefix. See the [Arena guide](arena.md) to interpret the curves.

## Check changes

```bash
poetry run pytest
poetry run ruff check
poetry run ruff format --check
poetry run mypy smelter_optimisation
poetry run mkdocs build --strict
```

CI runs tests, the headless demo, a strict docs build, and Ruff lint and
format checks. Mypy is an additional local check. Ruff uses the version in
`poetry.lock` and the Python target in `pyproject.toml` in CI and pre-commit.
The separate security workflow scans code, secrets, and locked dependencies.

## Preview documentation

```bash
poetry run mkdocs serve
```

Open the address printed by MkDocs, normally `http://127.0.0.1:8000/`.
Edits to the Markdown pages rebuild the preview. Mermaid diagrams and equations
render in the browser; equations require access to the configured MathJax CDN.

## Record an experiment

Record the Git commit (`git rev-parse HEAD`), Python and Poetry versions, dataset,
scoring rule, solver settings, seed, and evaluation budget. Preserve the output
alongside those settings. Scores and counts are suitable for comparisons;
elapsed time also depends on hardware and runtime conditions.

The [six-pot example](worked-example.md) provides an exact baseline. The
[release guide](cicd.md) covers publishing a new package version.

## Coding and testing standards

Follow the [coding standards](https://github.com/Louis-Jarvis/smelter-optimisation-assignment/blob/main/CODING_STANDARDS.md) for readability, test-first
behaviour changes, numerical assumptions, and review. The standards apply to
contributors and coding agents. The commands above check the implementation;
use judgment to verify behavioural changes and runnable examples as well.
