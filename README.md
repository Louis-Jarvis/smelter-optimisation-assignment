# Smelter Optimisation

[![CI](https://github.com/louis-jarvis/smelter-optimisation-assignment/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/louis-jarvis/smelter-optimisation-assignment/actions/workflows/ci-cd.yml)
[![PyPI version](https://img.shields.io/pypi/v/smelter-optimisation?label=PyPI)](https://pypi.org/project/smelter-optimisation/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

An educational optimisation project that groups 51 pots into 17 crucibles of
three. Aluminium and iron percentages determine each crucible's price. The
solvers search for more valuable arrangements by swapping pots.

## Install the package

Use Python 3.10–3.12. In a virtual environment, install from PyPI:

```bash
python -m pip install smelter-optimisation
```

```python
from smelter_optimisation import NextAscentSolver, SwapTwoPotsRule, load_initial_solution

solver = NextAscentSolver(SwapTwoPotsRule())
result = solver.optimise(load_initial_solution(), max_iter=500)
print(f"Best value: ${result.best_value:.2f}")
print(result.stopping_reason)
```

The bundled data is included. A 500-evaluation run returns `$811.46` and
`budget_exhausted`; the budget warning is expected.
See the [installation guide](docs/installation.md) for environment setup.

## Local development

With Python 3.10 or 3.11 and [Poetry](https://python-poetry.org/docs/#installation):

```bash
git clone https://github.com/Louis-Jarvis/smelter-optimisation-assignment.git
cd smelter-optimisation-assignment
poetry install --with dev
poetry run python main.py
poetry run python -m scripts.arena --budget 500
poetry run pytest
poetry run mkdocs serve
```

The demo and Solver Arena are run from the checkout. The Arena compares next
ascent, steepest ascent, sweep next ascent, and random restarts.
The [development guide](docs/development.md) covers checks and plotting.

## Learn how it works

Start with the [worked six-pot example](docs/worked-example.md), then read the
[mathematical model](docs/mathematics.md) and [solver guide](docs/solvers.md).
The [documentation site](https://louis-jarvis.github.io/smelter-optimisation-assignment/)
also includes architecture, API reference, and [publishing instructions](docs/cicd.md).

Licensed under the [MIT License](LICENSE).
