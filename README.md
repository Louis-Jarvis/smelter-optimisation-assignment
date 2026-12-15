# Smelter Optimisation

[![Python package](https://github.com/louis-jarvis/smelter-optimisation-assignment/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/louis-jarvis/smelter-optimisation-assignment/actions/workflows/ci-cd.yml)
[![Documentation Status](https://img.shields.io/badge/docs-mkdocs-blue)](https://louis-jarvis.github.io/smelter-optimisation-assignment/)
[![Version](https://img.shields.io/badge/version-0.1.0-brightgreen)](https://github.com/louis-jarvis/smelter-optimisation-assignment)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/louis-jarvis/smelter-optimisation-assignment/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/smelter-optimisation)](https://pypi.org/project/smelter-optimisation/)

This assignment groups 51 pots into 17 crucibles of three pots each. A crucible's
value depends on its average aluminium and iron content. The next-ascent solver
takes the first swap that improves total value and repeats the search.

## Run the bundled example

From a clean checkout with Python 3.10 or 3.11 and Poetry installed:

```bash
git clone https://github.com/Louis-Jarvis/smelter-optimisation-assignment.git
cd smelter-optimisation-assignment
poetry install
poetry run python main.py
```

The example prints the starting value, best value found, number of candidate
evaluations, stopping reason, and pot arrangement. It runs without a graphical
session. Add `--plot` to display the best value found after each evaluation.

## Compare solvers in the Solver Arena

Run from the repository root.

```bash
poetry run python -m scripts.arena --budget 500
```

The arena reports the starting score, best score, candidate evaluations, elapsed
time, and stopping reason for next ascent, steepest ascent, and next ascent
with random restarts. The three solvers use the same initial arrangement, swap
ordering, and evaluation budget. The restart solver uses seed 0 and allows up
to three shuffled starts after local convergence.

Add `--plot` to show the best-so-far curves together. To save the plot without a
display, run:

```bash
MPLBACKEND=Agg poetry run python -m scripts.arena --plot comparison.png
```

## Testing 
Tests are run using [pytest](https://docs.pytest.org/en/latest/) and are located in the `tests` directory.
```bash
poetry run pytest

# or with makefile
make test
```

## Documentation
Documentation is built using [mkdocs](https://www.mkdocs.org/) and is hosted on GitHub Pages.
```bash
# this will generate the docs and serve them locally
make docs 
```

For the workflow, publishing setup and versioning, see the [CI/CD and release guide](docs/cicd.md).

## Releasing
See the [known release blocker](docs/cicd.md#known-release-blocker) before publishing.
Once it is fixed, open **Actions → Release → Run workflow** on GitHub and select
`main` when you're ready to publish. Pull requests and pushes to `main` still run CI
automatically, and pushes to `main` deploy the documentation.

The manual workflow runs CI first. Python Semantic Release uses the Conventional
Commits since the last release to calculate the next version. When it creates a
release, the workflow builds the wheel and source archive once and uses those
same files for TestPyPI and PyPI.

## Requirements
- Python 3.10+
- `Poetry`
- `pandas`
- `matplotlib`
- `numpy`

## Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

