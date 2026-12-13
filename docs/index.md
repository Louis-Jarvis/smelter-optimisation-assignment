# Smelter Optimisation

A Python implementation of a smelter optimization problem that uses heuristic methods to optimise pot arrangements in crucibles for maximum price.

## Overview

The smelter optimisation problem involves arranging pots containing mixtures of aluminium and iron into crucibles to maximise their value. Each crucible contains three pots, and the value of a crucible depends on the average composition of aluminium and iron across its pots.

## Quick Start

```bash
git clone https://github.com/Louis-Jarvis/smelter-optimisation-assignment.git
cd smelter-optimisation-assignment
poetry install
poetry run python main.py
```

The demo uses the bundled dataset and prints the starting value, best value found,
candidate evaluations, stopping reason, and pot arrangement. Add `--plot` to show
a chart. The default run works without a graphical session.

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

## Development

```bash
# Install development dependencies
poetry install --with dev

# Run tests
poetry run pytest

# Run type checking
poetry run mypy smelter_optimisation
```

## Requirements
- Python 3.10+
- Poetry
- pandas
- matplotlib
- numpy

## Contributing
Contributions are welcome! Please feel free to submit a Pull Request.
