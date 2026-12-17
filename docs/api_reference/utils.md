# Data and display helpers

The CSV files are package resources. The initial arrangement groups consecutive
rows of `initial_solution.csv` into crucibles of three. Its columns are `PotAl`
and `PotFe`, with implicit pot IDs 0–50. The returned value is a `Solution`.

```python
from smelter_optimisation.utils import (
    calc_crucible_value, load_initial_solution, load_quality_tiers, print_solution,
)

initial = load_initial_solution()
assert len(initial) == 17
assert len(load_quality_tiers()) == 11
print_solution(initial)
print(calc_crucible_value(initial[0]))
```

`load_quality_tiers()` returns rows of minimum aluminium, maximum iron, and
price from `quality.csv`. `calc_crucible_value` uses the historical default rule,
including its skipped first row. For your own data, build `Pot`, `Crucible`, and
`Solution` objects explicitly and pass tiers to `QualityObjective`; the bundled
loader has no filename parameter.

::: smelter_optimisation.utils
    options:
      show_source: false
