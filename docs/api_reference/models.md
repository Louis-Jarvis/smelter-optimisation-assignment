# Models

`Pot` stores its ID and metal percentages on a 0–100 scale. The public field is
spelled `alumnium_pct` in the current API. `Crucible` computes arithmetic means;
`Solution` validates the arrangement and protects its stored data from mutation.

```python
from smelter_optimisation import Crucible, Pot, Solution

pots = [Pot(index=i, alumnium_pct=99.5, iron_pct=0.5) for i in range(6)]
solution = Solution(
    [Crucible(pots[:3]), Crucible(pots[3:])],
    expected_pot_ids=range(6), pots_per_crucible=3,
)
assert len(solution) == 2
assert solution[0].avg_al == 99.5

copy = solution.crucibles
copy[0].pots[0].alumnium_pct = 0
assert solution[0].avg_al == 99.5
```

Duplicate IDs, missing expected IDs, empty groups, and incorrect group sizes
raise `ValueError`. The default group size is three. Percentage values are
stored as supplied; callers are responsible for meaningful compositions.

::: smelter_optimisation.models
    options:
      show_source: false
