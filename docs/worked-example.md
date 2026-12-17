# Six pots with an exact optimum

This small instance uses the bundled quality tiers but only six constructed
pots. It is small enough to enumerate every partition and check the solvers.

## Calculate the starting score

| Pot ID | Aluminium % | Iron % |
| --- | --- | --- |
| 0 | 99.2 | 0.8 |
| 1 | 99.8 | 0.2 |
| 2 | 99.7 | 0.3 |
| 3 | 99.2 | 0.8 |
| 4 | 100 | 0 |
| 5 | 100 | 0 |

Start with `{0, 1, 2} | {3, 4, 5}`. For the first crucible:

$$
\bar a_0=(99.2+99.8+99.7)/3=99.5666\ldots,\qquad
\bar f_0=(0.8+0.2+0.3)/3=0.4333\ldots.
$$

It qualifies for the \$48.71 tier (Al ≥ 99.5 and Fe ≤ 0.53). It fails the
next tier's Al ≥ 99.65 requirement. The second crucible averages Al 99.7333…
and Fe 0.2666… and earns \$52.44. The initial total is **\$101.15**.

## Enumerate all partitions

Fix pot 0 in the first crucible, choose its two companions from the other five,
and put the remaining pots in the second crucible. There are
$\binom{5}{2}=10$ partitions after ignoring crucible order and within-group order.

Run this with the [installed package](installation.md), or save it in a
[checkout](development.md) and use `poetry run python example.py`:

```python
from itertools import combinations

from smelter_optimisation import Crucible, Pot, QualityObjective, Solution
from smelter_optimisation.utils import load_quality_tiers

aluminium = [99.2, 99.8, 99.7, 99.2, 100, 100]
pots = [Pot(i, al, 100 - al) for i, al in enumerate(aluminium)]
initial = Solution([Crucible(pots[:3]), Crucible(pots[3:])])
objective = QualityObjective(load_quality_tiers())

partitions = []
for pair in combinations(range(1, 6), 2):
    left = (0, *pair)
    right = tuple(i for i in range(6) if i not in left)
    arrangement = Solution([
        Crucible([pots[i] for i in left]),
        Crucible([pots[i] for i in right]),
    ])
    partitions.append((objective.evaluate(arrangement), left, right))

best = max(score for score, _, _ in partitions)
print(f"Starting value: ${objective.evaluate(initial):.2f}")
print(f"Exact optimum: ${best:.2f}")
for score, left, right in partitions:
    if abs(score - best) < 1e-6:
        print(left, right)
```

```text
Starting value: $101.15
Exact optimum: $117.09
(0, 1, 3) (2, 4, 5)
(0, 2, 3) (1, 4, 5)
```

In each optimum, one crucible earns \$44.53 and the other \$72.56. The worse
individual crucible makes a better total possible because the other one crosses
a higher price threshold.

## Compare two searches

Append this to the same script:

```python
from smelter_optimisation import NextAscentSolver, SteepestAscentSolver, SwapTwoPotsRule

for solver_type in (NextAscentSolver, SteepestAscentSolver):
    solver = solver_type(SwapTwoPotsRule())
    result = solver.optimise(initial, max_iter=100)
    assert abs(result.best_value - best) < 1e-6
    print(solver_type.__name__, f"${result.best_value:.2f}",
          result.evaluation_count, result.stopping_reason)
```

```text
NextAscentSolver $117.09 17 local_optimum
SteepestAscentSolver $117.09 18 local_optimum
```

Each final scan has nine swaps and confirms local convergence. The counts
include those final scans. Next ascent finds the partition `{0, 1, 3} | {2, 4, 5}`;
steepest ascent finds `{0, 2, 3} | {1, 4, 5}`, up to group and pot order.
Both match the exhaustive optimum here. That observation does not establish
optimality for the 51-pot assignment.

For reflection, compare which swap each solver accepts first, why a lower-value
crucible can improve the total, and what happens if the budget ends mid-scan.
The [solver guide](solvers.md) explains the differences between the strategies.
