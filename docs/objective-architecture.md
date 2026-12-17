# Objective function architecture

An objective function defines what the solver is trying to maximise. It gives a
whole arrangement of crucibles a numerical score; a larger finite score is
better. The solver uses that score to compare candidates, while the objective
knows nothing about how candidates are generated or accepted.

```mermaid
flowchart LR
    Solver -->|asks for a score| Objective["ObjectiveFunction"]
    Additive["AdditiveObjectiveFunction"] -->|implements whole-arrangement score| Objective
    Quality["QualityObjective"] -->|supplies per-crucible values| Additive
    Data["quality.csv"] -->|loaded by utils| Quality
```

## Choosing an interface

Implement `ObjectiveFunction.evaluate(crucibles)` when the score depends on
relationships across the whole arrangement. For example, a rule might penalise
large differences between crucibles. Return a finite number; the solver rejects
NaN and infinity.

Implement `AdditiveObjectiveFunction.evaluate_crucible(crucible)` when each
crucible can be scored independently and the arrangement score is the sum of
those scores. The base class supplies `evaluate` by summing in crucible order.
This distinction also allows the solver to reuse scores for crucibles that a
swap does not change.

```python
from smelter_optimisation import AdditiveObjectiveFunction, NextAscentSolver, SwapTwoPotsRule

class HighAluminiumCount(AdditiveObjectiveFunction):
    """Count crucibles meeting an aluminium threshold."""

    def evaluate_crucible(self, crucible):
        return float(crucible.avg_al >= 99.75)

solver = NextAscentSolver(SwapTwoPotsRule(), objective=HighAluminiumCount())
```

This threshold objective changes when a swap moves a crucible across 99.75%.
Summing plain average aluminium over equally sized groups would be constant
under swaps. The default rule also accounts for iron and price tiers.

See the [mathematical model](mathematics.md) for the pricing equations.

## Default quality scoring

`QualityObjective` is the default additive rule. Each quality tier gives a
minimum average aluminium percentage, a maximum average iron percentage and a
value. The rule awards the highest qualifying paid tier, using the configured
numerical tolerance for threshold comparisons. The first row is a sentinel and
is not paid; if no later row qualifies, the value is zero. Whether that first
row should be payable remains unconfirmed.

The caller supplies the tier data. By default, the solver loads the bundled
`quality.csv` through `load_quality_tiers`; custom tiers can be passed to
`QualityObjective` in increasing quality order.

## Incremental scoring of swaps

For the built-in swap rule and an additive objective that inherits the normal
whole-arrangement sum, `AdditiveEvaluator` keeps one score per current
crucible. For each proposed swap it recomputes the two changed crucibles,
combines those values with the cache, and sums them in the same order as a full
evaluation. It changes the cached solution and values only when the solver
accepts that swap. Rejected moves leave the cache untouched.

Custom neighbourhoods, non-additive objectives, and additive objectives that
override whole-arrangement `evaluate` use full evaluation instead. Set
`incremental=False` to use full evaluation explicitly. See the
[swap architecture](swap-architecture.md) for how a candidate swap is made.
