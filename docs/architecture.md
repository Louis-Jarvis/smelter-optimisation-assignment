# Package Architecture

```mermaid
flowchart TD
    Restart -->|runs each start through| Next
    Initial["initial_solution.csv"] -->|supplies pot composition| Data
    Data -->|constructs| Models["models · Pot and Crucible"]
    Next -->|commits first improvement| Shared["Shared solver loop · evaluation, history, stopping"]
    Steepest -->|commits best swap after a scan| Shared
    Shared -->|generates candidates| Swap["neighbourhood_rule.SwapTwoPotsRule"]
    Swap -->|swaps pots across crucibles| Models
    Shared -->|scores arrangements| Objective["ObjectiveFunction"]
    Objective -->|default rule| Value["QualityObjective"]
    Quality["quality.csv"] -->|supplies thresholds and prices| DataQuality["utils.load_quality_tiers"]
    DataQuality -->|provides tiers| Value
    Value -->|uses pot composition| Models
```

1. The [loader](api_reference/utils.md) reads `initial_solution.csv` to construct
   [pots and crucibles](api_reference/models.md).
2. The [solvers](api_reference/solver.md) request candidates from the
   [swap neighbourhood](api_reference/neighbourhood.md) and score each candidate
   with a scoring rule. The default adds crucible values using thresholds and prices
   from `quality.csv`.
3. Next ascent takes the first swap that improves the score beyond the configured
   tolerance. Steepest ascent scans the full neighbourhood and takes the highest
   scoring improving swap, using the first occurrence to break ties.
4. The shared loop counts each candidate evaluation and stops at the budget or
   after a full scan finds no improvement. If the budget interrupts the scan,
   the solver returns the best arrangement it has scored. History starts at
   evaluation zero with the initial arrangement's score.
5. The restart solver starts another next-ascent run after local convergence
   if its restart limit and budget allow. Each shuffled starting score uses
   no candidate evaluations. The solver combines all scores into one best-so-far curve
   and retains the best arrangement across runs.

## Worked example with an exact optimum

Start with two crucibles containing pots 0–2 and 3–5 respectively. The
aluminium percentages in pot order are 99.2, 99.8, 99.7, 99.2, 100 and 100.
Iron makes up the remainder of each pot. The starting value is
\$48.71 + \$52.44 = \$101.15.

To check the optimum, pair pot 0 with each of the ten possible pairs from
pots 1–5 and put the three remaining pots in the second crucible. This covers
every arrangement up to exchanging the two crucibles. The highest total is
\$44.53 + \$72.56 = **\$117.09**. Two arrangements reach it:

- `{0, 1, 3} | {2, 4, 5}`
- `{0, 2, 3} | {1, 4, 5}`

With enough budget, next ascent reaches the first arrangement in 17 candidate
evaluations and steepest ascent reaches the second in 18. Each count includes
the final scan for further improvements.

## How the solver scores an arrangement

A scoring rule tells the solver what “better” means. The usual rule looks up the
price for each crucible and adds those prices. A different rule can score the
whole arrangement instead; the solver still follows the same search steps.

```mermaid
flowchart LR
    A["Starting arrangement"] --> S["Solver tries a swap"]
    S --> O["Scoring rule"]
    O --> C{"Better score?"}
    C -->|Yes| K["Keep the improvement"]
    C -->|No| S
```

The default quality rule keeps the existing treatment of the first price row:
that row is skipped and a crucible that qualifies for no other row scores zero.
The original assignment still needs to confirm whether that row is payable.
Thresholds include the existing numerical tolerance. The solver rejects scores
that are not finite numbers.

Pass a custom scoring rule to any solver using its `objective` argument. A rule
that can score each crucible separately can use `AdditiveObjectiveFunction`;
a rule that needs the whole arrangement can use `ObjectiveFunction` directly.
See the [objective architecture](objective-architecture.md) for the interfaces,
default pricing, and incremental scoring.


For example, a rule that rewards the first pot's index can inspect the whole
arrangement. Pass an instance to a solver; its default rule uses the bundled
quality tiers instead.

```python
from smelter_optimisation import ObjectiveFunction, NextAscentSolver, SwapTwoPotsRule

class FirstPotObjective(ObjectiveFunction):
    """Prefer arrangements whose first pot has a higher index."""

    def evaluate(self, crucibles):
        return float(crucibles[0].pots[0].index)

solver = NextAscentSolver(SwapTwoPotsRule(), objective=FirstPotObjective())
```

To use different quality tiers, construct `QualityObjective` with rows of
`(minimum aluminium, maximum iron, value)` in increasing quality order. The
first row is a sentinel and does not pay a value.

## How a swap is made

The swap rule checks each pair of different crucibles once. For the bundled
arrangement, 17 crucibles with three pots each give 1,224 possible swaps. See
the [swap architecture](swap-architecture.md) for an example, the class
responsibilities, and how the implementation uses memory.

## How the solver avoids rescoring every crucible

For additive scoring rules, the solver remembers the current value of each
crucible. It scores only the two changed crucibles for a candidate swap, and
updates the saved values if the move is accepted. The total is summed in the
same order as full scoring. Whole-arrangement rules and custom neighbourhoods
use full scoring; pass `incremental=False` to do so explicitly.
