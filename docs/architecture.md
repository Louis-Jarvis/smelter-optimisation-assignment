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

## How sweep next ascent works

The sweep solver checks swaps in a fixed order. When a swap improves the
current arrangement, it keeps the improvement and checks the next swap against
the updated arrangement. After reaching the end, it starts another sweep. A
complete sweep without an improvement shows that no single swap can improve
the current arrangement; it does not prove the global best has been found.

```mermaid
flowchart TD
    A["Start a sweep"] --> B["Check the next swap"]
    B --> C{"Does it improve the score?"}
    C -->|Yes| D["Keep the new arrangement"]
    C -->|No| E{"More swaps?"}
    D --> E
    E -->|Yes| B
    E -->|No, an improvement was found| A
    E -->|No improvement in the sweep| F["Stop at a local optimum"]
```

The evaluation limit can stop a sweep early. In that case, the result reports
that the limit was reached rather than claiming a local optimum. Set
`max_iter=None` to let this solver continue until it completes a sweep with no
improvement.

## How random restarts use a chosen solver

A random restart runs an ascent solver from several arrangements and keeps the
best value found. By default the first run uses the supplied arrangement and
later runs shuffle its pots. Set `start_policy="random"` to shuffle every start;
a seed makes those starts repeatable.

```mermaid
flowchart TD
    A["Choose a starting arrangement"] --> B["Run the chosen ascent solver"]
    B --> C["Record the result and elapsed time"]
    C --> D{"More completed searches needed?"}
    D -->|Yes| A
    D -->|No| E["Return the best value found"]
```

Pass a zero-argument `ascent_factory` to choose a compatible solver and its
settings. The factory is responsible for its own scoring rule and neighbourhood.
For example, a factory can create a `SweepNextAscentSolver` for each start.
`target_completed=200` requests 200 searches that reach a local optimum;
`max_iter=None` removes the overall candidate limit. A truncated search is
reported but is not counted as a completed local optimum. An optional
`max_iter_per_ascent` limits each search separately.

Each run reports its start and final arrangement, scores, counts, convergence
and elapsed time. The wrapper also reports its overall elapsed time, which
includes orchestration; do not add the per-run durations to it. A restart start
is scored separately and does not consume a candidate evaluation.

## When the solver can skip a rejected swap

A rejected swap affects only two crucibles. If neither crucible has changed and
its scoring rule is deterministic and additive, that swap still cannot improve
the current arrangement. The sweep solver can remember that rejection and skip
it on a later sweep. When either crucible changes, it checks the swap again.

```mermaid
flowchart TD
    A["Previously rejected swap"] --> B{"Have either crucible changed?"}
    B -->|No| C["Skip the swap"]
    B -->|Yes| D["Score the swap again"]
```

Set `prune_rejections=True` to enable this optional behavior. It requires the
standard swap rule, incremental scoring and a deterministic additive scoring
rule; custom rules must explicitly declare `deterministic = True` on their
class. The rule and its configuration must remain fixed during a run. Skipped
moves do not count as candidate evaluations and are reported separately in
`skipped_move_count`. Near the improvement tolerance, floating-point rounding
can affect whether two otherwise equivalent searches make the same decision.
