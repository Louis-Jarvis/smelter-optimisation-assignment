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
    Squared["SquaredProgressObjective"] -->|extends pricing with progress| Quality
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
is not paid; if no later row qualifies, the value is zero. Squared-progress
scoring uses this row as an unpaid baseline too.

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

## Squared progress towards the next tier

`SquaredProgressObjective` is a separate class that retains quality-tier revenue
and adds a small incentive to move across a price plateau. It measures the
current composition's position between thresholds. It does not estimate a
finite-difference gradient from successive solutions.

### Monetary value and tier selection

Let \(a_c\) and \(f_c\) be crucible \(c\)'s average aluminium and iron percentages.
The code uses percentage values such as \(99.55\), rather than fractions such as
\(0.9955\). Row \(j\) of the quality table contains aluminium minimum \(A_j\),
iron maximum \(I_j\), and price \(V_j\). Rows \(1,\ldots,K\) are paid tiers;
row \(0\) is the unpaid sentinel. A paid tier qualifies when

\[
a_c \ge A_j-\varepsilon,\qquad f_c \le I_j+\varepsilon,
\qquad \varepsilon=10^{-6}.
\]

Choose the highest qualifying paid row, or set \(j_c=0\) if none qualifies.
Monetary value is

\[
v_c =
\begin{cases}
0, & j_c=0,\\
V_{j_c}, & j_c\ge1,
\end{cases}
\qquad
F(x)=\sum_{c=1}^{n}v_c.
\]

The sentinel's price is ignored, even though the bundled row contains a value.
The [mathematical model](mathematics.md) explains the original pricing model.

### Normalised progress and equal thresholds

For a crucible below the highest tier, put \(j=j_c\) and define
\(\operatorname{clip}(z)=\min(1,\max(0,z))\). Progress towards the next
aluminium minimum is

\[
r_{A,c} =
\begin{cases}
\operatorname{clip}\!\left(\dfrac{a_c-A_j}{A_{j+1}-A_j}\right),
    & A_{j+1}>A_j,\\
1, & A_{j+1}=A_j\text{ and }a_c\ge A_{j+1}-\varepsilon,\\
0, & A_{j+1}=A_j\text{ and }a_c<A_{j+1}-\varepsilon.
\end{cases}
\]

Iron must decrease, so its numerator and denominator run in the opposite
direction:

\[
r_{I,c} =
\begin{cases}
\operatorname{clip}\!\left(\dfrac{I_j-f_c}{I_j-I_{j+1}}\right),
    & I_{j+1}<I_j,\\
1, & I_{j+1}=I_j\text{ and }f_c\le I_{j+1}+\varepsilon,\\
0, & I_{j+1}=I_j\text{ and }f_c>I_{j+1}+\varepsilon.
\end{cases}
\]

An equal threshold therefore counts as complete only when it is satisfied.
This avoids division by zero without awarding progress to a crucible that
fails that constraint. Nonzero intervals use the raw percentages above;
\(\varepsilon\) affects tier selection and equal-threshold checks, rather
than shifting every normalisation interval.

Both constraints must be met for a tier to pay, so the bottleneck determines
progress:

\[
p_c =
\begin{cases}
\min(r_{A,c},r_{I,c}), & j_c<K,\\
1, & j_c=K.
\end{cases}
\]

When no paid tier qualifies, use row \(0\)'s thresholds as the starting point.
Values below that baseline clamp to zero. At the highest tier there is no next
target, so progress stays at one. On reaching an intermediate tier, progress
is recalculated towards the following tier.

### Bounded weighted objective

The solver maximises

\[
\boxed{S(x)=F(x)+\lambda\sum_{c=1}^{n}p_c^2},
\qquad \lambda=10^{-4}.
\]

The implementation names this fixed weight `LAMBDA`. The bonus is a search
incentive; \(S\) is not a price. Report \(F\) separately when comparing
monetary outcomes.

Constructor inputs must contain a sentinel and at least one paid row. All
entries must be finite; aluminium minima and prices cannot decrease, and iron
maxima cannot increase. Values must be whole cents (checked within \(10^{-7}\)
cents), and `evaluate` accepts at most 17 crucibles. Unsupported inputs raise
`ValueError`.

Since \(0\le p_c\le1\),

\[
0\le \lambda\sum_{c=1}^{n}p_c^2\le17\lambda=0.0017<0.01.
\]

For two arrangements with whole-cent monetary totals, any positive monetary
difference is at least \(0.01\). Even the worst possible bonus difference leaves

\[
F(y)>F(x)\quad\Longrightarrow\quad
S(y)-S(x)\ge0.01-0.0017=0.0083>0.
\]

Thus the bonus can rank equal-revenue arrangements without reversing a
one-cent monetary improvement. The solver separately requires a score increase
**greater than** `TOL = 1e-6` to accept a move. Very small progress improvements
can still be rejected. For example, changing one crucible from \(p=0\) to
\(p=0.1\) adds exactly \(10^{-6}\) in exact arithmetic, which does not exceed that tolerance.
Here the tolerance applies to score differences; in tier checks it applies to
percentage points.

### Worked example: why square the progress?

Take two crucibles in the bundled tier paying \$48.71, with current thresholds
\((99.50,0.53)\) and next thresholds \((99.65,0.50)\).

| Arrangement | Crucible | Aluminium (%) | Iron (%) | \(r_A\) | \(r_I\) | \(p\) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | A | 99.55 | 0.515 | \(1/3\) | \(1/2\) | \(1/3\) |
| Balanced | B | 99.55 | 0.515 | \(1/3\) | \(1/2\) | \(1/3\) |
| Concentrated | A | 99.60 | 0.505 | \(2/3\) | \(5/6\) | \(2/3\) |
| Concentrated | B | 99.50 | 0.525 | \(0\) | \(1/6\) | \(0\) |

For balanced crucible A, the calculations are

\[
r_A=\frac{99.55-99.50}{99.65-99.50}=\frac13,
\qquad
r_I=\frac{0.53-0.515}{0.53-0.50}=\frac12,
\qquad p=\frac13.
\]

Both arrangements have \(F=2(48.71)=97.42\). A linear bonus cannot distinguish
them because \(1/3+1/3=2/3+0\). Squaring gives

\[
S_{\mathrm{balanced}}=97.42+10^{-4}\left(\frac19+\frac19\right)
\approx97.420022222,
\]

\[
S_{\mathrm{concentrated}}=97.42+10^{-4}\left(\frac49+0\right)
\approx97.420044444.
\]

The concentrated state gains about \(2.22\times10^{-5}\), which exceeds the
acceptance tolerance. Squaring favours concentrating bottleneck progress in
this example; it does not guarantee that the resulting search finds more
revenue within a fixed evaluation budget.

### Boundary examples

- **No paid tier:** at \(a=99.00\), \(f=0.90\), use sentinel \((95,5)\) and
  first paid thresholds \((99.1,0.81)\). Then \(r_A=4/4.1\approx0.97561\),
  \(r_I=4.1/4.19\approx0.97852\), and \(p\approx0.97561\). Monetary value
  remains zero; the search score is approximately \(0.0000951814\).
- **Equal aluminium thresholds:** from \((99.1,0.81)\) to \((99.1,0.79)\),
  a crucible at \((99.1,0.80)\) has \(r_A=1\), \(r_I=0.5\). Its score is
  \(21.25+10^{-4}(0.5)^2=21.250025\). With custom rows \((95,5,0)\) and
  \((95,4,1)\), a crucible at \((94,4.5)\) instead has \(r_A=0\) and
  receives no bonus. Equal iron thresholds follow the corresponding upper-bound
  check in the piecewise equation.
- **Highest tier:** at \((99.9,0.30)\), \(F=72.56\), \(p=1\), and
  \(S=72.5601\). Further purity improvements add no bonus.

### Compare the objectives

Use the same starting arrangement and candidate budget:

```bash
poetry run python -m scripts.arena --compare-objectives --budget 500
```

This runs next ascent once per objective. Output reports starting and best
search scores to six decimal places, plus the monetary value of the
best-scoring arrangement. Add `--plot comparison.png` to save both score curves.
The bonus is small relative to monetary totals, so it may be hard to see on the
shared vertical scale.

`SquaredProgressObjective` overrides `evaluate` to enforce the 17-crucible
limit. Under the current evaluator selection rules, that override uses full
arrangement scoring, while the default quality objective can use cached swap
scores. Runtime differences therefore include evaluation overhead as well as
changes to the search path. See the [Arena guide](arena.md) for the automated
five-run report and its interpretation.
