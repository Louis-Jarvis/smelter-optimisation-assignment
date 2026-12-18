# 📊 Solver benchmark

- 🗓️ Report directory (UTC): `2026-12-18-11-30-14`
- 🔖 Source commit: `64b802c1607af34fa5792ee0dc082423fc0e63c0`
- Runner: Linux / X64; Python 3.11.18; Poetry 2.5.3
- Data: bundled `initial_solution.csv` and `quality.csv`
- 🎯 Objective: monetary quality-tier value, with a squared-progress bonus for the fifth solver
- Search score: S = F + 0.0001 × sum(p²) for squared progress; S = F for the other solvers. F is monetary value and p is bottleneck progress to the next tier. Combined scores are not prices; the table reports monetary value separately.
- Budget: 500 candidate evaluations per solver; random restart seed 0
- ⏱️ Timing: one run per solver; hosted-runner load can affect elapsed times.

![Best search score against candidate evaluations](comparison.png)

| Solver | Starting score | Best score | Monetary value ($) | Evaluations | Elapsed (s) | Stopping reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Next ascent | 736.250000 | 811.460000 | 811.46 | 500 | 0.052 | budget_exhausted |
| Steepest ascent | 736.250000 | 780.780000 | 780.78 | 500 | 0.051 | budget_exhausted |
| Sweep next ascent | 736.250000 | 822.460000 | 822.46 | 500 | 0.051 | budget_exhausted |
| Next ascent with random restarts | 736.250000 | 811.460000 | 811.46 | 500 | 0.055 | budget_exhausted |
| Next ascent with squared progress | 736.250719 | 780.330738 | 780.33 | 500 | 1.319 | budget_exhausted |

## Solver settings

- **Next ascent**: `algorithm=NextAscentSolver, max_iter=500, neighbourhood=SwapTwoPotsRule, record_history=True, objective=QualityObjective, incremental=True`
- **Steepest ascent**: `algorithm=SteepestAscentSolver, max_iter=500, neighbourhood=SwapTwoPotsRule, record_history=True, objective=QualityObjective, incremental=True`
- **Sweep next ascent**: `algorithm=SweepNextAscentSolver, max_iter=500, neighbourhood=SwapTwoPotsRule, record_history=True, objective=QualityObjective, incremental=True, prune_rejections=False`
- **Next ascent with random restarts**: `algorithm=RandomRestartSolver, max_iter=500, seed=0, max_restarts=3, record_history=True, start_policy=initial_then_random, starts_attempted=1, completed_ascents=0, target_completed=None, max_iter_per_ascent=None, ascent=NextAscentSolver, neighbourhood=SwapTwoPotsRule, objective=QualityObjective, incremental=True`
- **Next ascent with squared progress**: `algorithm=NextAscentSolver, max_iter=500, neighbourhood=SwapTwoPotsRule, record_history=True, objective=SquaredProgressObjective, incremental=True`

The graph shows the best score seen, including initial and restart-start scores. Only candidate evaluations count against the budget. Budget exhaustion is expected when the search reaches its limit. Curves may overlap, including when random restarts have not yet occurred. Squared progress uses full arrangement scoring because it overrides evaluate; the incremental setting records the requested option, not whether caching was used.
