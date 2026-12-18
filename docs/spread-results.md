# Spread penalty assignment

## (a) Mathematical formulation

Let the three pot identifiers in crucible \(c\) be \(x_{c1}, x_{c2}, x_{c3}\). For maximum spread \(s\), define

$$s_c=\max(x_{c1}, x_{c2}, x_{c3})-\min(x_{c1}, x_{c2}, x_{c3}), \qquad e_c=\max(0,s_c-s).$$

If \(g(\overline{Al},\overline{Fe})\) is the original quality-based value, the penalized value is

$$\boxed{g''(\overline{Al},\overline{Fe},x_{c1},x_{c2},x_{c3},s)=g(\overline{Al},\overline{Fe})-\lambda e_c}.$$

Maximize the total score \(F_s(X)=\sum_{c=1}^{17}g''_c\), with \(\lambda=17\times72.56+1=1234.52\) dollars per excess spread unit.

The greatest possible raw value for 17 crucibles is \$1,233.52 because each is worth at most \$72.56. A violation of the integer spread limit contributes at least one unit of excess. Thus any infeasible arrangement scores at most \$1,233.52 − \$1,234.52 = −\$1.00, while each feasible arrangement has a nonnegative score. A decrease in total excess by at least one unit always increases the penalized score, even if raw value decreases. Among arrangements with the same total excess, the raw value determines their ranking.

For example, pots (1, 5, 9) have spread 8. For \(s=6\), subtract \$2,469.04 from the original crucible value. For \(s=8\) and \(s=11\), the penalty is zero. The same formula applies to crucibles whose original value is zero.

The coefficient is a bound for this 51-pot assignment. It ensures that feasibility dominates raw value. A heuristic search can still become trapped in a local optimum.

## (b) Implementation

- `Crucible.spread` computes the difference between the maximum and minimum stable pot identifiers.
- `calc_crucible_value(crucible, max_spread=s)` applies the fixed linear penalty after evaluating the original composition price. Omitting `max_spread` preserves the original objective.
- `NextAscentSolver`, `SteepestAscentSolver` and `RandomRestartSolver` accept a keyword-only `max_spread`. Initial arrangements, swap candidates and shuffled starts use that same objective. Their `optimal_value`, `objective_value_history` and `best_so_far_history` are penalized scores in spread mode.
- Swap generation and random shuffling are unchanged. The search can score infeasible arrangements and retain a feasible incumbent when one has been found.
- The original pricing convention is preserved. When only the lowest row of `quality.csv` qualifies, the existing implementation assigns zero value. The assignment's price-tier ambiguity is therefore reflected in every reported total.

## (c) Best feasible arrangements found

The consecutive starting partition has raw value \$736.25 and spread 2 in every crucible. It was included as the feasible incumbent for each limit. The results below are the best found within the recorded finite search effort and carry no guarantee of global optimality.

Every submitted result was independently verified against the bundled CSV data. All 51 pots appear exactly once in 17 groups of three, each group satisfies its spread limit, and its value matches the original pricing convention. Pot numbers in this submission run from 1 to 51, while the software indexes them from 0 to 50. Adding one to every identifier leaves spread unchanged.

| Maximum allowed spread | Raw profit | Total penalty | Penalized score | Maximum observed spread | Best seed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | \$824.73 | \$0.00 | \$824.73 | 6 | 0 |
| 8 | \$826.19 | \$0.00 | \$826.19 | 8 | 0 |
| 11 | \$832.28 | \$0.00 | \$832.28 | 11 | 0 |

### Maximum spread 6

| Crucible | Pots | Average Al (%) | Average Fe (%) | Spread | Raw value | Penalty | Penalized value |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1, 3, 4 | 99.770000 | 0.290000 | 3 | \$57.35 | \$0.00 | \$57.35 |
| 2 | 2, 5, 6 | 99.550000 | 0.526667 | 4 | \$48.71 | \$0.00 | \$48.71 |
| 3 | 7, 8, 9 | 99.500000 | 0.440000 | 2 | \$48.71 | \$0.00 | \$48.71 |
| 4 | 10, 13, 16 | 99.410000 | 0.706667 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 5 | 11, 12, 15 | 99.516667 | 0.503333 | 4 | \$48.71 | \$0.00 | \$48.71 |
| 6 | 14, 18, 20 | 99.620000 | 0.710000 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 7 | 17, 19, 21 | 99.586667 | 0.630000 | 4 | \$44.53 | \$0.00 | \$44.53 |
| 8 | 22, 25, 28 | 99.416667 | 0.530000 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 9 | 23, 27, 29 | 99.443333 | 0.563333 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 10 | 24, 26, 30 | 99.786667 | 0.420000 | 6 | \$57.35 | \$0.00 | \$57.35 |
| 11 | 31, 34, 36 | 99.500000 | 0.496667 | 5 | \$48.71 | \$0.00 | \$48.71 |
| 12 | 32, 33, 37 | 99.543333 | 0.406667 | 5 | \$48.71 | \$0.00 | \$48.71 |
| 13 | 35, 40, 41 | 99.773333 | 0.433333 | 6 | \$57.35 | \$0.00 | \$57.35 |
| 14 | 38, 39, 44 | 99.400000 | 0.616667 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 15 | 42, 45, 47 | 99.506667 | 0.370000 | 5 | \$48.71 | \$0.00 | \$48.71 |
| 16 | 43, 48, 49 | 99.530000 | 0.423333 | 6 | \$48.71 | \$0.00 | \$48.71 |
| 17 | 46, 50, 51 | 99.413333 | 0.413333 | 5 | \$44.53 | \$0.00 | \$44.53 |
| **Total** | | | | | **\$824.73** | **\$0.00** | **\$824.73** |

### Maximum spread 8

| Crucible | Pots | Average Al (%) | Average Fe (%) | Spread | Raw value | Penalty | Penalized value |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1, 3, 4 | 99.770000 | 0.290000 | 3 | \$57.35 | \$0.00 | \$57.35 |
| 2 | 2, 5, 6 | 99.550000 | 0.526667 | 4 | \$48.71 | \$0.00 | \$48.71 |
| 3 | 7, 8, 9 | 99.500000 | 0.440000 | 2 | \$48.71 | \$0.00 | \$48.71 |
| 4 | 10, 13, 18 | 99.546667 | 0.716667 | 8 | \$44.53 | \$0.00 | \$44.53 |
| 5 | 11, 12, 19 | 99.416667 | 0.630000 | 8 | \$44.53 | \$0.00 | \$44.53 |
| 6 | 14, 17, 21 | 99.620000 | 0.490000 | 7 | \$48.71 | \$0.00 | \$48.71 |
| 7 | 15, 16, 20 | 99.550000 | 0.713333 | 5 | \$44.53 | \$0.00 | \$44.53 |
| 8 | 22, 23, 29 | 99.396667 | 0.636667 | 7 | \$44.53 | \$0.00 | \$44.53 |
| 9 | 24, 26, 30 | 99.786667 | 0.420000 | 6 | \$57.35 | \$0.00 | \$57.35 |
| 10 | 25, 27, 33 | 99.373333 | 0.513333 | 8 | \$44.53 | \$0.00 | \$44.53 |
| 11 | 28, 32, 34 | 99.566667 | 0.516667 | 6 | \$48.71 | \$0.00 | \$48.71 |
| 12 | 31, 36, 39 | 99.373333 | 0.623333 | 8 | \$44.53 | \$0.00 | \$44.53 |
| 13 | 35, 38, 42 | 99.576667 | 0.493333 | 7 | \$48.71 | \$0.00 | \$48.71 |
| 14 | 37, 40, 41 | 99.820000 | 0.230000 | 4 | \$57.35 | \$0.00 | \$57.35 |
| 15 | 43, 46, 48 | 99.750000 | 0.406667 | 5 | \$57.35 | \$0.00 | \$57.35 |
| 16 | 44, 45, 50 | 99.403333 | 0.403333 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 17 | 47, 49, 51 | 99.266667 | 0.430000 | 4 | \$41.53 | \$0.00 | \$41.53 |
| **Total** | | | | | **\$826.19** | **\$0.00** | **\$826.19** |

### Maximum spread 11

| Crucible | Pots | Average Al (%) | Average Fe (%) | Spread | Raw value | Penalty | Penalized value |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1, 3, 4 | 99.770000 | 0.290000 | 3 | \$57.35 | \$0.00 | \$57.35 |
| 2 | 2, 5, 6 | 99.550000 | 0.526667 | 4 | \$48.71 | \$0.00 | \$48.71 |
| 3 | 7, 8, 9 | 99.500000 | 0.440000 | 2 | \$48.71 | \$0.00 | \$48.71 |
| 4 | 10, 17, 21 | 99.690000 | 0.476667 | 11 | \$52.44 | \$0.00 | \$52.44 |
| 5 | 11, 12, 15 | 99.516667 | 0.503333 | 4 | \$48.71 | \$0.00 | \$48.71 |
| 6 | 13, 22, 24 | 99.490000 | 0.706667 | 11 | \$44.53 | \$0.00 | \$44.53 |
| 7 | 14, 19, 23 | 99.453333 | 0.746667 | 9 | \$41.53 | \$0.00 | \$41.53 |
| 8 | 16, 20, 25 | 99.350000 | 0.743333 | 9 | \$41.53 | \$0.00 | \$41.53 |
| 9 | 18, 28, 29 | 99.540000 | 0.440000 | 11 | \$48.71 | \$0.00 | \$48.71 |
| 10 | 26, 31, 32 | 99.526667 | 0.450000 | 6 | \$48.71 | \$0.00 | \$48.71 |
| 11 | 27, 30, 37 | 99.776667 | 0.330000 | 10 | \$57.35 | \$0.00 | \$57.35 |
| 12 | 33, 38, 39 | 99.373333 | 0.693333 | 6 | \$44.53 | \$0.00 | \$44.53 |
| 13 | 34, 40, 41 | 99.753333 | 0.396667 | 7 | \$57.35 | \$0.00 | \$57.35 |
| 14 | 35, 36, 44 | 99.526667 | 0.530000 | 9 | \$48.71 | \$0.00 | \$48.71 |
| 15 | 42, 45, 50 | 99.433333 | 0.370000 | 8 | \$44.53 | \$0.00 | \$44.53 |
| 16 | 43, 46, 48 | 99.750000 | 0.406667 | 5 | \$57.35 | \$0.00 | \$57.35 |
| 17 | 47, 49, 51 | 99.266667 | 0.430000 | 4 | \$41.53 | \$0.00 | \$41.53 |
| **Total** | | | | | **\$832.28** | **\$0.00** | **\$832.28** |

## Reproduce the search

Use the headless experiment from the repository root. It runs each spread independently from the consecutive starting partition, using the existing random-restart next-ascent solver. To reproduce the submitted arrangements, install the locked dependencies and run the winning seed for all three limits.

```bash
poetry install
poetry run python -m scripts.spread_experiment --seed 0 \
  --budget 20000 --max-restarts 20 > /tmp/spread-replay.json
```

The original recorded campaign used Python 3.12.16, NumPy 2.5.5 and pandas 3.1.2, with both libraries outside the dependency ranges in `pyproject.toml`. To repeat its search settings, pass `--seed 0 --seed 1 --seed 2` in the same experiment command. A 2,000-evaluation pilot at spread 6 and seed 0 took 1.74 seconds and found \$782.24. The main campaign used 20,000 candidate evaluations and up to 20 additional starts per run, with seeds 0, 1 and 2 for each spread. These finite limits were selected after the pilot to keep the experiment practical. Each shuffled starting score counts as one evaluation. All nine runs reached one additional shuffled start before exhausting their budgets. For each limit the three seeds reached the same best feasible value, and the first seed's best solution was retained.

| Spread | Seed | Candidate evaluations | Additional starts scored | Elapsed seconds | Stopping reason | Raw value | Penalty | Penalized score | Feasible |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| 6 | 0 | 20,000 | 1 | 43.11 | `budget_exhausted` | \$824.73 | \$0.00 | \$824.73 | Yes |
| 6 | 1 | 20,000 | 1 | 49.58 | `budget_exhausted` | \$824.73 | \$0.00 | \$824.73 | Yes |
| 6 | 2 | 20,000 | 1 | 33.99 | `budget_exhausted` | \$824.73 | \$0.00 | \$824.73 | Yes |
| 8 | 0 | 20,000 | 1 | 43.74 | `budget_exhausted` | \$826.19 | \$0.00 | \$826.19 | Yes |
| 8 | 1 | 20,000 | 1 | 52.99 | `budget_exhausted` | \$826.19 | \$0.00 | \$826.19 | Yes |
| 8 | 2 | 20,000 | 1 | 55.11 | `budget_exhausted` | \$826.19 | \$0.00 | \$826.19 | Yes |
| 11 | 0 | 20,000 | 1 | 65.81 | `budget_exhausted` | \$832.28 | \$0.00 | \$832.28 | Yes |
| 11 | 1 | 20,000 | 1 | 62.41 | `budget_exhausted` | \$832.28 | \$0.00 | \$832.28 | Yes |
| 11 | 2 | 20,000 | 1 | 35.52 | `budget_exhausted` | \$832.28 | \$0.00 | \$832.28 | Yes |

Total actual effort for the original campaign was 180,000 evaluations and 442.26 elapsed solver seconds across 9 runs.

A separate seed-0 verification used Python 3.12.16, NumPy 1.26.4 and pandas 2.2.3 (the versions of both libraries in `poetry.lock`). All three complete best arrangements and their run summaries reproduced exactly, apart from elapsed time. An independent calculation from the original CSV data confirmed each replayed partition, composition, spread, raw value and penalty. Each verification run exhausted its 20,000-evaluation budget after scoring one additional start. Elapsed solver times were 90.64, 51.50 and 70.61 seconds for spreads 6, 8 and 11 respectively. The verification used an additional 60,000 evaluations.

The [machine-readable results](spread-results.json) include the unrounded compositions for each best arrangement and summary scores, seed, restart count and timing for every run in the original campaign.
