# Mathematical model

## Arrangement and constraints

Let $P$ be the set of 51 distinct pot IDs and $x=(C_0,\ldots,C_{16})$ an
arrangement into 17 crucibles. Each pot occurs exactly once:

$$
|C_c|=3,\qquad C_c\cap C_d=\varnothing\ (c\ne d),\qquad
\bigcup_{c=0}^{16} C_c=P.
$$

Swapping one pot from each of two crucibles preserves these constraints.
`Solution` checks group sizes and unique IDs; supplying `expected_pot_ids`
also checks the complete inventory. The bundled loader supplies IDs 0–50.

## Composition

Let $a_p$ and $f_p$ be the aluminium and iron percentages of pot $p$.
For a crucible containing $n_c$ pots, the implementation uses arithmetic means:

$$
\bar a_c=\frac{1}{n_c}\sum_{p\in C_c}a_p,\qquad
\bar f_c=\frac{1}{n_c}\sum_{p\in C_c}f_p.
$$

For the assignment, $n_c=3$. Percentages use the 0–100 scale. This assumes equal
contributions from each pot; the model has no pot mass or weighted blending.
The bundled aluminium and iron measurements are separate inputs and need not
sum to 100. Only the constructed six-pot example sets iron to \$100-a_p$.

## Price and objective

Let $q$ be the number of rows in `quality.csv`, indexed from 0.
Row $k$ specifies minimum aluminium $A_k$, maximum iron $F_k$,
and price $v_k$. With $\epsilon=10^{-6}$, the paid qualifying rows are

$$
K_c=\{k\in\{1,\ldots,q-1\}:\bar a_c\ge A_k-\epsilon,
\quad \bar f_c\le F_k+\epsilon\}.
$$

The default rule searches rows in reverse order and pays the highest qualifying
row. Tiers are ordered with nondecreasing aluminium thresholds and values,
and nonincreasing iron limits:

$$
V(C_c)=\begin{cases}v_{\max K_c},&K_c\ne\varnothing,\\0,&K_c=\varnothing.\end{cases}
\qquad
\max_x F(x),\quad F(x)=\sum_{c=0}^{16}V(C_c).
$$

Row 0 is deliberately excluded to preserve the existing implementation. It
contains a \$10 price in the CSV, but the code treats it as a sentinel. Whether
the original assignment intended it to be paid remains unconfirmed. These
scores reproduce the current rule.

The [worked example](worked-example.md) calculates a price from the means.

## Search neighbourhood and acceptance

The neighbourhood exchanges one pot between two different crucibles.
There are $\binom{17}{2}\times3^2=1{,}224$ candidate swaps in a full scan.
The [neighbourhood reference](api_reference/neighbourhood.md) defines the swap
with zero-based indices.

A move from $x$ to $y$ is accepted only if

$$
F(y)-F(x)>\epsilon.
$$

Next ascent selects the first improvement, steepest ascent selects the best
improvement in a full scan, and sweep next ascent continues through the move
order after accepting an improvement. Their evaluation budgets count scored
candidates, including rejected ones. Initial scores and shuffled starting
scores do not consume that budget.

For additive scoring, a swap changes only two crucible contributions:

$$
\Delta F=V(C'_i)+V(C'_j)-V(C_i)-V(C_j).
$$

The implementation caches unchanged contributions and sums the resulting values
in crucible order to preserve full-scoring arithmetic. See
[objective architecture](objective-architecture.md).

A full scan without an improvement proves a local optimum for this neighbourhood
and tolerance. Reaching the budget makes no such claim. Only exhaustive checking
of the small [worked example](worked-example.md) establishes its global optimum.
