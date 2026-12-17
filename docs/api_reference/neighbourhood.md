# Neighbourhood Rule

A neighbourhood rule yields candidate arrangements for a solver to evaluate.
The following mathematical description corresponds to a simple swap-based
implementation of one particular neighbourhood rule; other rules can generate
different neighbourhoods. See the [swap architecture](../swap-architecture.md)
for a worked example and memory considerations.

Let $x_{c,p}$ denote the pot at position $p$ in crucible $c$ of the current
arrangement $x$. For $m$ crucibles, let $n_c$ be the number of pots in
crucible $c$. Indices are zero-based. A move selects two different crucibles
$c_1 < c_2$ and one pot position in each:

$$
0 \leq c_1 < c_2 < m, \qquad
0 \leq p_1 < n_{c_1}, \qquad 0 \leq p_2 < n_{c_2}.
$$

The resulting arrangement $y = y(x, c_1, p_1, c_2, p_2)$ exchanges those
pots and leaves every other position unchanged:

$$
y_{c,p} =
\begin{cases}
x_{c_2,p_2}, & \text{if } (c,p) = (c_1,p_1), \\
x_{c_1,p_1}, & \text{if } (c,p) = (c_2,p_2), \\
x_{c,p}, & \text{otherwise.}
\end{cases}
$$

The neighbourhood is the set of all arrangements produced by these swaps:

$$
N(x) = \left\{ y(x,c_1,p_1,c_2,p_2) :
0 \leq c_1 < c_2 < m,\;
0 \leq p_1 < n_{c_1},\;
0 \leq p_2 < n_{c_2} \right\}.
$$

For the bundled arrangement, $m=17$ and each $n_c=3$, so this rule generates
$\binom{17}{2} \times 3 \times 3 = 1{,}224$ swaps. Pot positions can have the
same number in different crucibles; the crucible indices distinguish them.

::: smelter_optimisation.neighbourhood_rule
