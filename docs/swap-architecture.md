# Swap neighbourhood architecture

The solver searches by asking a neighbourhood rule for arrangements to try.
`NeighbourhoodRule` defines that interface; `SwapTwoPotsRule` implements it by
exchanging one pot from each of two different crucibles. The solver evaluates
the neighbours and decides whether to accept them. The rule does not choose the
best one.

```mermaid
flowchart LR
    Solver -->|requests neighbours| Rule["SwapTwoPotsRule"]
    Rule -->|generates positions| Move["SwapMove"]
    Move -->|applies positions to current arrangement| Candidate["Candidate arrangement"]
    Candidate -->|evaluated by| Solver
```

## How a swap works

A `SwapMove` records four zero-based positions: the first crucible and pot,
followed by the second crucible and pot. It records *where* to swap rather
than storing pot objects or a candidate arrangement. This makes the same move
reusable against a later arrangement; it exchanges whatever pots are at those
positions when `apply` is called.

For example, consider these pot IDs:

```text
Before:  crucible 0 [0, 1, 2]    crucible 1 [3, 4, 5]
Swap:    crucible 0, position 1  ↔  crucible 1, position 2
After:   crucible 0 [0, 5, 2]    crucible 1 [3, 4, 1]
```

```python
from smelter_optimisation import Crucible, Pot, Solution, SwapMove

pots = [Pot(index, 99.0, 1.0) for index in range(6)]
initial = Solution([Crucible(pots[:3]), Crucible(pots[3:])])
move = SwapMove(crucible_a=0, pot_a=1, crucible_b=1, pot_b=2)
changed = move.apply(initial)

print([[pot.index for pot in crucible.pots] for crucible in changed])
# [[0, 5, 2], [3, 4, 1]]
```

The original solution remains unchanged. The indices must be in range and the
second crucible index must be greater than the first. Invalid positions raise
`ValueError` when the move is applied.

## How candidates are generated

`generate_moves` visits each pair of crucibles once, in increasing index order.
For each pair it visits each pot position in the first crucible and then each
position in the second. `generate_neighbours` applies each move to the same
current arrangement and yields one candidate at a time. This stable order
matters to next ascent, which accepts the first improvement it finds.

The optional `num_crucibles` and `pots_per_crucible` limits restrict generation
to the leading crucibles and pot positions. With no limits, the rule uses the
shape of the supplied arrangement. For 17 crucibles with three pots each,
there are 17 × 16 / 2 crucible pairs and 3 × 3 swaps per pair: 1,224 moves.

## Memory and isolation

`Solution` stores pot data as immutable tuples. Applying a move creates a new
outer tuple and new tuples for the two changed crucibles; unchanged crucible
tuples and the immutable pot records can be shared safely. The swap preserves
the already validated pot IDs and group sizes, so the new snapshot does not
need to rebuild and validate every group. Accessing a solution's crucibles
creates independent mutable `Crucible` and `Pot` objects, so modifying those
objects cannot change either snapshot.

For a list of crucibles, the rule first builds a validated `Solution` and
returns a fresh list of mutable copies for each neighbour. A numeric NumPy
array is copied before swapping; an object array is deep-copied so mutable
objects are not shared with the input. These compatibility paths have different
copying costs from `Solution`.

Moves and neighbours are yielded lazily, so callers need not hold all 1,224
candidates at once. Collecting the generator into a list retains them all and
uses more memory. Scoring and reading a `Solution` can also create temporary
public copies; sharing avoids copying the entire stored snapshot for each swap,
not every allocation involved in a search.
