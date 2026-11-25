# Ultimate pit and nested shells

## Maximum closure and strict minimal pits

An ultimate pit is a subset of blocks that contains every predecessor of its
members in the `PrecedenceGraph` and maximizes total economic block value. By
Picard (1976), that problem reduces to a minimum cut on a directed network with
source capacities on positive blocks, sink capacities on negative blocks, and
infinite capacities on precedence arcs.

`pseudoflow_max_closure` solves the closure problem with Hochbaum's pseudoflow
algorithm over a normalized forest of rooted trees. It supports `"lowest_label"`
FIFO buckets, `"highest_label"` FIFO buckets, and `"race"`, which runs both on
shared read-only adjacency arrays and stops as soon as the faster thread clears
all active excesses.

Zero-value boundary waste and floating-point roundoff noise stay outside the pit.
When the solver finishes, the pit is every block that a residual path reaches
from a tree root whose excess exceeds the scaled threshold
`1e-9 * max(1.0, max_i |w_i|)`. That set is the smallest maximum-value pit, and
the solver checks that it reaches no root with a deficit before it returns.
The smallest maximum-value pit is unique, so `"lowest_label"`,
`"highest_label"`, and `"race"` return the same boolean mask.

## Ultimate pit and warm-started nested shells

`solve_ultimate_pit` evaluates block economics at a single `revenue_factor` and
returns a `PitResult` with the closure `mask`, `total_tonnes`, `ore_tonnes`,
`waste_tonnes`, `strip_ratio`, `total_value`, per-block `destination_idx`, and
a `SolveRecord`.

`solve_nested_shells` evaluates an increasing or decreasing sequence of revenue
factors (defaulting to 49 factors from `0.30` to `1.50` in steps of `0.025`).
When `warm_start=True`, the solver retains the normalized pseudoflow forest,
arc flows, and distance labels from one factor to the next:

- On an increasing sequence, block weight deltas are non-negative. Each delta
  travels up its tree path to the root, and the distance labels stay valid.
- On a decreasing sequence, each negative delta pulls flow back down its tree
  path, and the solver restarts the distance labels from the current flow.

Either way, the warm-started shell equals the cold-started shell at every
factor. The tests check this mask for mask.

Because block values increase monotonically with the revenue factor, the shells
nest strictly (`Pit(rf_k) <= Pit(rf_{k+1})`), and `shells.shell_of_block` tags
each block with the index `0..m-1` of the smallest shell that mines it, or `-1`
if it remains unmined.

## Example

```python
--8<-- "examples/03-pseudoflow-pit-and-shells/pseudoflow_pit_and_shells.py"
```
