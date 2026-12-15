# Ultimate pit and nested shells

The ultimate pit is the most valuable set of blocks that the slopes allow you to mine. Nested shells repeat that pit across a run of revenue factors, from the small high-margin pit to the large one.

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

On a large model, build the graph with `seeds=value > 0` at the largest revenue
factor. The pits are the same and the graph is smaller. See
[Slope precedence](value-and-precedence.md#slope-precedence).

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

## Expected value over realisations

Pass `(N, S)` grade arrays (block-major, one column per realisation) to
`evaluate_economics`, `solve_ultimate_pit` or `solve_nested_shells`, and the
block weight becomes the expected value

$$w_i(\lambda) = \sum_s p_s \max_d f_d(a_{i,s}; \lambda)$$

with the best destination chosen in each realisation. A `(N, S)` density array works
the same way; a length-`N` density or grade applies to every realisation.
`probabilities` sets $p_s$ (default $1/S$); they must be non-negative and sum to 1.
Each realisation's best value is at least the value of any fixed destination, so
$w_i$ is never below the value at the mean grade with the same density. The weights
still rise with $\lambda$, so expected-value shells nest. `destination_idx` reports
the destination with the largest probability mass, and tonnes, ore tonnes and metal
are probability-weighted means.

## Pit risk over realisations

The expected-value pit answers one question. The risk tools ask how much a pit, a shell or
a shell increment changes from one realisation to the next (Godoy, AASMP ch. 7; Robins,
AASMP ch. 29).

`solve_realisation_pits` values the blocks of each realisation on its own and solves one
maximum closure per realisation. It returns the `S` pits and the mining probability of
each block, $p_i = \sum_s p_s [i \in \text{pit}_s]$. `probability_shells(q)` returns the
probability shells $P_q = \{i : p_i \ge q\}$. Each realisation pit holds the predecessors
of every block it mines, so a predecessor's probability is never lower than its
successor's. Every $P_q$ is then a closure of the slope precedence with no repair, and a
larger $q$ gives a smaller shell. $P_q$ optimizes neither expected value nor risk: its
expected value is at most the value of the expected-value pit, and its mean value can go
down and up again as $q$ grows.

`shell_risk_profile` totals tonnes, ore tonnes, contained and recovered metal, and value
of any block set in every realisation: a `NestedShellsResult`, the probability shells, or a
shell increment `outer & ~inner`. It returns a summary table with the mean, minimum,
maximum and quantiles of each total, and a table with one row per set and realisation.
The mean of a set's totals equals its total on the expected-value block weights.

## Example

A 16 x 16 x 6 model with one copper body, valued at a revenue factor of 1:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 16, 16, 6
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
cu = 1.5 * np.exp(-(((ix - 7.5) / 3.5) ** 2 + ((iy - 7.5) / 3.5) ** 2))
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(i.size, 2.7), "cu": cu, "domain": np.ones(i.size, np.int32)},
}
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
pit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
print(f"ultimate pit: {pit.mask.sum()} blocks, value {pit.total_value:,.0f}")
```

```text
ultimate pit: 688 blocks, value 34,273,629
```

Four warm-started shells. The last one is the ultimate pit, and each shell sits inside the next:

```python
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.4, 0.6, 0.8, 1.0], warm_start=True)
table = shells.to_table()
print(table.column_names)
print("blocks per shell:", table["blocks"].astype(int).tolist())
nested = all(np.all(a.mask <= b.mask) for a, b in zip(shells.shells, shells.shells[1:]))
print(
    f"nested: {nested}, last shell equals the ultimate pit: {np.array_equal(shells.shells[-1].mask, pit.mask)}"
)
```

```text
('shell', 'revenue_factor', 'blocks', 'total_tonnes', 'ore_tonnes', 'waste_tonnes', 'strip_ratio', 'total_value')
blocks per shell: [376, 496, 568, 688]
nested: True, last shell equals the ultimate pit: True
```

Sixteen seeded grade realisations around the same body, one pit each, and the value spread
of the shells $P_{50}$ and $P_{90}$ and of the expected-value pit:

```python
rng = np.random.default_rng(7)
sims = cu[:, None] * rng.lognormal(mean=-0.125, sigma=0.5, size=(cu.size, 16))
risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
p_shells = risk.probability_shells([0.5, 0.9])
summary, per_real = mp.shell_risk_profile(model, econ, np.vstack([p_shells, ev_pit.mask]), grades={"cu": sims})
sizes = [int(p.mask.sum()) for p in risk.pits]
print(f"realisation pits: {min(sizes)} to {max(sizes)} blocks")
print("blocks:", summary["blocks"].tolist(), "closed:", all(graph.is_closed(m) for m in p_shells))
print("mean value:", [f"{v:,.0f}" for v in summary["value_mean"]])
print("P10 value: ", [f"{v:,.0f}" for v in summary["value_p10"]])
```

```text
realisation pits: 649 to 749 blocks
blocks: [693, 619, 700] closed: True
mean value: ['34,824,307', '34,219,220', '34,927,600']
P10 value:  ['32,561,611', '32,016,074', '32,684,582']
```

The full script, with its checks and printed output, is on the [Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md) example page.
