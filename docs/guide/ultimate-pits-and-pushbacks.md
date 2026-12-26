# Ultimate pits and pushbacks

An ultimate pit maximizes total economic block value over all subsets closed under slope precedence. Nested shells sweep that optimum across revenue factors, stochastic tools measure geological uncertainty across grade realisations, and `select_pushbacks` cuts shells into mineable phases that respect minimum equipment widths.

## Maximum closure and strict minimal pits

By Picard (1976), maximum closure on a `PrecedenceGraph` reduces to a minimum $s$-$t$ cut with source capacities on positive blocks, sink capacities on negative blocks, and infinite capacities on slope precedence arcs.

`pseudoflow_max_closure` solves this cut with Hochbaum's pseudoflow algorithm over a normalized forest of rooted trees. You can select `"lowest_label"` FIFO buckets, `"highest_label"` FIFO buckets, or `"race"` (which runs both on shared read-only adjacency arrays and stops when the faster thread clears all active excesses).

Zero-value boundary waste and floating-point roundoff stay outside the pit. When the solver finishes, the pit contains every block reachable on a residual path from a tree root whose excess exceeds `1e-9 * max(1.0, max_i |w_i|)`. That set is the unique smallest maximum-value pit, so `"lowest_label"`, `"highest_label"`, and `"race"` return identical masks.

## Ultimate pit and nested shells

`solve_ultimate_pit` values a block model at one `revenue_factor` and returns a `PitResult` containing `mask`, `total_tonnes`, `ore_tonnes`, `waste_tonnes`, `strip_ratio`, `total_value`, `destination_idx`, and `record`.

`solve_nested_shells` evaluates a sequence of revenue factors (defaulting to 49 factors from `0.30` to `1.50` in steps of `0.025`). When `warm_start=True` on a monotonic economic model, the solver finds the largest shell first and runs parallel divide-and-conquer subgraph contraction between neighbouring shells, falling back to sequential residual-tree warm starts on small leaves or non-monotonic models. Warm-started shells match cold-started shells mask for mask.

Because block values increase monotonically with `revenue_factor`, shells nest strictly (`Pit(rf_k) <= Pit(rf_{k+1})`). `shells.shell_of_block` stores the index `0..m-1` of the smallest shell containing each block, or `-1` outside the largest shell.

Do not confuse a shell's value at its own scaled revenue factor (`s.total_value`) with its value at base prices (`val_rf1.value[s.mask].sum()`). Base-case value peaks at `RF = 1.0`, while scaled value grows with `revenue_factor`.

## Expected value, probability shells, and pit risk frontiers

Pass block-major `(N, S)` grade arrays in `grades={"cu": sims}` to `evaluate_economics`, `solve_ultimate_pit`, or `solve_nested_shells`. Each block receives its expected economic value with optimal destination routing per realisation:

$$w_i(\lambda) = \sum_s p_s \max_d f_d(a_{i,s}; \lambda)$$

You can also pass `(N, S)` density arrays and custom non-negative `probabilities` summing to 1 (default `1 / S`). Because $\max_d$ is convex, Jensen's inequality guarantees that expected block values are at least the E-type values evaluated at mean grade. Weights remain monotonic in $\lambda$, so expected-value shells still nest.

Three functions quantify downside exposure across realisations:

- `solve_realisation_pits` solves one optimal pit per realisation and computes block mining probability $p_i = \sum_s p_s [i \in \text{pit}_s]$. Calling `risk.probability_shells(qs)` returns shells $P_q = \{i : p_i \ge q\}$. Every $P_q$ is closed under slope precedence without repair because a predecessor's mining probability is never lower than its successor's.
- `shell_risk_profile` evaluates any set of block masks across every realisation and reports mean, minimum, maximum, CVaR, and quantile summaries alongside per-realisation tables.
- `pit_risk_frontier` traces the risk-return trade-off by solving the Lagrangian downside semi-deviation objective $\mathbb{E}[V] - \kappa \cdot \operatorname{SD}(V)$ across `risk_aversions` and reporting `expected_value` and `cvar` for every shell on the frontier.

## Pushback clustering and minimum widths

`select_pushbacks` turns nested shells (`shells=`) or scheduled extraction times (`extraction_time=`) into practical mining phases. Each envelope block gets an ordering value `v_b` (smallest shell revenue factor, or extraction time rounded to 0.01 period). The function checks that every precedence arc runs toward an equal or smaller `v_b` and raises `InvalidInput` otherwise.

An exact 1D weighted k-means dynamic programme (Wang and Song, 2011) partitions distinct `v_b` values into `num_phases` contiguous groups whose rock mass lies within `tonnage_bounds_ratio` `(r_L, r_U)` times `M / K`. When nested shells admit no cut inside those bounds, `select_pushbacks` falls back to least-squares shell matching and reports `clustering == "shell_matching"`. An `extraction_time` with no valid cut raises `InvalidInput`.

`PushbackRules` enforces two independent horizontal widths: `min_mining_width_m` (`W_m`) on the starter pit (phase 0) and `min_pushback_width_m` (`W_pb`) on every subsequent cutback (phases `1..K-1`). Each width builds a discrete circular structuring element on the bench grid. Odd cell spans centre on a cell centre; even cell spans centre on a cell corner so even multiples of the block size hold exact width.

Shrinking deferral builds each phase `k` inside raw phase `S_k` by repeating two steps until a pass changes nothing:

1. Open every bench increment over `S'_{k-1}` with the active disc (`W_m` for phase 0, `W_pb` for cutbacks).
2. Retain the largest precedence-closed subset of `S'_{k-1}` plus the opened increments.

Blocks only move to later phases or out of the envelope, so earlier phases remain fixed and every cumulative phase stays closed. Setting `width_method="mip"` models the identical per-bench disc-cover MIP and returns the same global optimum. Empty phases are dropped and counted in `dropped_empty_phases`; blocks deferred past the final phase are reported in `width_loss_tonnes` and `width_loss_value`.

`component_tonnes_per_phase` reports each connected increment component per phase. Set `split_components=True` to promote each independent component to its own phase tracked by `phase_parent`.

## Pit reserve tables

`PushbackResult.by_phase`, `by_bench` (top bench first), and `by_panel` (phase, bench, and `destination_idx`) report `blocks`, `rock_tonnes`, `ore_tonnes`, `waste_tonnes`, `strip_ratio`, ore-weighted grades, `contained_metal`, `recovered_metal`, and `value`. `evaluate_pit_reserves` builds the same three tables for any external phase assignment. Every table sums to the direct block totals, and mined rock tonnes plus `width_loss_tonnes` equal the envelope mass.

## Worked example

Solve the ultimate pit, warm-started nested shells, probability shells, and width-enforced pushbacks on a seeded copper model:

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
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.4, 0.6, 0.8, 1.0], warm_start=True)
print(f"ultimate pit: {pit.mask.sum()} blocks, value {pit.total_value:,.0f}")
print("blocks per shell:", shells.to_table()["blocks"].astype(int).tolist())
```

```text
ultimate pit: 688 blocks, value 34,273,629
blocks per shell: [376, 496, 568, 688]
```

Evaluate 16 seeded grade realisations and compare $P_{50}$, $P_{90}$, and the expected-value pit:

```python
rng = np.random.default_rng(7)
sims = cu[:, None] * rng.lognormal(mean=-0.125, sigma=0.5, size=(cu.size, 16))
risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
p_shells = risk.probability_shells([0.5, 0.9])
summary, _ = mp.shell_risk_profile(model, econ, np.vstack([p_shells, ev_pit.mask]), grades={"cu": sims})
print("blocks:", summary["blocks"].tolist(), "closed:", all(graph.is_closed(m) for m in p_shells))
print("mean value:", [f"{v:,.0f}" for v in summary["value_mean"]])
print("P10 value: ", [f"{v:,.0f}" for v in summary["value_p10"]])
```

```text
blocks: [693, 619, 700] closed: True
mean value: ['34,824,307', '34,219,220', '34,927,600']
P10 value:  ['32,561,611', '32,016,074', '32,684,582']
```

Cut width-enforced pushbacks from nested shells and check reserve balance against the block model:

```python
pb_shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.0, 12))
rules = mp.PushbackRules(
    num_phases=2, min_mining_width_m=10.0, min_pushback_width_m=10.0, tonnage_bounds_ratio=(0.35, 2.0)
)
pb = mp.select_pushbacks(model, graph, econ, rules, shells=pb_shells)
val = mp.evaluate_economics(model, econ)
mined = pb.phase_of_block >= 0
envelope = pb_shells.shell_of_block >= 0
by_phase, by_bench, by_panel = mp.evaluate_pit_reserves(model, econ, pb.phase_of_block)
print(pb)
print(f"{len(by_bench)} bench rows, {len(by_panel)} panel rows")
print(
    np.isclose(by_phase["rock_tonnes"].sum(), val.tonnes[mined].sum()),
    np.isclose(by_phase["rock_tonnes"].sum() + pb.width_loss_tonnes, val.tonnes[envelope].sum()),
)
```

```text
PushbackResult(num_phases=2, clustering="dp", width_loss_tonnes=0.0, dropped_empty_phases=0)
6 bench rows, 16 panel rows
True True
```

Run the full deposit script on the [Pits and pushbacks](../examples/02-pits-and-pushbacks.md) example page.
