# Pushbacks and pit reserves

`select_pushbacks` cuts nested shells, or a schedule's expected extraction times, into phases you can mine: each phase is closed under the slope precedence, holds a balanced share of the tonnes, and is wide enough for the equipment on every bench. `evaluate_pit_reserves` tabulates the result by phase, bench and panel.

## Ordering field and phase cuts

`select_pushbacks` turns nested shells, or an expected extraction time from a
schedule, into practical phases. Each envelope block gets an ordering value
`v_b`:

- With `shells=`, `v_b` is the revenue factor of the smallest shell that holds
  the block. The union of the shells is the envelope, so pass shells up to the
  ultimate-pit factor.
- With `extraction_time=`, `v_b` is the time rounded to 0.01 period. NaN or
  infinite times, and times above `periods + 0.5` when you pass `periods`, sit
  outside the envelope.

The function checks that every precedence arc runs from a block to one with an
equal or smaller `v`, and raises `InvalidInput` otherwise, so every sublevel
set `{b : v_b <= tau}` is closed.

An exact 1D weighted k-means dynamic programme (Wang and Song, 2011) cuts the
sorted distinct values into `num_phases` contiguous groups. Every group must
hold between `r_L * M / K` and `r_U * M / K` tonnes, where `M` is the envelope
rock mass and `(r_L, r_U)` is `tonnage_bounds_ratio`. Among the admissible cuts
it minimises the tonnage-weighted sum of squared deviations of `v` from each
group mean (`cluster_objective`), in `O(K n^2)` time over `n` distinct values.
The thresholds `tau_k` close the raw phases `S_k = {b : v_b <= tau_k}`.

When nested shells admit no cut inside the window, for example because one
shell jump outweighs `U`, the function matches shells instead: it picks the
cuts whose cumulative tonnes come closest, in least squares, to `k M / K`, and
reports `clustering == "shell_matching"`. An extraction time that admits no
cut raises `InvalidInput` naming `K`, `L`, and `U`; the bounds never relax on
their own.

## Minimum mining and pushback width

`PushbackRules` needs both `min_mining_width_m` and `min_pushback_width_m`,
with `W_pb >= W_m > 0`. A disc of diameter `W_pb` is a union of discs of
diameter `W_m`, so one opening by the `W_pb` disc enforces both widths. The
disc holds every cell offset whose centre lies within `W_pb / 2 + 1e-9` metres
on the bench grid: a single cell at `W_pb = 10` m on 10 m blocks, a plus at
20 m, and a 3 x 3 square at 30 m.

Shrinking deferral builds the phases in order. For phase `k` it starts from
`S_k` (which already holds the width-enforced `S'_{k-1}`) and repeats:

1. On every bench, take the increment over `S'_{k-1}` and open it by the disc.
2. Keep the largest precedence-closed subset of `S'_{k-1}` plus the opened
   increments.

It stops when a pass changes nothing. A block only ever moves to a later phase
or out of the pit, and no step adds a predecessor, so phases stay inside
their envelope and the earlier phases stay fixed. At the fixed point every
bench increment equals its own opening and every cumulative phase is closed.
Sets that are closed and whose bench increments are unions of discs stay
closed under union, so the fixed point is the largest such phase inside `S_k`.

`width_method="mip"` replaces the opening with a per-bench disc-cover MIP
solved by the in-house branch and bound (`mip=MipSettings(...)`). Binaries
`x_b` keep cells and `y_c` activate discs that fit in the increment, with
`y_c <= x_b` on every cell of disc `c` and `x_b <= sum y_c` over the discs
that cover `b`. Retention weights `m_b max(1e-6, tau_k - v_b + (tau_k - tau_{k-1}))`
stay positive, so the optimum is the opening itself; the solver starts from it
and the tests check that both methods return the same phases.

A phase whose increment ends up empty is dropped and counted in
`dropped_empty_phases`. Envelope blocks deferred out of the last phase are
the width loss (`width_loss_tonnes`, `width_loss_value`).

!!! note "Width loss can be large"
    Wherever two consecutive walls converge, the increment between them narrows
    below `W_pb`. Deferral removes that sliver and every increment block whose
    slope cone reaches it, which on a small pipe can take the whole pit floor.
    In the example below the four phases at `W_pb = 30` m lose 2.56 Mt of a
    5.37 Mt envelope; two phases lose about a fifth of it. Compare
    `width_loss_tonnes` across phase counts and widths before you fix the
    equipment width.

## Increment components

`component_tonnes_per_phase` lists, for every width-enforced phase, the tonnes
of each connected component of its increment, in ascending tonnage-weighted
mean `v`. Two increment blocks connect when a precedence arc joins them or
when they are edge neighbours on the same bench. No arc crosses between
components, so adding them to the earlier phases in any order keeps every
step closed. With `split_components=True` each component becomes its own
phase and `phase_parent` maps it back to its width-enforced phase.

## Reserve tables

`PushbackResult.by_phase`, `by_bench` (top bench first, with the bench centroid
`elevation`), and `by_panel` (one row per phase, bench, and `destination_idx`)
report `blocks`, `rock_tonnes`, `ore_tonnes`, `waste_tonnes`, `strip_ratio`,
ore-weighted `grade_<attr>`, `contained_metal`, `recovered_metal`, and `value`
at `revenue_factor`. `evaluate_pit_reserves` builds the same three tables for
any phase assignment, for example one that a scheduler returns. Each table
sums to the direct block totals of the mined blocks, and the phase rock tonnes
plus the width loss equal the envelope rock tonnes.

## Example

Three phases from 15 shells, with 20 m minimum widths:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 20, 20, 8
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
cu = 1.4 * np.exp(-(((ix - 9.5) / 5) ** 2 + ((iy - 9.5) / 5) ** 2)) * np.exp(-0.08 * (nz - 1 - iz))
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(i.size, 2.7), "cu": cu, "domain": np.ones(i.size, np.int32)},
}
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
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
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.0, 15))
rules = mp.PushbackRules(
    num_phases=3, min_mining_width_m=20.0, min_pushback_width_m=20.0, tonnage_bounds_ratio=(0.5, 2.0)
)
pushbacks = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
print(pushbacks)
print("rock tonnes by phase:", np.round(pushbacks.by_phase["rock_tonnes"]).tolist())
```

```text
PushbackResult(num_phases=3, clustering="dp", width_loss_tonnes=907200.0, dropped_empty_phases=0)
rock tonnes by phase: [1436400.0, 108000.0, 1652400.0]
```

The middle phase is small: deferral moved most of its blocks to the last phase. The reserve tables balance against the block model, and the phases plus the width loss make up the envelope:

```python
mined = pushbacks.phase_of_block >= 0
envelope = shells.shell_of_block >= 0
val = mp.evaluate_economics(model, econ)
by_phase, by_bench, by_panel = mp.evaluate_pit_reserves(model, econ, pushbacks.phase_of_block)
print(f"{len(by_bench)} bench rows, {len(by_panel)} panel rows")
print(np.isclose(by_phase["rock_tonnes"].sum(), val.tonnes[mined].sum()))
print(np.isclose(by_phase["rock_tonnes"].sum() + pushbacks.width_loss_tonnes, val.tonnes[envelope].sum()))
```

```text
7 bench rows, 19 panel rows
True
True
```

The full script, with its checks and printed output, is on the [Pushbacks and pit reserves](../examples/05-pushbacks-and-pit-reserves.md) example page.
