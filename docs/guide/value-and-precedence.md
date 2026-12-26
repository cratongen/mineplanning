# Block value and slope precedence

Every open-pit step starts with two inputs: the economic value of each block and the slope precedence graph that governs extraction order. `EconomicModel` and `evaluate_economics` compute block values. `SlopeSectorTable` and `build_slope_precedence` build the slope graph.

## Block economic value

An `EconomicModel` lists the destinations a block can enter. A waste destination charges its mining cost plus any waste processing cost per tonne, which lets you price acid-rock drainage or rehandling. A process destination earns `tonnes * grade * grade_scale * recovery * (price - selling_cost)` scaled by `revenue_factor`, minus mining and processing cost per tonne.

`evaluate_economics` assigns each block to its highest-value destination. On an exact tie, the cheaper destination keeps the block, so a block at the marginal cut-off stays waste.

`evaluate_economics` applies metallurgical `recovery` only and expects pre-diluted SMU block grades. If your workflow separates mining dilution or ore loss from metallurgical recovery, fold them into the block grades or `revenue_per_t_attr` before calling the evaluator.

`depth_cost_per_t_m` adds incremental haulage cost for every metre a block centroid sits below `reference_z`. When you omit `reference_z`, it defaults to the top bench centroid.

Call `econ.marginal_cutoff("mill")` for the grade where milling equals the cheapest active waste destination. Call `econ.breakeven_cutoff("mill")` for the grade where milling covers both mining and processing costs. Both cut-offs follow Lane (1988) and Rendu (2014) and scale inversely with `revenue_factor`.

## Per-block revenue and cost

Constant prices, recoveries, and unit costs do not fit every deposit. Recovery can vary with grade, by-products can add smelter credits, and mining cost can vary by rock type. Compute those terms in currency per tonne of rock and attach column names to the destination:

- `revenue_per_t_attr` adds to block revenue and scales with `revenue_factor`. Every value must be non-negative.
- `cost_per_t_attr` adds to block cost. Negative entries act as fixed credits that `revenue_factor` does not scale.

Both attributes add to the constant destination terms, which default to zero. Block value stays affine in `revenue_factor` (`rf * revenue - cost`), so nested shells still nest strictly. Two rules apply when you use per-block attributes: `recovered_metal` still uses the constant `recovery`, and cut-off helpers return `None`. Stope candidate generation requires constant destination terms and raises `InvalidInput` on per-block attributes.

## Slope precedence

Each `SlopeSectorRow` defines one azimuth knot for a geotechnical domain: wall azimuth, bench face angle, bench height, catch berm width, and minimum berm width. `SlopeSectorTable` derives the inter-ramp angle from bench geometry and rejects a supplied angle that differs by more than 0.05 degrees. Between knots, angles interpolate by `"cosine"`, `"linear"`, or `"step"` rules. Cosine interpolation has zero derivative at every knot, eliminating kinks across sector boundaries and across north.

`build_slope_precedence` adds an arc `(b, p)` whenever overlying block `p` sits inside the slope cone of block `b` within `max_bench_span` benches. Where a cone ray crosses a domain contact, each traversed bench contributes its own horizontal run (`0.5 * run(A) + sum(run(mid)) + 0.5 * run(B)`). Wall angles bend at contacts instead of projecting an upper domain angle backward to the base. After building the cones, transitive reduction drops every implied arc while keeping the closure of every subset identical.

!!! warning "Wall azimuth and ramp-allowance conventions"
    - **`wall_azimuth_deg` is the outward wall normal** (north wall `0`, east wall `90`, south wall `180`, west wall `270`). That angle is 180 degrees opposite the wall dip direction (into the pit) used by `DomainStrength.bedding_anisotropic(..., dip_dir_deg=...)`. Add 180 degrees modulo 360 when converting dip directions to `SlopeSectorTable`.
    - **`ramp_allowance_deg` is the resulting overall slope angle (OSA)**, flatter than `inter_ramp_deg` (such as `40.0` deg on a `45.0` deg inter-ramp wall), not an angular deduction subtracted from `inter_ramp_deg`.

Keep `max_bench_span=8` unless memory requires a shorter cone. A block enters the cone only when its centre falls inside it, so discrete walls are never flatter than the table angle and can sit 1 to 2.5 degrees steeper on cubic blocks. A span too short to reach an adjacent column raises `InvalidInput` naming the smallest valid span.

On large models, pass `seeds=value > 0` evaluated at your largest revenue factor (or positive in any grade realisation). Only seeded blocks and their overlying cones receive arcs, reducing graph size while keeping the node indexing and ultimate pit identical. If a solver later sees a positive block outside `seeds`, it raises `InvalidInput`.

A block model rotated about the vertical axis shifts table azimuths by the grid rotation so `SlopeSectorTable` stays in world azimuths. Models with dip or rake raise `InvalidInput`.

## Worked example

Build a two-knot cosine slope table where the north wall is steeper than the south wall:

```python
import mineplanning as mp
import numpy as np

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(
            1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=6.0, min_berm_width_m=4.0
        ),
        mp.SlopeSectorRow(
            1, 180.0, face_angle_deg=60.0, bench_height_m=10.0, berm_width_m=8.0, min_berm_width_m=4.0
        ),
    ],
    interp="cosine",
)
for azimuth in (0.0, 90.0, 180.0):
    print(f"inter-ramp angle at {azimuth:5.1f} deg: {slopes.inter_ramp_angle(1, azimuth):.2f}")
```

```text
inter-ramp angle at   0.0 deg: 43.16
inter-ramp angle at  90.0 deg: 39.57
inter-ramp angle at 180.0 deg: 35.98
```

Define waste and mill destinations, inspect cut-off grades, and evaluate a seeded 12 x 12 x 6 block model:

```python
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
print(
    f"marginal cut-off {econ.marginal_cutoff('mill'):.3f} % Cu, break-even {econ.breakeven_cutoff('mill'):.3f} % Cu"
)

nx, ny, nz = 12, 12, 6
n = nx * ny * nz
rng = np.random.default_rng(7)
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "density": np.full(n, 2.7),
        "cu": rng.lognormal(-1.2, 0.5, n),
        "domain": np.ones(n, np.int32),
    },
}
val = mp.evaluate_economics(model, econ)
ore = val.ore_tonnes > 0
print(f"{ore.sum()} of {n} blocks go to the mill, value {val.value[ore].sum():,.0f}")
```

```text
marginal cut-off 0.199 % Cu, break-even 0.234 % Cu
672 of 864 blocks go to the mill, value 16,874,261
```

Build the slope precedence graph and check the closure of all ore blocks:

```python
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
pit = graph.closure_of(ore)
print(graph)
print(f"closure of the ore: {pit.sum()} blocks, closed: {graph.is_closed(pit)}")
```

```text
PrecedenceGraph(864 nodes, 9450 arcs)
closure of the ore: 831 blocks, closed: True
```

Use grade-dependent recovery via `revenue_per_t_attr` and prune the precedence graph with positive-block `seeds`:

```python
cu = model["columns"]["cu"]
recovery = np.minimum(0.92, 0.70 + 0.4 * cu)
model["columns"]["net_smelter_return"] = 0.01 * cu * recovery * (8500.0 - 500.0)
by_block = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            grade_scale=0.01,
            revenue_per_t_attr="net_smelter_return",
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
value = mp.evaluate_economics(model, by_block).value
small = mp.build_slope_precedence(model, slopes, max_bench_span=4, seeds=value > 0)
pits = [mp.solve_ultimate_pit(model, g, by_block) for g in (graph, small)]
print(f"{small.n_arcs} arcs instead of {graph.n_arcs}, value {pits[1].total_value:,.0f}")
print(f"same pit: {np.array_equal(pits[0].mask, pits[1].mask)}")
```

```text
8376 arcs instead of 9450, value 14,788,833
same pit: True
```

Run the full deposit script on the [Value and precedence](../examples/01-value-and-precedence.md) example page.
