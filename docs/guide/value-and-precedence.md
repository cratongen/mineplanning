# Block value and slope precedence

Every open-pit step starts from two inputs: the value of each block and the order in which the slopes let you mine the blocks. `EconomicModel` and `evaluate_economics` give the first, `SlopeSectorTable` and `build_slope_precedence` the second.

## Value

An `EconomicModel` lists the destinations a block can go to. A waste
destination charges its mining plus processing cost per tonne (so acid rock
drainage or rehandling treatment can be priced on waste). A process destination
earns `tonnes * grade * grade_scale * recovery * (price - selling_cost)` times
the revenue factor, and charges mining plus processing cost per tonne. Each
block takes the destination with the highest value. On a tie the cheaper
destination keeps the block, so a block at the marginal cut-off stays waste.

`evaluate_economics` models metallurgical `recovery` only and assumes
pre-diluted SMU block grades. If your open-pit workflow separates mining
dilution and mining recovery (ore loss) from metallurgical recovery, apply them
when preparing block grades or `revenue_per_t_attr`.

`depth_cost_per_t_m` adds a mining cost for each metre a block's centroid sits
below `reference_z`, which defaults to the centroid of the top bench.

`econ.marginal_cutoff("mill")` is the grade at which milling a block pays the
same as sending it to the cheapest active waste destination.
`econ.breakeven_cutoff("mill")` is the grade at which milling pays for mining
and processing. Both follow Lane (1988) and Rendu (2014), and both scale as one
over the revenue factor.

## Revenue and cost per block

Constant prices, recoveries and costs do not fit every deposit. Recovery may rise with grade, a
by-product may add revenue, or the mining cost may depend on the rock. Work out
those terms yourself, in currency per tonne of block, and name the columns on the
destination:

- `revenue_per_t_attr` adds to the revenue, so the revenue factor scales it. It must be zero or more.
- `cost_per_t_attr` adds to the cost. A negative value is a credit that the revenue factor does not touch.

Both add to the constant terms, which default to zero. The value of a block stays
`revenue factor * revenue - cost`, so nested shells still nest. Two outputs need care.
`recovered_metal` still uses the constant `recovery`, and a destination with either
attribute has no single cut-off grade, so its cut-offs are `None`. Stope candidates
need constant terms and raise `InvalidInput`.

## Slope precedence

Each row of a `SlopeSectorTable` gives one knot: a domain, a wall azimuth, the
face angle, bench height, berm width and minimum berm. The table derives the
inter-ramp angle from the bench geometry and rejects a given angle that differs
from it by more than 0.05 degrees. Between knots the angle follows a cosine,
linear, or stepped curve. The cosine curve has zero slope at every knot, so
the angle has no kink at a sector boundary or across north.

`build_slope_precedence` puts every block above another inside that block's
cone when its horizontal distance is within `bench rise / tan(angle)` at the
azimuth between them. Where a cone ray crosses a domain contact, each traversed
bench contributes its own domain's horizontal run (`0.5 * run(A) + sum run(mid)
+ 0.5 * run(B)`) so wall angles bend at contacts rather than projecting an
upper domain's flat angle retroactively to the base. It then drops each arc
that other arcs already imply. The closure of any set of blocks stays the same.

!!! warning "Wall azimuth and ramp-allowance conventions"
    - **`wall_azimuth_deg` is the outward wall normal** (the compass side of the
      pit: north wall `0`, east wall `90`, south wall `180`, west wall `270`).
      This is 180 degrees opposite to the geotechnical wall dip direction (into
      the pit) used by `DomainStrength.bedding_anisotropic(..., dip_dir_deg=...)`.
      Convert dip directions by adding 180 degrees modulo 360 before entering
      them into `SlopeSectorTable`.
    - **`ramp_allowance_deg` is the resulting overall slope angle (OSA)**,
      flatter than `inter_ramp_deg` (for example `40.0` deg on a `45.0` deg
      inter-ramp wall), **not** an angular deduction (`5.0` deg) subtracted
      from `inter_ramp_deg`.

Keep `max_bench_span` at 8 unless you need a smaller graph. A block joins the
cone only when its centre is inside it, so the walls are never flatter than the
table angle and can be a little steeper. On cubic blocks with 8 benches, a 57
degree table angle gives 58.0 degrees along the grid axes and 59.5 degrees along
the diagonals. Shorter spans give steeper walls. A span that never reaches the
next block sideways raises `InvalidInput` with the smallest span that does.

On a large model, pass `seeds`, the blocks with a positive value. Only those blocks and the
blocks above them in their cones get arcs. An ultimate pit never leaves that set, so the
pit is the same and the graph is smaller. The graph keeps one node per block, so
masks and shells line up with the model as before. Take the seeds at the largest
revenue factor you will solve. Over grade realisations, take the blocks that are positive
in any of them. If a block outside the set turns out to have a positive value, the
solver raises `InvalidInput`. It never mines a block whose overburden it does not know.

A grid turned about the vertical adds its azimuth to the wall azimuths, so the
table stays in world azimuths. A grid with dip or rake raises `InvalidInput`.

## Example

A slope table with two knots on one domain, steeper on the north wall than on the south wall:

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

A mill destination, its cut-off grades, and the value of a seeded 12 x 12 x 6 model:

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

The precedence graph, and the closure of the ore: every block you must mine to reach it.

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

A recovery that rises with grade, passed as revenue per tonne, and the smaller graph of the blocks with a positive value:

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

The full script, with its checks and printed output, is on the [Value and precedence](../examples/01-value-and-precedence.md) example page.
