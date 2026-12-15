# Block value and slope precedence

Every open-pit step starts from two inputs: the value of each block and the order in which the slopes let you mine the blocks. `EconomicModel` and `evaluate_economics` give the first, `SlopeSectorTable` and `build_slope_precedence` the second.

## Value

An `EconomicModel` lists the destinations a block can go to. A waste
destination charges its mining cost per tonne. A process destination earns
`tonnes * grade * grade_scale * recovery * (price - selling_cost)` times the
revenue factor, and charges mining plus processing cost per tonne. Each block
takes the destination with the highest value. On a tie the cheaper destination
keeps the block, so a block at the marginal cut-off stays waste.

`depth_cost_per_t_m` adds a mining cost for each metre a block's centroid sits
below `reference_z`, which defaults to the centroid of the top bench.

`econ.marginal_cutoff("mill")` is the grade at which milling a block pays the
same as sending it to waste. `econ.breakeven_cutoff("mill")` is the grade at
which milling pays for mining and processing. Both follow Lane (1988), and both
scale as one over the revenue factor.

## Slope precedence

Each row of a `SlopeSectorTable` gives one knot: a domain, a wall azimuth, the
face angle, bench height, berm width and minimum berm. The table derives the
inter-ramp angle from the bench geometry and rejects a given angle that differs
from it by more than 0.05 degrees. Between knots the angle follows a cosine,
linear, or stepped curve. The cosine curve has zero slope at every knot, so
the angle has no kink at a sector boundary or across north.

`build_slope_precedence` puts every block above another inside that block's
cone when its horizontal distance is within `bench rise / tan(angle)` at the
azimuth between them. Where a cone crosses into another domain, each arc takes
the flatter of the two angles. It then drops each arc that other arcs already
imply. The closure of any set of blocks stays the same.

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

The full script, with its checks and printed output, is on the [Value and precedence](../examples/01-value-and-precedence.md) example page.
