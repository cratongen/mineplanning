# Block value and slope precedence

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

Use `max_bench_span` of 4 or more. A one-bench cone on cubic blocks gives a 45
degree octagon whatever the table says. Longer spans let arcs climb several
benches and follow the interpolated angle more closely.

A grid turned about the vertical adds its azimuth to the wall azimuths, so the
table stays in world azimuths. A grid with dip or rake raises `InvalidInput`.

## Example

```python
--8<-- "examples/01-value-and-precedence/value_and_precedence.py"
```
