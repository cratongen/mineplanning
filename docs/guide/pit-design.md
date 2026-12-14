# Parametric pit and dump design

`design_pit` turns a target shell or phase (a boolean block mask) into horizontal
toe and crest strings, bench by bench from the floor up, with an optional spiral
haul ramp. `design_dump` projects a waste dump upward from its toe in lifts.
`DesignedPit.reconcile` compares the design with its shell in tonnes, ore, waste,
metal, and value.

## Plan geometry kernel

The design runs on a 2D kernel in `crates/design/src/geom2d.rs`, also exposed as
`offset_polygon`, `offset_polyline`, `polygon_boolean`, `clip_polyline`,
`simplify_polyline`, `clean_string`, and `snap_bench`.

- **Booleans** rebase the coordinates on the joint bounding-box centre and round
  them to a power-of-two integer grid of about `4e8` units across the extent, so
  the resolution depends on the extent and never on map-coordinate magnitude.
  Hobby snap rounding reroutes every edge through the hot pixels (all vertices
  and rounded crossings) it passes through, then T-junctions and collinear
  overlaps split exactly. Each sub-edge is classified with an exact integer ray
  from its midpoint. The fill rules are `nonzero` and `positive`.
- **Offsets** take one distance per segment and run a time-parametrized
  wavefront: every segment line moves along its normal to its offset at
  `t = 1`, and edge-collapse, split, and vanish events are processed in
  ascending `t` from a priority queue. An outward offset runs the inward
  wavefront of the complement. Corners where the swept side is reflex get the
  join fan (mitre, round, or square). Round joins are circumscribed polygons
  with at most `arc_step_deg` per piece, so a round offset never falls inside
  the exact Minkowski sum. A mitre longer than twice the distance becomes a
  bevel. With unequal distances, a slower segment's corner can overtake part of
  a faster segment's band, so the result is also joined (outward) or cut
  (inward) with each segment's own strip and round end pieces; every point
  within a segment's distance of it stays swept. The tests check a notched
  rectangle that splits into its closed-form pieces and two squares that merge
  into their union.
- **Open-path clipping** (`clip_polyline`) splits a polyline at every crossing
  with a ring and keeps the pieces inside the ring under the `nonzero` rule
  (or outside it), in path order. A stretch along the ring boundary counts as
  inside, and the inside and outside pieces add up to the whole path.
- **Cleanup** merges near-duplicate vertices, splits self-crossing rings and
  keeps the largest loop, cuts each loop of an open string at its crossing
  (the start, the end, and the start-to-end order stay, and the crossing
  becomes a vertex), merges short segments, drops spikes, and runs
  Douglas-Peucker against the finite chord, so a spike at the end of an open
  string survives. `smooth="bspline"` or `smooth="chaikin"` adds a smoothing
  pass for ramp edges; bench faces leave it off (the default). The B-spline is
  centred on the simplified vertices and samples each span over `[0, 1)`, so no
  two spans share a sample, and an open string keeps its end vertices. After
  smoothing, `clean_string` merges near-duplicate vertices again and raises
  `InvalidInput` if the smoothed string crosses itself.

## Benches

The bench height `H` comes from the slope table. When every row of the table
shares one bench height, that height sets the benches; otherwise the block
height does and each domain's rows must match it. The design floor is the
bottom of the lowest block layer of the shell, and bench `k` spans
`floor + k H` to `floor + (k + 1) H`. When `H` equals the block height, bench
`k` is block layer `floor_layer + k`. For each bench `k`:

1. The **floor** (bench 0 toe) is the shell's floor layer as a polygon, opened by
   `max(min_floor_width_m / 2, smoothing_radius_m)` and closed by
   `smoothing_radius_m`. When the opening leaves nothing, `design_pit` raises
   `SolverError` naming `min_floor_width_m`.
2. The **toe** of bench `k > 0` is the union of the bench `k - 1` crest offset
   outward by its berm (round joins), the smoothed shell footprint of the block
   layers the bench overlaps, and the ramp road cut on the bench below.
3. Each toe ring is split where the wall-rock domain changes (sampled a quarter
   block outside the wall, on the block layer at mid-bench) and at block grid
   lines. Every segment reads its face
   angle, berm, and minimum berm from the `SlopeSectorTable` at its wall
   azimuth, taken from the chord one block either side of the segment midpoint.
   A block staircase then reads as its mean direction, and a 45 degree
   staircase never alternates between the sectors of its two step directions.
4. The **crest** is the toe offset outward by `H / tan(face)` per segment with
   mitre joins.

A missing domain in the slope table, a domain whose bench height differs from
the design bench height, or a rotated block model raises `InvalidInput`.

## Pins and segment overrides

`DesignedPit.with_pinned_vertices(bench, kind, indices, coords)` moves vertices of
the main string of one bench and regenerates every bench above it from the
recipe. Benches below keep their exact coordinates.
`with_segment_override(bench, segment, face_angle_deg=..., berm_width_m=...)`
replaces the slope-table value on one toe segment (face) or crest segment
(berm). Neither edit is clamped: a face steeper than the table or a berm below
the minimum shows up as an error in `validation`.

## Haul ramp

Each `RampRule` in `ramps=[...]` adds one spiral ramp from the floor to the top
crest, built in rule order. On each bench the road runs along a guide string,
starting from the previous run's end (on bench 0, the floor offset inward by
half the width). It blends toward the nearest point on the crest offset outward
by half the width, and 24 binomial smoothing passes smooth the blend. The first
stations of a run bend onto the previous run's end tangent over a lead length
of `3 theta R + 2` m (`theta` the heading change, `R = min_turn_radius_m`), so
consecutive runs meet without a kink. Each run climbs one bench height over a
plan length set by a secant solve, so that the shortest of the left-edge,
right-edge, and centreline steps keeps the climb at or below
`1.01 * H / max_gradient`. The next bench's toe includes the road strip, so the
ramp cuts into the wall.

### Switchbacks

`switchback_azimuths_deg` lists the plan directions, seen from the floor
centroid, where the road reverses. When a bench run sweeps past the next listed
azimuth, the road turns through a Dubins U-turn of radius `switchback_radius_m`
onto a lane offset `2 R_s` outward from the guide, and the following runs travel
the other way round the pit. A flat switchback (`switchback_graded=False`, the
default) holds the bench elevation; a graded one climbs at
`max_gradient / 1.01` along the turn, and the next run climbs what remains of
the bench height. A graded turn that would climb a whole bench raises
`SolverError`. The road strip of the turn is cut into the next toe, and the
stations of the turn carry `switchback = True` in `DesignedPit.ramp`. An azimuth
the road never reaches gives a warning.

### Exit

The anchor (the start angle on the floor) of every ramp comes from a joint
secant search, with up to 12 passes, that places each ramp top at the point of
the top crest guide with the shortest Dubins connector to `(exit_point,
exit_azimuth_deg)`. A flat Dubins road of radius `min_turn_radius_m` then
joins the ramp top to the exit pose at the rim elevation; its stations carry
`exit = True`. With a topography the ramp stops where its centreline meets the
ground, and the exit road is a planar Dubins path of the same radius from that
point to the exit pose, with each station on the ground; the retrace scores each
pass by the miss of the ramp end from the exit point. `ramp_passes` reports the passes used, and a replay uses the
recorded anchors (`DesignRecipe.ramp_anchors_rad`) and runs none.

`DesignedPit.ramp` is a table with one row per station: `ramp` (rule index),
`bench`, `chainage_m`, `x`, `y`, `z`, `width_m`, `radius_m`, the road edges
`left_x`, `left_y`, `right_x`, `right_y`, the `centreline_gradient` and
`inside_gradient` over a window of up to five stations either side, and the
`switchback` and `exit` flags. `ramp_centreline()` returns one part per ramp.

## Validation

`validation` lists `(severity, message)` findings; `is_valid` is true when none
is an error. Findings start at 10 micrometres, the scale of snap-rounding moves.

| Check | Error when |
| --- | --- |
| Floor width | the bench 0 toe has no inward offset by `min_floor_width_m / 2` |
| Face angle | a crest vertex lies closer to its nearest toe segment than `H / tan(face)` of the slope table (at a shared vertex the steeper segment counts) |
| Berm width | a toe vertex of bench `k + 1` lies closer to the bench `k` crest than the minimum berm |
| Ramp width | the road edges lie closer than the station width |
| Turn radius | a station radius falls below `min_turn_radius_m` (the circumradius over five stations either side, so bench-run junctions count) |
| Gradients | an edge or centreline gradient over the window exceeds `max_gradient` |
| Ramp cut | a road edge lies outside the next bench toe (exit road excluded) |
| Switchback radius | a switchback station turns tighter than `switchback_radius_m` |
| Exit connector | the exit road runs inside the top crest, or (with a topography) inside the pit opening below the ground |
| Exit pose | the road misses `exit_point` or leaves more than 0.5 degrees off `exit_azimuth_deg`, or (with a topography) the ramp reaches the top bench without meeting the ground |
| Ramp overlap | two stations share road in plan more than a quarter bench apart in elevation |
| Topography coverage | part of the top crest lies outside the topography |

A berm held at the slope-table minimum and an unreached switchback azimuth give
warnings.

## Recipe and replay

`DesignedPit.recipe` is a `DesignRecipe`: every design input except the block
model and slope table, with the pins, overrides, the topography, and the
resolved ramp anchors (`ramp_anchors_rad`, one per ramp; `has_topography` tells
whether the recipe holds a ground surface).
`replay_pit_design(recipe, model, slopes)` rebuilds the same design, and the tests
check that every string coordinate, ramp column, and block fraction matches
bit for bit. `DesignedPit` also round-trips through `to_json` / `from_json` and
pickle. A pit loaded from JSON has no shell mask, so edits and `reconcile` need a
replay first.

## Block fractions and reconciliation

The plan section of bench `k` at mid-height is the toe offset by half the face
run (mitre joins), joined with the top road strip on the last bench, and the
design inside bench `k` is the vertical prism of that section. The design
fraction `f_b` of a block on bench `k` is the exact area of that section inside
the block's plan cell divided by the cell area. A block that crosses several
bench slabs (block height not equal to `H`) sums those plan shares weighted by
the share of its height on each slab, so the fraction stays exact for the
bench prisms with no sub-grid sampling. `block_fractions_no_ramp` comes from
the same design built without the ramp, and `bench_of_block` gives the bench
of each block's centre (`-1` outside the design).

`reconcile(model, econ)` evaluates the economics once and weights each block
three ways: 1 or 0 for the shell, `f_b` for the design, and the no-ramp
fraction. It reports

- `delta_discretization = no_ramp - shell`, the rock that benches and berms add
  or leave behind against the block shell,
- `delta_ramp = design - no_ramp`, the rock the ramp cut adds,

so `shell + delta_discretization + delta_ramp = design` holds on every bench and
for the total. A block that crosses bench slabs puts the share of its height on
each slab into that slab's row, so the bench rows add up to the totals for
every quantity. `reconcile` returns a `PitReconciliation` named tuple:
`by_bench` has a row per bench slab that holds shell or design rock (`bench`
counts from the design floor and goes negative below it), `summary` has one row
per quantity, and `sectors` is `sector_osa(sector_azimuths_deg)`. The tests
design a pit on 4 m and 5 m blocks with 10 m benches and check the fractions
against a clip of every cell by the bench sections, against a `4 x 4 x 4`
point sub-grid (within 1/8 of a block), and the 5 m and 4 m box pits against
the same pit on 10 m blocks.

`sector_osa(azimuths_deg)` casts a ray from the centroid of the bench 0 toe
along each azimuth and reports where it crosses the bench 0 toe and the top
crest, with `osa_deg = atan(height / (crest - toe))`. On a straight wall of
`n` benches of height `H`, face angle `a`, and berm `b` this is
`atan(n H / (n H cot a + (n - 1) b))`, which the tests check. A ray across the
ramp reports the flatter angle the ramp makes.

`pit_panels(designs, model, econ)` turns a sequence of designed phases into
bench-phase panels for scheduling. Phase `p` mines each block's fraction
`max(f_0, ..., f_p) - max(f_0, ..., f_(p-1))`, so the phases never mine a block
twice, and the panel table has one row per phase and block layer with
`phase`, `layer`, `elevation`, and the five reconciliation quantities. Summed
over panels, each quantity equals the cumulative design.

## Ramp-volume screening

Three functions estimate the rock a haul ramp adds before you project any
bench. A ramp of effective width `W_eff` (the road width less the berm it
replaces) pushes the wall above it outward by `W_eff`.

- `ramp_volume_straight(w_eff_m, depth_m, gradient)` is `W_eff D^2 / (2 g)`
  for a ramp that descends a straight wall of depth `D`.
- `ramp_volume_constant_radius(w_eff_m, depth_m, gradient, radius_m)` is
  `W_eff D^2 / (2 g) (1 + W_eff / (2 rho))` for a vertical wall whose inside
  road edge keeps the plan radius `rho`.
- `ramp_volume_pappus(chainage_m, wall_height_m, curvature, w_eff_m=...)`
  integrates `A (1 + kappa x_bar)` over stations along the inside edge, with
  `A = W_eff h` and `x_bar = W_eff / 2 + h cot(beta) / 2`. It leaves out any
  interval with a switchback station or a station where
  `1 + kappa (W_eff + h cot(beta)) <= 0` (a concave run tight enough that
  neighbouring sections overlap) and adds the bench-slice volumes of the
  benches those intervals cross instead.

`DesignedPit.ramp_slice_volumes()` gives those bench-slice volumes for a
design: `H` times the section area less the no-ramp section area, per bench.
On a model that covers the benches they equal the ramp term of `reconcile` at
unit density. The tests check the straight form against a numerical
cross-section integral and the Pappus integral against seeded Monte Carlo
volumes in a conical and a cylindrical pit:

```python
import mineplanning as mp
import numpy as np

print(f"{mp.ramp_volume_straight(20.0, 300.0, 0.10):,.0f} m3")
print(f"{mp.ramp_volume_constant_radius(20.0, 100.0, 0.10, 220.0):,.0f} m3")
s = np.linspace(0.0, 1000.0, 1001)
v = mp.ramp_volume_pappus(s, 0.1 * s, np.full_like(s, 1 / 220.0), w_eff_m=20.0)
print(f"{v.volume_m3:,.0f} m3")
```

```text
9,000,000 m3
1,045,455 m3
1,045,455 m3
```

## Surfaces

`to_surface()` returns a closed triangulated `mesh`: the floor, each bench
face and berm, the graded ramp road, and a flat cap on the top crest, with
outward faces. The pit part is a height field over the top crest region.

The road comes first. Each ramp's in-pit stations form a road loop (right edge
up, left edge back down), and both edges enter the mesh as constrained edges,
one vertex per station at its station elevation. Each station interval is
triangulated on its own, so every road triangle lies between two stations and
the mesh follows the road gradient. Where a toe or crest string crosses a road
edge, the crossing becomes a vertex of that edge at the road elevation, and
the string pieces inside the road strip are dropped. Where the road runs below
the rim on the top bench, a vertical cut wall joins it to the cap. On a tight
turn the inside edge point of a station can step back against the centreline
by a few centimetres (the station-scale turn is tighter than half the road
width), and the inside edge then crosses its own earlier segment. The surface
cuts that loop out at the crossing, the local loop removal of an offset
polyline: the crossing becomes an edge vertex, with its elevation linear in
length between the kept stations beside it, and the cross-sections of the
stations in the loop end on it. A step back that crosses nothing closes its
loop at the last edge vertex. No station is dropped: every segment of both
trimmed edges and every cross-section is a constrained edge. The validator
reports any station whose centreline radius is below half the road width (a
negative inside radius) as an error. Two ramps that overlap in plan, or a
ramp that overlaps itself, raise `SolverError`.

The rest of the plan splits into faces bounded by string pieces and road
edges. Each face is a constrained Delaunay triangulation: an ear-clipping
triangulation of its rings, followed by Lawson edge flips on every edge that is
not a string or road segment. A bench with several rings (two pits that share
benches, or an island) works the same way, with each hole assigned to the face
that contains it. The side slopes beside the road are these face triangles,
running from the road edge to the next string.

Without a ramp every bench is a polyhedron with all vertices on its toe and
crest planes, so the mesh volume equals the prismoidal sum
`H / 6 (A_0 + 4 A_mid + A_1)` of the mesh's own sections just inside each
bench and at mid-height, and the tests check that to `1e-9`. With a ramp the
tests check that every segment of both trimmed road edges is a chain of mesh
edges whose vertices sit on the straight grade between its two ends, that each
station cross-section is a chain of mesh edges, that the mesh is a closed
2-manifold of genus zero (directed-edge pairing, one face cycle around each
vertex, and `V - E + F = 2`), and that the downward faces cover the cap
exactly once in plan. `to_polylines()` and `ramp_centreline()` return
`polylines`.

## Topography

Pass `topography=` a protocol `mesh` (a height field in metres) to
`design_pit`. The design then runs benches upward until the top crest stands
above the ground everywhere, and raises `SolverError` if the model top comes
first. Bench sections clip to the ground at mid-bench, so block fractions and
reconciliation count rock below the ground only. `clipped_strings` returns the
toe and crest strings cut at the ground, and `daylight` returns the closed
loops where the walls meet it. `to_surface()` clips the closed pit solid at the
ground: `engine="wireframes"` uses `wireframes.Mesh.clip_by_surface`,
`engine="in-house"` mineplanning's own triangle clipper, and `"auto"` picks
wireframes when it imports. The tests check the clipped void on a flat and an
inclined plane against the exact integral of `min(ground, cap) - bottom` over
the lower faces of the unclipped solid, to `1e-9` in-house and `1e-6` through
wireframes. With a topography, a ramp that daylights stops there and an exit
road on the ground joins it to the exit pose, which the validator checks as
without a topography. The in-house clipper cuts the vertical road walls in their
own plane, against each ground triangle they stand under. On flat ground at the
elevation of the road's last station, the pit surface touches the ground along
part of that station's cross-section from both sides, so two sheets of the void
meet there. The clipper sorts the faces around each such edge by angle, pairs
the two faces that close each solid wedge, and gives every extra fan of faces
at a vertex its own copy of the vertex. No coordinate moves. The tests check
the void as a strict closed 2-manifold (every edge in exactly two faces, one
fan around each vertex, and `V - E + F = 2`) on flat ground, on an inclined
plane, and on flat ground at the road's last station elevation.

## Dumps

`design_dump(toe, repose_angle_deg=..., lift_height_m=...)` takes a horizontal
toe ring (all `z` equal) and builds lifts upward. Each lift top is the lift base
offset inward by `h / tan(repose)`. The next base is that top
offset inward by `berm_setback_m`. Pass one repose angle, or one per toe segment.
Each lift volume is the prismoidal `h / 6 (A_base + 4 A_mid + A_top)`, and the
last lift stops at the apex (found by bisection when the top would close),
at `max_lifts`, at `target_elevation_m`, or at `target_volume_m3` (by
bisection on the lift height). `stop_reason` names the case. A square toe of side
`s` at 45 degrees with no setback gives the pyramid of height `s / 2` and volume
`s^3 / 6`, which the tests check to `1e-9`.

With `topography=`, the toe drapes on the ground (a vertex at every crossing of
a topography edge), and the dump surface is the lower envelope of repose cones
standing on the draped toe. The section at elevation `z` is the toe polygon
minus the ground at or above `z` minus the hull of the cone sections, and lift
volumes come from adaptive Simpson integration of the section area. A
non-horizontal toe without a topography raises `InvalidInput`. On a square toe of side `a` draped on the plane
`z = s x` the envelope above the ground is
`min(x (T - s), (a - x)(T + s), y K, (a - y) K)` with `T = tan(repose)` and
`K = sqrt(T^2 - s^2)`, and the tests check the dump volume against its exact
integral to `1e-6`. `draped` and `toe_elevations` describe the draped toe.

With `berm_setback_m > 0` on a topography, every lift above the first also
keeps off the zone below its base `z_b` (the toe polygon minus the lift-below
top and minus the ground at or above `z_b`): its section at `z` loses that
zone grown by `berm_setback_m + (z - z_b) / tan(repose)`. On flat ground this
gives the horizontal lifts with berms, which the tests check to `1e-6`.
Projection stops with `setback_closes` when nothing is left just above a
lift base.

`to_surface()` of a draped dump is a closed height-field solid between the
ground and the dump top: slabs at every toe vertex `y` and on a plan grid of
1/256 of the toe diagonal, with the top at the lower cone envelope (its exact
minimum over each toe segment), capped at the last lift top and lowered by the
berm setbacks. Where the top meets the ground the two share a vertex. The tests
check closedness and that the mesh volume matches `volume_m3` to `5e-4`.

## Example

The plan geometry kernel on a 100 m square: a round offset and the band between the two rings.

```python
import mineplanning as mp
import numpy as np

square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
(grown,) = mp.offset_polygon(square, 10.0, join="round")
band = mp.polygon_boolean([grown], [square], "difference")
print(f"{len(grown)} vertices after a 10 m round offset, {len(band)} rings in the band")
```

```text
72 vertices after a 10 m round offset, 2 rings in the band
```

A conical shell that widens 18 m per bench, designed with a 20 m spiral ramp at 10 % gradient:

```python
nx, ny, nz = 40, 40, 6
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
r = np.hypot((ix + 0.5) * 10.0 - 200.0, (iy + 0.5) * 10.0 - 200.0)
shell = r < 50.0 + 18.0 * iz  # a cone that widens 18 m per bench
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "domain": np.ones(i.size, np.int32),
        "density": np.full(i.size, 2.7),
        "au": np.where(r < 60.0, 2.0, 0.2),
    },
}
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
ramp = mp.RampRule(
    exit_point=(200.0, 380.0, 60.0),
    exit_azimuth_deg=0.0,
    width_m=20.0,
    max_gradient=0.10,
    min_turn_radius_m=15.0,
)
pit = mp.design_pit(model, shell, slopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=20.0)
print(pit)
print(f"valid: {pit.is_valid}, ramp plan length {pit.ramp['chainage_m'][-1]:.0f} m")
```

```text
DesignedPit(6 benches, floor 0.0 m, 644 ramp stations, 0 validation errors)
valid: True, ramp plan length 791 m
```

The reconciliation splits the change in tonnes into a discretization term and a ramp term, and the pit surface is a closed solid:

```python
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=50.0,
            recovery=0.9,
            mining_cost_per_t=2.0,
            processing_cost_per_t=10.0,
        ),
    ]
)
s = pit.reconcile(model, econ).summary
k = list(s["quantity"]).index("tonnes")
print(
    f"tonnes: shell {s['shell'][k]:,.0f}, discretization {s['delta_discretization'][k]:+,.0f}, ramp {s['delta_ramp'][k]:+,.0f}, design {s['design'][k]:,.0f}"
)
surface = pit.to_surface()
print(surface, f"{surface.volume:,.0f} m3")
```

```text
tonnes: shell 5,065,200, discretization -7,167, ramp +71,752, design 5,129,785
Mesh(4148 vertices, 8292 triangles) 1,900,275 m3
```

A waste dump on a 300 x 200 m footprint, in 10 m lifts at a 37 degree repose angle:

```python
toe = np.array([[600.0, 0.0, 40.0], [900.0, 0.0, 40.0], [900.0, 200.0, 40.0], [600.0, 200.0, 40.0]])
dump = mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=8.0)
print(dump)
```

```text
DesignedDump(5 lifts, volume_m3=1208760.0, stop="setback_closes")
```

The full script, with its checks and printed output, is on the [Pit design](../examples/07-pit-design.md) example page.
