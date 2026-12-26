# Parametric pit and dump design

`design_pit` turns a target pit shell (a boolean block mask) into horizontal toe and crest bench strings from the floor up, with optional spiral haul ramps and topography clipping. `design_dump` projects flat or terrain-draped waste dumps in lifts. `DesignedPit.reconcile` decomposes shell-to-design changes into discretization and ramp terms.

## Plan geometry kernel

The design engine runs on a 2D geometry kernel exposed as `offset_polygon`, `offset_polyline`, `polygon_boolean`, `clip_polyline`, `simplify_polyline`, `clean_string`, and `snap_bench`:

- **Booleans** rebase coordinates onto the joint bounding-box centre and snap to an integer grid of roughly `4e8` units across the extent. Hobby snap rounding resolves crossings and T-junctions before exact integer ray classification under `nonzero` or `positive` fill rules.
- **Offsets** propagate a time-parametrized wavefront with per-segment distances and `"mitre"`, `"round"`, or `"square"` joins. Round joins use circumscribed polygons so an outward round offset never falls inside the exact Minkowski sum.
- **Open-path clipping** (`clip_polyline`) splits a polyline at every ring crossing and keeps inside or outside pieces in path order.
- **Cleanup** (`clean_string`) merges near-duplicates, cuts self-intersecting loops, drops spikes, simplifies with Douglas-Peucker, and supports optional `"bspline"` or `"chaikin"` smoothing.

## Benches, pins, and overrides

Bench height `H` comes from `SlopeSectorTable` when all rows share one height, or from the block height otherwise. Bench `k` spans `floor + k * H` to `floor + (k + 1) * H`:

1. **Floor (bench 0 toe):** opens the lowest shell layer by `max(min_floor_width_m / 2, smoothing_radius_m)` and closes by `smoothing_radius_m`. An empty floor raises `SolverError`.
2. **Upper toes (`k > 0`):** takes the union of bench `k - 1` crest offset outward by its catch berm, the smoothed shell footprint overlapping bench `k`, and any ramp road cut from the bench below.
3. **Domain and sector lookup:** splits each toe ring at wall-rock domain contacts and block edges, reading `face_angle_deg`, `berm_width_m`, and `min_berm_width_m` from `SlopeSectorTable` along a smoothed chord azimuth.
4. **Crests:** offsets each toe outward by `H / tan(face)` per segment using mitre joins.

Use `with_pinned_vertices(bench, kind, indices, coords)` to move vertices on one bench and regenerate every bench above it while leaving lower benches untouched. Use `with_segment_override(bench, segment, face_angle_deg=..., berm_width_m=...)` to override table values on individual segments. Edits are not clamped; violations surface as errors in `validation`.

## Haul ramps, switchbacks, and exits

Each `RampRule` in `ramps=[...]` inserts one spiral ramp from the floor to the rim. On each bench, the centreline blends smoothly off the previous run's end tangent and solves by secant iteration so the steepest edge or centreline stays within `max_gradient`. The road strip cuts into the next bench toe.

- **Switchbacks:** `switchback_azimuths_deg` triggers Dubins U-turns of radius `switchback_radius_m` onto an outward lane and reverses travel direction. Switchbacks hold constant elevation by default (`switchback_graded=False`) or climb when `switchback_graded=True`.
- **Exits:** a joint secant search chooses floor anchors so each ramp top reaches `(exit_point, exit_azimuth_deg)` via a flat Dubins exit connector (`exit=True`). Under a topography mesh, the ramp stops where it daylights and follows the ground to the exit pose.

`DesignedPit.ramp` exposes one row per station with coordinates, road edges, `chainage_m`, `radius_m`, `centreline_gradient`, `inside_gradient`, `switchback`, and `exit`.

## Validation and replay

`pit.validation` lists `(severity, message)` checks starting at 10 micrometres; `pit.is_valid` is true when zero errors exist. Checks cover floor width, face angle, minimum berm width, road width, turning radius, gradients, ramp cut containment, switchback radius, exit geometry, ramp overlap, and topography coverage.

`pit.recipe` stores a `DesignRecipe` holding every input, pin, override, topography, and resolved ramp anchor. `replay_pit_design(recipe, model, slopes)` reproduces every string coordinate, ramp column, and block fraction bit for bit.

## Block fractions, reconciliation, and ramp screening

Mid-bench design sections yield exact cell area fractions `block_fractions` (weighting vertically across slabs when block height differs from `H`). `block_fractions_no_ramp` stores the matching no-ramp fractions.

`pit.reconcile(model, econ)` splits shell-to-design changes into `delta_discretization = no_ramp - shell` and `delta_ramp = design - no_ramp`, guaranteeing:

$$\text{shell} + \Delta_{\text{discretization}} + \Delta_{\text{ramp}} = \text{design}$$

on every bench and overall. `reconcile` works on both regular and `"subblocked"` models and returns `PitReconciliation(by_bench, summary, sectors)`. `pit_panels(designs, model, econ)` converts sequential pit designs into non-overlapping bench-phase scheduling panels.

Before projecting benches, screen added ramp rock with `ramp_volume_straight`, `ramp_volume_constant_radius`, and `ramp_volume_pappus`, or read bench-by-bench slice volumes from `pit.ramp_slice_volumes()`.

## Surfaces, topography, and waste dumps

`pit.to_surface()` returns a closed, outward-wound triangulated `Mesh` built by constrained Delaunay triangulation around road edges and bench strings. When you pass `topography=` (a protocol `mesh` in metres), `design_pit` projects benches above the ground, clips `block_fractions` and `clipped_strings` at the surface, reports `daylight` loops, and clips `to_surface()` to the terrain (`engine="auto"`, `"wireframes"`, or `"in-house"`).

`design_dump(toe, repose_angle_deg=..., lift_height_m=...)` projects lifts upward from a horizontal toe ring with inward berm setbacks until `apex`, `max_lifts`, `target_elevation_m`, `target_volume_m3`, or `setback_closes`. Pass `topography=` to drape the toe over inclined terrain and integrate the exact lower envelope of repose cones; `dump.to_surface()` returns the closed dump solid.

## Worked example

Design a conical pit with a 20 m spiral ramp, reconcile against the shell, screen ramp volume, and size a waste dump:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 6
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
r = np.hypot((ix + 0.5) * 10.0 - 200.0, (iy + 0.5) * 10.0 - 200.0)
shell = r < 50.0 + 18.0 * iz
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
surface = pit.to_surface()
print(pit)
print(
    f"tonnes: shell {s['shell'][k]:,.0f}, disc {s['delta_discretization'][k]:+,.0f}, "
    f"ramp {s['delta_ramp'][k]:+,.0f}, design {s['design'][k]:,.0f}"
)
print(surface, f"{surface.volume:,.0f} m3")
```

```text
DesignedPit(6 benches, floor 0.0 m, 644 ramp stations, 0 validation errors)
tonnes: shell 5,065,200, disc -7,167, ramp +71,752, design 5,129,785
Mesh(4148 vertices, 8292 triangles) 1,900,275 m3
```

Screen straight and curved ramp volumes and project a 5-lift waste dump:

```python
print(f"straight 300 m ramp: {mp.ramp_volume_straight(20.0, 300.0, 0.10):,.0f} m3")
toe = np.array([[600.0, 0.0, 40.0], [900.0, 0.0, 40.0], [900.0, 200.0, 40.0], [600.0, 200.0, 40.0]])
dump = mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=8.0)
print(dump)
```

```text
straight 300 m ramp: 9,000,000 m3
DesignedDump(5 lifts, volume_m3=1208760.0, stop="setback_closes")
```

Run the full deposit script on the [Pit design](../examples/05-pit-design.md) example page.
