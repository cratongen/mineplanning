"""Design benches, a spiral ramp, and dumps, then reconcile the design with its shell.

A 40 x 40 x 6 grid of 10 m blocks holds a conical shell that widens 18 m per
bench. `design_pit` turns it into toe and crest strings with a 20 m spiral
ramp at 10 % gradient that ends on a flat exit road, the reconciliation splits
the shell-to-design difference into discretization and ramp terms and reports
the achieved overall slope per sector, and the recipe replays the design bit
for bit. A sub-blocked copy of the model reconciles sub-block by sub-block. Screening
estimates give the ramp volume without a design, and the same shell on 5 m blocks
gives the same 10 m benches and tonnes. The same shell under an inclined topography stops where its walls
daylight, and the void below the ground is the mined volume. A waste dump on a
flat 300 x 200 m footprint closes at its apex, and a second one drapes over an
inclined slope with 5 m berms and gives a closed solid of its volume. The plan
kernel clips a haul road centreline at the pit crest, cuts a loop out of a
digitized road string, and smooths the road edge with a B-spline.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 6
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
r = np.hypot((ix + 0.5) * 10.0 - 200.0, (iy + 0.5) * 10.0 - 200.0)
shell = r < 50.0 + 18.0 * iz
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "domain": np.ones(idx.size, dtype=np.int32),
        "density": np.full(idx.size, 2.7),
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
assert pit.is_valid, pit.validation
print(f"ramp: {len(pit.ramp)} stations, {pit.ramp['chainage_m'][-1]:.0f} m plan length")

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=50.0,
            recovery=0.9,
            processing_cost_per_t=10.0,
            mining_cost_per_t=2.0,
        ),
    ]
)
rec = pit.reconcile(model, econ)
by_bench, summary = rec.by_bench, rec.summary
for i, q in enumerate(summary["quantity"]):
    print(
        f"{q:>15}: shell {summary['shell'][i]:14,.0f}  discretization {summary['delta_discretization'][i]:+12,.0f}"
        f"  ramp {summary['delta_ramp'][i]:+12,.0f}  design {summary['design'][i]:14,.0f}"
    )

# Mass balance: the design tonnes are the block tonnes weighted by the fractions,
# and shell + delta_discretization + delta_ramp = design on every bench.
tonnes = mp.evaluate_economics(model, econ).tonnes
assert np.isclose(summary["design"][0], np.sum(pit.block_fractions * tonnes), rtol=1e-12)
balance = by_bench["tonnes_shell"] + by_bench["tonnes_delta_discretization"] + by_bench["tonnes_delta_ramp"]
assert np.allclose(balance, by_bench["tonnes_design"], rtol=1e-12)

# The same reconciliation on a sub-blocked model with every cell cut into 8 x 8 columns.
# Sub-blocks that copy their cell's grade reconcile to the block model. Sub-blocks graded at
# their own centre resolve the 60 m ore contact: same tonnes, more ore.
t = (np.arange(8) + 0.5) / 8
corner = np.array([[a, b] for b in t for a in t])
parent = np.repeat(idx, len(corner))
offset = np.column_stack([np.tile(corner, (idx.size, 1)), np.full(parent.size, 0.5)]).astype(np.float32)
fine = {
    **model,
    "layout": "subblocked",
    "parent": parent.astype(np.uint64),
    "offset": offset,
    "scale": np.tile(np.float32([0.125, 0.125, 1.0]), (parent.size, 1)),
    "columns": {name: v[parent] for name, v in model["columns"].items()},
}
copied = pit.reconcile(fine, econ).summary
assert np.allclose(copied["design"], summary["design"], rtol=1e-9)
sr = np.hypot((ix[parent] + offset[:, 0]) * 10.0 - 200.0, (iy[parent] + offset[:, 1]) * 10.0 - 200.0)
fine["columns"] = {**fine["columns"], "au": np.where(sr < 60.0, 2.0, 0.2)}
resolved = pit.reconcile(fine, econ).summary
assert np.isclose(resolved["design"][0], summary["design"][0], rtol=1e-9)
print(
    f"sub-blocked: design ore {resolved['design'][1]:,.0f} t against {summary['design'][1]:,.0f} t on whole blocks"
)

for az, osa in zip(rec.sectors["azimuth_deg"], rec.sectors["osa_deg"], strict=True):
    print(f"sector {az:5.1f} deg: overall slope {osa:.2f} deg")

# Bench-phase panels for scheduling: one phase here, so the panels sum to the design.
panels = mp.pit_panels([pit], model, econ)
assert np.isclose(np.sum(panels["tonnes"]), summary["design"][0], rtol=1e-12)

# Ramp-volume screening needs no design: a 20 m road replacing a 6 m berm adds 14 m of wall.
w_eff = 20.0 - 6.0
straight = mp.ramp_volume_straight(w_eff, 60.0, 0.10)
curved = mp.ramp_volume_constant_radius(w_eff, 60.0, 0.10, 100.0)
print(f"screening: straight wall {straight:,.0f} m3, 100 m radius {curved:,.0f} m3")
# The design's own ramp volume per bench is the section difference against the no-ramp
# design. Here the shell footprints already reach past most of the road cut, so it is
# smaller than the screening estimate; at 2.7 t/m3 it is the reconciled ramp tonnage.
slices = pit.ramp_slice_volumes()
print(f"design ramp slices: {np.sum(slices):,.0f} m3")
assert np.isclose(2.7 * np.sum(slices), summary["delta_ramp"][0], rtol=1e-9)

# The same shell on 5 m blocks: each 10 m bench spans two block layers, and the design
# and its tonnes match the 10 m model.
fine5 = {**model, "size": (10.0, 10.0, 5.0), "count": (nx, ny, 12)}
fine5["columns"] = {
    name: np.repeat(v.reshape(nz, -1), 2, axis=0).reshape(-1) for name, v in model["columns"].items()
}
shell5 = np.repeat(shell.reshape(nz, -1), 2, axis=0).reshape(-1)
pit5 = mp.design_pit(fine5, shell5, slopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=20.0)
assert all(np.array_equal(a.coords, b.coords) for a, b in zip(pit.strings, pit5.strings, strict=True))
rec5 = pit5.reconcile(fine5, econ)
assert np.allclose(rec5.summary["design"], summary["design"], rtol=1e-9)
assert np.allclose(rec5.by_bench["tonnes_design"], by_bench["tonnes_design"], rtol=1e-9)
print(
    f"5 m blocks: {pit5.n_benches} benches of {pit5.bench_height_m:.0f} m, design {rec5.summary['design'][0]:,.0f} t"
)

again = mp.replay_pit_design(pit.recipe, model, slopes)
assert all(np.array_equal(a.coords, b.coords) for a, b in zip(pit.strings, again.strings, strict=True))
surface = pit.to_surface()
print(f"pit surface: {surface}, {surface.volume:,.0f} m3")
# The graded road is part of the surface: every right road edge point of the spiral
# is a mesh vertex at its station elevation.
in_pit = ~np.asarray(pit.ramp["exit"])
edge = np.column_stack([pit.ramp["right_x"], pit.ramp["right_y"], pit.ramp["z"]])[in_pit]
vertices = {tuple(p) for p in surface.coords}
assert all(tuple(p) in vertices for p in edge)
print(f"road edge stations in the mesh: {len(edge)}")

# An inclined ground surface, z = 35 + 0.05 (x - 200), as a two-triangle mesh.
corners = np.array([[x, y, 35.0 + 0.05 * (x - 200.0)] for y in (-100.0, 500.0) for x in (-100.0, 500.0)])
ground = {"kind": "mesh", "coords": corners, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}
open_pit = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0, topography=ground)
assert open_pit.is_valid, open_pit.validation
void = open_pit.to_surface(engine="in-house")
print(f"under topography: {open_pit.n_benches} benches, {void.volume:,.0f} m3 below the ground")
loop = open_pit.daylight[0]
assert np.allclose(loop[:, 2], 35.0 + 0.05 * (loop[:, 0] - 200.0), atol=1e-9)

toe = np.array([[600.0, 0.0, 40.0], [900.0, 0.0, 40.0], [900.0, 200.0, 40.0], [600.0, 200.0, 40.0]])
dump = mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=8.0)
print(dump)
assert np.isclose(dump.to_surface().volume, dump.volume_m3, rtol=1e-8)

# Drape a dump toe on the ground z = 0.2 x; its repose cones rise from the slope.
slope = {
    "kind": "mesh",
    "coords": np.array([[x, y, 0.2 * x] for y in (-50.0, 150.0) for x in (-50.0, 150.0)]),
    "triangles": np.array([[0, 1, 3], [0, 3, 2]]),
}
draped_toe = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 20.0], [100.0, 100.0, 20.0], [0.0, 100.0, 0.0]])
draped = mp.design_dump(
    draped_toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=5.0, topography=slope
)
print(draped)
assert draped.draped and draped.stop_reason in ("apex", "setback_closes")
solid = draped.to_surface()
print(f"draped dump surface: {solid}, {solid.volume:,.0f} m3")
assert np.isclose(solid.volume, draped.volume_m3, rtol=5e-4)

# Plan kernel on strings: clip a straight haul road at the top crest ring of the design.
crest = max((s for s in pit.strings if s.kind == "crest"), key=lambda s: s.bench).coords[:, :2]
road = np.array([[-50.0, 200.0], [450.0, 200.0]])
inside = mp.clip_polyline(road, crest)
outside = mp.clip_polyline(road, crest, keep_inside=False)
length = lambda p: float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
print(
    f"road across the crest: {len(inside)} piece inside ({sum(map(length, inside)):.1f} m), {len(outside)} outside"
)
assert np.isclose(sum(map(length, inside + outside)), length(road), rtol=1e-12)

# A digitized road string that loops back over itself: cleanup cuts the loop at the
# crossing and keeps the start and the end; a B-spline then rounds the remaining corners.
digitized = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 20.0], [40.0, 20.0], [40.0, -20.0], [100.0, -20.0]])
cut = mp.clean_string(digitized)
print(f"loop cut: {len(digitized)} vertices -> {cut.tolist()}")
smooth = mp.clean_string(digitized, smooth="bspline", smooth_steps=8)
steps = np.hypot(*np.diff(smooth, axis=0).T)
assert np.array_equal(smooth[[0, -1]], digitized[[0, -1]]) and steps.min() > 0.0
print(f"smoothed edge: {len(smooth)} vertices, shortest step {steps.min():.2f} m")
