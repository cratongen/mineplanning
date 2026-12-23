"""Design benches, a 28 m spiral ramp, and valley waste dumps on the Cordillera porphyry.

Turns the ultimate pit shell of ``mp.datasets.porphyry_cu_au(scale="compact")`` into
parametric toe and crest bench strings clipped to the 3D valley-and-ridge topography,
reconciles discretization and ramp deltas bench by bench, verifies bit-for-bit recipe
replay, compares ramp-volume screening estimates, builds bench-phase scheduling panels,
sizes both flat and hillside-draped waste dumps, and runs plan-view haul-road geometry
operations (clipping, loop cutting, and B-spline smoothing).
"""

import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="standard")
model = bundle["model"]
slopes = bundle["slopes"]
design_slopes = bundle["design_slopes"]
econ = bundle["econ"]
topo = bundle["topography"]
nx, ny, nz = model["count"]
dx, dy, dz = model["size"]
x0, y0, z0 = model["origin"]
n = nx * ny * nz

graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
design_model = {**model, "columns": {**model["columns"], "domain": np.ones(n, dtype=np.int32)}}

# 28 m two-lane spiral ramp exiting SW outside the pit crest on the terrain surface.
xc_mid, yc_mid = bundle["meta"]["x_center"], bundle["meta"]["y_center"]
ramp = bundle["ramp"]
pit = mp.design_pit(
    design_model,
    upit.mask,
    design_slopes,
    ramps=[ramp],
    min_floor_width_m=60.0,
    smoothing_radius_m=30.0,
    topography=topo,
)
print(pit)
assert pit.is_valid, pit.validation
print(f"ramp: {len(pit.ramp)} stations, {pit.ramp['chainage_m'][-1]:.0f} m plan length")

rec = pit.reconcile(design_model, econ)
by_bench, summary = rec.by_bench, rec.summary
for i, q in enumerate(summary["quantity"]):
    print(
        f"{q:>15}: shell {summary['shell'][i]:14,.0f}  discretization {summary['delta_discretization'][i]:+13,.0f}"
        f"  ramp {summary['delta_ramp'][i]:+13,.0f}  design {summary['design'][i]:14,.0f}"
    )

tonnes = mp.evaluate_economics(design_model, econ).tonnes
assert np.isclose(summary["design"][0], np.sum(pit.block_fractions * tonnes), rtol=1e-12)
balance = by_bench["tonnes_shell"] + by_bench["tonnes_delta_discretization"] + by_bench["tonnes_delta_ramp"]
assert np.allclose(balance, by_bench["tonnes_design"], rtol=1e-11)

for az, osa in zip(rec.sectors["azimuth_deg"], rec.sectors["osa_deg"], strict=True):
    print(f"sector {az:5.1f} deg: overall slope {osa:.2f} deg")

# Bench-phase panels for downstream production scheduling.
panels = mp.pit_panels([pit], design_model, econ)
assert np.isclose(np.sum(panels["tonnes"]), summary["design"][0], rtol=1e-12)

# Ramp-volume screening estimates vs actual design ramp slices.
pit_depth_m = pit.n_benches * pit.bench_height_m
w_eff = ramp.width_m - 8.5
straight = mp.ramp_volume_straight(w_eff, pit_depth_m, ramp.max_gradient)
curved = mp.ramp_volume_constant_radius(w_eff, pit_depth_m, ramp.max_gradient, 180.0)
slices = pit.ramp_slice_volumes()
print(
    f"screening ({pit_depth_m:.0f} m depth): straight {straight / 1e6:.2f} Mm3, 180 m radius {curved / 1e6:.2f} Mm3"
)
print(f"design ramp slice volume: {np.sum(slices) / 1e6:.2f} Mm3")

# Bit-for-bit deterministic replay from recipe + closed triangulated pit surface.
again = mp.replay_pit_design(pit.recipe, design_model, design_slopes)
assert all(np.array_equal(a.coords, b.coords) for a, b in zip(pit.strings, again.strings, strict=True))
surface = pit.to_surface()
print(f"pit surface: {surface}, void volume {surface.volume / 1e6:.2f} Mm3")

# Waste dumps: flat western valley apron + hillside-draped dump over the 3D terrain mesh.
dump = mp.design_dump(bundle["dump_toe"], repose_angle_deg=37.0, lift_height_m=15.0, berm_setback_m=10.0)
print(f"apron dump: {dump}, {dump.volume_m3 / 1e6:.2f} Mm3")
assert np.isclose(dump.to_surface().volume, dump.volume_m3, rtol=1e-5)

slope_mesh = {
    "kind": "mesh",
    "coords": np.array([[x, y, 2380.0 + 0.14 * x] for y in (-50.0, 350.0) for x in (-50.0, 350.0)]),
    "triangles": np.array([[0, 1, 3], [0, 3, 2]]),
}
draped_toe = np.array(
    [[20.0, 20.0, 2382.8], [220.0, 20.0, 2410.8], [220.0, 220.0, 2410.8], [20.0, 220.0, 2382.8]]
)
draped = mp.design_dump(
    draped_toe, repose_angle_deg=37.0, lift_height_m=15.0, berm_setback_m=8.0, topography=slope_mesh
)
print(f"hillside-draped dump: {draped}, {draped.volume_m3 / 1e6:.2f} Mm3")
assert draped.draped and np.isclose(draped.to_surface().volume, draped.volume_m3, rtol=1e-3)

# Plan-view haul-road geometry kernel: clip a haul road at the pit daylight perimeter and clean/smooth a digitized string.
crest = max((s for s in pit.strings if s.kind == "crest"), key=lambda s: s.bench).coords[:, :2]
road = np.array([[x0 - 80.0, yc_mid], [x0 + nx * dx + 80.0, yc_mid]])
inside = mp.clip_polyline(road, crest)
outside = mp.clip_polyline(road, crest, keep_inside=False)
length = lambda p: float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
print(
    f"haul road across crest: {len(inside)} piece inside ({sum(map(length, inside)):.1f} m), {len(outside)} outside"
)
assert np.isclose(sum(map(length, inside + outside)), length(road), rtol=1e-12)

digitized = np.array([[0.0, 0.0], [90.0, 0.0], [90.0, 30.0], [60.0, 30.0], [60.0, -30.0], [150.0, -30.0]])
cut = mp.clean_string(digitized)
smooth = mp.clean_string(digitized, smooth="bspline", smooth_steps=8)
steps = np.hypot(*np.diff(smooth, axis=0).T)
assert np.array_equal(smooth[[0, -1]], digitized[[0, -1]]) and steps.min() > 0.0
print(f"digitized road cleanup: {len(digitized)} -> {len(cut)} vertices, B-spline {len(smooth)} vertices")

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, TEAL, save

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    toe_lbl, crest_lbl = "Toe strings", "Crest strings"
    for s in pit.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]]) - np.array([x0, y0])
        if s.kind == "toe":
            ax1.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=0.9, label=toe_lbl)
            toe_lbl = None
        else:
            ax1.plot(pts[:, 0], pts[:, 1], color=GRAY, lw=0.7, ls="--", label=crest_lbl)
            crest_lbl = None
    ax1.plot(
        pit.ramp["left_x"] - x0, pit.ramp["left_y"] - y0, color=HIGHLIGHT, lw=1.8, label="28 m spiral ramp"
    )
    ax1.plot(pit.ramp["right_x"] - x0, pit.ramp["right_y"] - y0, color=HIGHLIGHT, lw=1.8)
    if pit.daylight:
        dl = pit.daylight[0][:, :2] - np.array([x0, y0])
        ax1.plot(dl[:, 0], dl[:, 1], color=TEAL, lw=1.8, label="Terrain daylight")
    ax1.set_aspect("equal")
    ax1.set_title("Parametric pit design under 3D topography")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Local Northing (m)")
    ax1.legend(
        loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )

    d_lbl = "Dump lift strings"
    for s in dump.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]]) - np.array([x0, y0])
        col = HIGHLIGHT if s.bench == 0 else ACCENT
        ax2.plot(
            pts[:, 0],
            pts[:, 1],
            color=col,
            lw=1.1,
            label="Base toe" if s.bench == 0 else (d_lbl if s.bench == 1 else None),
        )
        if s.bench == 1:
            d_lbl = None
    ax2.set_aspect("equal")
    ax2.set_title("Western valley waste dump (550 x 380 m, 15 m lifts)")
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Local Northing (m)")
    ax2.legend(
        loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    fig.tight_layout()
    save(fig, "pit_and_dump_plan")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.7))
    benches = np.arange(len(by_bench))
    w_bar = 0.25
    ax1.bar(benches - w_bar, by_bench["tonnes_shell"] / 1e6, width=w_bar, color=GRAY, label="Shell")
    ax1.bar(benches, by_bench["tonnes_design"] / 1e6, width=w_bar, color=ACCENT, label="Design")
    ax1.bar(
        benches + w_bar, by_bench["tonnes_delta_ramp"] / 1e6, width=w_bar, color=HIGHLIGHT, label="Ramp delta"
    )
    ax1.set_xticks(benches[::2])
    ax1.set_xticklabels([f"{int(z0 + b * dz)}" for b in benches[::2]], rotation=35, ha="right", fontsize=7.5)
    ax1.set_title("Shell-to-design tonnage reconciliation by bench")
    ax1.set_xlabel("Bench toe elevation (m RL)")
    ax1.set_ylabel("Rock tonnage (Mt)")
    ax1.legend(loc="upper left", fontsize=8)

    az = rec.sectors["azimuth_deg"]
    osa = rec.sectors["osa_deg"]
    ax2.bar(np.arange(len(az)), osa, width=0.55, color=TEAL, alpha=0.85, label="Achieved OSA")
    ira_ref = float(np.mean([design_slopes.inter_ramp_angle(1, float(a)) for a in az]))
    ax2.axhline(ira_ref, color=INK, lw=1.4, ls="--", label=f"Mean target IRA ({ira_ref:.1f} deg)")
    ax2.set_xticks(np.arange(len(az)))
    ax2.set_xticklabels([f"{a:.0f} deg" for a in az])
    ax2.set_ylim(0.0, max(ira_ref + 8.0, float(osa.max()) + 6.0))
    ax2.set_title("Achieved overall slope angle by wall sector")
    ax2.set_xlabel("Sector azimuth")
    ax2.set_ylabel("Slope angle (deg)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "pit_reconciliation_and_osa")
except ImportError:
    pass
