"""Cut nested shells into width-enforced pushbacks and tabulate pit reserves.

A 40 x 40 x 12 grid of 10 m blocks holds a copper pipe whose grade fades with
depth. Warm-started nested shells over 15 revenue factors give the ordering
field. Four tonnage-balanced phases are cut from it, every bench increment is
opened by a 30 m disc, and the reserve tables are checked against the block
model.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 12
n = nx * ny * nz
rng = np.random.default_rng(202605)
idx = np.arange(n)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
dist2 = ((ix - (nx - 1) / 2.0) / 7.0) ** 2 + ((iy - (ny - 1) / 2.0) / 7.0) ** 2
core = np.exp(-0.5 * dist2) * np.exp(-0.08 * (nz - 1 - iz))
model = {
    "origin": (1000.0, 2000.0, 100.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "density": rng.uniform(2.6, 2.8, n),
        "cu": rng.lognormal(-0.9, 0.35, n) * core,
        "domain": np.ones(n, dtype=np.int32),
    },
    "units": {"density": "t/m3", "cu": "%"},
    "length_unit": "m",
}

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(
            1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=5.3, min_berm_width_m=4.0
        )
    ]
)
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination("leach", recovery=0.55, mining_cost_per_t=2.5, processing_cost_per_t=4.0, **metal),
        mp.Destination("mill", recovery=0.88, mining_cost_per_t=2.5, processing_cost_per_t=14.0, **metal),
    ]
)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.0, 15))

rules = mp.PushbackRules(
    num_phases=4,
    min_mining_width_m=20.0,
    min_pushback_width_m=30.0,
    tonnage_bounds_ratio=(0.5, 2.0),
)
pushbacks = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
print(pushbacks)
print("raw thresholds (revenue factor):", np.round(pushbacks.thresholds, 3))
by_phase = pushbacks.by_phase
for p in range(pushbacks.num_phases):
    print(
        f"phase {p}: rock={by_phase['rock_tonnes'][p]:12,.0f} t, ore={by_phase['ore_tonnes'][p]:11,.0f} t, "
        f"SR={by_phase['strip_ratio'][p]:5.2f}, cu={by_phase['grade_cu'][p]:.3f} %, "
        f"value=${by_phase['value'][p]:13,.0f}"
    )
print(f"width loss: {pushbacks.width_loss_tonnes:,.0f} t, ${pushbacks.width_loss_value:,.0f}")
print(f"{len(pushbacks.by_panel)} bench-phase-destination panels")

# Closure, nesting, and mass and metal balance against the block model.
val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
mined = pushbacks.phase_of_block >= 0
prev = np.zeros(n, dtype=bool)
for p in range(pushbacks.num_phases):
    cum = pushbacks.phase_mask(p, cumulative=True)
    assert graph.is_closed(cum) and np.all(prev <= cum) and cum.sum() > prev.sum()
    prev = cum
for table in (pushbacks.by_phase, pushbacks.by_bench, pushbacks.by_panel):
    assert np.isclose(table["rock_tonnes"].sum(), val.tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(table["ore_tonnes"].sum(), val.ore_tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(table["contained_metal"].sum(), val.contained_metal[mined].sum(), rtol=1e-9)
envelope = val.tonnes[shells.shell_of_block >= 0].sum()
assert np.isclose(pushbacks.by_phase["rock_tonnes"].sum() + pushbacks.width_loss_tonnes, envelope, rtol=1e-9)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from common import ACCENT, AMBER, GRAY, HIGHLIGHT, INK, LIGHT, TEAL, save

    # Figure 1: Cross-section and mid-bench plan view of the 4 width-enforced pushbacks.
    phase_3d = pushbacks.phase_of_block.reshape(nz, ny, nx)
    x_edges = 1000.0 + np.arange(nx + 1) * 10.0
    y_edges = 2000.0 + np.arange(ny + 1) * 10.0
    z_edges = 100.0 + np.arange(nz + 1) * 10.0
    cmap = mcolors.ListedColormap([LIGHT, ACCENT, TEAL, AMBER, HIGHLIGHT])
    bounds = [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    im1 = ax1.pcolormesh(x_edges, z_edges, phase_3d[:, ny // 2, :], cmap=cmap, norm=norm)
    ax1.set_title("Pushback phases in E-W section (y = 2205 m)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")

    iz_plan = 8
    im2 = ax2.pcolormesh(x_edges, y_edges, phase_3d[iz_plan, :, :], cmap=cmap, norm=norm)
    ax2.set_aspect("equal")
    ax2.set_title(f"Pushback phases in plan (bench z = {100 + iz_plan * 10} m)")
    ax2.set_xlabel("Easting (m)")
    ax2.set_ylabel("Northing (m)")

    cbar = fig.colorbar(im2, ax=[ax1, ax2], ticks=[-1, 0, 1, 2, 3], shrink=0.88)
    cbar.ax.set_yticklabels(["Outside", "Phase 0", "Phase 1", "Phase 2", "Phase 3"])
    save(fig, "pushbacks_section_and_plan")

    # Figure 2: Ore/waste tonnes and strip ratio per phase, plus value and Cu grade.
    phases = np.arange(pushbacks.num_phases)
    ore_mt = by_phase["ore_tonnes"] / 1e6
    waste_mt = (by_phase["rock_tonnes"] - by_phase["ore_tonnes"]) / 1e6
    sr = by_phase["strip_ratio"]
    val_m = by_phase["value"] / 1e6
    cu_pct = by_phase["grade_cu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7))
    ax1.bar(phases, ore_mt, width=0.58, color=ACCENT, label="Ore (Mt)")
    ax1.bar(
        phases, waste_mt, width=0.58, bottom=ore_mt, color=LIGHT, edgecolor=GRAY, lw=0.7, label="Waste (Mt)"
    )
    ax1.set_xticks(phases)
    ax1.set_xticklabels([f"Phase {p}" for p in phases])
    ax1.set_title("Phase rock tonnage and strip ratio")
    ax1.set_ylabel("Tonnage (Mt)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color(HIGHLIGHT)
    ax1_r.plot(phases, sr, color=HIGHLIGHT, marker="o", lw=2.0, label="Strip ratio")
    ax1_r.set_ylabel("Strip ratio (waste / ore)", color=HIGHLIGHT)
    ax1_r.tick_params(axis="y", colors=HIGHLIGHT)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    ax2.bar(phases, val_m, width=0.58, color=TEAL, alpha=0.85, label="Phase value (M$)")
    ax2.set_xticks(phases)
    ax2.set_xticklabels([f"Phase {p}" for p in phases])
    ax2.set_title("Phase undiscounted value and ore Cu grade")
    ax2.set_ylabel("Value (M$)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(INK)
    ax2_r.plot(phases, cu_pct, color=INK, marker="s", lw=2.0, ls="--", label="Ore grade (% Cu)")
    ax2_r.set_ylabel("Ore grade (% Cu)", color=INK)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "pushback_reserves_by_phase")
except ImportError:
    pass
