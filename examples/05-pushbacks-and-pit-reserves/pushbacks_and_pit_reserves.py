"""Cut nested shells into width-enforced pushbacks and tabulate pit reserves.

Uses the Cordillera Cu-Au porphyry (``mp.datasets.porphyry_cu_au(scale="standard")``,
56 x 56 x 18 blocks of 15 m beneath 3D terrain). Warm-started nested shells across 16
revenue factors provide the ordering field, three width-enforced positive-value pushbacks
are cut with ``select_pushbacks``, and reserve tables by phase, bench, and panel are
reconciled exactly against the block model.
"""

import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="standard")
model = bundle["model"]
slopes = bundle["slopes"]
econ = bundle["econ"]
nx, ny, nz = model["count"]
dx, dy, dz = model["size"]
_, _, z0 = model["origin"]
n = nx * ny * nz

graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
shells = mp.solve_nested_shells(
    model, graph, econ, revenue_factors=np.linspace(0.25, 1.0, 16), warm_start=True
)

rules = mp.PushbackRules(
    num_phases=3,
    min_mining_width_m=30.0,
    min_pushback_width_m=22.0,
    tonnage_bounds_ratio=(0.35, 2.2),
)
pushbacks = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
print(pushbacks)
print("raw thresholds (revenue factor):", np.round(pushbacks.thresholds, 3))
by_phase = pushbacks.by_phase
for p in range(pushbacks.num_phases):
    print(
        f"phase {p}: rock={by_phase['rock_tonnes'][p] / 1e6:6.2f} Mt, "
        f"ore={by_phase['ore_tonnes'][p] / 1e6:6.2f} Mt, "
        f"SR={by_phase['strip_ratio'][p]:5.2f}, cu={by_phase['grade_cu'][p]:.3f} %, "
        f"value=${by_phase['value'][p] / 1e6:7.2f}M"
    )
print(f"width loss: {pushbacks.width_loss_tonnes / 1e6:.2f} Mt, ${pushbacks.width_loss_value / 1e6:.2f}M")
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

# Also verify evaluate_pit_reserves directly on the phase assignment.
res_by_phase, _, _ = mp.evaluate_pit_reserves(model, econ, pushbacks.phase_of_block)
assert np.isclose(res_by_phase["rock_tonnes"].sum(), val.tonnes[mined].sum(), rtol=1e-9)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, LIGHT, TEAL, save

    phase_3d = pushbacks.phase_of_block.reshape(nz, ny, nx).astype(float)
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    phase_plot = np.where(w_3d == 0, np.nan, phase_3d)
    x_edges = np.arange(nx + 1) * dx
    y_edges = np.arange(ny + 1) * dy
    z_edges = z0 + np.arange(nz + 1) * dz
    cmap = mcolors.ListedColormap([LIGHT, ACCENT, TEAL, HIGHLIGHT]).copy()
    cmap.set_bad("#F7F7F7")
    norm = mcolors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    im1 = ax1.pcolormesh(x_edges, z_edges, phase_plot[:, ny // 2, :], cmap=cmap, norm=norm)
    ax1.set_title("Pushback phases in E-W section beneath terrain")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Elevation (m RL)")

    iz_plan = nz - 6
    z_plan = z0 + iz_plan * dz
    im2 = ax2.pcolormesh(x_edges, y_edges, phase_plot[iz_plan, :, :], cmap=cmap, norm=norm)
    ax2.set_aspect("equal")
    ax2.set_title(f"Pushback phases in plan ({z_plan:.0f} m RL bench)")
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Local Northing (m)")

    cbar = fig.colorbar(im2, ax=[ax1, ax2], ticks=[-1, 0, 1, 2], shrink=0.88)
    cbar.ax.set_yticklabels(["Outside", "Phase 0", "Phase 1", "Phase 2"])
    save(fig, "pushbacks_section_and_plan")

    phases = np.arange(pushbacks.num_phases)
    ore_mt = by_phase["ore_tonnes"] / 1e6
    waste_mt = (by_phase["rock_tonnes"] - by_phase["ore_tonnes"]) / 1e6
    sr = by_phase["strip_ratio"]
    val_m = by_phase["value"] / 1e6
    cu_pct = by_phase["grade_cu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7))
    ax1.bar(phases, ore_mt, width=0.55, color=ACCENT, label="Ore (Mt)")
    ax1.bar(
        phases, waste_mt, width=0.55, bottom=ore_mt, color=LIGHT, edgecolor=GRAY, lw=0.7, label="Waste (Mt)"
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
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    ax2.bar(phases, val_m, width=0.55, color=TEAL, alpha=0.85, label="Phase value (M$)")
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
