"""Solve ultimate pits, warm-started nested shells, risk shells, and width-enforced pushbacks.

This recipe uses the Cordillera Cu-Au porphyry (``mp.datasets.porphyry_cu_au(scale="compact",
n_realisations=16)``) routed across waste, heap leach, and flotation mill destinations.
Warm-started pseudoflow evaluates 15 revenue factors from 0.35 to 1.25 and checks exact
mass and metal balances across shell slices. A reduced graph built from positive blocks
returns identical shells on fewer arcs. The second half computes the expected-value pit,
slope-closed probability shells across 16 3D grade realisations, and width-enforced
pushbacks with reserve tables.
"""

import mineplanning as mp
import numpy as np

n_real = 16
bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact", n_realisations=n_real)
model = bundle["model"]
slopes = bundle["slopes"]
econ = bundle["econ"]
sims = bundle["realisations"]["cu"]
nx, ny, nz = model["count"]
dx, dy, dz = model["size"]
_, _, z0 = model["origin"]
n = nx * ny * nz

graph = mp.build_slope_precedence(model, slopes, max_bench_span=5)

upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
print(
    f"ultimate pit (RF=1.00): {upit.mask.sum()} blocks, "
    f"ore={upit.ore_tonnes / 1e6:.2f} Mt, waste={upit.waste_tonnes / 1e6:.2f} Mt, "
    f"SR={upit.strip_ratio:.2f}, value=${upit.total_value / 1e6:,.2f}M"
)

rfs = np.linspace(0.35, 1.25, 15)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
table = shells.to_table()
for k in (2, 7, 14):
    s = shells.shells[k]
    print(
        f"shell {k:2d} (RF={s.revenue_factor:.2f}): {int(table['blocks'][k]):5d} blocks, "
        f"tonnes={s.total_tonnes / 1e6:6.2f} Mt, value=${s.total_value / 1e6:7.2f}M, "
        f"mergers={s.record.mergers}"
    )

# Mass, metal, closure, and nesting assertions across all shells.
assert graph.is_closed(upit.mask)
for k, s in enumerate(shells.shells):
    val = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[k]))
    assert graph.is_closed(s.mask)
    assert np.isclose(s.total_tonnes, val.tonnes[s.mask].sum(), rtol=1e-12)
    assert np.isclose(s.ore_tonnes + s.waste_tonnes, s.total_tonnes, rtol=1e-12)
    assert np.isclose(s.total_value, val.value[s.mask].sum(), rtol=1e-11)
    if k + 1 < len(rfs):
        assert np.all(s.mask <= shells.shells[k + 1].mask)

# Positive-seed graph returns identical shells on fewer arcs.
top_value = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[-1])).value
small = mp.build_slope_precedence(model, slopes, max_bench_span=5, seeds=top_value > 0)
small_shells = mp.solve_nested_shells(model, small, econ, revenue_factors=rfs)
print(
    f"positive-seed graph ({(top_value > 0).sum()} blocks): {small.n_arcs} of {graph.n_arcs} arcs, same shells"
)
assert np.array_equal(small_shells.shell_of_block, shells.shell_of_block)

largest = shells.shells[-1]
val_top = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[-1]))
slice_tonnes = sum(val_top.tonnes[shells.shell_of_block == k].sum() for k in range(len(rfs)))
slice_ore = sum(val_top.ore_tonnes[shells.shell_of_block == k].sum() for k in range(len(rfs)))
slice_metal = sum(val_top.contained_metal[shells.shell_of_block == k].sum() for k in range(len(rfs)))
assert np.isclose(slice_tonnes, largest.total_tonnes, rtol=1e-12)
assert np.isclose(slice_ore, largest.ore_tonnes, rtol=1e-12)
assert np.isclose(slice_metal, val_top.contained_metal[largest.mask].sum(), rtol=1e-12)

# Width-enforced pushbacks cut from nested shells up to RF = 1.00.
pb_shells = mp.solve_nested_shells(
    model, graph, econ, revenue_factors=np.linspace(0.25, 1.0, 16), warm_start=True
)
pb_rules = mp.PushbackRules(
    num_phases=3,
    min_mining_width_m=30.0,
    min_pushback_width_m=22.0,
    tonnage_bounds_ratio=(0.35, 2.2),
)
pushbacks = mp.select_pushbacks(model, graph, econ, pb_rules, shells=pb_shells)
print(pushbacks)
by_phase = pushbacks.by_phase
for p in range(pushbacks.num_phases):
    print(
        f"phase {p}: rock={by_phase['rock_tonnes'][p] / 1e6:6.2f} Mt, "
        f"ore={by_phase['ore_tonnes'][p] / 1e6:6.2f} Mt, "
        f"SR={by_phase['strip_ratio'][p]:5.2f}, cu={by_phase['grade_cu'][p]:.3f} %, "
        f"value=${by_phase['value'][p] / 1e6:7.2f}M"
    )
print(f"width loss: {pushbacks.width_loss_tonnes / 1e6:.2f} Mt, ${pushbacks.width_loss_value / 1e6:.2f}M")

val_base = mp.evaluate_economics(model, econ, revenue_factor=1.0)
mined = pushbacks.phase_of_block >= 0
prev = np.zeros(n, dtype=bool)
for p in range(pushbacks.num_phases):
    cum = pushbacks.phase_mask(p, cumulative=True)
    assert graph.is_closed(cum) and np.all(prev <= cum) and cum.sum() > prev.sum()
    prev = cum
for tbl in (pushbacks.by_phase, pushbacks.by_bench, pushbacks.by_panel):
    assert np.isclose(tbl["rock_tonnes"].sum(), val_base.tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(tbl["ore_tonnes"].sum(), val_base.ore_tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(tbl["contained_metal"].sum(), val_base.contained_metal[mined].sum(), rtol=1e-9)
envelope = val_base.tonnes[pb_shells.shell_of_block >= 0].sum()
assert np.isclose(pushbacks.by_phase["rock_tonnes"].sum() + pushbacks.width_loss_tonnes, envelope, rtol=1e-9)
res_by_phase, _, _ = mp.evaluate_pit_reserves(model, econ, pushbacks.phase_of_block)
assert np.isclose(res_by_phase["rock_tonnes"].sum(), val_base.tonnes[mined].sum(), rtol=1e-9)

# Expected-value pit, realisation pits, and slope-closed probability shells.
ev = mp.evaluate_economics(model, econ, grades={"cu": sims})
etype = mp.evaluate_economics(model, econ, grades={"cu": sims.mean(axis=1)})
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
sizes = [int(p.mask.sum()) for p in risk.pits]
print(f"realisation pits ({n_real}): {min(sizes)} to {max(sizes)} blocks")

qs = [0.2, 0.5, 0.8]
p_shells = risk.probability_shells(qs)
summary, _ = mp.shell_risk_profile(model, econ, np.vstack([p_shells, ev_pit.mask]), grades={"cu": sims})
for k, name in enumerate([f"P{int(q * 100)}" for q in qs] + ["EV pit"]):
    print(
        f"{name:6s}: {int(summary['blocks'][k]):5d} blocks, mean=${summary['value_mean'][k] / 1e6:,.2f}M, "
        f"P10=${summary['value_p10'][k] / 1e6:,.2f}M, P90=${summary['value_p90'][k] / 1e6:,.2f}M"
    )

assert np.all(ev.value >= etype.value - 1e-9)
assert np.isclose(ev_pit.total_value, ev.value[ev_pit.mask].sum(), rtol=1e-12)
masks = np.array([p.mask for p in risk.pits])
assert np.allclose(risk.mining_probability, masks.mean(axis=0), rtol=0, atol=1e-12)
for j, shell in enumerate(p_shells):
    assert graph.is_closed(shell)
    assert ev.value[shell].sum() <= ev_pit.total_value + 1e-6
    if j:
        assert not (shell & ~p_shells[j - 1]).any()
assert np.isclose(summary["value_mean"][-1], ev_pit.total_value, rtol=1e-11)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, LIGHT, TEAL, save

    iy_mid = ny // 2
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    cu_sec = np.where(
        w_3d[:, iy_mid, :] == 0, np.nan, model["columns"]["cu"].reshape(nz, ny, nx)[:, iy_mid, :]
    )
    x_edges = np.arange(nx + 1) * dx
    y_edges = np.arange(ny + 1) * dy
    z_edges = z0 + np.arange(nz + 1) * dz
    xc = (np.arange(nx) + 0.5) * dx
    zc = z0 + (np.arange(nz) + 0.5) * dz

    # Figure 1: Nested pit shells in E-W section and pit-by-pit tonnage/value curve.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    cmap_cu = plt.get_cmap("cividis").copy()
    cmap_cu.set_bad("#F7F7F7")
    im = ax1.pcolormesh(x_edges, z_edges, cu_sec, cmap=cmap_cu, vmin=0.0, vmax=1.2)
    for k, col, lw, ls in ((2, "white", 1.8, "--"), (5, TEAL, 1.7, "-."), (10, HIGHLIGHT, 2.2, "-")):
        mask_k = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
        if mask_k.any():
            ax1.contour(xc, zc, mask_k, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.set_title("Nested pit shells on Cordillera E-W section")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Cu (%)")

    ore_mt = np.array([s.ore_tonnes for s in shells.shells]) / 1e6
    waste_mt = np.array([s.waste_tonnes for s in shells.shells]) / 1e6
    val_m = np.array([val_base.value[s.mask].sum() for s in shells.shells]) / 1e6
    ax2.bar(rfs, ore_mt, width=0.045, color=ACCENT, label="Ore (Mt)")
    ax2.bar(
        rfs, waste_mt, width=0.045, bottom=ore_mt, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Waste (Mt)"
    )
    ax2.set_title("Pit-by-pit tonnage and base-case (RF=1.0) value")
    ax2.set_xlabel("Revenue factor")
    ax2.set_ylabel("Cumulative rock (Mt)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(HIGHLIGHT)
    ax2_r.plot(rfs, val_m, color=HIGHLIGHT, marker="o", ms=4, lw=2.0, label="Value at RF=1.0 (M$)")
    ax2_r.set_ylabel("Value at base prices (M$)", color=HIGHLIGHT)
    ax2_r.tick_params(axis="y", colors=HIGHLIGHT)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "nested_shells_and_pit_by_pit")

    # Figure 2: Pushback phases in plan and probability-shell realised value spread.
    phase_3d = pushbacks.phase_of_block.reshape(nz, ny, nx).astype(float)
    phase_plot = np.where(w_3d == 0, np.nan, phase_3d)
    iz_plan = nz - 5
    z_plan = z0 + iz_plan * dz
    cmap_pb = mcolors.ListedColormap([LIGHT, ACCENT, TEAL, HIGHLIGHT]).copy()
    cmap_pb.set_bad("#F7F7F7")
    norm_pb = mcolors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap_pb.N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    im1 = ax1.pcolormesh(x_edges, y_edges, phase_plot[iz_plan, :, :], cmap=cmap_pb, norm=norm_pb)
    ax1.set_aspect("equal")
    ax1.set_title(f"Pushback phases in plan ({z_plan:.0f} m RL bench)")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Local Northing (m)")
    cbar = fig.colorbar(im1, ax=ax1, ticks=[-1, 0, 1, 2], shrink=0.88)
    cbar.ax.set_yticklabels(["Outside", "Phase 0", "Phase 1", "Phase 2"])

    names = [f"P{int(q * 100)}" for q in qs] + ["EV pit"]
    xpos = np.arange(len(names))
    ax2.vlines(
        xpos,
        summary["value_p10"] / 1e6,
        summary["value_p90"] / 1e6,
        color=ACCENT,
        lw=4.5,
        alpha=0.45,
        label="P10 to P90 range",
    )
    ax2.scatter(xpos, summary["value_mean"] / 1e6, color=HIGHLIGHT, s=55, zorder=4, label="Expected value")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(names)
    ax2.set_title("Shell realised value spread across 16 realisations")
    ax2.set_xlabel("Candidate shell")
    ax2.set_ylabel("Realised pit value (M$)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "pushbacks_and_risk_shells")
except ImportError:
    pass
