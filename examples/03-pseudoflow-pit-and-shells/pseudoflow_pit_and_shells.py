"""Solve the ultimate pit and warm-started nested shells on a synthetic copper deposit.

The deposit is a 24 x 24 x 10 grid of 10 m blocks routed across waste, leach,
and mill destinations. Warm-started pseudoflow evaluates 13 revenue factors
from 0.40 to 1.30 and checks the mass and metal balance across the shell slices.
A second graph, built only for the blocks with a positive value, gives the same shells.
The last part values every block over 16 grade realisations, each sent to its best
destination realisation by realisation, and solves the expected-value pit and shells. It then
solves one pit per realisation, draws probability shells from the mining probability of each
block, and reports how the value of those shells and of the expected-value pit spreads over the
realisations.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 24, 24, 10
n = nx * ny * nz
rng = np.random.default_rng(202603)
iz = np.arange(n) // (nx * ny)
ix = np.tile(np.arange(nx), ny * nz)
iy = (np.arange(n) // nx) % ny

dist2 = ((ix - nx / 2.0) / 7.0) ** 2 + ((iy - ny / 2.0) / 7.0) ** 2
core = np.exp(-0.5 * dist2) * (1.0 + 0.12 * (nz - 1 - iz))
columns = {
    "density": np.full(n, 2.75),
    "cu": rng.lognormal(mean=-0.9, sigma=0.45, size=n) * core,
    "domain": np.ones(n, dtype=np.int32),
}
model = {
    "origin": (1000.0, 2000.0, 100.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": columns,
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
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.50),
        mp.Destination(
            "leach",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.55,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=4.00,
        ),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=14.00,
        ),
    ]
)

upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
print(
    f"ultimate pit (RF=1.00): {upit.mask.sum()} blocks, "
    f"ore={upit.ore_tonnes:,.0f} t, waste={upit.waste_tonnes:,.0f} t, "
    f"SR={upit.strip_ratio:.2f}, value=${upit.total_value:,.0f}"
)

rfs = np.linspace(0.40, 1.30, 13)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
table = shells.to_table()
for k in (0, 6, 12):
    s = shells.shells[k]
    print(
        f"shell {k:2d} (RF={s.revenue_factor:.2f}): {int(table['blocks'][k]):4d} blocks, "
        f"tonnes={s.total_tonnes:10,.0f} t, value=${s.total_value:11,.0f}, "
        f"mergers={s.record.mergers}"
    )

# Mass and metal balance assertions across all shells and incremental shell slices.
assert graph.is_closed(upit.mask)
for k, s in enumerate(shells.shells):
    val = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[k]))
    assert graph.is_closed(s.mask)
    assert np.isclose(s.total_tonnes, val.tonnes[s.mask].sum(), rtol=1e-12)
    assert np.isclose(s.ore_tonnes + s.waste_tonnes, s.total_tonnes, rtol=1e-12)
    assert np.isclose(s.total_value, val.value[s.mask].sum(), rtol=1e-11)
    if k + 1 < len(rfs):
        assert np.all(s.mask <= shells.shells[k + 1].mask)

# Blocks that are worthless at the largest factor only enter a pit as overburden, so a graph of
# the positive blocks and their cones gives the same shells.
top_value = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[-1])).value
small = mp.build_slope_precedence(model, slopes, max_bench_span=4, seeds=top_value > 0)
small_shells = mp.solve_nested_shells(model, small, econ, revenue_factors=rfs)
print(
    f"graph of the {(top_value > 0).sum()} positive blocks: {small.n_arcs} of {graph.n_arcs} arcs, same shells"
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

# Expected-value pit over 16 seeded realisations, block-major (N, S). Each realisation scales
# the grade by a lognormal factor with mean 1, so the E-type grade stays close to cu.
n_real = 16
sims = columns["cu"][:, None] * rng.lognormal(mean=-0.125, sigma=0.5, size=(n, n_real))
ev = mp.evaluate_economics(model, econ, grades={"cu": sims})
etype = mp.evaluate_economics(model, econ, grades={"cu": sims.mean(axis=1)})
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
ev_shells = mp.solve_nested_shells(model, graph, econ, grades={"cu": sims}, revenue_factors=rfs)
print(
    f"EV pit over {n_real} realisations: {ev_pit.mask.sum()} blocks, value=${ev_pit.total_value:,.0f}; "
    f"block value sum EV=${ev.value.sum():,.0f} vs E-type=${etype.value.sum():,.0f}"
)

# Each block's EV weight is the mean over realisations of its best-destination value, at
# least the value at the mean grade, and the EV shells nest.
per_real = [mp.evaluate_economics(model, econ, grades={"cu": sims[:, k]}).value for k in range(n_real)]
assert np.allclose(ev.value, np.mean(per_real, axis=0), rtol=1e-12, atol=1e-9)
assert np.all(ev.value >= etype.value - 1e-9)
assert np.isclose(ev_pit.total_value, ev.value[ev_pit.mask].sum(), rtol=1e-12)
for a, b in zip(ev_shells.shells, ev_shells.shells[1:]):
    assert graph.is_closed(a.mask) and np.all(a.mask <= b.mask)

# Pit risk: one ultimate pit per realisation, the probability that each block is mined, and
# probability shells P_q (blocks mined in at least a share q of the realisations).
risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
sizes = [int(p.mask.sum()) for p in risk.pits]
print(f"realisation pits: {min(sizes)} to {max(sizes)} blocks")
qs = [0.2, 0.5, 0.8]
p_shells = risk.probability_shells(qs)
summary, per_real = mp.shell_risk_profile(
    model, econ, np.vstack([p_shells, ev_pit.mask]), grades={"cu": sims}
)
for k, name in enumerate([f"P{int(q * 100)}" for q in qs] + ["EV pit"]):
    print(
        f"{name:6s}: {int(summary['blocks'][k]):4d} blocks, value mean=${summary['value_mean'][k]:,.0f}, "
        f"P10=${summary['value_p10'][k]:,.0f}, P90=${summary['value_p90'][k]:,.0f}"
    )

# Each P_q is a closure with no repair, the shells nest, none beats the EV pit on expected value,
# and the mean over realisations of a shell's tonnes, metal and value equals its total on the
# expected block values.
masks = np.array([p.mask for p in risk.pits])
assert np.allclose(risk.mining_probability, masks.mean(axis=0), rtol=0, atol=1e-12)
for j, shell in enumerate(p_shells):
    assert graph.is_closed(shell)
    assert ev.value[shell].sum() <= ev_pit.total_value + 1e-6
    if j:
        assert not (shell & ~p_shells[j - 1]).any()
sets = np.vstack([p_shells, ev_pit.mask])
for col, field in [("total_tonnes", ev.tonnes), ("contained_metal", ev.contained_metal), ("value", ev.value)]:
    assert np.allclose(summary[f"{col}_mean"], sets.astype(float) @ field, rtol=1e-11)
assert np.isclose(summary["value_mean"][-1], ev_pit.total_value, rtol=1e-11)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, LIGHT, TEAL, save

    # Figure 1: Nested shells cross-section + pit-by-pit tonnage and value curve.
    iy_mid = ny // 2
    cu_sec = columns["cu"].reshape(nz, ny, nx)[:, iy_mid, :]
    x_edges = 1000.0 + np.arange(nx + 1) * 10.0
    z_edges = 100.0 + np.arange(nz + 1) * 10.0
    xc = 1000.0 + (np.arange(nx) + 0.5) * 10.0
    zc = 100.0 + (np.arange(nz) + 0.5) * 10.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    im = ax1.pcolormesh(x_edges, z_edges, cu_sec, cmap="cividis", vmin=0.0, vmax=1.2)
    for k, col, lw, ls in ((0, "white", 1.8, "--"), (2, TEAL, 1.6, "-."), (8, HIGHLIGHT, 2.2, "-")):
        mask_k = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
        if mask_k.any():
            ax1.contour(xc, zc, mask_k, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.set_title("Nested pit shells on section y = 2125 m")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Cu (%)")

    ore_mt = np.array([s.ore_tonnes for s in shells.shells]) / 1e6
    waste_mt = np.array([s.waste_tonnes for s in shells.shells]) / 1e6
    val_m = np.array([s.total_value for s in shells.shells]) / 1e6
    width = 0.055
    ax2.bar(rfs, ore_mt, width=width, color=ACCENT, label="Ore (Mt)")
    ax2.bar(
        rfs, waste_mt, width=width, bottom=ore_mt, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Waste (Mt)"
    )
    ax2.set_title("Pit-by-pit tonnage and undiscounted value")
    ax2.set_xlabel("Revenue factor")
    ax2.set_ylabel("Cumulative rock (Mt)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(HIGHLIGHT)
    ax2_r.plot(rfs, val_m, color=HIGHLIGHT, marker="o", ms=4, lw=2.0, label="Value (M$)")
    ax2_r.set_ylabel("Shell value at RF (M$)", color=HIGHLIGHT)
    ax2_r.tick_params(axis="y", colors=HIGHLIGHT)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "nested_shells_and_pit_by_pit")

    # Figure 2: Block mining probability cross-section and value spread across 16 realisations.
    prob_sec = risk.mining_probability.reshape(nz, ny, nx)[:, iy_mid, :]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    im = ax1.pcolormesh(x_edges, z_edges, prob_sec, cmap="cividis", vmin=0.0, vmax=1.0)
    ev_sec = ev_pit.mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
    ax1.contour(xc, zc, ev_sec, levels=[0.5], colors=[HIGHLIGHT], linewidths=2.0)
    ax1.plot([], [], color=HIGHLIGHT, lw=2.0, label="EV pit contour")
    ax1.set_title("Block mining probability across 16 realisations")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Mining probability")

    names = [f"P{int(q * 100)}" for q in qs] + ["EV pit"]
    xpos = np.arange(len(names))
    means = summary["value_mean"] / 1e6
    p10 = summary["value_p10"] / 1e6
    p90 = summary["value_p90"] / 1e6
    ax2.vlines(xpos, p10, p90, color=ACCENT, lw=4.0, alpha=0.5, label="P10 to P90 range")
    ax2.scatter(xpos, means, color=HIGHLIGHT, s=55, zorder=4, label="Expected value")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(names)
    ax2.set_title("Shell value distribution over 16 realisations")
    ax2.set_xlabel("Candidate shell")
    ax2.set_ylabel("Realised pit value (M$)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "pit_risk_shells")
except ImportError:
    pass
