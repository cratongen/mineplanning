"""Generate underground stope candidates with dilution skins and section DP.

Uses the steeply dipping Archean orogenic gold vein from
``mp.datasets.orogenic_au_vein(n_levels=6)``. A 74-degree dipping quartz-sulphide shear
runs 180 m along strike across six 20 m sublevels (-320 to -200 m RL) with three plunging
high-grade ore shoots and pinch-and-swell true widths. Section dynamic programming
generates all viable stope candidates with 0.5 m hangingwall/footwall and 0.3 m
crown/sill dilution skins and verifies exact mass, metal, and true-width invariants.
"""

import mineplanning as mp
import numpy as np

bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
model = bundle["model"]
fw = bundle["framework"]
rules = bundle["rules"]
econ = bundle["econ"]
meta = bundle["meta"]
dip_deg = meta["dip_deg"]
z_base = meta["z_base"]
lvl_h = meta["level_interval_m"]

pool = mp.generate_stope_candidates(fw, rules, econ, model)
table = pool.to_table(include_rejected=False)
rejections = pool.rejection_summary()
print(pool)
print(f"viable stopes in table: {len(table)}, rejection categories: {len(rejections)}")

best = max(pool.viable_candidates, key=lambda c: c.value)
print(
    f"best candidate id={best.id} on level {best.level} ({z_base + best.level * lvl_h:.0f} RL): "
    f"diluted_tonnes={best.diluted_tonnes:,.1f} t, "
    f"diluted_grade={best.diluted_grade:.2f} g/t, "
    f"value=${best.value / 1e6:,.2f}M"
)

# Mass, metal and true-width checks on every candidate.
for c in pool.candidates:
    assert np.isclose(c.designed_tonnes + c.skin_tonnes, c.diluted_tonnes, rtol=1e-12)
    assert np.isclose(c.designed_metal + c.skin_metal, c.diluted_metal, rtol=1e-12)
    assert np.isclose(c.diluted_grade, c.diluted_metal / c.diluted_tonnes, rtol=1e-12)
    assert np.all((c.true_widths >= 3.0 - 1e-9) & (c.true_widths <= 12.0 + 1e-9))

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, SERIES, save

    origin = model["origin"]
    size = model["size"]
    nx, ny, nz = model["count"]
    au_gpt = model["columns"]["au"]

    # Figure 1: Cross-section through the best stope's plunging shoot + candidate grade vs tonnes.
    y_mid = 0.5 * (best.u_start_idx + best.u_end_idx) * 5.0
    iy_mid = int(np.clip(round((y_mid - origin[1]) / size[1]), 0, ny - 1))
    au_sec = au_gpt.reshape(nz, ny, nx)[:, iy_mid, :]
    x_edges = origin[0] + np.arange(nx + 1) * size[0]
    z_edges = origin[2] + np.arange(nz + 1) * size[2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    im = ax1.pcolormesh(x_edges, z_edges, au_sec, cmap="cividis", vmin=0.0, vmax=10.0)
    for lv in range(meta["n_levels"] + 1):
        ax1.axhline(z_base + lv * lvl_h, color=GRAY, lw=0.75, ls=":")
    z0_s = z_base + best.level * lvl_h
    z1_s = z0_s + lvl_h
    w_fw, w_hw = float(best.walls[:, 0].mean()), float(best.walls[:, 1].mean())
    cot = 1.0 / np.tan(np.radians(dip_deg))
    dz0, dz1 = z0_s - z_base, z1_s - z_base
    core_poly = np.array(
        [
            [w_fw - dz0 * cot, z0_s],
            [w_hw - dz0 * cot, z0_s],
            [w_hw - dz1 * cot, z1_s],
            [w_fw - dz1 * cot, z1_s],
            [w_fw - dz0 * cot, z0_s],
        ]
    )
    skin_poly = np.array(
        [
            [w_fw - 0.5 - (dz0 - 0.3) * cot, z0_s - 0.3],
            [w_hw + 0.5 - (dz0 - 0.3) * cot, z0_s - 0.3],
            [w_hw + 0.5 - (dz1 + 0.3) * cot, z1_s + 0.3],
            [w_fw - 0.5 - (dz1 + 0.3) * cot, z1_s + 0.3],
            [w_fw - 0.5 - (dz0 - 0.3) * cot, z0_s - 0.3],
        ]
    )
    ax1.plot(core_poly[:, 0], core_poly[:, 1], color=HIGHLIGHT, lw=2.2, label="Designed core")
    ax1.plot(skin_poly[:, 0], skin_poly[:, 1], color=INK, lw=1.4, ls="--", label="Dilution skin")
    ax1.set_title(f"Dipping gold shear cross-section (y = {y_mid:.0f} m)")
    ax1.set_xlabel("X across shear (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Au (g/t)")

    viable = pool.viable_candidates
    for lv in sorted({c.level for c in viable}):
        sub = [c for c in viable if c.level == lv]
        ax2.scatter(
            [c.diluted_tonnes / 1e3 for c in sub],
            [c.diluted_grade for c in sub],
            s=22,
            alpha=0.75,
            color=SERIES[lv % len(SERIES)],
            label=f"L{lv} ({int(z_base + lv * lvl_h)} RL)",
        )
    ax2.scatter(
        [best.diluted_tonnes / 1e3],
        [best.diluted_grade],
        s=95,
        facecolors="none",
        edgecolors=INK,
        linewidths=1.8,
        zorder=5,
        label="Best candidate",
    )
    ax2.axhline(
        rules.cutoff_grade, color=GRAY, lw=1.0, ls="--", label=f"Cut-off ({rules.cutoff_grade:.1f} g/t)"
    )
    ax2.set_title("Viable stope candidates: diluted grade vs tonnage")
    ax2.set_xlabel("Diluted tonnes (kt)")
    ax2.set_ylabel("Diluted grade (g/t Au)")
    ax2.legend(loc="lower right", fontsize=7.2, ncol=2)
    fig.tight_layout()
    save(fig, "stope_candidates_overview")

    # Figure 2: Net value distribution by sublevel and planned dilution share.
    levels = sorted({c.level for c in viable})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6))
    vals_by_lv = [[c.value / 1e6 for c in viable if c.level == lv] for lv in levels]
    bp = ax1.boxplot(vals_by_lv, tick_labels=[f"L{lv}" for lv in levels], patch_artist=True)
    for patch, lv in zip(bp["boxes"], levels):
        patch.set_facecolor(SERIES[lv % len(SERIES)])
        patch.set_alpha(0.35)
    for median in bp["medians"]:
        median.set_color(INK)
        median.set_linewidth(1.8)
    ax1.set_title("Viable candidate net value by sublevel")
    ax1.set_xlabel("Mining sublevel")
    ax1.set_ylabel("Candidate net value (M$)")

    dil_pct = [100.0 * c.skin_tonnes / c.diluted_tonnes for c in viable]
    vals = [c.value / 1e6 for c in viable]
    ax2.scatter(dil_pct, vals, s=20, alpha=0.72, color=ACCENT)
    ax2.set_title("Candidate net value vs planned skin dilution")
    ax2.set_xlabel("Skin dilution (% of diluted tonnes)")
    ax2.set_ylabel("Candidate net value (M$)")
    fig.tight_layout()
    save(fig, "stope_candidate_distributions")
except ImportError:
    pass
