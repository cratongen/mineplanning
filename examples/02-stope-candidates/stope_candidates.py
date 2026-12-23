"""Generate underground stope candidates with dilution skins and section DP.

A planar framework with strike 0 runs u along grid +y and w along grid +x, from footwall to
hangingwall. A gold vein 5 m wide (horizontal) dips 76 degrees through a low-grade halo. The
lattice leans toward the footwall as it climbs, so the model extends past it on both sides.
"""

import mineplanning as mp
import numpy as np

dip_deg = 76.0
origin = np.array([-20.0, 0.0, -5.0])
size = np.array([1.0, 2.0, 5.0])
count = np.array([52, 20, 14])
nx, ny, nz = count
iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip_deg))  # lattice coordinate across the vein
density = np.full(cx.size, 2.85)
au_gpt = np.where(np.abs(w - 12.0) <= 2.5, 6.5, 0.4)


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input."""

    def __minetypes__(self) -> dict:
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": origin,
            "size": size,
            "count": count,
            "columns": {"density": density, "au": au_gpt},
            "units": {"density": "t/m3", "au": "g/t"},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }


model = Blocks()

fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=0.0,
    dip_deg=dip_deg,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=20,
    v_count=4,
    w_count=30,
)
rules = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),
    cutoff_grade=2.5,
    grade_attr="au",
    wall_step_cells=1,
    objective="total_subject_to_cutoff",
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
        mp.Destination(
            "mill",
            kind="process",
            grade_attr="au",
            price=65.0,
            recovery=0.92,
            grade_scale=1.0,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)

pool = mp.generate_stope_candidates(fw, rules, econ, model)
table = pool.to_table(include_rejected=False)
rejections = pool.rejection_summary()
print(pool)
print(f"viable stopes in table: {len(table)}, rejection rows: {len(rejections)}")

best = max(pool.viable_candidates, key=lambda c: c.value)
print(
    f"best candidate id={best.id} on level {best.level}: "
    f"diluted_tonnes={best.diluted_tonnes:,.1f} t, "
    f"diluted_grade={best.diluted_grade:.2f} g/t, "
    f"value={best.value:,.0f}"
)

# Mass, metal and true-width checks on every candidate.
for c in pool.candidates:
    assert np.isclose(c.designed_tonnes + c.skin_tonnes, c.diluted_tonnes, rtol=1e-12)
    assert np.isclose(c.designed_metal + c.skin_metal, c.diluted_metal, rtol=1e-12)
    assert np.isclose(c.diluted_grade, c.diluted_metal / c.diluted_tonnes, rtol=1e-12)
    assert np.all((c.true_widths >= 3.0 - 1e-9) & (c.true_widths <= 10.0 + 1e-9))

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, SERIES, save

    # Figure 1: Cross-section through the dipping gold vein with framework levels and best stope.
    iy_mid = (best.u_start_idx + best.u_end_idx) // 2
    au_sec = au_gpt.reshape(nz, ny, nx)[:, iy_mid, :]
    x_edges = origin[0] + np.arange(nx + 1) * size[0]
    z_edges = origin[2] + np.arange(nz + 1) * size[2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    im = ax1.pcolormesh(x_edges, z_edges, au_sec, cmap="cividis", vmin=0.0, vmax=7.0)
    for lv in range(5):
        ax1.axhline(lv * 15.0, color=GRAY, lw=0.8, ls=":")
    # Draw the best stope's designed walls and dilution skins on its level.
    z0 = best.level * 15.0
    z1 = z0 + 15.0
    w_fw, w_hw = float(best.walls[:, 0].mean()), float(best.walls[:, 1].mean())
    cot = 1.0 / np.tan(np.radians(dip_deg))
    core_poly = np.array(
        [
            [w_fw - z0 * cot, z0],
            [w_hw - z0 * cot, z0],
            [w_hw - z1 * cot, z1],
            [w_fw - z1 * cot, z1],
            [w_fw - z0 * cot, z0],
        ]
    )
    skin_poly = np.array(
        [
            [w_fw - 0.5 - (z0 - 0.3) * cot, z0 - 0.3],
            [w_hw + 0.5 - (z0 - 0.3) * cot, z0 - 0.3],
            [w_hw + 0.5 - (z1 + 0.3) * cot, z1 + 0.3],
            [w_fw - 0.5 - (z1 + 0.3) * cot, z1 + 0.3],
            [w_fw - 0.5 - (z0 - 0.3) * cot, z0 - 0.3],
        ]
    )
    ax1.plot(core_poly[:, 0], core_poly[:, 1], color=HIGHLIGHT, lw=2.2, label="Designed core")
    ax1.plot(skin_poly[:, 0], skin_poly[:, 1], color=INK, lw=1.4, ls="--", label="Dilution skin")
    ax1.set_title("Dipping vein cross-section and best stope")
    ax1.set_xlabel("X across vein (m)")
    ax1.set_ylabel("Elevation Z (m)")
    ax1.legend(
        loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Au (g/t)")

    # Figure 1 right: Viable candidates grade vs diluted tonnes colored by level.
    viable = pool.viable_candidates
    for lv in sorted({c.level for c in viable}):
        sub = [c for c in viable if c.level == lv]
        ax2.scatter(
            [c.diluted_tonnes for c in sub],
            [c.diluted_grade for c in sub],
            s=28,
            alpha=0.85,
            color=SERIES[lv % len(SERIES)],
            label=f"Level {lv} (z={lv * 15} m)",
        )
    ax2.scatter(
        [best.diluted_tonnes],
        [best.diluted_grade],
        s=90,
        facecolors="none",
        edgecolors=INK,
        linewidths=1.8,
        zorder=5,
        label="Best candidate",
    )
    ax2.axhline(2.5, color=GRAY, lw=1.0, ls="--", label="Cut-off (2.5 g/t)")
    ax2.set_title("Viable stope candidates: diluted grade vs tonnage")
    ax2.set_xlabel("Diluted tonnes (t)")
    ax2.set_ylabel("Diluted grade (g/t Au)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "stope_candidates_overview")

    # Figure 2: Dilution breakdown and value distribution across levels.
    levels = sorted({c.level for c in viable})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    vals_by_lv = [[c.value / 1e3 for c in viable if c.level == lv] for lv in levels]
    bp = ax1.boxplot(vals_by_lv, tick_labels=[f"L{lv}" for lv in levels], patch_artist=True)
    for patch, lv in zip(bp["boxes"], levels):
        patch.set_facecolor(SERIES[lv % len(SERIES)])
        patch.set_alpha(0.35)
    for median in bp["medians"]:
        median.set_color(INK)
        median.set_linewidth(1.8)
    ax1.set_title("Viable candidate net value by level")
    ax1.set_xlabel("Mining level")
    ax1.set_ylabel("Candidate net value (k$)")

    dil_pct = [100.0 * c.skin_tonnes / c.diluted_tonnes for c in viable]
    vals = [c.value / 1e3 for c in viable]
    ax2.scatter(dil_pct, vals, s=24, alpha=0.8, color=ACCENT)
    ax2.set_title("Candidate value vs planned dilution share")
    ax2.set_xlabel("Skin dilution (% of diluted tonnes)")
    ax2.set_ylabel("Candidate net value (k$)")
    fig.tight_layout()
    save(fig, "stope_candidate_distributions")
except ImportError:
    pass
