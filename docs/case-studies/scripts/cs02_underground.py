"""Case study 2: Underground dipping gold vein from stopes to Dubins decline and shaft.

Runs the full underground mine design pipeline, asserts invariants, prints verified metrics,
and writes 3 figures to docs/case-studies/images/.
"""

from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples"))

import matplotlib.pyplot as plt
import mineplanning as mp
import numpy as np
from common import ACCENT, AMBER, GRAY, HIGHLIGHT, INK, TEAL, save
from matplotlib import patches

OUT = Path(__file__).resolve().parents[1] / "images"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Dipping gold vein block model
    dip_deg = 76.0
    origin = np.array([-20.0, 0.0, -5.0])
    size = np.array([1.0, 2.0, 5.0])
    count = np.array([52, 20, 14])
    nx, ny, nz = count
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx = origin[0] + (ix.ravel() + 0.5) * size[0]
    cy = origin[1] + (iy.ravel() + 0.5) * size[1]
    cz = origin[2] + (iz.ravel() + 0.5) * size[2]
    w = cx + cz / np.tan(np.radians(dip_deg))
    density = np.full(cx.size, 2.85)
    au = np.where(np.abs(w - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(cy / 7.0) ** 2, 0.4)
    domain = np.where(cz < 30.0, 1, 2).astype(np.int32)

    model = {
        "origin": origin,
        "size": size,
        "count": count,
        "columns": {"density": density, "au": au, "domain": domain},
        "units": {"density": "t/m3", "au": "g/t"},
        "length_unit": "m",
    }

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
    )
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill",
                grade_attr="au",
                price=90.0,
                recovery=0.92,
                mining_cost_per_t=45.0,
                processing_cost_per_t=25.0,
            ),
        ]
    )

    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    print(f"STEP 1: {pool}, {graph}")

    # 2. Fill-mode sensitivity to fixed stope development cost
    fill = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
    exact = mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0)
    base_costs = {0: 2.0e4, 1: 2.0e4, 2: 2.0e4, 3: 2.0e4}
    sens = []
    for dev_cost in (0.0, 5.0e4, 1.0e5, 1.5e5):
        r_d = mp.StopeRules(
            length_m=(6.0, 12.0),
            true_width_m=(3.0, 10.0),
            skins_m=(0.5, 0.5, 0.3, 0.3),
            cutoff_grade=2.5,
            grade_attr="au",
            stope_development_cost=dev_cost,
        )
        p_d = mp.generate_stope_candidates(fw, r_d, econ, model)
        g_d = mp.build_pillar_conflicts(fw, r_d, p_d, fill)
        s_d = mp.select_stopes(fw, r_d, p_d, g_d, econ, model, level_opening_costs=base_costs, mip=exact)
        mean_len = float((s_d.by_stope["u_end"] - s_d.by_stope["u_start"]).mean())
        sens.append((dev_cost, len(s_d.selected_ids), mean_len, float(s_d.report.incumbent)))
        print(
            f"STEP 2: dev_cost=${dev_cost:,.0f} -> {len(s_d.selected_ids)} stopes, mean_len={mean_len:.1f} m, net=${s_d.report.incumbent:,.0f}"
        )

    # 3. Coupled stopes + Dubins decline development optimization
    dev_rules = mp.DevelopmentRules(
        portal_pose=(-160.0, 20.0, 80.0, 90.0),
        stope_standoff_m=20.0,
        footwall_drive_offset_m=8.0,
    )
    sel, layout, passes = mp.optimize_stopes_with_development(
        fw, rules, pool, graph, dev_rules, econ, model, mip=exact
    )
    seg = layout.segments
    mesh = layout.to_tunnel_mesh()
    expect_vol = float((seg["length_m"] * seg["area_m2"]).sum())
    assert abs(mesh.volume - expect_vol) <= 1e-3 * expect_vol
    assert layout.min_stope_clearance_m >= dev_rules.stope_standoff_m - 1e-9

    # Verify precedence DAG and exact mass balance
    mp.PrecedenceGraph(layout.n_segments + len(sel.selected_ids), layout.precedence_arcs)
    preds = collections.defaultdict(set)
    for succ, pred in layout.precedence_arcs.tolist():
        preds[succ].add(pred)
    for kk, c in enumerate(sel.selected):
        seen, stack = set(), [layout.n_segments + kk]
        while stack:
            for q in preds[stack.pop()] - seen:
                seen.add(q)
                stack.append(q)
        kinds = {(int(seg["kind"][i]), int(seg["level"][i])) for i in seen}
        assert {(0, c.level), (1, c.level), (2, c.level)} <= kinds

    cell = float(np.prod(size))
    phi = np.zeros(cx.size)
    for c in sel.selected:
        nodes, _, dil = mp.stope_block_fractions(fw, rules, c)
        phi[nodes] += dil
    tonnes = float((phi * cell * density).sum())
    metal = float((phi * cell * density * au).sum())
    assert abs(sel.by_level["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
    assert abs(sel.by_level["diluted_metal"].sum() - metal) <= 1e-11 * metal

    print("STEP 3: Coupled development passes:")
    for i, p in enumerate(passes):
        print(
            f"  pass {i}: {len(p.selected_ids)} stopes, stope_val=${p.stope_value:,.0f}, opening=${p.opening_cost:,.0f}, net=${p.net_value:,.0f}"
        )
    print(
        f"  Final layout: {layout.n_segments} headings, {seg['length_m'].sum():.1f} m, "
        f"volume={mesh.volume:,.0f} m3, clearance={layout.min_stope_clearance_m:.2f} m, "
        f"reserves={tonnes:,.1f} t @ {metal / tonnes:.2f} g/t Au"
    )

    # 4. Mine-scale hoisting shaft, orepass, and NPV access junction
    levels = np.arange(300.0, -301.0, -100.0)
    upper = levels >= -100.0
    access_xy = np.vstack(
        [
            np.column_stack([0.9 * (300.0 - levels), np.zeros(7)]),
            np.column_stack([0.6 * (300.0 - levels[upper]), 120.0 + 0.3 * (300.0 - levels[upper])]),
        ]
    )
    access_rl = np.concatenate([levels, levels[upper]])
    ore_t = np.array([0.4, 0.8, 1.6, 2.2, 2.0, 1.4, 0.6, 0.2, 0.5, 0.9, 0.7, 0.3]) * 3e6
    loc = mp.locate_shaft_and_orepass(
        access_xy,
        access_rl,
        ore_t,
        decline=[0] * 7 + [1] * 5,
        decline_gradient=[1 / 7, 1 / 6],
        standoff_line=((900.0, -200.0), (950.0, 600.0)),
        surface_rl=1000.0,
        shaft_sump_m=120.0,
        shaft_cost_per_m=25000.0,
        orepass_cost_per_m=1210.0,
        orepass_fixed_cost=1.0e6,
        drive_cost_per_m=3265.0,
        drive_haul_cost_per_tkm=0.75,
        decline_up_cost_per_tkm=0.75,
        decline_down_cost_per_tkm=0.85,
    )
    breakout, dp1, dp2 = (0.0, 0.0, 0.0), (900.0, 500.0, 0.0), (1000.0, -300.0, 0.0)
    j = mp.npv_access_junction(
        breakout,
        dp1,
        dp2,
        value_1=60e6,
        value_2=40e6,
        cost_per_m=6000.0,
        advance_m_per_year=1560.0,
        discount_rate=0.10,
    )
    print(
        f"STEP 4: haul={loc.haul_level_rl:.0f} RL, tips={loc.tipping_levels_rl}, "
        f"orepass={np.round(loc.orepass_xy, 1).tolist()}, shaft={np.round(loc.shaft_xy, 1).tolist()}, total=${loc.total_cost / 1e6:.2f}M"
    )
    print(
        f"  NPV junction: {j.case} at {np.round(j.junction, 1).tolist()}, "
        f"links={np.round(j.link_lengths_m, 1).tolist()} m, NPV=${j.npv / 1e6:.2f}M"
    )

    # --- Figure 1: Coupled stope long-section + fill-mode development cost sensitivity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    st = sel.by_stope
    grades = st["diluted_grade"]
    cmap = plt.get_cmap("cividis")
    norm = plt.Normalize(vmin=3.5, vmax=5.5)
    for row in range(len(st)):
        u0, u1 = float(st["u_start"][row]), float(st["u_end"][row])
        z0 = float(st["level"][row]) * 15.0
        rect = patches.Rectangle(
            (u0, z0), u1 - u0, 15.0, facecolor=cmap(norm(float(grades[row]))), edgecolor=INK, lw=1.4
        )
        ax1.add_patch(rect)
        ax1.text(
            0.5 * (u0 + u1),
            z0 + 7.5,
            f"{grades[row]:.1f} g/t\n{st['diluted_tonnes'][row] / 1e3:.1f} kt",
            ha="center",
            va="center",
            color="white",
            fontsize=7.5,
            fontweight="bold",
        )
    for lv_i in range(5):
        ax1.axhline(lv_i * 15.0, color=GRAY, lw=0.7, ls=":")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-2, 62)
    ax1.set_title("Selected stopes after development feedback (u vs Z)")
    ax1.set_xlabel("Strike u (m)")
    ax1.set_ylabel("Elevation Z (m)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax1, label="Diluted Au (g/t)")

    xs = [s[0] / 1e3 for s in sens]
    ys = [s[3] / 1e6 for s in sens]
    ax2.plot(xs, ys, color=ACCENT, marker="o", lw=2.2, label="Net value (M$)")
    for x_d, cnt, ml, y_v in sens:
        ax2.annotate(
            f"{cnt} stopes\n({ml:.0f} m)",
            (x_d / 1e3, y_v / 1e6),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=7.8,
        )
    ax2.set_xlim(-8.0, 172.0)
    ax2.set_ylim(5.35, 6.95)
    ax2.set_title("Fill-mode stope sizing vs fixed development cost")
    ax2.set_xlabel("Fixed cost per stope (k$)")
    ax2.set_ylabel("Optimal net value (M$)")
    fig.tight_layout()
    save(fig, "cs02_stopes_and_cost_sensitivity", out_dir=OUT)

    # --- Figure 2: Plan and elevation of converged Dubins decline ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    pl = layout.to_polylines().__minetypes__()
    pl_c, pl_o = pl["coords"], pl["part_offsets"]
    kind_style = {
        0: (ACCENT, 2.2, "Decline"),
        1: (HIGHLIGHT, 1.8, "Level access"),
        2: (TEAL, 2.0, "Ore drive"),
    }
    seen_k: set[int] = set()
    for i in range(layout.n_segments):
        pts = pl_c[pl_o[i] : pl_o[i + 1]]
        k = int(seg["kind"][i])
        col, lw, lbl = kind_style[k]
        ax1.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl if k not in seen_k else None)
        ax2.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=lbl if k not in seen_k else None)
        seen_k.add(k)
    ax1.scatter([-160.0], [20.0], color=INK, marker="^", s=70, zorder=6, label="Portal")
    ax2.scatter([-160.0], [80.0], color=INK, marker="^", s=70, zorder=6, label="Portal")
    cot = 1.0 / math.tan(math.radians(dip_deg))
    sx = [float(c.walls.mean()) - (c.level + 0.5) * 15.0 * cot for c in sel.selected]
    sy = [0.5 * (c.u_start_idx + c.u_end_idx) * 2.0 for c in sel.selected]
    sz = [(c.level + 0.5) * 15.0 for c in sel.selected]
    ax1.scatter(sx, sy, color=AMBER, edgecolor=INK, s=55, zorder=5, label="Stopes")
    ax2.scatter(sx, sz, color=AMBER, edgecolor=INK, s=55, zorder=5, label="Stopes")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Converged decline and accesses in plan (X-Y)")
    ax1.set_xlabel("X across vein (m)")
    ax1.set_ylabel("Y along strike (m)")
    ax1.legend(loc="lower left", fontsize=7.8)
    ax2.set_title("Decline elevation profile (X-Z)")
    ax2.set_xlabel("X across vein (m)")
    ax2.set_ylabel("Elevation Z (m)")
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    save(fig, "cs02_decline_and_infrastructure", out_dir=OUT)

    # --- Figure 3: Shaft/orepass plan + NPV junction surface ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    ax1.scatter(
        access_xy[:7, 0], access_xy[:7, 1], s=ore_t[:7] / 4e4, color=ACCENT, alpha=0.8, label="Decline 0"
    )
    ax1.scatter(
        access_xy[7:, 0], access_xy[7:, 1], s=ore_t[7:] / 4e4, color=TEAL, alpha=0.8, label="Decline 1"
    )
    for k_pt in range(len(access_xy)):
        ax1.plot(
            [access_xy[k_pt, 0], loc.orepass_xy[0]],
            [access_xy[k_pt, 1], loc.orepass_xy[1]],
            color=GRAY,
            lw=0.7,
            alpha=0.5,
        )
    ax1.plot(
        [loc.orepass_xy[0], loc.shaft_xy[0]],
        [loc.orepass_xy[1], loc.shaft_xy[1]],
        color=HIGHLIGHT,
        lw=2.2,
        label="Haulage drive",
    )
    ax1.plot([900.0, 950.0], [-200.0, 600.0], color=INK, lw=1.2, ls="--", label="Standoff")
    ax1.scatter(
        [loc.orepass_xy[0]],
        [loc.orepass_xy[1]],
        color=AMBER,
        edgecolor=INK,
        s=90,
        marker="s",
        zorder=6,
        label="Orepass",
    )
    ax1.scatter(
        [loc.shaft_xy[0]],
        [loc.shaft_xy[1]],
        color=HIGHLIGHT,
        edgecolor=INK,
        s=100,
        marker="D",
        zorder=6,
        label="Shaft",
    )
    ax1.set_title("Mine-scale hoisting shaft and orepass")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(loc="upper left", fontsize=7.5)

    gx, gy = np.meshgrid(np.linspace(0.0, 1000.0, 101), np.linspace(-300.0, 500.0, 81))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    r_d, vc = 1.10, 6000.0 * 1560.0 / math.log(1.10)
    l0, l1, l2 = (np.linalg.norm(grid - np.array(p[:2]), axis=1) for p in (breakout, dp1, dp2))
    npv_v = (
        (60e6 + vc) * r_d ** (-(l0 + l1) / 1560.0)
        + (40e6 + vc) * r_d ** (-(l0 + l2) / 1560.0)
        - vc * (r_d ** (-l0 / 1560.0) + 1.0)
    ) / 1e6
    cs = ax2.contourf(gx, gy, npv_v.reshape(gx.shape), levels=15, cmap="cividis")
    ax2.plot(
        [breakout[0], j.junction[0], dp1[0]], [breakout[1], j.junction[1], dp1[1]], color="white", lw=2.0
    )
    ax2.plot([j.junction[0], dp2[0]], [j.junction[1], dp2[1]], color="white", lw=2.0)
    ax2.scatter(
        [j.junction[0]],
        [j.junction[1]],
        color=HIGHLIGHT,
        edgecolor="white",
        s=95,
        marker="*",
        zorder=7,
        label="Optimal junction",
    )
    ax2.set_title("NPV-optimal twin-drawpoint junction (M$)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.legend(
        loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(cs, ax=ax2, label="NPV (M$)")
    fig.tight_layout()
    save(fig, "cs02_shaft_and_junction", out_dir=OUT)


if __name__ == "__main__":
    main()
