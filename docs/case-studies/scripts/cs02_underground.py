"""Case study 2: Archean orogenic gold vein from stopes to Dubins decline and hoisting shaft.

Runs the full underground mine design pipeline on mp.datasets.orogenic_au_vein(n_levels=6),
asserts engineering invariants, prints verified metrics, and writes 3 figures to
docs/case-studies/images/.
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
    # 1. Archean shear-hosted dipping gold vein (6 levels x 20 m, 180 m strike, plunging shoots)
    bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
    model = bundle["model"]
    fw = bundle["framework"]
    rules = bundle["rules"]
    pillars = bundle["pillars"]
    fill = bundle["fill_pillars"]
    econ = bundle["econ"]
    dev_rules = bundle["dev_rules"]
    base_costs = bundle["level_opening_costs"]
    meta = bundle["meta"]
    dip_deg = meta["dip_deg"]
    z_base = meta["z_base"]
    lvl_h = meta["level_interval_m"]

    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    print(f"STEP 1: {pool}, {graph}")

    # 2. Cemented paste-fill mode sensitivity to fixed per-stope development cost (slot raise + drawpoint)
    exact = mp.MipSettings(rel_gap=1e-4, abs_gap=1e-6, time_limit_s=60.0)
    sens = []
    for dev_cost in (0.0, 2.5e5, 5.0e5, 8.0e5):
        r_d = mp.StopeRules(
            length_m=rules.length_m,
            true_width_m=rules.true_width_m,
            skins_m=rules.skins_m,
            cutoff_grade=rules.cutoff_grade,
            grade_attr=rules.grade_attr,
            wall_step_cells=rules.wall_step_cells,
            stope_development_cost=dev_cost,
        )
        p_d = mp.generate_stope_candidates(fw, r_d, econ, model)
        g_d = mp.build_pillar_conflicts(fw, r_d, p_d, fill)
        s_d = mp.select_stopes(fw, r_d, p_d, g_d, econ, model, level_opening_costs=base_costs, mip=exact)
        mean_len = float((s_d.by_stope["u_end"] - s_d.by_stope["u_start"]).mean())
        ton_kt = float(s_d.by_stope["diluted_tonnes"].sum()) / 1e3
        sens.append((dev_cost, len(s_d.selected_ids), mean_len, ton_kt, float(s_d.report.incumbent)))
        print(
            f"STEP 2: dev_cost=${dev_cost:,.0f} -> {len(s_d.selected_ids)} stopes, "
            f"mean_len={mean_len:.1f} m, {ton_kt:.1f} kt, net=${s_d.report.incumbent / 1e6:.2f}M"
        )

    # 3. Coupled stopes + graded 3D Dubins decline development optimization
    sel, layout, passes = mp.optimize_stopes_with_development(
        fw, rules, pool, graph, dev_rules, econ, model, mip=exact
    )
    seg = layout.segments
    mesh = layout.to_tunnel_mesh()
    expect_vol = float((seg["length_m"] * seg["area_m2"]).sum())
    assert abs(mesh.volume - expect_vol) <= 1e-3 * expect_vol
    assert layout.min_stope_clearance_m >= dev_rules.stope_standoff_m - 1e-9

    # Verify precedence DAG and exact block-fraction mass & metal balance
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

    cell = float(np.prod(model["size"]))
    density = model["columns"]["density"]
    au = model["columns"]["au"]
    phi = np.zeros(density.size)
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
            f"  pass {i}: {len(p.selected_ids)} stopes, stope_val=${p.stope_value / 1e6:.2f}M, "
            f"opening=${p.opening_cost / 1e6:.2f}M, net=${p.net_value / 1e6:.2f}M"
        )
    print(
        f"  Final layout: {layout.n_segments} headings, {seg['length_m'].sum():.1f} m, "
        f"volume={mesh.volume:,.0f} m3, clearance={layout.min_stope_clearance_m:.2f} m, "
        f"reserves={tonnes / 1e3:.1f} kt @ {metal / tonnes:.2f} g/t Au ({metal / 31.1035 / 1e3:.1f} koz)"
    )

    # 4. Mine-scale deep hoisting shaft, orepass, and twin-drawpoint NPV access junction
    sh = bundle["shaft_scenario"]
    loc = mp.locate_shaft_and_orepass(
        sh["access_xy"],
        sh["access_rl"],
        sh["ore_tonnes"],
        **{k: v for k, v in sh.items() if k not in ("access_xy", "access_rl", "ore_tonnes")},
    )
    breakout, dp1, dp2 = (0.0, 0.0, -500.0), (850.0, 460.0, -500.0), (960.0, -280.0, -500.0)
    j = mp.npv_access_junction(
        breakout,
        dp1,
        dp2,
        value_1=95e6,
        value_2=65e6,
        cost_per_m=6200.0,
        advance_m_per_year=1650.0,
        discount_rate=0.10,
    )
    print(
        f"STEP 4: haul={loc.haul_level_rl:.0f} RL, tips={loc.tipping_levels_rl}, "
        f"orepass={np.round(loc.orepass_xy, 1).tolist()}, shaft={np.round(loc.shaft_xy, 1).tolist()}, "
        f"total=${loc.total_cost / 1e6:.2f}M (reserve={sh['ore_tonnes'].sum() / 1e6:.1f} Mt)"
    )
    print(
        f"  NPV junction: {j.case} at {np.round(j.junction, 1).tolist()}, "
        f"links={np.round(j.link_lengths_m, 1).tolist()} m, NPV=${j.npv / 1e6:.2f}M"
    )

    # --- Figure 1: Coupled stope long-section over plunging shoots + fill-mode dev-cost sensitivity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    st = sel.by_stope
    grades = st["diluted_grade"]
    cmap = plt.get_cmap("cividis")
    norm = plt.Normalize(vmin=2.8, vmax=max(9.0, float(grades.max()) + 0.5))
    for row in range(len(st)):
        u0, u1 = float(st["u_start"][row]), float(st["u_end"][row])
        z_lvl = z_base + float(st["level"][row]) * lvl_h
        rect = patches.Rectangle(
            (u0, z_lvl), u1 - u0, lvl_h, facecolor=cmap(norm(float(grades[row]))), edgecolor=INK, lw=1.2
        )
        ax1.add_patch(rect)
        if u1 - u0 >= 14.0:
            ax1.text(
                0.5 * (u0 + u1),
                z_lvl + 0.5 * lvl_h,
                f"{grades[row]:.1f}\n{st['diluted_tonnes'][row] / 1e3:.0f}kt",
                ha="center",
                va="center",
                color="white" if grades[row] < 7.2 else INK,
                fontsize=6.5,
                fontweight="bold",
            )
    for lv_i in range(meta["n_levels"] + 1):
        ax1.axhline(z_base + lv_i * lvl_h, color=GRAY, lw=0.7, ls=":")
    ax1.set_xlim(0.0, meta["strike_length_m"])
    ax1.set_ylim(z_base - 4.0, z_base + meta["n_levels"] * lvl_h + 4.0)
    ax1.set_title("Selected stopes along plunging shoots (u vs RL)")
    ax1.set_xlabel("Strike u (m)")
    ax1.set_ylabel("Elevation (m RL)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax1, label="Diluted Au (g/t)")

    xs = [s[0] / 1e3 for s in sens]
    ys = [s[4] / 1e6 for s in sens]
    ax2.plot(xs, ys, color=ACCENT, marker="o", lw=2.2, label="Net value (M$)")
    for x_d, cnt, ml, _, y_v in sens:
        ax2.annotate(
            f"{cnt} stopes\n({ml:.1f} m)",
            (x_d / 1e3, y_v / 1e6),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=7.6,
        )
    ax2.set_xlim(-40.0, 920.0)
    ax2.set_ylim(min(ys) - 8.0, max(ys) + 12.0)
    ax2.set_title("Paste-fill stope sizing vs fixed development cost")
    ax2.set_xlabel("Fixed development cost per stope (k$)")
    ax2.set_ylabel("Optimal net value (M$)")
    fig.tight_layout()
    save(fig, "cs02_stopes_and_cost_sensitivity", out_dir=OUT)

    # --- Figure 2: Plan and elevation of converged 3D Dubins decline ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    pl = layout.to_polylines().__minetypes__()
    pl_c, pl_o = pl["coords"], pl["part_offsets"]
    kind_style = {
        0: (ACCENT, 2.2, "Decline (1:7)"),
        1: (HIGHLIGHT, 1.8, "Level access"),
        2: (TEAL, 2.0, "Footwall ore drive"),
    }
    seen_k: set[int] = set()
    for i in range(layout.n_segments):
        pts = pl_c[pl_o[i] : pl_o[i + 1]]
        k = int(seg["kind"][i])
        col, lw, lbl = kind_style[k]
        ax1.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl if k not in seen_k else None)
        ax2.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=lbl if k not in seen_k else None)
        seen_k.add(k)
    px, py, pz, _ = dev_rules.portal_pose
    ax1.scatter([px], [py], color=INK, marker="^", s=70, zorder=6, label="Decline breakout")
    ax2.scatter([px], [pz], color=INK, marker="^", s=70, zorder=6, label="Decline breakout")
    cot = 1.0 / math.tan(math.radians(dip_deg))
    sx = [float(c.walls.mean()) - (c.level + 0.5) * lvl_h * cot for c in sel.selected]
    sy = [0.5 * (c.u_start_idx + c.u_end_idx) * 5.0 for c in sel.selected]
    sz = [z_base + (c.level + 0.5) * lvl_h for c in sel.selected]
    ax1.scatter(sx, sy, color=AMBER, edgecolor=INK, s=48, zorder=5, label="Selected stopes")
    ax2.scatter(sx, sz, color=AMBER, edgecolor=INK, s=48, zorder=5, label="Selected stopes")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Converged 3D Dubins decline and accesses (plan)")
    ax1.set_xlabel("X across shear (m)")
    ax1.set_ylabel("Y along strike (m)")
    ax1.legend(loc="lower left", fontsize=7.6)
    ax2.set_title("Development elevation profile (X vs RL)")
    ax2.set_xlabel("X across shear (m)")
    ax2.set_ylabel("Elevation (m RL)")
    ax2.legend(loc="lower left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "cs02_decline_and_infrastructure", out_dir=OUT)

    # --- Figure 3: Deep hoisting shaft/orepass plan + NPV junction surface ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.9))
    access_xy = sh["access_xy"]
    ore_t = sh["ore_tonnes"]
    d0 = np.asarray(sh["decline"]) == 0
    d1 = ~d0
    ax1.scatter(
        access_xy[d0, 0],
        access_xy[d0, 1],
        s=ore_t[d0] / 3.5e4,
        color=ACCENT,
        alpha=0.8,
        label="North decline",
    )
    ax1.scatter(
        access_xy[d1, 0], access_xy[d1, 1], s=ore_t[d1] / 3.5e4, color=TEAL, alpha=0.8, label="South decline"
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
    s0, s1 = sh["standoff_line"]
    ax1.plot([s0[0], s1[0]], [s0[1], s1[1]], color=INK, lw=1.2, ls="--", label="Shaft standoff")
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
        label="Hoisting shaft",
    )
    ax1.set_title("Deep mine hoisting shaft and orepass (-300 to -900 RL)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(loc="upper left", fontsize=7.5)

    gx, gy = np.meshgrid(np.linspace(0.0, 960.0, 97), np.linspace(-280.0, 460.0, 75))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    r_d, vc = 1.10, 6200.0 * 1650.0 / math.log(1.10)
    l0, l1, l2 = (np.linalg.norm(grid - np.array(p[:2]), axis=1) for p in (breakout, dp1, dp2))
    npv_v = (
        (95e6 + vc) * r_d ** (-(l0 + l1) / 1650.0)
        + (65e6 + vc) * r_d ** (-(l0 + l2) / 1650.0)
        - vc * (r_d ** (-l0 / 1650.0) + 1.0)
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
    ax2.set_title("NPV-optimal twin-drawpoint junction at -500 RL (M$)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.legend(
        loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(cs, ax=ax2, label="NPV (M$)")
    fig.tight_layout()
    save(fig, "cs02_shaft_and_junction", out_dir=OUT)


if __name__ == "__main__":
    main()
