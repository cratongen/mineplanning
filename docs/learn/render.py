"""Generate verified Matplotlib figures and print exact metrics for all 5 Learn chapters.

Uses the realistic 3D deposits in ``mp.datasets`` (Cordillera Cu-Au Porphyry and Archean
Orogenic Au Vein) so every conceptual tutorial figure matches real-world mining scales.

Run with:
    python docs/learn/render.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mineplanning as mp
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, LIGHT, TEAL, save
from matplotlib import patches

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(parents=True, exist_ok=True)


def render_ch1():
    bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
    model, slopes, econ = bundle["model"], bundle["slopes"], bundle["econ"]
    nx, ny, nz = model["count"]
    dx, _, dz = model["size"]
    _, _, z0 = model["origin"]

    graph = mp.build_slope_precedence(model, slopes, max_bench_span=5)
    val = mp.evaluate_economics(model, econ)
    ore = val.ore_tonnes > 0
    closure = graph.closure_of(ore)

    print("=== CH1 ===")
    print(
        f"leach marginal={econ.marginal_cutoff('leach'):.3f}, breakeven={econ.breakeven_cutoff('leach'):.3f}"
    )
    print(f"mill  marginal={econ.marginal_cutoff('mill'):.3f}, breakeven={econ.breakeven_cutoff('mill'):.3f}")
    print(f"graph={graph}")
    print(f"ore blocks={int(ore.sum())}, ore value=${val.value[ore].sum() / 1e6:,.2f}M")
    print(f"closure blocks={int(closure.sum())}, closure value=${val.value[closure].sum() / 1e6:,.2f}M")

    g = np.linspace(0.0, 1.0, 300)
    net_cu = 9200.0 - 650.0
    v_waste = np.full_like(g, -2.85)
    v_leach = 0.01 * g * 0.58 * net_cu - 5.40 - 2.85
    v_mill = 0.01 * g * 0.89 * net_cu - 15.50 - 2.85
    v_best = np.maximum.reduce([v_waste, v_leach, v_mill])

    iy = ny // 2
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    dest_sec = np.where(
        w_3d[:, iy, :] == 0, np.nan, val.destination_idx.reshape(nz, ny, nx)[:, iy, :].astype(float)
    )
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    ax1.plot(g, v_waste, color=GRAY, lw=1.4, ls="--", label="Waste ($2.85/t)")
    ax1.plot(g, v_leach, color=TEAL, lw=1.6, ls="-.", label="Heap leach (58% rec)")
    ax1.plot(g, v_mill, color=ACCENT, lw=1.6, ls=":", label="Flotation mill (89% rec)")
    ax1.plot(g, v_best, color=INK, lw=2.3, label="Best destination")
    ax1.axhline(0.0, color=GRAY, lw=0.8)
    ax1.set_title("Piecewise-linear net block value ($/t)")
    ax1.set_xlabel("Copper grade (% Cu)")
    ax1.set_ylabel("Net value ($/t)")
    ax1.legend(loc="upper left", fontsize=8)

    cmap = mcolors.ListedColormap([LIGHT, TEAL, ACCENT]).copy()
    cmap.set_bad("#F7F7F7")
    norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    im = ax2.pcolormesh(x_e, z_e, dest_sec, cmap=cmap, norm=norm)
    ax2.axvline(0.5 * nx * dx + 45.0, color=HIGHLIGHT, lw=1.5, ls="--", label="East shear fault")
    ax2.set_title("Cordillera destination map beneath 3D terrain")
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Elevation (m RL)")
    ax2.legend(
        loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    cbar = fig.colorbar(im, ax=ax2, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Waste", "Leach", "Mill"])
    fig.tight_layout()
    save(fig, "l01_destinations_and_section", out_dir=OUT)


def render_ch2():
    bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
    model, slopes, econ = bundle["model"], bundle["slopes"], bundle["econ"]
    nx, ny, nz = model["count"]
    dx, _, dz = model["size"]
    _, _, z0 = model["origin"]

    graph = mp.build_slope_precedence(model, slopes, max_bench_span=5)
    rfs = np.linspace(0.35, 1.25, 15)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
    val_rf1 = mp.evaluate_economics(model, econ, revenue_factor=1.0)
    val_at_rf1 = [float(val_rf1.value[s.mask].sum()) / 1e6 for s in shells.shells]
    ore_mt = [s.ore_tonnes / 1e6 for s in shells.shells]
    waste_mt = [s.waste_tonnes / 1e6 for s in shells.shells]

    print("=== CH2 ===")
    print(
        f"upit blocks={int(upit.mask.sum())}, ore={upit.ore_tonnes / 1e6:.2f} Mt, "
        f"waste={upit.waste_tonnes / 1e6:.2f} Mt, SR={upit.strip_ratio:.2f}, val=${upit.total_value / 1e6:.2f}M"
    )
    print(f"RF={rfs[2]:.2f} blocks={int(shells.shells[2].mask.sum())}, val@RF1=${val_at_rf1[2]:.2f}M")
    print(f"RF={rfs[-1]:.2f} blocks={int(shells.shells[-1].mask.sum())}, val@RF1=${val_at_rf1[-1]:.2f}M")

    iy = ny // 2
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    cu_sec = np.where(w_3d[:, iy, :] == 0, np.nan, model["columns"]["cu"].reshape(nz, ny, nx)[:, iy, :])
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz
    xc = (np.arange(nx) + 0.5) * dx
    zc = z0 + (np.arange(nz) + 0.5) * dz

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    cmap_cu = plt.get_cmap("cividis").copy()
    cmap_cu.set_bad("#F7F7F7")
    im = ax1.pcolormesh(x_e, z_e, cu_sec, cmap=cmap_cu, vmin=0.0, vmax=1.2)
    for k, col, lw, ls in (
        (2, "white", 1.8, "--"),
        (5, TEAL, 1.8, "-."),
        (10, HIGHLIGHT, 2.2, "-"),
        (14, INK, 1.3, ":"),
    ):
        m = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy, :].astype(float)
        if m.any():
            ax1.contour(xc, zc, m, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.set_title("Asymmetric nested shells beneath 3D terrain")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Cu (%)")

    w_bar = 0.045
    ax2.bar(rfs, ore_mt, width=w_bar, color=ACCENT, label="Ore (Mt)")
    ax2.bar(
        rfs, waste_mt, width=w_bar, bottom=ore_mt, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Waste (Mt)"
    )
    ax2.set_title("Pit-by-pit tonnes and base-case (RF=1.0) value")
    ax2.set_xlabel("Revenue factor")
    ax2.set_ylabel("Cumulative tonnes (Mt)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(HIGHLIGHT)
    ax2_r.plot(rfs, val_at_rf1, color=HIGHLIGHT, marker="o", ms=4, lw=2.0, label="Value at RF=1.0 (M$)")
    ax2_r.set_ylabel("Value at base prices (M$)", color=HIGHLIGHT)
    ax2_r.tick_params(axis="y", colors=HIGHLIGHT)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)
    fig.tight_layout()
    save(fig, "l02_shells_and_pit_by_pit", out_dir=OUT)


def render_ch3():
    bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="standard")
    model, slopes, dslopes, econ = bundle["model"], bundle["slopes"], bundle["design_slopes"], bundle["econ"]
    nx, ny, nz = model["count"]
    x0, y0, _ = model["origin"]

    graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
    shells = mp.solve_nested_shells(
        model, graph, econ, revenue_factors=np.linspace(0.25, 1.0, 16), warm_start=True
    )
    pb = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(
            num_phases=3, min_mining_width_m=30.0, min_pushback_width_m=22.0, tonnage_bounds_ratio=(0.35, 2.2)
        ),
        shells=shells,
    )
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
    dmodel = {**model, "columns": {**model["columns"], "domain": np.ones(nx * ny * nz, dtype=np.int32)}}
    ramp = bundle["ramp"]
    dpit = mp.design_pit(
        dmodel,
        upit.mask,
        dslopes,
        ramps=[ramp],
        min_floor_width_m=60.0,
        smoothing_radius_m=30.0,
        topography=bundle["topography"],
    )
    assert dpit.is_valid, dpit.validation
    rec = dpit.reconcile(dmodel, econ)
    chk = mp.check_pit_slopes(
        dpit,
        dmodel,
        dslopes,
        bundle["strengths"],
        domain="geotech",
        params=mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False),
    )
    worst = min(chk.sections, key=lambda s: s.fos_morgenstern_price)

    print("=== CH3 ===")
    print(f"pushbacks={pb}, width_loss_tonnes={pb.width_loss_tonnes / 1e6:.2f} Mt")
    print(
        f"design tonnes={rec.summary['design'][0] / 1e6:.2f} Mt "
        f"(shell {rec.summary['shell'][0] / 1e6:.2f}, disc {rec.summary['delta_discretization'][0] / 1e6:+.2f}, "
        f"ramp {rec.summary['delta_ramp'][0] / 1e6:+.2f})"
    )
    print(
        f"worst dry slope FoS: Bishop={worst.fos_bishop:.2f}, Spencer={worst.fos_spencer:.2f}, "
        f"MP={worst.fos_morgenstern_price:.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    t_lbl, c_lbl = "Toe", "Crest"
    for s in dpit.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]]) - np.array([x0, y0])
        if s.kind == "toe":
            ax1.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=0.9, label=t_lbl)
            t_lbl = None
        else:
            ax1.plot(pts[:, 0], pts[:, 1], color=GRAY, lw=0.7, ls="--", label=c_lbl)
            c_lbl = None
    ax1.plot(
        dpit.ramp["left_x"] - x0, dpit.ramp["left_y"] - y0, color=HIGHLIGHT, lw=1.8, label="28 m spiral ramp"
    )
    ax1.plot(dpit.ramp["right_x"] - x0, dpit.ramp["right_y"] - y0, color=HIGHLIGHT, lw=1.8)
    if dpit.daylight:
        dl = dpit.daylight[0][:, :2] - np.array([x0, y0])
        ax1.plot(dl[:, 0], dl[:, 1], color=TEAL, lw=1.6, label="Terrain daylight")
    ax1.set_aspect("equal")
    ax1.set_title("Designed porphyry benches and 28 m spiral ramp")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Local Northing (m)")
    ax1.legend(
        loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )

    prof = np.asarray(worst.profile_xy)
    slip = np.asarray(worst.critical_slip_xy)
    st = worst.slice_table
    ax2.plot(prof[:, 0], prof[:, 1], color=INK, lw=2.0, label="Pit wall + terrain")
    ax2.fill_between(prof[:, 0], prof[:, 1], float(slip[:, 1].min()) - 10.0, color=LIGHT, alpha=0.45)
    for xl, ybl in zip(st["x_left"], st["y_base_left"]):
        xp = float(worst.x_flip - xl) if worst.mirrored else float(xl)
        ytl = float(np.interp(xp, prof[:, 0], prof[:, 1]))
        ax2.plot([xp, xp], [ybl, ytl], color=ACCENT, lw=0.65, alpha=0.65)
    ax2.plot(
        slip[:, 0],
        slip[:, 1],
        color=HIGHLIGHT,
        lw=2.2,
        label=f"Critical slip (MP={worst.fos_morgenstern_price:.2f})",
    )
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("Critical 2D limit-equilibrium wall section")
    ax2.set_xlabel("Section distance (m)")
    ax2.set_ylabel("Elevation (m RL)")
    ax2.legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    save(fig, "l03_design_and_slope_check", out_dir=OUT)


def render_ch4():
    bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
    model, fw, rules, econ, dev = (
        bundle["model"],
        bundle["framework"],
        bundle["rules"],
        bundle["econ"],
        bundle["dev_rules"],
    )
    meta = bundle["meta"]
    z_base, lvl_h = meta["z_base"], meta["level_interval_m"]

    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    graph = mp.build_pillar_conflicts(fw, rules, pool, bundle["pillars"])
    sel, layout, passes = mp.optimize_stopes_with_development(
        fw, rules, pool, graph, dev, econ, model, mip=mp.MipSettings(rel_gap=1e-4, abs_gap=1e-6)
    )

    print("=== CH4 ===")
    print(f"pool={pool}, graph={graph}")
    print(f"selected={len(sel.selected_ids)} stopes, opened levels={sel.opened_levels.tolist()}")
    print(
        f"development={layout.n_segments} headings, {layout.segments['length_m'].sum():.1f} m, "
        f"clearance={layout.min_stope_clearance_m:.2f} m"
    )
    print(f"pass 0 net=${passes[0].net_value / 1e6:.2f}M -> final net=${passes[-1].net_value / 1e6:.2f}M")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    st = sel.by_stope
    for row in range(len(st)):
        u0, u1 = float(st["u_start"][row]), float(st["u_end"][row])
        z_lvl = z_base + float(st["level"][row]) * lvl_h
        rect = patches.Rectangle(
            (u0, z_lvl), u1 - u0, lvl_h, facecolor=ACCENT, alpha=0.78, edgecolor=INK, lw=1.2
        )
        ax1.add_patch(rect)
        ax1.text(
            0.5 * (u0 + u1),
            z_lvl + 0.5 * lvl_h,
            f"{st['diluted_grade'][row]:.1f}",
            ha="center",
            va="center",
            color="white",
            fontsize=7.0,
            fontweight="bold",
        )
    for lv_i in range(meta["n_levels"] + 1):
        ax1.axhline(z_base + lv_i * lvl_h, color=GRAY, lw=0.7, ls=":")
    ax1.set_xlim(0.0, meta["strike_length_m"])
    ax1.set_ylim(z_base - 4.0, z_base + meta["n_levels"] * lvl_h + 4.0)
    ax1.set_title("Selected stopes along plunging gold shoots (u vs RL)")
    ax1.set_xlabel("Strike u (m)")
    ax1.set_ylabel("Elevation (m RL)")

    pl = layout.to_polylines().__minetypes__()
    coords, off = pl["coords"], pl["part_offsets"]
    seg = layout.segments
    kind_style = {
        0: (ACCENT, 2.2, "Decline (1:7)"),
        1: (HIGHLIGHT, 1.8, "Access"),
        2: (TEAL, 2.0, "Ore drive"),
    }
    seen: set[int] = set()
    for i in range(layout.n_segments):
        pts = coords[off[i] : off[i + 1]]
        k = int(seg["kind"][i])
        col, lw, lbl = kind_style[k]
        ax2.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl if k not in seen else None)
        seen.add(k)
    px, py, _, _ = dev.portal_pose
    ax2.scatter([px], [py], color=INK, marker="^", s=70, zorder=6, label="Decline breakout")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("Graded 3D Dubins decline and level accesses (plan)")
    ax2.set_xlabel("X across shear (m)")
    ax2.set_ylabel("Y along strike (m)")
    ax2.legend(loc="lower left", fontsize=7.8)
    fig.tight_layout()
    save(fig, "l04_stopes_and_decline", out_dir=OUT)


def render_ch5():
    bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact", n_realisations=20)
    model, slopes, econ = bundle["model"], bundle["slopes"], bundle["econ"]
    sims = bundle["realisations"]["cu"]
    nx, ny, nz = model["count"]
    dx, _, dz = model["size"]
    _, _, z0 = model["origin"]

    graph = mp.build_slope_precedence(model, slopes, max_bench_span=5)
    ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
    etype_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims.mean(axis=1)})
    risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
    qs = [0.2, 0.5, 0.8]
    p_shells = risk.probability_shells(qs)
    frontier = mp.pit_risk_frontier(
        model, graph, econ, grades={"cu": sims}, alpha=0.15, risk_aversions=[0.1, 0.3, 0.6, 1.0, 1.8]
    )
    ftbl = frontier.to_table()
    summary, _ = mp.shell_risk_profile(
        model, econ, np.vstack([p_shells, etype_pit.mask, ev_pit.mask]), grades={"cu": sims}
    )

    print("=== CH5 ===")
    print(
        f"E-type pit blocks={int(etype_pit.mask.sum())}, mean=${summary['value_mean'][3] / 1e6:.2f}M, P10=${summary['value_p10'][3] / 1e6:.2f}M"
    )
    print(
        f"EV pit     blocks={int(ev_pit.mask.sum())}, mean=${summary['value_mean'][4] / 1e6:.2f}M, P10=${summary['value_p10'][4] / 1e6:.2f}M"
    )
    print(
        f"P80 shell  blocks={int(p_shells[2].sum())}, mean=${summary['value_mean'][2] / 1e6:.2f}M, P10=${summary['value_p10'][2] / 1e6:.2f}M"
    )
    print(f"frontier rows={len(ftbl)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    iy = ny // 2
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    prob_sec = np.where(w_3d[:, iy, :] == 0, np.nan, risk.mining_probability.reshape(nz, ny, nx)[:, iy, :])
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz
    xc = (np.arange(nx) + 0.5) * dx
    zc = z0 + (np.arange(nz) + 0.5) * dz
    cmap_p = plt.get_cmap("cividis").copy()
    cmap_p.set_bad("#F7F7F7")
    im = ax1.pcolormesh(x_e, z_e, prob_sec, cmap=cmap_p, vmin=0.0, vmax=1.0)
    ax1.contour(
        xc,
        zc,
        ev_pit.mask.reshape(nz, ny, nx)[:, iy, :].astype(float),
        levels=[0.5],
        colors=[HIGHLIGHT],
        linewidths=2.0,
    )
    ax1.contour(
        xc,
        zc,
        p_shells[2].reshape(nz, ny, nx)[:, iy, :].astype(float),
        levels=[0.5],
        colors=[INK],
        linewidths=1.6,
        linestyles="--",
    )
    ax1.plot([], [], color=HIGHLIGHT, lw=2.0, label="EV pit")
    ax1.plot([], [], color=INK, lw=1.6, ls="--", label="P80 shell")
    ax1.set_title("Block mining probability across 20 3D realisations")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Mining probability")

    names = ["P20", "P50", "P80", "E-type", "EV pit"]
    xpos = np.arange(len(names))
    ax2.vlines(
        xpos,
        summary["value_p10"] / 1e6,
        summary["value_p90"] / 1e6,
        color=ACCENT,
        lw=4.5,
        alpha=0.45,
        label="P10 to P90",
    )
    ax2.scatter(xpos, summary["value_mean"] / 1e6, color=HIGHLIGHT, s=55, zorder=5, label="Mean value")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(names)
    ax2.set_title("Shell realised value spread across 20 realisations")
    ax2.set_ylabel("Realised pit value (M$)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "l05_probability_shells_and_spread", out_dir=OUT)


if __name__ == "__main__":
    render_ch1()
    render_ch2()
    render_ch3()
    render_ch4()
    render_ch5()
    print(f"rendered {len(list(OUT.glob('*.png')))} learn figures")
