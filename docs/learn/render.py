"""Generate verified Matplotlib figures and print exact metrics for all 5 Learn chapters.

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


def build_copper_model(seed: int = 101):
    nx, ny, nz = 24, 24, 10
    n = nx * ny * nz
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    r2 = ((ix - 11.5) / 5.5) ** 2 + ((iy - 11.5) / 5.5) ** 2
    cu = rng.lognormal(-0.55, 0.32, n) * np.exp(-0.5 * r2) * (0.65 + 0.045 * iz)
    domain = np.where(ix < nx // 2, 1, 2).astype(np.int32)
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (10.0, 10.0, 10.0),
        "count": (nx, ny, nz),
        "columns": {"density": np.full(n, 2.7), "cu": cu, "domain": domain},
        "units": {"density": "t/m3", "cu": "%"},
        "length_unit": "m",
    }
    slopes = mp.SlopeSectorTable(
        [
            mp.SlopeSectorRow(1, 0.0, 68.0, 10.0, 5.5, 4.0),
            mp.SlopeSectorRow(2, 0.0, 60.0, 10.0, 7.0, 4.5),
        ]
    )
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "leach",
                grade_attr="cu",
                price=8500.0,
                selling_cost=500.0,
                recovery=0.55,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=4.0,
            ),
            mp.Destination(
                "mill",
                grade_attr="cu",
                price=8500.0,
                selling_cost=500.0,
                recovery=0.88,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=14.0,
            ),
        ]
    )
    return model, slopes, econ, (nx, ny, nz)


def render_ch1():
    model, slopes, econ, (nx, ny, nz) = build_copper_model()
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
    val = mp.evaluate_economics(model, econ)
    ore = val.ore_tonnes > 0
    closure = graph.closure_of(ore)

    print("=== CH1 ===")
    print(
        f"leach marginal={econ.marginal_cutoff('leach'):.3f}, breakeven={econ.breakeven_cutoff('leach'):.3f}"
    )
    print(f"mill  marginal={econ.marginal_cutoff('mill'):.3f}, breakeven={econ.breakeven_cutoff('mill'):.3f}")
    print(f"graph={graph}")
    print(f"ore blocks={int(ore.sum())}, ore value=${val.value[ore].sum():,.0f}")
    print(f"closure blocks={int(closure.sum())}, closure value=${val.value[closure].sum():,.0f}")

    # Figure 1: Destination routing curve and block destination map in section.
    g = np.linspace(0.0, 1.0, 300)
    v_waste = np.full_like(g, -2.5)
    v_leach = 0.01 * g * 0.55 * 8000.0 - 4.0 - 2.5
    v_mill = 0.01 * g * 0.88 * 8000.0 - 14.0 - 2.5
    v_best = np.maximum.reduce([v_waste, v_leach, v_mill])

    iy = ny // 2
    dest_sec = val.destination_idx.reshape(nz, ny, nx)[:, iy, :]
    x_e = np.arange(nx + 1) * 10.0
    z_e = np.arange(nz + 1) * 10.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax1.plot(g, v_waste, color=GRAY, lw=1.4, ls="--", label="Waste")
    ax1.plot(g, v_leach, color=TEAL, lw=1.6, ls="-.", label="Leach (55% rec)")
    ax1.plot(g, v_mill, color=ACCENT, lw=1.6, ls=":", label="Mill (88% rec)")
    ax1.plot(g, v_best, color=INK, lw=2.3, label="Best destination")
    ax1.axhline(0.0, color=GRAY, lw=0.8)
    ax1.set_title("Piecewise-linear net block value ($/t)")
    ax1.set_xlabel("Copper grade (% Cu)")
    ax1.set_ylabel("Net value ($/t)")
    ax1.legend(loc="upper left", fontsize=8)

    cmap = mcolors.ListedColormap([LIGHT, TEAL, ACCENT])
    norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    im = ax2.pcolormesh(x_e, z_e, dest_sec, cmap=cmap, norm=norm)
    ax2.axvline(120.0, color=HIGHLIGHT, lw=1.6, ls="--", label="Dom 1 (steep) | Dom 2 (flat)")
    ax2.set_title("Block destination map (section y = 125 m)")
    ax2.set_xlabel("Easting (m)")
    ax2.set_ylabel("Elevation (m)")
    ax2.legend(
        loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    cbar = fig.colorbar(im, ax=ax2, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Waste", "Leach", "Mill"])
    fig.tight_layout()
    save(fig, "l01_destinations_and_section", out_dir=OUT)


def render_ch2():
    model, slopes, econ, (nx, ny, nz) = build_copper_model()
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
    rfs = np.linspace(0.35, 1.25, 13)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
    val_rf1 = mp.evaluate_economics(model, econ, revenue_factor=1.0)
    val_at_rf1 = [float(val_rf1.value[s.mask].sum()) / 1e6 for s in shells.shells]
    ore_mt = [s.ore_tonnes / 1e6 for s in shells.shells]
    waste_mt = [s.waste_tonnes / 1e6 for s in shells.shells]

    print("=== CH2 ===")
    print(
        f"upit blocks={int(upit.mask.sum())}, ore={upit.ore_tonnes:,.0f} t, "
        f"waste={upit.waste_tonnes:,.0f} t, SR={upit.strip_ratio:.2f}, val=${upit.total_value:,.0f}"
    )
    print(f"RF=0.50 blocks={int(shells.shells[2].mask.sum())}, val@RF1=${val_at_rf1[2]:.2f}M")
    print(f"RF=1.25 blocks={int(shells.shells[-1].mask.sum())}, val@RF1=${val_at_rf1[-1]:.2f}M")

    iy = ny // 2
    cu_sec = model["columns"]["cu"].reshape(nz, ny, nx)[:, iy, :]
    x_e, z_e = np.arange(nx + 1) * 10.0, np.arange(nz + 1) * 10.0
    xc, zc = (np.arange(nx) + 0.5) * 10.0, (np.arange(nz) + 0.5) * 10.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    im = ax1.pcolormesh(x_e, z_e, cu_sec, cmap="cividis", vmin=0.0, vmax=1.0)
    for k, col, lw, ls in (
        (2, "white", 1.8, "--"),
        (5, TEAL, 1.8, "-."),
        (8, HIGHLIGHT, 2.2, "-"),
        (12, INK, 1.4, ":"),
    ):
        m = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy, :].astype(float)
        if m.any():
            ax1.contour(xc, zc, m, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.set_title("Asymmetric nested shells across domains")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Cu (%)")

    w_bar = 0.05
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
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.8)
    fig.tight_layout()
    save(fig, "l02_shells_and_pit_by_pit", out_dir=OUT)


def render_ch3():
    model, slopes, econ, _ = build_copper_model()
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.35, 1.0, 12))
    pb = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(num_phases=3, min_mining_width_m=20.0, min_pushback_width_m=25.0),
        shells=shells,
    )

    # Simple designed pit + slope check on a clean conical shell for crisp geometry illustration.
    nx2, ny2, nz2 = 36, 36, 6
    idx = np.arange(nx2 * ny2 * nz2)
    ix, iy, iz = idx % nx2, (idx // nx2) % ny2, idx // (nx2 * ny2)
    r = np.hypot((ix + 0.5) * 10.0 - 180.0, (iy + 0.5) * 10.0 - 180.0)
    shell = r < 45.0 + 16.0 * iz
    dmodel = {
        "origin": (0.0, 0.0, 0.0),
        "size": (10.0, 10.0, 10.0),
        "count": (nx2, ny2, nz2),
        "columns": {
            "domain": np.ones(idx.size, dtype=np.int32),
            "geotech": np.where(iz < 3, 2, 1).astype(np.int32),
            "density": np.full(idx.size, 2.7),
            "cu": np.where(r < 55.0, 1.1, 0.05),
        },
    }
    dslopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
    ramp = mp.RampRule(exit_point=(180.0, 340.0, 60.0), exit_azimuth_deg=0.0, width_m=18.0, max_gradient=0.10)
    dpit = mp.design_pit(
        dmodel, shell, dslopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=18.0
    )
    rec = dpit.reconcile(dmodel, econ)
    strengths = [
        mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=24.0, cohesion_kpa=85.0, friction_deg=33.0, ru=0.12
        ),
        mp.DomainStrength.mohr_coulomb(
            2, unit_weight_kn_m3=27.0, cohesion_kpa=145.0, friction_deg=38.0, ru=0.08
        ),
    ]
    chk = mp.check_pit_slopes(
        dpit,
        dmodel,
        dslopes,
        strengths,
        domain="geotech",
        params=mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False),
    )
    worst = min(chk.sections, key=lambda s: s.fos_morgenstern_price)

    print("=== CH3 ===")
    print(f"pushbacks={pb}, width_loss_tonnes={pb.width_loss_tonnes:,.0f} t")
    print(
        f"design tonnes={rec.summary['design'][0]:,.0f} t "
        f"(shell {rec.summary['shell'][0]:,.0f}, disc {rec.summary['delta_discretization'][0]:+,.0f}, "
        f"ramp {rec.summary['delta_ramp'][0]:+,.0f})"
    )
    print(
        f"worst slope FoS: Bishop={worst.fos_bishop:.2f}, Spencer={worst.fos_spencer:.2f}, "
        f"MP={worst.fos_morgenstern_price:.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    # Left: designed pit strings + ramp
    t_lbl, c_lbl = "Toe", "Crest"
    for s in dpit.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]])
        if s.kind == "toe":
            ax1.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=1.1, label=t_lbl)
            t_lbl = None
        else:
            ax1.plot(pts[:, 0], pts[:, 1], color=GRAY, lw=0.8, ls="--", label=c_lbl)
            c_lbl = None
    ax1.plot(dpit.ramp["left_x"], dpit.ramp["left_y"], color=HIGHLIGHT, lw=1.8, label="Spiral ramp")
    ax1.plot(dpit.ramp["right_x"], dpit.ramp["right_y"], color=HIGHLIGHT, lw=1.8)
    ax1.set_aspect("equal")
    ax1.set_title("Designed benches and spiral ramp")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )

    # Right: worst slope section with slip circle
    prof = np.asarray(worst.profile_xy)
    slip = np.asarray(worst.critical_slip_xy)
    st = worst.slice_table
    ax2.plot(prof[:, 0], prof[:, 1], color=INK, lw=2.0, label="Pit wall profile")
    ax2.fill_between(prof[:, 0], prof[:, 1], float(slip[:, 1].min()) - 4.0, color=LIGHT, alpha=0.45)
    ax2.axhline(30.0, color=GRAY, lw=1.1, ls="--", label="Weathered | Fresh (z=30 m)")
    for xl, ybl in zip(st["x_left"], st["y_base_left"]):
        xp = float(worst.x_flip - xl) if worst.mirrored else float(xl)
        ytl = float(np.interp(xp, prof[:, 0], prof[:, 1]))
        ax2.plot([xp, xp], [ybl, ytl], color=ACCENT, lw=0.7, alpha=0.65)
    ax2.plot(
        slip[:, 0],
        slip[:, 1],
        color=HIGHLIGHT,
        lw=2.2,
        label=f"Critical slip (MP={worst.fos_morgenstern_price:.2f})",
    )
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("Critical 2D limit-equilibrium section")
    ax2.set_xlabel("Section distance (m)")
    ax2.set_ylabel("Elevation (m)")
    ax2.legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    save(fig, "l03_design_and_slope_check", out_dir=OUT)


def render_ch4():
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
    au = np.where(np.abs(w - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(cy / 7.0) ** 2, 0.4)
    model = {
        "origin": origin,
        "size": size,
        "count": count,
        "columns": {"density": np.full(cx.size, 2.85), "au": au},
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
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
    )
    dev = mp.DevelopmentRules(
        portal_pose=(-160.0, 20.0, 80.0, 90.0), stope_standoff_m=20.0, footwall_drive_offset_m=8.0
    )
    sel, layout, passes = mp.optimize_stopes_with_development(
        fw, rules, pool, graph, dev, econ, model, mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6)
    )

    print("=== CH4 ===")
    print(f"pool={pool}, graph={graph}")
    print(f"selected={len(sel.selected_ids)} stopes, opened levels={sel.opened_levels.tolist()}")
    print(
        f"development={layout.n_segments} headings, {layout.segments['length_m'].sum():.1f} m, clearance={layout.min_stope_clearance_m:.2f} m"
    )
    print(f"pass 0 net=${passes[0].net_value:,.0f} -> pass 1 net=${passes[-1].net_value:,.0f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    st = sel.by_stope
    for row in range(len(st)):
        u0, u1 = float(st["u_start"][row]), float(st["u_end"][row])
        z0 = float(st["level"][row]) * 15.0
        rect = patches.Rectangle((u0, z0), u1 - u0, 15.0, facecolor=ACCENT, alpha=0.75, edgecolor=INK, lw=1.4)
        ax1.add_patch(rect)
        ax1.text(
            0.5 * (u0 + u1),
            z0 + 7.5,
            f"{st['diluted_grade'][row]:.1f} g/t",
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
    for lv_i in range(5):
        ax1.axhline(lv_i * 15.0, color=GRAY, lw=0.7, ls=":")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-2, 62)
    ax1.set_title("Selected stopes in long-section (u vs Z)")
    ax1.set_xlabel("Strike u (m)")
    ax1.set_ylabel("Elevation Z (m)")

    pl = layout.to_polylines().__minetypes__()
    coords, off = pl["coords"], pl["part_offsets"]
    seg = layout.segments
    kind_style = {0: (ACCENT, 2.2, "Decline"), 1: (HIGHLIGHT, 1.8, "Access"), 2: (TEAL, 2.0, "Ore drive")}
    seen: set[int] = set()
    for i in range(layout.n_segments):
        pts = coords[off[i] : off[i + 1]]
        k = int(seg["kind"][i])
        col, lw, lbl = kind_style[k]
        ax2.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl if k not in seen else None)
        seen.add(k)
    ax2.scatter([-160.0], [20.0], color=INK, marker="^", s=70, zorder=6, label="Portal")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("Graded Dubins decline and level accesses (plan)")
    ax2.set_xlabel("X across vein (m)")
    ax2.set_ylabel("Y along strike (m)")
    ax2.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, "l04_stopes_and_decline", out_dir=OUT)


def render_ch5():
    model, slopes, econ, (nx, ny, nz) = build_copper_model(seed=505)
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
    rng = np.random.default_rng(2026)
    n = nx * ny * nz
    n_real = 20
    sims = model["columns"]["cu"][:, None] * rng.lognormal(mean=-0.125, sigma=0.5, size=(n, n_real))
    ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
    etype_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims.mean(axis=1)})
    risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
    qs = [0.2, 0.5, 0.8]
    p_shells = risk.probability_shells(qs)
    frontier = mp.pit_risk_frontier(
        model, graph, econ, grades={"cu": sims}, alpha=0.15, risk_aversions=[0.1, 0.25, 0.5, 0.75, 0.9]
    )
    ftbl = frontier.to_table()
    summary, _ = mp.shell_risk_profile(
        model, econ, np.vstack([p_shells, etype_pit.mask, ev_pit.mask]), grades={"cu": sims}
    )

    print("=== CH5 ===")
    print(
        f"E-type pit blocks={int(etype_pit.mask.sum())}, mean val=${summary['value_mean'][3]:,.0f}, P10=${summary['value_p10'][3]:,.0f}"
    )
    print(
        f"EV pit     blocks={int(ev_pit.mask.sum())}, mean val=${summary['value_mean'][4]:,.0f}, P10=${summary['value_p10'][4]:,.0f}"
    )
    print(
        f"P80 shell  blocks={int(p_shells[2].sum())}, mean val=${summary['value_mean'][2]:,.0f}, P10=${summary['value_p10'][2]:,.0f}"
    )
    print(f"frontier rows={len(ftbl)}, cols={ftbl.column_names}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    iy = ny // 2
    prob_sec = risk.mining_probability.reshape(nz, ny, nx)[:, iy, :]
    x_e, z_e = np.arange(nx + 1) * 10.0, np.arange(nz + 1) * 10.0
    xc, zc = (np.arange(nx) + 0.5) * 10.0, (np.arange(nz) + 0.5) * 10.0
    im = ax1.pcolormesh(x_e, z_e, prob_sec, cmap="cividis", vmin=0.0, vmax=1.0)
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
        colors=["white"],
        linewidths=1.6,
        linestyles="--",
    )
    ax1.plot([], [], color=HIGHLIGHT, lw=2.0, label="EV pit")
    ax1.plot([], [], color="white", lw=1.6, ls="--", label="P80 shell")
    ax1.set_title("Block mining probability across 20 realisations")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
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
