"""Case study 3: Geological uncertainty, risk frontiers, and stochastic reserves.

Compares deterministic vs multi-realisation open-pit shells (EV pit, probability shells,
pit_risk_frontier) and underground CVaR stope selection (union pool, Pareto frontier,
destination recourse, and per-level realisation inventory).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples"))

import matplotlib.pyplot as plt
import mineplanning as mp
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, TEAL, save

OUT = Path(__file__).resolve().parents[1] / "images"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    # =========================================================================
    # PART A: Open-pit geological uncertainty across 20 realisations
    # =========================================================================
    nx, ny, nz = 24, 24, 10
    n = nx * ny * nz
    rng = np.random.default_rng(202633)
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    r2 = ((ix - 11.5) / 6.0) ** 2 + ((iy - 11.5) / 6.0) ** 2
    base_cu = rng.lognormal(-0.85, 0.42, n) * np.exp(-0.5 * r2) * (1.0 + 0.1 * (nz - 1 - iz))

    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (10.0, 10.0, 10.0),
        "count": (nx, ny, nz),
        "columns": {"density": np.full(n, 2.75), "cu": base_cu, "domain": np.ones(n, dtype=np.int32)},
        "units": {"density": "t/m3", "cu": "%"},
        "length_unit": "m",
    }
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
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

    n_real = 20
    # Correlated spatial swings (quadrant + bench multipliers) plus local lognormal noise
    quad = (ix >= nx // 2).astype(int) + 2 * (iy >= ny // 2).astype(int)
    q_factor = rng.lognormal(mean=-0.06, sigma=0.35, size=(4, n_real))
    local = rng.lognormal(mean=-0.04, sigma=0.28, size=(n, n_real))
    sims_cu = base_cu[:, None] * q_factor[quad] * local

    etype_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims_cu.mean(axis=1)})
    ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims_cu})
    rpits = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims_cu})
    qs = [0.2, 0.5, 0.8]
    p_shells = rpits.probability_shells(qs)
    for j, sh in enumerate(p_shells):
        assert graph.is_closed(sh)
        if j:
            assert np.all(sh <= p_shells[j - 1])

    pfront = mp.pit_risk_frontier(
        model,
        graph,
        econ,
        grades={"cu": sims_cu},
        alpha=0.15,
        risk_aversions=[0.1, 0.3, 0.6, 1.0, 1.8, 3.0],
    )
    ftbl = pfront.to_table()
    psumm, _ = mp.shell_risk_profile(
        model, econ, np.vstack([p_shells, etype_pit.mask, ev_pit.mask]), grades={"cu": sims_cu}, alpha=0.15
    )
    shell_cvars = np.asarray(psumm["value_cvar"], dtype=float)

    print("PART A: Open-pit stochastic shells (20 realisations):")
    for k, name in enumerate(["P20", "P50", "P80", "E-type", "EV pit"]):
        print(
            f"  {name:6s}: {int(psumm['blocks'][k]):4d} blocks, "
            f"mean=${psumm['value_mean'][k] / 1e6:.2f}M, CVaR15=${shell_cvars[k] / 1e6:.2f}M, "
            f"P10=${psumm['value_p10'][k] / 1e6:.2f}M, P90=${psumm['value_p90'][k] / 1e6:.2f}M"
        )
    print(
        f"  pit_risk_frontier points={len(ftbl)}, EV range=${ftbl['expected_value'].min() / 1e6:.2f}M..${ftbl['expected_value'].max() / 1e6:.2f}M, CVaR range=${ftbl['cvar'].min() / 1e6:.2f}M..${ftbl['cvar'].max() / 1e6:.2f}M"
    )

    # =========================================================================
    # PART B: Underground stope CVaR, union pool, recourse, and level risk
    # =========================================================================
    dip_deg = 76.0
    origin = np.array([-20.0, 0.0, -5.0])
    size = np.array([1.0, 2.0, 5.0])
    count = np.array([52, 20, 14])
    ux, uy, uz = count
    uiz, uiy, uix = np.meshgrid(np.arange(uz), np.arange(uy), np.arange(ux), indexing="ij")
    ucx = origin[0] + (uix.ravel() + 0.5) * size[0]
    ucy = origin[1] + (uiy.ravel() + 0.5) * size[1]
    ucz = origin[2] + (uiz.ravel() + 0.5) * size[2]
    uw = ucx + ucz / np.tan(np.radians(dip_deg))
    udens = np.full(ucx.size, 2.85)
    uau = np.where(np.abs(uw - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(ucy / 7.0) ** 2, 0.4)
    umodel = {
        "origin": origin,
        "size": size,
        "count": count,
        "columns": {"density": udens, "au": uau},
        "units": {"density": "t/m3", "au": "g/t"},
        "length_unit": "m",
    }
    fw = mp.StopeFramework.planar(
        umodel,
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
    uecon = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill",
                grade_attr="au",
                price=60.0,
                recovery=0.92,
                mining_cost_per_t=45.0,
                processing_cost_per_t=25.0,
            ),
        ]
    )
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
    exact = mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0)

    rng_u = np.random.default_rng(42)
    section = uiy.ravel()
    factor = rng_u.lognormal(mean=-0.08, sigma=0.4, size=(uy, n_real))
    sims_au = uau[:, None] * factor[section]

    pool_e = mp.generate_stope_candidates(fw, rules, uecon, umodel)
    p10_g, p90_g = np.percentile(sims_au, [10.0, 90.0], axis=1)
    union = mp.union_stope_pools(
        [pool_e] + [mp.generate_stope_candidates(fw, rules, uecon, umodel, {"au": q}) for q in (p10_g, p90_g)]
    )
    g_e = mp.build_pillar_conflicts(fw, rules, pool_e, pillars)
    g_u = mp.build_pillar_conflicts(fw, rules, union, pillars)

    front_e = mp.stope_cvar_frontier(fw, rules, pool_e, g_e, uecon, umodel, {"au": sims_au}, mip=exact)
    front_u = mp.stope_cvar_frontier(fw, rules, union, g_u, uecon, umodel, {"au": sims_au}, mip=exact)
    assert all(
        a.cvar < b.cvar and a.expected_value > b.expected_value for a, b in itertools.pairwise(front_e)
    )

    benders = mp.select_stopes_cvar(
        fw,
        rules,
        pool_e,
        g_e,
        uecon,
        umodel,
        {"au": sims_au},
        lambda_ev=0.0,
        alpha=0.10,
        method="benders",
        mip=exact,
    )
    assert abs(benders.cvar - front_e[-1].cvar) <= 1e-6 * abs(front_e[-1].cvar)

    # Recourse comparison on lean price
    lean = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=20.0),
            mp.Destination(
                "mill",
                grade_attr="au",
                price=60.0,
                recovery=0.92,
                mining_cost_per_t=20.0,
                processing_cost_per_t=50.0,
            ),
        ]
    ).with_revenue_factor(0.30)
    lean_rules = mp.StopeRules(
        length_m=(6.0, 12.0),
        true_width_m=(3.0, 10.0),
        skins_m=(0.5, 0.5, 0.3, 0.3),
        cutoff_grade=4.2,
        grade_attr="au",
    )
    lean_pool = mp.union_stope_pools(
        [mp.generate_stope_candidates(fw, lean_rules, lean, umodel, {"au": q}) for q in (uau, p90_g)]
    )
    lean_g = mp.build_pillar_conflicts(fw, lean_rules, lean_pool, pillars)
    recourse_res = {}
    for rec_mode in ("always_mill", "cutoff_waste", "best_destination"):
        recourse_res[rec_mode] = mp.select_stopes_cvar(
            fw,
            lean_rules,
            lean_pool,
            lean_g,
            lean,
            umodel,
            {"au": sims_au},
            lambda_ev=0.0,
            alpha=0.10,
            recourse=rec_mode,
            mip=exact,
        )

    # Per-realisation inventory and cross-evaluation on equal level-cost footing
    costs = {0: 2.0e4, 1: 2.0e4, 2: 2.0e4, 3: 2.0e4}
    rstopes = mp.solve_realisation_stopes(
        fw, rules, pillars, uecon, umodel, {"au": sims_au}, level_opening_costs=costs, mip=exact
    )
    cross = mp.stope_risk_profile(rstopes, uecon, umodel, {"au": sims_au})
    ev_sel_costed = mp.select_stopes_cvar(
        fw,
        rules,
        pool_e,
        g_e,
        uecon,
        umodel,
        {"au": sims_au},
        level_opening_costs=costs,
        lambda_ev=1.0,
        alpha=0.10,
        mip=exact,
    )
    max_cvar_costed = mp.select_stopes_cvar(
        fw,
        rules,
        pool_e,
        g_e,
        uecon,
        umodel,
        {"au": sims_au},
        level_opening_costs=costs,
        lambda_ev=0.0,
        alpha=0.10,
        mip=exact,
    )
    ev_mean = float(
        mp.stope_risk_profile(ev_sel_costed, uecon, umodel, {"au": sims_au}).summary["value_mean"][0]
    )
    max_cvar_mean = float(
        mp.stope_risk_profile(max_cvar_costed, uecon, umodel, {"au": sims_au}).summary["value_mean"][0]
    )

    print("PART B: Underground CVaR, recourse, and inventory:")
    print(
        f"  E-type pool ({len(pool_e.viable_candidates)} shapes): E=${front_e[0].expected_value:,.0f} (CVaR=${front_e[0].cvar:,.0f}) -> max-CVaR=${front_e[-1].cvar:,.0f} (E=${front_e[-1].expected_value:,.0f})"
    )
    print(
        f"  Union pool  ({len(union.viable_candidates)} shapes): E=${front_u[0].expected_value:,.0f} (CVaR=${front_u[0].cvar:,.0f}) -> max-CVaR=${front_u[-1].cvar:,.0f} (E=${front_u[-1].expected_value:,.0f})"
    )
    for mode, r in recourse_res.items():
        print(
            f"  recourse {mode:16s}: E=${r.expected_value:,.0f}, CVaR=${r.cvar:,.0f}, mean waste={r.scenario_waste_tonnes.mean():.1f} t"
        )
    print(
        f"  Single-realisation layouts ensemble mean (with $20k/level): ${cross.summary['value_mean'].min():,.0f} to ${cross.summary['value_mean'].max():,.0f} (EV layout ${ev_mean:,.0f}, Max-CVaR layout ${max_cvar_mean:,.0f})"
    )

    # --- Figure 1: Open-pit probability section + risk frontier ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    iy_mid = ny // 2
    prob_sec = rpits.mining_probability.reshape(nz, ny, nx)[:, iy_mid, :]
    x_e, z_e = np.arange(nx + 1) * 10.0, np.arange(nz + 1) * 10.0
    xc, zc = (np.arange(nx) + 0.5) * 10.0, (np.arange(nz) + 0.5) * 10.0
    im = ax1.pcolormesh(x_e, z_e, prob_sec, cmap="cividis", vmin=0.0, vmax=1.0)
    ax1.contour(
        xc,
        zc,
        ev_pit.mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float),
        levels=[0.5],
        colors=[HIGHLIGHT],
        linewidths=2.0,
    )
    ax1.contour(
        xc,
        zc,
        p_shells[2].reshape(nz, ny, nx)[:, iy_mid, :].astype(float),
        levels=[0.5],
        colors=[INK],
        linewidths=1.8,
        linestyles="--",
    )
    ax1.plot([], [], color=HIGHLIGHT, lw=2.0, label="EV pit")
    ax1.plot([], [], color=INK, lw=1.8, ls="--", label="P80 shell")
    ax1.set_title("Open-pit mining probability (section y = 125 m)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im, ax=ax1, label="Mining probability")

    nz_mask = np.asarray(ftbl["blocks"]) > 0
    ax2.plot(
        ftbl["cvar"][nz_mask] / 1e6,
        ftbl["expected_value"][nz_mask] / 1e6,
        color=ACCENT,
        marker="o",
        lw=2.0,
        label="pit_risk_frontier (non-empty)",
    )
    ax2.scatter(
        [shell_cvars[4] / 1e6],
        [psumm["value_mean"][4] / 1e6],
        color=HIGHLIGHT,
        s=75,
        zorder=5,
        label="EV pit",
    )
    ax2.scatter(
        [shell_cvars[3] / 1e6],
        [psumm["value_mean"][3] / 1e6],
        color=GRAY,
        marker="s",
        s=65,
        zorder=5,
        label="E-type pit",
    )
    ax2.scatter(
        [shell_cvars[2] / 1e6],
        [psumm["value_mean"][2] / 1e6],
        color=TEAL,
        marker="D",
        s=60,
        zorder=5,
        label="P80 shell",
    )
    ax2.set_title("Open-pit expected value vs CVaR (alpha = 15%)")
    ax2.set_xlabel("CVaR at alpha = 15% (M$)")
    ax2.set_ylabel("Expected value (M$)")
    ax2.legend(loc="lower left", fontsize=7.8)
    fig.tight_layout()
    save(fig, "cs03_openpit_risk_frontier", out_dir=OUT)

    # --- Figure 2: Stope CVaR frontier (E-type vs Union pool) + Recourse comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    ax1.plot(
        [p.cvar / 1e6 for p in front_e],
        [p.expected_value / 1e6 for p in front_e],
        color=ACCENT,
        marker="o",
        lw=2.0,
        label="E-type candidate pool",
    )
    ax1.plot(
        [p.cvar / 1e6 for p in front_u],
        [p.expected_value / 1e6 for p in front_u],
        color=HIGHLIGHT,
        marker="s",
        lw=2.0,
        ls="--",
        label="Union pool (E-type + P10 + P90)",
    )
    ax1.set_title("Underground stope CVaR vs expected value frontier")
    ax1.set_xlabel("CVaR at alpha = 10% (M$)")
    ax1.set_ylabel("Expected value (M$)")
    ax1.legend(loc="lower left", fontsize=8)

    modes = list(recourse_res.keys())
    xpos = np.arange(len(modes))
    evs = [recourse_res[m].expected_value / 1e3 for m in modes]
    cvars = [recourse_res[m].cvar / 1e3 for m in modes]
    ax2.bar(xpos - 0.17, evs, width=0.34, color=ACCENT, label="Expected value (k$)")
    ax2.bar(xpos + 0.17, cvars, width=0.34, color=TEAL, label="CVaR (k$)")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(["always_mill", "cutoff_waste", "best_dest."])
    ax2.set_title("Grade-control destination recourse (lean price)")
    ax2.set_ylabel("Value (k$)")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "cs03_stope_cvar_and_recourse", out_dir=OUT)

    # --- Figure 3: Per-level inventory quantiles + cross-evaluation histogram ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7))
    lv = rstopes.level_summary
    lvs = lv["level"]
    ax1.vlines(
        lvs,
        lv["diluted_tonnes_p10"] / 1e3,
        lv["diluted_tonnes_p90"] / 1e3,
        color=ACCENT,
        lw=5.0,
        alpha=0.45,
        label="P10 to P90",
    )
    ax1.scatter(lvs, lv["diluted_tonnes_p50"] / 1e3, color=INK, s=48, zorder=4, label="P50")
    ax1.scatter(
        lvs, lv["diluted_tonnes_mean"] / 1e3, color=HIGHLIGHT, marker="D", s=48, zorder=5, label="Mean"
    )
    ax1.set_xticks(lvs)
    ax1.set_xticklabels([f"Level {int(k)}" for k in lvs])
    ax1.set_title("Per-level diluted tonnage quantiles (20 realisations)")
    ax1.set_ylabel("Diluted tonnes (kt)")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.hist(
        cross.summary["value_mean"] / 1e6,
        bins=8,
        color=ACCENT,
        alpha=0.65,
        edgecolor=INK,
        lw=0.7,
        label="Single-realisation layouts",
    )
    ax2.axvline(ev_mean / 1e6, color=HIGHLIGHT, lw=2.2, ls="--", label=f"EV layout (${ev_mean / 1e6:.2f}M)")
    ax2.axvline(
        max_cvar_mean / 1e6,
        color=TEAL,
        lw=2.0,
        ls=":",
        label=f"Max-CVaR layout (${max_cvar_mean / 1e6:.2f}M)",
    )
    ax2.set_title("Ensemble mean value of single-realisation layouts")
    ax2.set_xlabel("Mean value across 20 realisations (M$)")
    ax2.set_ylabel("Count of layouts")
    ax2.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    save(fig, "cs03_level_inventory_and_cross_eval", out_dir=OUT)


if __name__ == "__main__":
    main()
