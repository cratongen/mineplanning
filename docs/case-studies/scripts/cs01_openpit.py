"""Case study 1: Open-pit copper deposit from block model to checked walls.

Runs the full open-pit pipeline, asserts engineering invariants, prints verified metrics,
and writes 3 figures to docs/case-studies/images/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples"))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mineplanning as mp
import numpy as np
from common import ACCENT, AMBER, GRAY, HIGHLIGHT, INK, LIGHT, TEAL, save

OUT = Path(__file__).resolve().parents[1] / "images"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Synthetic porphyry copper block model (36 x 36 x 10 blocks of 10 m)
    nx, ny, nz = 36, 36, 10
    n = nx * ny * nz
    rng = np.random.default_rng(202611)
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    cx = (ix + 0.5) * 10.0
    cy = (iy + 0.5) * 10.0

    r2 = ((cx - 180.0) / 72.0) ** 2 + ((cy - 180.0) / 62.0) ** 2
    cu = rng.lognormal(-0.55, 0.30, n) * np.exp(-0.5 * r2) * (0.72 + 0.04 * iz)
    domain = np.where(cx < 180.0, 1, 2).astype(np.int32)
    geotech = np.where(iz >= 6, 1, 2).astype(np.int32)  # weathered above z = 60 m, fresh below

    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (10.0, 10.0, 10.0),
        "count": (nx, ny, nz),
        "columns": {
            "density": np.where(geotech == 1, 2.55, 2.75),
            "cu": cu,
            "domain": domain,
            "geotech": geotech,
        },
        "units": {"density": "t/m3", "cu": "%"},
        "length_unit": "m",
    }

    slopes = mp.SlopeSectorTable(
        [
            mp.SlopeSectorRow(
                1, 0.0, face_angle_deg=68.0, bench_height_m=10.0, berm_width_m=5.5, min_berm_width_m=4.0
            ),
            mp.SlopeSectorRow(
                2, 0.0, face_angle_deg=60.0, bench_height_m=10.0, berm_width_m=7.0, min_berm_width_m=4.5
            ),
        ]
    )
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

    # 2. Precedence graph and nested shells
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=8)
    rfs = np.linspace(0.35, 1.20, 14)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
    assert graph.is_closed(upit.mask)
    for k in range(len(rfs) - 1):
        assert np.all(shells.shells[k].mask <= shells.shells[k + 1].mask)

    print(f"STEP 1-2: {graph}")
    print(
        f"  Ultimate pit (RF=1.0): {int(upit.mask.sum())} blocks, "
        f"ore={upit.ore_tonnes / 1e6:.2f} Mt, waste={upit.waste_tonnes / 1e6:.2f} Mt, "
        f"SR={upit.strip_ratio:.2f}, value=${upit.total_value / 1e6:.2f}M"
    )

    # 3. Width-enforced pushbacks
    pb_shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.35, 1.0, 12))
    pb = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(
            num_phases=3, min_mining_width_m=20.0, min_pushback_width_m=30.0, tonnage_bounds_ratio=(0.45, 2.2)
        ),
        shells=pb_shells,
    )
    val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
    mined = pb.phase_of_block >= 0
    assert np.isclose(pb.by_phase["rock_tonnes"].sum(), val.tonnes[mined].sum(), rtol=1e-9)
    print(f"STEP 3: {pb}")
    for p in range(pb.num_phases):
        print(
            f"  phase {p}: rock={pb.by_phase['rock_tonnes'][p] / 1e6:.2f} Mt, "
            f"ore={pb.by_phase['ore_tonnes'][p] / 1e6:.2f} Mt, "
            f"SR={pb.by_phase['strip_ratio'][p]:.2f}, "
            f"cu={pb.by_phase['grade_cu'][p]:.3f} %, value=${pb.by_phase['value'][p] / 1e6:.2f}M"
        )

    # 4. Parametric pit design with spiral ramp, reconciliation, and waste dump
    design_slopes = mp.SlopeSectorTable(
        [mp.SlopeSectorRow(1, az, 68.0, 10.0, 6.0, 4.0) for az in (45.0, 135.0, 225.0, 315.0)]
    )
    design_model = {
        **model,
        "columns": {**model["columns"], "domain": np.ones(n, dtype=np.int32)},
    }
    ramp = mp.RampRule(
        exit_point=(180.0, 385.0, 100.0),
        exit_azimuth_deg=0.0,
        width_m=18.0,
        max_gradient=0.10,
        min_turn_radius_m=16.0,
    )
    pit = mp.design_pit(
        design_model,
        upit.mask,
        design_slopes,
        ramps=[ramp],
        min_floor_width_m=30.0,
        smoothing_radius_m=20.0,
    )
    assert pit.is_valid, pit.validation
    replayed = mp.replay_pit_design(pit.recipe, design_model, design_slopes)
    assert all(np.array_equal(a.coords, b.coords) for a, b in zip(pit.strings, replayed.strings, strict=True))

    rec = pit.reconcile(design_model, econ)
    by_b, summ = rec.by_bench, rec.summary
    bal = by_b["tonnes_shell"] + by_b["tonnes_delta_discretization"] + by_b["tonnes_delta_ramp"]
    assert np.allclose(bal, by_b["tonnes_design"], rtol=1e-11)
    print(f"STEP 4: {pit}, ramp plan={pit.ramp['chainage_m'][-1]:.0f} m")
    print(
        f"  Reconciliation tonnes: shell={summ['shell'][0] / 1e6:.2f} Mt, "
        f"disc={summ['delta_discretization'][0] / 1e6:+.2f} Mt, "
        f"ramp={summ['delta_ramp'][0] / 1e6:+.2f} Mt, design={summ['design'][0] / 1e6:.2f} Mt"
    )
    print(
        f"  Reconciliation value:  shell=${summ['shell'][4] / 1e6:.2f}M, "
        f"disc=${summ['delta_discretization'][4] / 1e6:+.2f}M, "
        f"ramp=${summ['delta_ramp'][4] / 1e6:+.2f}M, design=${summ['design'][4] / 1e6:.2f}M"
    )

    toe = np.array([[420.0, 40.0, 100.0], [720.0, 40.0, 100.0], [720.0, 300.0, 100.0], [420.0, 300.0, 100.0]])
    dump = mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=8.0)
    print(f"  Waste dump: {dump}")

    # 5. 2D limit-equilibrium slope checks (dry vs tilted water table + acceptance)
    strengths_dry = [
        mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=110.0, friction_deg=34.0),
        mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=180.0, friction_deg=39.0),
    ]
    uncertainty = [
        mp.StrengthUncertainty(
            1,
            cohesion_mean=110.0,
            cohesion_sd=22.0,
            friction_mean_deg=34.0,
            friction_sd_deg=2.5,
            rho_c_phi=-0.3,
        ),
        mp.StrengthUncertainty(
            2, cohesion_mean=180.0, cohesion_sd=30.0, friction_mean_deg=39.0, friction_sd_deg=2.0
        ),
    ]
    acceptance = [mp.SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05, source="study criteria")]
    params = mp.SlopeCheckParams(
        search_counts=(8, 8, 6), non_circular=False, mc_n0=800, mc_n_max=2000, seed=7
    )
    chk_dry = mp.check_pit_slopes(
        pit,
        design_model,
        design_slopes,
        strengths_dry,
        domain="geotech",
        params=params,
        uncertainty=uncertainty,
        acceptance=acceptance,
    )

    def water_z(x, y):
        return 60.0 + 0.03 * (x - 180.0)

    w_corners = np.array([[x, y, water_z(x, y)] for y in (-400.0, 800.0) for x in (-400.0, 800.0)])
    water = {"kind": "mesh", "coords": w_corners, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}
    chk_wet = mp.check_pit_slopes(
        pit,
        design_model,
        design_slopes,
        strengths_dry,
        domain="geotech",
        params=params,
        uncertainty=uncertainty,
        acceptance=acceptance,
        phreatic_surface=water,
    )
    worst_wet = min(chk_wet.sections, key=lambda s: s.fos_morgenstern_price)
    st = worst_wet.slice_table
    a = np.radians(st["alpha_deg"])
    fy = st["normal_kn"] * np.cos(a) + st["shear_kn"] * np.sin(a)
    dx = st["x_left_kn"] - st["x_right_kn"]
    assert np.allclose(dx + fy, st["weight_kn"], rtol=1e-10, atol=1e-8)

    print("STEP 5: Slope checks (overall scale, dry vs water table):")
    ov_dry = np.asarray(chk_dry.by_sector["overall"], dtype=bool)
    ov_wet = np.asarray(chk_wet.by_sector["overall"], dtype=bool)
    for k in np.flatnonzero(ov_dry):
        print(
            f"  sector {int(chk_dry.by_sector['sector'][k])} (overall): "
            f"dry MP={chk_dry.by_sector['fos_morgenstern_price'][k]:.2f} (pass={bool(chk_dry.by_sector['passes'][k])}), "
            f"wet MP={chk_wet.by_sector['fos_morgenstern_price'][k]:.2f} (PoF={chk_wet.by_sector['pof'][k]:.4f}, pass={bool(chk_wet.by_sector['passes'][k])})"
        )

    # --- Figure 1: Nested shells cross-section + pushbacks in plan ---
    iy_mid = ny // 2
    cu_sec = cu.reshape(nz, ny, nx)[:, iy_mid, :]
    x_e, y_e, z_e = np.arange(nx + 1) * 10.0, np.arange(ny + 1) * 10.0, np.arange(nz + 1) * 10.0
    xc, zc = (np.arange(nx) + 0.5) * 10.0, (np.arange(nz) + 0.5) * 10.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    im1 = ax1.pcolormesh(x_e, z_e, cu_sec, cmap="cividis", vmin=0.0, vmax=1.0)
    for k, col, lw, ls in ((2, "white", 1.7, "--"), (6, TEAL, 1.7, "-."), (10, HIGHLIGHT, 2.2, "-")):
        m = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
        if m.any():
            ax1.contour(xc, zc, m, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.axvline(180.0, color=AMBER, lw=1.2, ls=":", label="Dom 1 | Dom 2")
    ax1.set_title("Nested shells across domains (section y = 185 m)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im1, ax=ax1, label="Cu (%)")

    phase_3d = pb.phase_of_block.reshape(nz, ny, nx)
    cmap_pb = mcolors.ListedColormap([LIGHT, ACCENT, TEAL, HIGHLIGHT])
    norm_pb = mcolors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap_pb.N)
    im2 = ax2.pcolormesh(x_e, y_e, phase_3d[7, :, :], cmap=cmap_pb, norm=norm_pb)
    ax2.set_aspect("equal")
    ax2.set_title("Width-enforced pushbacks in plan (bench z = 70 m)")
    ax2.set_xlabel("Easting (m)")
    ax2.set_ylabel("Northing (m)")
    cbar2 = fig.colorbar(im2, ax=ax2, ticks=[-1, 0, 1, 2])
    cbar2.ax.set_yticklabels(["Outside", "Phase 0", "Phase 1", "Phase 2"])
    fig.tight_layout()
    save(fig, "cs01_shells_and_pushbacks", out_dir=OUT)

    # --- Figure 2: Designed pit + bench reconciliation ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    t_lbl, c_lbl = "Toe", "Crest"
    for s in pit.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]])
        if s.kind == "toe":
            ax1.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=1.0, label=t_lbl)
            t_lbl = None
        else:
            ax1.plot(pts[:, 0], pts[:, 1], color=GRAY, lw=0.8, ls="--", label=c_lbl)
            c_lbl = None
    ax1.plot(pit.ramp["left_x"], pit.ramp["left_y"], color=HIGHLIGHT, lw=1.8, label="Spiral ramp")
    ax1.plot(pit.ramp["right_x"], pit.ramp["right_y"], color=HIGHLIGHT, lw=1.8)
    ax1.set_aspect("equal")
    ax1.set_title("Designed pit bench strings and 18 m spiral ramp")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )

    benches = np.arange(len(by_b))
    w_bar = 0.28
    ax2.bar(benches - w_bar, by_b["tonnes_shell"] / 1e6, width=w_bar, color=GRAY, label="Shell")
    ax2.bar(benches, by_b["tonnes_design"] / 1e6, width=w_bar, color=ACCENT, label="Design")
    ax2.bar(
        benches + w_bar, by_b["tonnes_delta_ramp"] / 1e6, width=w_bar, color=HIGHLIGHT, label="Ramp delta"
    )
    ax2.set_xticks(benches)
    ax2.set_xticklabels([f"B{b}" for b in benches])
    ax2.set_title("Shell-to-design tonnage reconciliation by bench")
    ax2.set_xlabel("Bench (bottom to top)")
    ax2.set_ylabel("Rock tonnage (Mt)")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "cs01_design_and_reconciliation", out_dir=OUT)

    # --- Figure 3: Worst wet slope section + dry vs wet sector FoS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    prof = np.asarray(worst_wet.profile_xy)
    slip = np.asarray(worst_wet.critical_slip_xy)
    ax1.plot(prof[:, 0], prof[:, 1], color=INK, lw=2.0, label="Pit wall")
    ax1.fill_between(prof[:, 0], prof[:, 1], float(slip[:, 1].min()) - 5.0, color=LIGHT, alpha=0.45)
    ax1.axhline(60.0, color=GRAY, lw=1.1, ls="--", label="Weathered | Fresh (z=60 m)")
    for xl, ybl in zip(st["x_left"], st["y_base_left"]):
        xp = float(worst_wet.x_flip - xl) if worst_wet.mirrored else float(xl)
        ytl = float(np.interp(xp, prof[:, 0], prof[:, 1]))
        ax1.plot([xp, xp], [ybl, ytl], color=ACCENT, lw=0.65, alpha=0.65)
    ax1.plot(
        slip[:, 0],
        slip[:, 1],
        color=HIGHLIGHT,
        lw=2.2,
        label=f"Critical slip (MP={worst_wet.fos_morgenstern_price:.2f})",
    )
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title(f"Worst wet section (sector {worst_wet.sector}, phreatic surface)")
    ax1.set_xlabel("Section distance (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(loc="lower right", fontsize=7.6)

    dry_fos = chk_dry.by_sector["fos_morgenstern_price"][ov_dry]
    wet_fos = chk_wet.by_sector["fos_morgenstern_price"][ov_wet]
    sec_ids = chk_dry.by_sector["sector"][ov_dry]
    secs = np.arange(len(sec_ids))
    ax2.bar(secs - 0.17, dry_fos, width=0.34, color=ACCENT, label="Dry wall (MP)")
    ax2.bar(secs + 0.17, wet_fos, width=0.34, color=TEAL, label="Water table (MP)")
    ax2.axhline(1.30, color=HIGHLIGHT, lw=1.6, ls="--", label="Acceptance FoS = 1.30")
    ax2.set_xticks(secs)
    ax2.set_xticklabels([f"Sector {int(s)}" for s in sec_ids])
    ax2.set_ylim(0.0, 2.45)
    ax2.set_title("Overall wall FoS by sector: dry vs phreatic surface")
    ax2.set_ylabel("Morgenstern-Price FoS")
    ax2.legend(
        loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    fig.tight_layout()
    save(fig, "cs01_slope_stability", out_dir=OUT)


if __name__ == "__main__":
    main()
