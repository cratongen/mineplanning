"""Case study 1: Cordillera Cu-Au porphyry open pit from block model to checked walls.

Runs the full open-pit pipeline on mp.datasets.porphyry_cu_au(scale="standard"), asserts
engineering invariants, prints verified metrics, and writes 3 figures to
docs/case-studies/images/.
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
    # 1. Load Cordillera Porphyry Cu-Au deposit (56 x 56 x 18 blocks of 15 m, real 3D terrain)
    bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="standard")
    model = bundle["model"]
    slopes = bundle["slopes"]
    design_slopes = bundle["design_slopes"]
    econ = bundle["econ"]
    topo = bundle["topography"]
    water = bundle["phreatic_surface"]
    ramp = bundle["ramp"]
    nx, ny, nz = model["count"]
    dx, dy, dz = model["size"]
    x0, y0, z0 = model["origin"]
    n = nx * ny * nz

    # 2. Anisotropic multi-domain slope precedence & warm-started nested shells
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
    rfs = np.linspace(0.30, 1.20, 19)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
    assert graph.is_closed(upit.mask)
    for k in range(len(rfs) - 1):
        assert np.all(shells.shells[k].mask <= shells.shells[k + 1].mask)

    print(f"STEP 1-2: {graph} ({bundle['meta']['n_rock_blocks']} rock blocks)")
    print(
        f"  Ultimate pit (RF=1.0): {int(upit.mask.sum())} blocks, "
        f"ore={upit.ore_tonnes / 1e6:.2f} Mt, waste={upit.waste_tonnes / 1e6:.2f} Mt, "
        f"SR={upit.strip_ratio:.2f}, value=${upit.total_value / 1e6:.2f}M"
    )

    # 3. Width-enforced pushbacks (3 phases, 30 m starter floor, 22 m cutback width)
    pb_rfs = np.linspace(0.25, 1.0, 16)
    pb_shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=pb_rfs, warm_start=True)
    pb = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(
            num_phases=3,
            min_mining_width_m=30.0,
            min_pushback_width_m=22.0,
            tonnage_bounds_ratio=(0.35, 2.2),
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
    print(f"  width loss: {pb.width_loss_tonnes / 1e6:.2f} Mt, ${pb.width_loss_value / 1e6:.2f}M")

    # 4. Parametric pit design under 3D topography with 28 m spiral ramp + reconciliation + waste dump
    design_model = {
        **model,
        "columns": {**model["columns"], "domain": np.ones(n, dtype=np.int32)},
    }
    pit = mp.design_pit(
        design_model,
        upit.mask,
        design_slopes,
        ramps=[ramp],
        min_floor_width_m=60.0,
        smoothing_radius_m=30.0,
        topography=topo,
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

    dump = mp.design_dump(bundle["dump_toe"], repose_angle_deg=37.0, lift_height_m=15.0, berm_setback_m=10.0)
    print(f"  Waste dump: {dump} ({dump.volume_m3 / 1e6:.2f} Mm3 loose capacity)")

    # 5. 2D limit-equilibrium slope checks across 4 geotechnical domains: dry vs groundwater table
    params = mp.SlopeCheckParams(
        search_counts=(8, 8, 6), non_circular=False, mc_n0=800, mc_n_max=2000, seed=7
    )
    chk_dry = mp.check_pit_slopes(
        pit,
        design_model,
        design_slopes,
        bundle["strengths"],
        domain="geotech",
        params=params,
        uncertainty=bundle["uncertainty"],
        acceptance=bundle["acceptance"],
    )
    chk_wet = mp.check_pit_slopes(
        pit,
        design_model,
        design_slopes,
        bundle["strengths"],
        domain="geotech",
        params=params,
        uncertainty=bundle["uncertainty"],
        acceptance=bundle["acceptance"],
        phreatic_surface=water,
    )

    worst_wet = min(chk_wet.sections, key=lambda s: s.fos_morgenstern_price)
    st = worst_wet.slice_table
    a = np.radians(st["alpha_deg"])
    fy = st["normal_kn"] * np.cos(a) + st["shear_kn"] * np.sin(a)
    dx_f = st["x_left_kn"] - st["x_right_kn"]
    assert np.allclose(dx_f + fy, st["weight_kn"], rtol=1e-10, atol=1e-8)

    ov_dry = np.asarray(chk_dry.by_sector["overall"], dtype=bool)
    ov_wet = np.asarray(chk_wet.by_sector["overall"], dtype=bool)
    dry_by_sec = {
        int(chk_dry.by_sector["sector"][k]): (
            float(chk_dry.by_sector["fos_morgenstern_price"][k]),
            bool(chk_dry.by_sector["passes"][k]),
        )
        for k in np.flatnonzero(ov_dry)
    }
    wet_by_sec = {
        int(chk_wet.by_sector["sector"][k]): (
            float(chk_wet.by_sector["fos_morgenstern_price"][k]),
            float(chk_wet.by_sector["pof"][k]),
            bool(chk_wet.by_sector["passes"][k]),
        )
        for k in np.flatnonzero(ov_wet)
    }
    print("STEP 5: Slope checks (overall scale, dry vs undepressurized phreatic surface):")
    for sid in sorted(dry_by_sec):
        df, dp = dry_by_sec[sid]
        wf, wpof, wp = wet_by_sec[sid]
        print(f"  sector {sid}: dry MP={df:.2f} (pass={dp}), wet MP={wf:.2f} (PoF={wpof:.4f}, pass={wp})")

    # --- Figure 1: E-W section with topography, weathering & nested shells + plan pushbacks ---
    iy_mid = ny // 2
    cu_3d = model["columns"]["cu"].reshape(nz, ny, nx)
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    cu_sec = np.where(w_3d[:, iy_mid, :] == 0, np.nan, cu_3d[:, iy_mid, :])
    x_e = x0 + np.arange(nx + 1) * dx - x0  # local easting offset from 512,000 m E
    y_e = y0 + np.arange(ny + 1) * dy - y0  # local northing offset from 7,418,000 m N
    z_e = z0 + np.arange(nz + 1) * dz
    xc = (np.arange(nx) + 0.5) * dx
    zc = z0 + (np.arange(nz) + 0.5) * dz

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    cmap_cu = plt.get_cmap("cividis").copy()
    cmap_cu.set_bad("#F7F7F7")
    im1 = ax1.pcolormesh(x_e, z_e, cu_sec, cmap=cmap_cu, vmin=0.0, vmax=1.2)
    # Mark supergene/hypogene contact and east shear boundary
    ax1.contour(
        xc,
        zc,
        (w_3d[:, iy_mid, :] >= 2).astype(float),
        levels=[0.5],
        colors=[INK],
        linewidths=1.0,
        linestyles=":",
    )
    ax1.plot([], [], color=INK, lw=1.0, ls=":", label="Base of leached cap")
    for rf_target, col, lw, ls in (
        (0.50, "white", 1.8, "--"),
        (0.70, TEAL, 1.8, "-."),
        (1.00, HIGHLIGHT, 2.2, "-"),
    ):
        k = int(np.argmin(np.abs(rfs - rf_target)))
        m_sec = shells.shells[k].mask.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
        if m_sec.any():
            ax1.contour(xc, zc, m_sec, levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
            ax1.plot([], [], color=col, lw=lw, ls=ls, label=f"RF {rfs[k]:.2f}")
    ax1.axvline(0.5 * nx * dx + 45.0, color=AMBER, lw=1.2, ls="--", label="East shear fault")
    ax1.set_title("Cordillera porphyry section (local E, y = +420 m)")
    ax1.set_xlabel("Local Easting from 512,000 m E (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    fig.colorbar(im1, ax=ax1, label="Cu (%)")

    phase_3d = pb.phase_of_block.reshape(nz, ny, nx)
    iz_plan = nz - 6  # bench ~2390 m RL inside supergene/upper hypogene
    z_plan = z0 + iz_plan * dz
    cmap_pb = mcolors.ListedColormap([LIGHT, ACCENT, TEAL, HIGHLIGHT])
    norm_pb = mcolors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap_pb.N)
    im2 = ax2.pcolormesh(x_e, y_e, phase_3d[iz_plan, :, :], cmap=cmap_pb, norm=norm_pb)
    ax2.set_aspect("equal")
    ax2.set_title(f"Width-enforced pushbacks in plan ({z_plan:.0f} m RL bench)")
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Local Northing (m)")
    cbar2 = fig.colorbar(im2, ax=ax2, ticks=[-1, 0, 1, 2])
    cbar2.ax.set_yticklabels(["Outside", "Phase 0", "Phase 1", "Phase 2"])
    fig.tight_layout()
    save(fig, "cs01_shells_and_pushbacks", out_dir=OUT)

    # --- Figure 2: Designed pit under 3D topography + bench reconciliation ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    t_lbl, c_lbl = "Toe", "Crest"
    for s in pit.strings:
        pts = np.vstack([s.coords[:, :2], s.coords[0, :2]]) - np.array([x0, y0])
        if s.kind == "toe":
            ax1.plot(pts[:, 0], pts[:, 1], color=ACCENT, lw=0.85, label=t_lbl)
            t_lbl = None
        else:
            ax1.plot(pts[:, 0], pts[:, 1], color=GRAY, lw=0.65, ls="--", label=c_lbl)
            c_lbl = None
    ax1.plot(
        pit.ramp["left_x"] - x0, pit.ramp["left_y"] - y0, color=HIGHLIGHT, lw=1.8, label="28 m spiral ramp"
    )
    ax1.plot(pit.ramp["right_x"] - x0, pit.ramp["right_y"] - y0, color=HIGHLIGHT, lw=1.8)
    if pit.daylight:
        dl = pit.daylight[0][:, :2] - np.array([x0, y0])
        ax1.plot(dl[:, 0], dl[:, 1], color=TEAL, lw=1.8, label="Topography daylight")
    ax1.set_aspect("equal")
    ax1.set_title("Designed pit (17 benches, 28 m ramp, 3D terrain)")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Local Northing (m)")
    ax1.legend(
        loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )

    benches = np.arange(len(by_b))
    w_bar = 0.28
    ax2.bar(benches - w_bar, by_b["tonnes_shell"] / 1e6, width=w_bar, color=GRAY, label="Shell")
    ax2.bar(benches, by_b["tonnes_design"] / 1e6, width=w_bar, color=ACCENT, label="Design")
    ax2.bar(
        benches + w_bar, by_b["tonnes_delta_ramp"] / 1e6, width=w_bar, color=HIGHLIGHT, label="Ramp delta"
    )
    ax2.set_xticks(benches[::2])
    ax2.set_xticklabels([f"{int(z0 + b * dz)}" for b in benches[::2]], rotation=35, ha="right", fontsize=7.5)
    ax2.set_title("Shell-to-design tonnage reconciliation by bench")
    ax2.set_xlabel("Bench toe elevation (m RL)")
    ax2.set_ylabel("Rock tonnage (Mt)")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "cs01_design_and_reconciliation", out_dir=OUT)

    # --- Figure 3: Worst wet slope section + dry vs wet sector FoS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    prof = np.asarray(worst_wet.profile_xy)
    slip = np.asarray(worst_wet.critical_slip_xy)
    ax1.plot(prof[:, 0], prof[:, 1], color=INK, lw=2.0, label="Pit wall + terrain")
    ax1.fill_between(prof[:, 0], prof[:, 1], float(slip[:, 1].min()) - 12.0, color=LIGHT, alpha=0.45)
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
    ax1.set_title(f"Critical wet section (sector {worst_wet.sector}, ~220 m wall)")
    ax1.set_xlabel("Section distance (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(loc="lower right", fontsize=7.6)

    sec_ids = sorted(dry_by_sec)
    dry_fos = [dry_by_sec[s][0] for s in sec_ids]
    wet_fos = [wet_by_sec[s][0] for s in sec_ids]
    secs = np.arange(len(sec_ids))
    ax2.bar(secs - 0.17, dry_fos, width=0.34, color=ACCENT, label="Dry wall (MP)")
    ax2.bar(secs + 0.17, wet_fos, width=0.34, color=TEAL, label="Undepressurized water table (MP)")
    ax2.axhline(1.30, color=HIGHLIGHT, lw=1.6, ls="--", label="Acceptance FoS = 1.30")
    ax2.set_xticks(secs)
    ax2.set_xticklabels([f"Sector {s}" for s in sec_ids])
    ax2.set_ylim(0.0, max(dry_fos) * 1.25)
    ax2.set_title("Overall wall FoS by sector: dry vs phreatic surface")
    ax2.set_ylabel("Morgenstern-Price FoS")
    ax2.legend(
        loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none"
    )
    fig.tight_layout()
    save(fig, "cs01_slope_stability", out_dir=OUT)


if __name__ == "__main__":
    main()
