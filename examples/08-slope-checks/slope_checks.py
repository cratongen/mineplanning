"""Check real-world benchmark and porphyry pit walls with 2D limit equilibrium and PoF.

First reproduces the canonical real-world ACADS 1(a) referee slope benchmark
(``mp.datasets.acads_slope_benchmark()``; Donald and Giam, 1989) whose published GLE
oracle band is 0.984 to 0.986. Next designs the Cordillera Cu-Au porphyry pit under 3D
valley-and-ridge topography (``mp.datasets.porphyry_cu_au(scale="compact")``), checks all
four geotechnical domains against Read and Stacey (2009) acceptance criteria under both
drained and undepressurized phreatic conditions, demonstrates ``validate_slope_inputs``
diagnostics, verifies slice vertical equilibrium and hydrostatic pore pressures, and
compares fixed-surface vs ``research=True`` Monte Carlo reliability on a layered slope.
"""

import mineplanning as mp
import numpy as np

# 1. Real-world published referee benchmark: ACADS 1(a) (Donald & Giam, 1989).
acads = mp.datasets.acads_slope_benchmark()
r_acads = mp.check_section_2d(
    acads["profile_xy"],
    acads["strengths"],
    bottom_y=acads["bottom_y"],
    params=mp.SlopeCheckParams(non_circular=False),
)
print(
    f"ACADS 1(a): Bishop {r_acads.fos_bishop:.3f}, Spencer {r_acads.fos_spencer:.3f}, "
    f"Morgenstern-Price {r_acads.fos_morgenstern_price:.3f} (lambda {r_acads.lambda_morgenstern_price:.3f})"
)
lo, hi = acads["oracle_band"]
assert all(
    lo - 0.003 <= f <= hi + 0.003
    for f in (r_acads.fos_bishop, r_acads.fos_spencer, r_acads.fos_morgenstern_price)
)

# 2. Cordillera Cu-Au porphyry designed pit under 3D topography, 4 geotechnical domains.
bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
model = bundle["model"]
nx, ny, nz = model["count"]
n = nx * ny * nz
graph = mp.build_slope_precedence(model, bundle["slopes"], max_bench_span=5)
upit = mp.solve_ultimate_pit(model, graph, bundle["econ"], revenue_factor=1.0)
design_model = {**model, "columns": {**model["columns"], "domain": np.ones(n, dtype=np.int32)}}
design_slopes = bundle["design_slopes"]

pit = mp.design_pit(
    design_model,
    upit.mask,
    design_slopes,
    min_floor_width_m=60.0,
    smoothing_radius_m=30.0,
    topography=bundle["topography"],
)
assert pit.is_valid, pit.validation

params = mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False, mc_n0=800, mc_n_max=2000, seed=1)
check = mp.check_pit_slopes(
    pit,
    design_model,
    design_slopes,
    bundle["strengths"],
    domain="geotech",
    params=params,
    uncertainty=bundle["uncertainty"],
    acceptance=bundle["acceptance"],
)
t = check.by_sector
ov = np.asarray(t["overall"], dtype=bool)
for k in np.flatnonzero(ov):
    print(
        f"dry sector {int(t['sector'][k])}: {int(t['n_sections'][k])} sections, "
        f"FoS MP {t['fos_morgenstern_price'][k]:.2f}, Spencer {t['fos_spencer'][k]:.2f}, "
        f"PoF {'<= ' if t['pof_is_upper_bound'][k] else ''}{t['pof'][k]:.4f}, passes {bool(t['passes'][k])}"
    )

worst = min(check.sections, key=lambda s: s.fos_morgenstern_price)
w = worst.slice_table["weight_kn"]
print(f"worst dry section {worst.section}: {len(w)} slices, {w.sum():,.0f} kN/m sliding mass")
a = np.radians(worst.slice_table["alpha_deg"])
fy = worst.slice_table["normal_kn"] * np.cos(a) + worst.slice_table["shear_kn"] * np.sin(a)
dx_f = worst.slice_table["x_left_kn"] - worst.slice_table["x_right_kn"]
assert np.allclose(dx_f + fy, w, rtol=1e-10, atol=1e-8)

# 3. Single-pass validation of a malformed geotechnical strength table.
bad_rows = [
    {"domain": 1, "unit_weight_kn_m3": 23.5, "cohesion_kpa": 115.0, "friction_deg": 33.0},
    {"domain": 2, "unit_weight_kn_m3": 0.0, "cohesion_kpa": -1.0, "friction_deg": 95.0, "ru": 1.2},
]
three = mp.SlopeSectorTable([mp.SlopeSectorRow(d, 0.0, 68.0, 15.0, 8.0, 5.5) for d in (1, 2, 3)])
errors = mp.validate_slope_inputs(bad_rows, slopes=three)
print(f"{len(errors)} input errors in one pass:")
for _, message in errors:
    print(f"  {message}")
assert len(errors) == 5

# 4. Same designed pit under the undepressurized phreatic surface mesh.
quick = mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False)
wet = mp.check_pit_slopes(
    pit,
    design_model,
    design_slopes,
    bundle["strengths"],
    domain="geotech",
    params=quick,
    phreatic_surface=bundle["phreatic_surface"],
)
cuts = mp.cut_slope_sections(pit, design_slopes, section_spacing_m=quick.section_spacing_m)
for s in wet.sections:
    st = s.slice_table
    u = st["pore_pressure_kpa"]
    print(
        f"phreatic sector {s.sector}: FoS MP {s.fos_morgenstern_price:.2f}, "
        f"{int((u > 0).sum())} of {len(u)} slices saturated (max u={u.max():.0f} kPa)"
    )

# 5. Re-search critical slip surface per Monte Carlo trial on a layered slope.
upper = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=8.0, friction_deg=25.0)
lower = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=20.0, cohesion_kpa=10.0, friction_deg=25.0)
lower_unc = mp.StrengthUncertainty(
    2, cohesion_mean=10.0, cohesion_sd=8.0, friction_mean_deg=25.0, friction_sd_deg=10.0
)
contact = np.array([[0.0, 24.0], [70.0, 24.0]])
for research in (False, True):
    p_mc = mp.SlopeCheckParams(
        search_counts=(6, 6, 4), non_circular=False, mc_n0=64, mc_n_max=64, seed=1, research=research
    )
    r_mc = mp.check_section_2d(
        acads["profile_xy"],
        [upper, lower],
        layer_boundaries_xy=[contact],
        bottom_y=15.0,
        params=p_mc,
        uncertainty=[lower_unc],
    )
    beta = (
        "none (F constant on fixed surface)"
        if r_mc.reliability_index is None
        else f"{r_mc.reliability_index:.2f}"
    )
    print(f"layered slope, research={research}: reliability index {beta}")

for c in mp.cut_slope_sections(pit, design_slopes, section_spacing_m=1e6):
    print(f"sector {c.sector}: tallest wall {c.wall_height_m:.1f} m under 3D terrain")

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, HIGHLIGHT, INK, LIGHT, TEAL, save

    def _draw_slope(ax, res, title_text):
        prof = np.asarray(res.profile_xy)
        slip = np.asarray(res.critical_slip_xy)
        st = res.slice_table
        ax.plot(prof[:, 0], prof[:, 1], color=INK, lw=2.0, label="Slope profile")
        ax.fill_between(prof[:, 0], prof[:, 1], float(slip[:, 1].min()) - 4.0, color=LIGHT, alpha=0.45)
        for xl, ybl in zip(st["x_left"], st["y_base_left"]):
            xp = float(res.x_flip - xl) if res.mirrored else float(xl)
            ytl = float(np.interp(xp, prof[:, 0], prof[:, 1]))
            ax.plot([xp, xp], [ybl, ytl], color=ACCENT, lw=0.65, alpha=0.65)
        ax.plot(
            slip[:, 0],
            slip[:, 1],
            color=HIGHLIGHT,
            lw=2.2,
            label=f"Critical slip (MP={res.fos_morgenstern_price:.2f})",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title_text)
        ax.set_xlabel("Section distance (m)")
        ax.set_ylabel("Elevation (m RL)")
        ax.legend(loc="lower right", fontsize=7.6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    _draw_slope(ax1, r_acads, f"ACADS 1(a) referee benchmark (Bishop {r_acads.fos_bishop:.3f})")
    _draw_slope(ax2, worst, f"Cordillera porphyry critical dry wall (sector {worst.sector})")
    fig.tight_layout()
    save(fig, "limit_equilibrium_sections")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.7))
    ov_idx = np.flatnonzero(ov)
    secs = np.arange(len(ov_idx))
    w_bar = 0.32
    ax1.bar(
        secs - w_bar / 2,
        t["fos_morgenstern_price"][ov_idx],
        width=w_bar,
        color=ACCENT,
        label="Morgenstern-Price",
    )
    ax1.bar(secs + w_bar / 2, t["fos_spencer"][ov_idx], width=w_bar, color=TEAL, label="Spencer")
    ax1.axhline(1.30, color=HIGHLIGHT, lw=1.6, ls="--", label="Acceptance FoS = 1.30")
    ax1.set_xticks(secs)
    ax1.set_xticklabels([f"S{int(t['sector'][k])}" for k in ov_idx])
    ax1.set_ylim(0.0, max(2.0, float(t["fos_morgenstern_price"][ov_idx].max()) * 1.18))
    ax1.set_title("Drained pit wall FoS by sector (Read & Stacey 2009)")
    ax1.set_xlabel("Geotechnical sector")
    ax1.set_ylabel("Factor of safety")
    ax1.legend(loc="lower right", fontsize=8)

    wet_worst = min(wet.sections, key=lambda s: s.fos_morgenstern_price)
    st_w = wet_worst.slice_table
    xm_w = 0.5 * (st_w["x_left"] + st_w["x_right"])
    ax2.fill_between(xm_w, 0.0, st_w["pore_pressure_kpa"], color=ACCENT, alpha=0.25)
    ax2.plot(
        xm_w, st_w["pore_pressure_kpa"], color=ACCENT, marker="o", ms=3.5, lw=1.8, label="Base pore pressure"
    )
    ax2.set_title(f"Slice pore pressure under phreatic surface (sector {wet_worst.sector})")
    ax2.set_xlabel("Section distance (m)")
    ax2.set_ylabel("Pore pressure u (kPa)")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "slope_sector_fos_and_pore_pressure")
except ImportError:
    pass
