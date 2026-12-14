"""Check pit walls with 2D limit equilibrium and a Monte Carlo probability of failure.

The script first solves the ACADS 1(a) referee slope (Donald and Giam, 1989): a 2H:1V
slope 10 m high, c' = 3 kPa, phi' = 19.6 deg, gamma = 20 kN/m3, dry. The referee factor
of safety is 1.00, and the published oracle band is 0.984 to 0.986.

It then designs a box pit on a 40 x 40 x 6 grid of 10 m blocks, with weathered rock
(domain 1) above z = 30 m and fresh rock (domain 2) below. `check_pit_slopes` cuts a
section normal to each wall sector, runs the circular and non-circular search on each,
and samples the cohesion and friction of both domains for the probability of failure.
The acceptance limits below are examples for this script, not recommendations.

The pit check warns where its critical surfaces carry tension and quotes the Rankine
crack depth. Next, `validate_slope_inputs` lists every error of a strength table with
one bad row and one missing domain in one pass. The script then checks the pit again,
dry, under a planar water table 10 m above the floor at the pit centre that rises 0.02 m
per metre toward the east; each section takes the trace of that surface as its
piezometric line. Then a Monte Carlo run on a layered slope compares the fixed critical
surface with `research=True`, which searches the slip surface again in every trial.

Last, it designs the same pit under ground that rises 0.05 m per metre toward the east.
The walls daylight on it, so the sections follow the ground behind the daylight point
and the tallest wall of each sector gets its own section.
"""

import mineplanning as mp
import numpy as np

acads = np.array([[0.0, 25.0], [20.0, 25.0], [40.0, 35.0], [70.0, 35.0]])
soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
r = mp.check_section_2d(acads, [soil], bottom_y=20.0, params=mp.SlopeCheckParams(non_circular=False))
print(
    f"ACADS 1(a): Bishop {r.fos_bishop:.3f}, Spencer {r.fos_spencer:.3f}, "
    f"Morgenstern-Price {r.fos_morgenstern_price:.3f} (lambda {r.lambda_morgenstern_price:.3f})"
)
assert all(abs(f - 0.985) <= 0.003 for f in (r.fos_bishop, r.fos_spencer, r.fos_morgenstern_price))

nx, ny, nz = 40, 40, 6
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
cx, cy = (ix + 0.5) * 10.0, (iy + 0.5) * 10.0
shell = (cx > 150.0) & (cx < 250.0) & (cy > 150.0) & (cy < 230.0)
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "domain": np.ones(idx.size, dtype=np.int32),
        "geotech": np.where(iz < 3, 2, 1).astype(np.int32),
        "density": np.full(idx.size, 2.7),
        "au": np.full(idx.size, 0.5),
    },
}
slopes = mp.SlopeSectorTable(
    [mp.SlopeSectorRow(1, az, 70.0, 10.0, 6.0, 4.0) for az in (45.0, 135.0, 225.0, 315.0)]
)
pit = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0)
assert pit.is_valid, pit.validation

strengths = [
    mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=90.0, friction_deg=34.0, ru=0.15),
    mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=150.0, friction_deg=38.0, ru=0.1),
]
uncertainty = [
    mp.StrengthUncertainty(
        1, cohesion_mean=90.0, cohesion_sd=25.0, friction_mean_deg=34.0, friction_sd_deg=3.0, rho_c_phi=-0.3
    ),
    mp.StrengthUncertainty(
        2, cohesion_mean=150.0, cohesion_sd=30.0, friction_mean_deg=38.0, friction_sd_deg=2.0
    ),
]
acceptance = [mp.SlopeAcceptance(scale="overall", fos_min=1.3, pof_max=0.05, source="example limits")]
params = mp.SlopeCheckParams(mc_n0=1000, mc_n_max=4000, seed=1)
check = mp.check_pit_slopes(
    pit,
    model,
    slopes,
    strengths,
    domain="geotech",
    params=params,
    uncertainty=uncertainty,
    acceptance=acceptance,
)
t = check.by_sector
for k in range(len(t["sector"])):
    print(
        f"sector {t['sector'][k]}: {t['n_sections'][k]} sections, FoS MP {t['fos_morgenstern_price'][k]:.2f}, "
        f"Spencer {t['fos_spencer'][k]:.2f}, PoF {'<= ' if t['pof_is_upper_bound'][k] else ''}{t['pof'][k]:.4f}, "
        f"passes {bool(t['passes'][k])}"
    )
warnings = [m for severity, m in check.validation if severity == "warning"]
print(f"{len(warnings)} warnings" + (f", first: {warnings[0]}" if warnings else ""))

worst = min(check.sections, key=lambda s: s.fos_morgenstern_price)
w = worst.slice_table["weight_kn"]
print(f"worst section {worst.section}: {len(w)} slices, {w.sum():.0f} kN/m sliding mass")
# a check that reruns: every slice closes its vertical force balance
a = np.radians(worst.slice_table["alpha_deg"])
fy = worst.slice_table["normal_kn"] * np.cos(a) + worst.slice_table["shear_kn"] * np.sin(a)
dx = worst.slice_table["x_left_kn"] - worst.slice_table["x_right_kn"]
assert np.allclose(dx + fy, w, rtol=1e-10, atol=1e-8)

# Every input error at once: domain 2 has four bad values and domain 3 has no strength.
rows = [
    {"domain": 1, "unit_weight_kn_m3": 24.0, "cohesion_kpa": 90.0, "friction_deg": 34.0},
    {"domain": 2, "unit_weight_kn_m3": 0.0, "cohesion_kpa": -1.0, "friction_deg": 95.0, "ru": 1.2},
]
three = mp.SlopeSectorTable([mp.SlopeSectorRow(d, 0.0, 70.0, 10.0, 6.0, 4.0) for d in (1, 2, 3)])
errors = mp.validate_slope_inputs(rows, slopes=three)
print(f"{len(errors)} input errors in one pass:")
for _, message in errors:
    print(f"  {message}")
assert len(errors) == 5


# The same pit under a planar water table instead of ru.
def water_z(x, y):
    return 10.0 + 0.02 * (x - 200.0)


corners = np.array([[x, y, water_z(x, y)] for y in (-500.0, 900.0) for x in (-500.0, 900.0)])
water = {"kind": "mesh", "coords": corners, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}
dry = [
    mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=90.0, friction_deg=34.0),
    mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=150.0, friction_deg=38.0),
]
quick = mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False)
wet = mp.check_pit_slopes(pit, model, slopes, dry, domain="geotech", params=quick, phreatic_surface=water)
cuts = mp.cut_slope_sections(pit, slopes, section_spacing_m=quick.section_spacing_m)
for s in wet.sections:
    st = s.slice_table
    xm = 0.5 * (st["x_left"] + st["x_right"])
    ym = 0.5 * (st["y_base_left"] + st["y_base_right"])
    plan = cuts[s.section].plan_xy(list(xm))
    # a check that reruns: pore pressure is gamma_w times the water head above each slice base
    u = 9.81 * np.maximum(0.0, water_z(plan[:, 0], plan[:, 1]) - ym)
    assert np.allclose(st["pore_pressure_kpa"], u, rtol=0.0, atol=1e-9)
    print(
        f"water table, sector {s.sector}: FoS MP {s.fos_morgenstern_price:.2f}, "
        f"{int((u > 0).sum())} of {len(u)} slices below the water"
    )

# Re-search the critical surface in every trial (one search per trial, so few trials).
# Only the lower layer below y = 24 is uncertain, and the fixed critical surface stays above it.
upper = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=8.0, friction_deg=25.0)
lower = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=20.0, cohesion_kpa=10.0, friction_deg=25.0)
lower_unc = mp.StrengthUncertainty(
    2, cohesion_mean=10.0, cohesion_sd=8.0, friction_mean_deg=25.0, friction_sd_deg=10.0
)
contact = np.array([[0.0, 24.0], [70.0, 24.0]])
for research in (False, True):
    p = mp.SlopeCheckParams(
        search_counts=(6, 6, 4), non_circular=False, mc_n0=64, mc_n_max=64, seed=1, research=research
    )
    r = mp.check_section_2d(
        acads, [upper, lower], layer_boundaries_xy=[contact], bottom_y=15.0, params=p, uncertainty=[lower_unc]
    )
    beta = (
        "none (F is the same in every trial)" if r.reliability_index is None else f"{r.reliability_index:.2f}"
    )
    print(f"layered slope, research={research}: reliability index {beta}")

# The same pit under a tilted topography: the walls stop where they meet the ground.
ground = np.array([[x, y, 35.0 + 0.05 * (x - 200.0)] for y in (-100.0, 500.0) for x in (-100.0, 500.0)])
topo = {"kind": "mesh", "coords": ground, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}
hill = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0, topography=topo)
assert hill.is_valid, hill.validation
for c in mp.cut_slope_sections(hill, slopes, section_spacing_m=1e6):
    x_day = c.windows[0][3]
    gx, gy = c.plan_xy([x_day])[0]
    z_day = 35.0 + 0.05 * (gx - 200.0)
    print(
        f"sector {c.sector}: tallest wall {c.wall_height_m:.2f} m, daylight at ({gx:.1f}, {gy:.1f}, {z_day:.2f})"
    )
    # a check that reruns: the wall height runs from the ground at the daylight to the floor
    assert abs(c.wall_height_m - (z_day - c.profile_xy[-1, 1])) < 1e-9
