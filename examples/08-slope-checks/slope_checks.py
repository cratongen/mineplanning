"""Check pit walls with 2D limit equilibrium and a Monte Carlo probability of failure.

The script first solves the ACADS 1(a) referee slope (Donald and Giam, 1989): a 2H:1V
slope 10 m high, c' = 3 kPa, phi' = 19.6 deg, gamma = 20 kN/m3, dry. The referee factor
of safety is 1.00, and the published oracle band is 0.984 to 0.986.

It then designs a box pit on a 40 x 40 x 6 grid of 10 m blocks, with weathered rock
(domain 1) above z = 30 m and fresh rock (domain 2) below. `check_pit_slopes` cuts a
section normal to each wall sector, runs the circular and non-circular search on each,
and samples the cohesion and friction of both domains for the probability of failure.
The acceptance limits below are examples for this script, not recommendations.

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
