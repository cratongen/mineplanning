# Limit-equilibrium slope checks

`check_pit_slopes` cuts vertical sections normal to the walls of a `DesignedPit` and runs a 2D method-of-slices search on each section. `check_section_2d` checks a supplied 2D profile, and `solve_gle_surface` evaluates a single slip surface. Every check is advisory: it reports factors of safety, probability of failure, and warnings without altering the pit design or slope table.

## Cutting sections from a designed pit

`cut_slope_sections(pit, slopes, section_spacing_m=100.0)` walks the top crest ring and groups consecutive crest segments by slope-table sector. For each sector run, it places one section at the tallest wall point plus evenly spaced sections along the crest every `section_spacing_m`.

Each profile follows the designed wall below ground and the terrain mesh above ground when `design_pit(..., topography=...)` was used. Profiles extend 1.5 wall heights behind daylight and up to one wall height inside the floor toe. Sections crossing a haul ramp (a berm wider than twice the table berm plus 1 m) receive `inter_ramp` check windows between ramps in addition to the `overall` window.

Slice materials come directly from the block model along the section trace. Every rock domain intersected by a section requires a matching `DomainStrength`.

## Single-pass input validation

`check_pit_slopes` validates every strength row, uncertainty entry, acceptance limit, domain mapping, and phreatic coverage before solving, raising one `InvalidInput` that lists every error at once. Call `validate_slope_inputs(rows, slopes=slopes)` directly on raw dicts or strength objects to collect every diagnostic in a single pass.

## Strength and pore pressure models

Three shear strength models are available on `DomainStrength`:

- `DomainStrength.mohr_coulomb`: linear failure envelope $\tau = c' + \sigma_n' \tan\phi'$.
- `DomainStrength.hoek_brown`: generalized Hoek-Brown (2002), computing the instantaneous tangent $(c, \phi)$ on each slice base normal stress iteratively to a relative tolerance of `1e-10`.
- `DomainStrength.bedding_anisotropic`: projects bedding dip onto the section azimuth and linearly interpolates $(c, \phi)$ by the angle between the slice base and apparent dip.

Model pore pressure either through a constant pore-pressure ratio `ru` (`u = ru * W / b`) or a piezometric water table (`u = gamma_w * max(0, h - y)`), never both. For 3D pits, pass `phreatic_surface=mesh` (a non-overlapping protocol `mesh` in metres) to `check_pit_slopes` with `ru=0` on every domain; each section traces the mesh along its line.

## Slice equilibrium and search

Each candidate slip surface splits into `n_slices` equal-width columns with exact polygon-clipped weights across layer contacts and block boundaries. Optional water-filled tension cracks add hydrostatic thrust $P_w = \frac{1}{2}\gamma_w z_w^2$.

Interslice shear follows $X = \lambda f(\xi) E$, with $f = \sin(\pi \xi)$ for Morgenstern-Price and $f = 1$ for Spencer. Bishop simplified solves moment equilibrium at $\lambda = 0$, and Janbu simplified solves force equilibrium with Janbu's $f_0$ depth correction. Slices whose denominator $m_\alpha$ drops below `m_alpha_min` are rejected.

When the critical Morgenstern-Price solution shows interslice or base tension (`E < 0` or `N - u * l < 0`), the result attaches a warning naming the affected slice rows and quoting the Rankine crack depth $z_c = (2 c' / \gamma)\tan(45^\circ + \phi' / 2)$ of the entry slice. Pass that depth as `SlopeCheckParams(tension_crack_depth_m=...)` to re-evaluate with a crack.

Search supports `search_mode="entry_exit"` and `"grid_radius"`. The solver ranks circles by Bishop simplified, refines the top ten distinct circles by compass search, refines the winner under Morgenstern-Price, and optionally refines a 12-vertex convex polyline when `non_circular=True`. Because layered slopes create a multi-modal objective surface, use the default `search_counts` or finer on final checks.

## Probability of failure and acceptance criteria

`StrengthUncertainty` specifies normal or lognormal marginals for `c'` and `phi'` on a Mohr-Coulomb domain joined by a Gaussian copula with correlation `rho_c_phi`. Each trial draws from a deterministic per-trial Xoshiro256++ stream keyed by `(seed, section, trial)`, so results never depend on thread count. Sample counts double from `mc_n0` until the PoF coefficient of variation meets `mc_cov_target` or hits `mc_n_max`. When zero failures occur, PoF reports the rule-of-three upper bound `3 / n` with `pof_is_upper_bound=True`.

Set `SlopeCheckParams(research=True)` to re-run the critical slip search inside every Monte Carlo trial so weak lower layers can trigger deeper failure modes. Keep `mc_n_max` and `search_counts` modest when enabling `research=True`.

`mineplanning` ships no hardcoded geotechnical limits. Pass caller-defined `SlopeAcceptance(scale, fos_min, pof_max, source)` records. A sector fails if its minimum FoS falls below `fos_min`, its PoF exceeds `pof_max`, or its rule-of-three bound `3 / n` exceeds `pof_max` (in which case raise `mc_n_max` to at least `3 / pof_max`).

## Worked example

Validate malformed strength rows in one pass, check the ACADS 1(a) referee benchmark (Donald and Giam, 1989; published GLE band 0.984 to 0.986), and check a designed 4-sector box pit:

```python
import mineplanning as mp
import numpy as np

slopes_bad = mp.SlopeSectorTable([mp.SlopeSectorRow(d, 0.0, 70.0, 10.0, 6.0, 4.0) for d in (1, 2, 3)])
rows = [
    {"domain": 1, "unit_weight_kn_m3": 26.0, "cohesion_kpa": 150.0, "friction_deg": 38.0},
    {"domain": 2, "unit_weight_kn_m3": 0.0, "cohesion_kpa": -1.0, "friction_deg": 95.0, "ru": 1.2},
]
print(f"{len(mp.validate_slope_inputs(rows, slopes=slopes_bad))} validation errors caught in one pass")

profile = np.array([[0.0, 25.0], [20.0, 25.0], [40.0, 35.0], [70.0, 35.0]])
soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
r = mp.check_section_2d(profile, [soil], bottom_y=20.0, params=mp.SlopeCheckParams(non_circular=False))
print(
    f"ACADS 1(a): Bishop {r.fos_bishop:.3f}, Spencer {r.fos_spencer:.3f}, "
    f"Morgenstern-Price {r.fos_morgenstern_price:.3f}"
)
```

```text
5 validation errors caught in one pass
ACADS 1(a): Bishop 0.985, Spencer 0.984, Morgenstern-Price 0.984
```

Check a designed 60 m pit sector by sector against example acceptance limits (`FoS >= 1.3`, `PoF <= 0.05`):

```python
nx, ny, nz = 40, 40, 6
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
cx, cy = (ix + 0.5) * 10.0, (iy + 0.5) * 10.0
shell = (cx > 150.0) & (cx < 250.0) & (cy > 150.0) & (cy < 230.0)
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"domain": np.ones(i.size, np.int32), "density": np.full(i.size, 2.7)},
}
slopes = mp.SlopeSectorTable(
    [mp.SlopeSectorRow(1, az, 70.0, 10.0, 6.0, 4.0) for az in (45.0, 135.0, 225.0, 315.0)]
)
pit = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0)
rock = mp.DomainStrength.mohr_coulomb(
    1, unit_weight_kn_m3=26.0, cohesion_kpa=120.0, friction_deg=36.0, ru=0.1
)
check = mp.check_pit_slopes(
    pit,
    model,
    slopes,
    [rock],
    acceptance=[mp.SlopeAcceptance(scale="overall", fos_min=1.3, pof_max=0.05, source="example limits")],
)
t = check.by_sector
for k in range(len(t["sector"])):
    print(
        f"sector {t['sector'][k]}: FoS Morgenstern-Price {t['fos_morgenstern_price'][k]:.2f}, "
        f"passes {bool(t['passes'][k])}"
    )
```

```text
sector 0: FoS Morgenstern-Price 1.40, passes True
sector 1: FoS Morgenstern-Price 1.40, passes True
sector 2: FoS Morgenstern-Price 1.40, passes True
sector 3: FoS Morgenstern-Price 1.40, passes True
```

Run the full deposit script on the [Slope checks](../examples/06-slope-checks.md) example page.
