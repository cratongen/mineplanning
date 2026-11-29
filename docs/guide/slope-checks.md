# Limit-equilibrium slope checks

`check_pit_slopes` cuts vertical sections through the walls of a designed pit and
runs a 2D method-of-slices search on each one. `check_section_2d` does the same for
one profile you supply, and `solve_gle_surface` solves one slip surface you give it.
The checks are advisory: they report factors of safety, a probability of failure, and
warnings, and they never change the design or the slope table.

## Sections from a designed pit

`cut_slope_sections(pit, slopes, section_spacing_m=100.0)` walks the top crest ring
of the pit. Consecutive crest segments that fall in one slope-table sector form a run.
Each run is sampled every 2 m of crest (every quarter `section_spacing_m` when that is
shorter), and each sample is a line along the outward wall normal of its crest
segment. The run gets one section through the sample with the largest wall height,
plus one through the sample nearest each point every `section_spacing_m` of crest from
it. When every sample has the same height, as on flat ground, the first section sits
nearest the middle of the run.

The wall height is the elevation where the wall meets the ground minus the floor toe
elevation. Without a design topography the ground is flat at the top crest, so the
wall height is the full bench stack. With a topography (`design_pit(...,
topography=...)`) the profile follows the design below the ground and the topography
above it. It starts 1.5 wall heights behind the daylight point (never inside the top
crest) and ends one wall height inside the floor toe, or less when the opposite wall
is closer. Benches that stand above the ground drop out of the profile and the check
windows. The face descends toward `+x`, and `SlopeSection.plan_xy` maps profile `x`
back to plan coordinates.

Ramps show in the bench strings as wide berms at the elevation of the bench they run
on, so a section through a ramp cuts the road as a berm. A section with a berm wider
than twice the table berm plus 1 m crosses a ramp and gets one `inter_ramp` window per
bench stack between ramps, on top of the `overall` window. Beside a ramp exit the top
crest turns along the road, and the normal line there runs along the wall and leaves
the pit before it reaches the floor toe. Such samples do not section a wall and are
passed over. A run with no sample that reaches the floor toe (for example every line
meets a vertical face or leaves the topography) is reported with a warning.

Slice materials come from the block model. The section plane breaks where its trace
crosses block edges in plan and at every block elevation, and each piece takes the
domain of the block it lies in. Pieces outside the model, outside a masked layout,
coded `-1`, or above the ground take the domain of the crest segment. Every domain
met on a section needs a `DomainStrength`, or the check raises `InvalidInput`.

## Strength and pore pressure

- `DomainStrength.mohr_coulomb`: `tau = c' + sigma_n' tan(phi')`.
- `DomainStrength.hoek_brown`: generalized Hoek-Brown (2002). Each slice uses the
  tangent `(c, phi)` of the Mohr envelope at its base normal stress, found by
  bisecting on `sigma_3`, and the solver iterates the normal stresses to a relative
  change of `1e-10`.
- `DomainStrength.bedding_anisotropic`: the section azimuth gives the apparent dip of
  the bedding, and `(c, phi)` comes from linear interpolation on the angle between the
  slice base and that dip.

Pore pressure is `u = ru W / b` or `u = gamma_w (h - y)` under a piezometric line,
never both. Pit checks take `ru` only, since a piezometric line lives in the
coordinates of one section.

## The slice march

Slices split the sliding mass into `n_slices` columns of equal width. Weights are
exact: the solver cuts each column at profile vertices, layer contacts, and block
edges and integrates every piece with the trapezoid rule. An optional vertical tension
crack at the top of the surface carries a water thrust `P_w = gamma_w z_w^2 / 2` at
`z_w / 3` above its base.

Interslice shear is `X = lambda f(xi) E`, with `f = sin(pi xi)` for Morgenstern-Price
and `f = 1` for Spencer. For fixed `(F, lambda)` one march from the crest down gives
the residual horizontal force `E_n` and the moment residual about a point `O`.
Because `D F` is linear in `F`, the solver finds the admissible interval of `F`
exactly and brackets each root inside it. It scans `lambda` outward from a start value (zero, or the
last solution during a search) in steps of 0.05 up to `lambda_max` until the force and moment roots cross, then refines
the bracket. A solution with any slice denominator `m_alpha` below `m_alpha_min` is
rejected.

Bishop simplified is the moment root at `lambda = 0` about the circle centre, and
Janbu simplified is the force root at `lambda = 0`, corrected by Janbu's `f_0` from
the depth-to-length ratio of the surface. All four come from the same march.

Two signs differ from the design document. The horizontal base-force term of the
moment residual enters as `-(y_m - y_O) F_x`, and the `lambda` term of the slice
normal force follows the interslice convention above. The tests check both against
independent lever-arm and force-ratio oracles.

## Search

`search_mode="entry_exit"` builds circles through entry points behind the crest and
exit points on the face and toe, with sagitta ratios from 0.02 to 0.45.
`"grid_radius"` places centres on a grid above the face and tangent elevations
below the toe. The solver ranks every candidate by Bishop simplified, refines the ten
best distinct circles by compass search, and refines the best one again with
Morgenstern-Price. With `non_circular=True` it then refines a 12-vertex convex
polyline from that circle. `fos_bishop` is the smallest Bishop value the search met;
`fos_bishop_surface` is Bishop on the final circle.

The search is a heuristic over a landscape with several minima, most of all where a
weak layer overlies a strong one. A coarse `search_counts` can settle on a deep
surface and miss a shallow bench-scale one, so check a design with the default counts
or finer.

## Probability of failure

`StrengthUncertainty` gives normal or lognormal marginals for `c'` and `phi'` of one
Mohr-Coulomb domain, joined by a Gaussian copula with correlation `rho_c_phi`. Trial
`t` draws from its own Xoshiro256++ stream derived from `(seed, section, t)`, so the
result does not depend on thread count. Draws with `c' < 0` or `phi'` outside
`[0, 90)` are redrawn. Each trial re-solves Morgenstern-Price on the critical surface.
The sample count starts at `mc_n0` and doubles until the coefficient of variation of
the PoF reaches `mc_cov_target` or the count reaches `mc_n_max`. With no failures the
PoF is the rule-of-three bound `3 / n` and `pof_is_upper_bound` is true. The
reliability index is `(mean(F) - 1) / sd(F)`.

## Acceptance

The library holds no default limits. Pass `SlopeAcceptance(scale, fos_min, pof_max,
source)` per scale, and each section below its limits adds a warning that names the
source. A scale with no criterion adds an info finding. `SlopeCheckResult.by_sector`
takes the minimum FoS and maximum PoF over the sections of each sector.

## Checks

`python/tests/test_m8_slope_stability.py` holds the acceptance tests:

- ACADS 1(a) (Donald and Giam, 1989): Bishop, Spencer, and Morgenstern-Price all lie
  in `[0.98, 1.02]` and within 0.002 of the 0.984 to 0.986 oracle band in both search
  modes, and 50 slices agree with 400 within 0.5 %.
- Spencer and Morgenstern-Price `F` and `lambda` stay within `1e-6` when the moment
  point moves, with and without a water-filled crack. Bishop and Janbu match
  lever-arm and force-ratio oracles to `1e-7`.
- Slice weights match exact polygon clipping of the sliding mass by a layer contact or
  a block-model domain boundary, and every slice closes its force balance.
- The Hoek-Brown tangent touches the Mohr circles of the envelope, and long slabs
  match the infinite-slope closed form for Hoek-Brown and bedding strength.
- The Monte Carlo PoF of a cohesionless slab matches `Phi((beta - mu) / sigma)` within
  four standard errors and is bit-identical with 1, 2, and 8 threads.

Run time: not measured.

## Example

```python
--8<-- "examples/08-slope-checks/slope_checks.py"
```
