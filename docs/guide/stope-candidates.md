# Underground frameworks and stope candidates

## Coordinate frameworks and true thickness

`StopeFramework` sets up a 3D `(u, v, w)` lattice across the underground domain.
`u` runs along strike in steps of `section_spacing_m`, `v` indexes levels of
height `level_interval_m`, and `w` crosses the orebody from footwall to
hangingwall in cells of `cell_m`.

Use `StopeFramework.planar` when you declare a planar strike azimuth and dip
angle. `origin` is the footwall corner of the bottom level at `u = 0`. Strike
is an azimuth clockwise from north (+y), and `w` runs along the dip direction,
strike + 90 degrees by the right-hand rule. With strike 0, `u` follows +y and
`w` follows +x. Planes of constant `w` lie parallel to the vein, so the
lattice leans toward the footwall by $\cot\alpha$ metres per metre of height:
give the block model room on that side.

On a section dipping at angle $\alpha \in (0^\circ, 180^\circ)$, a
horizontal wall pair $(f_k, h_k)$ has true mining thickness
$t_k = (h_k - f_k) \sin\alpha$. Angles of $0^\circ$ or $180^\circ$ raise
`InvalidInput`.

Use `StopeFramework.model_derived` when you unfold the lattice along local vein
mid-surface points and unit normals. Because the transverse axis $w$ already
runs normal to the vein mid-surface, $t_k = h_k - f_k$ measures true thickness
directly. Pass one point and one footwall-to-hangingwall normal per section
and level, `u_count * v_count` rows in `(u, v)` order with `v` fastest; each
point marks the centre of its section's lattice.

Both constructors accept models rotated about the vertical axis only, in
metres.

## Dilution skins and metal balance

`StopeRules` requires all four dilution skin thicknesses
`skins_m = (fw, hw, roof, floor)` in metres, together with `length_m`,
`true_width_m`, `cutoff_grade`, and `grade_attr`. Skins do not count toward
minimum true thickness: every section wall pair in the candidate core satisfies
$W_{\min} \le t_k \le W_{\max}$ on its own.

The evaluator reads the block-model density and grade in the footwall,
hangingwall, roof, and floor skins; it does not assume barren host rock. A wall
pair whose core or skins reach outside the block model drops out of the
section, since nothing there can be valued. For every candidate:

- `designed_tonnes + skin_tonnes == diluted_tonnes`
- `designed_metal + skin_metal == diluted_metal`
- `diluted_grade == diluted_metal / diluted_tonnes`

## Section dynamic programming and rejection audit

For each level and strike window `[u_start_idx, u_end_idx)`,
`generate_stope_candidates` solves a dynamic programme over width-admissible
wall pairs $(f_k, h_k)$ subject to the wall-step continuity limit
$|i_f(k) - i_f(k-1)| \le \delta$ and $|i_h(k) - i_h(k-1)| \le \delta$ where
$\delta = \text{wall\_step\_cells}$.

Under `objective="net_above_cutoff"`, section contributions add directly. Under
`objective="total_subject_to_cutoff"`, the solver checks the unconstrained
dollar-margin path first, then the excess-metal surrogate, and bisects the
Lagrangian multiplier when the dollar-maximizing path falls below cut-off.

Every candidate runs all admissibility checks without short-circuiting and
records any failures (`"below_cutoff"`, `"non_positive_value"`,
`"incompatible_domains"`, `"true_width_below_min"`, `"true_width_above_max"`,
`"dip_out_of_range"`, `"waste_fraction_exceeded"`, `"evaluation_failed"`) in
`candidate.reject_reasons` and `pool.rejection_summary()`. `"evaluation_failed"`
means no wall path exists: every pair on a section leaves the model, or no path
keeps each wall step within `wall_step_cells`.

The bisection runs a fixed number of steps. It returns a cut-off-feasible path
when one exists among the multipliers it tries, but a duality gap can hide a
better feasible path.

## Example

```python
--8<-- "examples/02-stope-candidates/stope_candidates.py"
```
