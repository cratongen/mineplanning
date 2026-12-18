# Underground frameworks and stope candidates

A stope framework lays a `(u, v, w)` lattice over a vein: along strike, by level, and across the vein. `generate_stope_candidates` searches that lattice for stope shapes that meet the width, length and cut-off rules, values each one with its dilution skins at block-model grades, and records why it rejects the others.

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
`"dip_out_of_range"`, `"waste_fraction_exceeded"`, `"dip_change_exceeded"`,
`"strike_change_exceeded"`, `"exclusion_fraction_exceeded"`, `"evaluation_failed"`) in
`candidate.reject_reasons` and `pool.rejection_summary()`. `"evaluation_failed"`
means no wall path exists: every pair on a section leaves the model, or no path
keeps each wall step within `wall_step_cells`.

Three optional rules check a shape against its surroundings. `max_dip_change_deg` and
`max_strike_change_deg` bound the change in mid-surface dip and strike between adjacent
sections of the window, read from the section frames of a model-derived framework; a
planar framework has one orientation and never trips them. `max_exclusion_fraction`
bounds the share of the diluted volume that falls in excluded blocks, given by the
`exclusion` argument of `generate_stope_candidates` as a fraction in `[0, 1]` per
block (old workings, a crown pillar, a no-go zone).

`stope_development_cost` (default 0) charges each stope a fixed cost $D$ for its own
development, such as the access and the slot raise, in the currency of the economic
model. A candidate's `value` is its margin less $D$, so a window whose margin does not
exceed $D$ fails `"non_positive_value"`. $D$ is the same on every wall path of a window:
the walls, tonnes and metal of a candidate do not depend on it. A stope twice as long
pays $D$ once where two stopes pay it twice. Nhleko, Mabala and Musingwini (AusIMM
Strategic Mine Planning 2026 proceedings, p607 and p611 to p612) deduct a cost of this
kind from each developed stope. On their panel stope width changes the value little
without the cost, and larger stopes win once each stope pays it.

To cover grade uncertainty, generate pools on the E-type field and on quantile fields
such as P10 and P90, then merge them with `union_stope_pools`. It keeps one copy of
each shape (level, strike window and walls), the first viable one it meets, and
renumbers the ids from 0.

The bisection runs a fixed number of steps. It returns a cut-off-feasible path
when one exists among the multipliers it tries, but a duality gap can hide a
better feasible path.

## Example

A gold vein 5 m wide dips 76 degrees through a low-grade halo. The framework covers 10 sections and 2 levels:

```python
import mineplanning as mp
import numpy as np

dip = 76.0
origin, size, count = np.array([-20.0, 0.0, -5.0]), np.array([1.0, 2.0, 5.0]), np.array([52, 10, 8])
iz, iy, ix = np.meshgrid(*(np.arange(c) for c in count[::-1]), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip))  # distance across the vein
model = {
    "origin": origin,
    "size": size,
    "count": count,
    "columns": {"density": np.full(cx.size, 2.85), "au": np.where(np.abs(w - 12.0) <= 2.5, 6.5, 0.4)},
}
fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=0.0,
    dip_deg=dip,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=10,
    v_count=2,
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
        mp.Destination("waste", kind="waste"),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=65.0,
            recovery=0.92,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)
pool = mp.generate_stope_candidates(fw, rules, econ, model)
best = max(pool.viable_candidates, key=lambda c: c.value)
print(pool)
print(f"best: level {best.level}, {best.diluted_tonnes:,.1f} t at {best.diluted_grade:.2f} g/t")
print(f"balance: {np.isclose(best.designed_tonnes + best.skin_tonnes, best.diluted_tonnes)}")
```

```text
StopeCandidatePool(52 candidates, 52 viable)
best: level 1, 3,729.8 t at 4.74 g/t
balance: True
```

The full script, with its checks and printed output, is on the [Stope candidates](../examples/02-stope-candidates.md) example page.
