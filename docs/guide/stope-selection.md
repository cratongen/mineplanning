# Pillar conflicts, stope selection, and reserves

Candidate stopes overlap and crowd each other. `build_pillar_conflicts` links every pair that would break a rib or sill pillar, `select_stopes` picks the most valuable set with no linked pair, and the reserves come from the exact volume of each selected stope in each block.

## Conflict graph

`build_pillar_conflicts(framework, rules, pool, pillars)` compares every pair of viable
candidates in a pool. Each candidate's mined envelope is its core plus the dilution skins
of `rules`: per section, one box widened across `w` by the footwall and hangingwall
skins and one box heightened by the roof and floor skins. On a planar framework each box
maps to a parallelepiped in world space, and the library computes the exact Euclidean
distance $d_{mn}$ between envelopes.

`PillarRules` takes the mode and two required widths, `rib_pillar_m` for stopes on one
level and `sill_pillar_m` for stopes on different levels, plus `substope_pillar_m`
(default 0) for substopes of one stope column: candidates on different levels with the
same strike window `[u_start_idx, u_end_idx)`. For those pairs `substope_pillar_m`
replaces `sill_pillar_m`. It must be finite and at least 0 in both modes. JSON written
before the field existed loads with 0. Two candidates conflict when

$$\text{overlap} \;\lor\; 0 < d_{mn} < W_p \;\lor\; (d_{mn} = 0 \land \text{mode} = \texttt{"pillar"})$$

In `"fill"` mode touching stopes stay compatible, since you backfill the primary stope
before mining its neighbour, and `ConflictGraph.touching` lists those pairs. Thin rock
slivers, $0 < d_{mn} < W_p$, conflict in both modes. In `"pillar"` mode both widths must be
positive; in `"fill"` mode they may be zero.

In `"fill"` mode the selection marks primary stopes by two-colouring the touching
graph. An odd cycle of touching stopes, such as two side by side with a third above
both, has no alternating pattern; the result then carries an error in `findings`
that names the cycle, and you set the primary stopes yourself.

On a model-derived framework every section and level has its own affine frame, and the
boxes of neighbouring sections do not meet exactly in world space: where the mid-surface
turns they overlap on the inner side and open a sliver on the outer side. Boxes in
different frames therefore touch ($d_{mn} = 0$) when their lattice boxes share a face or an
edge, overlap when their lattice boxes overlap or their world parallelepipeds still meet
while the lattice keeps them apart, and otherwise sit at their world distance.

The graph stores a clique cover of its edges. A deterministic greedy pass grows one
maximal clique from each uncovered edge in id order. When the conflicts on one level form
an interval graph along strike, the cover also holds every maximal clique of that level, so
a single-level selection has a clique matrix with the consecutive-ones property and its LP
relaxation has an integral optimum.

## Selection

`select_stopes(framework, rules, pool, conflicts, econ, model, ...)` drops candidates with a
non-positive value, splits the rest into connected components, and solves one set-packing
MIP per component with the in-house branch-and-bound solver:

$$\max \sum_m v_m z_m - \sum_\ell C_\ell y_\ell \quad \text{s.t.} \quad \sum_{m \in K} z_m \le 1 \;\; \forall K, \qquad z_m \le y_{\ell(m)}$$

`level_opening_costs` sets $C_\ell$; candidates on a costed level join one component. The
summed `report` adds component incumbents and proven bounds, and `component_reports` keeps
each one. `rejections` names, for every viable candidate left out, the highest-value
selected neighbour that displaced it, or -1 when an opening cost did. `MipSettings` sets the
relative and absolute gaps, the time limit, and an optional node limit. The solver runs
without randomness and without threads inside a component, so a rerun gives the same
selection.

Each $v_m$ is the candidate value of the pool, net of `rules.stope_development_cost`: the
fixed cost $D$ a stope pays once for its own development. $D$ shifts the objective
coefficient of $z_m$ by a constant, so the clique rows and the proven bound keep their
form. Where one long stope or two short ones can mine the same ore, the long stope saves
one $D$. Generate the pool and select with the same rules, because the selection reads
$D$ from the pool values and the reserve tables read it from `rules`.

## Risk-aware selection

`select_stopes_cvar(framework, rules, pool, conflicts, econ, model, grade_realisations, ...)`
selects over $S$ equally likely grade realisations, passed as
`{grade_attr: array}` with shape `(N, S)` (block-major) or `(S, N)`. Every viable candidate
is valued in every realisation in one pass over its exact diluted block fractions,
$V = \Phi G$, so memory grows with the fraction non-zeros plus $M S$. With $V_s(z)$ the
value of a selection in realisation $s$ net of level opening costs and of the development
cost $D$ of each selected stope, the Rockafellar-Uryasev mixed-integer programme is

$$\max_{z, \eta, u} \; \lambda \frac{1}{S} \sum_s V_s(z) + (1 - \lambda) \Bigl(\eta - \frac{1}{\alpha S} \sum_s u_s\Bigr) \quad \text{s.t.} \quad u_s \ge \eta - V_s(z), \;\; u_s \ge 0, \;\; \sum_{m \in K} z_m \le 1 \;\; \forall K$$

At the optimum the bracket is the lower-tail $\mathrm{CVaR}_\alpha$: the mean of the worst
$\alpha$ fraction of the realisations, the boundary realisation counted fractionally.
`lambda_ev=1` is expected-value selection and `lambda_ev=0` maximizes the CVaR alone.
Candidates with a negative mean stay in the MIP because they can lift the tail.

`method` picks how the solver carries the realisations; both methods return the exact
portfolio CVaR optimum within the gaps of `mip` and honour `mip.time_limit_s`. The default
`method="coupled"` solves the programme above as one MIP over all viable candidates, with a
dense row per realisation. `method="benders"` keeps those rows out. Its master MIP holds the
clique and level rows, one column $\theta$ for the CVaR, and the cuts

$$\theta \le \sum_s q_s V_s(z),$$

where $q$ puts $1 / (\alpha S)$ on the worst $\lfloor \alpha S \rfloor$ realisations of an earlier
master selection and the remainder on the next one. Each round solves the master, computes
the true CVaR of its selection, and adds the cut at that selection. The loop stops when the
master's $\theta$ equals that CVaR or the gap between the best true objective and the
smallest master bound closes. The report sums nodes and LP iterations over the master
solves. On the seeded vein benchmark in the README, the coupled MIP was faster at 636
candidates $\times$ 50 realisations and Benders at 1,488 $\times$ 100 and above; other models
are not measured. `probability_target` rejects,
before the MIP, every candidate that passes in fewer than that fraction of the realisations.
A realisation passes when the stope value is positive, its diluted grade is at or above
`cutoff_grade`, and, when `max_waste_fraction` is set, its waste fraction is within that
limit; `rejections["probability_target_failed"]` marks the rejected candidates.
With a `domain` (or `rules.allowed_domains`), a realisation also fails when the stope's
rock blocks carry code -1, a code outside `allowed_domains`, or (without
`allowed_domains`) two codes.

Density and domain can change between realisations: pass
`grade_realisations["density"]` or `domain` with the shape of the grades. The values
$V = \Phi G$ then use each realisation's tonnes.

`recourse` sets where each realisation sends a blasted stope. The default,
`"always_mill"`, mills every stope in every realisation, so a stope's value is linear in
its grade and its expected value is the value at the mean grade. `"cutoff_waste"` mills a
stope when its diluted grade in that realisation is at or above `cutoff_grade`. Below the
cut-off the stope goes to waste: it pays its mining cost and its development cost $D$,
with no processing cost and no revenue (Nhleko, Mabala and Musingwini, SMP2026
proceedings, p607). `"best_destination"` takes the better of the two routes in each
realisation. With $T_{m,s}$ and $M_{m,s}$ the diluted tonnes and metal of stope $m$ in
realisation $s$, $p$ the net metal price, and $c_m$ and $c_p$ the mill's mining and
processing cost per tonne,

$$v_{m,s} = \begin{cases} p\,M_{m,s} - (c_m + c_p)\,T_{m,s} - D & \text{milled} \\ -c_w\,T_{m,s} - D & \text{waste} \end{cases}$$

A wasted tonne costs $c_w$, the `mining_cost_per_t` of the waste destination of `econ`,
or the mill's mining cost when `econ` has no waste destination. Declare it: a waste
destination left at its default cost of 0 raises `InvalidInput` under a waste route. `"best_destination"` switches at the
marginal cut-off $(c_m - c_w + c_p) / p$ and is worth at least the other two rules in
every realisation. A `cutoff_grade` above that marginal grade makes `"cutoff_waste"` waste
stopes that would lose less in the mill, so its values can fall below the linear ones.
The library routes every candidate before the MIP, so both methods solve the programme
above with other coefficients and keep their proven bound.

Both waste routes assume you know the realised grade of a stope when you blast it. Grade
control sees less than that, so read the values under `"cutoff_waste"` and
`"best_destination"` as an upper bound on what it can deliver. They need
`objective="total_subject_to_cutoff"`, because the excess-metal objective holds no cost
to price the waste route.

The result carries `expected_value`, `cvar`, `alpha`, and `scenario_values` (the net value
in each realisation). Its reserve tables use the mean density and the tonnage-weighted
mean grade of the realisations, so tonnes and metal are the realisation means and
`by_stope["value"]` sums to the expected value before level costs. With a domain per
realisation, `by_domain` adds each realisation's tonnes and metal to its own domain.
`scenario_milled_tonnes`, `scenario_waste_tonnes`, and `scenario_milled_metal` hold the mill
feed and the waste of the selection in each realisation; the two tonnages add up to the
blasted tonnes. Under a waste route `by_stope["value"]` is the mean value of each stope
over the realisations, and the tonnes and metal columns still count all blasted rock. The
[Stope selection](../examples/04-stope-selection.md) example runs the three rules on a
lean case and checks both balances.

`stope_cvar_frontier(...)` traces the expected value versus CVaR trade-off by the
epsilon-constraint method. The first point maximizes expected value; each next point
maximizes expected value subject to $\mathrm{CVaR}_\alpha \ge \varepsilon_{q+1}$ with

$$\varepsilon_{q+1} = \mathrm{CVaR}_\alpha(z^{(q)}) + 10^{-3} \, \Delta_{\mathrm{CVaR}}$$

and $\Delta_{\mathrm{CVaR}}$ the CVaR range between the expected-value optimum and the CVaR
optimum. The loop stops at the largest CVaR, when no selection meets the constraint, or
after `max_points` (at most 25) points, and returns the non-dominated points by ascending
CVaR. Selection is binary, so the frontier can hold points below the chord joining their
neighbours; no weighted sum $\lambda E + (1 - \lambda) \mathrm{CVaR}$ reaches them, and a
sweep of `lambda_ev` misses them. A non-dominated point closer than
$10^{-3} \Delta_{\mathrm{CVaR}}$ in CVaR to the previous one can be skipped. Pass
`MipSettings(rel_gap=0.0)` for exactly non-dominated points.

## Design alternatives

A mine design chooses between layouts that cannot coexist. Two sets of levels at different
base elevations overlap vertically. Two drift layouts on one elevation, shifted along
strike, cut the same rock into different stopes. MacRae and Petro (SMP2026 proceedings,
p592 to p596) give each layout a binary variable, charge its development once, and let the
optimizer choose among them together with the stopes. `level_opening_costs` on
`select_stopes` covers one fixed set of levels; design alternatives cover the choice
between sets.

Generate one pool per alternative, each on its own `StopeFramework` over the same block
model, and pass them to `merge_stope_pools` as `(framework, rules, pool, level_designs)`.
`level_designs` maps a level of that framework to a design id. Three more arguments
describe the designs:

- `design_costs={design: cost}` is the opening cost $C_d \ge 0$, paid once.
- `design_parents={child: parent}` lets a child open only with its parent, for example a
  drift layout with its elevation. A parent can have a parent of its own.
- `design_conflicts=[(a, b), ...]` lists sets of designs of which a selection takes at
  most one. A conflict on a parent also separates its children.

`merge_stope_pools` renumbers the candidates, each id plus the offset of its part
(`offsets`), and builds one conflict graph. Inside a part the conflicts are those of
`build_pillar_conflicts`. Across parts the library compares the world envelopes of two
candidates whose designs can both be selected. They conflict when the envelopes overlap,
when they are closer than the pillar width, or, in `"pillar"` mode, when they touch. The
width is `rib_pillar_m` when the elevation ranges of the two levels overlap and
`sill_pillar_m` otherwise; `substope_pillar_m` applies inside a part only. A pair whose
designs exclude each other gets no edge, because the design conflict keeps the two apart.

`select_stope_designs(design_pool, econ, model)` solves

$$\max_{z, y} \sum_m v_m z_m - \sum_d C_d y_d \quad \text{s.t.} \quad \sum_{m \in K} z_m \le 1, \quad z_m \le y_{d(m)}, \quad y_d \le y_{p(d)}, \quad \sum_{d \in K_D} y_d \le 1$$

with $z_m, y_d \in \{0, 1\}$, $d(m)$ the design of candidate $m$, $p(d)$ the parent of
design $d$, $K$ the cliques of the merged graph, and $K_D$ the design conflict sets. The
decomposition stays exact: the candidates of one design share a component, and so do the
designs that a parent link or a conflict set joins. The report sums the incumbents and the
proven bounds of the components, as `select_stopes` does. With one design per level, ids
ascending with the level index, no parents, and no conflict sets, the MIP is the level MIP
of `select_stopes`: the two calls return the same stopes, incumbent, and bound.

`select_stope_designs_cvar` adds the same variables and rows to the CVaR programme above,
under `method="coupled"` or `"benders"`. A selected design pays its cost in every
realisation.

The result is a `StopeDesignSelection`. It holds `selected_ids` in merged ids,
`selected_designs`, the MIP `report`, the `by_design` table, and `parts`, one
`StopeSelectionResult` per framework with the reserve tables and solids of its stopes. The
`value` columns of the parts count the stopes alone; `expected_value` and
`scenario_values` on the joint result subtract the opening costs. `shared_faces` and
`by_stope["is_primary"]` follow touching pairs across frameworks, and `vertical_arcs` stay
inside each part. The design calls take neither `fractions` nor a sub-blocked model.
Performance: not measured.

## Inventory over realisations

`select_stopes_cvar` commits to one layout before anyone knows the grades. An early
underground study also asks how many tonnes each level is likely to hold, whichever stopes
end up mined there. Elkington and Santos (SMP2026 proceedings, p254 to p256) optimise
mineable shapes on every realisation and read the inventory by level. In their case study
the stope outlines move from one realisation to the next and the tonnes by level move less.

`solve_realisation_stopes(framework, rules, pillars, econ, model, grade_realisations)` runs
that study. Realisation $s$ gets its own candidates from `generate_stope_candidates`, its
own conflict graph and its own exact selection, so `results[s]` is the
`StopeSelectionResult` those three calls return on realisation $s$ alone, with its MIP
report and proven bound. Stope ids number the pool of their realisation: one id names
different shapes in two results. The `RealisationStopes` result also holds

- `inclusion_probability`, one value per block: the share of the realisations in which the
  diluted solids of the selected stopes hold more than $10^{-9}$ of the block's volume,
- `by_realisation` and `level_by_realisation`: `n_stopes`, `diluted_tonnes`,
  `diluted_metal`, `diluted_grade` and `value` of each layout and of each of its levels,
- `summary` and `level_summary`: the `_mean`, `_min`, `_max` and one `_p<percent>` per
  level of `quantiles` for each of those totals.

A level without a stope in a realisation counts 0 there, and the level rows add up to the
layout in every realisation. `value` sums the stope values from exact block fractions, net
of level opening costs; the MIP objective in `results[s].report` uses the candidate values
of the pool, as [Exact reserves](#exact-reserves) explains. The quantile at level $q$ is the
smallest total whose cumulative frequency reaches $q$. `diluted_grade_mean` averages the
grades of the layouts; divide `diluted_metal_mean` by `diluted_tonnes_mean` for the grade
of the mean inventory.

`stope_risk_profile(layouts, econ, model, grade_realisations, recourse=...)` holds the
layout fixed. Realisation $s$ cuts stope $m$ out of its own density and grade with the
stope's exact diluted fractions $\phi_{m,b}$,

$$T_{m,s} = \sum_b \phi_{m,b} V_b \rho_{b,s}, \qquad Q_{m,s} = \sum_b \phi_{m,b} V_b \rho_{b,s} g_{b,s},$$

and routes it by `recourse` as the CVaR selection does. The result is a
`StopeRiskProfile` of six tables: `summary` and `by_realisation` for each layout,
`level_summary` and `level_by_realisation` for its levels, `stope_summary` and
`stope_by_realisation` for its stopes. Their totals are `diluted_tonnes`, `diluted_metal`,
`diluted_grade`, `milled_tonnes`, `milled_metal` and `value`. Three balances hold:

- stopes add up to their level and levels to the layout in every realisation, a level's
  value being net of the opening cost the layout paid for it,
- the mean of $T$ and $Q$ over the realisations equals the reserves on the mean density and
  the tonnage-weighted mean grade, which are the `by_level` columns of
  `select_stopes_cvar`,
- with the `recourse` a CVaR layout was selected under, `value` per realisation equals its
  `scenario_values`.

Pass several layouts, or the `RealisationStopes` itself, for a cross-evaluation: the rows
with `layout` $k$ hold layout $k$ in every realisation. Both functions read equally likely
realisations. `solve_realisation_stopes` generates and selects $S$ times, one realisation
after the other, and `stope_risk_profile` rejects a layout selected with `fractions`,
which a result does not keep. Performance: not measured.

## Exact reserves

Reserves come from the exact volume of each stope part inside each block: the library clips
each world parallelepiped against the block boxes and integrates the clipped polyhedron.
`stope_block_fractions(framework, rules, candidate)` returns those fractions. Selected
stopes have disjoint solids, so their fractions sum to at most one per block, and

- `designed_tonnes + skin_tonnes == diluted_tonnes` on every stope,
- `by_stope`, `by_level`, and `by_domain` sum to the same tonnes and metal, equal to
  $\sum_b \phi_b \rho_b V_b$ and $\sum_b \phi_b \rho_b V_b g_b$.

Reserve values are recomputed from these exact tonnes and metal, less
`rules.stope_development_cost` per stope; the selection itself uses the candidate values of
the pool. Pass `fractions={stope_id: (core, diluted)}` to use dense
fractions from another solid engine, for example a mesh block-fraction routine applied to
`to_solids()`.

## Handoff to scheduling

- `to_solids(part="diluted")` returns closed, outward-wound triangle meshes (protocol kind
  `mesh`), one per selected stope, built from the lattice boundary of the stope boxes.
  On a model-derived framework each section gets its own closed shell in its own frame,
  so the mesh is a list of shells whose enclosed volume equals the section volumes the
  reserves integrate.
- `shared_faces` lists selected pairs that touch (`"fill"` mode) and `by_stope["is_primary"]`
  two-colours them for primary and secondary sequencing.
- `vertical_arcs` lists `(upper, lower)` selected pairs on adjacent levels whose strike
  spans overlap.
- `by_stope` carries `backfill_volume_m3` (exact diluted solid volume) and
  `cure_lag_days`.

## Solvers

`solve_lp` and `solve_mip` expose the revised dual simplex and the branch-and-bound solver
on a dense constraint matrix. `LpResult.row_duals` holds the derivative of the optimal
objective with respect to each row's active bound. Rust code reaches the same solvers
through `mineplanning_solver::{LpModel, SimplexSolver, MipModel, BranchAndBoundSolver}`.

The simplex keeps a sparse LU factorization of the basis (singletons first, then
Markowitz order, threshold pivoting at 0.1) current with Forrest-Tomlin updates. It
rebuilds the factors when the non-zeros that updates added have cost more than a rebuild,
after 500 updates, or when an entering column's residual exceeds `1e-8`. Pricing is dual
steepest edge. The ratio test flips boxed variables to their other bound while the dual
objective still improves (bound flipping). A reduced cost that ends on the wrong side of
zero within the tolerance is set to zero by shifting its cost, so rounding steps cannot add
up to a cycle. After 50 pivots without a better dual objective the solver perturbs the costs
deterministically. The model's own costs come back before a solution is reported, and a
solve that keeps stalling ends on an exact ratio test with Bland's rule.

The branch-and-bound solver starts with a presolve. It tightens integer bounds, removes
fixed columns and redundant rows, and absorbs set-packing rows that lie inside another
one. At the root it runs up to five separation rounds on the conflict graph of the
set-packing rows. Each round adds violated clique inequalities; a round with none
separates odd-cycle cuts instead. Summing the conflict rows $x_a + x_b \le 1$ along an
odd cycle $C$ gives $\sum_{v \in C} 2 x_v \le |C|$, a $\{0, \tfrac12\}$ Chvatal-Gomory
combination, and mixed-integer rounding at divisor 2 turns it into
$\sum_{v \in C} x_v \le (|C| - 1)/2$. On these binary rows MIR and Chvatal-Gomory
rounding give the same cut. A shortest odd closed walk through each fractional column,
with edge weights $1 - x_a - x_b$, finds the most violated cycle through it. On an odd
hole such as $C_7$ the LP bound $7/2$ drops to the integer optimum 3 at the root. Branching uses reliability
pseudocosts with strong branching. Every 16th node on a pure integer model runs
LP-guided rounding with 1-swap and 2-swap moves. Nodes are solved in rounds of eight
across `MipSettings(threads=...)` workers (0, the default, uses every core) and merged in
node order. The tree, the incumbent and the bound therefore do not depend on the thread
count. `seed` breaks ties between equally scored branching candidates. Only
`time_limit_s` can make two runs differ. Performance: not measured.

## Example

The vein of the [stope candidates](stope-candidates.md#example) page, with a grade that varies along strike:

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
    "columns": {
        "density": np.full(cx.size, 2.85),
        "au": np.where(np.abs(w - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(iy.ravel() / 3.5) ** 2, 0.4),
    },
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
```

```text

```

Pillars of 4 m between stopes on one level and 5 m between levels, solved to a zero gap:

```python
pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
sel = mp.select_stopes(fw, rules, pool, graph, econ, model, mip=mp.MipSettings(rel_gap=0.0))
print(graph)
print(f"{len(sel.selected_ids)} stopes, {sel.report.status}, value {sel.by_stope['value'].sum():,.0f}")
```

```text
ConflictGraph(52 candidates, 1286 edges, 9 cliques, 1 components)
2 stopes, optimal, value 855,156
```

A development cost of 150,000 per stope goes on the rules that generate the pool. Two
stopes would pay 300,000 on the 855,156 above, and one longer stope keeps more:

```python
costed = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),
    cutoff_grade=2.5,
    grade_attr="au",
    stope_development_cost=150_000.0,
)
pool_c = mp.generate_stope_candidates(fw, costed, econ, model)
graph_c = mp.build_pillar_conflicts(fw, costed, pool_c, pillars)
sel_c = mp.select_stopes(fw, costed, pool_c, graph_c, econ, model, mip=mp.MipSettings(rel_gap=0.0))
print(f"{len(sel_c.selected_ids)} stopes, value {sel_c.by_stope['value'].sum():,.0f}")
```

```text
1 stopes, value 629,969
```

The exact block fractions of the selected stopes never sum past one block, and the stope table balances against them:

```python
phi = np.zeros(cx.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
tonnes = (phi * size.prod() * 2.85).sum()
print(
    f"largest block fraction {phi.max():.3f}, tonnes balance: {np.isclose(sel.by_stope['diluted_tonnes'].sum(), tonnes)}"
)
```

```text
largest block fraction 1.000, tonnes balance: True
```

A second set of levels starts half a level higher, with its drifts on the section lines or
1 m along strike from them. Opening that elevation with either drift layout costs less than
opening a level of the first set:

```python
frames, pools = [], []
for shift, sections in ((0.0, 10), (1.0, 9)):
    alt = mp.StopeFramework.planar(
        model,
        origin=(-7.5 / np.tan(np.radians(dip)), shift, 7.5),
        strike_deg=0.0,
        dip_deg=dip,
        section_spacing_m=2.0,
        level_interval_m=15.0,
        cell_m=1.0,
        u_count=sections,
        v_count=1,
        w_count=30,
    )
    frames.append(alt)
    pools.append(mp.generate_stope_candidates(alt, rules, econ, model))
merged = mp.merge_stope_pools(
    [
        (fw, rules, pool, {0: 0, 1: 1}),
        (frames[0], rules, pools[0], {0: 20}),
        (frames[1], rules, pools[1], {0: 21}),
    ],
    pillars,
    design_costs={0: 30_000.0, 1: 30_000.0, 10: 12_000.0, 20: 8_000.0, 21: 6_000.0},
    design_parents={20: 10, 21: 10},
    design_conflicts=[(0, 10), (1, 10), (20, 21)],
)
joint = mp.select_stope_designs(merged, econ, model, mip=mp.MipSettings(rel_gap=0.0))
r = joint.report
print(merged)
print(f"designs {joint.selected_designs.tolist()}: {len(joint.selected_ids)} stopes, {r.status}")
print(f"incumbent {r.incumbent:,.0f}, bound {r.bound:,.0f}")
```

```text
StopeDesignPool(3 parts, 100 candidates, 5 designs, 1822 edges)
designs [10, 20]: 2 stopes, optimal
incumbent 830,423, bound 830,423
```

Eight seeded realisations scale the grade of each strike section. One layout per
realisation gives the spread of the tonnes by level, and the fixed selection above gives
the spread of its own value. The sill pillar keeps a layout on one level of this two-level
model, and each of the eight realisations picks level 1:

```python
rng = np.random.default_rng(7)
sims = model["columns"]["au"][:, None] * rng.lognormal(-0.08, 0.4, size=(10, 8))[iy.ravel()]
exact = mp.MipSettings(rel_gap=0.0)
inventory = mp.solve_realisation_stopes(fw, rules, pillars, econ, model, {"au": sims}, mip=exact)
print(inventory)
lv = inventory.level_summary
mined = (inventory.level_by_realisation["n_stopes"].reshape(len(lv), 8) > 0).sum(axis=1)
for row in range(len(lv)):
    low, high = lv["diluted_tonnes_p10"][row], lv["diluted_tonnes_p90"][row]
    print(f"level {lv['level'][row]}: mined in {mined[row]} of 8 layouts, diluted tonnes P10 {low:,.0f}, P90 {high:,.0f}")
prof = mp.stope_risk_profile(sel, econ, model, {"au": sims})
s = prof.summary
print(f"fixed layout: value P10 {s['value_p10'][0]:,.0f}, P90 {s['value_p90'][0]:,.0f}")
levels = prof.level_by_realisation["diluted_metal"].reshape(len(prof.level_summary), 8)
print(f"levels add up: {np.allclose(levels.sum(axis=0), prof.by_realisation['diluted_metal'])}")
```

```text
RealisationStopes(8 realisations, 410 blocks in at least one layout)
level 0: mined in 0 of 8 layouts, diluted tonnes P10 0, P90 0
level 1: mined in 8 of 8 layouts, diluted tonnes P10 3,552, P90 4,706
fixed layout: value P10 565,981, P90 983,145
levels add up: True
```

The solvers on their own: five stopes in a ring, each in conflict with its two neighbours.

```python
# Five stopes in a ring, each conflicting with its two neighbours: the LP bound is 2.5, the MIP finds 2.
k = 5
ring = np.zeros((k, k))
for j in range(k):
    ring[j, [j, (j + 1) % k]] = 1.0
args = (np.ones(k), ring, np.full(k, -np.inf), np.ones(k), np.zeros(k), np.ones(k))
lp = mp.solve_lp(*args, sense="maximize")
report, x = mp.solve_mip(*args, np.ones(k, dtype=bool), sense="maximize")
print(f"LP {lp.objective:.2f}, MIP {report.incumbent:.2f} ({report.status})")
```

```text
LP 2.50, MIP 2.00 (optimal)
```

The full script, with its checks and printed output, is on the [Stope selection](../examples/04-stope-selection.md) example page.
