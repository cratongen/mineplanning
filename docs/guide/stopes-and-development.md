# Underground stopes and development

Underground planning links three coupled decisions: shaping candidate stopes on an oriented vein lattice, picking a non-conflicting stope set under pillar and risk rules, and driving graded 3D development to reach every opened level.

## Stope frameworks and candidate generation

`StopeFramework` lays a 3D `(u, v, w)` lattice across a vein: `u` along strike in steps of `section_spacing_m`, `v` by level of height `level_interval_m`, and `w` across the orebody in cells of `cell_m`.

- Use `StopeFramework.planar` for a constant strike azimuth (clockwise from `+y`) and dip angle $\alpha \in (0^\circ, 180^\circ)$. `origin` is the footwall corner of the bottom level at `u = 0`. A horizontal wall pair $(f_k, h_k)$ has true mining thickness $t_k = (h_k - f_k) \sin\alpha$. Because constant-`w` planes lean by $\cot\alpha$, leave enough block-model margin on the footwall side.
- Use `StopeFramework.model_derived` to unfold the lattice along local mid-surface points and unit normals (`u_count * v_count` rows with `v` fastest). Because `w` already runs normal to the vein, $t_k = h_k - f_k$ is the true thickness directly.

`StopeRules` requires all four dilution skin thicknesses `skins_m = (fw, hw, roof, floor)` plus `length_m`, `true_width_m`, `cutoff_grade`, and `grade_attr`. Skins do not count toward minimum true width. The evaluator reads actual block grades and densities inside all four skins rather than assuming barren host rock, so every candidate obeys exact balances: `designed_tonnes + skin_tonnes == diluted_tonnes` and `designed_metal + skin_metal == diluted_metal`.

For each level and strike window `[u_start_idx, u_end_idx)`, `generate_stope_candidates` runs section dynamic programming over valid wall pairs subject to `wall_step_cells`. Under `objective="total_subject_to_cutoff"`, it checks the dollar-maximizing path first, then bisects a Lagrangian cut-off multiplier if needed. Every candidate runs all checks without short-circuiting and logs failures in `candidate.reject_reasons` and `pool.rejection_summary()`.

Optional rules guard geometry and capital:

- `max_dip_change_deg` and `max_strike_change_deg` bound orientation swings between adjacent sections on model-derived frameworks.
- `max_exclusion_fraction` caps overlap with excluded blocks passed via `exclusion=` (old workings or crown pillars).
- `stope_development_cost` deducts a fixed cost $D$ per stope (slot raise and drawpoint) from candidate `value`, favoring fewer longer stopes when two short stopes would pay $D$ twice.

To cover grade uncertainty, generate pools on E-type, P10, and P90 fields and merge them with `union_stope_pools`.

## Pillar conflicts, MIP selection, and exact reserves

`build_pillar_conflicts(framework, rules, pool, pillars)` compares every pair of viable mined envelopes (core plus skins) using exact Euclidean distances $d_{mn}$. `PillarRules` sets `mode` (`"pillar"` or `"fill"`), `rib_pillar_m` (same level), `sill_pillar_m` (different levels), and optional `substope_pillar_m` (same strike window across levels). Two candidates conflict when:

$$\text{overlap} \;\lor\; 0 < d_{mn} < W_p \;\lor\; (d_{mn} = 0 \land \text{mode} = \texttt{"pillar"})$$

In `"fill"` mode, touching stopes stay compatible (`ConflictGraph.touching`) and two-colouring labels primary and secondary stopes (`by_stope["is_primary"]`). Odd touching cycles appear as errors in `findings`. A greedy clique cover over the conflict graph tightens the LP relaxation, and single-level interval graphs solve integrally at the root.

`select_stopes` decomposes non-conflicting candidates into connected components and solves a set-packing MIP per component with optional `level_opening_costs`:

$$\max \sum_m v_m z_m - \sum_\ell C_\ell y_\ell \quad \text{s.t.} \quad \sum_{m \in K} z_m \le 1 \;\; \forall K, \qquad z_m \le y_{\ell(m)}$$

Reserves integrate exact clipped polyhedron volumes per block (`stope_block_fractions`), supporting both regular and `"subblocked"` models. `by_stope`, `by_level`, and `by_domain` match $\sum_b \phi_b \rho_b V_b$ and $\sum_b \phi_b \rho_b V_b g_b$ to floating-point precision. `to_solids()` exports closed outward-wound `Mesh` solids, `shared_faces` lists touching fill pairs, and `vertical_arcs` lists `(upper, lower)` pairs with overlapping strike spans.

## Risk-aware selection, recourse, and design alternatives

`select_stopes_cvar` optimizes $\lambda \mathbb{E}[V(z)] + (1 - \lambda)\mathrm{CVaR}_\alpha(V(z))$ over $S$ equally likely grade realisations (`(N, S)` or `(S, N)`), with optional per-realisation `density` and `domain` arrays.

- `method="coupled"` solves one MIP with a dense row per realisation. `method="benders"` keeps realisation rows out of the master MIP and adds exact L-shaped CVaR cuts until convergence. Both honour `MipSettings(time_limit_s=...)` and match within gap tolerance.
- `recourse` sets post-blast routing per realisation: `"always_mill"` (linear default), `"cutoff_waste"` (wastes stopes below `cutoff_grade` at waste mining cost `c_w`), or `"best_destination"` (picks the higher-value route per realisation). Declare a positive waste `mining_cost_per_t` on `econ` when using waste recourse. Read waste-recourse values as an upper bound on grade control.
- `stope_cvar_frontier` traces the exact Pareto frontier by the epsilon-constraint method, finding non-supported binary solutions that weighted-sum sweeps miss.

To compare competing level elevations or shifted drift layouts, generate one pool per alternative, join them with `merge_stope_pools(..., design_costs=..., design_parents=..., design_conflicts=...)`, and solve with `select_stope_designs` or `select_stope_designs_cvar`.

To measure inventory spread across geological ensembles, call `solve_realisation_stopes` (one exact layout per realisation, returning `inclusion_probability` and per-level quantile tables) and `stope_risk_profile` (cross-evaluating fixed layouts across every realisation).

## Underground development

`dubins_path_2d(start, end, min_radius_m)` computes the shortest constant-curvature path among all six words (`LSL`, `LSR`, `RSL`, `RSR`, `RLR`, `LRL`) using four-quadrant `atan2`. `dubins_path_3d` adds elevation, `max_gradient`, and `tunnel_width_m`, keeping the inside wall at or below `max_gradient` via Chitsaz and LaValle's `"low"`, `"medium"`, and `"high"` altitude cases (inserting full helical loops when climb governs length).

`design_underground_development(framework, selection, rules)` lays out three heading types from `DevelopmentRules`:

1. Footwall ore drives offset by `footwall_drive_offset_m` along each opened level's stope span.
2. Level access junctions pushed out to at least `stope_standoff_m` with straight connectors to each drive tee.
3. A spiral graded Dubins decline visiting opened levels by elevation distance from the portal, shifted outward into the footwall until every sampled decline and access point clears all stope envelopes by `stope_standoff_m`.

`DevelopmentLayout` returns `segments` and `by_level` tables, acyclic `precedence_arcs` connecting headings to stopes, `to_polylines()`, and `to_tunnel_mesh()`.

`optimize_stopes_with_development` iterates between `select_stopes` and `design_underground_development`, feeding actual level decline and access costs back as `level_opening_costs` until a selection repeats or `max_iterations` is reached.

For mine-scale strategic siting, `locate_shaft_and_orepass` searches haul and tipping level tuples behind a shaft standoff line using convex Weiszfeld-Newton optimization, and `npv_access_junction` places a discounted twin-drawpoint junction.

## Solvers

`solve_lp` and `solve_mip` expose the pure-Rust revised dual simplex (sparse Markowitz LU, Forrest-Tomlin updates, steepest-edge pricing, bound flipping, perturbation with Bland fallback) and branch-and-bound solver (presolve, root clique and odd-cycle Chvatal-Gomory cuts, reliability pseudocosts, deterministic multi-threaded node rounds). Results do not depend on `MipSettings(threads=...)`.

## Worked example

Generate candidates on a dipping vein, select non-conflicting stopes, verify exact block fractions, and plan a graded 3D Dubins decline leg:

```python
import mineplanning as mp
import numpy as np

dip = 76.0
origin, size, count = np.array([-20.0, 0.0, -5.0]), np.array([1.0, 2.0, 5.0]), np.array([52, 10, 8])
iz, iy, ix = np.meshgrid(*(np.arange(c) for c in count[::-1]), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip))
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
pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
sel = mp.select_stopes(fw, rules, pool, graph, econ, model, mip=mp.MipSettings(rel_gap=0.0))

phi = np.zeros(cx.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
tonnes = (phi * size.prod() * 2.85).sum()
print(pool)
print(f"{len(sel.selected_ids)} stopes, {sel.report.status}, value {sel.by_stope['value'].sum():,.0f}")
print(f"balance: {np.isclose(sel.by_stope['diluted_tonnes'].sum(), tonnes)}")
```

```text
StopeCandidatePool(52 candidates, 52 viable)
2 stopes, optimal, value 855,156
balance: True
```

Compute a 60 m vertical drop with a 1 in 7 graded Dubins path and place an NPV-optimal access junction:

```python
path = mp.dubins_path_3d(
    (0.0, 0.0, 0.0, 90.0), (40.0, 30.0, -60.0, 270.0), min_radius_m=25.0, max_gradient=1 / 7
)
j = mp.npv_access_junction(
    (0.0, 0.0, 0.0),
    (900.0, 500.0, 0.0),
    (1000.0, -300.0, 0.0),
    value_1=60e6,
    value_2=40e6,
    cost_per_m=6000.0,
    advance_m_per_year=1560.0,
    discount_rate=0.10,
)
print(f"{path.word} {path.altitude_case}: plan {path.planar_length_m:.2f} m, {path.loop_count} loops")
print(j.case, [round(float(v), 1) for v in j.junction], f"NPV {j.npv:,.0f}")
```

```text
RSL high: plan 420.00 m, 1 loops
interior [599.7, 94.8, 0.0] NPV 83,659,744
```

Run the full underground recipes on the [Stopes and selection](../examples/03-stopes-and-selection.md) and [Underground development](../examples/04-underground-development.md) example pages.
