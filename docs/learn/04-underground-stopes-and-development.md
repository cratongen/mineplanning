# Stopes and development

Underground mines do not strip overburden; they carve discrete excavations (**stopes**) along an orebody, leave **pillars** to keep the ground standing, and drive **declines, accesses, and ore drives** to reach every opened level.

!!! learn "What you'll learn"
    - How a `StopeFramework` aligns an oriented `(u, v, w)` lattice with a dipping vein.
    - Why planned dilution skins are evaluated before comparing a candidate stope against cut-off grade.
    - How pillar rules form a `ConflictGraph` solved by an in-house branch-and-cut MIP.
    - How graded 3D Dubins paths lay out declines and feed development cost back into stope selection.

## Three coupled underground decisions

<figure class="bt-figure">
--8<-- "svg/l04-stopes-and-development.svg"
<figcaption><b>Figure 1.</b> Left: a stope on a dipping vein includes hangingwall, footwall, crown, and sill dilution skins. Centre: rib and sill pillars create conflict edges between competing candidates. Right: a graded 3D Dubins decline links the surface portal to level accesses and footwall ore drives.</figcaption>
</figure>

### 1. Oriented stope frameworks and dilution skins

A regular north-east-up block model cuts obliquely across a steeply dipping vein. `StopeFramework.planar` defines a local coordinate system: `u` along strike, `v` by mining level, and `w` across the vein from footwall to hangingwall. `generate_stope_candidates` runs section dynamic programming across candidate strike lengths and wall positions, adding hangingwall, footwall, crown, and sill **dilution skins** (`skins_m`) before checking minimum/maximum width and diluted cut-off grade.

### 2. Pillar conflicts and MIP stope selection

Two candidate stopes cannot both be mined if they overlap or come closer than the required rib pillar (along strike), sill pillar (between adjacent levels), or substope pillar. `build_pillar_conflicts` encodes every violation as an edge in a `ConflictGraph`, and `select_stopes` solves a mixed-integer program (MIP) with clique and odd-cycle cuts to pick the highest-value compatible subset while paying a fixed opening cost for each opened level.

### 3. Graded Dubins declines and cost feedback

Reaching opened levels requires a spiral decline that obeys a minimum turn radius $R_{\min}$ and maximum truck gradient $g_{\max}$ (typically 1 in 7), stays outside `stope_standoff_m`, and branches into level accesses and footwall ore drives. Because development cost depends on **which levels are opened**, `optimize_stopes_with_development` iterates between MIP stope selection and `design_underground_development`, feeding actual heading costs back as `level_opening_costs` until the layout converges.

??? math "The math: conflict-graph MIP and 3D Dubins length"
    Let $x_i \in \{0, 1\}$ choose stope candidate $i$ with net value $v_i$, and $y_\ell \in \{0, 1\}$ open mining level $\ell$ at fixed development cost $F_\ell$:

    $$\max \sum_{i} v_i x_i - \sum_{\ell} F_\ell y_\ell$$

    subject to $x_i + x_j \le 1$ for every pillar conflict edge $(i, j) \in E$, and $x_i \le y_{\ell(i)}$ for every stope $i$ on level $\ell(i)$.

    For a decline leg joining two 3D poses with elevation drop $|\Delta z|$, minimum centreline radius $R_{\min}$, tunnel width $W$, and maximum inside-wall gradient $g_{\max}$, keeping the inside wall within $g_{\max}$ limits the elevation change along turns of total angle $\theta_{\text{turn}}$ (radians) to $g_{\max}\!\left(L_{\text{plan}} - \frac{W}{2}\theta_{\text{turn}}\right)$. The required planar length therefore satisfies:

    $$L_{\text{plan}} \ge \max\!\left(L_{\text{Dubins, 2D}}(R_{\min}),\; \frac{|\Delta z|}{g_{\max}} + \frac{W}{2}\theta_{\text{turn}}\right)$$

    which reduces to $\max(L_{\text{Dubins, 2D}}(R_{\min}), |\Delta z|/g_{\max})$ when $W = 0$. When elevation controls length, `dubins_path_3d` inserts smooth helical loops of radius $R \ge R_{\min}$ so the decline reaches the target pose at exact inside-wall grade.

## Worked example: coupled stopes and decline

On the six-level Archean orogenic gold vein (`mp.datasets.orogenic_au_vein(n_levels=6)`, `74 deg` dip, `180 m` strike, `545` viable candidates, `17,823` pillar conflict edges), coupling stope selection with a graded 3D Dubins decline lays out `2.33 km` of underground development and verifies exact clearance and capital payback:

```python
bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
pool = mp.generate_stope_candidates(bundle["framework"], bundle["rules"], bundle["econ"], bundle["model"])
graph = mp.build_pillar_conflicts(bundle["framework"], bundle["rules"], pool, bundle["pillars"])
sel, layout, passes = mp.optimize_stopes_with_development(
    bundle["framework"],
    bundle["rules"],
    pool,
    graph,
    bundle["dev_rules"],
    bundle["econ"],
    bundle["model"],
    mip=mp.MipSettings(rel_gap=1e-4, abs_gap=1e-6),
)
print(f"pool={pool}, graph={graph}")
print(f"selected={len(sel.selected_ids)} stopes, development={layout.n_segments} headings, {layout.segments['length_m'].sum():.1f} m")
print(f"pass 0 net=${passes[0].net_value / 1e6:.2f}M -> final net=${passes[-1].net_value / 1e6:.2f}M")
```

```text
pool=StopeCandidatePool(594 candidates, 545 viable), graph=ConflictGraph(545 candidates, 17823 edges, 144 cliques, 1 components)
selected=18 stopes, development=30 headings, 2325.2 m
pass 0 net=$103.30M -> final net=$102.97M
```

![Selected stopes and graded Dubins decline](images/l04_stopes_and_decline.png)

The converged development design builds `30` headings (`2,325.2 m` of 1:7 decline legs, level accesses, and footwall ore drives at `29.01 m` minimum stope clearance), charging `$10.71M` of capital development directly against `$114.01M` of stope margin to leave `$103.30M` net value across `276.1 kt @ 6.13 g/t Au`.

!!! key "Key idea"
    Never optimize underground stopes in isolation from access development. Even a tiny change in which levels open can swing total capital by hundreds of metres of decline.

!!! pitfall "Pitfall"
    Choosing `mode="fill"` with `rib_pillar_m=0.0` removes rib-pillar conflicts between touching stopes, which lets the solver split a vein into many short stopes unless you also specify `stope_development_cost` per stope (drawpoint, slot raise, and crosscut).

!!! check "Check before you move on"
    - Does every selected stope pair have zero edges in `graph.edges`?
    - Do `sel.by_stope`, `sel.by_level`, and `sel.by_domain` sum to exact `stope_block_fractions` totals?
    - Is `layout.min_stope_clearance_m >= dev.stope_standoff_m` and is `layout.precedence_arcs` acyclic?

!!! seealso "See also"
    - Guides: [Stope candidates](../guide/stope-candidates.md), [Stope selection](../guide/stope-selection.md), [Underground development](../guide/underground-development.md)
    - Case study: [2. Underground vein stopes and decline](../case-studies/02-underground-vein-stopes-and-decline.md)
    - Next chapter: [5. Uncertainty and risk](05-uncertainty-and-reconciliation.md)
