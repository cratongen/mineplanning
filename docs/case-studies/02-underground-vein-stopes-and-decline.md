# Underground vein stopes and decline

This study designs an underground sublevel open-stoping gold mine on the **Archean
Orogenic Au Vein** (`mp.datasets.orogenic_au_vein(n_levels=6)`): generating stope shapes
with planned dilution skins across plunging ore shoots, testing paste-fill stope sizing
against fixed per-stope development cost, coupling MIP stope selection with a graded 3D
Dubins decline until convergence, and optimizing a mine-scale deep hoisting shaft,
orepass, and twin-drawpoint junction.

!!! learn "Study scope and decision"
    - **Deposit**: `74 deg` dipping quartz-sulphide shear running `180 m` along strike
      across six `20 m` sublevels (`-320 m RL` to `-200 m RL`), with three steeply
      plunging high-grade shoots (`5` to `12 g/t Au`, `3` to `8 m` true width) separated
      by narrow low-grade pinch zones inside barren metabasalt (`0.14 g/t`).
    - **Economics & rules (2026 basis)**: Au `$90/g` (~`$2,800/oz`), `93%` recovery,
      `$65/t` stoping, `$32/t` processing and G&A, `2.8 g/t` diluted cut-off, `15` to
      `25 m` stope length, `0.5 m` wall and `0.3 m` crown/sill dilution skins, `25 m`
      decline standoff, and `1 in 7` maximum decline gradient.
    - **Key engineering question**: how do fixed per-stope capital costs reshape stopes
      in cemented paste-fill mode, and what net reserve remains once real 3D Dubins
      decline and access capital (`$10M+`) is charged back to the opened levels?

!!! step "Step 1: Oriented stope framework, candidates, and conflict graph"
    Load the six-level deposit bundle, align `StopeFramework.planar` to the `74 deg`
    shear, generate all viable stope shapes by section dynamic programming, and build the
    rib/sill pillar conflict graph:

```python
bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
pool = mp.generate_stope_candidates(bundle["framework"], bundle["rules"], bundle["econ"], bundle["model"])
graph = mp.build_pillar_conflicts(bundle["framework"], bundle["rules"], pool, bundle["pillars"])
```

```text
StopeCandidatePool(594 candidates, 545 viable), ConflictGraph(545 candidates, 17823 edges, 144 cliques, 1 components)
```

!!! step "Step 2: Paste-fill sensitivity to fixed per-stope development cost"
    In `fill` mode (`rib_pillar_m=0.0`), adjacent stopes along strike are mined in a
    primary/secondary paste-fill sequence. Charging a fixed development cost per stope
    (slot raise, drawpoint crosscut, brow preparation) pushes the MIP from 30 shorter
    stopes (`17.2 m` mean length) toward 20 longer stopes (`24.8 m`) that amortize
    fixed capital over larger blasts:

<div class="bt-compare" markdown>

| Fixed cost per stope | Selected stopes | Mean strike length (m) | Diluted tonnes (kt) | Optimal net value (M$) |
| --- | --- | --- | --- | --- |
| $0 | 30 | 17.2 | 336.0 | 129.49 |
| $250,000 | 24 | 21.5 | 336.0 | 123.49 |
| $500,000 | 22 | 23.0 | 330.1 | 117.89 |
| $800,000 | 20 | 24.8 | 325.3 | 111.59 |

</div>

![Coupled selected stopes in long-section and fill-mode cost sensitivity](images/cs02_stopes_and_cost_sensitivity.png)

!!! step "Step 3: Coupled stope selection and graded 3D Dubins decline"
    In `pillar` mode (`5 m` rib pillars, `5 m` sill pillars), run
    `optimize_stopes_with_development` from the upper-mine decline breakout at
    `(-185, 90, -180 RL)` so actual decline legs, level accesses, and footwall ore drives
    feed back as level opening costs until the stope selection converges:

```python
sel, layout, passes = mp.optimize_stopes_with_development(
    bundle["framework"],
    bundle["rules"],
    pool,
    graph,
    bundle["dev_rules"],
    bundle["econ"],
    bundle["model"],
    mip=exact,
)
```

```text
pass 0: 18 stopes, stope_val=$114.01M, opening=$10.71M, net=$103.30M
pass 1: 17 stopes, stope_val=$113.32M, opening=$10.35M, net=$102.97M
Final layout: 30 headings, 2325.2 m, volume=61,151 m3, clearance=29.01 m, reserves=276.1 kt @ 6.13 g/t Au (54.4 koz)
```

![Converged graded Dubins decline, level accesses, and ore drives](images/cs02_decline_and_infrastructure.png)

Across all six sublevels, the coupled solver produces `2,325.2 m` of lateral and decline
development (`61,151 m3` excavated rock, `$10.71M` opening cost) maintaining `29.01 m`
minimum clearance from every stope envelope (`>= 25 m` standoff). The converged layout
delivers `276.1 kt` diluted reserve at `6.13 g/t Au` (`54.4 koz` contained gold) and
`$103.30M` net margin after capital development.

!!! step "Step 4: Deep hoisting shaft, orepass, and twin-drawpoint NPV junction"
    At full mine depth across two declines serving 12 production levels (`-300` to
    `-900 m RL`, `26.2 Mt` ore), `locate_shaft_and_orepass` evaluates every valid
    `(haul_level, tipping_levels)` tuple behind the geotechnical standoff line, and
    `npv_access_junction` places a `-500 m RL` connector junction maximizing discounted
    NPV at `10%/yr`:

```text
haul=-600 RL, tips=(-500.0, -400.0), orepass=[255.1, 0.5], shaft=[834.5, -39.5], total=$57.83M (reserve=26.2 Mt)
NPV junction: interior at [535.9, 87.3, -500.0], links=[543.0, 487.4, 561.0] m, NPV=$140.98M
```

![Mine-scale hoisting shaft, orepass, and twin-drawpoint NPV junction](images/cs02_shaft_and_junction.png)

!!! key "Engineering decision"
    Fixed per-stope development costs change optimal stope strike length by `+44%`
    (`17.2 m` to `24.8 m`) while sacrificing only `3.2%` of ore tonnage (`336` to `325 kt`).
    Coupling stope MIP selection with graded 3D Dubins decline layout gives an exact,
    standoff-verified development bill (`2,325 m`, `$10.71M`) and acyclic heading-to-stope
    precedence ready for production scheduling.

!!! check "Invariants verified in this study"
    - Every selected stope pair is conflict-free, and `sel.by_level` matches exact `stope_block_fractions` tonnes and gold metal to `1e-11`.
    - `layout.min_stope_clearance_m` (`29.01 m`) satisfies `stope_standoff_m` (`25.0 m`).
    - `layout.precedence_arcs` forms a valid DAG where every stope waits for its level's decline leg, access crosscut, and footwall ore drive.
    - Closed swept tunnel mesh volume (`61,151 m3`) matches `sum(length_m * area_m2)` within `0.1%`.

!!! seealso "See also"
    - Guide: [Underground development and graded Dubins paths](../guide/underground-development.md)
    - Next case study: [3. Geological uncertainty and risk](03-geological-uncertainty-and-risk.md)
