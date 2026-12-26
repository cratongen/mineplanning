# Underground vein stopes and decline

This study designs a sublevel open-stoping gold mine on the Archean orogenic gold vein (`mp.datasets.orogenic_au_vein(n_levels=6)`). You generate stope shapes with planned dilution skins across plunging shoots, test paste-fill stope sizing against fixed per-stope development cost, couple MIP stope selection with a graded 3D Dubins decline until convergence, and site a deep hoisting shaft, orepass, and twin-drawpoint NPV junction.

!!! note "Study basis and question"
    - **Deposit:** `74 deg` dipping quartz-sulphide shear spanning `180 m` along strike across six `20 m` sublevels (`-320 m RL` to `-200 m RL`), with three plunging high-grade shoots (`5` to `12 g/t Au`, `3` to `8 m` true width) separated by narrow low-grade pinch zones in barren metabasalt (`0.14 g/t`).
    - **Economics and rules:** Au `$90/g`, `93%` recovery, `$65/t` stoping, `$32/t` processing and G&A, `2.8 g/t` diluted cut-off, `15` to `25 m` stope length, `0.5 m` wall and `0.3 m` crown and sill dilution skins, `25 m` decline standoff, and `1 in 7` maximum decline gradient.
    - **Engineering question:** How do fixed per-stope capital costs change stope lengths in paste-fill mode, and what net reserve remains after charging real 3D Dubins decline and access capital back to opened levels?

## Step 1: Oriented stope framework, candidates, and conflict graph

Load the six-level deposit bundle, align `StopeFramework.planar` to the `74 deg` shear, generate viable stope shapes by section dynamic programming, and build the rib and sill pillar conflict graph:

```python
bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
pool = mp.generate_stope_candidates(bundle["framework"], bundle["rules"], bundle["econ"], bundle["model"])
graph = mp.build_pillar_conflicts(bundle["framework"], bundle["rules"], pool, bundle["pillars"])
```

```text
StopeCandidatePool(594 candidates, 545 viable), ConflictGraph(545 candidates, 17823 edges, 144 cliques, 1 components)
```

## Step 2: Paste-fill sensitivity to fixed per-stope development cost

In `"fill"` mode (`rib_pillar_m=0.0`), adjacent stopes along strike run in a primary and secondary paste-fill sequence. Charging a fixed development cost per stope (slot raise, drawpoint crosscut, brow preparation) shifts the MIP from 30 shorter stopes (`17.2 m` mean length) to 20 longer stopes (`24.8 m`) that spread fixed capital across larger blasts:

<div class="bt-compare" markdown>

| Fixed cost per stope | Selected stopes | Mean strike length (m) | Diluted tonnes (kt) | Optimal net value (M$) |
| --- | --- | --- | --- | --- |
| $0 | 30 | 17.2 | 336.0 | 129.49 |
| $250,000 | 24 | 21.5 | 336.0 | 123.49 |
| $500,000 | 22 | 23.0 | 330.1 | 117.89 |
| $800,000 | 20 | 24.8 | 325.3 | 111.59 |

</div>

![Coupled selected stopes in long-section and fill-mode cost sensitivity](images/cs02_stopes_and_cost_sensitivity.png)

## Step 3: Coupled stope selection and graded 3D Dubins decline

In `"pillar"` mode (`5 m` rib pillars, `5 m` sill pillars), run `optimize_stopes_with_development` from the upper-mine breakout at `(-185, 90, -180 RL)`. Each pass lays out decline legs, level accesses, and footwall ore drives and feeds actual level opening costs back into stope selection until convergence:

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

Across all six sublevels, the coupled design builds `2,325.2 m` of decline, access, and ore drives (`61,151 m3` swept tunnel volume, `$10.71M` opening cost) while holding `29.01 m` minimum clearance from every stope envelope (`>= 25 m` standoff). The converged plan mines `276.1 kt` diluted reserve at `6.13 g/t Au` (`54.4 koz` contained gold) for `$103.30M` net margin after capital development.

## Step 4: Deep hoisting shaft, orepass, and NPV access junction

At full mine depth across two declines serving 12 levels (`-300` to `-900 m RL`, `26.2 Mt` ore), `locate_shaft_and_orepass` evaluates every valid `(haul_level, tipping_levels)` tuple behind the geotechnical standoff line, and `npv_access_junction` places a `-500 m RL` connector maximizing discounted NPV at `10%/yr`:

```text
haul=-600 RL, tips=(-500.0, -400.0), orepass=[255.1, 0.5], shaft=[834.5, -39.5], total=$57.83M (reserve=26.2 Mt)
NPV junction: interior at [535.9, 87.3, -500.0], links=[543.0, 487.4, 561.0] m, NPV=$140.98M
```

![Mine-scale hoisting shaft, orepass, and twin-drawpoint NPV junction](images/cs02_shaft_and_junction.png)

## Engineering decision

Fixed per-stope development costs raise optimal stope strike length by `44%` (`17.2 m` to `24.8 m`) while giving up `3.2%` of ore tonnage (`336.0` to `325.3 kt`). Coupling stope MIP selection with graded 3D Dubins layout produces a standoff-checked development bill (`2,325.2 m`, `$10.71M`) and an acyclic heading-to-stope precedence graph ready for scheduling.

## Verified invariants

- Every selected stope pair is conflict-free, and `sel.by_level` matches exact `stope_block_fractions` tonnes and gold metal within `1e-11`.
- `layout.min_stope_clearance_m` (`29.01 m`) exceeds `stope_standoff_m` (`25.0 m`).
- `layout.precedence_arcs` forms a valid DAG where every stope waits on its level decline leg, access crosscut, and footwall ore drive.
- Closed swept tunnel mesh volume (`61,151 m3`) matches `sum(length_m * area_m2)` within `0.1%`.

Run the script from a clone with `mise exec -- uv run --no-sync python docs/case-studies/scripts/cs02_underground.py`.

!!! seealso "See also"
    - Guide: [Underground stopes and development](../guide/stopes-and-development.md)
    - Next study: [3. Geological uncertainty and risk](03-geological-uncertainty-and-risk.md)
