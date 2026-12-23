# Underground vein stopes and decline

This study designs an underground gold mine on a steeply dipping (`76 deg`) narrow vein: generating stope shapes with planned dilution skins, testing how fixed per-stope development cost alters stope sizing, coupling MIP stope selection with a graded 3D Dubins decline until convergence, and optimizing mine-scale shaft, orepass, and drawpoint junction locations.

!!! learn "Study scope and decision"
    - **Deposit**: 5 m horizontal gold vein dipping `76 deg` across four 15 m mining levels with grade shoots along strike (`4.0` to `7.0 g/t Au`) inside a `0.4 g/t` halo.
    - **Constraints**: hangingwall/footwall `0.5 m` and crown/sill `0.3 m` dilution skins, `2.5 g/t` diluted cut-off, `4 m` rib pillars, `5 m` sill pillars, `20 m` decline-to-stope standoff, and `1 in 7` maximum decline gradient.
    - **Key engineering question**: which levels should open once real Dubins decline and access costs are charged back to the stopes?

!!! step "Step 1: Oriented stope framework, candidates, and conflict graph"
    Align a `StopeFramework.planar` lattice with the `76 deg` dipping vein, run section dynamic programming (`generate_stope_candidates`), and build the pillar conflict graph:

```python
pool = mp.generate_stope_candidates(fw, rules, econ, model)
pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
```

```text
StopeCandidatePool(264 candidates, 264 viable), ConflictGraph(264 candidates, 13608 edges, 85 cliques, 1 components)
```

!!! step "Step 2: Fill-mode sensitivity to fixed stope development cost"
    In `fill` mode (`rib_pillar_m=0.0`), touching stopes along strike are compatible. Adding a fixed per-stope development cost (slot raise, drawpoint, crosscut) shifts the MIP from many short stopes to fewer, longer stopes that spread fixed capital over more tonnes:

<div class="bt-compare" markdown>

| Fixed cost per stope | Selected stopes | Mean strike length (m) | Optimal net value ($) |
| --- | --- | --- | --- |
| $0 | 9 | 8.9 | 6,687,409 |
| $50,000 | 8 | 10.0 | 6,287,409 |
| $100,000 | 8 | 10.0 | 5,887,409 |
| $150,000 | 8 | 10.0 | 5,487,409 |

</div>

![Coupled selected stopes in long-section and fill-mode cost sensitivity](images/cs02_stopes_and_cost_sensitivity.png)

!!! step "Step 3: Coupled stope selection and graded 3D Dubins decline"
    With rib and sill pillars active (`mode="pillar"`), run `optimize_stopes_with_development` from portal pose `(-160, 20, 80, 90 deg)` so real decline and access costs feed back as level opening costs until the stope set repeats:

```python
dev_rules = mp.DevelopmentRules(
    portal_pose=(-160.0, 20.0, 80.0, 90.0),
    stope_standoff_m=20.0,
    footwall_drive_offset_m=8.0,
)
sel, layout, passes = mp.optimize_stopes_with_development(
    fw, rules, pool, graph, dev_rules, econ, model, mip=exact
)
```

```text
pass 0: 6 stopes, stope_val=$5,366,520, opening=$5,804,870, net=$-438,350
pass 1: 6 stopes, stope_val=$5,366,520, opening=$4,984,982, net=$381,538
Final layout: 10 headings, 921.7 m, volume=25,121 m3, clearance=22.56 m, reserves=19,892.4 t @ 4.12 g/t Au
```

![Converged graded Dubins decline, level accesses, and ore drives](images/cs02_decline_and_infrastructure.png)

Notice the `+$819,888` swing between pass 0 and pass 1: pass 0 selected six stopes on levels `[0, 2]` with zero development penalty, which forced the decline to spiral all the way down to level 0 (`$5.80M` development cost, net loss `-$438k`). Once pass 1 received the real opening cost per level, the MIP moved to levels `[1, 3]`, earning identical stope revenue (`$5.37M`) while cutting development cost by `$820k` to turn the project positive (`+$382k`).

!!! step "Step 4: Mine-scale hoisting shaft, orepass, and NPV access junction"
    At deeper mine scale across two declines (12 level accesses from `300 RL` down to `-300 RL`), `locate_shaft_and_orepass` evaluates all 60 valid `(haul_level, tipping_levels)` tuples while keeping the shaft behind a geological standoff line, and `npv_access_junction` places a twin-drawpoint connector junction maximizing discounted NPV at `10%/yr`:

```text
haul=-100 RL, tips=(0.0, 100.0), orepass=[360.0, 0.0], shaft=[910.4, -34.4], total=$63.27M
NPV junction: interior at [599.7, 94.8, 0.0], links=[607.1, 504.3, 562.3] m, NPV=$83.66M
```

![Mine-scale hoisting shaft, orepass, and twin-drawpoint NPV junction](images/cs02_shaft_and_junction.png)

!!! key "Engineering decision"
    Decoupled stope optimization would have declared the vein uneconomic (`-$438k`) by opening the wrong pair of levels. Coupling `select_stopes` with `design_underground_development` recovers `+$820k` of development capital automatically while preserving `22.56 m` minimum clearance and exact acyclic scheduling precedence.

!!! check "Invariants verified in this study"
    - Every selected stope pair is conflict-free, and `sel.by_level` matches exact `stope_block_fractions` tonnes and gold metal to `1e-11`.
    - `layout.min_stope_clearance_m` (`22.56 m`) satisfies `stope_standoff_m` (`20.0 m`).
    - `layout.precedence_arcs` forms a valid DAG where every stope waits for its level's decline leg, access crosscut, and footwall ore drive.
    - Closed swept tunnel mesh volume (`25,121 m3`) matches `sum(length_m * area_m2)` within `0.1%`.

!!! seealso "See also"
    - Guide: [Underground development and graded Dubins paths](../guide/underground-development.md)
    - Next case study: [3. Geological uncertainty and risk](03-geological-uncertainty-and-risk.md)
