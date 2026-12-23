# Geological uncertainty and risk

Deterministic mine plans built on a single kriged E-type block model hide two costly
biases: nonlinear cut-off routing shifts expected value away from the E-type estimate,
and single-model designs ignore downside tail exposure. This study applies stochastic
optimization across 20 spatially correlated 3D grade realisations on both
`mp.datasets.porphyry_cu_au` and `mp.datasets.orogenic_au_vein`.

!!! learn "Study scope and decision"
    - **Open pit**: Cordillera Cu-Au Porphyry (`scale="compact"`, 20 3D correlated SGS
      realisations) comparing E-type pit, expected-value (EV) pit, probability shells
      (`P20`, `P50`, `P80`), and `pit_risk_frontier`.
    - **Underground**: Archean Orogenic Au Vein (`n_levels=5`, 20 3D correlated
      realisations) comparing E-type vs union (`E-type + P10 + P90`) stope candidate
      pools along the CVaR Pareto frontier, stress-case destination recourse (`RF = 0.35`),
      and per-level tonnage risk.
    - **Key engineering question**: how much expected value is traded to lift worst-case
      tail value (P10 / CVaR), and how badly do single-realisation layouts underperform
      across the full ensemble?

!!! step "Step 1: Open-pit probability shells and risk frontier"
    Solve the deterministic E-type pit, the expected-value pit
    (`solve_ultimate_pit(..., grades={"cu": sims})`), 20 individual realisation pits
    (`solve_realisation_pits`), and the parametric risk frontier (`pit_risk_frontier` at
    `alpha = 0.15`):

<div class="bt-compare" markdown>

| Candidate shell | Blocks | Mean value (M$) | CVaR 15% (M$) | P10 value (M$) | P90 value (M$) |
| --- | --- | --- | --- | --- | --- |
| P20 shell | 10,445 | 692.46 | 479.49 | 497.15 | 848.48 |
| P50 shell | 9,326 | 695.78 | 484.55 | 502.36 | 850.47 |
| P80 shell | 8,568 | 692.04 | 483.74 | 501.32 | 845.47 |
| E-type pit | 9,175 | 696.28 | 485.21 | 503.56 | 850.94 |
| EV pit | 9,444 | 696.44 | 485.27 | 503.71 | 850.94 |

</div>

![Open-pit mining probability section and risk frontier](images/cs03_openpit_risk_frontier.png)

Three practical insights emerge from the 20 spatially correlated 3D realisations:

- The **EV pit** captures the highest expected value (`$696.44M`) by incorporating
  realisation-by-realisation destination optionality between waste, heap leach, and mill.
- Heuristic **probability shells** (`P80`) shrink the pit by 876 blocks (`9.3%`), which
  here actually *lowers* both mean value (`$692.04M`) and `CVaR 15%` (`$483.74M`) because
  a uniform probability threshold discards low-cost ore along the supergene fringes.
- Directly optimizing the Lagrangian semi-deviation frontier (`pit_risk_frontier`)
  strictly dominates `P80` on both axes, lifting `CVaR 15%` to `$485.95M` while keeping
  expected value above `$692.45M`.

!!! step "Step 2: Underground CVaR frontier, union pools, and destination recourse"
    On the five-level Archean gold vein across 20 correlated realisations, compare stope
    selection on the E-type candidate pool (`470` viable shapes) against a union pool
    combining E-type, P10, and P90 shapes (`1,165` viable shapes), then evaluate
    grade-control destination recourse under a compressed gold-price stress test
    (`RF = 0.35`):

```python
union = mp.union_stope_pools(
    [pool_e] + [mp.generate_stope_candidates(fw, rules, uecon, umodel, {"au": q}) for q in (p10_g, p90_g)]
)
front_u = mp.stope_cvar_frontier(fw, rules, union, g_u, uecon, umodel, {"au": sims_au}, mip=exact)
```

```text
E-type pool (470 shapes): E=$109.12M (CVaR=$97.67M) -> max-CVaR=$98.83M (E=$107.80M)
Union pool  (1165 shapes): E=$109.13M (CVaR=$97.71M) -> max-CVaR=$98.90M (E=$108.75M)
recourse always_mill     : E=$23.58M, CVaR=$20.62M, mean waste=0.0 kt
recourse cutoff_waste    : E=$23.47M, CVaR=$20.53M, mean waste=1.6 kt
recourse best_destination: E=$23.58M, CVaR=$20.62M, mean waste=0.0 kt
```

![Underground CVaR frontier and grade-control destination recourse](images/cs03_stope_cvar_and_recourse.png)

Two engineering findings stand out:

1. Enlarging the candidate pool with P10 and P90 stope shapes unlocks higher downside
   protection at a fraction of the expected-value cost: moving to max-CVaR on the union
   pool gains `+$1.19M` in worst-10% CVaR (`$97.71M` to `$98.90M`) while giving up only
   `$0.38M` (`0.35%`) of expected value (`$109.13M` to `$108.75M`), compared with a
   `$1.32M` sacrifice on the E-type pool alone.
2. Under the `RF = 0.35` price stress, `cutoff_waste` (discarding blasted stopes below
   the `3.5 g/t` break-even cut-off) destroys `$0.11M` of expected value and `$0.09M` of
   CVaR by wasting `1.6 kt` of marginal ore that still pays for its milling cost.
   `best_destination` only diverts rock below the marginal cut-off and never underperforms
   `always_mill`.

!!! step "Step 3: Per-level inventory risk and cross-evaluation"
    Run `solve_realisation_stopes` with `$380k/level` opening costs to optimize one layout
    per realisation, and cross-evaluate all 20 single-realisation layouts against the EV
    and Max-CVaR layouts using `stope_risk_profile`:

![Per-level diluted tonnage quantiles and cross-evaluation histogram](images/cs03_level_inventory_and_cross_eval.png)

Every single-realisation layout underperforms the ensemble-optimized EV layout across the
20 realisations (`$103.75M` to `$107.76M` vs `$107.98M`, with pessimistic realisations
losing up to `$4.23M` in expected value), confirming why stope layouts should be optimized
directly over the geological ensemble rather than selected from a single simulation.

!!! pitfall "Pitfall"
    Reporting only mean tonnage per level hides bimodal level-opening decisions: under
    pillar rules where adjacent levels compete across sill pillars, some realisations open
    one staggered subset of levels while others shift by a level. Always inspect P10, P50,
    and P90 per level alongside the mean.

!!! check "Invariants verified in this study"
    - Every open-pit probability shell is closed under slope precedence without repair and nests monotonically (`P80 <= P50 <= P20`).
    - Stope CVaR frontier points move monotonically in `(CVaR, E)` and match `method="benders"` within MIP tolerance.
    - `best_destination` recourse achieves CVaR greater than or equal to both `always_mill` and `cutoff_waste`.

!!! seealso "See also"
    - Learn: [5. Uncertainty and risk](../learn/05-uncertainty-and-reconciliation.md)
    - Examples: [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md), [04 Stope selection](../examples/04-stope-selection.md)
