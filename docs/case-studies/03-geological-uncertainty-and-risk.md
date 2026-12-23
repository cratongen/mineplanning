# Geological uncertainty and risk

Deterministic mine plans built on a single kriged E-type block model hide two costly biases: nonlinear cut-off routing shifts expected value away from the E-type value, and single-model plans ignore downside tail exposure. This study applies stochastic optimization across 20 seeded geological realisations to both an open-pit copper deposit and an underground gold vein.

!!! learn "Study scope and decision"
    - **Open pit**: compare deterministic E-type pit, expected-value (EV) pit, probability shells (`P20`, `P50`, `P80`), and `pit_risk_frontier` across 20 spatially correlated grade realisations.
    - **Underground**: compare E-type vs union (`E-type + P10 + P90`) stope candidate pools along the CVaR Pareto frontier, evaluate grade-control destination recourse, and quantify per-level tonnage risk.
    - **Key engineering question**: how much expected value must be sacrificed to meaningfully raise downside tail value (P10 / CVaR)?

!!! step "Step 1: Open-pit probability shells and risk frontier"
    Solve the deterministic E-type pit, the expected-value pit (`solve_ultimate_pit(..., grades={"cu": sims})`), 20 individual realisation pits (`solve_realisation_pits`), and the parametric risk frontier (`pit_risk_frontier` at `alpha = 0.15`):

<div class="bt-compare" markdown>

| Candidate shell | Blocks | Mean value (M$) | CVaR 15% (M$) | P10 value (M$) | P90 value (M$) |
| --- | --- | --- | --- | --- | --- |
| P20 shell | 5,083 | 93.16 | 43.88 | 41.40 | 114.90 |
| P50 shell | 4,615 | 93.34 | 45.64 | 43.25 | 114.41 |
| P80 shell | 3,930 | 90.24 | 46.40 | 44.31 | 110.05 |
| E-type pit | 4,676 | 93.56 | 45.52 | 43.16 | 115.28 |
| EV pit | 4,758 | 93.59 | 45.24 | 42.88 | 115.38 |

</div>

![Open-pit mining probability section and risk frontier](images/cs03_openpit_risk_frontier.png)

Look at the trade-off revealed by `pit_risk_frontier` and the probability shells on the same `CVaR 15%` downside metric:

- The **EV pit** achieves the highest expected value (`$93.59M`, `CVaR 15% = $45.24M`), slightly above the E-type pit (`$93.56M`), because it accounts for positive destination optionality across realisations.
- The **P80 shell** shrinks the pit by 828 blocks (`17.4%` smaller) to stay inside high-confidence ore, lifting `CVaR 15%` from `$45.24M` to `$46.40M` (`+$1.16M`) at a cost of `$3.35M` in expected value.
- Directly optimizing the Lagrangian semi-deviation frontier (`pit_risk_frontier`) dominates the heuristic `P80` shell on both axes, reaching `CVaR 15% = $46.68M` (`+$0.28M` above `P80` and `+$1.44M` above the EV pit) with substantially smaller expected-value loss than shrinking to `P80`.

!!! step "Step 2: Underground CVaR frontier, union pools, and destination recourse"
    On the dipping gold vein across 20 section-correlated realisations, compare stope selection on the standard E-type candidate pool (`264` shapes) against a union pool combining shapes generated on E-type, P10, and P90 grade fields (`534` shapes), then test grade-control recourse on a lean price scenario (`RF = 0.30`):

```python
union = mp.union_stope_pools(
    [pool_e] + [mp.generate_stope_candidates(fw, rules, uecon, umodel, {"au": q}) for q in (p10_g, p90_g)]
)
front_u = mp.stope_cvar_frontier(fw, rules, union, g_u, uecon, umodel, {"au": sims_au}, mip=exact)
```

```text
E-type pool (264 shapes): E=$3,100,467 (CVaR=$2,669,483) -> max-CVaR=$2,819,696 (E=$3,064,054)
Union pool  (534 shapes): E=$3,101,765 (CVaR=$2,675,945) -> max-CVaR=$2,832,061 (E=$3,060,300)
recourse always_mill     : E=$267,821, CVaR=$192,374, mean waste=0.0 t
recourse cutoff_waste    : E=$257,941, CVaR=$189,038, mean waste=798.8 t
recourse best_destination: E=$263,251, CVaR=$192,527, mean waste=199.7 t
```

![Underground CVaR frontier and grade-control destination recourse](images/cs03_stope_cvar_and_recourse.png)

Two engineering insights stand out:

1. Moving from the risk-neutral stope layout (`E = $3.10M`) to the max-CVaR layout on the union pool sacrifices only `1.3%` of expected value (`-$41k`) to gain `+$156k` (`+5.8%`) in worst-10% CVaR (`$2.68M` to `$2.83M`).
2. Under lean prices, routing below-cut-off stopes to waste (`cutoff_waste` at `4.2 g/t`) actually **reduces** both E and CVaR relative to `always_mill`, because the `4.2 g/t` break-even cut-off sits above the `3.02 g/t` marginal cut-off and discards blasted rock that would have covered its processing cost. Only `best_destination` (wasting strictly below marginal cut-off) improves CVaR.

!!! step "Step 3: Per-level inventory risk and cross-evaluation"
    Run `solve_realisation_stopes` with `$20k/level` opening costs to optimize one layout per realisation, and cross-evaluate all 20 single-realisation layouts alongside the EV and Max-CVaR layouts solved with the same `$20k/level` opening costs using `stope_risk_profile`:

![Per-level diluted tonnage quantiles and cross-evaluation histogram](images/cs03_level_inventory_and_cross_eval.png)

On equal `$20k/level` opening costs, every single-realisation layout underperforms the ensemble-optimized EV layout when tested across all 20 realisations (`$2.78M` to `$3.059M` vs `$3.060M`, with pessimistic realisations losing up to `$281k` in expected value), confirming why a mine plan must be optimized over the full geological ensemble rather than cherry-picked from one "representative" simulation.

!!! pitfall "Pitfall"
    Reporting only the mean tonnage per level hides bimodal level-opening decisions: under pillar constraints where adjacent levels exclude each other, `solve_realisation_stopes` shows `P10 = 0 t` on every level because some realisations open levels `[0, 2]` while others open `[1, 3]`. Always inspect P10, P50, and P90 alongside the mean.

!!! check "Invariants verified in this study"
    - Every open-pit probability shell is closed under slope precedence without repair and nests monotonically (`P80 <= P50 <= P20`).
    - Stope CVaR frontier points move monotonically in `(CVaR, E)` and match `method="benders"` to `1e-6`.
    - `best_destination` recourse achieves CVaR greater than or equal to both `always_mill` and `cutoff_waste`.

!!! seealso "See also"
    - Learn: [5. Uncertainty and risk](../learn/05-uncertainty-and-reconciliation.md)
    - Examples: [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md), [04 Stope selection](../examples/04-stope-selection.md)
