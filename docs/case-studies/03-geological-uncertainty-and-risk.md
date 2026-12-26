# Geological uncertainty and risk

A deterministic kriged E-type block model smooths away geological variability. Because destination routing and cut-off choices are nonlinear, planning on average grades misses expected value and hides downside tail exposure. This study runs stochastic optimization across 20 spatially correlated 3D grade realisations on both `mp.datasets.porphyry_cu_au` and `mp.datasets.orogenic_au_vein`.

!!! note "Study basis and question"
    - **Open pit:** Cordillera Cu-Au porphyry (`scale="compact"`, 20 correlated 3D realisations) comparing the E-type pit, expected-value (EV) pit, probability shells (`P20`, `P50`, `P80`), and `pit_risk_frontier`.
    - **Underground:** Archean orogenic gold vein (`n_levels=5`, 20 correlated 3D realisations) comparing E-type against union (`E-type + P10 + P90`) stope pools along the CVaR Pareto frontier, stress-case destination recourse (`RF = 0.35`), and per-level tonnage risk.
    - **Engineering question:** How much expected value do you trade to lift worst-case tail value (P10 and CVaR), and how much value do single-realisation layouts lose across the ensemble?

## Step 1: Open-pit probability shells and risk frontier

Solve the deterministic E-type pit, the expected-value pit (`solve_ultimate_pit(..., grades={"cu": sims})`), 20 per-realisation pits (`solve_realisation_pits`), and the parametric risk frontier (`pit_risk_frontier` at `alpha = 0.15`):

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

Three findings follow from the 20 realisations:

- The EV pit reaches the highest expected value (`$696.44M`) by pricing realisation-by-realisation destination optionality across waste, heap leach, and mill.
- The heuristic `P80` probability shell drops 876 blocks (`9.3%`) relative to the EV pit and lowers both mean value (`$692.04M`) and `CVaR 15%` (`$483.74M`) because a uniform threshold cuts low-cost ore along the supergene fringes.
- Optimizing the Lagrangian semi-deviation frontier directly (`pit_risk_frontier`) dominates `P80` on both axes, lifting `CVaR 15%` to `$485.95M` while keeping expected value above `$692.45M`.

## Step 2: Underground CVaR frontier, union pools, and destination recourse

On the five-level Archean gold vein across 20 realisations, compare stope selection on the E-type pool (`470` viable shapes) against a union pool combining E-type, P10, and P90 shapes (`1,165` viable shapes). Then evaluate grade-control destination recourse under a compressed gold price (`RF = 0.35`):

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

Two findings stand out:

1. Adding P10 and P90 candidate shapes buys downside protection at low expected-value cost. On the union pool, moving to max-CVaR adds `+$1.19M` in worst-10% CVaR (`$97.71M` to `$98.90M`) for only `$0.38M` (`0.35%`) of expected value (`$109.13M` to `$108.75M`), versus a `$1.32M` drop on the E-type pool alone.
2. Under the `RF = 0.35` price stress, `cutoff_waste` (sending blasted stopes below the `3.5 g/t` cut-off to waste) loses `$0.11M` of expected value and `$0.09M` of CVaR by wasting `1.6 kt` of marginal ore that still covers milling cost. `best_destination` diverts only rock below the marginal cut-off and never underperforms `always_mill`.

## Step 3: Per-level inventory risk and cross-evaluation

Run `solve_realisation_stopes` with `$380k/level` opening costs to optimize one layout per realisation, then cross-evaluate all 20 single-realisation layouts against the EV and Max-CVaR layouts using `stope_risk_profile`:

![Per-level diluted tonnage quantiles and cross-evaluation histogram](images/cs03_level_inventory_and_cross_eval.png)

Every single-realisation layout underperforms the ensemble-optimized EV layout across the 20 realisations (`$103.75M` to `$107.76M` versus `$107.98M`). Pessimistic single-realisation designs lose up to `$4.23M` in expected value.

!!! warning "Inspect quantiles alongside level means"
    Mean tonnage per level can hide bimodal level-opening choices when adjacent levels compete across sill pillars. Check P10, P50, and P90 per level alongside the mean.

## Verified invariants

- Every open-pit probability shell is closed under slope precedence without repair and nests monotonically (`P80 <= P50 <= P20`).
- Stope CVaR frontier points move strictly monotonically in `(CVaR, E)` and match `method="benders"` within MIP gap tolerance.
- `best_destination` recourse achieves CVaR greater than or equal to both `always_mill` and `cutoff_waste`.

Run the script from a clone with `mise exec -- uv run --no-sync python docs/case-studies/scripts/cs03_uncertainty.py`.

!!! seealso "See also"
    - Guide: [Ultimate pits and pushbacks](../guide/ultimate-pits-and-pushbacks.md), [Underground stopes and development](../guide/stopes-and-development.md)
    - Examples: [02 Pits and pushbacks](../examples/02-pits-and-pushbacks.md), [03 Stopes and selection](../examples/03-stopes-and-selection.md)
