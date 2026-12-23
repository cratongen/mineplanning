# Which page do I need?

Find your engineering question and jump straight to the right page. **Learn** chapters build concepts from first principles, **Case studies** walk through full deposits end to end, **Guide** pages detail rules and options, **Examples** hold complete seeded scripts with figures, and **API reference** documents every argument.

## New to mineplanning

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| How do block valuation, cut-off grades, and 3D slope cones work? | Learn [1. Block value and precedence](../learn/01-block-value-and-precedence.md) |
| How does Hochbaum pseudoflow turn block values into nested pit shells? | Learn [2. Ultimate pits and shells](../learn/02-ultimate-pits-and-shells.md) |
| How do pushbacks, ramps, reconciliation, and 2D slope checks connect? | Learn [3. Pushbacks, design and slopes](../learn/03-pushbacks-design-and-slopes.md) |
| How are stope shapes, pillar conflicts, and Dubins declines solved? | Learn [4. Stopes and development](../learn/04-underground-stopes-and-development.md) |
| How do I quantify geological uncertainty with CVaR and probability shells? | Learn [5. Uncertainty and risk](../learn/05-uncertainty-and-reconciliation.md) |
| How is the library structured and what are its conventions? | Guide [How mineplanning is organized](organization.md) |
| What does a specific mining or optimization term mean? | Guide [Glossary](glossary.md) |

</div>

## Open-pit economics, shells and pushbacks

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| I have a block model with multiple destinations (waste, leach, mill). | Guide [Block value and slope precedence](value-and-precedence.md), Example [01 Value and precedence](../examples/01-value-and-precedence.md) |
| My recovery or mining cost varies by block or geotechnical domain. | Example [01 Value and precedence](../examples/01-value-and-precedence.md) (`revenue_per_t_attr`, `cost_per_t_attr`) |
| Wall slope angles vary by geotechnical domain and wall azimuth. | Guide [Block value and slope precedence](value-and-precedence.md) (`SlopeSectorTable`) |
| I want an ultimate pit and a warm-started family of nested shells. | Guide [Ultimate pit and nested shells](ultimate-pit-and-shells.md), Example [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md) |
| My model is large and I want a smaller precedence graph with identical shells. | Example [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md) (`seeds=top_value > 0`) |
| I need tonnage-balanced pushbacks that respect a minimum mining width. | Guide [Pushbacks and pit reserves](pushbacks-and-pit-reserves.md), Example [05 Pushbacks and pit reserves](../examples/05-pushbacks-and-pit-reserves.md) |
| I want bench-phase-destination reserve tables for a scheduler. | Guide [Pushbacks and pit reserves](pushbacks-and-pit-reserves.md) (`evaluate_pit_reserves`, `pit_panels`) |

</div>

## Parametric pit design, dumps and slope checks

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| Turn a pit shell into bench toes, crests, catch berms, and a spiral haul ramp. | Guide [Parametric pit and dump design](pit-design.md), Example [07 Pit design](../examples/07-pit-design.md) |
| Quantify how discretization and the ramp change shell tonnes and value. | Guide [Parametric pit and dump design](pit-design.md) (`DesignedPit.reconcile`), Case study [1. Open-pit from blocks to checked walls](../case-studies/01-openpit-from-blocks-to-checked-walls.md) |
| Reconcile a pit design against a sub-blocked geological model. | Example [07 Pit design](../examples/07-pit-design.md), [Protocol](../protocol.md) |
| Clip a designed pit or drape a waste dump over an inclined topography mesh. | Example [07 Pit design](../examples/07-pit-design.md) (`topography=`) |
| Clean self-intersecting digitized road strings or clip a haul road to a crest. | Example [07 Pit design](../examples/07-pit-design.md) (`clean_string`, `clip_polyline`), API [Pit and dump design](../api/design.md) |
| Check designed pit walls with Bishop, Spencer, and Morgenstern-Price limit equilibrium. | Guide [Limit-equilibrium slope checks](slope-checks.md), Example [08 Slope checks](../examples/08-slope-checks.md) |
| Include a 3D phreatic surface, tension crack depth, or Monte Carlo PoF. | Guide [Limit-equilibrium slope checks](slope-checks.md) (`phreatic_surface`, `StrengthUncertainty`, `SlopeAcceptance`) |

</div>

## Underground stopes and development

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| Lay an oriented stope framework over a dipping vein and generate stope shapes. | Guide [Underground frameworks and stope candidates](stope-candidates.md), Example [02 Stope candidates](../examples/02-stope-candidates.md) |
| Add planned hangingwall, footwall, crown, and sill dilution skins. | Guide [Underground frameworks and stope candidates](stope-candidates.md) (`StopeRules.skins_m`) |
| Enforce rib, sill, and substope pillar rules and pick the optimal stope set. | Guide [Pillar conflicts and stope selection](stope-selection.md), Example [04 Stope selection](../examples/04-stope-selection.md) |
| Compare competing level elevations or drift layouts in one joint MIP. | Example [04 Stope selection](../examples/04-stope-selection.md) (`merge_stope_pools`, `select_stope_designs`) |
| Lay out a graded 3D Dubins decline, level accesses, and footwall drives. | Guide [Underground development](underground-development.md), Example [06 Underground development](../examples/06-underground-development.md) |
| Feed decline and access costs back into stope selection until convergence. | Example [06 Underground development](../examples/06-underground-development.md) (`optimize_stopes_with_development`), Case study [2. Underground vein stopes and decline](../case-studies/02-underground-vein-stopes-and-decline.md) |
| Place a hoisting shaft and orepass across two declines, or find an NPV-optimal junction. | Example [06 Underground development](../examples/06-underground-development.md) (`locate_shaft_and_orepass`, `npv_access_junction`) |

</div>

## Geological uncertainty, risk and verification

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| Compare an E-type pit against an expected-value pit and probability shells. | Example [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md), Case study [3. Geological uncertainty and risk](../case-studies/03-geological-uncertainty-and-risk.md) |
| Trace the open-pit expected-value vs downside-risk frontier. | API [Pits, shells and pushbacks](../api/pits.md) (`pit_risk_frontier`), Case study [3. Geological uncertainty and risk](../case-studies/03-geological-uncertainty-and-risk.md) |
| Select stopes maximizing a trade-off of expected value and CVaR. | Example [04 Stope selection](../examples/04-stope-selection.md) (`select_stopes_cvar`, `stope_cvar_frontier`) |
| Model grade-control destination recourse (`cutoff_waste` or `best_destination`). | Example [04 Stope selection](../examples/04-stope-selection.md) (`recourse=`) |
| Quantify per-level tonnage quantiles across per-realisation optimal layouts. | Example [04 Stope selection](../examples/04-stope-selection.md) (`solve_realisation_stopes`, `stope_risk_profile`) |
| Check what invariants and referee benchmarks verify the library. | Guide [Acceptance checks](acceptance-checks.md) |
| Pass data to or from boitata, wireframes, or minescheduling. | [Protocol](../protocol.md) |

</div>

## Quick check from Python

Verify your installed package version and list the primary solver entry points directly:

```python
import mineplanning as mp

solvers = [
    name
    for name in mp.__all__
    if name.startswith(("solve_", "select_", "design_", "check_"))
]
print(f"mineplanning {mp.__version__}: {len(solvers)} primary entry points")
print(", ".join(solvers[:6]))
```

```text
mineplanning 0.1.0: 17 primary entry points
check_pit_slopes, check_section_2d, design_dump, design_pit, design_underground_development, select_pushbacks
```

!!! seealso "See also"
    - [Case studies](../case-studies/index.md): complete multi-stage deposit workflows.
    - [Glossary](glossary.md): concise definitions of every technical term.
