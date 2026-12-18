# Stopes

`generate_stope_candidates` builds stope shapes on a `StopeFramework` under `StopeRules`. `build_pillar_conflicts` links candidates that break `PillarRules`, and `select_stopes` picks the most valuable set that keeps the pillars. `select_stopes_cvar` and `stope_cvar_frontier` select against a set of grade realisations, and `union_stope_pools` merges pools generated on the E-type and quantile fields of those realisations. `merge_stope_pools` joins the pools of several frameworks, each a design alternative with an opening cost, and `select_stope_designs` and `select_stope_designs_cvar` choose the stopes and the designs together. `solve_realisation_stopes` optimises one layout per realisation and counts how often each block is mined, and `stope_risk_profile` totals a fixed layout in every realisation by stope and by level. See [Underground frameworks and stope candidates](../guide/stope-candidates.md) and [Pillar conflicts and stope selection](../guide/stope-selection.md).

::: mineplanning.StopeFramework

::: mineplanning.StopeRules

::: mineplanning.generate_stope_candidates

::: mineplanning.StopeCandidatePool

::: mineplanning.StopeCandidate

::: mineplanning.union_stope_pools

::: mineplanning.stope_block_fractions

::: mineplanning.PillarRules

::: mineplanning.build_pillar_conflicts

::: mineplanning.ConflictGraph

::: mineplanning.select_stopes

::: mineplanning.StopeSelectionResult

::: mineplanning.select_stopes_cvar

::: mineplanning.stope_cvar_frontier

::: mineplanning.merge_stope_pools

::: mineplanning.StopeDesignPool

::: mineplanning.select_stope_designs

::: mineplanning.select_stope_designs_cvar

::: mineplanning.StopeDesignSelection

::: mineplanning.solve_realisation_stopes

::: mineplanning.RealisationStopes

::: mineplanning.stope_risk_profile

::: mineplanning.StopeRiskProfile
