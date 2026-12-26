# Stopes

`generate_stope_candidates` builds stope shapes on a `StopeFramework` under `StopeRules`. `build_pillar_conflicts` encodes `PillarRules`, and `select_stopes` picks the highest-value compatible set. `select_stopes_cvar`, `stope_cvar_frontier`, `union_stope_pools`, `solve_realisation_stopes`, and `stope_risk_profile` handle grade realisations. `merge_stope_pools`, `select_stope_designs`, and `select_stope_designs_cvar` optimize across competing layouts. Read [Underground stopes and development](../guide/stopes-and-development.md) for the rules.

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
