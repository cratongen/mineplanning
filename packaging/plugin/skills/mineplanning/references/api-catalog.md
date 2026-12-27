# mineplanning API catalog

Complete reference for all 107 symbols in `mp.__all__` and all 4 loaders in `mp.datasets`. Check exact signatures on your installed version with:

```sh
python -c "import inspect, mineplanning as mp; print(mp.__version__, inspect.signature(mp.design_pit))"
```

## Contents

- [Datasets](#datasets)
- [Economics](#economics)
- [Slope precedence and open-pit optimization](#slope-precedence-and-open-pit-optimization)
- [Underground stopes and risk](#underground-stopes-and-risk)
- [Underground development and access](#underground-development-and-access)
- [Parametric pit and dump design](#parametric-pit-and-dump-design)
- [2D string geometry and bench snapping](#2d-string-geometry-and-bench-snapping)
- [Ramp volume screening](#ramp-volume-screening)
- [Limit-equilibrium slope stability](#limit-equilibrium-slope-stability)
- [Shared LP and MIP solvers](#shared-lp-and-mip-solvers)
- [Protocol outputs, version, and errors](#protocol-outputs-version-and-errors)

## Datasets

Access bundled benchmarks and external parsers through `mp.datasets`.

| Symbol | Role |
| --- | --- |
| `mp.datasets` | Submodule with offline synthetic benchmarks, ACADS referee problem, and MineLib parser |
| `mp.datasets.porphyry_cu_au` | Deterministic 3D Andean Cu-Au porphyry open-pit bundle (`scale="standard"`, `"compact"`, or `"reblocked"`, optional `n_realisations`) returning `model`, `slopes`, `design_slopes`, `econ`, `topography`, `phreatic_surface`, `ramp`, `dump_toe`, `strengths`, `uncertainty`, `acceptance`, and optional `realisations` |
| `mp.datasets.orogenic_au_vein` | Deterministic Archean steeply dipping gold vein underground bundle (`n_levels` in 3..8, optional `n_realisations`) returning `model`, `framework`, `rules`, `pillars`, `fill_pillars`, `econ`, `dev_rules`, `level_opening_costs`, `shaft_scenario`, and optional `realisations` |
| `mp.datasets.acads_slope_benchmark` | Canonical ACADS 1(a) slope stability referee benchmark (`profile_xy`, `strengths`, `bottom_y`, `referee_fos`, `oracle_band`, `citation`) |
| `mp.datasets.load_minelib` | Parser for local MineLib `.blocks`, `.prec`, and `.upit` files (plain or `.gz`) returning `block_ids`, `ijk`, `extra_columns`, `values`, `arcs`, `graph`, and `meta` |

## Economics

| Symbol | Role |
| --- | --- |
| `mp.Destination` | Process or waste destination with grade, price, selling cost, recovery, `grade_scale`, mining/processing/depth costs, and optional `revenue_per_t_attr` / `cost_per_t_attr` |
| `mp.EconomicModel` | Ordered sequence of destinations with `with_revenue_factor`, `marginal_cutoff`, `breakeven_cutoff`, `evaluate`, and JSON serialization |
| `mp.BlockValuation` | Per-block `value`, `destination_idx`, `destination_names`, `tonnes`, `ore_tonnes`, `contained_metal`, `recovered_metal`, and `to_table()` |
| `mp.evaluate_economics` | Route every block (or `(N, S)` realisation matrix) to its best destination and value it on the fly |

## Slope precedence and open-pit optimization

| Symbol | Role |
| --- | --- |
| `mp.SlopeSectorRow` | Geotechnical domain, outward wall normal `azimuth_deg`, `face_angle_deg`, `bench_height_m`, `berm_width_m`, `min_berm_width_m`, optional `inter_ramp_deg`, and optional `ramp_allowance_deg` (overall slope angle) |
| `mp.SlopeSectorTable` | Azimuth-interpolated slope table (`interp` in `"cosine"`, `"linear"`, `"none"`) with `inter_ramp_angle` and `face_parameters` |
| `mp.PrecedenceGraph` | Acyclic block precedence graph with `n_nodes`, `n_arcs`, `arcs`, `covered`, `predecessors_of`, `successors_of`, `is_closed`, and `closure_of` |
| `mp.build_slope_precedence` | Build slope-cone precedence graph from a block model and `SlopeSectorTable` with `max_bench_span`, `seeds`, `use_ramp_allowance`, `reduce`, and `memory_budget_bytes` |
| `mp.SolveRecord` | Pseudoflow solver telemetry (`variant_used`, `solve_time_s`, `warm_started`, `mergers`) |
| `mp.pseudoflow_max_closure` | Hochbaum normalized pseudoflow max closure on raw node weights (`rule` in `"race"`, `"highest_label"`, `"lowest_label"`) |
| `mp.PitResult` | Ultimate pit mask, rock/ore/waste tonnes, `strip_ratio`, `total_value`, `destination_idx`, `record`, and `to_table()` |
| `mp.solve_ultimate_pit` | Value blocks at `revenue_factor` (or expectation over realisations) and solve ultimate pit closure |
| `mp.NestedShellsResult` | `revenue_factors`, tuple of `PitResult` `shells`, `shell_of_block` (`-1` if unmined), and `to_table()` |
| `mp.solve_nested_shells` | Warm-started nested pit shells over strictly monotone `revenue_factors` |
| `mp.RealisationPits` | One `PitResult` per realisation, `probabilities`, `mining_probability`, `probability_shells(q)`, and `to_table()` |
| `mp.solve_realisation_pits` | Solve one ultimate pit per grade or density realisation |
| `mp.shell_risk_profile` | Evaluate pit masks or `NestedShellsResult` across realisations; returns `(summary, by_realisation)` tables with quantiles, semi-deviation, CVaR, and CV |
| `mp.PitRiskFrontier` | Efficient frontier of pits trading expected value against semi-deviation below `target` (`pits`, `masks`, `realisation_values`, `scenario_weights`, `solves`, `to_table()`) |
| `mp.pit_risk_frontier` | Frank-Wolfe Lagrangian sweep over `risk_aversions` returning `PitRiskFrontier` (requires an unseeded `PrecedenceGraph`) |
| `mp.PushbackRules` | Phase count, `min_mining_width_m`, `min_pushback_width_m`, `tonnage_bounds_ratio`, `split_components`, `width_method` (`"morphology"` or `"mip"`), and `mip` |
| `mp.PushbackResult` | `phase_of_block` (`-1` if unmined), `phase_mask(phase, cumulative=...)`, `by_phase`, `by_bench`, `by_panel`, `width_loss_tonnes`, and `width_loss_value` |
| `mp.select_pushbacks` | Cluster nested shells or extraction times into min-width pushback phases |
| `mp.evaluate_pit_reserves` | Compute `(by_phase, by_bench, by_panel)` reserve tables for any `phase_of_block` assignment |

## Underground stopes and risk

| Symbol | Role |
| --- | --- |
| `mp.StopeFramework` | `(u, v, w)` stope lattice built via `StopeFramework.planar` or `StopeFramework.model_derived` |
| `mp.StopeRules` | `length_m`, `true_width_m`, `skins_m=(fw, hw, roof, floor)`, `cutoff_grade`, `grade_attr`, `wall_step_cells`, `objective`, `max_waste_fraction`, `allowed_domains`, and `stope_development_cost` |
| `mp.StopeCandidate` | Single stope candidate with `id`, `level`, `walls`, `true_widths`, designed/skin/diluted tonnes and metal, `value`, `is_viable`, and `reject_reasons` |
| `mp.StopeCandidatePool` | Candidate collection with `candidates`, `viable_candidates`, `to_table(include_rejected=...)`, and `rejection_summary()` |
| `mp.generate_stope_candidates` | Generate and value stope candidates on a `StopeFramework` |
| `mp.union_stope_pools` | Deduplicated priority-ordered union of candidate pools on one framework and rules (for example E-type + P10 + P90) |
| `mp.PillarRules` | `mode` (`"pillar"` or `"fill"`), `rib_pillar_m`, `sill_pillar_m`, and `substope_pillar_m` |
| `mp.ConflictGraph` | Candidate pairwise conflict edges, `touching` pairs, maximal `cliques`, and connected component count `n_components` |
| `mp.build_pillar_conflicts` | Build `ConflictGraph` from `StopeFramework`, `StopeRules`, `StopeCandidatePool`, and `PillarRules` |
| `mp.StopeSelectionResult` | Selected stope ids, `opened_levels`, `report`, `by_stope`, `by_level`, `by_domain`, `rejections`, `shared_faces`, `vertical_arcs`, CVaR/recourse arrays, and `to_solids(part=...)` |
| `mp.select_stopes` | Deterministic MIP stope selection (supports regular, masked, and sub-blocked models and `level_opening_costs`) |
| `mp.select_stopes_cvar` | Risk-aware Rockafellar-Uryasev CVaR MIP (`method="coupled"` or `"benders"`, `recourse="always_mill"`, `"cutoff_waste"`, or `"best_destination"`) |
| `mp.stope_cvar_frontier` | Trace Pareto frontier of CVaR stope selections across `lambda_ev` weights |
| `mp.StopeDesignPool` | Merged multi-framework design alternatives with `offsets`, `design_ids`, `design_costs`, `design_parents`, `design_conflicts`, and `conflicts` |
| `mp.StopeDesignSelection` | Selected stopes and designs across alternatives (`selected_ids`, `selected_designs`, `by_design`, `parts`, `report`) |
| `mp.merge_stope_pools` | Combine alternative stope frameworks and pools into one `StopeDesignPool` with design costs, parents, and mutual exclusions |
| `mp.select_stope_designs` | Deterministic MIP over mutually exclusive stope design alternatives |
| `mp.select_stope_designs_cvar` | CVaR MIP over mutually exclusive stope design alternatives (`method` and `recourse` options) |
| `mp.RealisationStopes` | Per-realisation optimal layouts (`results`), per-block `inclusion_probability`, and summary tables |
| `mp.solve_realisation_stopes` | Optimize one exact stope layout per realisation |
| `mp.StopeRiskProfile` | Evaluation tables (`by_stope`, `by_level`, `overall`, plus `*_by_realisation`) returned by `stope_risk_profile` |
| `mp.stope_risk_profile` | Evaluate fixed stope layouts across realisations under a chosen `recourse` rule |
| `mp.stope_block_fractions` | Exact `(block_ids, core_fractions, diluted_fractions)` of one `StopeCandidate` |

## Underground development and access

| Symbol | Role |
| --- | --- |
| `mp.DubinsPath3D` | Graded 3D Dubins path with `word`, `altitude_case`, `total_3d_length_m`, `max_centreline_gradient`, `max_inside_gradient`, `segments`, and `points` |
| `mp.dubins_path_2d` | Shortest planar 2D Dubins path between `(x, y, heading_deg)` poses |
| `mp.dubins_path_3d` | Graded 3D Dubins path with optional helical loops between `(x, y, z, heading_deg)` poses |
| `mp.DevelopmentRules` | `portal_pose`, `min_radius_m`, `max_gradient`, `stope_standoff_m`, `footwall_drive_offset_m`, tunnel profiles, and per-metre costs |
| `mp.DevelopmentLayout` | Decline, access crosscuts, and footwall drives with `segments`, `by_level`, `level_opening_costs`, `precedence_arcs`, `min_stope_clearance_m`, `to_polylines()`, and `to_tunnel_mesh()` |
| `mp.design_underground_development` | Lay out graded Dubins decline and level drives around selected stopes |
| `mp.FeedbackPass` | Single pass `(selection, layout, ...)` inside `DevelopmentFeedback` |
| `mp.DevelopmentFeedback` | Best `(selection, layout, passes)` from iterative level-cost feedback |
| `mp.optimize_stopes_with_development` | Iterate stope selection and development layout to internalize level opening costs |
| `mp.ShaftLocation` | Optimal vertical shaft and orepass levels (`haul_level_rl`, `tipping_levels_rl`, `orepass_xy`, `shaft_xy`, cost breakdown, `tunnels`, `candidates`) |
| `mp.locate_shaft_and_orepass` | Enumerate haul/tipping levels and solve Weiszfeld drive network for cheapest shaft and orepass layout |
| `mp.AccessJunction` | NPV-optimal junction (`case`, `junction`, `link_lengths_m`, `npv`, `iterations`) |
| `mp.npv_access_junction` | Continuous-discounting NPV-optimal trunk-and-branch junction from one portal to two drawpoints |

## Parametric pit and dump design

| Symbol | Role |
| --- | --- |
| `mp.RampRule` | Haul ramp exit pose, `width_m`, `max_gradient`, `clockwise`, single-lane options, `min_turn_radius_m`, and switchback rules |
| `mp.BenchString` | Single toe or crest ring with `bench`, `elevation_m`, `kind`, `ring`, `coords`, `domain`, `azimuth_deg`, `offset_m`, and `pinned` |
| `mp.DesignRecipe` | Serializable replayable pit design specification (`steps`, `ramp_anchors_rad`, `has_topography`, `n_pins`, `n_overrides`, `to_json` / `from_json`) |
| `mp.DesignedPit` | Immutable pit design with `strings`, `clipped_strings`, `daylight`, `ramp`, `validation`, `is_valid`, `block_fractions`, `block_fractions_no_ramp`, `ramp_slice_volumes()`, `sector_osa()`, `reconcile()`, `with_pinned_vertices()`, `with_segment_override()`, `to_polylines()`, `ramp_centreline()`, and `to_surface()` |
| `mp.PitReconciliation` | Named tuple `(by_bench, summary, sectors)` decomposing shell vs no-ramp vs full design |
| `mp.design_pit` | Project benches, berms, and haul ramps around a target pit shell with optional `topography` |
| `mp.replay_pit_design` | Rebuild a `DesignedPit` bit-for-bit from a saved `DesignRecipe` |
| `mp.pit_panels` | Incremental bench-phase reserve table across a sequence of designed pushback pits |
| `mp.DesignedDump` | Projected waste dump or stockpile (`strings`, `volume_m3`, `lift_count`, `stop_reason`, `draped`, `lift_columns`, `to_surface()`) |
| `mp.design_dump` | Project a waste dump in lifts from a toe ring with optional `topography` draping and stopping rules |

## 2D string geometry and bench snapping

| Symbol | Role |
| --- | --- |
| `mp.offset_polygon` | Offset a closed 2D polygon ring (`join` in `"mitre"`, `"round"`, `"square"`) |
| `mp.offset_polyline` | Offset an open 2D polyline sideways (positive left, negative right) |
| `mp.polygon_boolean` | 2D polygon boolean (`"union"`, `"intersection"`, `"difference"`, `"xor"`) |
| `mp.simplify_polyline` | Douglas-Peucker simplification against finite chord segments |
| `mp.clean_string` | Clean short segments, sharp kinks, and optionally smooth (`"bspline"` or `"chaikin"`) |
| `mp.clip_polyline` | Clip an open 2D polyline inside or outside a closed ring (`keep_inside=True` or `False`) |
| `mp.snap_bench` | Exact bench index `floor(((z - z0) + 1e-9 * H) / H)` of elevation `z` |

## Ramp volume screening

| Symbol | Role |
| --- | --- |
| `mp.RampVolume` | Named tuple `(volume_m3, pappus_m3, slice_m3, overlap, slice_benches)` from `ramp_volume_pappus` |
| `mp.ramp_volume_straight` | Closed-form straight-wall ramp rock volume `W_eff * D^2 / (2 * g)` |
| `mp.ramp_volume_constant_radius` | Closed-form constant-radius spiral ramp volume on a vertical wall |
| `mp.ramp_volume_pappus` | Variable-curvature Pappus integral with optional bench-slice fallback for switchbacks and tight turns |

## Limit-equilibrium slope stability

| Symbol | Role |
| --- | --- |
| `mp.DomainStrength` | Shear strength via `mohr_coulomb`, `hoek_brown`, or `bedding_anisotropic` (with `dip_dir_deg`, pore pressure `ru` or 2D `piezometric_xy`) |
| `mp.StrengthUncertainty` | Mohr-Coulomb parameter distributions (`normal` or `lognormal`) and correlation `rho_c_phi` for Monte Carlo PoF |
| `mp.SlopeAcceptance` | Caller-supplied `scale` (`"overall"` or `"inter_ramp"`), `fos_min`, `pof_max`, and required `source` citation |
| `mp.SlopeCheckParams` | Slice count, search grid, `non_circular`, tension crack depth/water, Monte Carlo settings, and deterministic `seed` |
| `mp.SlopeSection` | Vertical section cut normal to a wall sector (`wall_azimuth_deg`, `wall_height_m`, `profile_xy`, `windows`, `plan_xy`) |
| `mp.SectionSlopeResult` | Per-section FoS (`fos_morgenstern_price`, `fos_spencer`, `fos_bishop`, `fos_janbu_corrected`), `critical_slip_xy`, `slice_table`, `pof`, `reliability_index`, and `validation` |
| `mp.SlopeCheckResult` | Pit-wide `sections`, `by_sector` table, and `validation` findings |
| `mp.cut_slope_sections` | Cut normal vertical sections across every wall sector of a `DesignedPit` |
| `mp.check_pit_slopes` | Run overall and inter-ramp limit-equilibrium + optional Monte Carlo checks across a `DesignedPit` (supports 3D `phreatic_surface` mesh) |
| `mp.check_section_2d` | Critical slip search on a 2D slope profile |
| `mp.solve_gle_surface` | Evaluate a fixed circular or polyline slip surface with GLE methods (Morgenstern-Price, Spencer, Bishop, Janbu) |
| `mp.validate_slope_inputs` | Pre-validate strength, uncertainty, and acceptance rows without running any solve |

## Shared LP and MIP solvers

| Symbol | Role |
| --- | --- |
| `mp.MipSettings` | `rel_gap`, `abs_gap`, `time_limit_s`, `node_limit`, `threads`, and `seed` |
| `mp.LpResult` | `status`, `objective`, `x`, `row_activity`, `row_duals`, `reduced_costs`, `iterations` |
| `mp.MipReport` | `status`, `incumbent`, `bound`, `gap_abs`, `gap_rel`, `nodes_explored`, `lp_iterations`, `solve_time_s` |
| `mp.solve_lp` | Solve a dense linear program (`sense="minimize"` or `"maximize"`) |
| `mp.solve_mip` | Solve a dense mixed-integer linear program with `integer` mask and `MipSettings` |

## Protocol outputs, version, and errors

| Symbol | Role |
| --- | --- |
| `mp.Table` | Columnar result table with `to_pandas()`, `to_polars()`, `to_pyarrow()`, `__arrow_c_stream__`, and `__minetypes__()` |
| `mp.Mesh` | Triangulated 3D surface or solid with read-only NumPy `coords`, `triangles`, `volume`, and `__minetypes__()` |
| `mp.Polylines` | Packed 3D polylines with `part(i)` and `__minetypes__()` |
| `mp.__version__` | Installed package version string |
| `mp.MineplanningError` | Base library exception |
| `mp.InvalidInput` | Inherits `MineplanningError` and `ValueError`: invalid shapes, units, domains, negative density, or out-of-range options |
| `mp.PrecedenceCycle` | Inherits `InvalidInput`: cycle detected in `PrecedenceGraph`; message lists cycle node ids |
| `mp.SolverError` | Inherits `MineplanningError` and `RuntimeError`: infeasible/unbounded LP or MIP, ramp retrace failure, or non-convergence |
| `mp.MemoryLimitExceeded` | Inherits `MineplanningError` and `MemoryError`: estimated allocation exceeds memory budget |

### Serialization

Rust configuration and result objects implement `to_json()` / `from_json()` and Python `pickle` via `copyreg`. Reconstruct a full editable `DesignedPit` from a saved `DesignRecipe` with `mp.replay_pit_design`.
