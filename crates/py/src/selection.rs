use std::collections::BTreeMap;

use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpSettings, LpSolution, MipModel, MipReport, MipSettings, Sense,
    SimplexSolver,
};
use mineplanning_stope::reserves::exact_block_fractions;
use mineplanning_stope::{
    ConflictGraph, CvarMethod, DesignAlternatives, DesignPartInput, DesignPool,
    DesignSelectionResult, PillarMode, PillarRules, PrecomputedFractions, RealisationStopes,
    Recourse, StopeSelectionResult, build_pillar_conflicts, cvar_frontier_and_evaluate,
    merge_stope_pools, select_and_evaluate, select_and_evaluate_cvar, select_and_evaluate_designs,
    select_and_evaluate_designs_cvar, select_and_evaluate_subblocked, solve_realisation_stopes,
    stope_risk_profile,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::convert::{
    build_block_attrs, build_realisations, make_mesh, mip_or_default, opt_slice, parse_cvar_opts,
    table_to_py,
};
use crate::economics::PyEconomicModel;
use crate::stope::{PyStopeCandidate, PyStopeCandidatePool, PyStopeFramework, PyStopeRules};
use crate::{GridArgs, SubArgs, frozen, grid, invalid, to_py};

py_wrapper! {
    /// Pillar widths between stopes.
    ///
    /// `rib_pillar_m` applies on one level, `sill_pillar_m` between levels, and `substope_pillar_m`
    /// between substopes of one column. `mode` is `"pillar"` or `"fill"`; in `"fill"` mode touching
    /// stopes stay compatible.
    pub struct PyPillarRules(PillarRules) as "PillarRules";
}

py_methods! {
    /// Minimum rock widths between mined stope envelopes (core plus dilution skins).
    impl PyPillarRules {
        getters {
            as_str mode,
            rib_pillar_m: f64,
            sill_pillar_m: f64,
            substope_pillar_m: f64,
        }
        json: core(PillarRules);
        methods {
            /// Parameters
            /// ----------
            /// mode
            ///     `"pillar"` (open stoping: touching stopes conflict) or `"fill"` (backfilled
            ///     stopes: touching stopes are compatible, thinner rock slivers are not).
            /// rib_pillar_m
            ///     Minimum distance between stopes on one level, in metres.
            /// sill_pillar_m
            ///     Minimum distance between stopes on different levels (sill and crown pillars).
            /// substope_pillar_m
            ///     Minimum distance between substopes of one stope column: candidates on different
            ///     levels with the same strike window `[u_start_idx, u_end_idx)`. Replaces
            ///     `sill_pillar_m` for those pairs. Default 0, so substopes of one column only
            ///     need not to overlap (and, in `"pillar"` mode, not to touch).
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When a width is missing or not finite, when `rib_pillar_m` or
            ///     `sill_pillar_m` is not positive in `"pillar"` mode or negative in `"fill"`
            ///     mode, or when `substope_pillar_m` is negative.
            ///
            /// Examples
            /// --------
            /// >>> import mineplanning as mp
            /// >>> mp.PillarRules(mode="fill", rib_pillar_m=4.0, sill_pillar_m=5.0, substope_pillar_m=1.0)
            /// PillarRules(mode="fill", rib_pillar_m=4, sill_pillar_m=5, substope_pillar_m=1)
            #[new]
            #[pyo3(signature = (*, mode = "pillar", rib_pillar_m, sill_pillar_m, substope_pillar_m = 0.0))]
            fn new(
                mode: &str,
                rib_pillar_m: f64,
                sill_pillar_m: f64,
                substope_pillar_m: f64,
            ) -> PyResult<Self> {
                let mode = PillarMode::parse(mode).map_err(to_py)?;
                PillarRules::new(mode, rib_pillar_m, sill_pillar_m, substope_pillar_m)
                    .map(Self::from)
                    .map_err(to_py)
            }

            fn __repr__(&self) -> String {
                format!(
                    "PillarRules(mode={:?}, rib_pillar_m={}, sill_pillar_m={}, substope_pillar_m={})",
                    self.inner.mode.as_str(),
                    self.inner.rib_pillar_m,
                    self.inner.sill_pillar_m,
                    self.inner.substope_pillar_m
                )
            }
        }
    }
}

py_wrapper! {
    /// Branch-and-bound settings.
    ///
    /// They hold the relative and absolute gaps, the time limit, an optional node limit, the worker
    /// threads (0 uses every core) and a seed. The result does not depend on the thread count.
    pub struct PyMipSettings(MipSettings) as "MipSettings";
}

py_methods! {
    /// Stopping rules of the branch-and-bound solver.
    impl PyMipSettings {
        getters {
            rel_gap: f64,
            abs_gap: f64,
            time_limit_s: f64,
            node_limit: Option<u64>,
            threads: usize,
            seed: u64,
        }
        json: serde_validate(MipSettings, "a MipSettings");
        methods {
            /// Parameters
            /// ----------
            /// rel_gap
            ///     Stop when `gap_abs / max(1e-12, |bound|) <= rel_gap`.
            /// abs_gap
            ///     Stop when `gap_abs <= abs_gap`.
            /// time_limit_s
            ///     Wall-clock limit in seconds; the report then says `"time_limit"`.
            /// node_limit
            ///     Maximum number of LP-solved nodes, None for no limit.
            /// threads
            ///     Worker threads for node LPs; 0 uses every available core. The search tree and
            ///     the result do not depend on this value.
            /// seed
            ///     Seed of the deterministic tie-breaking among equally scored branching
            ///     candidates and heuristic moves.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     On a negative or non-finite gap or a non-positive time limit.
            #[new]
            #[pyo3(signature = (*, rel_gap = 1e-4, abs_gap = 1e-6, time_limit_s = 600.0, node_limit = None, threads = 0, seed = 0))]
            fn new(
                rel_gap: f64,
                abs_gap: f64,
                time_limit_s: f64,
                node_limit: Option<u64>,
                threads: usize,
                seed: u64,
            ) -> PyResult<Self> {
                let inner = MipSettings {
                    rel_gap,
                    abs_gap,
                    time_limit_s,
                    node_limit,
                    threads,
                    seed,
                    ..MipSettings::default()
                };
                inner.validate().map_err(to_py)?;
                Ok(Self { inner })
            }

            fn __repr__(&self) -> String {
                format!(
                    "MipSettings(rel_gap={}, abs_gap={}, time_limit_s={}, node_limit={:?}, threads={}, seed={})",
                    self.inner.rel_gap,
                    self.inner.abs_gap,
                    self.inner.time_limit_s,
                    self.inner.node_limit,
                    self.inner.threads,
                    self.inner.seed
                )
            }
        }
    }
}

py_wrapper! {
    /// What one MIP solve reports: status, incumbent, bound, gaps, nodes explored, LP iterations
    /// and solve time.
    pub struct PyMipReport(MipReport) as "MipReport";
}

py_methods! {
    /// Incumbent, proven bound, and gap of a MIP solve.
    impl PyMipReport {
        getters {
            /// `"optimal"`, `"time_limit"`, `"node_limit"`, `"infeasible"` or `"unbounded"`.
            as_str status,
            /// Objective of the best integer solution, None when there is none.
            incumbent: Option<f64>,
            /// Proven bound on the optimum (above it for a maximization).
            bound: f64,
            gap_abs: f64,
            gap_rel: f64,
            nodes_explored: u64,
            /// Explored nodes left unsolved for numerical reasons. Their bounds stay in `bound`, and
            /// the status is `"node_limit"` unless the gap closes despite them.
            nodes_failed: u64,
            lp_iterations: u64,
            solve_time_s: f64,
        }
        json: serde(MipReport, "a MipReport");
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "MipReport(status={:?}, incumbent={:?}, bound={}, gap_rel={:.3e}, nodes={})",
                    self.inner.status.as_str(),
                    self.inner.incumbent,
                    self.inner.bound,
                    self.inner.gap_rel,
                    self.inner.nodes_explored
                )
            }
        }
    }
}

py_wrapper! {
    /// An LP solution: status, objective, primal values `x`, row activities, row duals, reduced
    /// costs and the iteration count.
    pub struct PyLpResult(LpSolution) as "LpResult";
}

py_methods! {
    /// Solution of a linear programme.
    impl PyLpResult {
        getters {
            /// `"optimal"`, `"infeasible"`, `"unbounded"` or `"iteration_limit"`.
            as_str status,
            objective: f64,
            frozen x: f64,
            frozen row_activity: f64,
            /// Derivative of the optimal objective with respect to each row's active bound.
            frozen row_duals: f64,
            /// `c - A^T row_duals`.
            frozen reduced_costs: f64,
            iterations: u64 => |s| s.iterations as u64,
        }
        json: serde(LpSolution, "an LpResult");
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "LpResult(status={:?}, objective={}, iterations={})",
                    self.inner.status.as_str(),
                    self.inner.objective,
                    self.inner.iterations
                )
            }
        }
    }
}

py_wrapper! {
    /// Pillar conflicts between viable stope candidates.
    ///
    /// It holds one edge per conflicting pair, the touching pairs in `"fill"` mode, a clique cover
    /// of the edges, and the number of connected components.
    pub struct PyConflictGraph(ConflictGraph) as "ConflictGraph";
}

py_methods! {
    /// Pillar conflicts between the viable candidates of a pool and their clique cover.
    impl PyConflictGraph {
        getters {
            wrap pillars: PyPillarRules,
            frozen candidate_ids: u32,
            /// Conflicting id pairs, shape `(E, 2)`, smaller id first, sorted.
            pairs edges,
            /// Compatible pairs whose envelopes touch (`"fill"` mode), shape `(T, 2)`.
            pairs touching,
            /// Clique cover: every edge lies in a clique, no clique lies inside another.
            tuple_frozen cliques => |s| s.cliques.iter().cloned(),
            n_components: usize,
        }
        json: core(ConflictGraph);
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "ConflictGraph({} candidates, {} edges, {} cliques, {} components)",
                    self.inner.candidate_ids.len(),
                    self.inner.edges.len(),
                    self.inner.cliques.len(),
                    self.inner.n_components
                )
            }
        }
    }
}

py_wrapper! {
    /// The stopes `select_stopes` or `select_stopes_cvar` chose.
    ///
    /// It holds the selected candidates and the opened levels, the MIP reports, the candidates each
    /// selection displaced, reserve tables by stope, level and domain, and the pairs a scheduler
    /// needs (`shared_faces`, `vertical_arcs`). `to_solids` returns the stope solids.
    pub struct PyStopeSelectionResult(StopeSelectionResult) as "StopeSelectionResult";
}

py_methods! {
    /// Selected stopes, the MIP report, exact reserve tables, and scheduling relations.
    impl PyStopeSelectionResult {
        getters {
            frozen selected_ids: u32 => |s| s.selection.selected_ids.clone(),
            /// Levels whose opening cost the selection pays.
            frozen opened_levels: i32 => |s| s.selection.opened_levels.clone(),
            /// Summed report: incumbents and bounds add over the independent components.
            wrap report: PyMipReport => |s| s.selection.report,
            /// One report per connected component, ordered by smallest member id.
            tuple_wrap component_reports: PyMipReport => |s| s.selection.components.iter().map(|c| c.report),
            /// Member ids of each component, matching `component_reports`.
            tuple_frozen components => |s| s.selection.components.iter().map(|c| c.candidate_ids.clone()),
            table by_stope => |s| s.by_stope_table(),
            table by_level => |s| s.by_level_table(),
            table by_domain => |s| s.by_domain_table(),
            /// Viable candidates left out, with the winner that displaced them (-1 for a level cost).
            table rejections => |s| s.rejections_table(),
            pairs shared_faces,
            pairs vertical_arcs,
            /// Mean net value over the realisations (CVaR selection), or the objective from candidate
            /// values net of level opening costs (deterministic selection).
            expected_value: f64,
            /// Lower-tail CVaR of the net value at `alpha`; None for a deterministic selection.
            cvar: Option<f64>,
            /// Tail fraction of `cvar`; None for a deterministic selection.
            alpha: Option<f64>,
            /// Net value of the selection in each realisation; empty for a deterministic selection.
            frozen scenario_values: f64,
            /// Destination rule of a blasted stope in each realisation: `"always_mill"`,
            /// `"cutoff_waste"` or `"best_destination"`. A deterministic selection mills every stope.
            as_str recourse,
            /// Diluted tonnes of the selection milled in each realisation; empty for a deterministic
            /// selection. With `scenario_waste_tonnes` it adds up to the tonnes blasted.
            frozen scenario_milled_tonnes: f64,
            /// Diluted tonnes of the selection sent to waste in each realisation.
            frozen scenario_waste_tonnes: f64,
            /// Diluted metal of the stopes milled in each realisation.
            frozen scenario_milled_metal: f64,
            precomputed_fractions: bool,
            /// `(severity, message)` findings. In `"fill"` mode an odd cycle of touching stopes has
            /// no alternating primary and secondary pattern; an `"error"` finding names the cycle,
            /// and `is_primary` then marks two touching stopes of that cycle alike.
            findings findings => |s| &s.validation.findings,
            /// The `StopeRules` the stopes were generated and valued with.
            wrap rules: PyStopeRules,
            tuple_wrap selected: PyStopeCandidate => |s| s.selected.iter().cloned(),
        }
        json: core(StopeSelectionResult);
        methods {
            /// Closed meshes, kind `mesh`, of the selected stopes in id order.
            ///
            /// Parameters
            /// ----------
            /// part
            ///     `"diluted"` (core plus skins) or `"core"`.
            ///
            /// Returns
            /// -------
            /// tuple of dict
            ///     One outward-wound triangle mesh per selected stope. On a planar framework it is
            ///     one closed shell. On a model-derived framework the lattice map changes at every
            ///     section, so the mesh holds one closed shell per section, each in its own frame;
            ///     its enclosed volume is the sum of the section volumes the reserves integrate.
            #[pyo3(signature = (*, part = "diluted"))]
            fn to_solids<'py>(&self, py: Python<'py>, part: &str) -> PyResult<Bound<'py, PyTuple>> {
                let diluted = match part {
                    "diluted" => true,
                    "core" => false,
                    other => {
                        return Err(invalid(format!(
                            "part {other:?} is not \"core\" or \"diluted\""
                        )));
                    }
                };
                let meshes = py.detach(|| self.inner.solids(diluted)).map_err(to_py)?;
                let crs = self.inner.framework.grid.crs.as_deref();
                let unit = self.inner.framework.grid.length_unit.as_deref();
                let out = meshes
                    .into_iter()
                    .map(|(_, m)| make_mesh(py, &m.coords, &m.triangles, crs, unit))
                    .collect::<PyResult<Vec<_>>>()?;
                PyTuple::new(py, out)
            }

            fn __repr__(&self) -> String {
                let r = &self.inner.selection.report;
                format!(
                    "StopeSelectionResult({} stopes, status={:?}, incumbent={:?}, bound={}, gap_rel={:.3e})",
                    self.inner.selection.selected_ids.len(),
                    r.status.as_str(),
                    r.incumbent,
                    r.bound,
                    r.gap_rel
                )
            }
        }
    }
}

#[pyfunction]
fn _build_pillar_conflicts(
    py: Python,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    pool: PyRef<PyStopeCandidatePool>,
    pillars: PyRef<PyPillarRules>,
) -> PyResult<PyConflictGraph> {
    let (fw, rl, pl, pr) = (&framework.inner, &rules.inner, &pool.inner, &pillars.inner);
    py.detach(|| build_pillar_conflicts(fw, rl, pl, pr))
        .map(PyConflictGraph::from)
        .map_err(to_py)
}

#[pyfunction]
#[pyo3(signature = (framework, rules, pool, conflicts, econ, density, grade, domain, level_opening_costs, mip, fractions, cure_lag_days, subblocks = None))]
fn _select_stopes(
    py: Python,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    pool: PyRef<PyStopeCandidatePool>,
    conflicts: PyRef<PyConflictGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grade: PyReadonlyArray1<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    level_opening_costs: BTreeMap<i32, f64>,
    mip: Option<PyRef<PyMipSettings>>,
    fractions: Option<BTreeMap<u32, (PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>>,
    cure_lag_days: f64,
    subblocks: Option<(GridArgs, SubArgs)>,
) -> PyResult<PyStopeSelectionResult> {
    let settings = mip_or_default(mip);
    let owned = owned_fractions(&fractions)?;
    let subs = match subblocks {
        None => None,
        Some((grid_args, sub_args)) => {
            if owned.is_some() {
                return Err(invalid(
                    "fractions are per parent block; a sub-blocked model takes no fractions",
                ));
            }
            let g = grid(grid_args)?;
            let spec = &framework.inner.grid;
            if g.origin != spec.origin
                || g.size != spec.size
                || g.count != spec.count
                || g.rotation != spec.rotation
            {
                return Err(invalid(
                    "the sub-blocked model's parent grid is not the framework's grid",
                ));
            }
            Some(crate::subblocks(&g, sub_args)?)
        }
    };
    let blocks = build_block_attrs(&density, &grade, &domain)?;
    let (fw, rl, pl, cg, ec) = (
        &framework.inner,
        &rules.inner,
        &pool.inner,
        &conflicts.inner,
        &econ.inner,
    );
    py.detach(|| match &subs {
        Some(s) => select_and_evaluate_subblocked(
            fw,
            rl,
            pl,
            cg,
            ec,
            &blocks,
            s,
            &level_opening_costs,
            &settings,
            cure_lag_days,
        ),
        None => select_and_evaluate(
            fw,
            rl,
            pl,
            cg,
            ec,
            &blocks,
            &level_opening_costs,
            &settings,
            owned.as_ref(),
            cure_lag_days,
        ),
    })
    .map(PyStopeSelectionResult::from)
    .map_err(to_py)
}

fn owned_fractions(
    fractions: &Option<BTreeMap<u32, (PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>>,
) -> PyResult<Option<PrecomputedFractions>> {
    fractions
        .as_ref()
        .map(|map| {
            map.iter()
                .map(|(&id, (c, d))| Ok((id, (c.as_slice()?.to_vec(), d.as_slice()?.to_vec()))))
                .collect()
        })
        .transpose()
}

#[pyfunction]
#[pyo3(signature = (framework, rules, pool, conflicts, econ, density, realisations, domain, level_opening_costs, mip, fractions, cure_lag_days, lambda_ev, alpha, probability_target, test_domains = false, method = "coupled", recourse = "always_mill"))]
fn _select_stopes_cvar(
    py: Python,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    pool: PyRef<PyStopeCandidatePool>,
    conflicts: PyRef<PyConflictGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    realisations: PyReadonlyArray2<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    level_opening_costs: BTreeMap<i32, f64>,
    mip: Option<PyRef<PyMipSettings>>,
    fractions: Option<BTreeMap<u32, (PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>>,
    cure_lag_days: f64,
    lambda_ev: f64,
    alpha: f64,
    probability_target: f64,
    test_domains: bool,
    method: &str,
    recourse: &str,
) -> PyResult<PyStopeSelectionResult> {
    let options = parse_cvar_opts(lambda_ev, alpha, probability_target, method, recourse)?;
    let settings = mip_or_default(mip);
    let owned = owned_fractions(&fractions)?;
    let real = build_realisations(&density, &realisations, &domain, test_domains)?;
    let (fw, rl, pl, cg, ec) = (
        &framework.inner,
        &rules.inner,
        &pool.inner,
        &conflicts.inner,
        &econ.inner,
    );
    py.detach(|| {
        select_and_evaluate_cvar(
            fw,
            rl,
            pl,
            cg,
            ec,
            &real,
            &level_opening_costs,
            &options,
            &settings,
            owned.as_ref(),
            cure_lag_days,
        )
    })
    .map(PyStopeSelectionResult::from)
    .map_err(to_py)
}

#[pyfunction]
#[pyo3(signature = (framework, rules, pool, conflicts, econ, density, realisations, domain, level_opening_costs, mip, fractions, cure_lag_days, alpha, probability_target, max_points, test_domains = false, method = "coupled", recourse = "always_mill"))]
fn _stope_cvar_frontier<'py>(
    py: Python<'py>,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    pool: PyRef<PyStopeCandidatePool>,
    conflicts: PyRef<PyConflictGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    realisations: PyReadonlyArray2<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    level_opening_costs: BTreeMap<i32, f64>,
    mip: Option<PyRef<PyMipSettings>>,
    fractions: Option<BTreeMap<u32, (PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>>,
    cure_lag_days: f64,
    alpha: f64,
    probability_target: f64,
    max_points: usize,
    test_domains: bool,
    method: &str,
    recourse: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let method = CvarMethod::parse(method).map_err(to_py)?;
    let recourse = Recourse::parse(recourse).map_err(to_py)?;
    let settings = mip_or_default(mip);
    let owned = owned_fractions(&fractions)?;
    let real = build_realisations(&density, &realisations, &domain, test_domains)?;
    let (fw, rl, pl, cg, ec) = (
        &framework.inner,
        &rules.inner,
        &pool.inner,
        &conflicts.inner,
        &econ.inner,
    );
    let points = py
        .detach(|| {
            cvar_frontier_and_evaluate(
                fw,
                rl,
                pl,
                cg,
                ec,
                &real,
                &level_opening_costs,
                alpha,
                probability_target,
                max_points,
                method,
                recourse,
                &settings,
                owned.as_ref(),
                cure_lag_days,
            )
        })
        .map_err(to_py)?;
    PyTuple::new(py, points.into_iter().map(PyStopeSelectionResult::from))
}

py_wrapper! {
    /// Candidate pools of several frameworks merged under one id space, with the design
    /// alternative of every candidate and the pillar conflicts within and across the frameworks.
    ///
    /// `merge_stope_pools` builds it. Part `k` holds the candidates of framework `k` under
    /// merged ids: the id in the source pool plus `offsets[k]`.
    pub struct PyStopeDesignPool(DesignPool) as "StopeDesignPool";
}

py_methods! {
    /// Design-tagged candidates of several frameworks and their conflict graph.
    impl PyStopeDesignPool {
        getters {
            tuple_wrap frameworks: PyStopeFramework => |s| s.parts.iter().map(|p| p.framework.clone()),
            tuple_wrap rules: PyStopeRules => |s| s.parts.iter().map(|p| p.rules.clone()),
            /// The pool of each part, its candidates under merged ids.
            tuple_wrap pools: PyStopeCandidatePool => |s| s.parts.iter().map(|p| p.pool.clone()),
            /// Merged id of candidate 0 of each part.
            frozen offsets: u32 => |s| s.parts.iter().map(|p| p.offset).collect(),
            /// `{level: design id}` of each part.
            level_designs: Vec<BTreeMap<i32, u32>> => |s| s.parts.iter().map(|p| p.level_designs.clone()).collect(),
            frozen design_ids: u32 => |s| s.designs.ids.clone(),
            /// Opening cost of each design, in the order of `design_ids`.
            frozen design_costs: f64 => |s| s.designs.costs.clone(),
            /// `{child: parent}`: a child design is selected only with its parent.
            design_parents: BTreeMap<u32, u32> => |s| s.designs.parents.iter().copied().collect(),
            /// Sets of designs of which at most one is selected.
            tuple_frozen design_conflicts => |s| s.designs.conflicts.iter().cloned(),
            /// `(candidate id, design id)` of every viable candidate on a level with a design,
            /// shape `(T, 2)`.
            pairs candidate_designs => |s| &s.designs.candidates,
            /// Conflicts over the merged ids: those of each part, and those across parts between
            /// candidates whose designs can both be selected.
            wrap conflicts: PyConflictGraph => |s| s.graph.clone(),
        }
        json: core(DesignPool);
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "StopeDesignPool({} parts, {} candidates, {} designs, {} edges)",
                    self.inner.parts.len(),
                    self.inner.graph.candidate_ids.len(),
                    self.inner.designs.ids.len(),
                    self.inner.graph.edges.len()
                )
            }
        }
    }
}

py_wrapper! {
    /// The stopes and design alternatives `select_stope_designs` or
    /// `select_stope_designs_cvar` chose over a `StopeDesignPool`.
    ///
    /// It holds the joint selection in merged ids with its MIP report, the selected designs, and
    /// one `StopeSelectionResult` per part with the reserves of that framework's stopes.
    pub struct PyStopeDesignSelection(DesignSelectionResult) as "StopeDesignSelection";
}

py_methods! {
    /// Selected stopes and design alternatives, the MIP report, and reserves per framework.
    impl PyStopeDesignSelection {
        getters {
            /// Selected candidates in merged ids, ascending.
            frozen selected_ids: u32 => |s| s.selection.selected_ids.clone(),
            /// Design alternatives whose opening cost the selection pays, ascending.
            frozen selected_designs: u32 => |s| s.selection.selected_designs.clone(),
            /// Joint report: incumbent, proven bound, and gap of the selection over every part. A
            /// deterministic selection sums them over its independent components.
            wrap report: PyMipReport => |s| s.selection.report,
            /// One report per connected component, ordered by smallest member id.
            tuple_wrap component_reports: PyMipReport => |s| s.selection.components.iter().map(|c| c.report),
            /// Member ids of each component, matching `component_reports`.
            tuple_frozen components => |s| s.selection.components.iter().map(|c| c.candidate_ids.clone()),
            /// One `StopeSelectionResult` per part of the pool, in merged ids, with the reserve
            /// tables and solids of that framework's selected stopes. Its `report` repeats the joint
            /// report, and its `expected_value`, `cvar` and `scenario_values` count the part's
            /// stopes alone, before design costs.
            tuple_wrap parts: PyStopeSelectionResult => |s| s.parts.iter().cloned(),
            /// One row per design alternative: `design`, `parent` (-1 for none), `opening_cost`,
            /// `selected`, and the `n_stopes` and summed `value` of the selected stopes on it.
            table by_design => |s| s.by_design_table(),
            /// Selected pairs whose envelopes touch, within and across frameworks (`"fill"` mode),
            /// shape `(F, 2)`.
            pairs shared_faces,
            /// Objective of a deterministic selection (candidate values less the opening costs of
            /// the selected designs), or the mean net value over the realisations.
            expected_value: f64,
            /// Lower-tail CVaR of the net value at `alpha`; None for a deterministic selection.
            cvar: Option<f64>,
            /// Tail fraction of `cvar`; None for a deterministic selection.
            alpha: Option<f64>,
            /// Net value of the joint selection in each realisation, design costs subtracted; empty
            /// for a deterministic selection.
            frozen scenario_values: f64,
            /// `(severity, message)` findings on the joint selection: an odd cycle of touching
            /// `"fill"` stopes over the whole pool is an `"error"` finding.
            findings findings => |s| &s.validation.findings,
        }
        json: core(DesignSelectionResult);
        methods {
            fn __repr__(&self) -> String {
                let r = &self.inner.selection.report;
                format!(
                    "StopeDesignSelection({} stopes, designs={:?}, status={:?}, incumbent={:?}, bound={}, gap_rel={:.3e})",
                    self.inner.selection.selected_ids.len(),
                    self.inner.selection.selected_designs,
                    r.status.as_str(),
                    r.incumbent,
                    r.bound,
                    r.gap_rel
                )
            }
        }
    }
}

type PyDesignPart<'py> = (
    PyRef<'py, PyStopeFramework>,
    PyRef<'py, PyStopeRules>,
    PyRef<'py, PyStopeCandidatePool>,
    BTreeMap<i32, u32>,
);

#[pyfunction]
fn _merge_stope_pools(
    py: Python,
    parts: Vec<PyDesignPart>,
    pillars: PyRef<PyPillarRules>,
    design_ids: Vec<u32>,
    design_costs: Vec<f64>,
    design_parents: Vec<(u32, u32)>,
    design_conflicts: Vec<Vec<u32>>,
) -> PyResult<PyStopeDesignPool> {
    let designs = DesignAlternatives {
        ids: design_ids,
        costs: design_costs,
        parents: design_parents,
        conflicts: design_conflicts,
        candidates: Vec::new(),
    };
    let input: Vec<DesignPartInput<'_>> = parts
        .iter()
        .map(|(f, r, p, l)| (&f.inner, &r.inner, &p.inner, l))
        .collect();
    let pr = &pillars.inner;
    py.detach(|| merge_stope_pools(&input, pr, &designs))
        .map(PyStopeDesignPool::from)
        .map_err(to_py)
}

#[pyfunction]
fn _select_stope_designs(
    py: Python,
    design_pool: PyRef<PyStopeDesignPool>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grade: PyReadonlyArray1<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    mip: Option<PyRef<PyMipSettings>>,
    cure_lag_days: f64,
) -> PyResult<PyStopeDesignSelection> {
    let settings = mip_or_default(mip);
    let blocks = build_block_attrs(&density, &grade, &domain)?;
    let (pool, ec) = (&design_pool.inner, &econ.inner);
    py.detach(|| select_and_evaluate_designs(pool, ec, &blocks, &settings, cure_lag_days))
        .map(PyStopeDesignSelection::from)
        .map_err(to_py)
}

#[pyfunction]
#[pyo3(signature = (design_pool, econ, density, realisations, domain, mip, cure_lag_days, lambda_ev, alpha, probability_target, test_domains = false, method = "coupled", recourse = "always_mill"))]
fn _select_stope_designs_cvar(
    py: Python,
    design_pool: PyRef<PyStopeDesignPool>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    realisations: PyReadonlyArray2<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    mip: Option<PyRef<PyMipSettings>>,
    cure_lag_days: f64,
    lambda_ev: f64,
    alpha: f64,
    probability_target: f64,
    test_domains: bool,
    method: &str,
    recourse: &str,
) -> PyResult<PyStopeDesignSelection> {
    let options = parse_cvar_opts(lambda_ev, alpha, probability_target, method, recourse)?;
    let settings = mip_or_default(mip);
    let real = build_realisations(&density, &realisations, &domain, test_domains)?;
    let (pool, ec) = (&design_pool.inner, &econ.inner);
    py.detach(|| {
        select_and_evaluate_designs_cvar(pool, ec, &real, &options, &settings, cure_lag_days)
    })
    .map(PyStopeDesignSelection::from)
    .map_err(to_py)
}

py_wrapper! {
    /// One stope layout per grade realisation and the inclusion probability of each block.
    ///
    /// `solve_realisation_stopes` builds it. `results[s]` is the selection on the candidates
    /// generated on realisation `s`, with its MIP report and its reserves on that realisation. The
    /// four tables give the tonnes, metal, grade and value of the layouts in every realisation and
    /// their spread, for the whole layout and for each level of the framework.
    pub struct PyRealisationStopes(RealisationStopes) as "RealisationStopes";
}

py_methods! {
    impl PyRealisationStopes {
        getters {
            /// One `StopeSelectionResult` per realisation. Stope ids number the pool of that
            /// realisation, so one id names different shapes in two results.
            tuple_wrap results: PyStopeSelectionResult => |s| s.results.iter().cloned(),
            /// Fraction of the realisations in which the diluted solids of the selected stopes hold
            /// more than 1e-9 of each block's volume, one value per block.
            frozen inclusion_probability: f64,
            /// Quantile levels of the summary tables.
            frozen quantiles: f64,
            /// One row: for each of `diluted_tonnes`, `diluted_metal`, `diluted_grade` and `value`
            /// of the whole layout, the `_mean`, `_min`, `_max` and one `_p<percent>` per quantile
            /// over the equally likely realisations. A quantile is the smallest total whose
            /// cumulative frequency reaches its level. `diluted_grade_mean` is the mean of the
            /// layouts' grades, not the grade of the mean tonnes.
            table summary => |s| s.total_tables().0,
            /// One row per realisation: `realisation`, `n_stopes`, `diluted_tonnes`,
            /// `diluted_metal`, `diluted_grade` and `value`. The value sums the stope values from
            /// exact block fractions, net of the level opening costs.
            table by_realisation => |s| s.total_tables().1,
            /// As `summary`, one row per level of the framework, keyed by `level`.
            table level_summary => |s| s.level_tables().0,
            /// As `by_realisation`, one row per level and realisation, keyed by `level` and
            /// `realisation`. A level without stopes in a realisation counts 0 there, a level's value
            /// is net of its opening cost, and the levels add up to `by_realisation`.
            table level_by_realisation => |s| s.level_tables().1,
        }
        json: core(RealisationStopes);
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "RealisationStopes({} realisations, {} blocks in at least one layout)",
                    self.inner.results.len(),
                    self.inner
                        .inclusion_probability
                        .iter()
                        .filter(|&&p| p > 0.0)
                        .count()
                )
            }
        }
    }
}

#[pyfunction]
fn _solve_realisation_stopes(
    py: Python,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    pillars: PyRef<PyPillarRules>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    realisations: PyReadonlyArray2<f64>,
    domain: Option<PyReadonlyArray1<i32>>,
    exclusion: Option<PyReadonlyArray1<f64>>,
    level_opening_costs: BTreeMap<i32, f64>,
    mip: Option<PyRef<PyMipSettings>>,
    cure_lag_days: f64,
    quantiles: PyReadonlyArray1<f64>,
    test_domains: bool,
) -> PyResult<PyRealisationStopes> {
    let settings = mip_or_default(mip);
    let real = build_realisations(&density, &realisations, &domain, test_domains)?;
    let excl = opt_slice(&exclusion)?;
    let qs = quantiles.as_slice()?;
    let (fw, rl, pr, ec) = (&framework.inner, &rules.inner, &pillars.inner, &econ.inner);
    py.detach(|| {
        solve_realisation_stopes(
            fw,
            rl,
            pr,
            ec,
            &real,
            excl,
            &level_opening_costs,
            &settings,
            cure_lag_days,
            qs,
        )
    })
    .map(PyRealisationStopes::from)
    .map_err(to_py)
}

#[pyfunction]
fn _stope_risk_profile<'py>(
    py: Python<'py>,
    layouts: Vec<PyRef<'py, PyStopeSelectionResult>>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    realisations: PyReadonlyArray2<f64>,
    recourse: &str,
    quantiles: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let recourse = Recourse::parse(recourse).map_err(to_py)?;
    let real = build_realisations(&density, &realisations, &None, false)?;
    let qs = quantiles.as_slice()?;
    let refs: Vec<&StopeSelectionResult> = layouts.iter().map(|l| &l.inner).collect();
    let ec = &econ.inner;
    let p = py
        .detach(|| stope_risk_profile(&refs, ec, &real, recourse, qs))
        .map_err(to_py)?;
    let tables = [
        p.summary,
        p.by_realisation,
        p.level_summary,
        p.level_by_realisation,
        p.stope_summary,
        p.stope_by_realisation,
    ];
    PyTuple::new(
        py,
        tables
            .into_iter()
            .map(|t| table_to_py(py, t))
            .collect::<PyResult<Vec<_>>>()?,
    )
}

/// Exact fractions of each block inside one candidate's core and diluted solids.
///
/// The solids are clipped against every block they cross, so fraction times block volume
/// sums to the solid's exact volume over blocks inside the grid.
///
/// Parameters
/// ----------
/// framework
///     The `StopeFramework` the candidate was generated on.
/// rules
///     The `StopeRules` whose skins form the diluted solid.
/// candidate
///     A `StopeCandidate`.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     `(nodes, core, diluted)`: block row indices (ascending, uint64) and the fraction
///     of each block inside the core and inside the core plus skins.
///
/// Raises
/// ------
/// InvalidInput
///     When the candidate lies outside the framework lattice.
#[pyfunction]
fn stope_block_fractions<'py>(
    py: Python<'py>,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    candidate: PyRef<PyStopeCandidate>,
) -> PyResult<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (fw, rl, cand) = (&framework.inner, &rules.inner, &candidate.inner);
    let f = py
        .detach(|| exact_block_fractions(fw, rl, cand))
        .map_err(to_py)?;
    Ok((
        frozen(py, f.nodes.iter().map(|&n| n as u64).collect())?,
        frozen(py, f.core)?,
        frozen(py, f.diluted)?,
    ))
}

fn build_lp(
    sense: &str,
    c: &PyReadonlyArray1<f64>,
    a: &PyReadonlyArray2<f64>,
    row_lower: &PyReadonlyArray1<f64>,
    row_upper: &PyReadonlyArray1<f64>,
    col_lower: &PyReadonlyArray1<f64>,
    col_upper: &PyReadonlyArray1<f64>,
) -> PyResult<LpModel> {
    let sense = match sense {
        "minimize" => Sense::Minimize,
        "maximize" => Sense::Maximize,
        other => {
            return Err(invalid(format!(
                "sense {other:?} is not \"minimize\" or \"maximize\""
            )));
        }
    };
    let c = c.as_slice()?;
    let n = c.len();
    let a = a.as_array();
    let shape = a.shape().to_vec();
    let m = shape[0];
    if shape[1] != n {
        return Err(invalid(format!("a has shape {shape:?}; c has {n} entries")));
    }
    let (rl, ru, cl, cu) = (
        row_lower.as_slice()?,
        row_upper.as_slice()?,
        col_lower.as_slice()?,
        col_upper.as_slice()?,
    );
    if rl.len() != m || ru.len() != m || cl.len() != n || cu.len() != n {
        return Err(invalid(
            "row bounds need one entry per row of a and column bounds one per column",
        ));
    }
    let mut lp = LpModel::new(sense);
    for j in 0..n {
        lp.add_col_with(c[j], cl[j], cu[j], &[]).map_err(to_py)?;
    }
    for i in 0..m {
        let row: Vec<(usize, f64)> = (0..n)
            .filter(|&j| a[[i, j]] != 0.0)
            .map(|j| (j, a[[i, j]]))
            .collect();
        lp.add_row(rl[i], ru[i], &row).map_err(to_py)?;
    }
    Ok(lp)
}

/// Solves a linear programme with the in-house revised dual simplex.
///
/// Optimizes `c x` subject to `row_lower <= a x <= row_upper` and
/// `col_lower <= x <= col_upper`; infinite bounds are allowed.
///
/// Parameters
/// ----------
/// c
///     Objective coefficients, length `n`.
/// a
///     Dense constraint matrix, shape `(m, n)`.
/// row_lower, row_upper
///     Row bounds, length `m`.
/// col_lower, col_upper
///     Column bounds, length `n`.
/// sense
///     `"minimize"` or `"maximize"`.
///
/// Returns
/// -------
/// LpResult
///     Status, objective, primal values, row activities, row duals, and reduced costs.
///
/// Raises
/// ------
/// InvalidInput
///     On mismatched shapes, crossed or NaN bounds, or an unknown sense.
#[pyfunction]
#[pyo3(signature = (c, a, row_lower, row_upper, col_lower, col_upper, *, sense = "minimize"))]
fn solve_lp(
    py: Python,
    c: PyReadonlyArray1<f64>,
    a: PyReadonlyArray2<f64>,
    row_lower: PyReadonlyArray1<f64>,
    row_upper: PyReadonlyArray1<f64>,
    col_lower: PyReadonlyArray1<f64>,
    col_upper: PyReadonlyArray1<f64>,
    sense: &str,
) -> PyResult<PyLpResult> {
    let lp = build_lp(
        sense, &c, &a, &row_lower, &row_upper, &col_lower, &col_upper,
    )?;
    py.detach(|| SimplexSolver::new(LpSettings::default()).solve(&lp))
        .map(PyLpResult::from)
        .map_err(to_py)
}

/// Solves a mixed-integer programme with the in-house branch-and-bound solver.
///
/// Parameters
/// ----------
/// c, a, row_lower, row_upper, col_lower, col_upper
///     The linear programme, as in `solve_lp`.
/// integer
///     Boolean mask of the integer columns, length `n`.
/// sense
///     `"minimize"` or `"maximize"`.
/// mip
///     `MipSettings` with the gap, time, and node limits.
///
/// Returns
/// -------
/// tuple
///     `(report, x)`: the `MipReport` with incumbent, proven bound, and gap, and the
///     best integer solution, None when none was found.
///
/// Raises
/// ------
/// InvalidInput
///     On mismatched shapes, crossed bounds, or an unknown sense.
#[pyfunction]
#[pyo3(signature = (c, a, row_lower, row_upper, col_lower, col_upper, integer, *, sense = "minimize", mip = None))]
fn solve_mip<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<f64>,
    a: PyReadonlyArray2<f64>,
    row_lower: PyReadonlyArray1<f64>,
    row_upper: PyReadonlyArray1<f64>,
    col_lower: PyReadonlyArray1<f64>,
    col_upper: PyReadonlyArray1<f64>,
    integer: PyReadonlyArray1<bool>,
    sense: &str,
    mip: Option<PyRef<PyMipSettings>>,
) -> PyResult<(PyMipReport, Option<Bound<'py, PyArray1<f64>>>)> {
    let lp = build_lp(
        sense, &c, &a, &row_lower, &row_upper, &col_lower, &col_upper,
    )?;
    let model = MipModel::from_lp(lp, integer.as_slice()?.to_vec()).map_err(to_py)?;
    let settings = mip_or_default(mip);
    let sol = py
        .detach(|| BranchAndBoundSolver::new(settings).solve(&model))
        .map_err(to_py)?;
    let x = sol.x.map(|v| frozen(py, v)).transpose()?;
    Ok((PyMipReport { inner: sol.report }, x))
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyPillarRules>()?;
    m.add_class::<PyMipSettings>()?;
    m.add_class::<PyMipReport>()?;
    m.add_class::<PyLpResult>()?;
    m.add_class::<PyConflictGraph>()?;
    m.add_class::<PyStopeSelectionResult>()?;
    m.add_class::<PyStopeDesignPool>()?;
    m.add_class::<PyStopeDesignSelection>()?;
    m.add_function(wrap_pyfunction!(_build_pillar_conflicts, m)?)?;
    m.add_function(wrap_pyfunction!(_select_stopes, m)?)?;
    m.add_function(wrap_pyfunction!(_select_stopes_cvar, m)?)?;
    m.add_function(wrap_pyfunction!(_stope_cvar_frontier, m)?)?;
    m.add_function(wrap_pyfunction!(_merge_stope_pools, m)?)?;
    m.add_function(wrap_pyfunction!(_select_stope_designs, m)?)?;
    m.add_function(wrap_pyfunction!(_select_stope_designs_cvar, m)?)?;
    m.add_class::<PyRealisationStopes>()?;
    m.add_function(wrap_pyfunction!(_solve_realisation_stopes, m)?)?;
    m.add_function(wrap_pyfunction!(_stope_risk_profile, m)?)?;
    m.add_function(wrap_pyfunction!(stope_block_fractions, m)?)?;
    m.add_function(wrap_pyfunction!(solve_lp, m)?)?;
    m.add_function(wrap_pyfunction!(solve_mip, m)?)?;
    Ok(())
}
