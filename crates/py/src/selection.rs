use std::collections::BTreeMap;

use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpSettings, LpSolution, MipModel, MipReport, MipSettings, Sense,
    SimplexSolver,
};
use mineplanning_stope::reserves::exact_block_fractions;
use mineplanning_stope::{
    BlockAttributes, ConflictGraph, CvarMethod, CvarOptions, DesignAlternatives, DesignPartInput,
    DesignPool, DesignSelectionResult, PillarMode, PillarRules, PrecomputedFractions,
    RealisationStopes, Realisations, Recourse, StopeSelectionResult, build_pillar_conflicts,
    cvar_frontier_and_evaluate, merge_stope_pools, select_and_evaluate, select_and_evaluate_cvar,
    select_and_evaluate_designs, select_and_evaluate_designs_cvar, select_and_evaluate_subblocked,
    solve_realisation_stopes, stope_risk_profile,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::economics::PyEconomicModel;
use crate::stope::{
    PyStopeCandidate, PyStopeCandidatePool, PyStopeFramework, PyStopeRules, core_table_to_py,
};
use crate::{GridArgs, SubArgs, frozen, grid, invalid, to_py};

fn pairs<'py>(py: Python<'py>, p: &[(u32, u32)]) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let flat: Vec<u32> = p.iter().flat_map(|&(a, b)| [a, b]).collect();
    let array = PyArray1::from_vec(py, flat).reshape([p.len(), 2])?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

/// Pillar widths between stopes.
///
/// `rib_pillar_m` applies on one level, `sill_pillar_m` between levels, and `substope_pillar_m`
/// between substopes of one column. `mode` is `"pillar"` or `"fill"`; in `"fill"` mode touching
/// stopes stay compatible.
#[pyclass(
    module = "mineplanning",
    name = "PillarRules",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyPillarRules {
    pub(crate) inner: PillarRules,
}

/// Minimum rock widths between mined stope envelopes (core plus dilution skins).
#[pymethods]
impl PyPillarRules {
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
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn mode(&self) -> &'static str {
        self.inner.mode.as_str()
    }

    #[getter]
    fn rib_pillar_m(&self) -> f64 {
        self.inner.rib_pillar_m
    }

    #[getter]
    fn sill_pillar_m(&self) -> f64 {
        self.inner.sill_pillar_m
    }

    #[getter]
    fn substope_pillar_m(&self) -> f64 {
        self.inner.substope_pillar_m
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        PillarRules::from_json(json_str)
            .map(|inner| Self { inner })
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

/// Branch-and-bound settings.
///
/// They hold the relative and absolute gaps, the time limit, an optional node limit, the worker
/// threads (0 uses every core) and a seed. The result does not depend on the thread count.
#[pyclass(
    module = "mineplanning",
    name = "MipSettings",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyMipSettings {
    pub(crate) inner: MipSettings,
}

/// Stopping rules of the branch-and-bound solver.
#[pymethods]
impl PyMipSettings {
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

    #[getter]
    fn rel_gap(&self) -> f64 {
        self.inner.rel_gap
    }

    #[getter]
    fn abs_gap(&self) -> f64 {
        self.inner.abs_gap
    }

    #[getter]
    fn time_limit_s(&self) -> f64 {
        self.inner.time_limit_s
    }

    #[getter]
    fn node_limit(&self) -> Option<u64> {
        self.inner.node_limit
    }

    #[getter]
    fn threads(&self) -> usize {
        self.inner.threads
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let inner: MipSettings = serde_json::from_str(json_str)
            .map_err(|e| invalid(format!("not a MipSettings JSON: {e}")))?;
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

/// What one MIP solve reports: status, incumbent, bound, gaps, nodes explored, LP iterations
/// and solve time.
#[pyclass(
    module = "mineplanning",
    name = "MipReport",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyMipReport {
    pub(crate) inner: MipReport,
}

/// Incumbent, proven bound, and gap of a MIP solve.
#[pymethods]
impl PyMipReport {
    /// `"optimal"`, `"time_limit"`, `"node_limit"`, `"infeasible"` or `"unbounded"`.
    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    /// Objective of the best integer solution, None when there is none.
    #[getter]
    fn incumbent(&self) -> Option<f64> {
        self.inner.incumbent
    }

    /// Proven bound on the optimum (above it for a maximization).
    #[getter]
    fn bound(&self) -> f64 {
        self.inner.bound
    }

    #[getter]
    fn gap_abs(&self) -> f64 {
        self.inner.gap_abs
    }

    #[getter]
    fn gap_rel(&self) -> f64 {
        self.inner.gap_rel
    }

    #[getter]
    fn nodes_explored(&self) -> u64 {
        self.inner.nodes_explored
    }

    /// Explored nodes left unsolved for numerical reasons. Their bounds stay in `bound`, and
    /// the status is `"node_limit"` unless the gap closes despite them.
    #[getter]
    fn nodes_failed(&self) -> u64 {
        self.inner.nodes_failed
    }

    #[getter]
    fn lp_iterations(&self) -> u64 {
        self.inner.lp_iterations
    }

    #[getter]
    fn solve_time_s(&self) -> f64 {
        self.inner.solve_time_s
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        serde_json::from_str(json_str)
            .map(|inner| Self { inner })
            .map_err(|e| invalid(format!("not a MipReport JSON: {e}")))
    }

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

/// An LP solution: status, objective, primal values `x`, row activities, row duals, reduced
/// costs and the iteration count.
#[pyclass(
    module = "mineplanning",
    name = "LpResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyLpResult {
    pub(crate) inner: LpSolution,
}

/// Solution of a linear programme.
#[pymethods]
impl PyLpResult {
    /// `"optimal"`, `"infeasible"`, `"unbounded"` or `"iteration_limit"`.
    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.x.clone())
    }

    #[getter]
    fn row_activity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.row_activity.clone())
    }

    /// Derivative of the optimal objective with respect to each row's active bound.
    #[getter]
    fn row_duals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.row_duals.clone())
    }

    /// `c - A^T row_duals`.
    #[getter]
    fn reduced_costs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.reduced_costs.clone())
    }

    #[getter]
    fn iterations(&self) -> u64 {
        self.inner.iterations as u64
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        serde_json::from_str(json_str)
            .map(|inner| Self { inner })
            .map_err(|e| invalid(format!("not an LpResult JSON: {e}")))
    }

    fn __repr__(&self) -> String {
        format!(
            "LpResult(status={:?}, objective={}, iterations={})",
            self.inner.status.as_str(),
            self.inner.objective,
            self.inner.iterations
        )
    }
}

/// Pillar conflicts between viable stope candidates.
///
/// It holds one edge per conflicting pair, the touching pairs in `"fill"` mode, a clique cover
/// of the edges, and the number of connected components.
#[pyclass(
    module = "mineplanning",
    name = "ConflictGraph",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyConflictGraph {
    pub(crate) inner: ConflictGraph,
}

/// Pillar conflicts between the viable candidates of a pool and their clique cover.
#[pymethods]
impl PyConflictGraph {
    #[getter]
    fn pillars(&self) -> PyPillarRules {
        PyPillarRules {
            inner: self.inner.pillars,
        }
    }

    #[getter]
    fn candidate_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.candidate_ids.clone())
    }

    /// Conflicting id pairs, shape `(E, 2)`, smaller id first, sorted.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.edges)
    }

    /// Compatible pairs whose envelopes touch (`"fill"` mode), shape `(T, 2)`.
    #[getter]
    fn touching<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.touching)
    }

    /// Clique cover: every edge lies in a clique, no clique lies inside another.
    #[getter]
    fn cliques<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .cliques
            .iter()
            .map(|k| frozen(py, k.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    #[getter]
    fn n_components(&self) -> usize {
        self.inner.n_components
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        ConflictGraph::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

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

/// The stopes `select_stopes` or `select_stopes_cvar` chose.
///
/// It holds the selected candidates and the opened levels, the MIP reports, the candidates each
/// selection displaced, reserve tables by stope, level and domain, and the pairs a scheduler
/// needs (`shared_faces`, `vertical_arcs`). `to_solids` returns the stope solids.
#[pyclass(
    module = "mineplanning",
    name = "StopeSelectionResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeSelectionResult {
    pub(crate) inner: StopeSelectionResult,
}

/// Selected stopes, the MIP report, exact reserve tables, and scheduling relations.
#[pymethods]
impl PyStopeSelectionResult {
    #[getter]
    fn selected_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.selection.selected_ids.clone())
    }

    /// Levels whose opening cost the selection pays.
    #[getter]
    fn opened_levels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.selection.opened_levels.clone())
    }

    /// Summed report: incumbents and bounds add over the independent components.
    #[getter]
    fn report(&self) -> PyMipReport {
        PyMipReport {
            inner: self.inner.selection.report,
        }
    }

    /// One report per connected component, ordered by smallest member id.
    #[getter]
    fn component_reports<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyMipReport> = self
            .inner
            .selection
            .components
            .iter()
            .map(|c| PyMipReport { inner: c.report })
            .collect();
        PyTuple::new(py, items)
    }

    /// Member ids of each component, matching `component_reports`.
    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .selection
            .components
            .iter()
            .map(|c| frozen(py, c.candidate_ids.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    #[getter]
    fn by_stope<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.by_stope_table())
    }

    #[getter]
    fn by_level<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.by_level_table())
    }

    #[getter]
    fn by_domain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.by_domain_table())
    }

    /// Viable candidates left out, with the winner that displaced them (-1 for a level cost).
    #[getter]
    fn rejections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.rejections_table())
    }

    #[getter]
    fn shared_faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.shared_faces)
    }

    #[getter]
    fn vertical_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.vertical_arcs)
    }

    /// Mean net value over the realisations (CVaR selection), or the objective from candidate
    /// values net of level opening costs (deterministic selection).
    #[getter]
    fn expected_value(&self) -> f64 {
        self.inner.expected_value
    }

    /// Lower-tail CVaR of the net value at `alpha`; None for a deterministic selection.
    #[getter]
    fn cvar(&self) -> Option<f64> {
        self.inner.cvar
    }

    /// Tail fraction of `cvar`; None for a deterministic selection.
    #[getter]
    fn alpha(&self) -> Option<f64> {
        self.inner.alpha
    }

    /// Net value of the selection in each realisation; empty for a deterministic selection.
    #[getter]
    fn scenario_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.scenario_values.clone())
    }

    /// Destination rule of a blasted stope in each realisation: `"always_mill"`,
    /// `"cutoff_waste"` or `"best_destination"`. A deterministic selection mills every stope.
    #[getter]
    fn recourse(&self) -> &'static str {
        self.inner.recourse.as_str()
    }

    /// Diluted tonnes of the selection milled in each realisation; empty for a deterministic
    /// selection. With `scenario_waste_tonnes` it adds up to the tonnes blasted.
    #[getter]
    fn scenario_milled_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.scenario_milled_tonnes.clone())
    }

    /// Diluted tonnes of the selection sent to waste in each realisation.
    #[getter]
    fn scenario_waste_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.scenario_waste_tonnes.clone())
    }

    /// Diluted metal of the stopes milled in each realisation.
    #[getter]
    fn scenario_milled_metal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.scenario_milled_metal.clone())
    }

    #[getter]
    fn precomputed_fractions(&self) -> bool {
        self.inner.precomputed_fractions
    }

    /// `(severity, message)` findings. In `"fill"` mode an odd cycle of touching stopes has
    /// no alternating primary and secondary pattern; an `"error"` finding names the cycle,
    /// and `is_primary` then marks two touching stopes of that cycle alike.
    #[getter]
    fn findings(&self) -> Vec<(&'static str, String)> {
        self.inner
            .validation
            .findings
            .iter()
            .map(|f| (f.severity.as_str(), f.message.clone()))
            .collect()
    }

    /// The `StopeRules` the stopes were generated and valued with.
    #[getter]
    fn rules(&self) -> PyStopeRules {
        PyStopeRules {
            inner: self.inner.rules.clone(),
        }
    }

    #[getter]
    fn selected<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyStopeCandidate> = self
            .inner
            .selected
            .iter()
            .map(|c| PyStopeCandidate { inner: c.clone() })
            .collect();
        PyTuple::new(py, items)
    }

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
        let meshes = self.inner.solids(diluted).map_err(to_py)?;
        let cls = py.import("mineplanning._protocol")?.getattr("Mesh")?;
        let mut out = Vec::with_capacity(meshes.len());
        for (_, m) in meshes {
            let nv = m.coords.len();
            let nf = m.triangles.len();
            let coords = PyArray1::from_vec(py, m.coords.into_iter().flatten().collect())
                .reshape([nv, 3])?;
            let tris = PyArray1::from_vec(py, m.triangles.into_iter().flatten().collect())
                .reshape([nf, 3])?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("crs", self.inner.framework.grid.crs.clone())?;
            kwargs.set_item("length_unit", self.inner.framework.grid.length_unit.clone())?;
            out.push(cls.call((coords, tris), Some(&kwargs))?);
        }
        PyTuple::new(py, out)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        StopeSelectionResult::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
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
        .map(|inner| PyConflictGraph { inner })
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
    let settings = mip.map(|m| m.inner).unwrap_or_default();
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
    let blocks = BlockAttributes {
        density: density.as_slice()?,
        grade: grade.as_slice()?,
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
    };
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
    .map(|inner| PyStopeSelectionResult { inner })
    .map_err(to_py)
}

fn owned_fractions(
    fractions: &Option<BTreeMap<u32, (PyReadonlyArray1<f64>, PyReadonlyArray1<f64>)>>,
) -> PyResult<Option<PrecomputedFractions>> {
    match fractions {
        Some(map) => {
            let mut out = BTreeMap::new();
            for (&id, (c, d)) in map {
                out.insert(id, (c.as_slice()?.to_vec(), d.as_slice()?.to_vec()));
            }
            Ok(Some(out))
        }
        None => Ok(None),
    }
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
    let method = CvarMethod::parse(method).map_err(to_py)?;
    let recourse = Recourse::parse(recourse).map_err(to_py)?;
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let owned = owned_fractions(&fractions)?;
    let real = Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
        test_domains,
    };
    let options = CvarOptions {
        lambda_ev,
        alpha,
        probability_target,
        method,
        recourse,
    };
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
    .map(|inner| PyStopeSelectionResult { inner })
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
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let owned = owned_fractions(&fractions)?;
    let real = Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
        test_domains,
    };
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
    PyTuple::new(
        py,
        points
            .into_iter()
            .map(|inner| PyStopeSelectionResult { inner }),
    )
}

/// Candidate pools of several frameworks merged under one id space, with the design
/// alternative of every candidate and the pillar conflicts within and across the frameworks.
///
/// `merge_stope_pools` builds it. Part `k` holds the candidates of framework `k` under
/// merged ids: the id in the source pool plus `offsets[k]`.
#[pyclass(
    module = "mineplanning",
    name = "StopeDesignPool",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeDesignPool {
    pub(crate) inner: DesignPool,
}

/// Design-tagged candidates of several frameworks and their conflict graph.
#[pymethods]
impl PyStopeDesignPool {
    #[getter]
    fn frameworks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self.inner.parts.iter().map(|p| PyStopeFramework {
            inner: p.framework.clone(),
        });
        PyTuple::new(py, items)
    }

    #[getter]
    fn rules<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self.inner.parts.iter().map(|p| PyStopeRules {
            inner: p.rules.clone(),
        });
        PyTuple::new(py, items)
    }

    /// The pool of each part, its candidates under merged ids.
    #[getter]
    fn pools<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self.inner.parts.iter().map(|p| PyStopeCandidatePool {
            inner: p.pool.clone(),
        });
        PyTuple::new(py, items)
    }

    /// Merged id of candidate 0 of each part.
    #[getter]
    fn offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.parts.iter().map(|p| p.offset).collect())
    }

    /// `{level: design id}` of each part.
    #[getter]
    fn level_designs(&self) -> Vec<BTreeMap<i32, u32>> {
        self.inner
            .parts
            .iter()
            .map(|p| p.level_designs.clone())
            .collect()
    }

    #[getter]
    fn design_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.designs.ids.clone())
    }

    /// Opening cost of each design, in the order of `design_ids`.
    #[getter]
    fn design_costs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.designs.costs.clone())
    }

    /// `{child: parent}`: a child design is selected only with its parent.
    #[getter]
    fn design_parents(&self) -> BTreeMap<u32, u32> {
        self.inner.designs.parents.iter().copied().collect()
    }

    /// Sets of designs of which at most one is selected.
    #[getter]
    fn design_conflicts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .designs
            .conflicts
            .iter()
            .map(|k| frozen(py, k.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    /// `(candidate id, design id)` of every viable candidate on a level with a design,
    /// shape `(T, 2)`.
    #[getter]
    fn candidate_designs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.designs.candidates)
    }

    /// Conflicts over the merged ids: those of each part, and those across parts between
    /// candidates whose designs can both be selected.
    #[getter]
    fn conflicts(&self) -> PyConflictGraph {
        PyConflictGraph {
            inner: self.inner.graph.clone(),
        }
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        DesignPool::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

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

/// The stopes and design alternatives `select_stope_designs` or
/// `select_stope_designs_cvar` chose over a `StopeDesignPool`.
///
/// It holds the joint selection in merged ids with its MIP report, the selected designs, and
/// one `StopeSelectionResult` per part with the reserves of that framework's stopes.
#[pyclass(
    module = "mineplanning",
    name = "StopeDesignSelection",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeDesignSelection {
    pub(crate) inner: DesignSelectionResult,
}

/// Selected stopes and design alternatives, the MIP report, and reserves per framework.
#[pymethods]
impl PyStopeDesignSelection {
    /// Selected candidates in merged ids, ascending.
    #[getter]
    fn selected_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.selection.selected_ids.clone())
    }

    /// Design alternatives whose opening cost the selection pays, ascending.
    #[getter]
    fn selected_designs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.selection.selected_designs.clone())
    }

    /// Joint report: incumbent, proven bound, and gap of the selection over every part. A
    /// deterministic selection sums them over its independent components.
    #[getter]
    fn report(&self) -> PyMipReport {
        PyMipReport {
            inner: self.inner.selection.report,
        }
    }

    /// One report per connected component, ordered by smallest member id.
    #[getter]
    fn component_reports<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyMipReport> = self
            .inner
            .selection
            .components
            .iter()
            .map(|c| PyMipReport { inner: c.report })
            .collect();
        PyTuple::new(py, items)
    }

    /// Member ids of each component, matching `component_reports`.
    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .selection
            .components
            .iter()
            .map(|c| frozen(py, c.candidate_ids.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    /// One `StopeSelectionResult` per part of the pool, in merged ids, with the reserve
    /// tables and solids of that framework's selected stopes. Its `report` repeats the joint
    /// report, and its `expected_value`, `cvar` and `scenario_values` count the part's
    /// stopes alone, before design costs.
    #[getter]
    fn parts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .parts
            .iter()
            .map(|p| PyStopeSelectionResult { inner: p.clone() });
        PyTuple::new(py, items)
    }

    /// One row per design alternative: `design`, `parent` (-1 for none), `opening_cost`,
    /// `selected`, and the `n_stopes` and summed `value` of the selected stopes on it.
    #[getter]
    fn by_design<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.by_design_table())
    }

    /// Selected pairs whose envelopes touch, within and across frameworks (`"fill"` mode),
    /// shape `(F, 2)`.
    #[getter]
    fn shared_faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.shared_faces)
    }

    /// Objective of a deterministic selection (candidate values less the opening costs of
    /// the selected designs), or the mean net value over the realisations.
    #[getter]
    fn expected_value(&self) -> f64 {
        self.inner.expected_value
    }

    /// Lower-tail CVaR of the net value at `alpha`; None for a deterministic selection.
    #[getter]
    fn cvar(&self) -> Option<f64> {
        self.inner.cvar
    }

    /// Tail fraction of `cvar`; None for a deterministic selection.
    #[getter]
    fn alpha(&self) -> Option<f64> {
        self.inner.alpha
    }

    /// Net value of the joint selection in each realisation, design costs subtracted; empty
    /// for a deterministic selection.
    #[getter]
    fn scenario_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.scenario_values.clone())
    }

    /// `(severity, message)` findings on the joint selection: an odd cycle of touching
    /// `"fill"` stopes over the whole pool is an `"error"` finding.
    #[getter]
    fn findings(&self) -> Vec<(&'static str, String)> {
        self.inner
            .validation
            .findings
            .iter()
            .map(|f| (f.severity.as_str(), f.message.clone()))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        DesignSelectionResult::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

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
        .map(|inner| PyStopeDesignPool { inner })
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
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let blocks = BlockAttributes {
        density: density.as_slice()?,
        grade: grade.as_slice()?,
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
    };
    let (pool, ec) = (&design_pool.inner, &econ.inner);
    py.detach(|| select_and_evaluate_designs(pool, ec, &blocks, &settings, cure_lag_days))
        .map(|inner| PyStopeDesignSelection { inner })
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
    let options = CvarOptions {
        lambda_ev,
        alpha,
        probability_target,
        method: CvarMethod::parse(method).map_err(to_py)?,
        recourse: Recourse::parse(recourse).map_err(to_py)?,
    };
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let real = Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
        test_domains,
    };
    let (pool, ec) = (&design_pool.inner, &econ.inner);
    py.detach(|| {
        select_and_evaluate_designs_cvar(pool, ec, &real, &options, &settings, cure_lag_days)
    })
    .map(|inner| PyStopeDesignSelection { inner })
    .map_err(to_py)
}

/// One stope layout per grade realisation and the inclusion probability of each block.
///
/// `solve_realisation_stopes` builds it. `results[s]` is the selection on the candidates
/// generated on realisation `s`, with its MIP report and its reserves on that realisation. The
/// four tables give the tonnes, metal, grade and value of the layouts in every realisation and
/// their spread, for the whole layout and for each level of the framework.
#[pyclass(
    module = "mineplanning",
    name = "RealisationStopes",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyRealisationStopes {
    pub(crate) inner: RealisationStopes,
}

#[pymethods]
impl PyRealisationStopes {
    /// One `StopeSelectionResult` per realisation. Stope ids number the pool of that
    /// realisation, so one id names different shapes in two results.
    #[getter]
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .results
            .iter()
            .map(|r| PyStopeSelectionResult { inner: r.clone() });
        PyTuple::new(py, items)
    }

    /// Fraction of the realisations in which the diluted solids of the selected stopes hold
    /// more than 1e-9 of each block's volume, one value per block.
    #[getter]
    fn inclusion_probability<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.inclusion_probability.clone())
    }

    /// Quantile levels of the summary tables.
    #[getter]
    fn quantiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.quantiles.clone())
    }

    /// One row: for each of `diluted_tonnes`, `diluted_metal`, `diluted_grade` and `value`
    /// of the whole layout, the `_mean`, `_min`, `_max` and one `_p<percent>` per quantile
    /// over the equally likely realisations. A quantile is the smallest total whose
    /// cumulative frequency reaches its level. `diluted_grade_mean` is the mean of the
    /// layouts' grades, not the grade of the mean tonnes.
    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.total_tables().0)
    }

    /// One row per realisation: `realisation`, `n_stopes`, `diluted_tonnes`,
    /// `diluted_metal`, `diluted_grade` and `value`. The value sums the stope values from
    /// exact block fractions, net of the level opening costs.
    #[getter]
    fn by_realisation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.total_tables().1)
    }

    /// As `summary`, one row per level of the framework, keyed by `level`.
    #[getter]
    fn level_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.level_tables().0)
    }

    /// As `by_realisation`, one row per level and realisation, keyed by `level` and
    /// `realisation`. A level without stopes in a realisation counts 0 there, a level's value
    /// is net of its opening cost, and the levels add up to `by_realisation`.
    #[getter]
    fn level_by_realisation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.level_tables().1)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        RealisationStopes::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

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
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let real = Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: match &domain {
            Some(d) => Some(d.as_slice()?),
            None => None,
        },
        test_domains,
    };
    let excl = match &exclusion {
        Some(x) => Some(x.as_slice()?),
        None => None,
    };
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
    .map(|inner| PyRealisationStopes { inner })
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
    let real = Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: None,
        test_domains: false,
    };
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
            .map(|t| core_table_to_py(py, t))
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
    let f =
        exact_block_fractions(&framework.inner, &rules.inner, &candidate.inner).map_err(to_py)?;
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
        .map(|inner| PyLpResult { inner })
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
    let settings = mip.map(|m| m.inner).unwrap_or_default();
    let sol = py
        .detach(|| BranchAndBoundSolver::new(settings).solve(&model))
        .map_err(to_py)?;
    let x = match sol.x {
        Some(x) => Some(frozen(py, x)?),
        None => None,
    };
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
