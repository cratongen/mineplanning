use std::collections::BTreeMap;

use mineplanning_pit::{
    PhaseOrdering, PushbackResult, PushbackRules, WidthMethod, evaluate_phase_reserves,
    select_pushbacks,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::economics::PyEconomicModel;
use crate::pit::PyNestedShellsResult;
use crate::precedence::PyPrecedenceGraph;
use crate::selection::PyMipSettings;
use crate::stope::core_table_to_py;
use crate::{GridArgs, frozen, grid, invalid, to_py};

/// How `select_pushbacks` cuts phases.
///
/// They hold the phase count, the minimum mining and pushback widths in metres, the tonnage window
/// as ratios of the mean phase tonnes, whether each increment component becomes its own phase,
/// and the width method, `"morphology"` or `"mip"` with its `MipSettings`.
#[pyclass(
    module = "mineplanning",
    name = "PushbackRules",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyPushbackRules {
    pub(crate) inner: PushbackRules,
}

/// Phase count, minimum widths, and tonnage window for pushback selection.
#[pymethods]
impl PyPushbackRules {
    /// Parameters
    /// ----------
    /// num_phases
    ///     Number of raw phases `K` cut from the ordering field.
    /// min_mining_width_m
    ///     Minimum mining width `W_m` in metres, required and > 0.
    /// min_pushback_width_m
    ///     Minimum pushback width `W_pb >= W_m` in metres. Every bench increment of
    ///     every phase is a union of discs of this diameter.
    /// tonnage_bounds_ratio
    ///     `(r_L, r_U)` with `0 <= r_L <= 1 <= r_U`: each raw phase holds between
    ///     `r_L * M / K` and `r_U * M / K` tonnes of the envelope mass `M`.
    /// split_components
    ///     Promote each connected component of a phase increment to its own phase.
    /// width_method
    ///     `"morphology"` (opening by the disc) or `"mip"` (per-bench disc-cover
    ///     MIP solved by branch and bound).
    /// mip
    ///     Branch-and-bound settings for `width_method="mip"`; None uses defaults.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     On a non-positive width, `W_pb < W_m`, `K = 0`, or a tonnage window
    ///     outside `0 <= r_L <= 1 <= r_U`.
    #[new]
    #[pyo3(signature = (*, num_phases, min_mining_width_m, min_pushback_width_m, tonnage_bounds_ratio = (0.5, 2.0), split_components = false, width_method = "morphology", mip = None))]
    fn new(
        num_phases: usize,
        min_mining_width_m: f64,
        min_pushback_width_m: f64,
        tonnage_bounds_ratio: (f64, f64),
        split_components: bool,
        width_method: &str,
        mip: Option<PyRef<PyMipSettings>>,
    ) -> PyResult<Self> {
        let method = WidthMethod::parse(width_method).map_err(to_py)?;
        let mip = mip.map(|m| m.inner).unwrap_or_default();
        PushbackRules::new(
            num_phases,
            min_mining_width_m,
            min_pushback_width_m,
            tonnage_bounds_ratio,
            split_components,
            method,
            mip,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn num_phases(&self) -> usize {
        self.inner.num_phases
    }

    #[getter]
    fn min_mining_width_m(&self) -> f64 {
        self.inner.min_mining_width_m
    }

    #[getter]
    fn min_pushback_width_m(&self) -> f64 {
        self.inner.min_pushback_width_m
    }

    #[getter]
    fn tonnage_bounds_ratio(&self) -> (f64, f64) {
        self.inner.tonnage_bounds_ratio
    }

    #[getter]
    fn split_components(&self) -> bool {
        self.inner.split_components
    }

    #[getter]
    fn width_method(&self) -> &'static str {
        self.inner.width_method.as_str()
    }

    #[getter]
    fn mip(&self) -> PyMipSettings {
        PyMipSettings {
            inner: self.inner.mip,
        }
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        PushbackRules::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!(
            "PushbackRules(num_phases={}, min_mining_width_m={}, min_pushback_width_m={}, \
             tonnage_bounds_ratio={:?}, split_components={}, width_method={:?})",
            r.num_phases,
            r.min_mining_width_m,
            r.min_pushback_width_m,
            r.tonnage_bounds_ratio,
            if r.split_components { "True" } else { "False" },
            r.width_method.as_str()
        )
    }
}

/// Phases from `select_pushbacks`.
///
/// `phase_of_block` gives each block its phase, or -1 outside the phases. The result also holds
/// the raw thresholds, the reserve tables by phase, bench and panel, the width loss, and the
/// tonnes of each increment component.
#[pyclass(
    module = "mineplanning",
    name = "PushbackResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyPushbackResult {
    pub(crate) inner: PushbackResult,
}

/// Width-enforced, precedence-closed, nested phases and their reserve tables.
#[pymethods]
impl PyPushbackResult {
    #[getter]
    fn num_phases(&self) -> usize {
        self.inner.num_phases
    }

    #[getter]
    fn phase_of_block<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.phase_of_block.clone())
    }

    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.thresholds.clone())
    }

    #[getter]
    fn clustering(&self) -> &'static str {
        self.inner.clustering.as_str()
    }

    #[getter]
    fn cluster_objective(&self) -> f64 {
        self.inner.cluster_objective
    }

    #[getter]
    fn width_loss_tonnes(&self) -> f64 {
        self.inner.width_loss_tonnes
    }

    #[getter]
    fn width_loss_value(&self) -> f64 {
        self.inner.width_loss_value
    }

    #[getter]
    fn dropped_empty_phases(&self) -> usize {
        self.inner.dropped_empty_phases
    }

    #[getter]
    fn component_tonnes_per_phase<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .component_tonnes_per_phase
            .iter()
            .map(|c| frozen(py, c.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    #[getter]
    fn phase_parent<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.phase_parent.clone())
    }

    #[getter]
    fn by_phase<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.reserves.by_phase.clone())
    }

    #[getter]
    fn by_bench<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.reserves.by_bench.clone())
    }

    #[getter]
    fn by_panel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.reserves.by_panel.clone())
    }

    /// Boolean block mask of `phase`, or of phases `0..=phase` when `cumulative`.
    #[pyo3(signature = (phase, *, cumulative = false))]
    fn phase_mask<'py>(
        &self,
        py: Python<'py>,
        phase: usize,
        cumulative: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        frozen(py, self.inner.phase_mask(phase, cumulative).map_err(to_py)?)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        PushbackResult::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "PushbackResult(num_phases={}, clustering={:?}, width_loss_tonnes={:.1}, dropped_empty_phases={})",
            self.inner.num_phases,
            self.inner.clustering.as_str(),
            self.inner.width_loss_tonnes,
            self.inner.dropped_empty_phases
        )
    }
}

fn owned_grades(
    grades: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BTreeMap<String, Vec<f64>>> {
    let mut owned = BTreeMap::new();
    for (name, values) in grades {
        owned.insert(name.clone(), values.as_slice()?.to_vec());
    }
    Ok(owned)
}

#[pyfunction]
#[pyo3(signature = (grid_args, graph, econ, rules, density, grades, shells = None, extraction_time = None, periods = None, revenue_factor = 1.0))]
fn _select_pushbacks(
    py: Python,
    grid_args: GridArgs,
    graph: PyRef<PyPrecedenceGraph>,
    econ: PyRef<PyEconomicModel>,
    rules: PyRef<PyPushbackRules>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    shells: Option<PyRef<PyNestedShellsResult>>,
    extraction_time: Option<PyReadonlyArray1<f64>>,
    periods: Option<u32>,
    revenue_factor: f64,
) -> PyResult<PyPushbackResult> {
    let grid = grid(grid_args)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let times = match &extraction_time {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let source = match (&shells, times) {
        (Some(s), None) => PhaseOrdering::Shells(&s.inner),
        (None, Some(times)) => PhaseOrdering::ExtractionTime { times, periods },
        _ => return Err(invalid("pass exactly one of shells and extraction_time")),
    };
    let (g, model, r) = (&graph.inner, &econ.inner, &rules.inner);
    let inner = py
        .detach(|| select_pushbacks(&grid, g, model, density, &owned, r, source, revenue_factor))
        .map_err(to_py)?;
    Ok(PyPushbackResult { inner })
}

#[pyfunction]
#[pyo3(signature = (grid_args, econ, density, grades, phase_of_block, revenue_factor = 1.0))]
fn _evaluate_pit_reserves<'py>(
    py: Python<'py>,
    grid_args: GridArgs,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    phase_of_block: PyReadonlyArray1<i32>,
    revenue_factor: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let grid = grid(grid_args)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let phases = phase_of_block.as_slice()?;
    let model = &econ.inner;
    let (_, res) = py
        .detach(|| evaluate_phase_reserves(&grid, model, density, &owned, phases, revenue_factor))
        .map_err(to_py)?;
    PyTuple::new(
        py,
        [
            core_table_to_py(py, res.by_phase)?,
            core_table_to_py(py, res.by_bench)?,
            core_table_to_py(py, res.by_panel)?,
        ],
    )
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyPushbackRules>()?;
    m.add_class::<PyPushbackResult>()?;
    m.add_function(wrap_pyfunction!(_select_pushbacks, m)?)?;
    m.add_function(wrap_pyfunction!(_evaluate_pit_reserves, m)?)?;
    Ok(())
}
