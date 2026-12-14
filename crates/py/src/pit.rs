use std::collections::BTreeMap;

use mineplanning_core::{ColumnValues, ScenarioAttributes, Table};
use mineplanning_pit::{
    NestedShellsResult, PitResult, solve_nested_shells, solve_nested_shells_expected,
    solve_ultimate_pit, solve_ultimate_pit_expected,
};
use mineplanning_solver::{SelectionRule, SolveRecord, solve_max_closure};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::economics::{PyEconomicModel, owned_grades};
use crate::precedence::PyPrecedenceGraph;
use crate::{GridArgs, frozen, grid, invalid, to_py};

pub(crate) fn table_to_py<'py>(py: Python<'py>, table: Table) -> PyResult<Bound<'py, PyAny>> {
    let columns = PyDict::new(py);
    let units = PyDict::new(py);
    for col in table.columns {
        match col.values {
            ColumnValues::F64(v) => columns.set_item(&col.name, frozen(py, v)?)?,
            ColumnValues::F32(v) => columns.set_item(&col.name, frozen(py, v)?)?,
            ColumnValues::I64(v) => columns.set_item(&col.name, frozen(py, v)?)?,
            ColumnValues::I32(v) => columns.set_item(&col.name, frozen(py, v)?)?,
            ColumnValues::Bool(v) => columns.set_item(&col.name, frozen(py, v)?)?,
        }
        if let Some(u) = col.unit {
            units.set_item(&col.name, u)?;
        }
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("units", units)?;
    py.import("mineplanning._protocol")?
        .getattr("Table")?
        .call((columns,), Some(&kwargs))
}

/// What one pseudoflow solve reports.
///
/// `variant_used` names the active-root rule that finished (under `"race"`, the faster one),
/// with the solve time, the number of tree mergers, and whether the solve started warm.
#[pyclass(
    module = "mineplanning",
    name = "SolveRecord",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySolveRecord {
    pub(crate) inner: SolveRecord,
}

#[pymethods]
impl PySolveRecord {
    #[getter]
    fn variant_used(&self) -> &'static str {
        self.inner.variant_used.as_str()
    }

    #[getter]
    fn solve_time_s(&self) -> f64 {
        self.inner.solve_time_s
    }

    #[getter]
    fn warm_started(&self) -> bool {
        self.inner.warm_started
    }

    #[getter]
    fn mergers(&self) -> u64 {
        self.inner.mergers
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let inner: SolveRecord = serde_json::from_str(json_str)
            .map_err(|e| invalid(format!("not a SolveRecord JSON: {e}")))?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "SolveRecord(variant_used={:?}, mergers={}, warm_started={}, solve_time_s={:.6})",
            self.inner.variant_used.as_str(),
            self.inner.mergers,
            self.inner.warm_started,
            self.inner.solve_time_s
        )
    }
}

/// One maximum-closure pit at one revenue factor.
///
/// It holds the block `mask`, the total, ore and waste tonnes, the strip ratio, the value, the
/// destination of each block, and the solver record.
#[pyclass(
    module = "mineplanning",
    name = "PitResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyPitResult {
    pub(crate) inner: PitResult,
}

#[pymethods]
impl PyPitResult {
    #[getter]
    fn revenue_factor(&self) -> f64 {
        self.inner.revenue_factor
    }

    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        frozen(py, self.inner.mask.clone())
    }

    #[getter]
    fn total_tonnes(&self) -> f64 {
        self.inner.total_tonnes
    }

    #[getter]
    fn ore_tonnes(&self) -> f64 {
        self.inner.ore_tonnes
    }

    #[getter]
    fn waste_tonnes(&self) -> f64 {
        self.inner.waste_tonnes
    }

    #[getter]
    fn strip_ratio(&self) -> f64 {
        self.inner.strip_ratio
    }

    #[getter]
    fn total_value(&self) -> f64 {
        self.inner.total_value
    }

    #[getter]
    fn destination_idx<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.destination_idx.clone())
    }

    #[getter]
    fn record(&self) -> PySolveRecord {
        PySolveRecord {
            inner: self.inner.record.clone(),
        }
    }

    fn to_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_to_py(py, self.inner.to_table())
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        PitResult::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let mined = self.inner.mask.iter().filter(|&&b| b).count();
        format!(
            "PitResult(revenue_factor={}, mined_blocks={mined}, total_tonnes={:.1}, total_value={:.1})",
            self.inner.revenue_factor, self.inner.total_tonnes, self.inner.total_value
        )
    }
}

/// Nested pits over a run of revenue factors.
///
/// `shells[k]` is the `PitResult` at `revenue_factors[k]`. `shell_of_block` gives each block the
/// index of the smallest shell that mines it, or -1.
#[pyclass(
    module = "mineplanning",
    name = "NestedShellsResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyNestedShellsResult {
    pub(crate) inner: NestedShellsResult,
}

#[pymethods]
impl PyNestedShellsResult {
    #[getter]
    fn revenue_factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.revenue_factors.clone())
    }

    #[getter]
    fn shells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyPitResult> = self
            .inner
            .shells
            .iter()
            .map(|s| PyPitResult { inner: s.clone() })
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn shell_of_block<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.shell_of_block.clone())
    }

    fn to_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_to_py(py, self.inner.to_table())
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        NestedShellsResult::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "NestedShellsResult({} shells, revenue_factors={:?}..{:?})",
            self.inner.shells.len(),
            self.inner.revenue_factors.first(),
            self.inner.revenue_factors.last()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (graph, weights, *, rule = "race"))]
fn _pseudoflow_max_closure<'py>(
    py: Python<'py>,
    graph: PyRef<'py, PyPrecedenceGraph>,
    weights: PyReadonlyArray1<'py, f64>,
    rule: &str,
) -> PyResult<(Bound<'py, PyArray1<bool>>, f64, PySolveRecord)> {
    let sel = SelectionRule::parse(rule).map_err(to_py)?;
    let w = weights.as_slice()?;
    let g = &graph.inner;
    let (mask, total, record) = py.detach(|| solve_max_closure(g, w, sel)).map_err(to_py)?;
    Ok((frozen(py, mask)?, total, PySolveRecord { inner: record }))
}

#[pyfunction]
#[pyo3(signature = (grid_args, graph, econ, density, grades, revenue_factor = 1.0, rule = "race", n_scenarios = None, probabilities = None))]
fn _solve_ultimate_pit(
    py: Python,
    grid_args: GridArgs,
    graph: PyRef<PyPrecedenceGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    revenue_factor: f64,
    rule: &str,
    n_scenarios: Option<usize>,
    probabilities: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyPitResult> {
    let grid = grid(grid_args)?;
    let sel = SelectionRule::parse(rule).map_err(to_py)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let probs = match &probabilities {
        Some(p) => Some(p.as_slice()?),
        None => None,
    };
    let g = &graph.inner;
    let model = &econ.inner;
    let inner = py
        .detach(|| match n_scenarios {
            None => solve_ultimate_pit(&grid, g, model, density, &owned, revenue_factor, sel),
            Some(n_scenarios) => {
                let attrs = ScenarioAttributes {
                    density,
                    grades: &owned,
                    n_scenarios,
                    probabilities: probs,
                };
                solve_ultimate_pit_expected(&grid, g, model, &attrs, revenue_factor, sel)
            }
        })
        .map_err(to_py)?;
    Ok(PyPitResult { inner })
}

#[pyfunction]
#[pyo3(signature = (grid_args, graph, econ, density, grades, revenue_factors = None, warm_start = true, rule = "race", n_scenarios = None, probabilities = None))]
fn _solve_nested_shells(
    py: Python,
    grid_args: GridArgs,
    graph: PyRef<PyPrecedenceGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    revenue_factors: Option<PyReadonlyArray1<f64>>,
    warm_start: bool,
    rule: &str,
    n_scenarios: Option<usize>,
    probabilities: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyNestedShellsResult> {
    let grid = grid(grid_args)?;
    let sel = SelectionRule::parse(rule).map_err(to_py)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let probs = match &probabilities {
        Some(p) => Some(p.as_slice()?),
        None => None,
    };
    let rfs_slice = match &revenue_factors {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    let g = &graph.inner;
    let model = &econ.inner;
    let inner = py
        .detach(|| match n_scenarios {
            None => {
                solve_nested_shells(&grid, g, model, density, &owned, rfs_slice, warm_start, sel)
            }
            Some(n_scenarios) => {
                let attrs = ScenarioAttributes {
                    density,
                    grades: &owned,
                    n_scenarios,
                    probabilities: probs,
                };
                solve_nested_shells_expected(&grid, g, model, &attrs, rfs_slice, warm_start, sel)
            }
        })
        .map_err(to_py)?;
    Ok(PyNestedShellsResult { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PySolveRecord>()?;
    m.add_class::<PyPitResult>()?;
    m.add_class::<PyNestedShellsResult>()?;
    m.add_function(wrap_pyfunction!(_pseudoflow_max_closure, m)?)?;
    m.add_function(wrap_pyfunction!(_solve_ultimate_pit, m)?)?;
    m.add_function(wrap_pyfunction!(_solve_nested_shells, m)?)?;
    Ok(())
}
