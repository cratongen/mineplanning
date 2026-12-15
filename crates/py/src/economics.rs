use std::collections::BTreeMap;

use mineplanning_core::{
    BlockValuation, Destination, DestinationKind, EconomicModel, ScenarioAttributes,
    evaluate_economics, evaluate_expected_economics, evaluate_subblock_economics,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::{GridArgs, SubArgs, frozen, grid, invalid, subblocks, to_py};

/// A place a block can go: a process destination that earns revenue from one grade, or waste.
///
/// A process destination values a block at `tonnes * grade * grade_scale * recovery * (price -
/// selling_cost)` times the revenue factor, less the mining and processing cost per tonne. Waste
/// charges the mining cost. `depth_cost_per_t_m` adds a mining cost for each metre the block
/// centroid sits below `reference_z`.
///
/// `revenue_per_t_attr` and `cost_per_t_attr` name block attributes in currency per tonne of
/// block, for what a constant cannot express: a recovery that depends on grade, a by-product, a
/// cost by rock type. They add to the constant terms, and the revenue factor scales the revenue
/// one. Waste takes only the cost. `recovery` still sets `recovered_metal`, and a destination
/// that reads either attribute has no cut-off grade.
#[pyclass(
    module = "mineplanning",
    name = "Destination",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyDestination {
    inner: Destination,
}

fn kind_str(kind: DestinationKind) -> &'static str {
    match kind {
        DestinationKind::Process => "process",
        DestinationKind::Waste => "waste",
    }
}

#[pymethods]
impl PyDestination {
    #[new]
    #[pyo3(signature = (
        name,
        *,
        kind = "process",
        grade_attr = None,
        price = 0.0,
        selling_cost = 0.0,
        recovery = 1.0,
        grade_scale = 1.0,
        mining_cost_per_t = 0.0,
        processing_cost_per_t = 0.0,
        depth_cost_per_t_m = 0.0,
        reference_z = None,
        revenue_per_t_attr = None,
        cost_per_t_attr = None,
    ))]
    fn new(
        name: String,
        kind: &str,
        grade_attr: Option<String>,
        price: f64,
        selling_cost: f64,
        recovery: f64,
        grade_scale: f64,
        mining_cost_per_t: f64,
        processing_cost_per_t: f64,
        depth_cost_per_t_m: f64,
        reference_z: Option<f64>,
        revenue_per_t_attr: Option<String>,
        cost_per_t_attr: Option<String>,
    ) -> PyResult<Self> {
        let kind = match kind {
            "process" => DestinationKind::Process,
            "waste" => DestinationKind::Waste,
            other => {
                return Err(invalid(format!(
                    "destination kind {other:?} is not \"process\" or \"waste\""
                )));
            }
        };
        Destination::new(
            name,
            kind,
            grade_attr,
            price,
            selling_cost,
            recovery,
            grade_scale,
            mining_cost_per_t,
            processing_cost_per_t,
            depth_cost_per_t_m,
            reference_z,
        )
        .and_then(|d| d.with_value_attrs(revenue_per_t_attr, cost_per_t_attr))
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn kind(&self) -> &'static str {
        kind_str(self.inner.kind)
    }
    #[getter]
    fn grade_attr(&self) -> Option<&str> {
        self.inner.grade_attr.as_deref()
    }
    #[getter]
    fn price(&self) -> f64 {
        self.inner.price
    }
    #[getter]
    fn selling_cost(&self) -> f64 {
        self.inner.selling_cost
    }
    #[getter]
    fn recovery(&self) -> f64 {
        self.inner.recovery
    }
    #[getter]
    fn grade_scale(&self) -> f64 {
        self.inner.grade_scale
    }
    #[getter]
    fn mining_cost_per_t(&self) -> f64 {
        self.inner.mining_cost_per_t
    }
    #[getter]
    fn processing_cost_per_t(&self) -> f64 {
        self.inner.processing_cost_per_t
    }
    #[getter]
    fn depth_cost_per_t_m(&self) -> f64 {
        self.inner.depth_cost_per_t_m
    }
    #[getter]
    fn reference_z(&self) -> Option<f64> {
        self.inner.reference_z
    }
    #[getter]
    fn revenue_per_t_attr(&self) -> Option<&str> {
        self.inner.revenue_per_t_attr.as_deref()
    }
    #[getter]
    fn cost_per_t_attr(&self) -> Option<&str> {
        self.inner.cost_per_t_attr.as_deref()
    }
    #[getter]
    fn breakeven_cutoff(&self) -> Option<f64> {
        self.inner.breakeven_cutoff()
    }
    #[getter]
    fn marginal_cutoff(&self) -> Option<f64> {
        self.inner.marginal_cutoff()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let d: Destination = serde_json::from_str(json_str)
            .map_err(|e| invalid(format!("not a Destination JSON: {e}")))?;
        Destination::new(
            d.name,
            d.kind,
            d.grade_attr,
            d.price,
            d.selling_cost,
            d.recovery,
            d.grade_scale,
            d.mining_cost_per_t,
            d.processing_cost_per_t,
            d.depth_cost_per_t_m,
            d.reference_z,
        )
        .and_then(|new| new.with_value_attrs(d.revenue_per_t_attr, d.cost_per_t_attr))
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        match &self.inner.grade_attr {
            Some(attr) => format!(
                "Destination({:?}, kind={:?}, grade_attr={attr:?})",
                self.inner.name,
                kind_str(self.inner.kind)
            ),
            None => format!(
                "Destination({:?}, kind={:?})",
                self.inner.name,
                kind_str(self.inner.kind)
            ),
        }
    }
}

/// The destinations a block can go to, valued at one revenue factor.
///
/// Each block takes the destination with the highest value. On a tie the destination listed
/// first keeps the block. `marginal_cutoff` and `breakeven_cutoff` give the cut-off grades of a
/// process destination (Lane, 1988).
#[pyclass(
    module = "mineplanning",
    name = "EconomicModel",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyEconomicModel {
    pub(crate) inner: EconomicModel,
}

#[pymethods]
impl PyEconomicModel {
    #[new]
    fn new(destinations: Vec<PyRef<PyDestination>>) -> PyResult<Self> {
        let list = destinations.iter().map(|d| d.inner.clone()).collect();
        EconomicModel::new(list)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn destinations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyDestination> = self
            .inner
            .destinations()
            .iter()
            .map(|d| PyDestination { inner: d.clone() })
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn revenue_factor(&self) -> f64 {
        self.inner.revenue_factor()
    }

    fn with_revenue_factor(&self, revenue_factor: f64) -> PyResult<Self> {
        self.inner
            .with_revenue_factor(revenue_factor)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[pyo3(signature = (name, *, revenue_factor = None))]
    fn marginal_cutoff(&self, name: &str, revenue_factor: Option<f64>) -> PyResult<Option<f64>> {
        self.inner
            .marginal_cutoff(name, revenue_factor)
            .map_err(to_py)
    }

    #[pyo3(signature = (name, *, revenue_factor = None))]
    fn breakeven_cutoff(&self, name: &str, revenue_factor: Option<f64>) -> PyResult<Option<f64>> {
        self.inner
            .breakeven_cutoff(name, revenue_factor)
            .map_err(to_py)
    }

    /// Same as `mineplanning.evaluate_economics(model, self, ...)`.
    #[pyo3(signature = (model, density = None, grades = None, *, revenue_factor = None, probabilities = None))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        model: &Bound<'py, PyAny>,
        density: Option<&Bound<'py, PyAny>>,
        grades: Option<&Bound<'py, PyAny>>,
        revenue_factor: Option<f64>,
        probabilities: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let kwargs = PyDict::new(py);
        if let Some(d) = density {
            kwargs.set_item("density", d)?;
        }
        kwargs.set_item("grades", grades)?;
        kwargs.set_item("revenue_factor", revenue_factor)?;
        kwargs.set_item("probabilities", probabilities)?;
        py.import("mineplanning._protocol")?
            .getattr("evaluate_economics")?
            .call((model, slf), Some(&kwargs))
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        EconomicModel::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let names: Vec<&str> = self
            .inner
            .destinations()
            .iter()
            .map(|d| d.name.as_str())
            .collect();
        format!(
            "EconomicModel({names:?}, revenue_factor={})",
            self.inner.revenue_factor()
        )
    }
}

/// Per-block routing at one revenue factor. Arrays are read-only, in block order.
#[pyclass(module = "mineplanning", name = "BlockValuation", frozen)]
pub struct PyBlockValuation {
    value: Py<PyArray1<f64>>,
    destination_idx: Py<PyArray1<i32>>,
    tonnes: Py<PyArray1<f64>>,
    ore_tonnes: Py<PyArray1<f64>>,
    contained_metal: Py<PyArray1<f64>>,
    recovered_metal: Py<PyArray1<f64>>,
    names: Vec<String>,
}

impl PyBlockValuation {
    fn new(py: Python, val: BlockValuation, names: Vec<String>) -> PyResult<Self> {
        Ok(Self {
            value: frozen(py, val.value)?.unbind(),
            destination_idx: frozen(py, val.destination_idx)?.unbind(),
            tonnes: frozen(py, val.tonnes)?.unbind(),
            ore_tonnes: frozen(py, val.ore_tonnes)?.unbind(),
            contained_metal: frozen(py, val.contained_metal)?.unbind(),
            recovered_metal: frozen(py, val.recovered_metal)?.unbind(),
            names,
        })
    }
}

#[pymethods]
impl PyBlockValuation {
    #[getter]
    fn value(&self, py: Python) -> Py<PyArray1<f64>> {
        self.value.clone_ref(py)
    }
    #[getter]
    fn destination_idx(&self, py: Python) -> Py<PyArray1<i32>> {
        self.destination_idx.clone_ref(py)
    }
    #[getter]
    fn tonnes(&self, py: Python) -> Py<PyArray1<f64>> {
        self.tonnes.clone_ref(py)
    }
    #[getter]
    fn ore_tonnes(&self, py: Python) -> Py<PyArray1<f64>> {
        self.ore_tonnes.clone_ref(py)
    }
    #[getter]
    fn contained_metal(&self, py: Python) -> Py<PyArray1<f64>> {
        self.contained_metal.clone_ref(py)
    }
    #[getter]
    fn recovered_metal(&self, py: Python) -> Py<PyArray1<f64>> {
        self.recovered_metal.clone_ref(py)
    }
    /// Destination names, indexed by `destination_idx`. Air blocks have index -1.
    #[getter]
    fn destination_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.names)
    }

    fn __len__(&self, py: Python) -> usize {
        self.value.bind(py).len().unwrap_or(0)
    }

    /// A protocol `table` with one row per block.
    fn to_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let columns = PyDict::new(py);
        columns.set_item("value", &self.value)?;
        columns.set_item("destination_idx", &self.destination_idx)?;
        columns.set_item("tonnes", &self.tonnes)?;
        columns.set_item("ore_tonnes", &self.ore_tonnes)?;
        columns.set_item("contained_metal", &self.contained_metal)?;
        columns.set_item("recovered_metal", &self.recovered_metal)?;
        let units = PyDict::new(py);
        for name in ["tonnes", "ore_tonnes", "contained_metal", "recovered_metal"] {
            units.set_item(name, "t")?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("units", units)?;
        py.import("mineplanning._protocol")?
            .getattr("Table")?
            .call((columns,), Some(&kwargs))
    }

    fn __repr__(&self, py: Python) -> String {
        format!(
            "BlockValuation({} blocks, destinations={:?})",
            self.__len__(py),
            self.names
        )
    }
}

/// Owned grade arrays of a binding call.
pub(crate) fn owned_grades(
    grades: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BTreeMap<String, Vec<f64>>> {
    let mut owned = BTreeMap::new();
    for (name, values) in grades {
        owned.insert(name.clone(), values.as_slice()?.to_vec());
    }
    Ok(owned)
}

/// Called by `mineplanning._protocol.evaluate_economics` after it reads the model.
/// `n_scenarios` set means block-major realisation arrays and an expected-value valuation.
#[pyfunction]
#[pyo3(signature = (grid_args, econ, density, grades, revenue_factor = None, n_scenarios = None, probabilities = None))]
fn _evaluate_economics(
    py: Python,
    grid_args: GridArgs,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    revenue_factor: Option<f64>,
    n_scenarios: Option<usize>,
    probabilities: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyBlockValuation> {
    let grid = grid(grid_args)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let probs = match &probabilities {
        Some(p) => Some(p.as_slice()?),
        None => None,
    };
    let model = econ.inner.clone();
    let val = py
        .detach(|| match n_scenarios {
            None => evaluate_economics(&grid, &model, density, &owned, revenue_factor),
            Some(n_scenarios) => evaluate_expected_economics(
                &grid,
                &model,
                &ScenarioAttributes {
                    density,
                    grades: &owned,
                    n_scenarios,
                    probabilities: probs,
                },
                revenue_factor,
            ),
        })
        .map_err(to_py)?;
    let names = model
        .destinations()
        .iter()
        .map(|d| d.name.clone())
        .collect();
    PyBlockValuation::new(py, val, names)
}

#[pyfunction]
#[pyo3(signature = (grid_args, econ, sub_args, density, grades, revenue_factor=None))]
fn _evaluate_subblock_economics(
    py: Python,
    grid_args: GridArgs,
    econ: PyRef<PyEconomicModel>,
    sub_args: SubArgs,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    revenue_factor: Option<f64>,
) -> PyResult<PyBlockValuation> {
    let grid = grid(grid_args)?;
    let subs = subblocks(&grid, sub_args)?;
    let density = density.as_slice()?;
    let owned = owned_grades(&grades)?;
    let model = econ.inner.clone();
    let val = py
        .detach(|| {
            evaluate_subblock_economics(&grid, &subs, &model, density, &owned, revenue_factor)
        })
        .map_err(to_py)?;
    let names = model
        .destinations()
        .iter()
        .map(|d| d.name.clone())
        .collect();
    PyBlockValuation::new(py, val, names)
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyDestination>()?;
    m.add_class::<PyEconomicModel>()?;
    m.add_class::<PyBlockValuation>()?;
    m.add_function(wrap_pyfunction!(_evaluate_economics, m)?)?;
    m.add_function(wrap_pyfunction!(_evaluate_subblock_economics, m)?)?;
    Ok(())
}
