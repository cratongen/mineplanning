use std::collections::BTreeMap;

use mineplanning_core::{ColumnValues, Table as CoreTable};
use mineplanning_stope::{
    GridSpec, ObjectiveMode, StopeCandidate, StopeCandidatePool, StopeFramework, StopeRules,
    generate_stope_candidates,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::economics::PyEconomicModel;
use crate::{GridArgs, frozen, grid, invalid, to_py};

fn extract_grid_spec(py: Python, model: &Bound<PyAny>) -> PyResult<GridSpec> {
    // A sub-blocked model gives its parent grid; candidates still read regular blocks.
    let kwargs = PyDict::new(py);
    kwargs.set_item("subblocked", true)?;
    let m = py
        .import("mineplanning._protocol")?
        .getattr("read_model")?
        .call((model,), Some(&kwargs))?;
    let length_unit: Option<String> = m.getattr("length_unit")?.extract()?;
    if let Some(ref u) = length_unit
        && u != "m"
    {
        return Err(invalid(format!(
            "StopeFramework needs lengths in metres; the model's length_unit is {u:?}"
        )));
    }
    let grid_args: GridArgs = m.getattr("grid")?.extract()?;
    let index_vec = match &grid_args.4 {
        Some(arr) => Some(arr.as_slice()?.to_vec()),
        None => None,
    };
    let bgrid = grid(grid_args)?;
    Ok(GridSpec::from_block_grid(&bgrid, index_vec))
}

fn extract_coords_3d(py: Python, obj: &Bound<PyAny>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    let np = py.import("numpy")?;
    let array = np.call_method1("asarray", (obj,))?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" && kind != "f" {
        return Err(invalid(format!(
            "{name} must be numeric; got dtype kind {kind:?}"
        )));
    }
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape.len() < 2 || *shape.last().unwrap_or(&0) != 3 {
        return Err(invalid(format!(
            "{name} must have shape (..., 3); got {shape:?}"
        )));
    }
    let n_pts: usize = shape[..shape.len() - 1].iter().product();
    let flat_arr = np.call_method1("ascontiguousarray", (array, "float64"))?;
    let flat_arr = flat_arr.call_method1("reshape", ((n_pts, 3),))?;
    let arr2 = flat_arr
        .cast_into::<PyArray2<f64>>()
        .map_err(|_| invalid(format!("{name} could not be converted to (N, 3) float64")))?;
    let view = arr2.readonly();
    let slice = view.as_slice()?;
    let mut out = Vec::with_capacity(n_pts);
    for chunk in slice.chunks_exact(3) {
        out.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(out)
}

pub(crate) fn core_table_to_py<'py>(
    py: Python<'py>,
    table: CoreTable,
) -> PyResult<Bound<'py, PyAny>> {
    let columns = PyDict::new(py);
    let units = PyDict::new(py);
    for col in table.columns {
        if let Some(ref u) = col.unit {
            units.set_item(&col.name, u)?;
        }
        match col.values {
            ColumnValues::F64(v) => {
                columns.set_item(&col.name, frozen(py, v)?)?;
            }
            ColumnValues::F32(v) => {
                columns.set_item(&col.name, frozen(py, v)?)?;
            }
            ColumnValues::I64(v) => {
                columns.set_item(&col.name, frozen(py, v)?)?;
            }
            ColumnValues::I32(v) => {
                columns.set_item(&col.name, frozen(py, v)?)?;
            }
            ColumnValues::Bool(v) => {
                columns.set_item(&col.name, frozen(py, v)?)?;
            }
        }
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("units", units)?;
    py.import("mineplanning._protocol")?
        .getattr("Table")?
        .call((columns,), Some(&kwargs))
}

/// A `(u, v, w)` lattice over an underground domain.
///
/// `u` runs along strike in steps of `section_spacing_m`, `v` indexes levels of height
/// `level_interval_m`, and `w` crosses the vein from footwall to hangingwall in cells of `cell_m`.
/// Build one with `StopeFramework.planar` or `StopeFramework.model_derived`.
#[pyclass(
    module = "mineplanning",
    name = "StopeFramework",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeFramework {
    pub(crate) inner: StopeFramework,
}

/// A `(u, v, w)` lattice for stope design: `u` sections along strike, `v` levels, `w` cells
/// from footwall to hangingwall.
#[pymethods]
impl PyStopeFramework {
    /// Lattice on a planar vein of constant strike and dip.
    ///
    /// Parameters
    /// ----------
    /// model
    ///     The block model the candidates read, a `__minetypes__` `block_model` or `grid`
    ///     in metres, rotated about the vertical axis at most. Only its geometry is read, so
    ///     a sub-blocked model gives its parent grid.
    /// origin
    ///     World point of the footwall corner of the bottom level at `u = 0`.
    /// strike_deg
    ///     Strike azimuth in degrees clockwise from north (+y). `u` runs along strike and `w`
    ///     along the dip direction, strike + 90 degrees by the right-hand rule.
    /// dip_deg
    ///     Dip in degrees, strictly between 0 and 180. Planes of constant `w` lie parallel to
    ///     the vein, so a horizontal wall span `h - f` has true width `(h - f) sin(dip)`.
    /// section_spacing_m, level_interval_m, cell_m
    ///     Lattice steps along `u`, `v` (vertical) and `w` (horizontal), in metres.
    /// u_count, v_count, w_count
    ///     Number of sections, levels and cells.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     On a dip outside (0, 180), non-positive steps or counts, a model rotated off the
    ///     vertical axis, or lengths not in metres.
    #[staticmethod]
    #[pyo3(signature = (
        model,
        *,
        origin,
        strike_deg,
        dip_deg,
        section_spacing_m,
        level_interval_m,
        cell_m,
        u_count,
        v_count,
        w_count,
    ))]
    fn planar(
        py: Python,
        model: &Bound<PyAny>,
        origin: [f64; 3],
        strike_deg: f64,
        dip_deg: f64,
        section_spacing_m: f64,
        level_interval_m: f64,
        cell_m: f64,
        u_count: i64,
        v_count: i64,
        w_count: i64,
    ) -> PyResult<Self> {
        if u_count < 1 || v_count < 1 || w_count < 1 {
            return Err(invalid("u_count, v_count, and w_count must be >= 1"));
        }
        let spec = extract_grid_spec(py, model)?;
        StopeFramework::planar(
            spec,
            origin,
            strike_deg,
            dip_deg,
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count as u32,
            v_count as u32,
            w_count as u32,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    /// Lattice unfolded along a vein mid-surface sampled once per section and level.
    ///
    /// Parameters
    /// ----------
    /// model
    ///     The block model the candidates read, as in :meth:`planar`.
    /// mid_surface_coords
    ///     `(u_count * v_count, 3)` mid-surface points, one per section and level in `(u, v)`
    ///     order with `v` fastest. Each point sits at the centre of its section's lattice.
    /// mid_surface_normals
    ///     `(u_count * v_count, 3)` normals pointing from footwall to hangingwall, in the same
    ///     order. They need not be unit length. A section with a vertical normal (a flat vein)
    ///     yields candidates rejected with `"dip_out_of_range"`.
    /// section_spacing_m, level_interval_m, cell_m
    ///     Lattice steps along `u`, `v` and `w` in metres. `w` follows the normal, so a wall
    ///     span `h - f` is the true width.
    /// u_count, v_count, w_count
    ///     Number of sections, levels and cells.
    /// fault_block_id
    ///     Stored with the framework; candidate generation does not read it yet.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     On coordinate or normal arrays of the wrong length, non-finite values, zero-length
    ///     normals, or the model checks of :meth:`planar`.
    #[staticmethod]
    #[pyo3(signature = (
        model,
        *,
        mid_surface_coords,
        mid_surface_normals,
        section_spacing_m,
        level_interval_m,
        cell_m,
        u_count,
        v_count,
        w_count,
        fault_block_id = 0,
    ))]
    fn model_derived(
        py: Python,
        model: &Bound<PyAny>,
        mid_surface_coords: &Bound<PyAny>,
        mid_surface_normals: &Bound<PyAny>,
        section_spacing_m: f64,
        level_interval_m: f64,
        cell_m: f64,
        u_count: i64,
        v_count: i64,
        w_count: i64,
        fault_block_id: i32,
    ) -> PyResult<Self> {
        if u_count < 1 || v_count < 1 || w_count < 1 {
            return Err(invalid("u_count, v_count, and w_count must be >= 1"));
        }
        let spec = extract_grid_spec(py, model)?;
        let coords = extract_coords_3d(py, mid_surface_coords, "mid_surface_coords")?;
        let normals = extract_coords_3d(py, mid_surface_normals, "mid_surface_normals")?;
        StopeFramework::model_derived(
            spec,
            coords,
            normals,
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count as u32,
            v_count as u32,
            w_count as u32,
            fault_block_id,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind_str()
    }

    #[getter]
    fn section_spacing_m(&self) -> f64 {
        self.inner.section_spacing_m
    }

    #[getter]
    fn level_interval_m(&self) -> f64 {
        self.inner.level_interval_m
    }

    #[getter]
    fn cell_m(&self) -> f64 {
        self.inner.cell_m
    }

    #[getter]
    fn dims(&self) -> (u32, u32, u32) {
        self.inner.dims()
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        StopeFramework::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let (u, v, w) = self.inner.dims();
        format!(
            "StopeFramework(kind={:?}, dims=({}, {}, {}), section_spacing_m={}, level_interval_m={}, cell_m={})",
            self.inner.kind_str(),
            u,
            v,
            w,
            self.inner.section_spacing_m,
            self.inner.level_interval_m,
            self.inner.cell_m
        )
    }
}

/// Shape and value rules for stope candidates.
///
/// They hold the strike length and true width ranges in metres, the dilution skins
/// `(footwall, hangingwall, roof, floor)` in metres, the cut-off grade on `grade_attr`, the wall
/// step limit between sections, and the objective of the section programme.
///
/// `stope_development_cost` (default 0) is the fixed cost of developing one stope, such as its
/// access and slot raise, in the currency of the economic model. Every candidate pays it once:
/// `generate_stope_candidates` deducts it from `StopeCandidate.value` before the
/// `"non_positive_value"` test, `select_stopes` deducts it from the `by_stope` values, and
/// `select_stopes_cvar` and `stope_cvar_frontier` deduct it in every realisation. It must be
/// finite and at least 0, or the constructor raises `InvalidInput`. Generate the pool and
/// select with the same rules.
#[pyclass(
    module = "mineplanning",
    name = "StopeRules",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeRules {
    pub(crate) inner: StopeRules,
}

#[pymethods]
impl PyStopeRules {
    #[new]
    #[pyo3(signature = (
        *,
        length_m,
        true_width_m,
        skins_m,
        cutoff_grade,
        grade_attr,
        wall_step_cells = 1,
        objective = "total_subject_to_cutoff",
        max_waste_fraction = None,
        allowed_domains = None,
        max_dip_change_deg = None,
        max_strike_change_deg = None,
        max_exclusion_fraction = None,
        stope_development_cost = 0.0,
    ))]
    fn new(
        length_m: (f64, f64),
        true_width_m: (f64, f64),
        skins_m: (f64, f64, f64, f64),
        cutoff_grade: f64,
        grade_attr: String,
        wall_step_cells: i64,
        objective: &str,
        max_waste_fraction: Option<f64>,
        allowed_domains: Option<Vec<i32>>,
        max_dip_change_deg: Option<f64>,
        max_strike_change_deg: Option<f64>,
        max_exclusion_fraction: Option<f64>,
        stope_development_cost: f64,
    ) -> PyResult<Self> {
        if wall_step_cells < 0 || wall_step_cells > i64::from(u32::MAX) {
            return Err(invalid(format!(
                "wall_step_cells must be >= 0; got {wall_step_cells}"
            )));
        }
        let obj = ObjectiveMode::parse(objective).map_err(to_py)?;
        StopeRules::new(
            length_m,
            true_width_m,
            skins_m,
            cutoff_grade,
            grade_attr,
            wall_step_cells as u32,
            obj,
            max_waste_fraction,
            allowed_domains,
            max_dip_change_deg,
            max_strike_change_deg,
            max_exclusion_fraction,
        )
        .and_then(|r| r.with_stope_development_cost(stope_development_cost))
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn length_m(&self) -> (f64, f64) {
        self.inner.length_m
    }

    #[getter]
    fn true_width_m(&self) -> (f64, f64) {
        self.inner.true_width_m
    }

    #[getter]
    fn skins_m(&self) -> (f64, f64, f64, f64) {
        self.inner.skins_m
    }

    #[getter]
    fn cutoff_grade(&self) -> f64 {
        self.inner.cutoff_grade
    }

    #[getter]
    fn grade_attr(&self) -> &str {
        &self.inner.grade_attr
    }

    #[getter]
    fn wall_step_cells(&self) -> u32 {
        self.inner.wall_step_cells
    }

    #[getter]
    fn objective(&self) -> &'static str {
        self.inner.objective.as_str()
    }

    #[getter]
    fn max_waste_fraction(&self) -> Option<f64> {
        self.inner.max_waste_fraction
    }

    /// Largest framework dip change between adjacent sections of a stope, in degrees.
    #[getter]
    fn max_dip_change_deg(&self) -> Option<f64> {
        self.inner.max_dip_change_deg
    }

    /// Largest framework strike change between adjacent sections of a stope, in degrees.
    #[getter]
    fn max_strike_change_deg(&self) -> Option<f64> {
        self.inner.max_strike_change_deg
    }

    /// Largest fraction of the diluted volume that may lie in excluded blocks.
    #[getter]
    fn max_exclusion_fraction(&self) -> Option<f64> {
        self.inner.max_exclusion_fraction
    }

    /// Fixed development cost of one stope, deducted once from each candidate's value.
    #[getter]
    fn stope_development_cost(&self) -> f64 {
        self.inner.stope_development_cost
    }

    #[getter]
    fn allowed_domains<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.allowed_domains {
            Some(domains) => Ok(Some(PyTuple::new(py, domains)?)),
            None => Ok(None),
        }
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        StopeRules::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "StopeRules(length_m={:?}, true_width_m={:?}, cutoff_grade={}, grade_attr={:?}, objective={:?})",
            self.inner.length_m,
            self.inner.true_width_m,
            self.inner.cutoff_grade,
            self.inner.grade_attr,
            self.inner.objective.as_str()
        )
    }
}

/// One stope shape on a level and a strike window.
///
/// It carries its designed, skin and diluted tonnes and metal, its diluted grade and value, the
/// true width on each section, and every rule it fails in `reject_reasons`.
#[pyclass(
    module = "mineplanning",
    name = "StopeCandidate",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeCandidate {
    pub(crate) inner: StopeCandidate,
}

#[pymethods]
impl PyStopeCandidate {
    #[getter]
    fn id(&self) -> u32 {
        self.inner.id
    }

    #[getter]
    fn level(&self) -> i32 {
        self.inner.level
    }

    #[getter]
    fn u_start_idx(&self) -> u32 {
        self.inner.u_start_idx
    }

    #[getter]
    fn u_end_idx(&self) -> u32 {
        self.inner.u_end_idx
    }

    #[getter]
    fn walls<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_u = self.inner.walls.len();
        let mut flat = Vec::with_capacity(n_u * 2);
        for &(f, h) in &self.inner.walls {
            flat.push(f);
            flat.push(h);
        }
        let array = PyArray1::from_vec(py, flat).reshape([n_u, 2])?;
        array.getattr("flags")?.setattr("writeable", false)?;
        Ok(array)
    }

    #[getter]
    fn true_widths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.true_widths.clone())
    }

    #[getter]
    fn designed_tonnes(&self) -> f64 {
        self.inner.designed_tonnes
    }

    #[getter]
    fn skin_tonnes(&self) -> f64 {
        self.inner.skin_tonnes
    }

    #[getter]
    fn diluted_tonnes(&self) -> f64 {
        self.inner.diluted_tonnes
    }

    #[getter]
    fn designed_metal(&self) -> f64 {
        self.inner.designed_metal
    }

    #[getter]
    fn skin_metal(&self) -> f64 {
        self.inner.skin_metal
    }

    #[getter]
    fn diluted_metal(&self) -> f64 {
        self.inner.diluted_metal
    }

    #[getter]
    fn diluted_grade(&self) -> f64 {
        self.inner.diluted_grade
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    #[getter]
    fn lattice_bound_loss(&self) -> f64 {
        self.inner.lattice_bound_loss
    }

    #[getter]
    fn reject_reasons<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let codes: Vec<&str> = self.inner.reject_reasons.iter().map(|r| r.code()).collect();
        PyTuple::new(py, codes)
    }

    #[getter]
    fn is_viable(&self) -> bool {
        self.inner.is_viable()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let inner: StopeCandidate = serde_json::from_str(json_str)
            .map_err(|e| invalid(format!("not a StopeCandidate JSON: {e}")))?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "StopeCandidate(id={}, level={}, u={}..{}, value={:.2}, viable={})",
            self.inner.id,
            self.inner.level,
            self.inner.u_start_idx,
            self.inner.u_end_idx,
            self.inner.value,
            self.inner.is_viable()
        )
    }
}

/// The stope candidates `generate_stope_candidates` found, viable and rejected.
///
/// `to_table` lists them and `rejection_summary` counts the rejection reasons.
#[pyclass(
    module = "mineplanning",
    name = "StopeCandidatePool",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStopeCandidatePool {
    pub(crate) inner: StopeCandidatePool,
}

#[pymethods]
impl PyStopeCandidatePool {
    #[getter]
    fn candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyStopeCandidate> = self
            .inner
            .candidates
            .iter()
            .map(|c| PyStopeCandidate { inner: c.clone() })
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn viable_candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyStopeCandidate> = self
            .inner
            .candidates
            .iter()
            .filter(|c| c.is_viable())
            .map(|c| PyStopeCandidate { inner: c.clone() })
            .collect();
        PyTuple::new(py, items)
    }

    #[pyo3(signature = (*, include_rejected = false))]
    fn to_table<'py>(
        &self,
        py: Python<'py>,
        include_rejected: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let table = self.inner.to_table(include_rejected);
        core_table_to_py(py, table)
    }

    fn rejection_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let counts = self.inner.rejection_counts();
        let reasons: Vec<&str> = counts.iter().map(|&(r, _)| r).collect();
        let totals: Vec<i64> = counts.iter().map(|&(_, c)| c).collect();
        let np = py.import("numpy")?;
        let reason_arr = if reasons.is_empty() {
            np.call_method1("array", (reasons, "<U1"))?
        } else {
            np.call_method1("array", (reasons,))?
        };
        let count_arr = frozen(py, totals)?;
        let columns = PyDict::new(py);
        columns.set_item("reason", reason_arr)?;
        columns.set_item("count", count_arr)?;
        py.import("mineplanning._protocol")?
            .getattr("Table")?
            .call1((columns,))
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        StopeCandidatePool::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __len__(&self) -> usize {
        self.inner.candidates.len()
    }

    fn __repr__(&self) -> String {
        let viable = self.inner.viable_candidates().len();
        format!(
            "StopeCandidatePool({} candidates, {} viable)",
            self.inner.candidates.len(),
            viable
        )
    }
}

#[pyfunction]
#[pyo3(signature = (framework, rules, econ, density, grades, domain = None, exclusion = None))]
fn _generate_stope_candidates(
    py: Python,
    framework: PyRef<PyStopeFramework>,
    rules: PyRef<PyStopeRules>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    domain: Option<PyReadonlyArray1<i32>>,
    exclusion: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyStopeCandidatePool> {
    let fw = framework.inner.clone();
    let rl = rules.inner.clone();
    let ec = econ.inner.clone();
    let rho = density.as_slice()?;
    let mut owned_grades = BTreeMap::new();
    for (name, arr) in &grades {
        owned_grades.insert(name.clone(), arr.as_slice()?.to_vec());
    }
    let dom_slice = match &domain {
        Some(d) => Some(d.as_slice()?),
        None => None,
    };
    let excl = match &exclusion {
        Some(x) => Some(x.as_slice()?),
        None => None,
    };
    let inner = py
        .detach(|| generate_stope_candidates(&fw, &rl, &ec, rho, &owned_grades, dom_slice, excl))
        .map_err(to_py)?;
    Ok(PyStopeCandidatePool { inner })
}

/// Deduplicated union of candidate pools generated on one framework and rules.
///
/// Generate one pool on the E-type grade of a set of realisations and one on each declared
/// quantile field (for example P10 and P90), then pass the union to `build_pillar_conflicts`
/// and `select_stopes_cvar`, which values every shape in every realisation. Two candidates
/// are the same shape when their level, strike window and walls match. The first viable copy
/// of a shape is kept (the first copy when none is viable), at the position where the shape
/// first appears, and ids are renumbered from 0 in that order, so a pool unioned with
/// itself comes back unchanged.
///
/// Parameters
/// ----------
/// pools
///     The pools, in priority order: the E-type pool first.
///
/// Returns
/// -------
/// StopeCandidatePool
///     One candidate per distinct shape. Tonnes, metal and value are those of the kept
///     copy, measured on the field that generated it.
///
/// Raises
/// ------
/// InvalidInput
///     When `pools` is empty.
///
/// Examples
/// --------
/// >>> pool = mp.union_stope_pools([etype_pool, p10_pool, p90_pool])  # doctest: +SKIP
#[pyfunction]
fn union_stope_pools(pools: Vec<PyRef<PyStopeCandidatePool>>) -> PyResult<PyStopeCandidatePool> {
    if pools.is_empty() {
        return Err(invalid("union_stope_pools needs at least one pool"));
    }
    let refs: Vec<&StopeCandidatePool> = pools.iter().map(|p| &p.inner).collect();
    Ok(PyStopeCandidatePool {
        inner: mineplanning_stope::union_stope_pools(&refs),
    })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(union_stope_pools, m)?)?;
    m.add_class::<PyStopeFramework>()?;
    m.add_class::<PyStopeRules>()?;
    m.add_class::<PyStopeCandidate>()?;
    m.add_class::<PyStopeCandidatePool>()?;
    m.add_function(wrap_pyfunction!(_generate_stope_candidates, m)?)?;
    Ok(())
}
