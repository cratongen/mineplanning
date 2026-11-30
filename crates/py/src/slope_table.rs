use mineplanning_core::{AzimuthInterp, SlopeSectorRow, SlopeSectorTable};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::to_py;

/// One knot of a slope-sector table: a geotechnical domain and a wall azimuth with their bench
/// geometry.
///
/// The inter-ramp angle follows from the face angle, bench height and berm width. A given
/// `inter_ramp_deg` that differs from it by more than 0.05 degrees raises `InvalidInput`.
#[pyclass(
    module = "mineplanning",
    name = "SlopeSectorRow",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeSectorRow {
    pub inner: SlopeSectorRow,
}

#[pymethods]
impl PySlopeSectorRow {
    #[new]
    #[pyo3(signature = (
        domain,
        azimuth_deg,
        face_angle_deg,
        bench_height_m,
        berm_width_m,
        min_berm_width_m,
        inter_ramp_deg = None,
        *,
        ramp_allowance_deg = None,
    ))]
    fn new(
        domain: i32,
        azimuth_deg: f64,
        face_angle_deg: f64,
        bench_height_m: f64,
        berm_width_m: f64,
        min_berm_width_m: f64,
        inter_ramp_deg: Option<f64>,
        ramp_allowance_deg: Option<f64>,
    ) -> PyResult<Self> {
        let inner = SlopeSectorRow {
            domain,
            azimuth_deg,
            face_angle_deg,
            bench_height_m,
            berm_width_m,
            min_berm_width_m,
            inter_ramp_deg,
            ramp_allowance_deg,
        };
        SlopeSectorTable::validate(std::slice::from_ref(&inner), AzimuthInterp::Cosine)
            .into_result()
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn domain(&self) -> i32 {
        self.inner.domain
    }
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.inner.azimuth_deg
    }
    #[getter]
    fn face_angle_deg(&self) -> f64 {
        self.inner.face_angle_deg
    }
    #[getter]
    fn bench_height_m(&self) -> f64 {
        self.inner.bench_height_m
    }
    #[getter]
    fn berm_width_m(&self) -> f64 {
        self.inner.berm_width_m
    }
    #[getter]
    fn min_berm_width_m(&self) -> f64 {
        self.inner.min_berm_width_m
    }
    /// The given angle, or the bench angle when the row was built without one.
    #[getter]
    fn inter_ramp_deg(&self) -> f64 {
        let r = &self.inner;
        r.inter_ramp_deg.unwrap_or_else(|| {
            mineplanning_core::slope_table::bench_angle_deg(
                r.face_angle_deg,
                r.bench_height_m,
                r.berm_width_m,
            )
        })
    }
    #[getter]
    fn ramp_allowance_deg(&self) -> Option<f64> {
        self.inner.ramp_allowance_deg
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let r: SlopeSectorRow = serde_json::from_str(json_str)
            .map_err(|e| crate::invalid(format!("not a SlopeSectorRow JSON: {e}")))?;
        Self::new(
            r.domain,
            r.azimuth_deg,
            r.face_angle_deg,
            r.bench_height_m,
            r.berm_width_m,
            r.min_berm_width_m,
            r.inter_ramp_deg,
            r.ramp_allowance_deg,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SlopeSectorRow(domain={}, azimuth_deg={}, inter_ramp_deg={})",
            self.inner.domain,
            self.inner.azimuth_deg,
            self.inter_ramp_deg()
        )
    }
}

/// Slope-sector knots by domain and wall azimuth, interpolated between knots.
///
/// `interp` is `"cosine"`, `"linear"` or `"stepped"`. The cosine curve has zero slope at every
/// knot, so the angle has no kink at a sector boundary or across north. `inter_ramp_angle` and
/// `face_parameters` read the table at any azimuth.
#[pyclass(
    module = "mineplanning",
    name = "SlopeSectorTable",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeSectorTable {
    pub inner: SlopeSectorTable,
}

#[pymethods]
impl PySlopeSectorTable {
    #[new]
    #[pyo3(signature = (rows, *, interp = "cosine"))]
    fn new(rows: Vec<PyRef<PySlopeSectorRow>>, interp: &str) -> PyResult<Self> {
        let interp = AzimuthInterp::parse(interp).map_err(to_py)?;
        let rows = rows.iter().map(|r| r.inner.clone()).collect();
        SlopeSectorTable::new(rows, interp)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn interp(&self) -> &'static str {
        self.inner.interp().as_str()
    }

    /// Rows sorted by domain, then azimuth, with the inter-ramp angle filled in.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let rows: Vec<PySlopeSectorRow> = self
            .inner
            .rows()
            .into_iter()
            .map(|inner| PySlopeSectorRow { inner })
            .collect();
        PyTuple::new(py, rows)
    }

    #[pyo3(signature = (domain, wall_azimuth_deg, *, use_ramp_allowance = true))]
    fn inter_ramp_angle(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
        use_ramp_allowance: bool,
    ) -> PyResult<f64> {
        self.inner
            .inter_ramp_angle(domain, wall_azimuth_deg, use_ramp_allowance)
            .map_err(to_py)
    }

    fn face_parameters(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> PyResult<(f64, f64, f64, bool)> {
        self.inner
            .face_parameters(domain, wall_azimuth_deg)
            .map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        SlopeSectorTable::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "SlopeSectorTable({} rows, interp={:?})",
            self.inner.rows().len(),
            self.inner.interp().as_str()
        )
    }
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PySlopeSectorRow>()?;
    m.add_class::<PySlopeSectorTable>()?;
    Ok(())
}
