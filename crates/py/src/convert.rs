use std::collections::BTreeMap;
use std::sync::OnceLock;

use mineplanning_core::{ColumnValues, ScenarioAttributes, Table, ValidationFinding};
use mineplanning_solver::MipSettings;
use mineplanning_stope::{BlockAttributes, CvarMethod, CvarOptions, Realisations, Recourse};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::selection::PyMipSettings;
use crate::{frozen, invalid, to_py};

/// Convert a core `Table` into a `mineplanning._protocol.Table`.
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
    make_protocol(py, "Table", (columns,), Some(&kwargs))
}

/// Owned grade arrays of a binding call.
pub(crate) fn owned_grades(
    grades: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BTreeMap<String, Vec<f64>>> {
    grades
        .iter()
        .map(|(name, values)| Ok((name.clone(), values.as_slice()?.to_vec())))
        .collect()
}

/// Borrow contiguous 1D float64 grade arrays as `(&str, &[f64])` slices without copying.
/// Preserves the sorted `BTreeMap` key order and remains valid across `py.detach`.
pub(crate) fn borrowed_grades<'a>(
    grades: &'a BTreeMap<String, PyReadonlyArray1<'_, f64>>,
) -> PyResult<Vec<(&'a str, &'a [f64])>> {
    let mut out = Vec::with_capacity(grades.len());
    for (name, values) in grades {
        out.push((name.as_str(), values.as_slice()?));
    }
    Ok(out)
}

/// Return a cached read-only 1D array, allocating and storing it in `slot` on first access.
pub(crate) fn cached_frozen<T: numpy::Element + Clone>(
    py: Python,
    slot: &OnceLock<Py<PyArray1<T>>>,
    data: &[T],
) -> PyResult<Py<PyArray1<T>>> {
    if let Some(arr) = slot.get() {
        return Ok(arr.clone_ref(py));
    }
    let arr = frozen(py, data.to_vec())?.unbind();
    let _ = slot.set(arr.clone_ref(py));
    Ok(slot.get().map_or(arr, |a| a.clone_ref(py)))
}

/// Return a cached read-only 1D array built lazily on first access.
pub(crate) fn cached_frozen_with<T: numpy::Element>(
    py: Python,
    slot: &OnceLock<Py<PyArray1<T>>>,
    build: impl FnOnce() -> Vec<T>,
) -> PyResult<Py<PyArray1<T>>> {
    if let Some(arr) = slot.get() {
        return Ok(arr.clone_ref(py));
    }
    let arr = frozen(py, build())?.unbind();
    let _ = slot.set(arr.clone_ref(py));
    Ok(slot.get().map_or(arr, |a| a.clone_ref(py)))
}

/// A new read-only 2D array reshaped from `flat` into `[rows, cols]`.
pub(crate) fn frozen_2d<'py, T: numpy::Element>(
    py: Python<'py>,
    flat: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let array = PyArray1::from_vec(py, flat).reshape([rows, cols])?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

/// A new read-only `(N, K)` array from fixed-width rows.
pub(crate) fn frozen_matrix<'py, T: numpy::Element + Copy, const K: usize>(
    py: Python<'py>,
    rows: &[[T; K]],
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let flat = rows.as_flattened().to_vec();
    frozen_2d(py, flat, rows.len(), K)
}

/// A new read-only `(N, 2)` array from pairs.
pub(crate) fn frozen_pairs<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    pairs: &[(T, T)],
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for &(a, b) in pairs {
        flat.push(a);
        flat.push(b);
    }
    frozen_2d(py, flat, pairs.len(), 2)
}

/// A new `(N, K)` uint32 array (for triangle index buffers).
pub(crate) fn array_2d_u32<'py, const K: usize>(
    py: Python<'py>,
    rows: &[[u32; K]],
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let flat = rows.as_flattened().to_vec();
    PyArray1::from_vec(py, flat).reshape([rows.len(), K])
}

/// Borrow an optional contiguous 1D numpy array as an optional slice.
pub(crate) fn opt_slice<'a, T: numpy::Element>(
    arr: &'a Option<PyReadonlyArray1<'_, T>>,
) -> PyResult<Option<&'a [T]>> {
    Ok(arr.as_ref().map(|a| a.as_slice()).transpose()?)
}

/// Read an `(n, 2)` float array into `Vec<[f64; 2]>`.
pub(crate) fn read_pts_2d(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 2]>> {
    let a = a.as_array();
    if a.ncols() != 2 {
        return Err(invalid(format!("{what} must have shape (n, 2)")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

/// Read an `(n, 2)` or `(n, 3)` float array into finite `Vec<[f64; 2]>`.
pub(crate) fn read_pts_2d_finite(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 2]>> {
    let a = a.as_array();
    if a.ncols() < 2 || a.ncols() > 3 {
        return Err(invalid(format!("{what} must have shape (n, 2) or (n, 3)")));
    }
    let pts: Vec<[f64; 2]> = a.rows().into_iter().map(|r| [r[0], r[1]]).collect();
    if pts.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(format!("{what} must be finite")));
    }
    Ok(pts)
}

/// Read an `(n, 3)` float array into `Vec<[f64; 3]>`.
pub(crate) fn read_pts_3d(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let a = a.as_array();
    if a.ncols() != 3 {
        return Err(invalid(format!("{what} must have shape (n, 3)")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

/// Call a constructor or helper in `mineplanning._protocol`.
pub(crate) fn make_protocol<'py, A>(
    py: Python<'py>,
    cls: &str,
    args: A,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>>
where
    A: pyo3::call::PyCallArgs<'py>,
{
    py.import("mineplanning._protocol")?
        .getattr(cls)?
        .call(args, kwargs)
}

/// Build a `mineplanning._protocol.Mesh` from 3D coordinates and triangle indices.
pub(crate) fn make_mesh<'py>(
    py: Python<'py>,
    coords: &[[f64; 3]],
    tris: &[[u32; 3]],
    crs: Option<&str>,
    length_unit: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    if let Some(c) = crs {
        kwargs.set_item("crs", c)?;
    }
    if let Some(u) = length_unit {
        kwargs.set_item("length_unit", u)?;
    }
    make_protocol(
        py,
        "Mesh",
        (frozen_matrix(py, coords)?, array_2d_u32(py, tris)?),
        Some(&kwargs),
    )
}

/// Convert validation findings to `(severity, message)` pairs.
pub(crate) fn findings_vec(findings: &[ValidationFinding]) -> Vec<(&'static str, String)> {
    findings
        .iter()
        .map(|f| (f.severity.as_str(), f.message.clone()))
        .collect()
}

/// Map an iterator into a Python tuple.
pub(crate) fn py_tuple_map<'py, I, U>(
    py: Python<'py>,
    items: I,
    f: impl FnMut(I::Item) -> U,
) -> PyResult<Bound<'py, PyTuple>>
where
    I: IntoIterator,
    U: pyo3::IntoPyObject<'py>,
    U::Error: Into<PyErr>,
{
    let mapped: Vec<U> = items.into_iter().map(f).collect();
    PyTuple::new(py, mapped)
}

/// Convert an iterator of `Vec<T>` into a Python tuple of read-only 1D arrays.
pub(crate) fn py_frozen_tuple<'py, T, I>(py: Python<'py>, items: I) -> PyResult<Bound<'py, PyTuple>>
where
    T: numpy::Element,
    I: IntoIterator<Item = Vec<T>>,
{
    let arrays = items
        .into_iter()
        .map(|v| frozen(py, v))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, arrays)
}

/// Build `ScenarioAttributes` from borrowed Python inputs.
pub(crate) fn scenario_attrs<'a>(
    density: &'a PyReadonlyArray1<'_, f64>,
    grades: &'a BTreeMap<String, Vec<f64>>,
    n_scenarios: usize,
    probabilities: &'a Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<ScenarioAttributes<'a>> {
    Ok(ScenarioAttributes {
        density: density.as_slice()?,
        grades,
        n_scenarios,
        probabilities: opt_slice(probabilities)?,
    })
}

/// Extract `MipSettings` from an optional `PyMipSettings`, or use defaults.
pub(crate) fn mip_or_default(mip: Option<PyRef<PyMipSettings>>) -> MipSettings {
    mip.map(|m| m.inner).unwrap_or_default()
}

/// Build `BlockAttributes` from borrowed Python arrays.
pub(crate) fn build_block_attrs<'a>(
    density: &'a PyReadonlyArray1<'_, f64>,
    grade: &'a PyReadonlyArray1<'_, f64>,
    domain: &'a Option<PyReadonlyArray1<'_, i32>>,
) -> PyResult<BlockAttributes<'a>> {
    Ok(BlockAttributes {
        density: density.as_slice()?,
        grade: grade.as_slice()?,
        domain: opt_slice(domain)?,
    })
}

/// Build `Realisations` from borrowed Python arrays.
pub(crate) fn build_realisations<'a>(
    density: &'a PyReadonlyArray1<'_, f64>,
    realisations: &'a PyReadonlyArray2<'_, f64>,
    domain: &'a Option<PyReadonlyArray1<'_, i32>>,
    test_domains: bool,
) -> PyResult<Realisations<'a>> {
    Ok(Realisations {
        density: density.as_slice()?,
        grades: realisations.as_slice()?,
        n_scenarios: realisations.as_array().ncols(),
        domain: opt_slice(domain)?,
        test_domains,
    })
}

/// Parse `CvarOptions` from Python parameters.
pub(crate) fn parse_cvar_opts(
    lambda_ev: f64,
    alpha: f64,
    probability_target: f64,
    method: &str,
    recourse: &str,
) -> PyResult<CvarOptions> {
    Ok(CvarOptions {
        lambda_ev,
        alpha,
        probability_target,
        method: CvarMethod::parse(method).map_err(to_py)?,
        recourse: Recourse::parse(recourse).map_err(to_py)?,
    })
}
