use mineplanning_core::{BlockGrid, MineplanningError, SubBlocks};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyType;

mod access;
mod design;
mod economics;
mod pit;
mod pit_design;
mod precedence;
mod pushbacks;
mod selection;
mod slope;
mod slope_table;
mod stope;

/// Raises `mineplanning.errors.<kind>`.
pub(crate) fn raise(kind: &str, message: String) -> PyErr {
    Python::attach(|py| {
        match py
            .import("mineplanning.errors")
            .and_then(|m| m.getattr(kind))
            .and_then(|c| Ok(c.cast_into::<PyType>()?))
        {
            Ok(class) => PyErr::from_type(class, message),
            Err(e) => e,
        }
    })
}

pub(crate) fn invalid(message: impl ToString) -> PyErr {
    raise("InvalidInput", message.to_string())
}

pub(crate) fn to_py(err: MineplanningError) -> PyErr {
    match err {
        MineplanningError::InvalidInput(message) => raise("InvalidInput", message),
        MineplanningError::PrecedenceCycle { .. } => raise("PrecedenceCycle", err.to_string()),
        MineplanningError::SolverError { .. } => raise("SolverError", err.to_string()),
        MineplanningError::MemoryLimitExceeded { .. } => {
            raise("MemoryLimitExceeded", err.to_string())
        }
    }
}

/// A new read-only 1D array.
pub(crate) fn frozen<'py, T: numpy::Element>(
    py: Python<'py>,
    values: Vec<T>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    let array = PyArray1::from_vec(py, values);
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

/// Geometry as `mineplanning._protocol` passes it: origin, size, count,
/// rotation, and the masked index (None when regular).
pub(crate) type GridArgs<'py> = (
    [f64; 3],
    [f64; 3],
    [u32; 3],
    [f64; 3],
    Option<PyReadonlyArray1<'py, u64>>,
);

pub(crate) fn grid(args: GridArgs) -> PyResult<BlockGrid> {
    let (origin, size, count, rotation, index) = args;
    match index {
        None => BlockGrid::regular(origin, size, count, rotation, None, None),
        Some(index) => BlockGrid::masked(
            origin,
            size,
            count,
            rotation,
            index.as_slice()?.to_vec(),
            None,
            None,
        ),
    }
    .map_err(to_py)
}

/// Sub-blocks as `mineplanning._protocol` passes them: parent cell per sub-block and the
/// `(N, 3)` low and high corners in fractions of that cell.
pub(crate) type SubArgs<'py> = (
    PyReadonlyArray1<'py, u64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
);

pub(crate) fn subblocks(grid: &BlockGrid, args: SubArgs) -> PyResult<SubBlocks> {
    let (parent, lo, hi) = args;
    let corners = |a: &PyReadonlyArray2<f64>, what: &str| -> PyResult<Vec<[f64; 3]>> {
        if a.as_array().ncols() != 3 {
            return Err(invalid(format!("sub-block {what} must have shape (N, 3)")));
        }
        Ok(a.as_slice()?
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect())
    };
    SubBlocks::new(
        grid,
        parent.as_slice()?.to_vec(),
        corners(&lo, "lo")?,
        corners(&hi, "hi")?,
    )
    .map_err(to_py)
}

#[pymodule]
fn _mineplanning(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    economics::register(m)?;
    slope_table::register(m)?;
    precedence::register(m)?;
    stope::register(m)?;
    selection::register(m)?;
    pit::register(m)?;
    pushbacks::register(m)?;
    design::register(m)?;
    access::register(m)?;
    pit_design::register(m)?;
    slope::register(m)?;
    Ok(())
}
