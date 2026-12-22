use mineplanning_design::{
    AccessPoint, JunctionInputs, ShaftCostRates, locate_shaft_and_orepass, npv_access_junction,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{frozen, invalid, to_py};

/// Every evaluated level tuple as columns, the index of the cheapest, and the star tunnels of
/// the cheapest as columns. NaN marks a tipping level the tuple does not have.
#[pyfunction]
fn _locate_shaft_and_orepass<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    rl: PyReadonlyArray1<'py, f64>,
    tonnes: PyReadonlyArray1<'py, f64>,
    decline: PyReadonlyArray1<'py, u32>,
    decline_gradient: PyReadonlyArray1<'py, f64>,
    standoff_line: ([f64; 2], [f64; 2]),
    rates: [f64; 9],
) -> PyResult<(Bound<'py, PyDict>, usize, Bound<'py, PyDict>)> {
    let (rl, tonnes, decline) = (rl.as_slice()?, tonnes.as_slice()?, decline.as_slice()?);
    let n = rl.len();
    if xy.as_array().dim() != (n, 2) || tonnes.len() != n || decline.len() != n {
        return Err(invalid(format!(
            "access_xy must have shape (n, 2) and access_rl, tonnes and decline length n = {n}"
        )));
    }
    let access: Vec<AccessPoint> = xy
        .as_array()
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, r)| AccessPoint {
            xy: [r[0], r[1]],
            rl: rl[i],
            decline: decline[i],
            tonnes: tonnes[i],
        })
        .collect();
    let [
        surface_rl,
        shaft_sump_m,
        shaft_cost_per_m,
        orepass_cost_per_m,
        orepass_fixed_cost,
        drive_cost_per_m,
        drive_haul_cost_per_tkm,
        decline_up_cost_per_tkm,
        decline_down_cost_per_tkm,
    ] = rates;
    let rates = ShaftCostRates {
        surface_rl,
        shaft_sump_m,
        shaft_cost_per_m,
        orepass_cost_per_m,
        orepass_fixed_cost,
        drive_cost_per_m,
        drive_haul_cost_per_tkm,
        decline_up_cost_per_tkm,
        decline_down_cost_per_tkm,
    };
    let line = [standoff_line.0, standoff_line.1];
    let grad = decline_gradient.as_slice()?;
    let res = py
        .detach(|| locate_shaft_and_orepass(&access, grad, line, &rates))
        .map_err(to_py)?;
    let out = frozen_cols!(py, &res.candidates, c => {
        "haul_level_rl" => c.haul_rl,
        "intermediate_rl" => c.intermediate_rl.unwrap_or(f64::NAN),
        "top_rl" => c.top_rl.unwrap_or(f64::NAN),
        "orepass_tips" => c.orepass_tips(),
        "shaft_cost" => c.shaft_cost,
        "orepass_cost" => c.orepass_cost,
        "decline_haul_cost" => c.decline_cost,
        "drive_cost" => c.drive_cost,
        "total_cost" => c.total_cost(),
        "orepass_x" => c.orepass[0],
        "orepass_y" => c.orepass[1],
        "shaft_x" => c.shaft[0],
        "shaft_y" => c.shaft[1],
        "iterations" => c.iterations,
    });
    let tunnels = frozen_cols!(py, &res.best().tunnels, t => {
        "access" => t.access.map_or(-1, |a| a as i64),
        "level_rl" => t.level_rl,
        "length_m" => t.length,
        "cost_per_m" => t.weight,
        "tonnes" => t.tonnes,
        "cost" => t.weight * t.length,
    });
    Ok((out, res.best, tunnels))
}

/// `(case, junction_xyz, (l0, l1, l2), npv, iterations)`.
#[pyfunction]
fn _npv_access_junction<'py>(
    py: Python<'py>,
    portal: [f64; 3],
    drawpoint_1: [f64; 3],
    drawpoint_2: [f64; 3],
    values: [f64; 2],
    cost_per_m: f64,
    advance_m_per_year: f64,
    discount_rate: f64,
) -> PyResult<(
    &'static str,
    Bound<'py, PyArray1<f64>>,
    (f64, f64, f64),
    f64,
    u32,
)> {
    let j = npv_access_junction(&JunctionInputs {
        portal,
        drawpoints: [drawpoint_1, drawpoint_2],
        values,
        cost_per_m,
        advance_m_per_year,
        discount_rate,
    })
    .map_err(to_py)?;
    let [l0, l1, l2] = j.lengths;
    Ok((
        j.case.as_str(),
        frozen(py, j.junction.to_vec())?,
        (l0, l1, l2),
        j.npv,
        j.iterations,
    ))
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_locate_shaft_and_orepass, m)?)?;
    m.add_function(wrap_pyfunction!(_npv_access_junction, m)?)?;
    Ok(())
}
