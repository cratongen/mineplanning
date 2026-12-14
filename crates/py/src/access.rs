use mineplanning_design::{
    AccessPoint, JunctionInputs, ShaftCandidate, ShaftCostRates, locate_shaft_and_orepass,
    npv_access_junction,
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
        .as_slice()?
        .chunks_exact(2)
        .enumerate()
        .map(|(i, c)| AccessPoint {
            xy: [c[0], c[1]],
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
    let res = locate_shaft_and_orepass(&access, decline_gradient.as_slice()?, line, &rates)
        .map_err(to_py)?;
    let cands = &res.candidates;
    let col = |f: &dyn Fn(&ShaftCandidate) -> f64| -> Vec<f64> { cands.iter().map(f).collect() };
    let out = PyDict::new(py);
    out.set_item("haul_level_rl", frozen(py, col(&|c| c.haul_rl))?)?;
    out.set_item(
        "intermediate_rl",
        frozen(py, col(&|c| c.intermediate_rl.unwrap_or(f64::NAN)))?,
    )?;
    out.set_item(
        "top_rl",
        frozen(py, col(&|c| c.top_rl.unwrap_or(f64::NAN)))?,
    )?;
    out.set_item(
        "orepass_tips",
        frozen(py, cands.iter().map(|c| c.orepass_tips()).collect())?,
    )?;
    out.set_item("shaft_cost", frozen(py, col(&|c| c.shaft_cost))?)?;
    out.set_item("orepass_cost", frozen(py, col(&|c| c.orepass_cost))?)?;
    out.set_item("decline_haul_cost", frozen(py, col(&|c| c.decline_cost))?)?;
    out.set_item("drive_cost", frozen(py, col(&|c| c.drive_cost))?)?;
    out.set_item("total_cost", frozen(py, col(&|c| c.total_cost()))?)?;
    out.set_item("orepass_x", frozen(py, col(&|c| c.orepass[0]))?)?;
    out.set_item("orepass_y", frozen(py, col(&|c| c.orepass[1]))?)?;
    out.set_item("shaft_x", frozen(py, col(&|c| c.shaft[0]))?)?;
    out.set_item("shaft_y", frozen(py, col(&|c| c.shaft[1]))?)?;
    out.set_item(
        "iterations",
        frozen(py, cands.iter().map(|c| c.iterations).collect())?,
    )?;
    let t = &res.best().tunnels;
    let tunnels = PyDict::new(py);
    tunnels.set_item(
        "access",
        frozen(
            py,
            t.iter()
                .map(|t| t.access.map_or(-1, |a| a as i64))
                .collect(),
        )?,
    )?;
    tunnels.set_item(
        "level_rl",
        frozen(py, t.iter().map(|t| t.level_rl).collect())?,
    )?;
    tunnels.set_item(
        "length_m",
        frozen(py, t.iter().map(|t| t.length).collect())?,
    )?;
    tunnels.set_item(
        "cost_per_m",
        frozen(py, t.iter().map(|t| t.weight).collect())?,
    )?;
    tunnels.set_item("tonnes", frozen(py, t.iter().map(|t| t.tonnes).collect())?)?;
    tunnels.set_item(
        "cost",
        frozen(py, t.iter().map(|t| t.weight * t.length).collect())?,
    )?;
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
