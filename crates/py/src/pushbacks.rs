use std::collections::BTreeMap;

use mineplanning_core::evaluate_economics_slices;
use mineplanning_pit::{
    PhaseOrdering, PushbackResult, PushbackRules, WidthMethod, evaluate_pit_reserves_slices,
    select_pushbacks,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::convert::{borrowed_grades, mip_or_default, opt_slice, owned_grades, table_to_py};
use crate::economics::PyEconomicModel;
use crate::pit::PyNestedShellsResult;
use crate::precedence::PyPrecedenceGraph;
use crate::selection::PyMipSettings;
use crate::{GridArgs, frozen, grid, invalid, to_py};

py_wrapper! {
    /// How `select_pushbacks` cuts phases.
    ///
    /// They hold the phase count, the minimum mining and pushback widths in metres, the tonnage window
    /// as ratios of the mean phase tonnes, whether each increment component becomes its own phase,
    /// and the width method, `"morphology"` or `"mip"` with its `MipSettings`.
    pub struct PyPushbackRules(PushbackRules) as "PushbackRules";
}

py_methods! {
    /// Phase count, minimum widths, and tonnage window for pushback selection.
    impl PyPushbackRules {
        getters {
            num_phases: usize,
            min_mining_width_m: f64,
            min_pushback_width_m: f64,
            tonnage_bounds_ratio: (f64, f64),
            split_components: bool,
            as_str width_method,
            wrap mip: PyMipSettings,
        }
        json: core(PushbackRules);
        methods {
            /// Parameters
            /// ----------
            /// num_phases
            ///     Number of raw phases `K` cut from the ordering field.
            /// min_mining_width_m
            ///     Minimum starter-pit / pit-bottom mining width `W_m` in metres, required
            ///     and > 0. Enforced on the first non-empty phase (phase 0).
            /// min_pushback_width_m
            ///     Minimum pushback cutback width `W_pb` in metres, required and > 0.
            ///     Enforced on every subsequent pushback increment (phases 1..K-1).
            /// tonnage_bounds_ratio
            ///     `(r_L, r_U)` with `0 <= r_L <= 1 <= r_U`: each raw phase holds between
            ///     `r_L * M / K` and `r_U * M / K` tonnes of the envelope mass `M`.
            /// split_components
            ///     Promote each connected component of a phase increment to its own phase.
            /// width_method
            ///     `"morphology"` (opening by the width disc) or `"mip"` (exact positive-weight
            ///     per-bench disc-cover formulation, whose analytical optimum equals opening).
            /// mip
            ///     MIP settings validated for `width_method="mip"`; None uses defaults.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     On a non-positive width, `K = 0`, or a tonnage window outside
            ///     `0 <= r_L <= 1 <= r_U`.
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
                PushbackRules::new(
                    num_phases,
                    min_mining_width_m,
                    min_pushback_width_m,
                    tonnage_bounds_ratio,
                    split_components,
                    method,
                    mip_or_default(mip),
                )
                .map(Self::from)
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
    }
}

py_wrapper! {
    /// Phases from `select_pushbacks`.
    ///
    /// `phase_of_block` gives each block its phase, or -1 outside the phases. The result also holds
    /// the raw thresholds, the reserve tables by phase, bench and panel, the width loss, and the
    /// tonnes of each increment component.
    pub struct PyPushbackResult(PushbackResult) as "PushbackResult" {
        phase_of_block_cache: i32,
    }
}

py_methods! {
    /// Width-enforced, precedence-closed, nested phases and their reserve tables.
    impl PyPushbackResult {
        getters {
            num_phases: usize,
            cached_frozen phase_of_block(phase_of_block_cache): i32,
            frozen thresholds: f64,
            as_str clustering,
            cluster_objective: f64,
            width_loss_tonnes: f64,
            width_loss_value: f64,
            dropped_empty_phases: usize,
            tuple_frozen component_tonnes_per_phase => |s| s.component_tonnes_per_phase.iter().cloned(),
            frozen phase_parent: i32,
            table by_phase => |s| s.reserves.by_phase.clone(),
            table by_bench => |s| s.reserves.by_bench.clone(),
            table by_panel => |s| s.reserves.by_panel.clone(),
        }
        json: core(PushbackResult);
        methods {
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
    }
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
    let times = opt_slice(&extraction_time)?;
    let source = match (&shells, times) {
        (Some(s), None) => PhaseOrdering::Shells(&s.inner),
        (None, Some(times)) => PhaseOrdering::ExtractionTime { times, periods },
        _ => return Err(invalid("pass exactly one of shells and extraction_time")),
    };
    let (g, model, r) = (&graph.inner, &econ.inner, &rules.inner);
    let inner = py
        .detach(|| select_pushbacks(&grid, g, model, density, &owned, r, source, revenue_factor))
        .map_err(to_py)?;
    Ok(PyPushbackResult::from(inner))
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
    let grade_slices = borrowed_grades(&grades)?;
    let phases = phase_of_block.as_slice()?;
    let model = &econ.inner;
    let reported: Vec<(&str, &[f64])> = grade_slices
        .iter()
        .copied()
        .filter(|&(name, _)| !model.is_value_attr(name))
        .collect();
    let res = py
        .detach(|| {
            let val = evaluate_economics_slices(
                &grid,
                model,
                density,
                &grade_slices,
                Some(revenue_factor),
            )?;
            evaluate_pit_reserves_slices(&grid, &val, &reported, phases)
        })
        .map_err(to_py)?;
    PyTuple::new(
        py,
        [
            table_to_py(py, res.by_phase)?,
            table_to_py(py, res.by_bench)?,
            table_to_py(py, res.by_panel)?,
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
