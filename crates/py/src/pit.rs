use std::collections::BTreeMap;

use mineplanning_pit::{
    FrontierOptions, NestedShellsResult, PitResult, PitRiskFrontier, RealisationPits,
    evaluate_set_risk_with, pit_risk_frontier, solve_nested_shells_expected,
    solve_nested_shells_slices, solve_realisation_pits, solve_ultimate_pit_expected,
    solve_ultimate_pit_slices,
};
use mineplanning_solver::{SelectionRule, SolveRecord, solve_max_closure};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::convert::{
    borrowed_grades, frozen_2d, opt_slice, owned_grades, scenario_attrs, table_to_py,
};
use crate::economics::PyEconomicModel;
use crate::precedence::PyPrecedenceGraph;
use crate::{GridArgs, frozen, grid, invalid, to_py};

py_wrapper! {
    /// What one pseudoflow solve reports.
    ///
    /// `variant_used` names the active-root rule that finished (under `"race"`, the faster one),
    /// with the solve time, the number of tree mergers, and whether the solve started warm.
    pub struct PySolveRecord(SolveRecord) as "SolveRecord";
}

py_methods! {
    impl PySolveRecord {
        getters {
            as_str variant_used,
            solve_time_s: f64,
            warm_started: bool,
            mergers: u64,
        }
        json: serde(SolveRecord, "a SolveRecord");
        methods {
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
    }
}

py_wrapper! {
    /// One maximum-closure pit at one revenue factor.
    ///
    /// It holds the block `mask`, the total, ore and waste tonnes, the strip ratio, the value, the
    /// destination of each block, and the solver record.
    pub struct PyPitResult(PitResult) as "PitResult" {
        mask_cache: bool,
        destination_idx_cache: i32,
    }
}

py_methods! {
    impl PyPitResult {
        getters {
            revenue_factor: f64,
            cached_frozen mask(mask_cache): bool,
            total_tonnes: f64,
            ore_tonnes: f64,
            waste_tonnes: f64,
            strip_ratio: f64,
            total_value: f64,
            cached_frozen destination_idx(destination_idx_cache): i32,
            wrap record: PySolveRecord,
        }
        to_table;
        json: core(PitResult);
        methods {
            fn __repr__(&self) -> String {
                let mined = self.inner.mask.iter().filter(|&&b| b).count();
                format!(
                    "PitResult(revenue_factor={}, mined_blocks={mined}, total_tonnes={:.1}, total_value={:.1})",
                    self.inner.revenue_factor, self.inner.total_tonnes, self.inner.total_value
                )
            }
        }
    }
}

py_wrapper! {
    /// Nested pits over a run of revenue factors.
    ///
    /// `shells[k]` is the `PitResult` at `revenue_factors[k]`. `shell_of_block` gives each block the
    /// index of the smallest shell that mines it, or -1.
    pub struct PyNestedShellsResult(NestedShellsResult) as "NestedShellsResult" {
        shell_of_block_cache: i32,
    }
}

py_methods! {
    impl PyNestedShellsResult {
        getters {
            frozen revenue_factors: f64,
            tuple_wrap shells: PyPitResult => |s| s.shells.iter().cloned(),
            cached_frozen shell_of_block(shell_of_block_cache): i32,
        }
        to_table;
        json: core(NestedShellsResult);
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "NestedShellsResult({} shells, revenue_factors={:?}..{:?})",
                    self.inner.shells.len(),
                    self.inner.revenue_factors.first(),
                    self.inner.revenue_factors.last()
                )
            }
        }
    }
}

py_wrapper! {
    /// One ultimate pit per grade realisation and the mining probability of each block.
    ///
    /// `pits[s]` is the maximum closure on the block values of realisation `s`, and
    /// `mining_probability[i]` is the summed probability of the realisations whose pit mines block
    /// `i`.
    pub struct PyRealisationPits(RealisationPits) as "RealisationPits" {
        mining_probability_cache: f64,
    }
}

py_methods! {
    impl PyRealisationPits {
        getters {
            frozen probabilities: f64,
            tuple_wrap pits: PyPitResult => |s| s.pits.iter().cloned(),
            cached_frozen mining_probability(mining_probability_cache): f64,
        }
        to_table;
        json: core(RealisationPits);
        methods {
            /// Probability shells `P_q`, one boolean row per threshold `q` in `(0, 1]`: the blocks
            /// whose mining probability is at least `q` (less 1e-9). Each row is a closure of the
            /// slope precedence, and a larger `q` gives a subset.
            fn probability_shells<'py>(
                &self,
                py: Python<'py>,
                q: Vec<f64>,
            ) -> PyResult<Bound<'py, PyArray2<bool>>> {
                let q_len = q.len();
                let n_blocks = self.inner.mining_probability.len();
                let flat = py
                    .detach(|| {
                        let shells = self.inner.probability_shells(&q)?;
                        let mut flat = Vec::with_capacity(q_len * n_blocks);
                        for s in shells {
                            flat.extend_from_slice(&s);
                        }
                        Ok(flat)
                    })
                    .map_err(to_py)?;
                frozen_2d(py, flat, q_len, n_blocks)
            }

            fn __repr__(&self) -> String {
                format!(
                    "RealisationPits({} realisations, {} blocks mined in at least one)",
                    self.inner.pits.len(),
                    self.inner
                        .mining_probability
                        .iter()
                        .filter(|&&p| p > 0.0)
                        .count()
                )
            }
        }
    }
}

py_wrapper! {
    /// Pits that trade expected value against semi-deviation below a target, from
    /// `pit_risk_frontier`.
    ///
    /// `pits[k]` is a `PitResult` with its totals on the expected-value block weights, by
    /// descending expected value; `pits[0]` is the expected-value pit. `to_table()` holds the
    /// expected value, target, semi-deviation, CVaR and coefficient of variation of each pit, its
    /// break-even `risk_aversion` against the pit before, and its `lagrangian_gap`.
    pub struct PyPitRiskFrontier(PitRiskFrontier) as "PitRiskFrontier";
}

impl PyPitRiskFrontier {
    fn rows<'py, T: numpy::Element + Clone>(
        &self,
        py: Python<'py>,
        row: impl Fn(&mineplanning_pit::FrontierPit) -> &[T],
    ) -> PyResult<Bound<'py, PyArray2<T>>> {
        let points = &self.inner.points;
        let width = points.first().map_or(0, |p| row(p).len());
        let mut flat = Vec::with_capacity(points.len() * width);
        for p in points {
            flat.extend_from_slice(row(p));
        }
        frozen_2d(py, flat, points.len(), width)
    }
}

py_methods! {
    impl PyPitRiskFrontier {
        getters {
            frozen probabilities: f64,
            /// The target of the semi-deviation, or None when each pit is measured against its own
            /// expected value.
            target: Option<f64>,
            /// Tail share of the CVaR.
            alpha: f64,
            /// Maximum closures solved, the expected-value pit included.
            solves: usize,
            tuple_wrap pits: PyPitResult => |s| s.points.iter().map(|p| p.pit.clone()),
        }
        to_table;
        json: core(PitRiskFrontier);
        methods {
            /// One boolean row per pit, shape `(K, N)`.
            #[getter]
            fn masks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
                self.rows(py, |p| &p.pit.mask)
            }

            /// The value of each pit in each realisation, shape `(K, S)`.
            #[getter]
            fn realisation_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                self.rows(py, |p| &p.realisation_values)
            }

            /// The realisation weights `w` of the solve that returned each pit, shape `(K, S)`: pit
            /// `k` is the smallest maximum closure of the block weights `values @ w[k]`, with
            /// `values` the `(N, S)` block values. All 0 for the empty pit.
            #[getter]
            fn scenario_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                self.rows(py, |p| &p.scenario_weights)
            }

            fn __len__(&self) -> usize {
                self.inner.points.len()
            }

            fn __repr__(&self) -> String {
                format!(
                    "PitRiskFrontier({} pits over {} realisations, {} solves)",
                    self.inner.points.len(),
                    self.inner.probabilities.len(),
                    self.inner.solves
                )
            }
        }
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
    let (g, model) = (&graph.inner, &econ.inner);
    let inner = match n_scenarios {
        None => {
            let density = density.as_slice()?;
            let grade_slices = borrowed_grades(&grades)?;
            py.detach(|| {
                solve_ultimate_pit_slices(
                    &grid,
                    g,
                    model,
                    density,
                    &grade_slices,
                    revenue_factor,
                    sel,
                )
            })
        }
        Some(n_scenarios) => {
            let owned = owned_grades(&grades)?;
            let attrs = scenario_attrs(&density, &owned, n_scenarios, &probabilities)?;
            py.detach(|| solve_ultimate_pit_expected(&grid, g, model, &attrs, revenue_factor, sel))
        }
    }
    .map_err(to_py)?;
    Ok(PyPitResult::from(inner))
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
    let rfs_slice = opt_slice(&revenue_factors)?;
    let (g, model) = (&graph.inner, &econ.inner);
    let inner = match n_scenarios {
        None => {
            let density = density.as_slice()?;
            let grade_slices = borrowed_grades(&grades)?;
            py.detach(|| {
                solve_nested_shells_slices(
                    &grid,
                    g,
                    model,
                    density,
                    &grade_slices,
                    rfs_slice,
                    warm_start,
                    sel,
                )
            })
        }
        Some(n_scenarios) => {
            let owned = owned_grades(&grades)?;
            let attrs = scenario_attrs(&density, &owned, n_scenarios, &probabilities)?;
            py.detach(|| {
                solve_nested_shells_expected(&grid, g, model, &attrs, rfs_slice, warm_start, sel)
            })
        }
    }
    .map_err(to_py)?;
    Ok(PyNestedShellsResult::from(inner))
}

#[pyfunction]
#[pyo3(signature = (grid_args, graph, econ, density, grades, n_scenarios, revenue_factor = 1.0, rule = "race", probabilities = None))]
fn _solve_realisation_pits(
    py: Python,
    grid_args: GridArgs,
    graph: PyRef<PyPrecedenceGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    n_scenarios: usize,
    revenue_factor: f64,
    rule: &str,
    probabilities: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyRealisationPits> {
    let grid = grid(grid_args)?;
    let sel = SelectionRule::parse(rule).map_err(to_py)?;
    let owned = owned_grades(&grades)?;
    let attrs = scenario_attrs(&density, &owned, n_scenarios, &probabilities)?;
    let (g, model) = (&graph.inner, &econ.inner);
    let inner = py
        .detach(|| solve_realisation_pits(&grid, g, model, &attrs, revenue_factor, sel))
        .map_err(to_py)?;
    Ok(PyRealisationPits::from(inner))
}

#[pyfunction]
#[pyo3(signature = (grid_args, graph, econ, density, grades, n_scenarios, target = None, alpha = 0.1, risk_aversions = None, max_iterations = 20, warm_start = true, revenue_factor = 1.0, rule = "race", probabilities = None))]
fn _pit_risk_frontier(
    py: Python,
    grid_args: GridArgs,
    graph: PyRef<PyPrecedenceGraph>,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    n_scenarios: usize,
    target: Option<f64>,
    alpha: f64,
    risk_aversions: Option<Vec<f64>>,
    max_iterations: usize,
    warm_start: bool,
    revenue_factor: f64,
    rule: &str,
    probabilities: Option<PyReadonlyArray1<f64>>,
) -> PyResult<PyPitRiskFrontier> {
    let grid = grid(grid_args)?;
    let sel = SelectionRule::parse(rule).map_err(to_py)?;
    let owned = owned_grades(&grades)?;
    let attrs = scenario_attrs(&density, &owned, n_scenarios, &probabilities)?;
    let options = FrontierOptions {
        target,
        alpha,
        risk_aversions,
        max_iterations,
        warm_start,
    };
    let (g, model) = (&graph.inner, &econ.inner);
    let inner = py
        .detach(|| pit_risk_frontier(&grid, g, model, &attrs, revenue_factor, sel, &options))
        .map_err(to_py)?;
    Ok(PyPitRiskFrontier { inner })
}

#[pyfunction]
#[pyo3(signature = (grid_args, econ, density, grades, sets, n_scenarios, quantiles, revenue_factor = 1.0, probabilities = None, target = None, alpha = 0.1))]
fn _shell_risk_profile<'py>(
    py: Python<'py>,
    grid_args: GridArgs,
    econ: PyRef<PyEconomicModel>,
    density: PyReadonlyArray1<f64>,
    grades: BTreeMap<String, PyReadonlyArray1<f64>>,
    sets: PyReadonlyArray2<bool>,
    n_scenarios: usize,
    quantiles: PyReadonlyArray1<f64>,
    revenue_factor: f64,
    probabilities: Option<PyReadonlyArray1<f64>>,
    target: Option<f64>,
    alpha: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let grid = grid(grid_args)?;
    let owned = owned_grades(&grades)?;
    let attrs = scenario_attrs(&density, &owned, n_scenarios, &probabilities)?;
    let n = grid.n_blocks();
    if sets.as_array().ncols() != n {
        return Err(invalid(format!(
            "sets have {} columns; the block model has {n} blocks",
            sets.as_array().ncols()
        )));
    }
    let flat = sets.as_slice()?;
    let rows: Vec<&[bool]> = if n == 0 {
        Vec::new()
    } else {
        flat.chunks(n).collect()
    };
    let qs = quantiles.as_slice()?;
    let model = &econ.inner;
    let res = py
        .detach(|| {
            evaluate_set_risk_with(
                &grid,
                model,
                &attrs,
                &rows,
                revenue_factor,
                qs,
                target,
                alpha,
            )
        })
        .map_err(to_py)?;
    PyTuple::new(
        py,
        [
            table_to_py(py, res.summary)?,
            table_to_py(py, res.by_realisation)?,
        ],
    )
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PySolveRecord>()?;
    m.add_class::<PyRealisationPits>()?;
    m.add_function(wrap_pyfunction!(_solve_realisation_pits, m)?)?;
    m.add_function(wrap_pyfunction!(_shell_risk_profile, m)?)?;
    m.add_class::<PyPitRiskFrontier>()?;
    m.add_function(wrap_pyfunction!(_pit_risk_frontier, m)?)?;
    m.add_class::<PyPitResult>()?;
    m.add_class::<PyNestedShellsResult>()?;
    m.add_function(wrap_pyfunction!(_pseudoflow_max_closure, m)?)?;
    m.add_function(wrap_pyfunction!(_solve_ultimate_pit, m)?)?;
    m.add_function(wrap_pyfunction!(_solve_nested_shells, m)?)?;
    Ok(())
}
