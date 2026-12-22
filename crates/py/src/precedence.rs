use std::sync::OnceLock;

use mineplanning_pit::{PrecedenceBuild, build_slope_precedence};
use mineplanning_solver::PrecedenceGraph;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::convert::{frozen_2d, opt_slice};
use crate::slope_table::PySlopeSectorTable;
use crate::{GridArgs, frozen, grid, invalid, to_py};

/// Precedence arcs over `n_nodes` blocks.
///
/// Arc `(i, j)` means block `i` needs block `j` mined first. A cycle raises `PrecedenceCycle`.
/// `closure_of(mask)` adds every predecessor of the masked blocks, and `is_closed(mask)` checks
/// that a set holds them all. A graph built for a set of seed blocks holds the arcs of the blocks
/// in `covered` only, and a call that needs another block raises `InvalidInput`.
#[pyclass(module = "mineplanning", name = "PrecedenceGraph", frozen)]
pub struct PyPrecedenceGraph {
    pub(crate) inner: PrecedenceGraph,
    covered_cache: OnceLock<Py<PyArray1<bool>>>,
}

impl From<PrecedenceGraph> for PyPrecedenceGraph {
    fn from(inner: PrecedenceGraph) -> Self {
        Self {
            inner,
            covered_cache: OnceLock::new(),
        }
    }
}

impl PyPrecedenceGraph {
    fn node(&self, node: i64) -> PyResult<u32> {
        if node < 0 || node >= i64::from(self.inner.n_nodes()) {
            return Err(invalid(format!(
                "node {node} is outside a graph of {} nodes",
                self.inner.n_nodes()
            )));
        }
        Ok(node as u32)
    }

    fn mask<'a>(&self, mask: &'a PyReadonlyArray1<bool>) -> PyResult<&'a [bool]> {
        let values = mask.as_slice()?;
        if values.len() != self.inner.n_nodes() as usize {
            return Err(invalid(format!(
                "mask has {} entries; the graph has {} nodes",
                values.len(),
                self.inner.n_nodes()
            )));
        }
        self.inner.check_covers(|i| values[i]).map_err(to_py)?;
        Ok(values)
    }
}

py_methods! {
    impl PyPrecedenceGraph {
        getters {
            n_nodes: u32 => |s| s.n_nodes(),
            n_arcs: usize => |s| s.n_arcs(),
            /// Blocks whose predecessors the graph holds: all of them, or the rock in the closure of the
            /// seeds of `build_slope_precedence`, and air.
            cached_frozen covered(covered_cache): bool => |s| match s.covered() {
                Some(c) => c.to_vec(),
                None => vec![true; s.n_nodes() as usize],
            },
        }
        json: core(PrecedenceGraph);
        methods {
            /// `arcs` is `(E, 2)`: row `(i, j)` means block `i` needs block `j` mined first.
            #[new]
            fn new(py: Python, n_nodes: u32, arcs: &Bound<PyAny>) -> PyResult<Self> {
                let np = py.import("numpy")?;
                let array = np.call_method1("asarray", (arcs,))?;
                let size: usize = array.getattr("size")?.extract()?;
                let array = if size == 0 {
                    np.call_method1("empty", ((0, 2), "int64"))?
                } else {
                    array
                };
                let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
                if kind != "i" && kind != "u" {
                    return Err(invalid(format!(
                        "arcs must be integers; got dtype kind {kind:?}"
                    )));
                }
                let array = np.call_method1("ascontiguousarray", (array, "int64"))?;
                let array = array
                    .cast_into::<PyArray2<i64>>()
                    .map_err(|_| invalid("arcs must have shape (E, 2)"))?;
                let view = array.readonly();
                let shape = view.shape();
                if shape[1] != 2 {
                    return Err(invalid(format!(
                        "arcs must have shape (E, 2); got ({}, {})",
                        shape[0], shape[1]
                    )));
                }
                let flat = view.as_slice()?;
                let n_edges = shape[0];
                let inner = py.detach(
                    || -> Result<
                        PrecedenceGraph,
                        Result<(i64, i64), mineplanning_core::MineplanningError>,
                    > {
                        let mut pairs = Vec::with_capacity(n_edges);
                        for pair in flat.chunks_exact(2) {
                            let (a, b) = (pair[0], pair[1]);
                            if a < 0 || b < 0 || a >= i64::from(n_nodes) || b >= i64::from(n_nodes)
                            {
                                return Err(Ok((a, b)));
                            }
                            pairs.push((a as u32, b as u32));
                        }
                        PrecedenceGraph::from_arcs(n_nodes, pairs).map_err(Err)
                    },
                );
                let inner = match inner {
                    Ok(g) => g,
                    Err(Ok((a, b))) => {
                        return Err(invalid(format!(
                            "arc ({a}, {b}) is outside a graph of {n_nodes} nodes"
                        )));
                    }
                    Err(Err(e)) => return Err(to_py(e)),
                };
                Ok(Self::from(inner))
            }

            /// `(E, 2)` uint32, sorted by block then predecessor.
            #[getter]
            fn arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
                let n_arcs = self.inner.n_arcs();
                let flat = py.detach(|| {
                    let offsets = self.inner.out_offsets();
                    let targets = self.inner.out_targets();
                    let n_nodes = self.inner.n_nodes() as usize;
                    let mut flat = Vec::with_capacity(n_arcs * 2);
                    for node in 0..n_nodes {
                        let a = offsets[node] as usize;
                        let b = offsets[node + 1] as usize;
                        let u = node as u32;
                        for &pred in &targets[a..b] {
                            flat.push(u);
                            flat.push(pred);
                        }
                    }
                    flat
                });
                frozen_2d(py, flat, n_arcs, 2)
            }

            /// Blocks that must be mined before `node`.
            fn predecessors_of<'py>(
                &self,
                py: Python<'py>,
                node: i64,
            ) -> PyResult<Bound<'py, PyArray1<u32>>> {
                let node = self.node(node)?;
                self.inner
                    .check_covers(|i| i == node as usize)
                    .map_err(to_py)?;
                frozen(py, self.inner.predecessors(node).to_vec())
            }

            /// Blocks that need `node` mined first.
            fn successors_of<'py>(
                &self,
                py: Python<'py>,
                node: i64,
            ) -> PyResult<Bound<'py, PyArray1<u32>>> {
                frozen(py, self.inner.successors(self.node(node)?).to_vec())
            }

            fn is_closed(&self, py: Python, mask: PyReadonlyArray1<bool>) -> PyResult<bool> {
                let values = self.mask(&mask)?;
                Ok(py.detach(|| self.inner.is_closed(values)))
            }

            fn closure_of<'py>(
                &self,
                py: Python<'py>,
                mask: PyReadonlyArray1<bool>,
            ) -> PyResult<Bound<'py, PyArray1<bool>>> {
                let values = self.mask(&mask)?;
                let out = py.detach(|| self.inner.closure_of(values));
                frozen(py, out)
            }

            fn __eq__(&self, other: &Bound<PyAny>) -> bool {
                other.cast::<Self>().is_ok_and(|o| {
                    let o = o.get();
                    o.inner.n_nodes() == self.inner.n_nodes()
                        && o.inner.covered() == self.inner.covered()
                        && o.inner.out_offsets() == self.inner.out_offsets()
                        && o.inner.out_targets() == self.inner.out_targets()
                })
            }

            fn __repr__(&self) -> String {
                format!(
                    "PrecedenceGraph({} nodes, {} arcs)",
                    self.inner.n_nodes(),
                    self.inner.n_arcs()
                )
            }
        }
    }
}

/// Called by `mineplanning._protocol.build_slope_precedence` after it reads the model.
#[pyfunction]
#[pyo3(signature = (grid_args, slopes, domain, density, seeds, max_bench_span, use_ramp_allowance, reduce, memory_budget_bytes))]
fn _build_slope_precedence(
    py: Python,
    grid_args: GridArgs,
    slopes: PyRef<PySlopeSectorTable>,
    domain: PyReadonlyArray1<i32>,
    density: Option<PyReadonlyArray1<f64>>,
    seeds: Option<PyReadonlyArray1<bool>>,
    max_bench_span: u32,
    use_ramp_allowance: bool,
    reduce: bool,
    memory_budget_bytes: Option<u64>,
) -> PyResult<PyPrecedenceGraph> {
    let grid = grid(grid_args)?;
    let domain = domain.as_slice()?;
    let density = opt_slice(&density)?;
    let seeds = opt_slice(&seeds)?;
    let table = &slopes.inner;
    let build = PrecedenceBuild {
        max_bench_span,
        use_ramp_allowance,
        reduce,
        memory_budget_bytes,
    };
    let inner = py
        .detach(|| build_slope_precedence(&grid, domain, density, table, seeds, &build))
        .map_err(to_py)?;
    Ok(PyPrecedenceGraph::from(inner))
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyPrecedenceGraph>()?;
    m.add_function(wrap_pyfunction!(_build_slope_precedence, m)?)?;
    Ok(())
}
