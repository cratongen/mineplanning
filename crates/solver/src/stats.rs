//! Process-wide counters of the LP and MIP solvers and an opt-in log of top-level solves,
//! read by scale probes. The counters are always on: the simplex keeps a local tally and
//! flushes it with relaxed atomic adds, and nothing here feeds back into a solve. Time
//! counters add up over the threads of a parallel branch-and-bound, so they can exceed the
//! wall time.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Counter {
    LpSolves,
    LpIterations,
    LpRefactorizations,
    /// Cost perturbations after a run of degenerate pivots.
    LpPerturbations,
    /// Iterations under Bland's rule, after a second stall.
    LpBlandIterations,
    /// Whole simplex solves, in nanoseconds; the `Lp*Ns` counters below split it.
    LpNs,
    /// Copying and scaling the model.
    LpSetupNs,
    /// Basis factorization, the exact steepest-edge weights of a warm start, and the
    /// recomputation of duals and basic values; the next two counters are parts of it.
    LpRefactorNs,
    /// `BasisFactor::factor` alone.
    LpFactorNs,
    /// Non-zeros of the factorized bases and of their factors, summed over the factorizations.
    LpBasisNonzeros,
    LpFactorNonzeros,
    /// Exact dual steepest-edge weights of a warm start.
    LpWeightsNs,
    /// Choice of the leaving row.
    LpPriceNs,
    /// BTRAN of the pivot row.
    LpBtranNs,
    /// Products of the pivot row with the non-basic columns.
    LpRowNs,
    LpRatioNs,
    /// FTRAN of the entering column, its residual check, and bound flips.
    LpFtranNs,
    /// Primal, dual and steepest-edge updates, with the FTRAN of the weight update.
    LpUpdateNs,
    /// Forrest-Tomlin update of the factors.
    LpReplaceNs,
    MipSolves,
    MipNodes,
    MipNs,
    /// Incumbent improvements, the start solution included.
    MipIncumbents,
    /// Value of `MipNodes` at the last incumbent improvement.
    MipIncumbentNode,
    /// Size of the top-level model whose solve started last.
    ModelRows,
    ModelCols,
    ModelNonzeros,
    /// Size of the last MIP after presolve, 0 when presolve closed it.
    PresolvedRows,
    PresolvedCols,
}

const N: usize = Counter::PresolvedCols as usize + 1;

const NAMES: [&str; N] = [
    "lp_solves",
    "lp_iterations",
    "lp_refactorizations",
    "lp_perturbations",
    "lp_bland_iterations",
    "lp_ns",
    "lp_setup_ns",
    "lp_refactor_ns",
    "lp_factor_ns",
    "lp_basis_nonzeros",
    "lp_factor_nonzeros",
    "lp_weights_ns",
    "lp_price_ns",
    "lp_btran_ns",
    "lp_row_ns",
    "lp_ratio_ns",
    "lp_ftran_ns",
    "lp_update_ns",
    "lp_replace_ns",
    "mip_solves",
    "mip_nodes",
    "mip_ns",
    "mip_incumbents",
    "mip_incumbent_node",
    "model_rows",
    "model_cols",
    "model_nonzeros",
    "presolved_rows",
    "presolved_cols",
];

static COUNTERS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static LOGGING: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Vec<SolveLog>> = Mutex::new(Vec::new());

/// One top-level solve: an LP that is not a branch-and-bound node, or a whole MIP.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveLog {
    /// `"lp"` or `"mip"`.
    pub kind: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub nonzeros: usize,
    pub integers: usize,
    /// Rows and columns of a MIP after presolve.
    pub presolved_rows: usize,
    pub presolved_cols: usize,
    pub warm_start: bool,
    /// Simplex iterations; over every node for a MIP.
    pub iterations: u64,
    /// Basis factorizations of an LP; not split out for a MIP.
    pub refactorizations: u64,
    pub nodes: u64,
    /// Incumbent improvements of a MIP and the node count at the last one.
    pub incumbents: u64,
    pub last_incumbent_node: u64,
    pub seconds: f64,
    pub status: &'static str,
}

pub fn get(c: Counter) -> u64 {
    COUNTERS[c as usize].load(Relaxed)
}

/// Every counter by name, in declaration order.
pub fn snapshot() -> [(&'static str, u64); N] {
    std::array::from_fn(|k| (NAMES[k], COUNTERS[k].load(Relaxed)))
}

/// Turns the log of top-level solves on or off; it is off unless a probe asks for it.
pub fn set_log(on: bool) {
    LOGGING.store(on, Relaxed);
}

/// The top-level solves recorded since the log was turned on.
pub fn log() -> Vec<SolveLog> {
    LOG.lock().map_or_else(|_| Vec::new(), |l| l.clone())
}

pub(crate) fn add(c: Counter, v: u64) {
    COUNTERS[c as usize].fetch_add(v, Relaxed);
}

pub(crate) fn set(c: Counter, v: u64) {
    COUNTERS[c as usize].store(v, Relaxed);
}

pub(crate) fn begin(rows: usize, cols: usize, nonzeros: usize) {
    set(Counter::ModelRows, rows as u64);
    set(Counter::ModelCols, cols as u64);
    set(Counter::ModelNonzeros, nonzeros as u64);
}

pub(crate) fn record(entry: impl FnOnce() -> SolveLog) {
    if LOGGING.load(Relaxed)
        && let Ok(mut log) = LOG.lock()
    {
        log.push(entry());
    }
}

/// Local tally of one simplex run: `lap` charges the time since the last lap to a counter.
pub(crate) struct Laps {
    last: Instant,
    acc: [u64; N],
}

impl Laps {
    pub(crate) fn new() -> Self {
        Self {
            last: Instant::now(),
            acc: [0; N],
        }
    }

    pub(crate) fn lap(&mut self, c: Counter) {
        let now = Instant::now();
        self.acc[c as usize] += (now - self.last).as_nanos() as u64;
        self.last = now;
    }

    pub(crate) fn count(&mut self, c: Counter) {
        self.acc[c as usize] += 1;
    }

    pub(crate) fn flush(&mut self) {
        for (k, v) in self.acc.iter_mut().enumerate() {
            if *v > 0 {
                COUNTERS[k].fetch_add(*v, Relaxed);
                *v = 0;
            }
        }
    }
}

impl Drop for Laps {
    fn drop(&mut self) {
        self.flush();
    }
}
