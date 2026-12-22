//! Process-wide counters of the LP and MIP solvers and an opt-in log of top-level solves,
//! read by scale probes. The counters are always on: the simplex keeps a local tally and
//! flushes it with relaxed atomic adds once per solve, and nothing here feeds back into a
//! solve. Time counters add up over the threads of a parallel branch-and-bound, so they can
//! exceed the wall time.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[cfg(not(target_arch = "x86_64"))]
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Counter {
    LpSolves,
    LpIterations,
    LpRefactorizations,
    /// Cost perturbations after a run of pivots without progress.
    LpPerturbations,
    /// Iterations under Bland's rule, the last resort against stalls.
    LpBlandIterations,
    /// Whole simplex solves, in nanoseconds; the `Lp*Ns` counters below split it.
    LpNs,
    /// Copying and scaling the model.
    LpSetupNs,
    /// Basis factorization and the recomputation of duals and basic values; the next counter
    /// is a part of it.
    LpRefactorNs,
    /// `BasisFactor::factor` alone.
    LpFactorNs,
    /// Non-zeros of the factorized bases and of their factors, summed over the factorizations.
    LpBasisNonzeros,
    LpFactorNonzeros,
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

#[cfg(target_arch = "x86_64")]
static TSC_MULT_SHIFT32: OnceLock<u64> = OnceLock::new();

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn read_tick() -> u64 {
    // SAFETY: RDTSC is always available on x86_64.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(target_arch = "x86_64")]
fn calibrate_tsc_mult() -> u64 {
    let max_leaf = core::arch::x86_64::__cpuid(0).eax;
    let mut tsc_hz = 0u64;
    if max_leaf >= 0x15 {
        let r = core::arch::x86_64::__cpuid(0x15);
        if r.eax != 0 && r.ebx != 0 && r.ecx != 0 {
            tsc_hz = (r.ecx as u64)
                .saturating_mul(r.ebx as u64)
                .checked_div(r.eax as u64)
                .unwrap_or(0);
        }
    }
    if tsc_hz == 0 && max_leaf >= 0x16 {
        let r = core::arch::x86_64::__cpuid(0x16);
        let mhz = u64::from(r.eax & 0xFFFF);
        if mhz > 0 {
            tsc_hz = mhz * 1_000_000;
        }
    }
    let hz = if tsc_hz >= 100_000_000 {
        tsc_hz
    } else {
        // Fallback: measure TSC ticks over 1 ms wall time once per process.
        let t0 = std::time::Instant::now();
        let c0 = read_tick();
        while t0.elapsed().as_nanos() < 1_000_000 {
            core::hint::spin_loop();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let dc = read_tick().wrapping_sub(c0);
        ((u128::from(dc) * 1_000_000_000) / u128::from(elapsed_ns.max(1))) as u64
    };
    ((1_000_000_000u128 << 32) / u128::from(hz.max(1))) as u64
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn ticks_to_ns(ticks: u64) -> u64 {
    if ticks == 0 {
        return 0;
    }
    let mult = *TSC_MULT_SHIFT32.get_or_init(calibrate_tsc_mult);
    ((u128::from(ticks) * u128::from(mult)) >> 32) as u64
}

/// Local tally of one simplex run: `lap` charges the time since the last lap to a counter,
/// and all counters are flushed once on drop to avoid cross-core atomic contention.
pub(crate) struct Laps {
    #[cfg(target_arch = "x86_64")]
    last: u64,
    #[cfg(not(target_arch = "x86_64"))]
    last: Instant,
    acc: [u64; N],
    #[cfg(target_arch = "x86_64")]
    acc_ticks: [u64; N],
}

impl Laps {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            last: read_tick(),
            #[cfg(not(target_arch = "x86_64"))]
            last: Instant::now(),
            acc: [0; N],
            #[cfg(target_arch = "x86_64")]
            acc_ticks: [0; N],
        }
    }

    #[inline]
    pub(crate) fn lap(&mut self, c: Counter) {
        #[cfg(target_arch = "x86_64")]
        {
            let now = read_tick();
            self.acc_ticks[c as usize] += now.wrapping_sub(self.last);
            self.last = now;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let now = Instant::now();
            self.acc[c as usize] += (now - self.last).as_nanos() as u64;
            self.last = now;
        }
    }

    #[inline]
    pub(crate) fn count(&mut self, c: Counter) {
        self.acc[c as usize] += 1;
    }

    #[inline]
    pub(crate) fn add(&mut self, c: Counter, v: u64) {
        self.acc[c as usize] += v;
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn add_ticks(&mut self, c: Counter, ticks: u64) {
        self.acc_ticks[c as usize] += ticks;
    }

    pub(crate) fn flush(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            for k in 0..N {
                let v = self.acc[k] + ticks_to_ns(self.acc_ticks[k]);
                if v > 0 {
                    COUNTERS[k].fetch_add(v, Relaxed);
                    self.acc[k] = 0;
                    self.acc_ticks[k] = 0;
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for (k, v) in self.acc.iter_mut().enumerate() {
                if *v > 0 {
                    COUNTERS[k].fetch_add(*v, Relaxed);
                    *v = 0;
                }
            }
        }
    }
}

impl Drop for Laps {
    fn drop(&mut self) {
        self.flush();
    }
}
