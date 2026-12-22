//! Revised dual simplex for linear programmes with bounded rows and columns.
//!
//! The model is
//!
//! ```text
//! optimize  c^T x   subject to   row_lower <= A x <= row_upper,   col_lower <= x <= col_upper
//! ```
//!
//! with either bound of a row or column allowed to be infinite. Internally each row gets a
//! logical variable `s = A x` boxed by the row bounds, the problem is scaled by powers of
//! two (exact in binary floating point), and the dual simplex runs from the all-logical
//! basis or from a caller's [`Basis`]. Variables that need a finite position but have no
//! finite bound on the dual-feasible side sit at an artificial position that grows until
//! the optimum no longer touches it or a primal ray proves the problem unbounded.
//!
//! Sign conventions of [`LpSolution`], in the sense of the model (minimize or maximize):
//! `row_duals[i]` is the rate of change of the optimal objective per unit increase of the
//! active bound of row `i`, and `reduced_costs[j] = c_j - sum_i A_ij row_duals[i]` is the
//! rate per unit increase of column `j` while it sits at a bound.

use std::cell::RefCell;
use std::time::Instant;

use mineplanning_core::{MineplanningError, splitmix64_unit};
use serde::{Deserialize, Serialize};

use crate::lu::{BasisFactor, ColRef, SparseVec, transpose_csc_soa};
use crate::stats::{self, Counter, Laps};

/// Direction of the objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    Minimize,
    Maximize,
}

impl Sense {
    /// `+1` for minimize, `-1` for maximize: the factor that turns the model into a minimization.
    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::Minimize => 1.0,
            Self::Maximize => -1.0,
        }
    }
}

/// A sparse linear programme built row by row or column by column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LpModel {
    sense: Sense,
    obj: Vec<f64>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    /// Column-wise non-zeros `(row, value)`, rows ascending, no duplicates.
    cols: Vec<Vec<(usize, f64)>>,
}

fn check_bounds(what: &str, lo: f64, up: f64) -> Result<(), MineplanningError> {
    if lo.is_nan() || up.is_nan() || lo > up || lo == f64::INFINITY || up == f64::NEG_INFINITY {
        return Err(MineplanningError::InvalidInput(format!(
            "{what} bounds must satisfy lower <= upper with lower < +inf and upper > -inf; got [{lo}, {up}]"
        )));
    }
    Ok(())
}

impl LpModel {
    /// An empty model with no rows and no columns.
    pub fn new(sense: Sense) -> Self {
        Self {
            sense,
            obj: Vec::new(),
            col_lower: Vec::new(),
            col_upper: Vec::new(),
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            cols: Vec::new(),
        }
    }

    pub fn sense(&self) -> Sense {
        self.sense
    }

    pub fn num_cols(&self) -> usize {
        self.obj.len()
    }

    pub fn num_rows(&self) -> usize {
        self.row_lower.len()
    }

    pub fn objective(&self) -> &[f64] {
        &self.obj
    }

    pub fn col_lower(&self) -> &[f64] {
        &self.col_lower
    }

    pub fn col_upper(&self) -> &[f64] {
        &self.col_upper
    }

    pub fn row_lower(&self) -> &[f64] {
        &self.row_lower
    }

    pub fn row_upper(&self) -> &[f64] {
        &self.row_upper
    }

    /// Non-zeros `(row, value)` of column `j`, rows ascending.
    pub fn column(&self, j: usize) -> &[(usize, f64)] {
        &self.cols[j]
    }

    /// Adds a column with objective coefficient `obj` and bounds `[lower, upper]` and no
    /// matrix entries. Returns its index.
    pub fn add_col(
        &mut self,
        obj: f64,
        lower: f64,
        upper: f64,
    ) -> Result<usize, MineplanningError> {
        self.add_col_with(obj, lower, upper, &[])
    }

    /// Adds a column with entries `(row, value)` in existing rows. Repeated rows add up.
    pub fn add_col_with(
        &mut self,
        obj: f64,
        lower: f64,
        upper: f64,
        entries: &[(usize, f64)],
    ) -> Result<usize, MineplanningError> {
        let j = self.obj.len();
        if !obj.is_finite() {
            return Err(MineplanningError::InvalidInput(format!(
                "objective coefficient of column {j} must be finite; got {obj}"
            )));
        }
        check_bounds(&format!("column {j}"), lower, upper)?;
        let mut col: Vec<(usize, f64)> = Vec::with_capacity(entries.len());
        for &(i, v) in entries {
            if i >= self.num_rows() {
                return Err(MineplanningError::InvalidInput(format!(
                    "column {j} names row {i}; the model has {} rows",
                    self.num_rows()
                )));
            }
            if !v.is_finite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "coefficient ({i}, {j}) must be finite; got {v}"
                )));
            }
            col.push((i, v));
        }
        col.sort_by_key(|&(i, _)| i);
        col.dedup_by(|b, a| {
            if a.0 == b.0 {
                a.1 += b.1;
                true
            } else {
                false
            }
        });
        col.retain(|&(_, v)| v != 0.0);
        self.obj.push(obj);
        self.col_lower.push(lower);
        self.col_upper.push(upper);
        self.cols.push(col);
        Ok(j)
    }

    /// Adds the row `lower <= sum_j value_j x_j <= upper` over entries `(col, value)` of
    /// existing columns. Repeated columns add up. Returns the row index.
    pub fn add_row(
        &mut self,
        lower: f64,
        upper: f64,
        entries: &[(usize, f64)],
    ) -> Result<usize, MineplanningError> {
        let i = self.row_lower.len();
        check_bounds(&format!("row {i}"), lower, upper)?;
        let n = self.num_cols();
        for &(j, v) in entries {
            if j >= n {
                return Err(MineplanningError::InvalidInput(format!(
                    "row {i} names column {j}; the model has {n} columns"
                )));
            }
            if !v.is_finite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "coefficient ({i}, {j}) must be finite; got {v}"
                )));
            }
        }
        self.row_lower.push(lower);
        self.row_upper.push(upper);
        for &(j, v) in entries {
            let col = &mut self.cols[j];
            match col.last_mut() {
                Some(last) if last.0 == i => last.1 += v,
                _ => col.push((i, v)),
            }
        }
        for &(j, _) in entries {
            if self.cols[j]
                .last()
                .is_some_and(|&(r, v)| r == i && v == 0.0)
            {
                self.cols[j].pop();
            }
        }
        Ok(i)
    }

    /// Replaces the bounds of column `j`.
    pub fn set_col_bounds(
        &mut self,
        j: usize,
        lower: f64,
        upper: f64,
    ) -> Result<(), MineplanningError> {
        if j >= self.num_cols() {
            return Err(MineplanningError::InvalidInput(format!(
                "column {j} does not exist; the model has {} columns",
                self.num_cols()
            )));
        }
        check_bounds(&format!("column {j}"), lower, upper)?;
        self.col_lower[j] = lower;
        self.col_upper[j] = upper;
        Ok(())
    }

    /// Replaces the bounds of row `i`.
    pub fn set_row_bounds(
        &mut self,
        i: usize,
        lower: f64,
        upper: f64,
    ) -> Result<(), MineplanningError> {
        if i >= self.num_rows() {
            return Err(MineplanningError::InvalidInput(format!(
                "row {i} does not exist; the model has {} rows",
                self.num_rows()
            )));
        }
        check_bounds(&format!("row {i}"), lower, upper)?;
        self.row_lower[i] = lower;
        self.row_upper[i] = upper;
        Ok(())
    }

    /// Replaces the objective coefficient of column `j`.
    pub fn set_objective(&mut self, j: usize, obj: f64) -> Result<(), MineplanningError> {
        if j >= self.num_cols() || !obj.is_finite() {
            return Err(MineplanningError::InvalidInput(format!(
                "set_objective needs an existing column and a finite coefficient; got column {j}, {obj}"
            )));
        }
        self.obj[j] = obj;
        Ok(())
    }

    /// `A x` for a full column vector `x`.
    pub fn row_activity(&self, x: &[f64]) -> Vec<f64> {
        let mut act = vec![0.0; self.num_rows()];
        for (j, col) in self.cols.iter().enumerate() {
            let xj = x[j];
            if xj != 0.0 {
                for &(i, v) in col {
                    act[i] += v * xj;
                }
            }
        }
        act
    }

    /// `c^T x`.
    pub fn objective_value(&self, x: &[f64]) -> f64 {
        self.obj.iter().zip(x).map(|(c, v)| c * v).sum()
    }

    /// Solves with default [`LpSettings`].
    pub fn solve(&self) -> Result<LpSolution, MineplanningError> {
        SimplexSolver::default().solve(self)
    }
}

/// Position of one variable (column first, then one logical per row) in a basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarStatus {
    Basic,
    AtLower,
    AtUpper,
    /// Non-basic at zero with no finite bound.
    Free,
}

/// A simplex basis: the status of the `n` columns followed by the `m` row logicals.
/// Exactly `m` entries are [`VarStatus::Basic`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Basis {
    pub status: Vec<VarStatus>,
}

/// Outcome of an LP solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
}

impl LpStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
            Self::IterationLimit => "iteration_limit",
        }
    }
}

/// Primal and dual solution. The vectors are empty unless `status` is `Optimal`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LpSolution {
    pub status: LpStatus,
    /// `c^T x` in the model's sense, NaN unless optimal.
    pub objective: f64,
    pub x: Vec<f64>,
    pub row_activity: Vec<f64>,
    pub row_duals: Vec<f64>,
    pub reduced_costs: Vec<f64>,
    pub iterations: usize,
    /// Optimal basis, for warm starts after bound changes or added columns' removal.
    pub basis: Option<Basis>,
}

/// Tolerances and limits of [`SimplexSolver`]. Tolerances apply to the scaled problem.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LpSettings {
    pub primal_tol: f64,
    pub dual_tol: f64,
    /// Iteration cap; None means `100 (m + n) + 1000`.
    pub max_iterations: Option<usize>,
    /// Most pivots between basis refactorizations. The solver refactorizes sooner when the
    /// non-zeros that updates added to the factors cost more than a rebuild.
    pub refactor_interval: usize,
}

impl Default for LpSettings {
    fn default() -> Self {
        Self {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            max_iterations: None,
            refactor_interval: 500,
        }
    }
}

impl LpSettings {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        for (name, v) in [("primal_tol", self.primal_tol), ("dual_tol", self.dual_tol)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be finite and > 0; got {v}"
                )));
            }
        }
        if self.max_iterations == Some(0) {
            return Err(MineplanningError::InvalidInput(
                "max_iterations must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Revised dual simplex solver.
///
/// Rows and columns are equilibrated by powers of two. The basis has a sparse LU
/// factorization (singletons first, then Markowitz order, threshold pivoting at 0.1) kept
/// current by Forrest-Tomlin updates. It is rebuilt after `refactor_interval` updates, when
/// the non-zeros the updates added have cost more than a rebuild, or when the
/// residual `||B alpha - a_q||_inf` of an entering column exceeds `1e-8` (relative to the
/// column). Solves with the factors and the pivot row follow the non-zeros of their result.
/// Pricing is dual steepest edge, from unit weights on a caller's basis, and the entering
/// column comes from a bound-flipping (long-step) ratio test with a Harris two-pass choice
/// among the remaining breakpoints. A reduced cost that the Harris test leaves on the wrong
/// side of zero is moved to zero by shifting its cost, so the duals always belong to the
/// working costs. After 50 pivots without a new highest dual objective the non-basic costs
/// get a deterministic perturbation. At the optimum of the working costs the model's costs
/// come back and the iterations go on from there. After ten perturbations and returns the
/// ratio test turns exact, without shifts, and Bland's rule takes over any further stall.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimplexSolver {
    pub settings: LpSettings,
}

/// Result of a fast strong-branching probe.
pub(crate) struct ProbeResult {
    pub(crate) status: LpStatus,
    /// Exact LP objective when `Optimal`, or a proven dual bound in the model's sense when
    /// `IterationLimit` (None if no finite dual bound is available).
    pub(crate) objective_or_bound: Option<f64>,
    pub(crate) iterations: usize,
}

impl SimplexSolver {
    pub fn new(settings: LpSettings) -> Self {
        Self { settings }
    }

    /// Cold solve from the all-logical basis.
    pub fn solve(&self, model: &LpModel) -> Result<LpSolution, MineplanningError> {
        self.solve_with(model, None, None)
    }

    /// Solve starting from `basis`, typically the optimal basis of a model that differs
    /// only in bounds or objective.
    pub fn solve_warm(
        &self,
        model: &LpModel,
        basis: &Basis,
    ) -> Result<LpSolution, MineplanningError> {
        self.solve_with(model, None, Some(basis))
    }

    /// Solve with column bounds replaced by `bounds` (`(lower, upper)`, one entry per column)
    /// and an optional starting basis.
    pub fn solve_with(
        &self,
        model: &LpModel,
        bounds: Option<(&[f64], &[f64])>,
        basis: Option<&Basis>,
    ) -> Result<LpSolution, MineplanningError> {
        let m = model.num_rows();
        let nonzeros = model.cols.iter().map(Vec::len).sum();
        stats::begin(model.num_rows(), model.num_cols(), nonzeros);
        let refactorizations = stats::get(Counter::LpRefactorizations);
        let clock = Instant::now();
        let warm = basis.map(|b| WarmStart {
            basis: b.clone(),
            weights: vec![1.0; m],
            factor: None,
        });
        let out = self
            .solve_node(model, &ScaledLp::new(model), bounds, warm.as_ref())
            .map(|(mut sol, end)| {
                sol.basis = end.map(|w| w.basis);
                sol
            });
        if let Ok(sol) = &out {
            stats::record(|| stats::SolveLog {
                kind: "lp",
                rows: model.num_rows(),
                cols: model.num_cols(),
                nonzeros,
                integers: 0,
                presolved_rows: 0,
                presolved_cols: 0,
                warm_start: basis.is_some(),
                iterations: sol.iterations as u64,
                refactorizations: stats::get(Counter::LpRefactorizations) - refactorizations,
                nodes: 0,
                incumbents: 0,
                last_incumbent_node: 0,
                seconds: clock.elapsed().as_secs_f64(),
                status: sol.status.as_str(),
            });
        }
        out
    }

    /// [`Self::solve_with`] on a model scaled before, without the top-level solve log: the
    /// node LPs of branch and bound. The optimal basis comes back in the [`WarmStart`], not
    /// in the solution.
    pub(crate) fn solve_node(
        &self,
        model: &LpModel,
        lp: &ScaledLp,
        bounds: Option<(&[f64], &[f64])>,
        warm: Option<&WarmStart>,
    ) -> Result<(LpSolution, Option<WarmStart>), MineplanningError> {
        let mut laps = Laps::new();
        #[cfg(target_arch = "x86_64")]
        let t0 = stats::read_tick();
        #[cfg(not(target_arch = "x86_64"))]
        let t0 = Instant::now();
        let out = self.solve_inner(model, lp, bounds, warm, &mut laps);
        laps.count(Counter::LpSolves);
        #[cfg(target_arch = "x86_64")]
        laps.add_ticks(Counter::LpNs, stats::read_tick().wrapping_sub(t0));
        #[cfg(not(target_arch = "x86_64"))]
        laps.add(Counter::LpNs, t0.elapsed().as_nanos() as u64);
        out
    }

    /// Fast strong-branching probe: reuses a thread-local workspace, avoids cloning the
    /// parent's `BasisFactor` unless at least one pivot occurs, skips building `LpSolution`
    /// and `WarmStart`, and returns a valid proven dual bound on `IterationLimit`.
    pub(crate) fn solve_dual_bound_probe(
        &self,
        model: &LpModel,
        lp: &ScaledLp,
        bounds: (&[f64], &[f64]),
        col_override: (usize, f64, f64),
        warm: Option<&WarmStart>,
    ) -> Result<ProbeResult, MineplanningError> {
        let mut laps = Laps::new();
        #[cfg(target_arch = "x86_64")]
        let t0 = stats::read_tick();
        #[cfg(not(target_arch = "x86_64"))]
        let t0 = Instant::now();
        let out = self.solve_probe_inner(model, lp, bounds, col_override, warm, &mut laps);
        laps.count(Counter::LpSolves);
        #[cfg(target_arch = "x86_64")]
        laps.add_ticks(Counter::LpNs, stats::read_tick().wrapping_sub(t0));
        #[cfg(not(target_arch = "x86_64"))]
        laps.add(Counter::LpNs, t0.elapsed().as_nanos() as u64);
        out
    }

    fn solve_probe_inner(
        &self,
        model: &LpModel,
        lp: &ScaledLp,
        bounds: (&[f64], &[f64]),
        col_override: (usize, f64, f64),
        warm: Option<&WarmStart>,
        laps: &mut Laps,
    ) -> Result<ProbeResult, MineplanningError> {
        let (col_lo, col_up) = bounds;
        let (ov_j, ov_lo, ov_up) = col_override;
        if ov_lo > ov_up {
            return Ok(ProbeResult {
                status: LpStatus::Infeasible,
                objective_or_bound: None,
                iterations: 0,
            });
        }
        let n = model.num_cols();
        let m = model.num_rows();
        let max_iter = self.settings.max_iterations.unwrap_or(100 * (m + n) + 1000);
        PROBE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut work = Work::from_scratch(
                &mut scratch,
                model,
                lp,
                col_lo,
                col_up,
                Some(col_override),
                &self.settings,
            );
            laps.lap(Counter::LpSetupNs);
            let (status, iterations) = work.run(warm, max_iter, laps)?;
            let objective_or_bound = match status {
                LpStatus::Optimal => Some(work.objective_only()),
                LpStatus::IterationLimit => work.dual_bound_in_model_sense(),
                _ => None,
            };
            let _ = ov_j;
            Ok(ProbeResult {
                status,
                objective_or_bound,
                iterations,
            })
        })
    }

    fn solve_inner(
        &self,
        model: &LpModel,
        lp: &ScaledLp,
        bounds: Option<(&[f64], &[f64])>,
        warm: Option<&WarmStart>,
        laps: &mut Laps,
    ) -> Result<(LpSolution, Option<WarmStart>), MineplanningError> {
        self.settings.validate()?;
        let n = model.num_cols();
        let m = model.num_rows();
        let (col_lo, col_up) = match bounds {
            Some((lo, up)) => {
                if lo.len() != n || up.len() != n {
                    return Err(MineplanningError::InvalidInput(format!(
                        "bound overrides need {n} entries; got {} and {}",
                        lo.len(),
                        up.len()
                    )));
                }
                (lo, up)
            }
            None => (model.col_lower.as_slice(), model.col_upper.as_slice()),
        };
        for j in 0..n {
            if col_lo[j].is_nan()
                || col_up[j].is_nan()
                || col_lo[j] == f64::INFINITY
                || col_up[j] == f64::NEG_INFINITY
            {
                return Err(MineplanningError::InvalidInput(format!(
                    "column {j} bounds must be non-NaN with lower < +inf and upper > -inf; got [{}, {}]",
                    col_lo[j], col_up[j]
                )));
            }
            if col_lo[j] > col_up[j] {
                return Ok((not_optimal(LpStatus::Infeasible, 0), None));
            }
        }
        if let Some(WarmStart { basis: b, .. }) = warm {
            if b.status.len() != n + m {
                return Err(MineplanningError::InvalidInput(format!(
                    "a basis for this model has {} entries; got {}",
                    n + m,
                    b.status.len()
                )));
            }
            let basic = b.status.iter().filter(|s| **s == VarStatus::Basic).count();
            if basic != m {
                return Err(MineplanningError::InvalidInput(format!(
                    "a basis for this model has {m} basic entries; got {basic}"
                )));
            }
        }
        let mut scratch = SimplexScratch::default();
        let mut work = Work::from_scratch(
            &mut scratch,
            model,
            lp,
            col_lo,
            col_up,
            None,
            &self.settings,
        );
        laps.lap(Counter::LpSetupNs);
        let max_iter = self.settings.max_iterations.unwrap_or(100 * (m + n) + 1000);
        let (status, iterations) = work.run(warm, max_iter, laps)?;
        if status != LpStatus::Optimal {
            return Ok((not_optimal(status, iterations), None));
        }
        let sol = work.solution(iterations);
        let end = work.warm_start();
        Ok((sol, Some(end)))
    }
}

thread_local! {
    static PROBE_SCRATCH: RefCell<SimplexScratch> = RefCell::new(SimplexScratch::default());
}

fn not_optimal(status: LpStatus, iterations: usize) -> LpSolution {
    LpSolution {
        status,
        objective: f64::NAN,
        x: Vec::new(),
        row_activity: Vec::new(),
        row_duals: Vec::new(),
        reduced_costs: Vec::new(),
        iterations,
        basis: None,
    }
}

/// Powers of two that bring the matrix entries near one: alternating row and column
/// geometric-mean passes.
fn scale_factors(m: usize, cols: &[Vec<(usize, f64)>]) -> (Vec<f64>, Vec<f64>) {
    let mut r = vec![1.0_f64; m];
    let mut s = vec![1.0_f64; cols.len()];
    let pow2 = |lo: f64, hi: f64| -> f64 {
        if lo.is_finite() && hi > 0.0 {
            (-(0.5 * (lo.log2() + hi.log2())).round()).exp2()
        } else {
            1.0
        }
    };
    for _ in 0..4 {
        let mut lo = vec![f64::INFINITY; m];
        let mut hi = vec![0.0_f64; m];
        for (j, col) in cols.iter().enumerate() {
            for &(i, v) in col {
                let a = (v * s[j]).abs();
                lo[i] = lo[i].min(a);
                hi[i] = hi[i].max(a);
            }
        }
        for i in 0..m {
            r[i] = pow2(lo[i], hi[i]);
        }
        for (j, col) in cols.iter().enumerate() {
            let mut clo = f64::INFINITY;
            let mut chi = 0.0_f64;
            for &(i, v) in col {
                let a = (v * r[i]).abs();
                clo = clo.min(a);
                chi = chi.max(a);
            }
            s[j] = pow2(clo, chi);
        }
    }
    (r, s)
}

/// A model in the scaled form the simplex works on. Columns `0..n` are the model's in SoA
/// `(u32, f64)` format, and column `n + i` is the logical of row `i`, represented implicitly
/// as `(i, -1)`. A solve only reads it, so branch and bound scales once and solves every node
/// on the same copy.
pub(crate) struct ScaledLp {
    n: usize,
    m: usize,
    /// Structural column `j` (`0..n`) holds `col_idx[col_start[j]..col_start[j + 1]]` and
    /// `col_val[col_start[j]..col_start[j + 1]]`.
    col_start: Vec<usize>,
    col_idx: Vec<u32>,
    col_val: Vec<f64>,
    /// The same matrix by rows: row `i` holds `row_idx[row_start[i]..row_start[i + 1]]` and
    /// `row_val[...]`, its logical column `n + i` included.
    row_start: Vec<usize>,
    row_idx: Vec<u32>,
    row_val: Vec<f64>,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    cost: Vec<f64>,
}

impl ScaledLp {
    pub(crate) fn new(model: &LpModel) -> Self {
        let clock = Instant::now();
        let (n, m) = (model.num_cols(), model.num_rows());
        let (row_scale, col_scale) = scale_factors(m, &model.cols);
        let sign = model.sense.sign();
        let nnz: usize = model.cols.iter().map(Vec::len).sum();
        let mut col_start = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut col_val = Vec::with_capacity(nnz);
        let mut cost = vec![0.0; n + m];
        col_start.push(0);
        for (j, col) in model.cols.iter().enumerate() {
            let cs = col_scale[j];
            for &(i, v) in col {
                col_idx.push(i as u32);
                col_val.push(v * row_scale[i] * cs);
            }
            col_start.push(col_idx.len());
            cost[j] = sign * model.obj[j] * cs;
        }
        let (row_start, row_idx, row_val) = transpose_csc_soa(m, n + m, |j| {
            if j < n {
                ColRef::Slice(
                    &col_idx[col_start[j]..col_start[j + 1]],
                    &col_val[col_start[j]..col_start[j + 1]],
                )
            } else {
                ColRef::Logical(j - n)
            }
        });
        let ns = clock.elapsed().as_nanos() as u64;
        stats::add(Counter::LpSetupNs, ns);
        stats::add(Counter::LpNs, ns);
        Self {
            n,
            m,
            col_start,
            col_idx,
            col_val,
            row_start,
            row_idx,
            row_val,
            row_scale,
            col_scale,
            cost,
        }
    }

    /// Incrementally appends newly added rows (from `self.m..model.num_rows()`) without
    /// re-equilibrating existing rows/columns or re-transposing the matrix.
    pub(crate) fn append_rows(&mut self, model: &LpModel, added_rows: &[Vec<(usize, f64)>]) {
        let old_m = self.m;
        let new_m = model.num_rows();
        debug_assert_eq!(old_m + added_rows.len(), new_m);
        if added_rows.is_empty() {
            return;
        }
        let clock = Instant::now();
        let n = self.n;
        self.row_scale.reserve(added_rows.len());
        self.cost.resize(n + new_m, 0.0);
        for (offset, entries) in added_rows.iter().enumerate() {
            let i = old_m + offset;
            let mut lo = f64::INFINITY;
            let mut hi = 0.0_f64;
            for &(j, v) in entries {
                let a = (v * self.col_scale[j]).abs();
                if a > 0.0 {
                    lo = lo.min(a);
                    hi = hi.max(a);
                }
            }
            let rs = if lo.is_finite() && hi > 0.0 {
                (-(0.5 * (lo.log2() + hi.log2())).round()).exp2()
            } else {
                1.0
            };
            self.row_scale.push(rs);
            for &(j, v) in entries {
                if v != 0.0 {
                    self.row_idx.push(j as u32);
                    self.row_val.push(v * rs * self.col_scale[j]);
                }
            }
            self.row_idx.push((n + i) as u32);
            self.row_val.push(-1.0);
            self.row_start.push(self.row_idx.len());
        }
        // Rebuild CSC from `model.cols` using the existing column scales and updated row scales.
        self.col_start.clear();
        self.col_idx.clear();
        self.col_val.clear();
        self.col_start.push(0);
        for (j, col) in model.cols.iter().enumerate() {
            let cs = self.col_scale[j];
            for &(i, v) in col {
                self.col_idx.push(i as u32);
                self.col_val.push(v * self.row_scale[i] * cs);
            }
            self.col_start.push(self.col_idx.len());
        }
        self.m = new_m;
        let ns = clock.elapsed().as_nanos() as u64;
        stats::add(Counter::LpSetupNs, ns);
        stats::add(Counter::LpNs, ns);
    }

    #[inline]
    fn col_ref(&self, j: usize) -> ColRef<'_> {
        if j >= self.n {
            ColRef::Logical(j - self.n)
        } else {
            let s = self.col_start[j];
            let e = self.col_start[j + 1];
            ColRef::Slice(&self.col_idx[s..e], &self.col_val[s..e])
        }
    }

    #[inline]
    fn col_norm(&self, j: usize) -> f64 {
        if j >= self.n {
            1.0
        } else {
            self.col_val[self.col_start[j]..self.col_start[j + 1]]
                .iter()
                .fold(1.0_f64, |a, &v| a.max(v.abs()))
        }
    }

    #[inline]
    fn nnz_total(&self) -> usize {
        self.col_val.len() + self.m
    }

    /// `a_j^T y`.
    #[inline]
    fn dot_col(&self, j: usize, y: &[f64]) -> f64 {
        if j >= self.n {
            return -y[j - self.n];
        }
        let s = self.col_start[j];
        let e = self.col_start[j + 1];
        let mut acc = 0.0;
        for (&i, &v) in self.col_idx[s..e].iter().zip(&self.col_val[s..e]) {
            acc += v * y[i as usize];
        }
        acc
    }
}

/// Where a node LP starts: an optimal basis of the same [`ScaledLp`] under other bounds and
/// its dual steepest-edge weights, one per basic variable by increasing index. Weights only
/// rank the leaving rows, so inexact ones change the path and not the optimum.
pub(crate) struct WarmStart {
    pub(crate) basis: Basis,
    /// Single precision, because branch and bound keeps one set per open node.
    pub(crate) weights: Vec<f32>,
    /// Factors of the basis, its positions by increasing variable index.
    pub(crate) factor: Option<BasisFactor>,
}

/// Lazily cloned basis factorization: borrowed from `WarmStart` until the first update.
enum FactorSlot<'w> {
    None,
    Borrowed(&'w BasisFactor),
    Owned(Box<BasisFactor>),
}

impl<'w> FactorSlot<'w> {
    #[inline]
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    fn as_ref(&self) -> &BasisFactor {
        match self {
            Self::Borrowed(f) => f,
            Self::Owned(f) => f,
            Self::None => panic!("factorized"),
        }
    }

    #[inline]
    fn make_mut(&mut self) -> &mut BasisFactor {
        if let Self::Borrowed(f) = *self {
            *self = Self::Owned(Box::new(f.clone()));
        }
        match self {
            Self::Owned(f) => f,
            _ => panic!("factorized"),
        }
    }

    fn into_owned(self) -> Option<BasisFactor> {
        match self {
            Self::None => None,
            Self::Borrowed(f) => Some(f.clone()),
            Self::Owned(f) => Some(*f),
        }
    }
}

/// Reusable workspace buffers for a simplex solve, eliminating per-solve allocations in
/// strong-branching probes.
struct SimplexScratch {
    cost: Vec<f64>,
    gamma: Vec<f64>,
    lo: Vec<f64>,
    up: Vec<f64>,
    x: Vec<f64>,
    d: Vec<f64>,
    status: Vec<VarStatus>,
    artificial: Vec<bool>,
    basis: Vec<usize>,
    score: Vec<f64>,
    infeas_list: Vec<u32>,
    infeas_pos: Vec<u32>,
    alpha_r: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
    cands: Vec<(usize, f64, f64, f64)>,
    flips: Vec<usize>,
    rho: SparseVec,
    alpha_q: SparseVec,
    tau: SparseVec,
    delta: SparseVec,
    scratch: SparseVec,
}

impl Default for SimplexScratch {
    fn default() -> Self {
        Self {
            cost: Vec::new(),
            gamma: Vec::new(),
            lo: Vec::new(),
            up: Vec::new(),
            x: Vec::new(),
            d: Vec::new(),
            status: Vec::new(),
            artificial: Vec::new(),
            basis: Vec::new(),
            score: Vec::new(),
            infeas_list: Vec::new(),
            infeas_pos: Vec::new(),
            alpha_r: Vec::new(),
            seen: Vec::new(),
            touched: Vec::new(),
            cands: Vec::new(),
            flips: Vec::new(),
            rho: SparseVec::new(0),
            alpha_q: SparseVec::new(0),
            tau: SparseVec::new(0),
            delta: SparseVec::new(0),
            scratch: SparseVec::new(0),
        }
    }
}

const NONE_U32: u32 = u32::MAX;

struct Work<'a, 's, 'w> {
    model: &'a LpModel,
    lp: &'a ScaledLp,
    m: usize,
    n: usize,
    s: &'s mut SimplexScratch,
    factor: FactorSlot<'w>,
    big: f64,
    tol_p: f64,
    tol_d: f64,
    refactor_interval: usize,
    max_rounds: usize,
}

const PIVOT_TOL: f64 = 1e-9;
/// Refactorize when `||B alpha - a_q||_inf` exceeds this times `max(1, ||a_q||_inf)`.
const RESIDUAL_TOL: f64 = 1e-8;
/// Refactorize once the solves have read this many times more update non-zeros than the
/// matrix and the factors hold, which is about what a rebuild costs. Counted, not timed.
const REFACTOR_DRAG: usize = 4;
/// Numerical guard: dual steepest-edge weights never drop below this.
const GAMMA_FLOOR: f64 = 1e-6;
/// Pivots without a new highest dual objective before the costs are perturbed.
const STALL_PIVOTS: usize = 50;
/// Perturbations and returns to the model's costs of one solve before the ratio test turns
/// exact, which needs no shifts, and Bland's rule takes over the stalls.
const MAX_ROUNDS: usize = 10;
/// Reduced costs this close to zero, relative to the cost, are rounding and need no shift.
const SHIFT_MIN: f64 = 1e-13;
/// Scale of the lexicographic cost perturbation in the scaled problem.
const PERTURBATION: f64 = 1e-7;

#[inline]
fn cand_lt(a: &(usize, f64, f64, f64), b: &(usize, f64, f64, f64)) -> bool {
    match a.2.total_cmp(&b.2) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => a.0 < b.0,
    }
}

fn sift_down(heap: &mut [(usize, f64, f64, f64)], mut pos: usize) {
    let len = heap.len();
    loop {
        let left = 2 * pos + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let smallest = if right < len && cand_lt(&heap[right], &heap[left]) {
            right
        } else {
            left
        };
        if cand_lt(&heap[smallest], &heap[pos]) {
            heap.swap(pos, smallest);
            pos = smallest;
        } else {
            break;
        }
    }
}

fn choose_leaving_dense_scalar(score: &[f64], basis: &[usize]) -> Option<usize> {
    let mut best_score = 0.0_f64;
    let mut best_r = usize::MAX;
    let mut best_basis = usize::MAX;
    for (r, &s) in score.iter().enumerate() {
        if s > 0.0 && (s > best_score || (s == best_score && basis[r] < best_basis)) {
            best_score = s;
            best_r = r;
            best_basis = basis[r];
        }
    }
    (best_r != usize::MAX).then_some(best_r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn choose_leaving_dense_avx2(score: &[f64], basis: &[usize]) -> Option<usize> {
    use core::arch::x86_64::*;
    let m = score.len();
    let mut best_score = 0.0_f64;
    let mut best_r = usize::MAX;
    let mut best_basis = usize::MAX;
    // Smallest positive f64 (subnormal 5e-324): excludes 0.0 while catching every positive score.
    let mut thresh = _mm256_set1_pd(f64::from_bits(1));
    let mut i = 0usize;
    let ptr = score.as_ptr();
    while i + 8 <= m {
        let v0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let v1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v0, thresh));
        let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v1, thresh));
        let mut mask = (m0 as u32) | ((m1 as u32) << 4);
        if mask != 0 {
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let r = i + lane;
                let s = score[r];
                if s > best_score || (s == best_score && basis[r] < best_basis) {
                    best_score = s;
                    best_r = r;
                    best_basis = basis[r];
                }
            }
            thresh = _mm256_set1_pd(best_score);
        }
        i += 8;
    }
    while i < m {
        let s = score[i];
        if s > 0.0 && (s > best_score || (s == best_score && basis[i] < best_basis)) {
            best_score = s;
            best_r = i;
            best_basis = basis[i];
        }
        i += 1;
    }
    (best_r != usize::MAX).then_some(best_r)
}

#[inline]
fn choose_leaving_dense(score: &[f64], basis: &[usize]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA verified by runtime feature detection.
            return unsafe { choose_leaving_dense_avx2(score, basis) };
        }
    }
    choose_leaving_dense_scalar(score, basis)
}

impl<'a, 's, 'w> Work<'a, 's, 'w> {
    fn from_scratch(
        s: &'s mut SimplexScratch,
        model: &'a LpModel,
        lp: &'a ScaledLp,
        col_lo: &[f64],
        col_up: &[f64],
        col_override: Option<(usize, f64, f64)>,
        settings: &LpSettings,
    ) -> Self {
        let n = model.num_cols();
        let m = model.num_rows();
        let nm = n + m;
        // Clean any leftover touched entries from an earlier solve that returned Err.
        for j in s.touched.drain(..) {
            if j < s.alpha_r.len() {
                s.alpha_r[j] = 0.0;
                s.seen[j] = false;
            }
        }
        s.cost.clear();
        s.cost.extend_from_slice(&lp.cost);
        s.gamma.resize(m, 1.0);
        s.lo.resize(nm, 0.0);
        s.up.resize(nm, 0.0);
        for j in 0..n {
            let inv_cs = 1.0 / lp.col_scale[j];
            s.lo[j] = col_lo[j] * inv_cs;
            s.up[j] = col_up[j] * inv_cs;
        }
        if let Some((j, lo_j, up_j)) = col_override {
            let inv_cs = 1.0 / lp.col_scale[j];
            s.lo[j] = lo_j * inv_cs;
            s.up[j] = up_j * inv_cs;
        }
        for i in 0..m {
            s.lo[n + i] = model.row_lower[i] * lp.row_scale[i];
            s.up[n + i] = model.row_upper[i] * lp.row_scale[i];
        }
        s.x.resize(nm, 0.0);
        s.x.fill(0.0);
        s.d.resize(nm, 0.0);
        s.d.fill(0.0);
        s.status.resize(nm, VarStatus::AtLower);
        s.artificial.resize(nm, false);
        s.artificial.fill(false);
        s.basis.clear();
        s.basis.reserve(m.saturating_sub(s.basis.capacity()));
        s.score.resize(m, 0.0);
        s.score.fill(0.0);
        s.infeas_list.clear();
        s.infeas_pos.resize(m, NONE_U32);
        s.infeas_pos.fill(NONE_U32);
        if s.alpha_r.len() != nm {
            s.alpha_r.resize(nm, 0.0);
            s.alpha_r.fill(0.0);
            s.seen.resize(nm, false);
            s.seen.fill(false);
        }
        s.cands.clear();
        s.flips.clear();
        s.rho.resize_zeroed(m);
        s.alpha_q.resize_zeroed(m);
        s.tau.resize_zeroed(m);
        s.delta.resize_zeroed(m);
        s.scratch.resize_zeroed(m);
        Self {
            model,
            lp,
            m,
            n,
            s,
            factor: FactorSlot::None,
            big: 1e6,
            tol_p: settings.primal_tol,
            tol_d: settings.dual_tol,
            refactor_interval: settings.refactor_interval.max(1),
            max_rounds: MAX_ROUNDS,
        }
    }

    fn clamp_art_bounds(&self, j: usize) -> f64 {
        match self.s.status[j] {
            VarStatus::AtLower => (-self.big).min(self.s.up[j]),
            _ => self.big.max(self.s.lo[j]),
        }
    }

    /// Places non-basic `j` at the dual-feasible side for reduced cost `dj`.
    fn place(&mut self, j: usize, dj: f64) {
        let (lo, up) = (self.s.lo[j], self.s.up[j]);
        self.s.artificial[j] = false;
        if lo == up {
            self.s.status[j] = VarStatus::AtLower;
            self.s.x[j] = lo;
        } else if dj > self.tol_d {
            self.s.status[j] = VarStatus::AtLower;
            if lo.is_finite() {
                self.s.x[j] = lo;
            } else {
                self.s.artificial[j] = true;
                self.s.x[j] = self.clamp_art_bounds(j);
            }
        } else if dj < -self.tol_d {
            self.s.status[j] = VarStatus::AtUpper;
            if up.is_finite() {
                self.s.x[j] = up;
            } else {
                self.s.artificial[j] = true;
                self.s.x[j] = self.clamp_art_bounds(j);
            }
        } else if lo.is_finite() {
            self.s.status[j] = VarStatus::AtLower;
            self.s.x[j] = lo;
        } else if up.is_finite() {
            self.s.status[j] = VarStatus::AtUpper;
            self.s.x[j] = up;
        } else {
            self.s.status[j] = VarStatus::Free;
            self.s.x[j] = 0.0;
        }
    }

    fn init_basis(&mut self, warm: Option<&WarmStart>) {
        let (n, m) = (self.n, self.m);
        self.s.basis.clear();
        match warm {
            Some(start) => {
                for (dst, &g) in self.s.gamma.iter_mut().zip(&start.weights) {
                    *dst = f64::from(g);
                }
                for j in 0..n + m {
                    match start.basis.status[j] {
                        VarStatus::Basic => {
                            self.s.status[j] = VarStatus::Basic;
                            self.s.artificial[j] = false;
                            self.s.basis.push(j);
                        }
                        VarStatus::AtLower => self.place(j, 1.0),
                        VarStatus::AtUpper => self.place(j, -1.0),
                        VarStatus::Free => self.place(j, 0.0),
                    }
                }
            }
            None => {
                self.s.gamma.fill(1.0);
                for j in 0..n {
                    let cj = self.s.cost[j];
                    self.place(j, cj);
                }
                for i in 0..m {
                    self.s.status[n + i] = VarStatus::Basic;
                    self.s.artificial[n + i] = false;
                    self.s.basis.push(n + i);
                }
            }
        }
    }

    /// Factorizes the basis, swapping dependent columns for logicals of unclaimed rows.
    fn refactor(&mut self, laps: &mut Laps) -> Result<(), MineplanningError> {
        laps.count(Counter::LpRefactorizations);
        for _ in 0..3 {
            let columns: Vec<ColRef<'_>> =
                self.s.basis.iter().map(|&j| self.lp.col_ref(j)).collect();
            #[cfg(target_arch = "x86_64")]
            let t0 = stats::read_tick();
            #[cfg(not(target_arch = "x86_64"))]
            let t0 = Instant::now();
            let factored = BasisFactor::factor(self.m, &columns);
            #[cfg(target_arch = "x86_64")]
            laps.add_ticks(Counter::LpFactorNs, stats::read_tick().wrapping_sub(t0));
            #[cfg(not(target_arch = "x86_64"))]
            laps.add(Counter::LpFactorNs, t0.elapsed().as_nanos() as u64);
            match factored {
                Ok(f) => {
                    let basis_nonzeros: usize = columns
                        .iter()
                        .map(|c| match c {
                            ColRef::Slice(idx, _) => idx.len(),
                            ColRef::Logical(_) => 1,
                        })
                        .sum();
                    laps.add(Counter::LpBasisNonzeros, basis_nonzeros as u64);
                    laps.add(Counter::LpFactorNonzeros, f.nnz() as u64);
                    self.factor = FactorSlot::Owned(Box::new(f));
                    return Ok(());
                }
                Err(def) => {
                    for (&k, &row) in def.positions.iter().zip(def.free_rows.iter()) {
                        let out = self.s.basis[k];
                        let logical = self.n + row;
                        let dout = self.s.d[out];
                        self.place(out, dout);
                        // The logical may already be non-basic elsewhere; it becomes basic here.
                        self.s.status[logical] = VarStatus::Basic;
                        self.s.artificial[logical] = false;
                        self.s.basis[k] = logical;
                        self.s.gamma[k] = 1.0;
                    }
                }
            }
        }
        Err(MineplanningError::SolverError {
            solver: "simplex",
            message: "the basis stayed singular after repair".into(),
        })
    }

    fn refresh_basis(
        &mut self,
        fresh: &mut bool,
        laps: &mut Laps,
    ) -> Result<(), MineplanningError> {
        self.refactor(laps)?;
        self.recompute();
        *fresh = true;
        laps.lap(Counter::LpRefactorNs);
        Ok(())
    }

    #[inline]
    fn ftran_col_into_alpha_q(&mut self, j: usize) {
        self.s.alpha_q.clear();
        if j >= self.n {
            self.s.alpha_q.add(j - self.n, -1.0);
        } else {
            let s = self.lp.col_start[j];
            let e = self.lp.col_start[j + 1];
            for (&i, &v) in self.lp.col_idx[s..e].iter().zip(&self.lp.col_val[s..e]) {
                self.s.alpha_q.add(i as usize, v);
            }
        }
        self.factor.as_ref().ftran(&mut self.s.alpha_q);
    }

    /// Computes `y = B^{-T} c_B` into `self.s.scratch` (zero allocations).
    fn compute_duals_into_scratch(&mut self) {
        self.s.scratch.clear();
        for (k, &j) in self.s.basis.iter().enumerate() {
            let cj = self.s.cost[j];
            if cj != 0.0 {
                self.s.scratch.add(k, cj);
            }
        }
        self.factor.as_ref().btran(&mut self.s.scratch);
    }

    /// Recomputes duals, repairs dual infeasibilities, then recomputes basic values.
    fn recompute(&mut self) {
        let nm = self.n + self.m;
        self.compute_duals_into_scratch();
        for j in 0..nm {
            if self.s.status[j] == VarStatus::Basic {
                self.s.d[j] = 0.0;
                continue;
            }
            let dj = self.s.cost[j] - self.lp.dot_col(j, &self.s.scratch.v);
            self.s.d[j] = dj;
            let wrong = match self.s.status[j] {
                VarStatus::AtLower => dj < -self.tol_d && self.s.lo[j] != self.s.up[j],
                VarStatus::AtUpper => dj > self.tol_d && self.s.lo[j] != self.s.up[j],
                VarStatus::Free => dj.abs() > self.tol_d,
                VarStatus::Basic => false,
            };
            if wrong {
                self.place(j, dj);
            }
        }
        self.recompute_primal();
    }

    fn recompute_primal(&mut self) {
        let (n, m) = (self.n, self.m);
        self.s.scratch.clear();
        for j in 0..n {
            if self.s.status[j] == VarStatus::Basic {
                continue;
            }
            let xj = self.s.x[j];
            if xj == 0.0 {
                continue;
            }
            let st = self.lp.col_start[j];
            let en = self.lp.col_start[j + 1];
            for (&i, &v) in self.lp.col_idx[st..en].iter().zip(&self.lp.col_val[st..en]) {
                self.s.scratch.add(i as usize, -v * xj);
            }
        }
        for i in 0..m {
            let j = n + i;
            if self.s.status[j] == VarStatus::Basic {
                continue;
            }
            let xj = self.s.x[j];
            if xj != 0.0 {
                // Logical column has entry (i, -1.0), so -(-1.0) * xj = +xj.
                self.s.scratch.add(i, xj);
            }
        }
        self.factor.as_ref().ftran(&mut self.s.scratch);
        for k in 0..m {
            let val = self.s.scratch.v[k];
            self.set_basic(k, val);
        }
    }

    /// Gives the basic variable at position `k` the value `x`, scores it, and maintains
    /// the $O(1)$ swap-remove infeasible-row list.
    #[inline]
    fn set_basic(&mut self, k: usize, x: f64) {
        let j = self.s.basis[k];
        self.s.x[j] = x;
        let lo = self.s.lo[j];
        let up = self.s.up[j];
        let by = if x < lo - self.tol_p {
            lo - x
        } else if x > up + self.tol_p {
            x - up
        } else {
            0.0
        };
        let sc = by * by / self.s.gamma[k];
        self.s.score[k] = sc;
        let pos = self.s.infeas_pos[k];
        if sc > 0.0 {
            if pos == NONE_U32 {
                self.s.infeas_pos[k] = self.s.infeas_list.len() as u32;
                self.s.infeas_list.push(k as u32);
            }
        } else if pos != NONE_U32 {
            let last = self.s.infeas_list.pop().unwrap();
            let p = pos as usize;
            if p < self.s.infeas_list.len() {
                self.s.infeas_list[p] = last;
                self.s.infeas_pos[last as usize] = pos;
            }
            self.s.infeas_pos[k] = NONE_U32;
        }
    }

    /// Moves the basic values by `-step * alpha` (where `alpha` is `self.s.delta` or `alpha_q`).
    fn move_basics_delta(&mut self, step: f64) {
        let len = self.s.delta.nz.len();
        for idx in 0..len {
            let k = self.s.delta.nz[idx];
            let val = self.s.x[self.s.basis[k]] - step * self.s.delta.v[k];
            self.set_basic(k, val);
        }
    }

    fn move_basics_alpha_q(&mut self, step: f64) {
        let len = self.s.alpha_q.nz.len();
        for idx in 0..len {
            let k = self.s.alpha_q.nz[idx];
            let val = self.s.x[self.s.basis[k]] - step * self.s.alpha_q.v[k];
            self.set_basic(k, val);
        }
    }

    /// Leaving row by dual steepest edge: the largest score, ties to the smaller variable
    /// index; under Bland's rule the smallest infeasible variable index.
    fn choose_leaving(&self, bland: bool) -> Option<usize> {
        if self.s.infeas_list.is_empty() {
            return None;
        }
        if bland {
            let mut best_r = usize::MAX;
            let mut best_b = usize::MAX;
            for &r32 in &self.s.infeas_list {
                let r = r32 as usize;
                let b = self.s.basis[r];
                if b < best_b {
                    best_b = b;
                    best_r = r;
                }
            }
            return (best_r != usize::MAX).then_some(best_r);
        }
        if self.s.infeas_list.len() * 8 <= self.m {
            let mut best_score = 0.0_f64;
            let mut best_r = usize::MAX;
            let mut best_b = usize::MAX;
            for &r32 in &self.s.infeas_list {
                let r = r32 as usize;
                let sc = self.s.score[r];
                if sc > best_score || (sc == best_score && self.s.basis[r] < best_b) {
                    best_score = sc;
                    best_r = r;
                    best_b = self.s.basis[r];
                }
            }
            return (best_r != usize::MAX).then_some(best_r);
        }
        choose_leaving_dense(&self.s.score, &self.s.basis)
    }

    /// `||B alpha_q - a_q||_inf` for the basis columns and entering column `a_q`, using
    /// `self.s.delta` as workspace.
    fn residual_alpha_q(&mut self, q: usize) -> f64 {
        let n = self.n;
        self.s.delta.clear();
        for idx in 0..self.s.alpha_q.nz.len() {
            let k = self.s.alpha_q.nz[idx];
            let ak = self.s.alpha_q.v[k];
            let bk = self.s.basis[k];
            if bk >= n {
                self.s.delta.add(bk - n, -ak);
            } else {
                let st = self.lp.col_start[bk];
                let en = self.lp.col_start[bk + 1];
                for (&i, &v) in self.lp.col_idx[st..en].iter().zip(&self.lp.col_val[st..en]) {
                    self.s.delta.add(i as usize, v * ak);
                }
            }
        }
        if q >= n {
            self.s.delta.add(q - n, 1.0);
        } else {
            let st = self.lp.col_start[q];
            let en = self.lp.col_start[q + 1];
            for (&i, &v) in self.lp.col_idx[st..en].iter().zip(&self.lp.col_val[st..en]) {
                self.s.delta.add(i as usize, -v);
            }
        }
        self.s
            .delta
            .nz
            .iter()
            .fold(0.0_f64, |a, &i| a.max(self.s.delta.v[i].abs()))
    }

    /// Lexicographic cost perturbation: every non-basic, non-fixed cost moves away from
    /// zero reduced cost by a deterministic amount that grows with the column index hash,
    /// so tied dual ratios separate. Basic costs stay, so the duals do not change.
    fn perturb(&mut self) {
        for j in 0..self.n + self.m {
            if self.s.status[j] == VarStatus::Basic || self.s.lo[j] == self.s.up[j] {
                continue;
            }
            let h = splitmix64_unit((j as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
            let delta = PERTURBATION * (1.0 + self.lp.cost[j].abs()) * (1.0 + h);
            let sign = match self.s.status[j] {
                VarStatus::AtLower => 1.0,
                VarStatus::AtUpper => -1.0,
                _ => 0.0,
            };
            self.s.cost[j] += sign * delta;
            self.s.d[j] += sign * delta;
        }
    }

    /// Shifts the cost of non-basic `j` so that its reduced cost is zero, when it has the
    /// wrong sign or `j` is `entering`, and returns the change of the cost.
    #[inline]
    fn shift(&mut self, j: usize, entering: bool) -> f64 {
        let d = self.s.d[j];
        let wrong = match self.s.status[j] {
            VarStatus::AtLower => d < 0.0,
            VarStatus::AtUpper => d > 0.0,
            VarStatus::Free => true,
            VarStatus::Basic => false,
        };
        if !(wrong || entering)
            || d.abs() <= SHIFT_MIN * (1.0 + self.s.cost[j].abs())
            || self.s.lo[j] == self.s.up[j]
        {
            return 0.0;
        }
        self.s.cost[j] -= d;
        self.s.d[j] = 0.0;
        -d
    }

    /// Moves every artificial variable further out in its artificial direction.
    fn enlarge(&mut self) {
        self.big *= 100.0;
        for j in 0..self.n + self.m {
            if self.s.artificial[j] {
                self.s.x[j] = self.clamp_art_bounds(j);
            }
        }
        self.recompute_primal();
    }

    /// True when non-basic `j` can move without bound in the direction that lowers the
    /// cost, every basic variable staying feasible: a primal ray.
    fn is_ray(&mut self, j: usize) -> bool {
        self.ftran_col_into_alpha_q(j);
        // Decreasing cost: x_j moves by -sign(d_j) * t, so x_B moves by sign(d_j) * t * alpha.
        let dir = self.s.d[j].signum();
        for &k in &self.s.alpha_q.nz {
            let b = self.s.basis[k];
            let step = dir * self.s.alpha_q.v[k];
            if step > PIVOT_TOL && self.s.up[b].is_finite() {
                return false;
            }
            if step < -PIVOT_TOL && self.s.lo[b].is_finite() {
                return false;
            }
        }
        true
    }

    fn run(
        &mut self,
        warm: Option<&'w WarmStart>,
        max_iter: usize,
        laps: &mut Laps,
    ) -> Result<(LpStatus, usize), MineplanningError> {
        let (n, m) = (self.n, self.m);
        self.init_basis(warm);
        self.factor = match warm.and_then(|w| w.factor.as_ref()) {
            Some(f) => FactorSlot::Borrowed(f),
            None => FactorSlot::None,
        };
        if self.factor.is_none() {
            self.refactor(laps)?;
        }
        self.recompute();
        laps.lap(Counter::LpRefactorNs);
        let mut iters = 0usize;
        let mut stalled = 0usize;
        let mut bland = false;
        // The working costs differ from the model's, by a perturbation or by shifts.
        let mut shifted = false;
        // Perturbations and returns to the model's costs so far.
        let mut rounds = 0usize;
        // Rise of the dual objective since the costs were last replaced, and its highest value.
        let (mut rise, mut best) = (0.0_f64, 0.0_f64);
        let mut fresh = true;
        let mut enlargements = 0usize;
        let mut used_seen = false;
        loop {
            let rebuild = REFACTOR_DRAG * (self.lp.nnz_total() + self.factor.as_ref().nnz());
            if self.factor.as_ref().updates() >= self.refactor_interval
                || self.factor.as_ref().drag() > rebuild
            {
                self.refresh_basis(&mut fresh, laps)?;
            }
            let Some(r) = self.choose_leaving(bland) else {
                if !fresh || shifted {
                    if !fresh {
                        self.refactor(laps)?;
                        fresh = true;
                    }
                    if shifted {
                        // Optimal for the working costs: go back to the model's. Any reduced
                        // cost that now has the wrong sign moves its variable to the other
                        // bound and the dual simplex goes on.
                        self.s.cost.copy_from_slice(&self.lp.cost);
                        shifted = false;
                        rounds += 1;
                        (stalled, rise, best) = (0, 0.0, 0.0);
                    }
                    self.recompute();
                    laps.lap(Counter::LpRefactorNs);
                    continue;
                }
                let mut changed = false;
                for j in 0..n + m {
                    if !self.s.artificial[j] || self.s.status[j] == VarStatus::Basic {
                        continue;
                    }
                    if self.s.d[j].abs() <= self.tol_d {
                        self.place(j, 0.0);
                        changed = true;
                    } else if self.is_ray(j) {
                        return Ok((LpStatus::Unbounded, iters));
                    }
                }
                if changed {
                    self.recompute_primal();
                    continue;
                }
                if self.s.artificial.iter().any(|&a| a) {
                    enlargements += 1;
                    if enlargements > 5 {
                        return Ok((LpStatus::Unbounded, iters));
                    }
                    self.enlarge();
                    continue;
                }
                return Ok((LpStatus::Optimal, iters));
            };
            laps.lap(Counter::LpPriceNs);
            if iters >= max_iter {
                return Ok((LpStatus::IterationLimit, iters));
            }
            iters += 1;
            laps.count(Counter::LpIterations);
            if bland {
                laps.count(Counter::LpBlandIterations);
            }

            let p = self.s.basis[r];
            let below = self.s.x[p] < self.s.lo[p];
            let sigma = if below { 1.0 } else { -1.0 };
            let target = if below { self.s.lo[p] } else { self.s.up[p] };
            self.s.rho.clear();
            self.s.rho.add(r, 1.0);
            self.factor.as_ref().btran(&mut self.s.rho);
            laps.lap(Counter::LpBtranNs);

            if used_seen {
                for j in self.s.touched.drain(..) {
                    self.s.alpha_r[j] = 0.0;
                    self.s.seen[j] = false;
                }
            } else {
                for j in self.s.touched.drain(..) {
                    self.s.alpha_r[j] = 0.0;
                }
            }

            if self.s.rho.nz.len() == 1 {
                used_seen = false;
                let i = self.s.rho.nz[0];
                let y = self.s.rho.v[i];
                let rs = self.lp.row_start[i];
                let re = self.lp.row_start[i + 1];
                for (&j32, &v) in self.lp.row_idx[rs..re].iter().zip(&self.lp.row_val[rs..re]) {
                    let j = j32 as usize;
                    if self.s.status[j] == VarStatus::Basic {
                        continue;
                    }
                    self.s.touched.push(j);
                    self.s.alpha_r[j] = v * y;
                }
            } else {
                used_seen = true;
                for &i in &self.s.rho.nz {
                    let y = self.s.rho.v[i];
                    let rs = self.lp.row_start[i];
                    let re = self.lp.row_start[i + 1];
                    for (&j32, &v) in self.lp.row_idx[rs..re].iter().zip(&self.lp.row_val[rs..re]) {
                        let j = j32 as usize;
                        if self.s.status[j] == VarStatus::Basic {
                            continue;
                        }
                        if !self.s.seen[j] {
                            self.s.seen[j] = true;
                            self.s.touched.push(j);
                        }
                        self.s.alpha_r[j] += v * y;
                    }
                }
            }
            laps.lap(Counter::LpRowNs);

            let infeasible_by = (self.s.x[p] - target).abs();
            let exact = rounds >= self.max_rounds;
            let Some((q, t)) = self.ratio_test(sigma, infeasible_by, exact, bland) else {
                if !fresh {
                    self.refresh_basis(&mut fresh, laps)?;
                    continue;
                }
                let helps = (0..n + m).any(|j| {
                    self.s.artificial[j]
                        && self.s.status[j] != VarStatus::Basic
                        && match self.s.status[j] {
                            VarStatus::AtLower => sigma * self.s.alpha_r[j] > PIVOT_TOL,
                            _ => sigma * self.s.alpha_r[j] < -PIVOT_TOL,
                        }
                });
                if helps && enlargements < 5 {
                    enlargements += 1;
                    self.enlarge();
                    continue;
                }
                return Ok((LpStatus::Infeasible, iters));
            };
            laps.lap(Counter::LpRatioNs);

            self.ftran_col_into_alpha_q(q);
            let piv = self.s.alpha_q.v[r];
            // Row and column computations of the pivot must agree every iteration; run the
            // full residual check periodically or whenever pivot disagreement rises.
            let piv_diff = (piv - self.s.alpha_r[q]).abs();
            let check_full = !fresh
                && (self.factor.as_ref().updates().is_multiple_of(16)
                    || piv_diff > 1e-10 * (1.0 + piv.abs()));
            let drifted = piv_diff > 1e-7 * (1.0 + piv.abs())
                || piv.abs() < PIVOT_TOL
                || (check_full && {
                    let col_norm = self.lp.col_norm(q);
                    self.residual_alpha_q(q) > RESIDUAL_TOL * col_norm
                });
            if drifted {
                if fresh {
                    return Err(MineplanningError::SolverError {
                        solver: "simplex",
                        message: format!(
                            "pivot {piv} disagrees with its row value {} on a fresh factorization",
                            self.s.alpha_r[q]
                        ),
                    });
                }
                self.refresh_basis(&mut fresh, laps)?;
                continue;
            }

            // Bound flips of the long-step ratio test move the basic values first.
            if !self.s.flips.is_empty() {
                self.s.delta.clear();
                for fi in 0..self.s.flips.len() {
                    let j = self.s.flips[fi];
                    let (new_x, new_status) = match self.s.status[j] {
                        VarStatus::AtLower => (self.s.up[j], VarStatus::AtUpper),
                        _ => (self.s.lo[j], VarStatus::AtLower),
                    };
                    let dx = new_x - self.s.x[j];
                    rise += self.s.d[j] * dx;
                    self.s.x[j] = new_x;
                    self.s.status[j] = new_status;
                    if j >= n {
                        self.s.delta.add(j - n, -dx);
                    } else {
                        let st = self.lp.col_start[j];
                        let en = self.lp.col_start[j + 1];
                        for (&i, &v) in self.lp.col_idx[st..en].iter().zip(&self.lp.col_val[st..en])
                        {
                            self.s.delta.add(i as usize, v * dx);
                        }
                    }
                }
                self.factor.as_ref().ftran(&mut self.s.delta);
                self.move_basics_delta(1.0);
            }
            laps.lap(Counter::LpFtranNs);

            let inv_piv = 1.0 / piv;
            let theta = (self.s.x[p] - target) / piv;
            rise += t * sigma * (target - self.s.x[p]);
            let st_mul = sigma * t;
            for ti in 0..self.s.touched.len() {
                let j = self.s.touched[ti];
                self.s.d[j] += st_mul * self.s.alpha_r[j];
                let sh = self.shift(j, j == q);
                if sh != 0.0 {
                    rise += sh * self.s.x[j];
                    shifted = true;
                }
            }
            self.s.d[q] = 0.0;
            self.s.d[p] = st_mul;

            // Dual steepest-edge update (Forrest and Goldfarb), with tau = B^{-1} rho_r.
            self.s.tau.clear();
            let mut gamma_r = 0.0;
            for idx in 0..self.s.rho.nz.len() {
                let i = self.s.rho.nz[idx];
                let ri = self.s.rho.v[i];
                gamma_r += ri * ri;
                self.s.tau.add(i, ri);
            }
            self.factor.as_ref().ftran(&mut self.s.tau);
            for &k in &self.s.alpha_q.nz {
                if k == r {
                    continue;
                }
                let ratio = self.s.alpha_q.v[k] * inv_piv;
                let g = self.s.gamma[k] - 2.0 * ratio * self.s.tau.v[k] + ratio * ratio * gamma_r;
                self.s.gamma[k] = g.max(GAMMA_FLOOR);
            }
            self.s.gamma[r] = (gamma_r / (piv * piv)).max(GAMMA_FLOOR);

            self.move_basics_alpha_q(theta);
            self.s.x[p] = target;
            self.s.status[p] = if sigma > 0.0 {
                VarStatus::AtLower
            } else {
                VarStatus::AtUpper
            };
            self.s.artificial[p] = false;
            self.s.status[q] = VarStatus::Basic;
            self.s.artificial[q] = false;
            self.s.basis[r] = q;
            let new_xq = self.s.x[q] + theta;
            self.set_basic(r, new_xq);
            laps.lap(Counter::LpUpdateNs);
            if self
                .factor
                .make_mut()
                .replace(r, self.lp.col_ref(q), &mut self.s.delta)
            {
                fresh = false;
            } else {
                self.refresh_basis(&mut fresh, laps)?;
            }
            laps.lap(Counter::LpReplaceNs);

            if rise > best + 1e-12 * (1.0 + best) {
                best = rise;
                stalled = 0;
                bland = false;
            } else {
                stalled += 1;
                if stalled >= STALL_PIVOTS {
                    if exact {
                        bland = true;
                    } else {
                        self.perturb();
                        laps.count(Counter::LpPerturbations);
                        shifted = true;
                        rounds += 1;
                        (stalled, rise, best) = (0, 0.0, 0.0);
                    }
                }
            }
        }
    }

    /// Entering variable and dual step length (storing bound flips in `self.s.flips`) for
    /// leaving direction `sigma` and primal infeasibility `infeasible_by` of the leaving
    /// variable. Uses reused scratch buffers, a zero-sort $O(k)$ fast path when 0 flips occur,
    /// and Floyd min-heapify + pop when flips occur, preserving exact `(ratio, j)` tie-breaking.
    fn ratio_test(
        &mut self,
        sigma: f64,
        infeasible_by: f64,
        exact: bool,
        bland: bool,
    ) -> Option<(usize, f64)> {
        let s = &mut *self.s;
        s.cands.clear();
        s.flips.clear();
        let mut min_idx = 0usize;
        let mut min_ratio = f64::INFINITY;
        let mut min_j = usize::MAX;
        let mut min_harris = f64::INFINITY;

        for &j in &s.touched {
            let st = s.status[j];
            if s.lo[j] == s.up[j] {
                continue;
            }
            let a = sigma * s.alpha_r[j];
            let dj = s.d[j];
            let (ok, slack) = match st {
                VarStatus::AtLower => (a < -PIVOT_TOL, dj.max(0.0)),
                VarStatus::AtUpper => (a > PIVOT_TOL, (-dj).max(0.0)),
                VarStatus::Free => (a.abs() > PIVOT_TOL, 0.0),
                VarStatus::Basic => (false, 0.0),
            };
            if !ok {
                continue;
            }
            let aa = a.abs();
            let ratio = slack / aa;
            let room = match st {
                VarStatus::AtLower => dj + self.tol_d,
                VarStatus::AtUpper => -dj + self.tol_d,
                _ => self.tol_d,
            };
            let harris = room.max(0.0) / aa;
            let idx = s.cands.len();
            s.cands.push((j, aa, ratio, harris));
            if ratio < min_ratio || (ratio == min_ratio && j < min_j) {
                min_ratio = ratio;
                min_j = j;
                min_idx = idx;
            }
            if harris < min_harris {
                min_harris = harris;
            }
        }
        if s.cands.is_empty() {
            return None;
        }
        if bland {
            let limit = min_ratio + 1e-12 * (1.0 + min_ratio);
            let c = s
                .cands
                .iter()
                .filter(|c| c.2 <= limit)
                .min_by_key(|c| c.0)?;
            return Some((c.0, c.2));
        }

        // Fast O(k) path when the minimum-ratio candidate cannot flip (0 flips, zero sorting).
        let (j0, aa0, r0, _) = s.cands[min_idx];
        let can_flip_first =
            s.cands.len() > 1 && !s.artificial[j0] && s.status[j0] != VarStatus::Free && {
                let range = s.up[j0] - s.lo[j0];
                range.is_finite() && infeasible_by - aa0 * range > 0.0
            };

        let bound = if !can_flip_first {
            if exact {
                r0 + 1e-12 * (1.0 + r0)
            } else {
                min_harris
            }
        } else {
            // Floyd heapify in O(k) and pop flipped breakpoints in O(flips * log k).
            for i in (0..s.cands.len() / 2).rev() {
                sift_down(&mut s.cands, i);
            }
            let mut slope = infeasible_by;
            while s.cands.len() > 1 {
                let (j, aa, _, _) = s.cands[0];
                let range = s.up[j] - s.lo[j];
                if s.artificial[j] || s.status[j] == VarStatus::Free || !range.is_finite() {
                    break;
                }
                let next = slope - aa * range;
                if next <= 0.0 {
                    break;
                }
                slope = next;
                s.flips.push(j);
                s.cands.swap_remove(0);
                sift_down(&mut s.cands, 0);
            }
            if exact {
                s.cands[0].2 + 1e-12 * (1.0 + s.cands[0].2)
            } else {
                s.cands.iter().map(|c| c.3).fold(f64::INFINITY, f64::min)
            }
        };

        let mut best: Option<(usize, f64, f64)> = None;
        for &(j, aa, ratio, _) in &s.cands {
            if ratio <= bound {
                let better = match best {
                    None => true,
                    Some((bj, ba, _)) => aa > ba || (aa == ba && j < bj),
                };
                if better {
                    best = Some((j, aa, ratio));
                }
            }
        }
        let (q, _, t) = best?;
        Some((q, t))
    }

    /// Objective value `c^T x` in the model's sense, without allocating `LpSolution`.
    fn objective_only(&self) -> f64 {
        let mut obj = 0.0;
        for j in 0..self.n {
            obj += self.model.obj[j] * (self.s.x[j] * self.lp.col_scale[j]);
        }
        obj
    }

    /// Valid Lagrangian dual bound in the model's sense from the current basis duals
    /// `y = B^{-T} c_B`, using the original unperturbed costs. Always valid by weak duality
    /// when every non-zero reduced cost faces a finite bound.
    fn dual_bound_in_model_sense(&mut self) -> Option<f64> {
        let nm = self.n + self.m;
        self.compute_duals_into_scratch();
        let y = &self.s.scratch.v;
        let mut dual_sum = 0.0_f64;
        for j in 0..nm {
            let dj = self.lp.cost[j] - self.lp.dot_col(j, y);
            if dj > 0.0 {
                if !self.s.lo[j].is_finite() {
                    return None;
                }
                dual_sum += dj * self.s.lo[j];
            } else if dj < 0.0 {
                if !self.s.up[j].is_finite() {
                    return None;
                }
                dual_sum += dj * self.s.up[j];
            }
        }
        Some(self.model.sense.sign() * dual_sum)
    }

    /// The final basis with its steepest-edge weights and factors.
    fn warm_start(self) -> WarmStart {
        let mut sorted: Vec<usize> = (0..self.m).collect();
        sorted.sort_unstable_by_key(|&k| self.s.basis[k]);
        let mut factor = self.factor.into_owned();
        if let Some(f) = factor.as_mut() {
            f.reorder(&sorted);
        }
        WarmStart {
            basis: Basis {
                status: self.s.status.clone(),
            },
            weights: sorted
                .iter()
                .map(|&k| self.s.gamma[k].min(f64::from(f32::MAX)) as f32)
                .collect(),
            factor,
        }
    }

    fn solution(&mut self, iterations: usize) -> LpSolution {
        let (n, m) = (self.n, self.m);
        let model = self.model;
        let sign = model.sense.sign();
        let x: Vec<f64> = (0..n).map(|j| self.s.x[j] * self.lp.col_scale[j]).collect();
        self.compute_duals_into_scratch();
        let row_duals: Vec<f64> = (0..m)
            .map(|i| sign * self.s.scratch.v[i] * self.lp.row_scale[i])
            .collect();
        let reduced_costs: Vec<f64> = (0..n)
            .map(|j| {
                model.obj[j]
                    - model.cols[j]
                        .iter()
                        .map(|&(i, v)| v * row_duals[i])
                        .sum::<f64>()
            })
            .collect();
        let row_activity = model.row_activity(&x);
        let objective = model.objective_value(&x);
        LpSolution {
            status: LpStatus::Optimal,
            objective,
            x,
            row_activity,
            row_duals,
            reduced_costs,
            iterations,
            basis: None,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mineplanning_core::rng::Xoshiro256PlusPlus;

    pub(crate) struct Rng(Xoshiro256PlusPlus);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(Xoshiro256PlusPlus::seed(seed))
        }
        pub(crate) fn unif(&mut self) -> f64 {
            (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        pub(crate) fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.unif()
        }
        pub(crate) fn int(&mut self, a: i64, b: i64) -> i64 {
            a + (self.0.next_u64() % ((b - a + 1) as u64)) as i64
        }
    }

    /// Solves the square system `a x = b` (row-major); None when singular.
    pub(crate) fn solve_square(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
        let n = b.len();
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))?;
            if a[p * n + k].abs() < 1e-10 {
                return None;
            }
            for c in 0..n {
                a.swap(k * n + c, p * n + c);
            }
            b.swap(k, p);
            for i in (k + 1)..n {
                let l = a[i * n + k] / a[k * n + k];
                for c in k..n {
                    a[i * n + c] -= l * a[k * n + c];
                }
                b[i] -= l * b[k];
            }
        }
        let mut x = vec![0.0; n];
        for k in (0..n).rev() {
            let s: f64 = ((k + 1)..n).map(|c| a[k * n + c] * x[c]).sum();
            x[k] = (b[k] - s) / a[k * n + k];
        }
        Some(x)
    }

    /// Best objective over all vertices of a model whose columns all have finite bounds:
    /// every choice of `n` tight hyperplanes among row and column bounds. None when no
    /// vertex is feasible, which for a bounded polytope means the LP is infeasible.
    pub(crate) fn brute_force_lp(model: &LpModel) -> Option<(f64, Vec<f64>)> {
        let n = model.num_cols();
        let mut planes: Vec<(Vec<f64>, f64)> = Vec::new();
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            planes.push((e.clone(), model.col_lower()[j]));
            planes.push((e, model.col_upper()[j]));
        }
        for i in 0..model.num_rows() {
            let mut a = vec![0.0; n];
            for j in 0..n {
                for &(r, v) in model.column(j) {
                    if r == i {
                        a[j] = v;
                    }
                }
            }
            for b in [model.row_lower()[i], model.row_upper()[i]] {
                if b.is_finite() {
                    planes.push((a.clone(), b));
                }
            }
        }
        let sign = if model.sense() == Sense::Maximize {
            1.0
        } else {
            -1.0
        };
        let mut best: Option<(f64, Vec<f64>)> = None;
        let p = planes.len();
        let mut idx: Vec<usize> = (0..n).collect();
        loop {
            let a: Vec<f64> = idx.iter().flat_map(|&k| planes[k].0.clone()).collect();
            let b: Vec<f64> = idx.iter().map(|&k| planes[k].1).collect();
            if let Some(x) = solve_square(a, b) {
                let ok = (0..n).all(|j| {
                    x[j] >= model.col_lower()[j] - 1e-9 && x[j] <= model.col_upper()[j] + 1e-9
                }) && {
                    let act = model.row_activity(&x);
                    (0..model.num_rows()).all(|i| {
                        act[i] >= model.row_lower()[i] - 1e-9
                            && act[i] <= model.row_upper()[i] + 1e-9
                    })
                };
                if ok {
                    let v = model.objective_value(&x);
                    if best.as_ref().is_none_or(|(bv, _)| sign * v > sign * bv) {
                        best = Some((v, x));
                    }
                }
            }
            // Next n-combination of p planes.
            let mut k = n;
            loop {
                if k == 0 {
                    return best;
                }
                k -= 1;
                if idx[k] < p - n + k {
                    idx[k] += 1;
                    for t in (k + 1)..n {
                        idx[t] = idx[t - 1] + 1;
                    }
                    break;
                }
            }
        }
    }

    fn random_lp(rng: &mut Rng, n: usize, m: usize, sense: Sense) -> LpModel {
        let mut lp = LpModel::new(sense);
        for _ in 0..n {
            let lo = rng.range(-3.0, 1.0);
            let up = lo + rng.range(0.5, 5.0);
            lp.add_col(rng.range(-4.0, 4.0), lo, up).unwrap();
        }
        for _ in 0..m {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            for j in 0..n {
                if rng.unif() < 0.8 {
                    entries.push((j, rng.range(-3.0, 3.0)));
                }
            }
            let kind = rng.int(0, 2);
            let c = rng.range(-2.0, 4.0);
            let (lo, up) = match kind {
                0 => (f64::NEG_INFINITY, c),
                1 => (c - rng.range(0.0, 3.0), f64::INFINITY),
                _ => (c - rng.range(0.0, 3.0), c),
            };
            lp.add_row(lo, up, &entries).unwrap();
        }
        lp
    }

    #[test]
    fn dual_simplex_matches_vertex_enumeration_on_random_boxed_lps() {
        let mut rng = Rng::new(20261128);
        let mut feasible = 0;
        for trial in 0..400 {
            let n = rng.int(1, 4) as usize;
            let m = rng.int(1, 4) as usize;
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let lp = random_lp(&mut rng, n, m, sense);
            let sol = lp.solve().unwrap();
            match brute_force_lp(&lp) {
                Some((best, _)) => {
                    feasible += 1;
                    assert_eq!(sol.status, LpStatus::Optimal, "trial {trial}");
                    assert!(
                        (sol.objective - best).abs() <= 1e-7 * (1.0 + best.abs()),
                        "trial {trial}: simplex {} vs brute force {best}",
                        sol.objective
                    );
                    let act = lp.row_activity(&sol.x);
                    for i in 0..m {
                        assert!(
                            act[i] >= lp.row_lower()[i] - 1e-7
                                && act[i] <= lp.row_upper()[i] + 1e-7
                        );
                    }
                }
                None => assert_eq!(sol.status, LpStatus::Infeasible, "trial {trial}"),
            }
        }
        assert!(feasible > 150, "only {feasible} feasible trials");
    }

    /// The dual of a row is the slope of the optimal objective in that row's active bound,
    /// checked by central differences of the brute-force optimum.
    #[test]
    fn row_duals_are_brute_force_objective_slopes() {
        let mut rng = Rng::new(7);
        let mut checked = 0;
        for trial in 0..300 {
            let n = rng.int(2, 3) as usize;
            let m = rng.int(1, 3) as usize;
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let lp = random_lp(&mut rng, n, m, sense);
            let sol = lp.solve().unwrap();
            if sol.status != LpStatus::Optimal {
                continue;
            }
            for i in 0..m {
                let act = sol.row_activity[i];
                let (lo, up) = (lp.row_lower()[i], lp.row_upper()[i]);
                let at_up = (act - up).abs() < 1e-9;
                let at_lo = (act - lo).abs() < 1e-9;
                if at_up == at_lo {
                    // Inactive rows have zero duals; equality rows are skipped.
                    if !at_up {
                        assert!(sol.row_duals[i].abs() < 1e-9, "trial {trial} row {i}");
                    }
                    continue;
                }
                let h = 1e-5;
                let shifted = |delta: f64| {
                    let mut p = lp.clone();
                    if at_up {
                        p.set_row_bounds(i, lo, up + delta).unwrap();
                    } else {
                        p.set_row_bounds(i, lo + delta, up).unwrap();
                    }
                    brute_force_lp(&p).map(|(v, _)| v)
                };
                let (Some(fp), Some(fm)) = (shifted(h), shifted(-h)) else {
                    continue;
                };
                let right = (fp - sol.objective) / h;
                let left = (sol.objective - fm) / h;
                if (right - left).abs() > 1e-6 {
                    continue; // degenerate kink: the dual is any subgradient
                }
                assert!(
                    (sol.row_duals[i] - right).abs() < 1e-5,
                    "trial {trial} row {i}: dual {} vs slope {right}",
                    sol.row_duals[i]
                );
                checked += 1;
            }
            // Reduced costs follow from the duals by definition.
            for j in 0..n {
                let ay: f64 = lp
                    .column(j)
                    .iter()
                    .map(|&(r, v)| v * sol.row_duals[r])
                    .sum();
                assert!((sol.reduced_costs[j] - (lp.objective()[j] - ay)).abs() < 1e-9);
            }
        }
        assert!(checked > 50, "only {checked} slopes checked");
    }

    /// KKT certificate on larger LPs: primal feasibility plus sign-correct reduced costs and
    /// row duals prove optimality without an external solver.
    #[test]
    fn optimal_solutions_of_larger_lps_carry_a_kkt_certificate() {
        let mut rng = Rng::new(4242);
        let mut optimal = 0;
        for trial in 0..40 {
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let lp = random_lp(&mut rng, 30, 20, sense);
            let sol = lp.solve().unwrap();
            if sol.status != LpStatus::Optimal {
                continue;
            }
            optimal += 1;
            let s = if sense == Sense::Maximize { 1.0 } else { -1.0 };
            let tol = 1e-6;
            for j in 0..30 {
                let (x, lo, up, d) = (
                    sol.x[j],
                    lp.col_lower()[j],
                    lp.col_upper()[j],
                    s * sol.reduced_costs[j],
                );
                assert!(x >= lo - tol && x <= up + tol);
                if x > lo + tol {
                    assert!(d >= -tol, "trial {trial} col {j}: d {d} above lower");
                }
                if x < up - tol {
                    assert!(d <= tol, "trial {trial} col {j}: d {d} below upper");
                }
            }
            for i in 0..20 {
                let (a, lo, up, y) = (
                    sol.row_activity[i],
                    lp.row_lower()[i],
                    lp.row_upper()[i],
                    s * sol.row_duals[i],
                );
                assert!(a >= lo - tol && a <= up + tol);
                if a > lo + tol {
                    assert!(y >= -tol, "trial {trial} row {i}");
                }
                if a < up - tol {
                    assert!(y <= tol, "trial {trial} row {i}");
                }
            }
        }
        assert!(optimal > 10, "only {optimal} optimal trials");
    }

    #[test]
    fn detects_unbounded_and_infeasible_and_handles_free_columns() {
        // max x + y, x - y <= 1, x, y >= 0: unbounded along (1, 1).
        let mut lp = LpModel::new(Sense::Maximize);
        let x = lp.add_col(1.0, 0.0, f64::INFINITY).unwrap();
        let y = lp.add_col(1.0, 0.0, f64::INFINITY).unwrap();
        lp.add_row(f64::NEG_INFINITY, 1.0, &[(x, 1.0), (y, -1.0)])
            .unwrap();
        assert_eq!(lp.solve().unwrap().status, LpStatus::Unbounded);

        // x + y >= 3 with x, y in [0, 1]: infeasible.
        let mut lp = LpModel::new(Sense::Minimize);
        let x = lp.add_col(1.0, 0.0, 1.0).unwrap();
        let y = lp.add_col(1.0, 0.0, 1.0).unwrap();
        lp.add_row(3.0, f64::INFINITY, &[(x, 1.0), (y, 1.0)])
            .unwrap();
        assert_eq!(lp.solve().unwrap().status, LpStatus::Infeasible);

        // min |t - 2.5| style: min e, e >= t - 2.5, e >= 2.5 - t, t free, 1 <= t <= 2 by rows.
        let mut lp = LpModel::new(Sense::Minimize);
        let t = lp.add_col(0.0, f64::NEG_INFINITY, f64::INFINITY).unwrap();
        let e = lp.add_col(1.0, f64::NEG_INFINITY, f64::INFINITY).unwrap();
        lp.add_row(-2.5, f64::INFINITY, &[(e, 1.0), (t, -1.0)])
            .unwrap();
        lp.add_row(2.5, f64::INFINITY, &[(e, 1.0), (t, 1.0)])
            .unwrap();
        lp.add_row(1.0, 2.0, &[(t, 1.0)]).unwrap();
        let sol = lp.solve().unwrap();
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.objective - 0.5).abs() < 1e-9);
        assert!((sol.x[t] - 2.0).abs() < 1e-9);

        // A model with no rows sits at the cost-preferred bounds.
        let mut lp = LpModel::new(Sense::Maximize);
        lp.add_col(2.0, -1.0, 3.0).unwrap();
        lp.add_col(-1.0, -1.0, 3.0).unwrap();
        let sol = lp.solve().unwrap();
        assert_eq!(sol.x, vec![3.0, -1.0]);
    }

    /// A chain of nodes, each with one more bound change and started like branch and bound
    /// does: from its parent's basis and weights, with and without the parent's factors.
    #[test]
    fn node_lps_with_inherited_weights_reach_the_cold_optimum() {
        let mut rng = Rng::new(2718);
        let solver = SimplexSolver::default();
        let mut compared = 0;
        for trial in 0..60 {
            let (n, m) = (10 + trial % 30, 8 + trial % 25);
            let lp = random_lp(&mut rng, n, m, Sense::Maximize);
            let scaled = ScaledLp::new(&lp);
            let mut lo = lp.col_lower().to_vec();
            let mut up = lp.col_upper().to_vec();
            let (_, mut warm) = solver.solve_node(&lp, &scaled, None, None).unwrap();
            for depth in 0..8 {
                let Some(mut parent) = warm.take() else {
                    break;
                };
                let j = rng.int(0, n as i64 - 1) as usize;
                let cut = lo[j] + rng.range(0.2, 0.8) * (up[j] - lo[j]);
                if rng.unif() < 0.5 {
                    up[j] = cut;
                } else {
                    lo[j] = cut;
                }
                let bounds = Some((lo.as_slice(), up.as_slice()));
                let (cold, _) = solver.solve_node(&lp, &scaled, bounds, None).unwrap();
                let (shared, _) = solver
                    .solve_node(&lp, &scaled, bounds, Some(&parent))
                    .unwrap();
                parent.factor = None;
                let (node, end) = solver
                    .solve_node(&lp, &scaled, bounds, Some(&parent))
                    .unwrap();
                assert_eq!(node.status, cold.status, "trial {trial} depth {depth}");
                assert_eq!(shared.status, cold.status, "trial {trial} depth {depth}");
                if cold.status == LpStatus::Optimal {
                    compared += 1;
                    let tol = 1e-7 * (1.0 + cold.objective.abs());
                    assert!((node.objective - cold.objective).abs() <= tol);
                    assert!((shared.objective - cold.objective).abs() <= tol);
                }
                warm = end;
            }
        }
        assert!(compared > 100, "only {compared} node LPs compared");
    }

    /// Unit weights are exact on the slack basis and the updates keep them exact, so the
    /// weights a node inherits are those of its starting basis.
    #[test]
    fn inherited_weights_are_the_row_norms_of_the_basis_inverse() {
        let mut rng = Rng::new(161_803);
        let mut checked = 0;
        for _ in 0..40 {
            let lp = random_lp(&mut rng, 25, 15, Sense::Maximize);
            let scaled = ScaledLp::new(&lp);
            let (sol, end) = SimplexSolver::default()
                .solve_node(&lp, &scaled, None, None)
                .unwrap();
            let Some(end) = end else { continue };
            let factor = end.factor.as_ref().unwrap();
            for (r, &g) in end.weights.iter().enumerate() {
                let mut rho = SparseVec::new(15);
                rho.add(r, 1.0);
                factor.btran(&mut rho);
                let exact: f64 = rho.v.iter().map(|v| v * v).sum();
                assert!(
                    (f64::from(g) - exact).abs() <= 1e-5 * exact.max(GAMMA_FLOOR),
                    "weight {g} of position {r} against {exact}"
                );
                checked += usize::from(sol.iterations > 5);
            }
        }
        assert!(checked > 100, "only {checked} weights checked");
    }

    #[test]
    fn warm_start_after_bound_change_equals_cold_solve() {
        let mut rng = Rng::new(99);
        let solver = SimplexSolver::default();
        let mut warm_used = 0;
        for _ in 0..200 {
            let lp = random_lp(&mut rng, 4, 4, Sense::Maximize);
            let sol = lp.solve().unwrap();
            let Some(basis) = sol.basis.clone() else {
                continue;
            };
            let mut lo = lp.col_lower().to_vec();
            let mut up = lp.col_upper().to_vec();
            let j = rng.int(0, 3) as usize;
            let mid = 0.5 * (lo[j] + up[j]);
            if rng.unif() < 0.5 {
                up[j] = mid;
            } else {
                lo[j] = mid;
            }
            let warm = solver
                .solve_with(&lp, Some((&lo, &up)), Some(&basis))
                .unwrap();
            let cold = solver.solve_with(&lp, Some((&lo, &up)), None).unwrap();
            assert_eq!(warm.status, cold.status);
            if warm.status == LpStatus::Optimal {
                warm_used += 1;
                assert!(
                    (warm.objective - cold.objective).abs() <= 1e-8 * (1.0 + cold.objective.abs())
                );
            }
        }
        assert!(warm_used > 50);
    }

    #[test]
    fn degenerate_set_packing_lp_terminates_at_the_clique_optimum() {
        // Interval-graph clique rows: totally unimodular, so the LP optimum is integral.
        let mut lp = LpModel::new(Sense::Maximize);
        let w = [3.0, 2.0, 2.0, 4.0, 1.0, 3.0, 2.0, 2.0];
        for &v in &w {
            lp.add_col(v, 0.0, 1.0).unwrap();
        }
        // Intervals [0,2) [1,3) [2,4) [3,5) [4,6) [5,7) [6,8) [7,9): clique {k, k+1}.
        for k in 0..w.len() - 1 {
            lp.add_row(f64::NEG_INFINITY, 1.0, &[(k, 1.0), (k + 1, 1.0)])
                .unwrap();
        }
        let sol = lp.solve().unwrap();
        assert_eq!(sol.status, LpStatus::Optimal);
        // Weighted independent set on a path by DP.
        let (mut take, mut skip) = (0.0_f64, 0.0_f64);
        for &v in &w {
            let t = skip + v;
            skip = skip.max(take);
            take = t;
        }
        assert!((sol.objective - take.max(skip)).abs() < 1e-9);
        assert!(sol.x.iter().all(|v| (v - v.round()).abs() < 1e-9));
    }

    #[test]
    fn long_step_ratio_test_solves_fractional_knapsacks() {
        // max c^T x, a^T x <= b, 0 <= x <= 1: the optimum fills by c_j / a_j (closed form).
        let mut rng = Rng::new(77);
        for trial in 0..20 {
            let n = 20 + 10 * trial;
            let c: Vec<f64> = (0..n).map(|_| rng.range(0.5, 5.0)).collect();
            let a: Vec<f64> = (0..n).map(|_| rng.range(0.5, 3.0)).collect();
            let b = 0.3 * a.iter().sum::<f64>();
            let mut lp = LpModel::new(Sense::Maximize);
            for j in 0..n {
                lp.add_col(c[j], 0.0, 1.0).unwrap();
            }
            let row: Vec<(usize, f64)> = a.iter().copied().enumerate().collect();
            lp.add_row(f64::NEG_INFINITY, b, &row).unwrap();
            let sol = lp.solve().unwrap();
            assert_eq!(sol.status, LpStatus::Optimal);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| (c[j] / a[j]).total_cmp(&(c[i] / a[i])));
            let (mut room, mut best) = (b, 0.0);
            for &j in &order {
                let take = (room / a[j]).clamp(0.0, 1.0);
                best += take * c[j];
                room -= take * a[j];
            }
            assert!(
                (sol.objective - best).abs() < 1e-9 * best,
                "trial {trial}: {} vs {best}",
                sol.objective
            );
            // Few pivots: the flips take most breakpoints in one iteration.
            assert!(
                sol.iterations <= 3,
                "trial {trial}: {} iterations",
                sol.iterations
            );
        }
    }

    #[test]
    fn fully_degenerate_edge_packing_reaches_the_half_integral_optimum() {
        // Edge rows x_i + x_j <= 1 on the complete graph with unit weights: LP optimum n / 2.
        for n in [6usize, 9, 14] {
            let mut lp = LpModel::new(Sense::Maximize);
            for _ in 0..n {
                lp.add_col(1.0, 0.0, 1.0).unwrap();
            }
            for i in 0..n {
                for j in i + 1..n {
                    lp.add_row(f64::NEG_INFINITY, 1.0, &[(i, 1.0), (j, 1.0)])
                        .unwrap();
                }
            }
            let sol = lp.solve().unwrap();
            assert_eq!(sol.status, LpStatus::Optimal);
            assert!(
                (sol.objective - n as f64 / 2.0).abs() < 1e-9,
                "n {n}: {}",
                sol.objective
            );
            let act = lp.row_activity(&sol.x);
            assert!(act.iter().all(|&v| v <= 1.0 + 1e-9));
        }
    }

    /// The LP of a small pit schedule with nothing to choose between: unit by period
    /// `mined by now` columns in [0, 1], 45 degree precedence, and two resources whose use in
    /// every period lies between `share` of a cap and that cap, 90% of an even split. Every
    /// basis is dual degenerate.
    pub(crate) fn zero_objective_schedule(
        rng: &mut Rng,
        (nx, nz, t): (usize, usize, usize),
        share: f64,
    ) -> LpModel {
        let n = nx * nz;
        let mut lp = LpModel::new(Sense::Maximize);
        for _ in 0..n * t {
            lp.add_col(0.0, 0.0, 1.0).unwrap();
        }
        for i in 0..n {
            for s in 0..t {
                let mut later = |k: usize| {
                    let row = [(i * t + s, 1.0), (k, -1.0)];
                    lp.add_row(f64::NEG_INFINITY, 0.0, &row).unwrap();
                };
                if s + 1 < t {
                    later(i * t + s + 1);
                }
                let (x, z) = (i % nx, i / nx);
                if z > 0 {
                    for above in x.saturating_sub(1)..(x + 2).min(nx) {
                        later(((z - 1) * nx + above) * t + s);
                    }
                }
            }
        }
        let tonnes: Vec<f64> = (0..n).map(|_| rng.range(900.0, 1100.0)).collect();
        let ore: Vec<f64> = tonnes
            .iter()
            .map(|&q| if rng.unif() < 0.4 { q } else { 0.0 })
            .collect();
        for q in [tonnes, ore] {
            let cap = 0.9 * q.iter().sum::<f64>() / t as f64;
            for s in 0..t {
                let mut row = Vec::new();
                for (i, &qi) in q.iter().enumerate().filter(|e| *e.1 > 0.0) {
                    row.push((i * t + s, qi));
                    if s > 0 {
                        row.push((i * t + s - 1, -qi));
                    }
                }
                lp.add_row(share * cap, cap, &row).unwrap();
            }
        }
        lp
    }

    /// Found by a search over sizes and seeds. The Harris test left reduced costs on the wrong
    /// side of zero, a refactorization turned them into bound flips, and the simplex repeated
    /// the same few dozen bases up to the iteration limit.
    #[test]
    fn zero_objective_schedules_do_not_cycle() {
        for (size, seed) in [
            ((3, 3, 5), 24_111),
            ((4, 3, 4), 58_651),
            ((5, 4, 3), 77_309),
            ((5, 4, 4), 5_414),
            ((5, 4, 4), 8_593),
            ((6, 4, 4), 12_364),
        ] {
            let lp = zero_objective_schedule(&mut Rng::new(seed), size, 0.9);
            let sol = lp.solve().unwrap();
            assert_eq!(sol.status, LpStatus::Optimal, "{size:?} seed {seed}");
            assert!(
                sol.iterations <= lp.num_rows() + lp.num_cols(),
                "{size:?} seed {seed}: {} iterations",
                sol.iterations
            );
            assert!(sol.x.iter().all(|x| (-1e-6..=1.0 + 1e-6).contains(x)));
            for (i, a) in lp.row_activity(&sol.x).into_iter().enumerate() {
                let (lo, up) = (lp.row_lower()[i], lp.row_upper()[i]);
                let tol = 1e-6 * up.abs().max(1.0);
                assert!(
                    lo - tol <= a && a <= up + tol,
                    "row {i}: {lo} <= {a} <= {up}"
                );
            }
        }
    }

    /// The exact ratio test and Bland's rule, which a solve only reaches after many stalls,
    /// end at the same optimum.
    #[test]
    fn exact_ratio_test_and_bland_reach_the_same_optimum() {
        let mut rng = Rng::new(577);
        let solve = |lp: &LpModel, max_rounds: usize| {
            let scaled = ScaledLp::new(lp);
            let settings = LpSettings::default();
            let mut scratch = SimplexScratch::default();
            let mut laps = Laps::new();
            let mut work = Work::from_scratch(
                &mut scratch,
                lp,
                &scaled,
                lp.col_lower(),
                lp.col_upper(),
                None,
                &settings,
            );
            work.max_rounds = max_rounds;
            let (status, iterations) = work.run(None, 100_000, &mut laps).unwrap();
            (status, work.solution(iterations).objective)
        };
        for trial in 0..60 {
            let mut lp = if trial % 2 == 0 {
                random_lp(&mut rng, 30, 20, Sense::Maximize)
            } else {
                zero_objective_schedule(&mut rng, (4, 3, 4), 0.9)
            };
            if trial % 4 == 1 {
                for j in 0..lp.num_cols() {
                    lp.set_objective(j, rng.int(-1, 1) as f64).unwrap();
                }
            }
            let (status, objective) = solve(&lp, 0);
            let (expected, best) = solve(&lp, MAX_ROUNDS);
            assert_eq!(status, expected, "trial {trial}");
            if status == LpStatus::Optimal {
                let tol = 1e-6 * (1.0 + best.abs());
                assert!(
                    (objective - best).abs() <= tol,
                    "trial {trial}: {objective} {best}"
                );
            }
        }
    }

    #[test]
    fn choose_leaving_dense_simd_matches_scalar() {
        let mut rng = Rng::new(0xA7E2_F4A0);
        // Edge cases: empty, all zero, single element, subnormal, ties.
        assert_eq!(choose_leaving_dense(&[], &[]), None);
        assert_eq!(
            choose_leaving_dense(&[0.0; 17], &(0..17).collect::<Vec<_>>()),
            None
        );
        assert_eq!(choose_leaving_dense(&[f64::from_bits(1)], &[42]), Some(0));
        let tied = vec![0.0, 2.5, 2.5, 0.0, 2.5, 1.0, 2.5, 0.0, 2.5];
        let basis_tied = vec![9, 7, 3, 1, 5, 2, 3, 0, 1];
        assert_eq!(
            choose_leaving_dense(&tied, &basis_tied),
            choose_leaving_dense_scalar(&tied, &basis_tied)
        );
        for m in 1..=97 {
            let mut score = vec![0.0; m];
            let mut basis: Vec<usize> = (0..m).collect();
            for i in (1..m).rev() {
                basis.swap(i, rng.int(0, i as i64) as usize);
            }
            for s in &mut score {
                let r = rng.int(0, 6);
                *s = match r {
                    0..=2 => 0.0,
                    3 => 1.5, // frequent ties
                    4 => f64::from_bits(1),
                    _ => rng.range(0.0, 100.0),
                };
            }
            let got = choose_leaving_dense(&score, &basis);
            let want = choose_leaving_dense_scalar(&score, &basis);
            assert_eq!(got, want, "m={m}");
        }
    }

    #[test]
    fn dual_bound_probe_returns_valid_bound_on_iteration_limit() {
        let mut rng = Rng::new(1337);
        let full = SimplexSolver::default();
        let capped = SimplexSolver::new(LpSettings {
            max_iterations: Some(3),
            ..LpSettings::default()
        });
        let mut checked_capped = 0;
        for trial in 0..40 {
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let lp = random_lp(&mut rng, 25, 18, sense);
            let scaled = ScaledLp::new(&lp);
            let (root, warm) = full.solve_node(&lp, &scaled, None, None).unwrap();
            if root.status != LpStatus::Optimal {
                continue;
            }
            let lo = lp.col_lower().to_vec();
            let up = lp.col_upper().to_vec();
            let j = trial % 25;
            let mid = 0.5 * (lo[j] + up[j]);
            let mut clo = lo.clone();
            let mut cup = up.clone();
            if trial % 3 == 0 {
                cup[j] = mid;
            } else {
                clo[j] = mid;
            }
            let (exact_child, _) = full
                .solve_node(&lp, &scaled, Some((&clo, &cup)), warm.as_ref())
                .unwrap();
            let probe = capped
                .solve_dual_bound_probe(
                    &lp,
                    &scaled,
                    (&lo, &up),
                    (j, clo[j], cup[j]),
                    warm.as_ref(),
                )
                .unwrap();
            if exact_child.status == LpStatus::Optimal
                && let Some(b) = probe.objective_or_bound
            {
                let sign = sense.sign();
                // Minimize (sign = +1): bound <= opt. Maximize (sign = -1): bound >= opt.
                assert!(
                    sign * b
                        <= sign * exact_child.objective
                            + 1e-6 * (1.0 + exact_child.objective.abs()),
                    "trial {trial} ({sense:?}): invalid bound {b} vs opt {}",
                    exact_child.objective
                );
                if probe.status == LpStatus::IterationLimit {
                    checked_capped += 1;
                }
            }
        }
        assert!(checked_capped > 0, "expected at least one capped probe");
    }
}
