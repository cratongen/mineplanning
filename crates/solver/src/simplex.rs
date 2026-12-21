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

use std::time::Instant;

use mineplanning_core::{MineplanningError, splitmix64_unit};
use serde::{Deserialize, Serialize};

use crate::lu::{BasisFactor, SparseVec, transpose_csc};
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
        let clock = Instant::now();
        let out = self.solve_inner(model, lp, bounds, warm);
        stats::add(Counter::LpSolves, 1);
        stats::add(Counter::LpNs, clock.elapsed().as_nanos() as u64);
        out
    }

    fn solve_inner(
        &self,
        model: &LpModel,
        lp: &ScaledLp,
        bounds: Option<(&[f64], &[f64])>,
        warm: Option<&WarmStart>,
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
        let clock = Instant::now();
        let mut work = Work::new(model, lp, col_lo, col_up, &self.settings);
        stats::add(Counter::LpSetupNs, clock.elapsed().as_nanos() as u64);
        let max_iter = self.settings.max_iterations.unwrap_or(100 * (m + n) + 1000);
        let (status, iterations) = work.run(warm, max_iter)?;
        if status != LpStatus::Optimal {
            return Ok((not_optimal(status, iterations), None));
        }
        Ok((work.solution(iterations), Some(work.warm_start())))
    }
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

/// A model in the scaled form the simplex works on. Columns `0..n` are the model's and
/// column `n + i` is the logical of row `i`, with the single entry `-1`. A solve only reads
/// it, so branch and bound scales once and solves every node on the same copy.
pub(crate) struct ScaledLp {
    /// Column `j` holds `entries[start[j]..start[j + 1]]`.
    start: Vec<usize>,
    entries: Vec<(usize, f64)>,
    /// The same matrix by rows: row `i` holds `by_row[row_start[i]..row_start[i + 1]]` as
    /// `(column, value)`, its logical included.
    row_start: Vec<usize>,
    by_row: Vec<(usize, f64)>,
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
        let mut start = Vec::with_capacity(n + m + 1);
        let mut entries = Vec::with_capacity(model.cols.iter().map(Vec::len).sum::<usize>() + m);
        let mut cost = vec![0.0; n + m];
        start.push(0);
        for (j, col) in model.cols.iter().enumerate() {
            entries.extend(
                col.iter()
                    .map(|&(i, v)| (i, v * row_scale[i] * col_scale[j])),
            );
            start.push(entries.len());
            cost[j] = sign * model.obj[j] * col_scale[j];
        }
        for i in 0..m {
            entries.push((i, -1.0));
            start.push(entries.len());
        }
        let (row_start, by_row) = transpose_csc(m, n + m, |j| &entries[start[j]..start[j + 1]]);
        let ns = clock.elapsed().as_nanos() as u64;
        stats::add(Counter::LpSetupNs, ns);
        stats::add(Counter::LpNs, ns);
        Self {
            start,
            entries,
            row_start,
            by_row,
            row_scale,
            col_scale,
            cost,
        }
    }

    fn column(&self, j: usize) -> &[(usize, f64)] {
        &self.entries[self.start[j]..self.start[j + 1]]
    }

    /// `a_j^T y`.
    fn dot_col(&self, j: usize, y: &[f64]) -> f64 {
        self.column(j).iter().map(|&(i, v)| v * y[i]).sum()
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

struct Work<'a> {
    model: &'a LpModel,
    lp: &'a ScaledLp,
    m: usize,
    n: usize,
    cost: Vec<f64>,
    gamma: Vec<f64>,
    lo: Vec<f64>,
    up: Vec<f64>,
    x: Vec<f64>,
    d: Vec<f64>,
    status: Vec<VarStatus>,
    artificial: Vec<bool>,
    basis: Vec<usize>,
    /// Pricing score of each basic variable, its squared bound violation over its
    /// steepest-edge weight: 0 within the tolerance, positive outside.
    score: Vec<f64>,
    factor: Option<BasisFactor>,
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

impl<'a> Work<'a> {
    fn new(
        model: &'a LpModel,
        lp: &'a ScaledLp,
        col_lo: &[f64],
        col_up: &[f64],
        settings: &LpSettings,
    ) -> Self {
        let n = model.num_cols();
        let m = model.num_rows();
        let mut lo = vec![0.0; n + m];
        let mut up = vec![0.0; n + m];
        for j in 0..n {
            lo[j] = col_lo[j] / lp.col_scale[j];
            up[j] = col_up[j] / lp.col_scale[j];
        }
        for i in 0..m {
            lo[n + i] = model.row_lower[i] * lp.row_scale[i];
            up[n + i] = model.row_upper[i] * lp.row_scale[i];
        }
        Self {
            model,
            lp,
            m,
            n,
            cost: lp.cost.clone(),
            gamma: vec![1.0; m],
            lo,
            up,
            x: vec![0.0; n + m],
            d: vec![0.0; n + m],
            status: vec![VarStatus::AtLower; n + m],
            artificial: vec![false; n + m],
            basis: Vec::with_capacity(m),
            score: vec![0.0; m],
            factor: None,
            big: 1e6,
            tol_p: settings.primal_tol,
            tol_d: settings.dual_tol,
            refactor_interval: settings.refactor_interval.max(1),
            max_rounds: MAX_ROUNDS,
        }
    }

    fn clamp_art_bounds(&self, j: usize) -> f64 {
        match self.status[j] {
            VarStatus::AtLower => (-self.big).min(self.up[j]),
            _ => self.big.max(self.lo[j]),
        }
    }

    /// Places non-basic `j` at the dual-feasible side for reduced cost `dj`.
    fn place(&mut self, j: usize, dj: f64) {
        let (lo, up) = (self.lo[j], self.up[j]);
        self.artificial[j] = false;
        if lo == up {
            self.status[j] = VarStatus::AtLower;
            self.x[j] = lo;
        } else if dj > self.tol_d {
            self.status[j] = VarStatus::AtLower;
            if lo.is_finite() {
                self.x[j] = lo;
            } else {
                self.artificial[j] = true;
                self.x[j] = self.clamp_art_bounds(j);
            }
        } else if dj < -self.tol_d {
            self.status[j] = VarStatus::AtUpper;
            if up.is_finite() {
                self.x[j] = up;
            } else {
                self.artificial[j] = true;
                self.x[j] = self.clamp_art_bounds(j);
            }
        } else if lo.is_finite() {
            self.status[j] = VarStatus::AtLower;
            self.x[j] = lo;
        } else if up.is_finite() {
            self.status[j] = VarStatus::AtUpper;
            self.x[j] = up;
        } else {
            self.status[j] = VarStatus::Free;
            self.x[j] = 0.0;
        }
    }

    fn init_basis(&mut self, warm: Option<&WarmStart>) {
        let (n, m) = (self.n, self.m);
        self.basis.clear();
        match warm {
            Some(start) => {
                self.gamma = start.weights.iter().map(|&g| f64::from(g)).collect();
                for j in 0..n + m {
                    match start.basis.status[j] {
                        VarStatus::Basic => {
                            self.status[j] = VarStatus::Basic;
                            self.basis.push(j);
                        }
                        VarStatus::AtLower => self.place(j, 1.0),
                        VarStatus::AtUpper => self.place(j, -1.0),
                        VarStatus::Free => self.place(j, 0.0),
                    }
                }
            }
            None => {
                for j in 0..n {
                    self.place(j, self.cost[j]);
                }
                for i in 0..m {
                    self.status[n + i] = VarStatus::Basic;
                    self.basis.push(n + i);
                }
            }
        }
    }

    /// Factorizes the basis, swapping dependent columns for logicals of unclaimed rows.
    fn refactor(&mut self) -> Result<(), MineplanningError> {
        stats::add(Counter::LpRefactorizations, 1);
        for _ in 0..3 {
            let columns: Vec<&[(usize, f64)]> =
                self.basis.iter().map(|&j| self.lp.column(j)).collect();
            let clock = Instant::now();
            let factored = BasisFactor::factor(self.m, &columns);
            stats::add(Counter::LpFactorNs, clock.elapsed().as_nanos() as u64);
            match factored {
                Ok(f) => {
                    let basis_nonzeros: usize = columns.iter().map(|c| c.len()).sum();
                    stats::add(Counter::LpBasisNonzeros, basis_nonzeros as u64);
                    stats::add(Counter::LpFactorNonzeros, f.nnz() as u64);
                    self.factor = Some(f);
                    return Ok(());
                }
                Err(def) => {
                    for (&k, &row) in def.positions.iter().zip(def.free_rows.iter()) {
                        let out = self.basis[k];
                        let logical = self.n + row;
                        self.place(out, self.d[out]);
                        // The logical may already be non-basic elsewhere; it becomes basic here.
                        self.status[logical] = VarStatus::Basic;
                        self.artificial[logical] = false;
                        self.basis[k] = logical;
                        self.gamma[k] = 1.0;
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
        self.refactor()?;
        self.recompute();
        *fresh = true;
        laps.lap(Counter::LpRefactorNs);
        Ok(())
    }

    fn ftran_col(&self, j: usize, out: &mut SparseVec) {
        out.clear();
        for &(i, v) in self.lp.column(j) {
            out.add(i, v);
        }
        self.factor().ftran(out);
    }

    fn factor(&self) -> &BasisFactor {
        self.factor.as_ref().expect("factorized")
    }

    /// `B^{-T} c_B`.
    fn duals(&self) -> Vec<f64> {
        let mut y = SparseVec::new(self.m);
        for (k, &j) in self.basis.iter().enumerate() {
            y.add(k, self.cost[j]);
        }
        self.factor().btran(&mut y);
        y.v
    }

    /// Recomputes duals, repairs dual infeasibilities, then recomputes basic values.
    fn recompute(&mut self) {
        let m = self.m;
        let y = self.duals();
        for j in 0..self.n + m {
            if self.status[j] == VarStatus::Basic {
                self.d[j] = 0.0;
                continue;
            }
            let dj = self.cost[j] - self.lp.dot_col(j, &y);
            self.d[j] = dj;
            let wrong = match self.status[j] {
                VarStatus::AtLower => dj < -self.tol_d && self.lo[j] != self.up[j],
                VarStatus::AtUpper => dj > self.tol_d && self.lo[j] != self.up[j],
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
        let m = self.m;
        let mut rhs = SparseVec::new(m);
        for j in 0..self.n + m {
            if self.status[j] == VarStatus::Basic {
                continue;
            }
            let xj = self.x[j];
            if xj == 0.0 {
                continue;
            }
            for &(i, v) in self.lp.column(j) {
                rhs.v[i] -= v * xj;
            }
        }
        rhs.nz.extend(0..m);
        self.factor().ftran(&mut rhs);
        for k in 0..m {
            self.set_basic(k, rhs.v[k]);
        }
    }

    /// Gives the basic variable at position `k` the value `x` and scores it.
    fn set_basic(&mut self, k: usize, x: f64) {
        let j = self.basis[k];
        self.x[j] = x;
        let by = if x < self.lo[j] - self.tol_p {
            self.lo[j] - x
        } else if x > self.up[j] + self.tol_p {
            x - self.up[j]
        } else {
            0.0
        };
        self.score[k] = by * by / self.gamma[k];
    }

    /// Moves the basic values by `-step * alpha`.
    fn move_basics(&mut self, step: f64, alpha: &SparseVec) {
        for &k in &alpha.nz {
            self.set_basic(k, self.x[self.basis[k]] - step * alpha.v[k]);
        }
    }

    /// Leaving row by dual steepest edge: the largest score, ties to the smaller variable
    /// index; under Bland's rule the smallest infeasible variable index.
    fn choose_leaving(&self, bland: bool) -> Option<usize> {
        // Separate lanes let the compiler use vector instructions on the scan.
        let mut lanes = [0.0_f64; 8];
        let chunks = self.score.chunks_exact(8);
        let tail = chunks.remainder().iter().fold(0.0_f64, |a, &s| a.max(s));
        for chunk in chunks {
            for (best, &s) in lanes.iter_mut().zip(chunk) {
                *best = if s > *best { s } else { *best };
            }
        }
        let best = lanes.iter().fold(tail, |a, &s| a.max(s));
        if best == 0.0 {
            return None;
        }
        let least = if bland { f64::MIN_POSITIVE } else { best };
        (0..self.m)
            .filter(|&r| self.score[r] >= least)
            .min_by_key(|&r| self.basis[r])
    }

    /// `||B alpha - a_q||_inf` for the basis columns and the entering column `a_q`, with
    /// `r` as workspace.
    fn residual(&self, alpha: &SparseVec, q: usize, r: &mut SparseVec) -> f64 {
        r.clear();
        for &k in &alpha.nz {
            for &(i, v) in self.lp.column(self.basis[k]) {
                r.add(i, v * alpha.v[k]);
            }
        }
        for &(i, v) in self.lp.column(q) {
            r.add(i, -v);
        }
        r.nz.iter().fold(0.0_f64, |a, &i| a.max(r.v[i].abs()))
    }

    /// Lexicographic cost perturbation: every non-basic, non-fixed cost moves away from
    /// zero reduced cost by a deterministic amount that grows with the column index hash,
    /// so tied dual ratios separate. Basic costs stay, so the duals do not change.
    fn perturb(&mut self) {
        for j in 0..self.n + self.m {
            if self.status[j] == VarStatus::Basic || self.lo[j] == self.up[j] {
                continue;
            }
            let h = splitmix64_unit((j as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
            let delta = PERTURBATION * (1.0 + self.lp.cost[j].abs()) * (1.0 + h);
            let sign = match self.status[j] {
                VarStatus::AtLower => 1.0,
                VarStatus::AtUpper => -1.0,
                _ => 0.0,
            };
            self.cost[j] += sign * delta;
            self.d[j] += sign * delta;
        }
    }

    /// Shifts the cost of non-basic `j` so that its reduced cost is zero, when it has the
    /// wrong sign or `j` is `entering`, and returns the change of the cost. The Harris test
    /// lets reduced costs end up to the tolerance on the wrong side. Left there, a later pivot
    /// on such a column zeroes its reduced cost and not the duals behind it, and when the duals
    /// are recomputed the gap comes back as bound flips that undo the progress: a cycle.
    fn shift(&mut self, j: usize, entering: bool) -> f64 {
        let d = self.d[j];
        let wrong = match self.status[j] {
            VarStatus::AtLower => d < 0.0,
            VarStatus::AtUpper => d > 0.0,
            VarStatus::Free => true,
            VarStatus::Basic => false,
        };
        if !(wrong || entering)
            || d.abs() <= SHIFT_MIN * (1.0 + self.cost[j].abs())
            || self.lo[j] == self.up[j]
        {
            return 0.0;
        }
        self.cost[j] -= d;
        self.d[j] = 0.0;
        -d
    }

    /// Moves every artificial variable further out in its artificial direction.
    fn enlarge(&mut self) {
        self.big *= 100.0;
        for j in 0..self.n + self.m {
            if self.artificial[j] {
                self.x[j] = self.clamp_art_bounds(j);
            }
        }
        self.recompute_primal();
    }

    /// True when non-basic `j` can move without bound in the direction that lowers the
    /// cost, every basic variable staying feasible: a primal ray.
    fn is_ray(&self, j: usize) -> bool {
        let mut alpha = SparseVec::new(self.m);
        self.ftran_col(j, &mut alpha);
        // Decreasing cost: x_j moves by -sign(d_j) * t, so x_B moves by sign(d_j) * t * alpha.
        let dir = self.d[j].signum();
        for &k in &alpha.nz {
            let b = self.basis[k];
            let step = dir * alpha.v[k];
            if step > PIVOT_TOL && self.up[b].is_finite() {
                return false;
            }
            if step < -PIVOT_TOL && self.lo[b].is_finite() {
                return false;
            }
        }
        true
    }

    fn run(
        &mut self,
        warm: Option<&WarmStart>,
        max_iter: usize,
    ) -> Result<(LpStatus, usize), MineplanningError> {
        let (n, m) = (self.n, self.m);
        let mut laps = Laps::new();
        self.init_basis(warm);
        self.factor = warm.and_then(|w| w.factor.clone());
        if self.factor.is_none() {
            self.refactor()?;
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
        // The pivot row over the non-basic columns, zero outside `touched`.
        let mut alpha_r = vec![0.0; n + m];
        let mut seen = vec![false; n + m];
        let mut touched: Vec<usize> = Vec::new();
        // Row `r` of B^{-1}, the entering column, the weight update and the bound flips.
        let [mut rho, mut alpha_q, mut tau, mut delta] = [(); 4].map(|()| SparseVec::new(m));
        loop {
            let rebuild = REFACTOR_DRAG * (self.lp.entries.len() + self.factor().nnz());
            if self.factor().updates() >= self.refactor_interval || self.factor().drag() > rebuild {
                self.refresh_basis(&mut fresh, &mut laps)?;
            }
            let Some(r) = self.choose_leaving(bland) else {
                if !fresh || shifted {
                    if !fresh {
                        self.refactor()?;
                        fresh = true;
                    }
                    if shifted {
                        // Optimal for the working costs: go back to the model's. Any reduced
                        // cost that now has the wrong sign moves its variable to the other
                        // bound and the dual simplex goes on.
                        self.cost.copy_from_slice(&self.lp.cost);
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
                    if !self.artificial[j] || self.status[j] == VarStatus::Basic {
                        continue;
                    }
                    if self.d[j].abs() <= self.tol_d {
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
                if self.artificial.iter().any(|&a| a) {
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
            if iters & 255 == 0 {
                laps.flush();
            }

            let p = self.basis[r];
            let below = self.x[p] < self.lo[p];
            let sigma = if below { 1.0 } else { -1.0 };
            let target = if below { self.lo[p] } else { self.up[p] };
            rho.clear();
            rho.add(r, 1.0);
            self.factor().btran(&mut rho);
            laps.lap(Counter::LpBtranNs);
            for j in touched.drain(..) {
                alpha_r[j] = 0.0;
                seen[j] = false;
            }
            for &i in &rho.nz {
                let y = rho.v[i];
                for &(j, v) in &self.lp.by_row[self.lp.row_start[i]..self.lp.row_start[i + 1]] {
                    if self.status[j] == VarStatus::Basic {
                        continue;
                    }
                    if !seen[j] {
                        seen[j] = true;
                        touched.push(j);
                    }
                    alpha_r[j] += v * y;
                }
            }
            laps.lap(Counter::LpRowNs);

            let infeasible_by = (self.x[p] - target).abs();
            let exact = rounds >= self.max_rounds;
            let Some((q, t, flips)) =
                self.ratio_test(&alpha_r, &touched, sigma, infeasible_by, exact, bland)
            else {
                if !fresh {
                    self.refresh_basis(&mut fresh, &mut laps)?;
                    continue;
                }
                let helps = (0..n + m).any(|j| {
                    self.artificial[j]
                        && self.status[j] != VarStatus::Basic
                        && match self.status[j] {
                            VarStatus::AtLower => sigma * alpha_r[j] > PIVOT_TOL,
                            _ => sigma * alpha_r[j] < -PIVOT_TOL,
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

            self.ftran_col(q, &mut alpha_q);
            let piv = alpha_q.v[r];
            // Row and column computations of the pivot must agree, and the column must
            // solve B alpha = a_q, or the factors drifted.
            let col_norm = self
                .lp
                .column(q)
                .iter()
                .fold(1.0_f64, |a, &(_, v)| a.max(v.abs()));
            let drifted = (piv - alpha_r[q]).abs() > 1e-7 * (1.0 + piv.abs())
                || piv.abs() < PIVOT_TOL
                || (!fresh && self.residual(&alpha_q, q, &mut delta) > RESIDUAL_TOL * col_norm);
            if drifted {
                if fresh {
                    return Err(MineplanningError::SolverError {
                        solver: "simplex",
                        message: format!(
                            "pivot {piv} disagrees with its row value {} on a fresh factorization",
                            alpha_r[q]
                        ),
                    });
                }
                self.refresh_basis(&mut fresh, &mut laps)?;
                continue;
            }

            // Bound flips of the long-step ratio test move the basic values first.
            if !flips.is_empty() {
                delta.clear();
                for &j in &flips {
                    let (new_x, new_status) = match self.status[j] {
                        VarStatus::AtLower => (self.up[j], VarStatus::AtUpper),
                        _ => (self.lo[j], VarStatus::AtLower),
                    };
                    let dx = new_x - self.x[j];
                    rise += self.d[j] * dx;
                    self.x[j] = new_x;
                    self.status[j] = new_status;
                    for &(i, v) in self.lp.column(j) {
                        delta.add(i, v * dx);
                    }
                }
                self.factor().ftran(&mut delta);
                self.move_basics(1.0, &delta);
            }
            laps.lap(Counter::LpFtranNs);

            let theta = (self.x[p] - target) / piv;
            rise += t * sigma * (target - self.x[p]);
            for &j in &touched {
                self.d[j] += sigma * t * alpha_r[j];
                let shift = self.shift(j, j == q);
                if shift != 0.0 {
                    rise += shift * self.x[j];
                    shifted = true;
                }
            }
            self.d[q] = 0.0;
            self.d[p] = sigma * t;

            // Dual steepest-edge update (Forrest and Goldfarb), with tau = B^{-1} rho_r.
            tau.clear();
            let mut gamma_r = 0.0;
            for &i in &rho.nz {
                gamma_r += rho.v[i] * rho.v[i];
                tau.add(i, rho.v[i]);
            }
            self.factor().ftran(&mut tau);
            for &k in &alpha_q.nz {
                if k == r {
                    continue;
                }
                let ratio = alpha_q.v[k] / piv;
                let g = self.gamma[k] - 2.0 * ratio * tau.v[k] + ratio * ratio * gamma_r;
                self.gamma[k] = g.max(GAMMA_FLOOR);
            }
            self.gamma[r] = (gamma_r / (piv * piv)).max(GAMMA_FLOOR);

            self.move_basics(theta, &alpha_q);
            self.x[p] = target;
            self.status[p] = if sigma > 0.0 {
                VarStatus::AtLower
            } else {
                VarStatus::AtUpper
            };
            self.artificial[p] = false;
            self.status[q] = VarStatus::Basic;
            self.artificial[q] = false;
            self.basis[r] = q;
            self.set_basic(r, self.x[q] + theta);
            laps.lap(Counter::LpUpdateNs);
            if self
                .factor
                .as_mut()
                .expect("factorized")
                .replace(r, self.lp.column(q))
            {
                fresh = false;
            } else {
                self.refresh_basis(&mut fresh, &mut laps)?;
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

    /// Entering variable, dual step length, and bound flips for leaving direction `sigma`
    /// and primal infeasibility `infeasible_by` of the leaving variable. The pivot row
    /// `alpha_r` is zero outside the non-basic columns `touched`.
    ///
    /// Long-step (bound-flipping) pass: breakpoints are taken by increasing ratio; a boxed
    /// candidate whose flip leaves the dual objective slope positive is flipped to its other
    /// bound instead of entering. The entering variable comes from a Harris two-pass test
    /// over the remaining candidates, or without tolerance when `exact`.
    fn ratio_test(
        &self,
        alpha_r: &[f64],
        touched: &[usize],
        sigma: f64,
        infeasible_by: f64,
        exact: bool,
        bland: bool,
    ) -> Option<(usize, f64, Vec<usize>)> {
        // (j, |alpha|, ratio, harris bound)
        let mut cands: Vec<(usize, f64, f64, f64)> = Vec::new();
        for &j in touched {
            let st = self.status[j];
            if self.lo[j] == self.up[j] {
                continue;
            }
            let a = sigma * alpha_r[j];
            let dj = self.d[j];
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
            let room = match st {
                VarStatus::AtLower => dj + self.tol_d,
                VarStatus::AtUpper => -dj + self.tol_d,
                _ => self.tol_d,
            };
            cands.push((j, aa, slack / aa, room.max(0.0) / aa));
        }
        if cands.is_empty() {
            return None;
        }
        if bland {
            let min_ratio = cands.iter().map(|c| c.2).fold(f64::INFINITY, f64::min);
            let c = cands
                .iter()
                .filter(|c| c.2 <= min_ratio + 1e-12 * (1.0 + min_ratio))
                .min_by_key(|c| c.0)?;
            return Some((c.0, c.2, Vec::new()));
        }
        cands.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
        let mut slope = infeasible_by;
        let mut start = 0;
        let mut flips = Vec::new();
        while start + 1 < cands.len() {
            let (j, aa, _, _) = cands[start];
            let range = self.up[j] - self.lo[j];
            if self.artificial[j] || self.status[j] == VarStatus::Free || !range.is_finite() {
                break;
            }
            let next = slope - aa * range;
            if next <= 0.0 {
                break;
            }
            slope = next;
            flips.push(j);
            start += 1;
        }
        let rest = &cands[start..];
        let bound = if exact {
            rest[0].2 + 1e-12 * (1.0 + rest[0].2)
        } else {
            rest.iter().map(|c| c.3).fold(f64::INFINITY, f64::min)
        };
        let mut best: Option<(usize, f64, f64)> = None;
        for &(j, aa, ratio, _) in rest {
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
        Some((q, t, flips))
    }

    /// The final basis with its steepest-edge weights and factors.
    fn warm_start(mut self) -> WarmStart {
        let mut sorted: Vec<usize> = (0..self.m).collect();
        sorted.sort_unstable_by_key(|&k| self.basis[k]);
        if let Some(f) = self.factor.as_mut() {
            f.reorder(&sorted);
        }
        WarmStart {
            basis: Basis {
                status: self.status,
            },
            weights: sorted
                .iter()
                .map(|&k| self.gamma[k].min(f64::from(f32::MAX)) as f32)
                .collect(),
            factor: self.factor,
        }
    }

    fn solution(&self, iterations: usize) -> LpSolution {
        let (n, m) = (self.n, self.m);
        let model = self.model;
        let sign = model.sense.sign();
        let x: Vec<f64> = (0..n).map(|j| self.x[j] * self.lp.col_scale[j]).collect();
        let y = self.duals();
        let row_duals: Vec<f64> = (0..m).map(|i| sign * y[i] * self.lp.row_scale[i]).collect();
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
            let mut work = Work::new(lp, &scaled, lp.col_lower(), lp.col_upper(), &settings);
            work.max_rounds = max_rounds;
            let (status, iterations) = work.run(None, 100_000).unwrap();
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
}
