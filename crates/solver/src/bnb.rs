//! LP-based branch-and-bound for mixed-integer linear programmes.
//!
//! A presolve first tightens integer bounds from row activities, removes fixed columns
//! and rows the bounds always satisfy, and drops set-packing rows contained in another
//! set-packing row. At the root, up to five separation rounds tighten the LP bound on the
//! conflict graph of the set-packing rows: greedy clique separation adds violated clique
//! inequalities, and a round without one separates odd-cycle cuts, the {0, 1/2}
//! Chvatal-Gomory combinations of conflict rows rounded with the mixed-integer rounding
//! (MIR) formula.
//!
//! The LP is scaled once; a node only changes column bounds. Each node solves its LP
//! relaxation with the dual simplex, warm-started from the parent's optimal basis and
//! steepest-edge weights, and the other LPs of the node also start from its factors.
//! Nodes are taken best bound first (ties by creation order); until the first incumbent
//! exists the search dives on the child in the rounding direction. Branching is
//! reliability pseudocost branching with the product score: columns with fewer than four
//! observations per direction get strong branching (at most eight per node,
//! iteration-capped child LPs). Every LP optimum is rounded and checked as a candidate
//! incumbent; on pure integer models every sixteenth node also runs LP-guided rounding
//! with 1-swap and 2-swap improvement.
//!
//! Nodes are solved in rounds of eight, in parallel over `threads` workers, and their
//! results are merged in node order, so the tree, the incumbent and the bound do not
//! depend on the thread count. Ties among branching candidates and heuristic moves are
//! broken by a hash of `seed`. Only a time limit can make two runs differ.
//!
//! The reported bound is proven: it is the best LP bound among open nodes and nodes
//! pruned within the gap tolerance, or the incumbent when neither remains.
//!
//! A node LP that fails numerically from the parent's basis is solved again from the slack
//! basis. When that fails too the node stays unsolved: it is counted in
//! [`MipReport::nodes_failed`], its parent's bound stays in the reported bound, and the
//! status is optimal only if that bound still closes the gap.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mineplanning_core::{MineplanningError, splitmix64_mix};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::lu::BasisFactor;
use crate::simplex::{
    LpModel, LpSettings, LpSolution, LpStatus, ScaledLp, Sense, SimplexSolver, VarStatus, WarmStart,
};
use crate::stats::{self, Counter};

/// A linear programme in which some columns must take integer values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MipModel {
    lp: LpModel,
    integer: Vec<bool>,
}

impl MipModel {
    pub fn new(sense: Sense) -> Self {
        Self {
            lp: LpModel::new(sense),
            integer: Vec::new(),
        }
    }

    /// Wraps an LP; `integer[j]` marks column `j` integer.
    pub fn from_lp(lp: LpModel, integer: Vec<bool>) -> Result<Self, MineplanningError> {
        if integer.len() != lp.num_cols() {
            return Err(MineplanningError::InvalidInput(format!(
                "integer has {} flags; the model has {} columns",
                integer.len(),
                lp.num_cols()
            )));
        }
        Ok(Self { lp, integer })
    }

    /// Adds a column; see [`LpModel::add_col`].
    pub fn add_col(
        &mut self,
        obj: f64,
        lower: f64,
        upper: f64,
        integer: bool,
    ) -> Result<usize, MineplanningError> {
        self.add_col_with(obj, lower, upper, integer, &[])
    }

    /// Adds a binary column (`[0, 1]`, integer).
    pub fn add_binary(&mut self, obj: f64) -> Result<usize, MineplanningError> {
        self.add_col(obj, 0.0, 1.0, true)
    }

    /// Adds a column with entries in existing rows; see [`LpModel::add_col_with`].
    pub fn add_col_with(
        &mut self,
        obj: f64,
        lower: f64,
        upper: f64,
        integer: bool,
        entries: &[(usize, f64)],
    ) -> Result<usize, MineplanningError> {
        let j = self.lp.add_col_with(obj, lower, upper, entries)?;
        self.integer.push(integer);
        Ok(j)
    }

    /// Adds a row; see [`LpModel::add_row`].
    pub fn add_row(
        &mut self,
        lower: f64,
        upper: f64,
        entries: &[(usize, f64)],
    ) -> Result<usize, MineplanningError> {
        self.lp.add_row(lower, upper, entries)
    }

    pub fn set_col_bounds(
        &mut self,
        j: usize,
        lower: f64,
        upper: f64,
    ) -> Result<(), MineplanningError> {
        self.lp.set_col_bounds(j, lower, upper)
    }

    pub fn set_row_bounds(
        &mut self,
        i: usize,
        lower: f64,
        upper: f64,
    ) -> Result<(), MineplanningError> {
        self.lp.set_row_bounds(i, lower, upper)
    }

    pub fn set_integer(&mut self, j: usize, integer: bool) -> Result<(), MineplanningError> {
        if j >= self.integer.len() {
            return Err(MineplanningError::InvalidInput(format!(
                "column {j} does not exist"
            )));
        }
        self.integer[j] = integer;
        Ok(())
    }

    /// The LP relaxation.
    pub fn lp(&self) -> &LpModel {
        &self.lp
    }

    pub fn is_integer(&self, j: usize) -> bool {
        self.integer[j]
    }

    pub fn num_cols(&self) -> usize {
        self.lp.num_cols()
    }

    pub fn num_rows(&self) -> usize {
        self.lp.num_rows()
    }

    /// True when `x` meets every bound, row, and integrality within `tol` (scaled by the
    /// magnitude of each bound).
    pub fn is_feasible(&self, x: &[f64], tol: f64) -> bool {
        let lp = &self.lp;
        if x.len() != lp.num_cols() {
            return false;
        }
        let near = |b: f64| tol * b.abs().max(1.0);
        for j in 0..x.len() {
            let v = x[j];
            if !v.is_finite()
                || v < lp.col_lower()[j] - near(lp.col_lower()[j])
                || v > lp.col_upper()[j] + near(lp.col_upper()[j])
            {
                return false;
            }
            if self.integer[j] && (v - v.round()).abs() > tol {
                return false;
            }
        }
        let act = lp.row_activity(x);
        for i in 0..act.len() {
            let (lo, up) = (lp.row_lower()[i], lp.row_upper()[i]);
            if act[i] < lo - near(lo) || act[i] > up + near(up) {
                return false;
            }
        }
        true
    }
}

/// Stopping rules of [`BranchAndBoundSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MipSettings {
    /// Stop when `gap_abs / max(1e-12, |bound|) <= rel_gap`.
    pub rel_gap: f64,
    /// Stop when `gap_abs <= abs_gap`.
    pub abs_gap: f64,
    pub time_limit_s: f64,
    /// Maximum LP-solved nodes; None for no limit.
    pub node_limit: Option<u64>,
    /// Distance from an integer below which an integer column counts as integral.
    pub integrality_tol: f64,
    pub lp: LpSettings,
    /// Worker threads for node LPs; 0 uses every available core. The search tree and the
    /// result do not depend on this value.
    #[serde(default)]
    pub threads: usize,
    /// Seed of the deterministic tie-breaking among equally scored branching candidates
    /// and heuristic moves.
    #[serde(default)]
    pub seed: u64,
}

impl Default for MipSettings {
    fn default() -> Self {
        Self {
            rel_gap: 1e-4,
            abs_gap: 1e-6,
            time_limit_s: 600.0,
            node_limit: None,
            integrality_tol: 1e-6,
            lp: LpSettings::default(),
            threads: 0,
            seed: 0,
        }
    }
}

impl MipSettings {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        for (name, v) in [
            ("rel_gap", self.rel_gap),
            ("abs_gap", self.abs_gap),
            ("integrality_tol", self.integrality_tol),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be finite and >= 0; got {v}"
                )));
            }
        }
        if !(self.integrality_tol < 0.5) {
            return Err(MineplanningError::InvalidInput(
                "integrality_tol must be below 0.5".into(),
            ));
        }
        if !(self.time_limit_s > 0.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "time_limit_s must be > 0; got {}",
                self.time_limit_s
            )));
        }
        self.lp.validate()?;
        Ok(())
    }
}

/// Outcome of a MIP solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MipStatus {
    /// The gap closed within `rel_gap` or `abs_gap`.
    Optimal,
    TimeLimit,
    /// `node_limit` was reached, or nodes stayed unsolved ([`MipReport::nodes_failed`]).
    NodeLimit,
    Infeasible,
    /// The LP relaxation is unbounded.
    Unbounded,
}

impl MipStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::TimeLimit => "time_limit",
            Self::NodeLimit => "node_limit",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
        }
    }
}

/// Incumbent, proven bound, and gap of a MIP solve, in the model's sense: for a
/// maximization `bound >= incumbent`, for a minimization `bound <= incumbent`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MipReport {
    pub status: MipStatus,
    /// Objective of the best integer solution found, None when there is none.
    pub incumbent: Option<f64>,
    /// Proven bound on the optimal objective (infinite when nothing is proven).
    pub bound: f64,
    /// `|bound - incumbent|`, infinite without an incumbent.
    pub gap_abs: f64,
    /// `gap_abs / max(1e-12, |bound|)`.
    pub gap_rel: f64,
    pub nodes_explored: u64,
    /// Explored nodes that stayed unsolved: the LP failed numerically twice, or its integral
    /// solution violates the model once rounded. Their bounds stay in `bound`.
    #[serde(default)]
    pub nodes_failed: u64,
    pub lp_iterations: u64,
    pub solve_time_s: f64,
}

/// Report and best integer solution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MipSolution {
    pub report: MipReport,
    pub x: Option<Vec<f64>>,
}

/// LP-based branch-and-bound over [`SimplexSolver`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BranchAndBoundSolver {
    pub settings: MipSettings,
}

/// Strong-branching candidates evaluated per node while their pseudocosts are unreliable.
const STRONG_CANDIDATES: usize = 8;
/// Observations per direction after which a column's pseudocost counts as reliable.
const RELIABLE: u32 = 4;
/// Simplex iteration cap of one strong-branching child LP.
const STRONG_ITERATIONS: usize = 200;
/// Nodes solved per round. Fixed, so the search tree does not depend on the thread count.
const BATCH: usize = 8;
/// Node-id stride between runs of the rounding and swap heuristic.
const HEURISTIC_EVERY: u64 = 16;
/// Separation rounds (clique, then odd-cycle Chvatal-Gomory and MIR cuts) at the root.
const CUT_ROUNDS: usize = 5;
/// Odd-cycle walks at least this heavy cannot give a violated cut.
const ODD_CYCLE_LIMIT: f64 = 1.0 - 1e-6;
/// Bound-tightening passes of the presolve.
const PRESOLVE_PASSES: usize = 10;

struct Node {
    id: u64,
    /// LP bound of the parent, as a score (larger is better) of the original model.
    bound: f64,
    changes: Vec<(usize, f64, f64)>,
    /// Final basis and weights of the parent's LP.
    warm: Option<Arc<WarmStart>>,
    /// Branching that created the node: column, up branch, distance moved, parent LP score.
    origin: Option<(usize, bool, f64, f64)>,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bound
            .total_cmp(&other.bound)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Deterministic 64-bit mix of a seed and an index (SplitMix64 finalizer).
fn mix(seed: u64, j: usize) -> u64 {
    splitmix64_mix(seed ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// Per-column average objective degradation per unit of branching distance, down and up.
#[derive(Clone)]
struct Pseudocosts {
    sum: [Vec<f64>; 2],
    count: [Vec<u32>; 2],
    total: [f64; 2],
    total_count: [u32; 2],
}

impl Pseudocosts {
    fn new(n: usize) -> Self {
        Self {
            sum: [vec![0.0; n], vec![0.0; n]],
            count: [vec![0; n], vec![0; n]],
            total: [0.0; 2],
            total_count: [0; 2],
        }
    }

    fn record(&mut self, j: usize, up: bool, gain_per_unit: f64) {
        if !gain_per_unit.is_finite() {
            return;
        }
        let d = usize::from(up);
        let g = gain_per_unit.max(0.0);
        self.sum[d][j] += g;
        self.count[d][j] += 1;
        self.total[d] += g;
        self.total_count[d] += 1;
    }

    /// The column's average, else the average over all columns, else 1.
    fn value(&self, j: usize, up: bool) -> f64 {
        let d = usize::from(up);
        if self.count[d][j] > 0 {
            self.sum[d][j] / f64::from(self.count[d][j])
        } else if self.total_count[d] > 0 {
            self.total[d] / f64::from(self.total_count[d])
        } else {
            1.0
        }
    }

    fn reliable(&self, j: usize) -> bool {
        self.count[0][j].min(self.count[1][j]) >= RELIABLE
    }
}

/// Product score of a branching candidate from its down and up degradations.
fn product_score(down: f64, up: f64) -> f64 {
    down.max(1e-6) * up.max(1e-6)
}

/// Reduced model after presolve and the map back to the original columns.
struct Presolved {
    mip: MipModel,
    /// Reduced column to original column.
    cols: Vec<usize>,
    /// Full-length values of the fixed columns (zero elsewhere).
    fixed: Vec<f64>,
    /// `c^T x` over the fixed columns, in the model's sense.
    offset: f64,
}

/// Row-wise non-zeros `(col, coeff)` of an LP.
fn rows_of(lp: &LpModel) -> Vec<Vec<(usize, f64)>> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.num_rows()];
    for j in 0..lp.num_cols() {
        for &(i, a) in lp.column(j) {
            if a != 0.0 {
                rows[i].push((j, a));
            }
        }
    }
    rows
}

/// True when a row is a set-packing inequality `sum_{j in S} x_j <= 1` over binary columns.
fn is_packing_row(
    l: f64,
    u: f64,
    entries: &[(usize, f64)],
    mip: &MipModel,
    lo: &[f64],
    up: &[f64],
) -> bool {
    entries.len() >= 2
        && u == 1.0
        && l <= 0.0
        && entries
            .iter()
            .all(|&(j, a)| a == 1.0 && mip.is_integer(j) && lo[j] == 0.0 && up[j] == 1.0)
}

/// Per-entry min/max contributions and `(finite_sum, inf_count)` activity totals of a row.
fn row_activity_bounds(
    entries: &[(usize, f64)],
    lo: &[f64],
    up: &[f64],
) -> (Vec<f64>, Vec<f64>, (f64, usize), (f64, usize)) {
    let mut cmin = Vec::with_capacity(entries.len());
    let mut cmax = Vec::with_capacity(entries.len());
    let (mut min_sum, mut min_inf) = (0.0, 0usize);
    let (mut max_sum, mut max_inf) = (0.0, 0usize);
    for &(j, a) in entries {
        let (mn, mx) = if a > 0.0 {
            (a * lo[j], a * up[j])
        } else {
            (a * up[j], a * lo[j])
        };
        cmin.push(mn);
        cmax.push(mx);
        if mn.is_finite() {
            min_sum += mn;
        } else {
            min_inf += 1;
        }
        if mx.is_finite() {
            max_sum += mx;
        } else {
            max_inf += 1;
        }
    }
    (cmin, cmax, (min_sum, min_inf), (max_sum, max_inf))
}

/// Activity bound of the other entries of a row, when finite.
fn residual(total: (f64, usize), own: f64) -> Option<f64> {
    match (own.is_finite(), total.1) {
        (true, 0) => Some(total.0 - own),
        (false, 1) => Some(total.0),
        _ => None,
    }
}

/// Bound tightening on integer columns from row activities, elimination of fixed columns,
/// of rows that their column bounds always satisfy, and of set-packing rows whose support
/// lies inside another set-packing row. None when the model is proven infeasible.
fn presolve(model: &MipModel, int_tol: f64) -> Result<Option<Presolved>, MineplanningError> {
    let lp = model.lp();
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let mut lo = lp.col_lower().to_vec();
    let mut up = lp.col_upper().to_vec();
    for j in 0..n {
        if model.is_integer(j) {
            lo[j] = (lo[j] - int_tol).ceil();
            up[j] = (up[j] + int_tol).floor();
        }
        if lo[j] > up[j] {
            return Ok(None);
        }
    }
    let rows = rows_of(lp);
    let (rl, ru) = (lp.row_lower(), lp.row_upper());
    let feas = |b: f64| 1e-6 * (1.0 + b.abs());
    for _ in 0..PRESOLVE_PASSES {
        let mut changed = false;
        for i in 0..m {
            // Contributions from the bounds at the start of the row stay valid (looser or
            // equal) while the row's own entries tighten.
            let (cmin, cmax, amin, amax) = row_activity_bounds(&rows[i], &lo, &up);
            if (amin.1 == 0 && amin.0 > ru[i] + feas(ru[i]))
                || (amax.1 == 0 && amax.0 < rl[i] - feas(rl[i]))
            {
                return Ok(None);
            }
            for (k, &(j, a)) in rows[i].iter().enumerate() {
                if !model.is_integer(j) {
                    continue;
                }
                let mut new_lo = lo[j];
                let mut new_up = up[j];
                if ru[i].is_finite()
                    && let Some(rest) = residual(amin, cmin[k])
                {
                    let b = (ru[i] - rest) / a;
                    if a > 0.0 {
                        new_up = new_up.min((b + feas(b)).floor());
                    } else {
                        new_lo = new_lo.max((b - feas(b)).ceil());
                    }
                }
                if rl[i].is_finite()
                    && let Some(rest) = residual(amax, cmax[k])
                {
                    let b = (rl[i] - rest) / a;
                    if a > 0.0 {
                        new_lo = new_lo.max((b - feas(b)).ceil());
                    } else {
                        new_up = new_up.min((b + feas(b)).floor());
                    }
                }
                if new_lo > lo[j] || new_up < up[j] {
                    lo[j] = new_lo;
                    up[j] = new_up;
                    changed = true;
                    if lo[j] > up[j] {
                        return Ok(None);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let fixed_col: Vec<bool> = (0..n).map(|j| lo[j] == up[j]).collect();
    let mut fixed = vec![0.0; n];
    let mut offset = 0.0;
    for j in (0..n).filter(|&j| fixed_col[j]) {
        fixed[j] = lo[j];
        offset += lp.objective()[j] * lo[j];
    }
    // Remaining rows with bounds shifted by the fixed columns.
    let mut kept: Vec<(f64, f64, Vec<(usize, f64)>)> = Vec::new();
    for i in 0..m {
        let shift: f64 = rows[i]
            .iter()
            .filter(|e| fixed_col[e.0])
            .map(|&(j, a)| a * lo[j])
            .sum();
        let entries: Vec<(usize, f64)> = rows[i]
            .iter()
            .copied()
            .filter(|e| !fixed_col[e.0])
            .collect();
        let (l, u) = (rl[i] - shift, ru[i] - shift);
        let (_, _, amin, amax) = row_activity_bounds(&entries, &lo, &up);
        if entries.is_empty() {
            if 0.0 < l - feas(rl[i]) || 0.0 > u + feas(ru[i]) {
                return Ok(None);
            }
            continue;
        }
        let lower_holds = !l.is_finite() || (amin.1 == 0 && amin.0 >= l);
        let upper_holds = !u.is_finite() || (amax.1 == 0 && amax.0 <= u);
        if lower_holds && upper_holds {
            continue;
        }
        kept.push((l, u, entries));
    }
    // Set-packing rows: binary entries with coefficient 1, at most one of them chosen.
    let packing: Vec<usize> = (0..kept.len())
        .filter(|&r| {
            let (l, u, e) = &kept[r];
            is_packing_row(*l, *u, e, model, &lo, &up)
        })
        .collect();
    let mut drop = vec![false; kept.len()];
    let mut support: Vec<Vec<usize>> = vec![Vec::new(); kept.len()];
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &r in &packing {
        let mut s: Vec<usize> = kept[r].2.iter().map(|e| e.0).collect();
        s.sort_unstable();
        for &j in &s {
            col_rows[j].push(r);
        }
        support[r] = s;
    }
    let subset = |a: &[usize], b: &[usize]| {
        let mut k = 0;
        for &v in a {
            while k < b.len() && b[k] < v {
                k += 1;
            }
            if k == b.len() || b[k] != v {
                return false;
            }
        }
        true
    };
    for &r in &packing {
        let s = &support[r];
        let pivot = *s
            .iter()
            .min_by_key(|&&j| (col_rows[j].len(), j))
            .expect("non-empty row");
        for &o in &col_rows[pivot] {
            let so = &support[o];
            if o != r && (so.len() > s.len() || (so.len() == s.len() && o < r)) && subset(s, so) {
                drop[r] = true;
                break;
            }
        }
    }

    let mut reduced = MipModel::new(lp.sense());
    let mut cols = Vec::new();
    let mut new_index = vec![usize::MAX; n];
    for j in (0..n).filter(|&j| !fixed_col[j]) {
        new_index[j] = cols.len();
        cols.push(j);
        reduced.add_col(lp.objective()[j], lo[j], up[j], model.is_integer(j))?;
    }
    for (r, (l, u, entries)) in kept.iter().enumerate() {
        if drop[r] {
            continue;
        }
        let e: Vec<(usize, f64)> = entries.iter().map(|&(j, a)| (new_index[j], a)).collect();
        reduced.add_row(*l, *u, &e)?;
    }
    if reduced.num_rows() == 0 && !cols.is_empty() {
        reduced.add_row(f64::NEG_INFINITY, f64::INFINITY, &[])?;
    }
    Ok(Some(Presolved {
        mip: reduced,
        cols,
        fixed,
        offset,
    }))
}

/// Conflict graph of the binary columns that share a set-packing row.
struct Packing {
    adj: Vec<Vec<usize>>,
}

impl Packing {
    fn new(mip: &MipModel, rows: &[Vec<(usize, f64)>]) -> Self {
        let lp = mip.lp();
        let n = lp.num_cols();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            if !is_packing_row(
                lp.row_lower()[i],
                lp.row_upper()[i],
                row,
                mip,
                lp.col_lower(),
                lp.col_upper(),
            ) {
                continue;
            }
            for &(a, _) in row {
                for &(b, _) in row {
                    if a != b {
                        adj[a].push(b);
                    }
                }
            }
        }
        for v in &mut adj {
            v.sort_unstable();
            v.dedup();
        }
        Self { adj }
    }

    fn is_empty(&self) -> bool {
        self.adj.iter().all(Vec::is_empty)
    }

    fn adjacent(&self, a: usize, b: usize) -> bool {
        self.adj[a].binary_search(&b).is_ok()
    }

    /// Greedy maximal cliques around each fractional column, heaviest neighbours first,
    /// lifted with zero-valued neighbours; returned when the LP point violates them.
    fn separate(&self, x: &[f64], seen: &mut HashSet<Vec<usize>>) -> Vec<Vec<usize>> {
        let mut frac: Vec<usize> = (0..x.len())
            .filter(|&j| !self.adj[j].is_empty() && x[j] > 1e-6 && x[j] < 1.0 - 1e-6)
            .collect();
        frac.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
        let mut cuts = Vec::new();
        for &i in &frac {
            let mut cand: Vec<usize> = self.adj[i].clone();
            cand.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
            let mut clique = vec![i];
            for &k in &cand {
                if clique.iter().all(|&c| self.adjacent(k, c)) {
                    clique.push(k);
                }
            }
            let total: f64 = clique.iter().map(|&j| x[j]).sum();
            if total <= 1.0 + 1e-6 {
                continue;
            }
            clique.sort_unstable();
            if seen.insert(clique.clone()) {
                cuts.push(clique);
            }
        }
        cuts
    }

    /// Odd-cycle cuts. Summing the conflict rows `x_a + x_b <= 1` along an odd cycle `C`
    /// gives `sum_{v in C} 2 x_v <= |C|` (a {0, 1/2} Chvatal-Gomory combination), and MIR
    /// rounding at divisor 2 turns it into `sum_{v in C} x_v <= (|C| - 1) / 2`. The cut is
    /// violated exactly when the edge weights `1 - x_a - x_b` along `C` sum to less than 1,
    /// so a shortest odd closed walk through each fractional column (Dijkstra on the
    /// bipartite double cover, ties by node index) finds the most violated cycle there.
    /// Returns `(entries, rhs)` rows of `entries . x <= rhs`.
    fn separate_odd_cycles(
        &self,
        x: &[f64],
        seen: &mut HashSet<Vec<usize>>,
        pool: &ExecPool,
    ) -> Vec<(Vec<(usize, f64)>, f64)> {
        let n = self.adj.len();
        let frac: Vec<usize> = (0..n)
            .filter(|&s| !self.adj[s].is_empty() && x[s] > 1e-6 && x[s] < 1.0 - 1e-6)
            .collect();
        if frac.is_empty() {
            return Vec::new();
        }
        let found: Vec<Option<(Vec<usize>, Vec<(usize, f64)>, f64)>> =
            if pool.is_parallel() && frac.len() >= 4 {
                pool.install(|| {
                    frac.par_iter()
                        .map_init(
                            || OddCycleScratch::new(n),
                            |sc, &s| self.odd_cycle_from(s, x, sc),
                        )
                        .collect()
                })
            } else {
                let mut sc = OddCycleScratch::new(n);
                frac.iter()
                    .map(|&s| self.odd_cycle_from(s, x, &mut sc))
                    .collect()
            };
        let mut cuts = Vec::new();
        for (key, entries, rhs) in found.into_iter().flatten() {
            if seen.insert(key) {
                cuts.push((entries, rhs));
            }
        }
        cuts
    }

    fn odd_cycle_from(
        &self,
        s: usize,
        x: &[f64],
        sc: &mut OddCycleScratch,
    ) -> Option<(Vec<usize>, Vec<(usize, f64)>, f64)> {
        for &t in &sc.touched {
            sc.dist[t] = f64::INFINITY;
            sc.pred[t] = usize::MAX;
        }
        sc.touched.clear();
        sc.heap.clear();
        let (start, goal) = (2 * s, 2 * s + 1);
        sc.dist[start] = 0.0;
        sc.touched.push(start);
        sc.heap.push(std::cmp::Reverse(WalkKey(0.0, start)));
        while let Some(std::cmp::Reverse(WalkKey(d, node))) = sc.heap.pop() {
            if d > sc.dist[node] {
                continue;
            }
            if node == goal {
                break;
            }
            let (v, side) = (node / 2, node % 2);
            let xv = x[v];
            let next_side = 1 - side;
            for &u in &self.adj[v] {
                let w = (1.0 - xv - x[u]).max(0.0);
                let nd = d + w;
                let next = 2 * u + next_side;
                if nd < ODD_CYCLE_LIMIT && nd < sc.dist[next] {
                    if sc.dist[next].is_infinite() {
                        sc.touched.push(next);
                    }
                    sc.dist[next] = nd;
                    sc.pred[next] = node;
                    sc.heap.push(std::cmp::Reverse(WalkKey(nd, next)));
                }
            }
        }
        if !(sc.dist[goal] < ODD_CYCLE_LIMIT) {
            return None;
        }
        let mut walk = vec![s];
        let mut node = goal;
        while node != start {
            node = sc.pred[node];
            walk.push(node / 2);
        }
        let cycle = simple_odd_cycle_with_buf(walk, &mut sc.first_pos);
        let lhs: f64 = cycle.iter().map(|&v| x[v]).sum();
        let aggregated: Vec<(usize, f64)> = cycle.iter().map(|&v| (v, 2.0)).collect();
        let (mut entries, rhs) = mir_round(&aggregated, cycle.len() as f64, 2.0)?;
        if lhs <= rhs + 1e-6 {
            return None;
        }
        let mut key = cycle;
        key.sort_unstable();
        entries.sort_unstable_by_key(|e| e.0);
        Some((key, entries, rhs))
    }
}

struct OddCycleScratch {
    dist: Vec<f64>,
    pred: Vec<usize>,
    touched: Vec<usize>,
    heap: BinaryHeap<std::cmp::Reverse<WalkKey>>,
    first_pos: Vec<usize>,
}

impl OddCycleScratch {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![f64::INFINITY; 2 * n],
            pred: vec![usize::MAX; 2 * n],
            touched: Vec::new(),
            heap: BinaryHeap::new(),
            first_pos: vec![usize::MAX; n],
        }
    }
}

/// Dijkstra key on the double cover: distance, then node index.
#[derive(Clone, Copy, PartialEq)]
struct WalkKey(f64, usize);

impl Eq for WalkKey {}

impl PartialOrd for WalkKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WalkKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// A simple odd cycle inside an odd closed walk `walk[0] == walk[last]`. A repeated vertex
/// splits the walk into two closed walks, one of them odd; keep it and repeat.
fn simple_odd_cycle_with_buf(mut walk: Vec<usize>, first: &mut [usize]) -> Vec<usize> {
    loop {
        let edges = walk.len() - 1;
        let mut repeat = None;
        let mut marked = 0usize;
        for (i, &v) in walk[..edges].iter().enumerate() {
            let prev = first[v];
            if prev != usize::MAX {
                repeat = Some((prev, i));
                break;
            }
            first[v] = i;
            marked = i + 1;
        }
        for &v in &walk[..marked] {
            first[v] = usize::MAX;
        }
        let Some((i, j)) = repeat else {
            walk.pop();
            return walk;
        };
        if (j - i) % 2 == 1 {
            walk = walk[i..=j].to_vec();
        } else {
            walk.drain(i..j);
        }
    }
}

#[cfg(test)]
fn simple_odd_cycle(walk: Vec<usize>) -> Vec<usize> {
    let max_v = walk.iter().copied().max().map_or(0, |v| v + 1);
    let mut buf = vec![usize::MAX; max_v];
    simple_odd_cycle_with_buf(walk, &mut buf)
}

/// Mixed-integer rounding of `sum a_j x_j <= b` over integer columns `x_j >= 0` at divisor
/// `delta`: `sum (floor(a_j / delta) + max(0, f_j - f_0) / (1 - f_0)) x_j <= floor(b / delta)`
/// with `f_j` and `f_0` the fractional parts of `a_j / delta` and `b / delta`. None when
/// `b / delta` is integral, where rounding gains nothing.
fn mir_round(row: &[(usize, f64)], b: f64, delta: f64) -> Option<(Vec<(usize, f64)>, f64)> {
    let beta = b / delta;
    let f0 = beta - beta.floor();
    if !(f0 > 1e-9 && f0 < 1.0 - 1e-9) {
        return None;
    }
    let entries = row
        .iter()
        .map(|&(j, a)| {
            let q = a / delta;
            let fj = q - q.floor();
            (j, q.floor() + (fj - f0).max(0.0) / (1.0 - f0))
        })
        .filter(|e| e.1 != 0.0)
        .collect();
    Some((entries, beta.floor()))
}

/// LP-guided rounding of a pure integer point, then 1-swap (single unit moves) and 2-swap
/// (one unit out, one unit in) improvement while every row stays satisfied.
fn round_and_swap(
    lp: &LpModel,
    x_lp: &[f64],
    lo: &[f64],
    up: &[f64],
    to_score: f64,
    seed: u64,
) -> Option<Vec<f64>> {
    let n = lp.num_cols();
    let (rl, ru) = (lp.row_lower(), lp.row_upper());
    let tol = |b: f64| 1e-7 * (1.0 + b.abs());
    let within = |i: usize, v: f64| v >= rl[i] - tol(rl[i]) && v <= ru[i] + tol(ru[i]);
    let mut init: Option<(Vec<f64>, Vec<f64>)> = None;
    for rounding in [f64::floor, f64::round, f64::ceil] {
        let cand: Vec<f64> = (0..n)
            .map(|j| rounding(x_lp[j] + 1e-9).clamp(lo[j], up[j]))
            .collect();
        let act = lp.row_activity(&cand);
        if act.iter().enumerate().all(|(i, &v)| within(i, v)) {
            init = Some((cand, act));
            break;
        }
    }
    let (mut x, mut act) = init?;
    let gain: Vec<f64> = lp.objective().iter().map(|&c| to_score * c).collect();
    let fits = |act: &[f64], j: usize, delta: f64| {
        lp.column(j)
            .iter()
            .all(|&(i, a)| within(i, act[i] + a * delta))
    };
    let apply = |act: &mut [f64], x: &mut [f64], j: usize, delta: f64| {
        x[j] += delta;
        for &(i, a) in lp.column(j) {
            act[i] += a * delta;
        }
    };
    // LP-guided order: largest LP value first, seeded ties.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        x_lp[b]
            .total_cmp(&x_lp[a])
            .then(mix(seed, a).cmp(&mix(seed, b)))
    });
    let eps = 1e-12;
    for _ in 0..n.max(1) {
        let mut improved = false;
        for &j in &order {
            loop {
                let delta = if gain[j] > eps && x[j] + 1.0 <= up[j] {
                    1.0
                } else if gain[j] < -eps && x[j] - 1.0 >= lo[j] {
                    -1.0
                } else {
                    break;
                };
                if !fits(&act, j, delta) {
                    break;
                }
                apply(&mut act, &mut x, j, delta);
                improved = true;
            }
        }
        // 2-swap: give up one unit of a column, take one unit of a better one.
        let mut outs: Vec<(usize, f64)> = (0..n)
            .filter_map(|j| {
                if gain[j] >= 0.0 && x[j] - 1.0 >= lo[j] {
                    Some((j, -1.0))
                } else if gain[j] < 0.0 && x[j] + 1.0 <= up[j] {
                    Some((j, 1.0))
                } else {
                    None
                }
            })
            .collect();
        outs.sort_by(|a, b| (gain[a.0] * a.1).total_cmp(&(gain[b.0] * b.1)).reverse());
        let mut ins: Vec<(usize, f64)> = (0..n)
            .filter_map(|j| {
                if gain[j] > eps && x[j] + 1.0 <= up[j] {
                    Some((j, 1.0))
                } else if gain[j] < -eps && x[j] - 1.0 >= lo[j] {
                    Some((j, -1.0))
                } else {
                    None
                }
            })
            .collect();
        ins.sort_by(|a, b| (gain[b.0] * b.1).total_cmp(&(gain[a.0] * a.1)));
        'swap: for &(k, dk) in &ins {
            for &(j, dj) in &outs {
                if j == k {
                    continue;
                }
                let net = gain[k] * dk + gain[j] * dj;
                if net <= 1e-9 * (1.0 + gain[k].abs()) {
                    // `outs` is sorted by least loss, so no subsequent `j` can yield a better net.
                    break;
                }
                apply(&mut act, &mut x, j, dj);
                if fits(&act, k, dk) {
                    apply(&mut act, &mut x, k, dk);
                    improved = true;
                    break 'swap;
                }
                apply(&mut act, &mut x, j, -dj);
            }
        }
        if !improved {
            break;
        }
    }
    Some(x)
}

/// Shared, read-only state of the node workers.
struct Ctx<'a> {
    lp: &'a LpModel,
    scaled: ScaledLp,
    integer: Vec<bool>,
    root_lo: &'a [f64],
    root_up: &'a [f64],
    simplex: SimplexSolver,
    strong: SimplexSolver,
    int_tol: f64,
    to_score: f64,
    offset_score: f64,
    seed: u64,
    pure_integer: bool,
}

struct Solved {
    /// LP objective as a score of the original model.
    score: f64,
    warm: Option<Arc<WarmStart>>,
    /// Basis factorization kept only for the dive child so heap nodes stay small.
    dive_factor: Option<BasisFactor>,
    /// Branching column and its LP value.
    branch: Option<(usize, f64)>,
    /// Candidate incumbents in the reduced space.
    candidates: Vec<Vec<f64>>,
    /// Strong-branching observations: column, up branch, degradation per unit.
    strong: Vec<(usize, bool, f64)>,
}

enum Outcome {
    Infeasible,
    Unbounded,
    /// No LP solution, not even from the slack basis.
    Failed,
    Solved(Box<Solved>),
}

struct Eval {
    iterations: u64,
    outcome: Outcome,
}

impl Ctx<'_> {
    /// Solves a node LP from `warm` and, when that fails numerically or runs out of
    /// iterations, from the slack basis, whose unit weights are exact. Returns the iterations
    /// and the solution, None when both fail.
    fn solve_lp(
        &self,
        bounds: (&[f64], &[f64]),
        warm: Option<&WarmStart>,
    ) -> Result<(u64, Option<(LpSolution, Option<WarmStart>)>), MineplanningError> {
        let mut iterations = 0;
        let cold = warm.is_some().then_some(None);
        for start in [Some(warm), cold].into_iter().flatten() {
            match self
                .simplex
                .solve_node(self.lp, &self.scaled, Some(bounds), start)
            {
                Ok((sol, end)) => {
                    iterations += sol.iterations as u64;
                    if sol.status != LpStatus::IterationLimit {
                        return Ok((iterations, Some((sol, end))));
                    }
                }
                Err(MineplanningError::SolverError { .. }) => {}
                Err(e) => return Err(e),
            }
        }
        Ok((iterations, None))
    }
}

fn eval_node(
    ctx: &Ctx,
    pc: &Pseudocosts,
    node: &Node,
    parallel_strong: bool,
) -> Result<Eval, MineplanningError> {
    let n = ctx.lp.num_cols();
    let mut lo = ctx.root_lo.to_vec();
    let mut up = ctx.root_up.to_vec();
    for &(j, l, u) in &node.changes {
        lo[j] = l;
        up[j] = u;
    }
    let (mut iterations, solved) = ctx.solve_lp((&lo, &up), node.warm.as_deref())?;
    let outcome = |outcome| {
        Ok(Eval {
            iterations,
            outcome,
        })
    };
    let Some((sol, mut warm)) = solved else {
        return outcome(Outcome::Failed);
    };
    match sol.status {
        LpStatus::Infeasible => return outcome(Outcome::Infeasible),
        LpStatus::Unbounded => return outcome(Outcome::Unbounded),
        _ => {}
    }
    let score = ctx.to_score * sol.objective + ctx.offset_score;
    let fractional: Vec<(usize, f64)> = (0..n)
        .filter(|&j| ctx.integer[j])
        .filter_map(|j| {
            let v = sol.x[j];
            let f = v - v.floor();
            (f.min(1.0 - f) > ctx.int_tol).then_some((j, v))
        })
        .collect();

    let mut rounded = sol.x.clone();
    for j in 0..n {
        if ctx.integer[j] {
            rounded[j] = rounded[j].round().clamp(lo[j], up[j]);
        }
    }
    let mut candidates = Vec::new();
    if fractional.is_empty() && !ctx.pure_integer {
        let mut flo = lo.clone();
        let mut fup = up.clone();
        for j in (0..n).filter(|&j| ctx.integer[j]) {
            flo[j] = rounded[j];
            fup[j] = rounded[j];
        }
        let (spent, fixed) = ctx.solve_lp((&flo, &fup), warm.as_ref())?;
        iterations += spent;
        if let Some((fixed, _)) = fixed
            && fixed.status == LpStatus::Optimal
        {
            candidates.push(fixed.x);
        }
    } else {
        candidates.push(rounded);
        if ctx.pure_integer
            && !fractional.is_empty()
            && node.id.is_multiple_of(HEURISTIC_EVERY)
            && let Some(x) = round_and_swap(ctx.lp, &sol.x, &lo, &up, ctx.to_score, ctx.seed)
        {
            candidates.push(x);
        }
    }

    let mut strong = Vec::new();
    let mut branch: Option<(usize, f64, f64)> = None;
    let consider = |branch: &mut Option<(usize, f64, f64)>, j: usize, v: f64, s: f64| {
        let better = match *branch {
            None => true,
            Some((bj, _, bs)) => s > bs || (s == bs && mix(ctx.seed, j) < mix(ctx.seed, bj)),
        };
        if better {
            *branch = Some((j, v, s));
        }
    };
    let mut unreliable = Vec::new();
    for &(j, v) in &fractional {
        let f = v - v.floor();
        let s = product_score(f * pc.value(j, false), (1.0 - f) * pc.value(j, true));
        if pc.reliable(j) {
            consider(&mut branch, j, v, s);
        } else {
            unreliable.push((j, v, s));
        }
    }
    unreliable.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then(mix(ctx.seed, a.0).cmp(&mix(ctx.seed, b.0)))
    });
    let num_strong = unreliable.len().min(STRONG_CANDIDATES);
    if num_strong > 0 {
        let warm_ref = warm.as_ref();
        let run_probe = |probe_idx: usize| -> (u64, f64, Option<(usize, bool, f64)>) {
            let k = probe_idx / 2;
            let d = probe_idx % 2;
            let (j, v, _) = unreliable[k];
            let (clo_j, cup_j) = if d == 0 {
                (lo[j], v.floor())
            } else {
                (v.ceil(), up[j])
            };
            let dist = if d == 0 { v - v.floor() } else { v.ceil() - v };
            let guess = dist * pc.value(j, d == 1);
            let probe = ctx.strong.solve_dual_bound_probe(
                ctx.lp,
                &ctx.scaled,
                (&lo, &up),
                (j, clo_j, cup_j),
                warm_ref,
            );
            // The child LP only ranks the candidate, so a failure costs no more than a guess.
            let Ok(probe) = probe else {
                return (0, guess, None);
            };
            let spent = probe.iterations as u64;
            match probe.status {
                LpStatus::Optimal => {
                    let obj = probe.objective_or_bound.expect("optimal probe objective");
                    let g = (score - (ctx.to_score * obj + ctx.offset_score)).max(0.0);
                    (spent, g, Some((j, d == 1, g / dist)))
                }
                LpStatus::Infeasible => (spent, f64::INFINITY, None),
                LpStatus::IterationLimit => {
                    let g = match probe.objective_or_bound {
                        Some(bound) => (score - (ctx.to_score * bound + ctx.offset_score)).max(0.0),
                        None => guess,
                    };
                    (spent, g, None)
                }
                _ => (spent, guess, None),
            }
        };
        let total_probes = 2 * num_strong;
        let use_par = parallel_strong && num_strong >= 2 && (ctx.lp.num_rows() + n) >= 16;
        let probe_results: Vec<(u64, f64, Option<(usize, bool, f64)>)> = if use_par {
            (0..total_probes).into_par_iter().map(run_probe).collect()
        } else {
            (0..total_probes).map(run_probe).collect()
        };
        for k in 0..num_strong {
            let (j, v, _) = unreliable[k];
            let (it0, g0, obs0) = probe_results[2 * k];
            let (it1, g1, obs1) = probe_results[2 * k + 1];
            iterations += it0 + it1;
            if let Some(obs) = obs0 {
                strong.push(obs);
            }
            if let Some(obs) = obs1 {
                strong.push(obs);
            }
            consider(&mut branch, j, v, product_score(g0, g1));
        }
    }
    for &(j, v, s) in &unreliable[num_strong..] {
        consider(&mut branch, j, v, s);
    }
    // Keep the parent's basis factorization separately for the dive child; open heap nodes
    // store only the compact basis and steepest-edge weights.
    let dive_factor = warm.as_mut().and_then(|w| w.factor.take());
    let warm = warm.map(Arc::new);
    Ok(Eval {
        iterations,
        outcome: Outcome::Solved(Box::new(Solved {
            score,
            warm,
            dive_factor,
            branch: branch.map(|(j, v, _)| (j, v)),
            candidates,
            strong,
        })),
    })
}

static CUSTOM_POOLS: Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>> = Mutex::new(Vec::new());

/// Execution pool for a branch-and-bound solve: avoids OS thread creation per batch or per
/// solve by reusing Rayon's global pool (when `threads == 0` or matching global count) or a
/// cached per-thread-count Rayon pool.
enum ExecPool {
    Sequential,
    Global,
    Custom(Arc<rayon::ThreadPool>),
}

impl ExecPool {
    fn for_threads(threads: usize) -> Self {
        if threads == 1 {
            return Self::Sequential;
        }
        if threads == 0 || threads == rayon::current_num_threads() {
            return if rayon::current_num_threads() <= 1 {
                Self::Sequential
            } else {
                Self::Global
            };
        }
        if let Ok(mut guard) = CUSTOM_POOLS.lock() {
            if let Some((_, pool)) = guard.iter().find(|&&(t, _)| t == threads) {
                return Self::Custom(Arc::clone(pool));
            }
            if let Ok(built) = rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                let arc = Arc::new(built);
                guard.push((threads, Arc::clone(&arc)));
                return Self::Custom(arc);
            }
        }
        Self::Sequential
    }

    #[inline]
    fn is_parallel(&self) -> bool {
        !matches!(self, Self::Sequential)
    }

    #[inline]
    fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match self {
            Self::Sequential | Self::Global => f(),
            Self::Custom(pool) => pool.install(f),
        }
    }
}

/// Evaluates a batch of nodes on the execution pool. Results are returned in exact batch
/// order whatever the thread count.
fn evaluate(
    ctx: &Ctx,
    pc: &Pseudocosts,
    batch: &[Node],
    pool: &ExecPool,
) -> Result<Vec<Eval>, MineplanningError> {
    if !pool.is_parallel() {
        return batch
            .iter()
            .map(|nd| eval_node(ctx, pc, nd, false))
            .collect();
    }
    pool.install(|| {
        if batch.len() <= 1 {
            batch
                .iter()
                .map(|nd| eval_node(ctx, pc, nd, true))
                .collect()
        } else {
            batch
                .par_iter()
                .map(|nd| eval_node(ctx, pc, nd, true))
                .collect()
        }
    })
}

impl BranchAndBoundSolver {
    pub fn new(settings: MipSettings) -> Self {
        Self { settings }
    }

    pub fn solve(&self, model: &MipModel) -> Result<MipSolution, MineplanningError> {
        self.solve_with_start(model, None)
    }

    /// Solve with an optional feasible starting solution. An infeasible start is ignored.
    pub fn solve_with_start(
        &self,
        model: &MipModel,
        start: Option<&[f64]>,
    ) -> Result<MipSolution, MineplanningError> {
        let lp = model.lp();
        let nonzeros = (0..lp.num_cols()).map(|j| lp.column(j).len()).sum();
        stats::begin(lp.num_rows(), lp.num_cols(), nonzeros);
        stats::set(Counter::PresolvedRows, 0);
        stats::set(Counter::PresolvedCols, 0);
        let before = [Counter::MipNodes, Counter::MipIncumbents].map(stats::get);
        let out = self.search(model, start);
        stats::add(Counter::MipSolves, 1);
        if let Ok(sol) = &out {
            stats::add(Counter::MipNs, (sol.report.solve_time_s * 1e9) as u64);
            stats::record(|| stats::SolveLog {
                kind: "mip",
                rows: lp.num_rows(),
                cols: lp.num_cols(),
                nonzeros,
                integers: (0..lp.num_cols()).filter(|&j| model.is_integer(j)).count(),
                presolved_rows: stats::get(Counter::PresolvedRows) as usize,
                presolved_cols: stats::get(Counter::PresolvedCols) as usize,
                warm_start: start.is_some(),
                iterations: sol.report.lp_iterations,
                refactorizations: 0,
                nodes: sol.report.nodes_explored,
                incumbents: stats::get(Counter::MipIncumbents) - before[1],
                last_incumbent_node: stats::get(Counter::MipIncumbentNode)
                    .saturating_sub(before[0]),
                seconds: sol.report.solve_time_s,
                status: sol.report.status.as_str(),
            });
        }
        out
    }

    fn search(
        &self,
        model: &MipModel,
        start: Option<&[f64]>,
    ) -> Result<MipSolution, MineplanningError> {
        let st = self.settings;
        st.validate()?;
        let clock = Instant::now();
        let orig = model.lp();
        let to_score = -orig.sense().sign();
        let feas_tol = 1e-6;
        // True when `x` is feasible (checked only if `x` improves the incumbent or a leaf
        // node needs feasibility confirmation).
        let offer = |inc: &mut Option<(f64, Vec<f64>)>, x: Vec<f64>, need_feasible: bool| {
            let score = to_score * orig.objective_value(&x);
            let improves = inc.as_ref().is_none_or(|(best, _)| score > *best);
            if !improves && !need_feasible {
                return false;
            }
            let feasible = model.is_feasible(&x, feas_tol);
            if feasible && improves {
                *inc = Some((score, x));
                stats::add(Counter::MipIncumbents, 1);
                stats::set(Counter::MipIncumbentNode, stats::get(Counter::MipNodes));
            }
            feasible
        };
        let mut incumbent: Option<(f64, Vec<f64>)> = None;
        if let Some(x0) = start
            && model.is_feasible(x0, feas_tol)
        {
            let x: Vec<f64> = (0..orig.num_cols())
                .map(|j| {
                    if model.is_integer(j) {
                        x0[j].round()
                    } else {
                        x0[j]
                    }
                })
                .collect();
            offer(&mut incumbent, x, true);
        }
        let mut nodes = 0u64;
        let mut failed = 0u64;
        let mut lp_iters = 0u64;
        let finish = |status: MipStatus,
                      incumbent: Option<(f64, Vec<f64>)>,
                      open_best: f64,
                      nodes: u64,
                      failed: u64,
                      lp_iters: u64| {
            let (incumbent_obj, x) = match incumbent {
                Some((score, x)) => (Some(score / to_score), Some(x)),
                None => (None, None),
            };
            let bound_score = match (status, incumbent_obj) {
                (MipStatus::Unbounded, _) => f64::INFINITY,
                (_, Some(inc)) => open_best.max(to_score * inc),
                (MipStatus::Infeasible, None) => f64::NEG_INFINITY,
                (_, None) => open_best,
            };
            let bound = bound_score / to_score;
            let (gap_abs, gap_rel) = match incumbent_obj {
                Some(inc) => {
                    let g = (bound_score - to_score * inc).max(0.0);
                    (g, g / bound.abs().max(1e-12))
                }
                None => (f64::INFINITY, f64::INFINITY),
            };
            MipSolution {
                report: MipReport {
                    status,
                    incumbent: incumbent_obj,
                    bound,
                    gap_abs,
                    gap_rel,
                    nodes_explored: nodes,
                    nodes_failed: failed,
                    lp_iterations: lp_iters,
                    solve_time_s: clock.elapsed().as_secs_f64(),
                },
                x,
            }
        };
        let closed = |inc: &Option<(f64, Vec<f64>)>| {
            if inc.is_some() {
                MipStatus::Optimal
            } else {
                MipStatus::Infeasible
            }
        };

        let Some(pre) = presolve(model, st.integrality_tol)? else {
            let status = closed(&incumbent);
            return Ok(finish(status, incumbent, f64::NEG_INFINITY, 0, 0, 0));
        };
        let expand = |xr: &[f64]| {
            let mut x = pre.fixed.clone();
            for (k, &j) in pre.cols.iter().enumerate() {
                x[j] = xr[k];
            }
            x
        };
        if pre.cols.is_empty() {
            offer(&mut incumbent, pre.fixed.clone(), true);
            let status = closed(&incumbent);
            return Ok(finish(status, incumbent, f64::NEG_INFINITY, 0, 0, 0));
        }
        let mip = &pre.mip;
        stats::set(Counter::PresolvedRows, mip.num_rows() as u64);
        stats::set(Counter::PresolvedCols, mip.num_cols() as u64);
        let mut wlp = mip.lp().clone();
        let n = wlp.num_cols();
        let simplex = SimplexSolver::new(st.lp);
        let pool = ExecPool::for_threads(st.threads);

        // Root clique, odd-cycle Chvatal-Gomory and MIR cuts on the set-packing structure.
        let packing = Packing::new(mip, &rows_of(&wlp));
        let mut root: Option<WarmStart> = None;
        let mut scaled = ScaledLp::new(&wlp);
        if !packing.is_empty() {
            let mut seen = HashSet::new();
            let mut seen_odd = HashSet::new();
            for _ in 0..CUT_ROUNDS {
                // Without an LP solution there is nothing to cut; the root node tries again.
                let solved = simplex.solve_node(&wlp, &scaled, None, root.as_ref());
                let Ok((sol, end)) = solved else {
                    root = None;
                    break;
                };
                lp_iters += sol.iterations as u64;
                if sol.status != LpStatus::Optimal {
                    root = None;
                    break;
                }
                let mut cuts: Vec<(Vec<(usize, f64)>, f64)> = packing
                    .separate(&sol.x, &mut seen)
                    .into_iter()
                    .map(|k| (k.into_iter().map(|j| (j, 1.0)).collect(), 1.0))
                    .collect();
                if cuts.is_empty() {
                    cuts = packing.separate_odd_cycles(&sol.x, &mut seen_odd, &pool);
                }
                root = end;
                if cuts.is_empty() {
                    break;
                }
                let mut added_rows = Vec::with_capacity(cuts.len());
                for (entries, rhs) in cuts {
                    wlp.add_row(f64::NEG_INFINITY, rhs, &entries)?;
                    added_rows.push(entries);
                    if let Some(w) = root.as_mut() {
                        w.basis.status.push(VarStatus::Basic);
                        w.weights.push(1.0);
                        w.factor = None;
                    }
                }
                scaled.append_rows(&wlp, &added_rows);
            }
        }

        let root_lo = wlp.col_lower().to_vec();
        let root_up = wlp.col_upper().to_vec();
        let integer: Vec<bool> = (0..n).map(|j| mip.is_integer(j)).collect();
        let ctx = Ctx {
            lp: &wlp,
            scaled,
            pure_integer: integer.iter().all(|&b| b),
            integer,
            root_lo: &root_lo,
            root_up: &root_up,
            simplex,
            strong: SimplexSolver::new(LpSettings {
                max_iterations: Some(STRONG_ITERATIONS),
                ..st.lp
            }),
            int_tol: st.integrality_tol,
            to_score,
            offset_score: to_score * pre.offset,
            seed: st.seed,
        };

        let mut pc = Pseudocosts::new(n);
        let mut heap = BinaryHeap::new();
        let mut dive: Option<Node> = None;
        let mut next_id = 1u64;
        let mut pruned_max = f64::NEG_INFINITY;
        // Highest parent bound among the nodes left unsolved.
        let mut failed_max = f64::NEG_INFINITY;
        heap.push(Node {
            id: 0,
            bound: f64::INFINITY,
            changes: Vec::new(),
            warm: root.map(Arc::new),
            origin: None,
        });
        // An unsolved node carries an infinite bound, which must never count as within tolerance.
        let prune_tol = |inc: f64, bound: f64| {
            let scale = if bound.is_finite() {
                bound.abs().max(inc.abs())
            } else {
                inc.abs()
            };
            st.abs_gap.max(st.rel_gap * scale)
        };
        let prunable = |inc: &Option<(f64, Vec<f64>)>, bound: f64| {
            inc.as_ref()
                .is_some_and(|(v, _)| bound <= v + prune_tol(*v, bound))
        };

        let open_best = |heap: &BinaryHeap<Node>, dive: &Option<Node>, pruned: f64, fail: f64| {
            heap.peek()
                .map(|nd| nd.bound)
                .into_iter()
                .chain(dive.as_ref().map(|nd| nd.bound))
                .fold(pruned.max(fail), f64::max)
        };

        let status = 'search: loop {
            if let Some((inc, _)) = &incumbent {
                let upper = open_best(&heap, &dive, pruned_max, failed_max).max(*inc);
                let gap = upper - inc;
                if gap <= st.abs_gap || gap / upper.abs().max(1e-12) <= st.rel_gap {
                    break MipStatus::Optimal;
                }
            }
            if heap.is_empty() && dive.is_none() {
                break if failed > 0 && !prunable(&incumbent, failed_max) {
                    MipStatus::NodeLimit
                } else {
                    closed(&incumbent)
                };
            }
            if clock.elapsed().as_secs_f64() >= st.time_limit_s {
                break MipStatus::TimeLimit;
            }
            let cap = match st.node_limit {
                Some(lim) if nodes >= lim => break MipStatus::NodeLimit,
                Some(lim) => BATCH.min((lim - nodes) as usize),
                None => BATCH,
            };
            let mut batch = Vec::with_capacity(cap);
            while batch.len() < cap {
                let Some(nd) = dive.take().or_else(|| heap.pop()) else {
                    break;
                };
                if prunable(&incumbent, nd.bound) {
                    pruned_max = pruned_max.max(nd.bound);
                    continue;
                }
                batch.push(nd);
            }
            if batch.is_empty() {
                continue;
            }
            let evals = evaluate(&ctx, &pc, &batch, &pool)?;
            stats::add(Counter::MipNodes, batch.len() as u64);
            for (node, ev) in batch.into_iter().zip(evals) {
                nodes += 1;
                lp_iters += ev.iterations;
                let solved = match ev.outcome {
                    Outcome::Infeasible => continue,
                    Outcome::Unbounded => {
                        if incumbent.is_none() {
                            break 'search MipStatus::Unbounded;
                        }
                        return Err(MineplanningError::SolverError {
                            solver: "branch_and_bound",
                            message: "a node LP became unbounded after an incumbent was found"
                                .into(),
                        });
                    }
                    Outcome::Failed => {
                        failed += 1;
                        failed_max = failed_max.max(node.bound);
                        continue;
                    }
                    Outcome::Solved(s) => s,
                };
                if let Some((j, up_branch, dist, parent)) = node.origin {
                    pc.record(j, up_branch, (parent - solved.score) / dist);
                }
                for &(j, up_branch, g) in &solved.strong {
                    pc.record(j, up_branch, g);
                }
                let need_feasible = solved.branch.is_none();
                let mut feasible = false;
                for xr in &solved.candidates {
                    feasible |= offer(&mut incumbent, expand(xr), need_feasible);
                }
                let bound = node.bound.min(solved.score);
                if prunable(&incumbent, bound) {
                    pruned_max = pruned_max.max(bound);
                    continue;
                }
                let Some((j, v)) = solved.branch else {
                    if !feasible {
                        failed += 1;
                        failed_max = failed_max.max(bound);
                    }
                    continue;
                };
                let (lo_j, up_j) = node
                    .changes
                    .iter()
                    .rev()
                    .find(|c| c.0 == j)
                    .map_or((root_lo[j], root_up[j]), |c| (c.1, c.2));
                let mut down = node.changes.clone();
                down.push((j, lo_j, v.floor()));
                let mut upc = node.changes;
                upc.push((j, v.ceil(), up_j));
                let mut dive_factor = solved.dive_factor;
                let will_dive = incumbent.is_none() && dive.is_none();
                let dive_up = v - v.floor() >= 0.5;
                let mut child = |changes, id, up_branch: bool, take_factor: bool| {
                    let warm = if take_factor {
                        match (solved.warm.as_deref(), dive_factor.take()) {
                            (Some(w), Some(f)) => Some(Arc::new(WarmStart {
                                basis: w.basis.clone(),
                                weights: w.weights.clone(),
                                factor: Some(f),
                            })),
                            _ => solved.warm.clone(),
                        }
                    } else {
                        solved.warm.clone()
                    };
                    Node {
                        id,
                        bound,
                        changes,
                        warm,
                        origin: Some((
                            j,
                            up_branch,
                            if up_branch {
                                v.ceil() - v
                            } else {
                                v - v.floor()
                            },
                            solved.score,
                        )),
                    }
                };
                let down_node = child(down, next_id, false, will_dive && !dive_up);
                let up_node = child(upc, next_id + 1, true, will_dive && dive_up);
                next_id += 2;
                if will_dive {
                    if dive_up {
                        dive = Some(up_node);
                        heap.push(down_node);
                    } else {
                        dive = Some(down_node);
                        heap.push(up_node);
                    }
                } else {
                    heap.push(down_node);
                    heap.push(up_node);
                }
            }
        };

        let bound_open = open_best(&heap, &dive, pruned_max, failed_max);
        Ok(finish(
            status, incumbent, bound_open, nodes, failed, lp_iters,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplex::tests::{Rng, brute_force_lp, zero_objective_schedule};

    /// Exhaustive optimum of a MIP with small integer ranges: enumerate the integer
    /// columns, and solve the remaining continuous LP by vertex enumeration.
    fn brute_force_mip(model: &MipModel) -> Option<f64> {
        let lp = model.lp();
        let n = lp.num_cols();
        let ints: Vec<usize> = (0..n).filter(|&j| model.is_integer(j)).collect();
        let sign = if lp.sense() == Sense::Maximize {
            1.0
        } else {
            -1.0
        };
        let ranges: Vec<(i64, i64)> = ints
            .iter()
            .map(|&j| {
                (
                    lp.col_lower()[j].ceil() as i64,
                    lp.col_upper()[j].floor() as i64,
                )
            })
            .collect();
        let mut vals: Vec<i64> = ranges.iter().map(|r| r.0).collect();
        let mut best: Option<f64> = None;
        if ranges.iter().any(|r| r.0 > r.1) {
            return None;
        }
        loop {
            let mut sub = lp.clone();
            for (k, &j) in ints.iter().enumerate() {
                sub.set_col_bounds(j, vals[k] as f64, vals[k] as f64)
                    .unwrap();
            }
            if let Some((v, _)) = brute_force_lp(&sub)
                && best.is_none_or(|b| sign * v > sign * b)
            {
                best = Some(v);
            }
            let mut k = 0;
            loop {
                if k == ints.len() {
                    return best;
                }
                if vals[k] < ranges[k].1 {
                    vals[k] += 1;
                    break;
                }
                vals[k] = ranges[k].0;
                k += 1;
            }
        }
    }

    fn exact() -> MipSettings {
        MipSettings {
            rel_gap: 0.0,
            abs_gap: 1e-9,
            ..MipSettings::default()
        }
    }

    #[test]
    fn branch_and_bound_matches_enumeration_on_random_mips() {
        let mut rng = Rng::new(202604);
        let solver = BranchAndBoundSolver::new(exact());
        let mut feasible = 0;
        for trial in 0..250 {
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let mut mip = MipModel::new(sense);
            let n = rng.int(2, 5) as usize;
            for j in 0..n {
                let integer = j < 3 || rng.unif() < 0.5;
                let lo = rng.int(-1, 1) as f64;
                let up = lo + rng.int(1, 3) as f64;
                mip.add_col(rng.range(-5.0, 5.0), lo, up, integer).unwrap();
            }
            for _ in 0..rng.int(1, 3) {
                let entries: Vec<(usize, f64)> =
                    (0..n).map(|j| (j, rng.range(-3.0, 3.0))).collect();
                let c = rng.range(-1.0, 4.0);
                let (lo, up) = if rng.unif() < 0.5 {
                    (f64::NEG_INFINITY, c)
                } else {
                    (c - rng.range(0.5, 4.0), c)
                };
                mip.add_row(lo, up, &entries).unwrap();
            }
            let sol = solver.solve(&mip).unwrap();
            match brute_force_mip(&mip) {
                Some(best) => {
                    feasible += 1;
                    assert_eq!(sol.report.status, MipStatus::Optimal, "trial {trial}");
                    let inc = sol.report.incumbent.unwrap();
                    assert!(
                        (inc - best).abs() <= 1e-7 * (1.0 + best.abs()),
                        "trial {trial}: b&b {inc} vs enumeration {best}"
                    );
                    assert!(sol.report.gap_abs <= 1e-9 + 1e-12);
                    let x = sol.x.unwrap();
                    assert!(mip.is_feasible(&x, 1e-6));
                    let to_score = if sense == Sense::Maximize { 1.0 } else { -1.0 };
                    assert!(to_score * (sol.report.bound - inc) >= -1e-9);
                }
                None => assert_eq!(sol.report.status, MipStatus::Infeasible, "trial {trial}"),
            }
        }
        assert!(feasible > 100, "only {feasible} feasible trials");
    }

    #[test]
    fn node_limit_reports_a_valid_bound_and_gap() {
        // Odd cycle of rows 2 x_a + 2 x_b <= 2: the LP relaxation is fractional (all 0.5),
        // and the rows are not set-packing rows, so no root cut closes the gap.
        let mut mip = MipModel::new(Sense::Maximize);
        let k = 9;
        for _ in 0..k {
            mip.add_binary(1.0).unwrap();
        }
        for j in 0..k {
            mip.add_row(f64::NEG_INFINITY, 2.0, &[(j, 2.0), ((j + 1) % k, 2.0)])
                .unwrap();
        }
        let full = BranchAndBoundSolver::new(exact()).solve(&mip).unwrap();
        assert_eq!(full.report.incumbent, Some(4.0));
        assert!(full.report.nodes_explored > 1);

        let limited = BranchAndBoundSolver::new(MipSettings {
            node_limit: Some(1),
            ..exact()
        })
        .solve(&mip)
        .unwrap();
        assert_eq!(limited.report.status, MipStatus::NodeLimit);
        assert!(limited.report.bound >= 4.0 - 1e-9);
        assert!((limited.report.bound - 4.5).abs() < 1e-9);
        if let Some(inc) = limited.report.incumbent {
            assert!(inc <= 4.0 + 1e-9);
            assert!((limited.report.gap_abs - (limited.report.bound - inc)).abs() < 1e-12);
        }
    }

    #[test]
    fn start_solution_and_infeasible_models() {
        let mut mip = MipModel::new(Sense::Minimize);
        let x = mip.add_col(1.0, 0.0, 10.0, true).unwrap();
        mip.add_row(2.5, 2.7, &[(x, 1.0)]).unwrap();
        let sol = BranchAndBoundSolver::default().solve(&mip).unwrap();
        assert_eq!(sol.report.status, MipStatus::Infeasible);
        assert!(sol.report.incumbent.is_none() && sol.x.is_none());

        let mut mip = MipModel::new(Sense::Maximize);
        let a = mip.add_binary(2.0).unwrap();
        let b = mip.add_binary(3.0).unwrap();
        mip.add_row(f64::NEG_INFINITY, 1.0, &[(a, 1.0), (b, 1.0)])
            .unwrap();
        let sol = BranchAndBoundSolver::new(exact())
            .solve_with_start(&mip, Some(&[1.0, 0.0]))
            .unwrap();
        assert_eq!(sol.report.incumbent, Some(3.0));
        assert_eq!(sol.x, Some(vec![0.0, 1.0]));
        // With a relative gap the unsolved root must still be explored.
        let sol = BranchAndBoundSolver::default()
            .solve_with_start(&mip, Some(&[1.0, 0.0]))
            .unwrap();
        assert_eq!(sol.report.incumbent, Some(3.0));
        assert!((sol.report.bound - 3.0).abs() < 1e-9 && sol.report.nodes_explored >= 1);
    }

    /// Random pure-binary model: weighted set packing plus one knapsack row.
    fn packing_knapsack(rng: &mut Rng, n: usize) -> MipModel {
        let mut mip = MipModel::new(Sense::Maximize);
        for _ in 0..n {
            mip.add_binary(rng.range(1.0, 10.0)).unwrap();
        }
        for _ in 0..n {
            let k = rng.int(2, 4) as usize;
            let mut e: Vec<usize> = (0..k).map(|_| rng.int(0, n as i64 - 1) as usize).collect();
            e.sort_unstable();
            e.dedup();
            if e.len() >= 2 {
                let entries: Vec<(usize, f64)> = e.iter().map(|&j| (j, 1.0)).collect();
                mip.add_row(f64::NEG_INFINITY, 1.0, &entries).unwrap();
            }
        }
        let a: Vec<(usize, f64)> = (0..n).map(|j| (j, rng.range(1.0, 5.0))).collect();
        let cap = 0.4 * a.iter().map(|e| e.1).sum::<f64>();
        mip.add_row(f64::NEG_INFINITY, cap, &a).unwrap();
        mip
    }

    fn enumerate_binary(mip: &MipModel) -> f64 {
        let n = mip.num_cols();
        let mut best = f64::NEG_INFINITY;
        for mask in 0u32..(1 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from((mask >> j) & 1)).collect();
            if mip.is_feasible(&x, 1e-9) {
                best = best.max(mip.lp().objective_value(&x));
            }
        }
        best
    }

    #[test]
    fn cuts_heuristics_and_pseudocosts_keep_binary_optima_exact() {
        let mut rng = Rng::new(31);
        for trial in 0..40 {
            let n = 8 + trial % 6;
            let mip = packing_knapsack(&mut rng, n);
            let sol = BranchAndBoundSolver::new(exact()).solve(&mip).unwrap();
            let best = enumerate_binary(&mip);
            assert_eq!(sol.report.status, MipStatus::Optimal, "trial {trial}");
            let inc = sol.report.incumbent.unwrap();
            assert!((inc - best).abs() < 1e-7, "trial {trial}: {inc} vs {best}");
            assert!(sol.report.bound >= inc - 1e-9);
            assert!(mip.is_feasible(&sol.x.unwrap(), 1e-6));
        }
    }

    #[test]
    fn the_search_does_not_depend_on_the_thread_count() {
        let mut rng = Rng::new(9);
        let mut branched = 0;
        for trial in 0..6 {
            let mip = packing_knapsack(&mut rng, 30);
            let run = |threads: usize| {
                BranchAndBoundSolver::new(MipSettings {
                    threads,
                    seed: 7,
                    ..exact()
                })
                .solve(&mip)
                .unwrap()
            };
            let one = run(1);
            branched += usize::from(one.report.nodes_explored > BATCH as u64);
            for threads in [2, 3, 4] {
                let other = run(threads);
                assert_eq!(other.x, one.x, "trial {trial}, {threads} threads");
                assert_eq!(other.report.incumbent, one.report.incumbent);
                assert_eq!(other.report.bound, one.report.bound);
                assert_eq!(other.report.nodes_explored, one.report.nodes_explored);
                assert_eq!(other.report.lp_iterations, one.report.lp_iterations);
            }
        }
        assert!(
            branched >= 2,
            "only {branched} trees spanned several batches"
        );
    }

    #[test]
    fn root_clique_cuts_close_a_complete_graph_packing() {
        // Edge rows of K6: the LP optimum is 3 (all 0.5); the clique cut proves 1.
        let mut mip = MipModel::new(Sense::Maximize);
        let k = 6;
        for _ in 0..k {
            mip.add_binary(1.0).unwrap();
        }
        for i in 0..k {
            for j in i + 1..k {
                mip.add_row(f64::NEG_INFINITY, 1.0, &[(i, 1.0), (j, 1.0)])
                    .unwrap();
            }
        }
        let sol = BranchAndBoundSolver::new(MipSettings {
            node_limit: Some(1),
            ..exact()
        })
        .solve(&mip)
        .unwrap();
        assert_eq!(sol.report.status, MipStatus::Optimal);
        assert_eq!(sol.report.incumbent, Some(1.0));
        assert!((sol.report.bound - 1.0).abs() < 1e-9);
        assert_eq!(sol.report.nodes_explored, 1);
    }

    #[test]
    fn presolve_tightens_fixes_and_absorbs_duplicate_cliques() {
        let mut mip = MipModel::new(Sense::Maximize);
        let a = mip.add_binary(3.0).unwrap();
        let b = mip.add_binary(2.0).unwrap();
        let c = mip.add_binary(2.0).unwrap();
        let d = mip.add_col(1.0, 0.0, 10.0, true).unwrap();
        let e = mip.add_col(0.5, 1.0, 1.0, false).unwrap();
        // a + b <= 1 lies inside a + b + c <= 1, and 2 d <= 7 tightens d to [0, 3].
        mip.add_row(f64::NEG_INFINITY, 1.0, &[(a, 1.0), (b, 1.0)])
            .unwrap();
        mip.add_row(f64::NEG_INFINITY, 1.0, &[(a, 1.0), (b, 1.0), (c, 1.0)])
            .unwrap();
        mip.add_row(f64::NEG_INFINITY, 7.0, &[(d, 2.0)]).unwrap();
        // Always satisfied by the bounds.
        mip.add_row(f64::NEG_INFINITY, 20.0, &[(a, 1.0), (e, 1.0)])
            .unwrap();
        let pre = presolve(&mip, 1e-6).unwrap().unwrap();
        assert_eq!(pre.cols, vec![a, b, c, d]);
        assert_eq!(pre.fixed[e], 1.0);
        assert_eq!(pre.offset, 0.5);
        // Left: a + b + c <= 1. The tightened 2 d <= 7 is implied by d <= 3.
        assert_eq!(pre.mip.num_rows(), 1);
        assert_eq!(pre.mip.lp().col_upper()[3], 3.0);
        let sol = BranchAndBoundSolver::new(exact()).solve(&mip).unwrap();
        assert_eq!(sol.report.incumbent, Some(6.5));
        assert_eq!(sol.x, Some(vec![1.0, 0.0, 0.0, 3.0, 1.0]));
        // 2 x <= 1 with x integer in [1, 3] is infeasible before any LP.
        let mut bad = MipModel::new(Sense::Minimize);
        let x = bad.add_col(1.0, 1.0, 3.0, true).unwrap();
        bad.add_row(f64::NEG_INFINITY, 1.0, &[(x, 2.0)]).unwrap();
        assert!(presolve(&bad, 1e-6).unwrap().is_none());
    }

    #[test]
    fn rounding_and_swaps_reach_a_two_swap_local_optimum() {
        // max 5a + 6b + 2c, a + b <= 1, from a misleading LP point (1, 0, 0.4): rounding
        // keeps a, the 1-swap adds c, and the 2-swap trades a for b.
        let mut lp = LpModel::new(Sense::Maximize);
        for c in [5.0, 6.0, 2.0] {
            lp.add_col(c, 0.0, 1.0).unwrap();
        }
        lp.add_row(f64::NEG_INFINITY, 1.0, &[(0, 1.0), (1, 1.0)])
            .unwrap();
        let x = round_and_swap(&lp, &[1.0, 0.0, 0.4], &[0.0; 3], &[1.0; 3], 1.0, 0).unwrap();
        assert_eq!(x, vec![0.0, 1.0, 1.0]);
        // Minimization scores the other way: the swap takes the cheaper column.
        let mut lp = LpModel::new(Sense::Minimize);
        for c in [5.0, 2.0] {
            lp.add_col(c, 0.0, 1.0).unwrap();
        }
        lp.add_row(1.0, f64::INFINITY, &[(0, 1.0), (1, 1.0)])
            .unwrap();
        let x = round_and_swap(&lp, &[1.0, 0.0], &[0.0; 2], &[1.0; 2], -1.0, 0).unwrap();
        assert_eq!(x, vec![0.0, 1.0]);
    }

    fn odd_hole(k: usize, weights: &[f64]) -> MipModel {
        let mut mip = MipModel::new(Sense::Maximize);
        for &w in weights.iter().take(k) {
            mip.add_binary(w).unwrap();
        }
        for i in 0..k {
            let j = (i + 1) % k;
            mip.add_row(f64::NEG_INFINITY, 1.0, &[(i.min(j), 1.0), (i.max(j), 1.0)])
                .unwrap();
        }
        mip
    }

    #[test]
    fn root_odd_cycle_cuts_strictly_tighten_odd_hole_bounds() {
        // Edge rows of the hole C_k (k odd, no triangles, so no clique cut applies): the LP
        // optimum is k / 2 with every column at 0.5; the odd-cycle cut proves (k - 1) / 2.
        for k in [5usize, 7, 9, 11] {
            let mip = odd_hole(k, &vec![1.0; k]);
            let lp_sol = mip.lp().solve().unwrap();
            let lp_bound = mip.lp().objective_value(&lp_sol.x);
            assert!(
                (lp_bound - k as f64 / 2.0).abs() < 1e-9,
                "k={k}: {lp_bound}"
            );
            let sol = BranchAndBoundSolver::new(MipSettings {
                node_limit: Some(1),
                ..exact()
            })
            .solve(&mip)
            .unwrap();
            let best = ((k - 1) / 2) as f64;
            assert_eq!(sol.report.status, MipStatus::Optimal, "k={k}");
            assert_eq!(sol.report.nodes_explored, 1);
            assert!(
                (sol.report.bound - best).abs() < 1e-9,
                "k={k}: {}",
                sol.report.bound
            );
            assert!(sol.report.bound < lp_bound - 0.5 + 1e-9);
            assert_eq!(sol.report.incumbent, Some(best));
            assert_eq!(enumerate_binary(&mip), best);
        }
    }

    #[test]
    fn odd_cycle_cuts_keep_packing_optima_exact_and_thread_independent() {
        // Unions of random odd holes with random weights: LP points are often half-integral.
        let mut rng = Rng::new(77);
        let mut tightened = 0;
        for trial in 0..30 {
            let n = 10 + trial % 5;
            let mut mip = MipModel::new(Sense::Maximize);
            for _ in 0..n {
                mip.add_binary(rng.range(1.0, 3.0)).unwrap();
            }
            let mut rows = std::collections::BTreeSet::new();
            for _ in 0..3 {
                let k = [5usize, 7][rng.int(0, 1) as usize];
                let mut perm: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    perm.swap(i, rng.int(0, i as i64) as usize);
                }
                for i in 0..k {
                    let (a, b) = (perm[i], perm[(i + 1) % k]);
                    rows.insert((a.min(b), a.max(b)));
                }
            }
            for &(a, b) in &rows {
                mip.add_row(f64::NEG_INFINITY, 1.0, &[(a, 1.0), (b, 1.0)])
                    .unwrap();
            }
            let best = enumerate_binary(&mip);
            let lp_sol = mip.lp().solve().unwrap();
            let lp_bound = mip.lp().objective_value(&lp_sol.x);
            let run = |threads: usize, node_limit: Option<u64>| {
                BranchAndBoundSolver::new(MipSettings {
                    threads,
                    seed: 3,
                    node_limit,
                    ..exact()
                })
                .solve(&mip)
                .unwrap()
            };
            let root = run(1, Some(1));
            assert!(root.report.bound >= best - 1e-9, "trial {trial}");
            tightened += usize::from(root.report.bound < lp_bound - 1e-6);
            let one = run(1, None);
            assert_eq!(one.report.status, MipStatus::Optimal, "trial {trial}");
            assert!(
                (one.report.incumbent.unwrap() - best).abs() < 1e-9,
                "trial {trial}"
            );
            assert!(mip.is_feasible(one.x.as_ref().unwrap(), 1e-9));
            let three = run(3, None);
            assert_eq!(three.x, one.x, "trial {trial}");
            assert_eq!(three.report.bound, one.report.bound);
            assert_eq!(three.report.nodes_explored, one.report.nodes_explored);
        }
        assert!(
            tightened >= 10,
            "the root cuts tightened only {tightened} bounds"
        );
    }

    #[test]
    fn mir_rounding_is_valid_on_every_integer_point() {
        // Brute force over x in {0, .., 3}^3 for random rows and divisors.
        let mut rng = Rng::new(5);
        let mut cuts = 0;
        for _ in 0..300 {
            let a: Vec<(usize, f64)> = (0..3).map(|j| (j, rng.range(-3.0, 5.0))).collect();
            let b = rng.range(0.5, 9.0);
            let delta = rng.range(0.5, 4.0);
            let Some((cut, rhs)) = mir_round(&a, b, delta) else {
                continue;
            };
            cuts += 1;
            for code in 0..64usize {
                let x = [code % 4, code / 4 % 4, code / 16].map(|v| v as f64);
                let lhs = |r: &[(usize, f64)]| r.iter().map(|&(j, c)| c * x[j]).sum::<f64>();
                if lhs(&a) <= b {
                    assert!(
                        lhs(&cut) <= rhs + 1e-9,
                        "{a:?} <= {b}, delta {delta}, x {x:?}"
                    );
                }
            }
        }
        assert!(cuts > 250);
        // On a doubled odd-cycle row it is the Chvatal-Gomory cut.
        let row: Vec<(usize, f64)> = (0..5).map(|j| (j, 2.0)).collect();
        let (cut, rhs) = mir_round(&row, 5.0, 2.0).unwrap();
        assert_eq!(rhs, 2.0);
        assert!(cut.iter().all(|e| e.1 == 1.0) && cut.len() == 5);
        assert!(mir_round(&row, 4.0, 2.0).is_none());
    }

    #[test]
    fn odd_closed_walks_reduce_to_simple_odd_cycles() {
        // Triangle 0-1-2 with an even detour 2-3-4-3-2, then a 4-cycle 0-5-6-7 glued at 0.
        let walk = vec![0, 1, 2, 3, 4, 3, 2, 0, 5, 6, 7, 0];
        let c = simple_odd_cycle(walk);
        assert!(c.len() % 2 == 1 && c.len() >= 3, "{c:?}");
        let mut s = c.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), c.len());
        assert_eq!(simple_odd_cycle(vec![4, 2, 9, 4]), vec![4, 2, 9]);
    }

    /// Whether some assignment of units to periods, or to none, meets the model of
    /// `zero_objective_schedule`, by enumeration.
    fn schedule_exists(mip: &MipModel, units: usize, t: usize) -> bool {
        let choices = (t + 1).pow(units as u32);
        (0..choices).any(|mut code| {
            let mut x = vec![0.0; units * t];
            for i in 0..units {
                // Mined from period `code % (t + 1)` on.
                x[i * t + code % (t + 1)..(i + 1) * t].fill(1.0);
                code /= t + 1;
            }
            mip.is_feasible(&x, 1e-6)
        })
    }

    /// With no objective every basis ties, and the answer is only whether a schedule exists.
    #[test]
    fn zero_objective_schedules_match_enumeration() {
        let mut rng = Rng::new(4242);
        let mut counts = [0; 2];
        for trial in 0..60 {
            let (nx, nz, t) = [(3, 2, 2), (3, 2, 3), (2, 3, 3), (3, 3, 2)][trial % 4];
            let share = [0.5, 0.7, 0.9][trial % 3];
            let lp = zero_objective_schedule(&mut rng, (nx, nz, t), share);
            let n = lp.num_cols();
            let mip = MipModel::from_lp(lp, vec![true; n]).unwrap();
            let sol = BranchAndBoundSolver::new(exact()).solve(&mip).unwrap();
            let exists = schedule_exists(&mip, nx * nz, t);
            let expected = if exists {
                MipStatus::Optimal
            } else {
                MipStatus::Infeasible
            };
            assert_eq!(sol.report.status, expected, "trial {trial}");
            assert_eq!(sol.report.nodes_failed, 0);
            assert_eq!(sol.x.is_some(), exists);
            counts[usize::from(exists)] += 1;
        }
        assert!(counts.iter().all(|&c| c > 5), "{counts:?}");
    }

    /// An iteration cap too low for many node LPs, from the parent's basis and from scratch:
    /// the search goes on, the bound stays above the optimum, and nothing unproven is claimed.
    #[test]
    fn unsolved_nodes_keep_the_bound_and_never_prove_optimality() {
        let mut rng = Rng::new(31_337);
        let mut seen = [0; 3];
        for trial in 0..120 {
            let n = 8;
            let mut mip = MipModel::new(Sense::Maximize);
            for _ in 0..n {
                mip.add_binary(rng.range(1.0, 9.0)).unwrap();
            }
            for _ in 0..5 {
                let row: Vec<(usize, f64)> = (0..n).map(|j| (j, rng.range(1.0, 6.0))).collect();
                mip.add_row(f64::NEG_INFINITY, rng.range(8.0, 14.0), &row)
                    .unwrap();
            }
            let best = (0..1u32 << n)
                .map(|code| (0..n).map(|j| f64::from(code >> j & 1)).collect::<Vec<_>>())
                .filter(|x| mip.is_feasible(x, 1e-9))
                .map(|x| mip.lp().objective_value(&x))
                .fold(0.0, f64::max);
            let mut settings = exact();
            settings.lp.max_iterations = Some(2 + trial % 6);
            let report = BranchAndBoundSolver::new(settings)
                .solve(&mip)
                .unwrap()
                .report;
            assert!(report.bound >= best - 1e-7, "trial {trial}");
            let found = report.incumbent.is_some_and(|v| (v - best).abs() <= 1e-7);
            match report.status {
                MipStatus::Optimal => assert!(found, "trial {trial}"),
                other => {
                    assert_eq!(other, MipStatus::NodeLimit, "trial {trial}");
                    assert!(report.nodes_failed > 0 && report.gap_abs > 0.0);
                    seen[usize::from(report.bound.is_finite())] += 1;
                }
            }
            seen[2] += usize::from(report.status == MipStatus::Optimal);
        }
        assert!(seen.iter().all(|&c| c > 0), "{seen:?}");
    }
}
