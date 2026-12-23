//! Pushback (phase) selection from nested shells or an expected extraction time,
//! with minimum mining and pushback width enforced by shrinking deferral.

use std::collections::BTreeMap;
use std::ops::Range;

use mineplanning_core::{
    BlockGrid, BlockValuation, EconomicModel, Layout, MineplanningError, NeumaierSum,
    evaluate_economics, from_json_str, to_json_string,
};
use mineplanning_solver::{MipSettings, PrecedenceGraph};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::morphology::{DiscRuns, MorphScratch, UnionFind, disc_offsets};
use crate::reserves::{PitReserves, evaluate_pit_reserves};
use crate::shells::NestedShellsResult;
use crate::upit::check_nodes;

/// How each bench increment is reduced to a union of minimum-width discs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidthMethod {
    /// Binary morphological opening by the pushback-width disc.
    Morphology,
    /// Per-bench disc-cover MIP solved by branch and bound.
    Mip,
}

impl WidthMethod {
    pub fn parse(s: &str) -> Result<Self, MineplanningError> {
        match s {
            "morphology" => Ok(Self::Morphology),
            "mip" => Ok(Self::Mip),
            _ => Err(MineplanningError::InvalidInput(format!(
                "width_method must be 'morphology' or 'mip'; got {s:?}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Morphology => "morphology",
            Self::Mip => "mip",
        }
    }
}

/// How the raw phase cuts were chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusteringMethod {
    /// Exact tonnage-bounded 1D weighted dynamic programming.
    Dp,
    /// Equal-tonnage shell matching, used when no partition of nested shells meets the bounds.
    ShellMatching,
}

impl ClusteringMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dp => "dp",
            Self::ShellMatching => "shell_matching",
        }
    }
}

/// Phase count, minimum widths, and tonnage window of [`select_pushbacks`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PushbackRules {
    pub num_phases: usize,
    pub min_mining_width_m: f64,
    pub min_pushback_width_m: f64,
    /// `(r_L, r_U)`: every raw phase holds between `r_L` and `r_U` times
    /// the pit tonnes over `num_phases`.
    pub tonnage_bounds_ratio: (f64, f64),
    pub split_components: bool,
    pub width_method: WidthMethod,
    pub mip: MipSettings,
}

impl PushbackRules {
    pub fn new(
        num_phases: usize,
        min_mining_width_m: f64,
        min_pushback_width_m: f64,
        tonnage_bounds_ratio: (f64, f64),
        split_components: bool,
        width_method: WidthMethod,
        mip: MipSettings,
    ) -> Result<Self, MineplanningError> {
        let rules = Self {
            num_phases,
            min_mining_width_m,
            min_pushback_width_m,
            tonnage_bounds_ratio,
            split_components,
            width_method,
            mip,
        };
        rules.validate()?;
        Ok(rules)
    }

    pub fn validate(&self) -> Result<(), MineplanningError> {
        if self.num_phases == 0 {
            return Err(MineplanningError::InvalidInput(
                "num_phases must be at least 1".into(),
            ));
        }
        for (name, w) in [
            ("min_mining_width_m", self.min_mining_width_m),
            ("min_pushback_width_m", self.min_pushback_width_m),
        ] {
            if !(w.is_finite() && w > 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be finite and > 0; got {w}"
                )));
            }
        }
        let (lo, hi) = self.tonnage_bounds_ratio;
        if !(lo.is_finite() && hi.is_finite() && (0.0..=1.0).contains(&lo) && hi >= 1.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "tonnage_bounds_ratio must satisfy 0 <= low <= 1 <= high; got ({lo}, {hi})"
            )));
        }
        self.mip.validate()
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let rules: Self = from_json_str(text, "PushbackRules")?;
        rules.validate()?;
        Ok(rules)
    }
}

/// The precedence-monotone ordering field that phases are cut from.
#[derive(Clone, Copy, Debug)]
pub enum PhaseOrdering<'a> {
    /// `v_b` is the revenue factor of the smallest shell holding block `b`;
    /// blocks outside every shell are outside the envelope.
    Shells(&'a NestedShellsResult),
    /// `v_b` is the expected extraction time quantized to 0.01 period. Non-finite
    /// times, and times above `periods + 0.5` when `periods` is given, are outside.
    ExtractionTime {
        times: &'a [f64],
        periods: Option<u32>,
    },
}

/// Width-enforced phases and their reserve tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PushbackResult {
    pub num_phases: usize,
    /// Phase `0..num_phases` of each block, or -1 outside every phase.
    pub phase_of_block: Vec<i32>,
    /// Ordering value `tau_k` closing each raw phase `S_k = {b : v_b <= tau_k}`.
    pub thresholds: Vec<f64>,
    pub clustering: ClusteringMethod,
    /// Tonnage-weighted sum of squared ordering deviations of the raw phases.
    pub cluster_objective: f64,
    /// Tonnes and value of envelope blocks deferred out of the last phase.
    pub width_loss_tonnes: f64,
    pub width_loss_value: f64,
    pub dropped_empty_phases: usize,
    /// Per width-enforced phase (before splitting), tonnes of each connected
    /// component of the increment in ascending mean ordering value.
    pub component_tonnes_per_phase: Vec<Vec<f64>>,
    /// Width-enforced phase that each output phase came from.
    pub phase_parent: Vec<i32>,
    pub reserves: PitReserves,
}

impl PushbackResult {
    pub fn phase_mask(
        &self,
        phase: usize,
        cumulative: bool,
    ) -> Result<Vec<bool>, MineplanningError> {
        if phase >= self.num_phases {
            return Err(MineplanningError::InvalidInput(format!(
                "phase {phase} is outside 0..{}",
                self.num_phases
            )));
        }
        let p = phase as i32;
        Ok(self
            .phase_of_block
            .iter()
            .map(|&q| if cumulative { q >= 0 && q <= p } else { q == p })
            .collect())
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "PushbackResult")?;
        let k = res.num_phases as i32;
        if res.phase_of_block.iter().any(|&p| p < -1 || p >= k)
            || res.phase_parent.len() != res.num_phases
        {
            return Err(MineplanningError::InvalidInput(
                "PushbackResult phase_of_block or phase_parent does not match num_phases".into(),
            ));
        }
        Ok(res)
    }
}

/// Ordering of the envelope blocks: `rank[b]` indexes `values` (ascending,
/// distinct), `u32::MAX` outside the envelope.
struct Ordering {
    rank: Vec<u32>,
    values: Vec<f64>,
}

const OUTSIDE: u32 = u32::MAX;

fn ordering(
    graph: &PrecedenceGraph,
    n: usize,
    source: PhaseOrdering,
) -> Result<Ordering, MineplanningError> {
    match source {
        PhaseOrdering::Shells(shells) => {
            let m = shells.shells.len();
            if shells.shell_of_block.len() != n || m == 0 || shells.revenue_factors.len() != m {
                return Err(MineplanningError::InvalidInput(format!(
                    "shells cover {} blocks; the block model has {n} blocks",
                    shells.shell_of_block.len()
                )));
            }
            let increasing = shells.revenue_factors.first() <= shells.revenue_factors.last();
            let mut raw_key = vec![OUTSIDE; n];
            let mut present = vec![false; m];
            let mut key_rf = vec![0.0_f64; m];
            for (b, &s) in shells.shell_of_block.iter().enumerate() {
                if s < 0 {
                    continue;
                }
                let s = s as usize;
                if s >= m {
                    return Err(MineplanningError::InvalidInput(format!(
                        "shell_of_block[{b}] = {s} is outside 0..{m}"
                    )));
                }
                let k = if increasing { s } else { m - 1 - s };
                raw_key[b] = k as u32;
                present[k] = true;
                key_rf[k] = shells.revenue_factors[s];
            }
            graph.check_covers(|b| raw_key[b] != OUTSIDE)?;
            for (b, &kb) in raw_key.iter().enumerate() {
                if kb == OUTSIDE {
                    continue;
                }
                for &p in graph.predecessors(b as u32) {
                    // `OUTSIDE == u32::MAX > kb` automatically rejects uncovered predecessors.
                    if raw_key[p as usize] > kb {
                        return Err(MineplanningError::InvalidInput(format!(
                            "the ordering is not precedence-monotone: block {b} needs block {p}, \
                             which is outside the envelope or ordered later"
                        )));
                    }
                }
            }
            let mut rank_map = vec![OUTSIDE; m];
            let mut values = Vec::with_capacity(m);
            for k in 0..m {
                if present[k] {
                    rank_map[k] = values.len() as u32;
                    values.push(key_rf[k]);
                }
            }
            for r in &mut raw_key {
                if *r != OUTSIDE {
                    *r = rank_map[*r as usize];
                }
            }
            Ok(Ordering {
                rank: raw_key,
                values,
            })
        }
        PhaseOrdering::ExtractionTime { times, periods } => {
            // Integer keys make the monotonicity check exact.
            if times.len() != n {
                return Err(MineplanningError::InvalidInput(format!(
                    "extraction_time has {} entries; the block model has {n} blocks",
                    times.len()
                )));
            }
            let mut key: Vec<Option<i64>> = vec![None; n];
            let mut key_value: BTreeMap<i64, f64> = BTreeMap::new();
            let cutoff = periods.map(|t| f64::from(t) + 0.5);
            for (b, &t) in times.iter().enumerate() {
                if !t.is_finite() || cutoff.is_some_and(|c| t > c) {
                    continue;
                }
                if t.abs() > 1e12 {
                    return Err(MineplanningError::InvalidInput(format!(
                        "extraction_time[{b}] = {t} is out of range"
                    )));
                }
                let k = (t * 100.0).round() as i64;
                key[b] = Some(k);
                key_value.insert(k, k as f64 / 100.0);
            }
            graph.check_covers(|b| key[b].is_some())?;
            for b in 0..n {
                let Some(kb) = key[b] else { continue };
                for &p in graph.predecessors(b as u32) {
                    match key[p as usize] {
                        Some(kp) if kp <= kb => {}
                        _ => {
                            return Err(MineplanningError::InvalidInput(format!(
                                "the ordering is not precedence-monotone: block {b} needs block {p}, \
                                 which is outside the envelope or ordered later"
                            )));
                        }
                    }
                }
            }
            let keys: Vec<i64> = key_value.keys().copied().collect();
            let values: Vec<f64> = key_value.values().copied().collect();
            let rank = key
                .iter()
                .map(|k| match k {
                    Some(k) => keys.binary_search(k).map(|r| r as u32).unwrap_or(OUTSIDE),
                    None => OUTSIDE,
                })
                .collect();
            Ok(Ordering { rank, values })
        }
    }
}

/// Weighted sum of squared errors of contiguous value groups from prefix sums.
struct SegmentCost {
    w: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
}

impl SegmentCost {
    fn new(values: &[f64], masses: &[f64]) -> Self {
        let total: f64 = masses.iter().sum();
        // Centring on the weighted mean limits cancellation in q - p^2 / w.
        let mean = if total > 0.0 {
            values.iter().zip(masses).map(|(v, m)| v * m).sum::<f64>() / total
        } else {
            0.0
        };
        let n = values.len();
        let (mut w, mut p, mut q) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
        for a in 0..n {
            let d = values[a] - mean;
            w[a + 1] = w[a] + masses[a];
            p[a + 1] = p[a] + masses[a] * d;
            q[a + 1] = q[a] + masses[a] * d * d;
        }
        Self { w, p, q }
    }

    #[inline]
    fn mass(&self, i: usize, j: usize) -> f64 {
        self.w[j] - self.w[i]
    }

    /// Cost of values `i..j` (half open).
    #[inline]
    fn sse(&self, i: usize, j: usize) -> f64 {
        let m = self.mass(i, j);
        if m <= 0.0 {
            return 0.0;
        }
        let p = self.p[j] - self.p[i];
        ((self.q[j] - self.q[i]) - p * p / m).max(0.0)
    }
}

fn backtrack_ends_flat(arg: &[usize], stride: usize, k: usize, mut j: usize) -> Vec<usize> {
    let mut ends = vec![0; k];
    for kk in (1..=k).rev() {
        ends[kk - 1] = j;
        j = arg[kk * stride + j];
    }
    ends
}

/// Exact tonnage-bounded 1D weighted k-means over sorted distinct `values`
/// with group masses `masses`: split `0..n` into `k` contiguous groups, each of
/// mass in `[L, U]` (`L = low * M / k`, `U = high * M / k`), minimising the total
/// weighted sum of squared deviations from group means. Returns the exclusive
/// end index of every group and the objective, or None when no split meets the bounds.
pub fn cluster_phases_dp(
    values: &[f64],
    masses: &[f64],
    k: usize,
    bounds_ratio: (f64, f64),
) -> Option<(Vec<usize>, f64)> {
    let n = values.len();
    if k == 0 || n < k || masses.len() != n {
        return None;
    }
    let cost = SegmentCost::new(values, masses);
    let total = cost.w[n];
    let lo = bounds_ratio.0 * total / k as f64;
    let hi = bounds_ratio.1 * total / k as f64;
    let tol = 1e-12 * total.abs().max(1.0);
    let inf = f64::INFINITY;
    let stride = n + 1;

    // Precompute monotone two-pointer feasible `i` windows `[win_lo[j], win_hi[j])`
    // where `lo - tol <= mass(i, j) <= hi + tol`.
    let mut win_lo = vec![0usize; stride];
    let mut win_hi = vec![0usize; stride];
    let mut ptr_lo = 0usize;
    let mut ptr_hi = 0usize;
    for j in 1..=n {
        while ptr_lo < j && cost.mass(ptr_lo, j) > hi + tol {
            ptr_lo += 1;
        }
        if ptr_hi < ptr_lo {
            ptr_hi = ptr_lo;
        }
        while ptr_hi < j && cost.mass(ptr_hi, j) >= lo - tol {
            ptr_hi += 1;
        }
        win_lo[j] = ptr_lo;
        win_hi[j] = ptr_hi;
    }

    let mut d_prev = vec![inf; stride];
    let mut d_cur = vec![inf; stride];
    let mut arg = vec![usize::MAX; (k + 1) * stride];
    d_prev[0] = 0.0;

    let use_par = n >= 256;
    for kk in 1..=k {
        d_cur[..kk].fill(inf);
        let arg_row = &mut arg[kk * stride..(kk + 1) * stride];
        let min_i = kk - 1;
        if use_par {
            d_cur[kk..=n]
                .par_iter_mut()
                .zip(arg_row[kk..=n].par_iter_mut())
                .enumerate()
                .for_each(|(off, (dj, aj))| {
                    let j = kk + off;
                    let i_start = win_lo[j].max(min_i);
                    let i_end = win_hi[j].min(j);
                    let mut best = inf;
                    let mut best_i = usize::MAX;
                    // Descending `i` with strict `<` preserves exact largest-`i` tie-breaking.
                    for i in (i_start..i_end).rev() {
                        let prev = d_prev[i];
                        if prev == inf {
                            continue;
                        }
                        let c = prev + cost.sse(i, j);
                        if c < best {
                            best = c;
                            best_i = i;
                        }
                    }
                    *dj = best;
                    *aj = best_i;
                });
        } else {
            for j in kk..=n {
                let i_start = win_lo[j].max(min_i);
                let i_end = win_hi[j].min(j);
                let mut best = inf;
                let mut best_i = usize::MAX;
                for i in (i_start..i_end).rev() {
                    let prev = d_prev[i];
                    if prev == inf {
                        continue;
                    }
                    let c = prev + cost.sse(i, j);
                    if c < best {
                        best = c;
                        best_i = i;
                    }
                }
                d_cur[j] = best;
                arg_row[j] = best_i;
            }
        }
        std::mem::swap(&mut d_prev, &mut d_cur);
    }
    if d_prev[n] == inf {
        return None;
    }
    Some((backtrack_ends_flat(&arg, stride, k, n), d_prev[n]))
}

/// Shell matching: the `k` cut ends whose cumulative masses are closest (least
/// squares) to `i * M / k`, the last cut at `n`. Uses `min(k, n)` groups.
fn match_shells(masses: &[f64], k: usize) -> Vec<usize> {
    let n = masses.len();
    let k = k.min(n);
    let mut w = vec![0.0; n + 1];
    for a in 0..n {
        w[a + 1] = w[a] + masses[a];
    }
    let total = w[n];
    let target = |i: usize| i as f64 * total / k as f64;
    let inf = f64::INFINITY;
    let stride = n + 1;
    let mut d_prev = vec![inf; stride];
    let mut d_cur = vec![inf; stride];
    let mut arg = vec![0usize; (k + 1) * stride];
    d_prev[0] = 0.0;
    for i in 1..=k {
        d_cur.fill(inf);
        let arg_row = &mut arg[i * stride..(i + 1) * stride];
        let mut best_prev = inf;
        let mut best_prev_idx = 0usize;
        for j in i..=n {
            let p = j - 1;
            if d_prev[p] < best_prev {
                best_prev = d_prev[p];
                best_prev_idx = p;
            }
            if i == k && j != n {
                continue;
            }
            if best_prev != inf {
                let c = (w[j] - target(i)).powi(2);
                d_cur[j] = best_prev + c;
                arg_row[j] = best_prev_idx;
            }
        }
        std::mem::swap(&mut d_prev, &mut d_cur);
    }
    backtrack_ends_flat(&arg, stride, k, n)
}

/// Largest subset of `set` closed under `graph`: drop every member with a
/// predecessor outside, then every dependent of a dropped member.
#[cfg(test)]
fn largest_closed_subset(graph: &PrecedenceGraph, set: &mut [bool]) {
    let mut stack: Vec<u32> = Vec::new();
    for b in 0..set.len() {
        if set[b]
            && graph
                .predecessors(b as u32)
                .iter()
                .any(|&p| !set[p as usize])
        {
            set[b] = false;
            stack.push(b as u32);
        }
    }
    while let Some(b) = stack.pop() {
        for &s in graph.successors(b) {
            if set[s as usize] {
                set[s as usize] = false;
                stack.push(s);
            }
        }
    }
}

struct Benches {
    nx: usize,
    ny: usize,
    slice_len: usize,
    is_regular: bool,
    cell: Vec<u32>,
    bench: Vec<u32>,
    nodes_of_bench: Vec<Range<usize>>,
}

impl Benches {
    fn new(grid: &BlockGrid) -> Self {
        let (nx, ny) = (grid.nx() as usize, grid.ny() as usize);
        let slice_len = nx * ny;
        let is_regular = grid.layout == Layout::Regular;
        let (cell, bench) = if is_regular {
            (Vec::new(), Vec::new())
        } else {
            let n = grid.n_blocks();
            let mut cell = Vec::with_capacity(n);
            let mut bench = Vec::with_capacity(n);
            for b in 0..n {
                let (ix, iy, iz) = grid.ijk_of_node(b);
                cell.push((ix as usize + nx * iy as usize) as u32);
                bench.push(iz);
            }
            (cell, bench)
        };
        let nodes_of_bench = (0..grid.nz()).map(|iz| grid.bench_node_range(iz)).collect();
        Self {
            nx,
            ny,
            slice_len,
            is_regular,
            cell,
            bench,
            nodes_of_bench,
        }
    }

    #[inline]
    fn cell_in_bench(&self, b: usize, z: usize) -> usize {
        if self.is_regular {
            b - z * self.slice_len
        } else {
            self.cell[b] as usize
        }
    }

    #[inline]
    fn bench_of(&self, b: usize) -> usize {
        if self.is_regular {
            b / self.slice_len
        } else {
            self.bench[b] as usize
        }
    }
}

/// Shrink the candidate cumulative phase `cand` (a closed superset of the closed
/// `prev`) until every bench increment over `prev` is a union of width discs
/// and the set is closed.
fn shrinking_deferral(
    graph: &PrecedenceGraph,
    benches: &Benches,
    disc_runs: &DiscRuns,
    prev: &[bool],
    cand: &mut [bool],
    weight: &(impl Fn(usize) -> f64 + Sync),
    rules: &PushbackRules,
) -> Result<(), MineplanningError> {
    let (nx, ny) = (benches.nx, benches.ny);
    let nz = benches.nodes_of_bench.len();
    let check_weights = rules.width_method == WidthMethod::Mip;
    let mut dirty_bench = vec![true; nz];
    let mut active_benches: Vec<usize> = Vec::with_capacity(nz);
    let mut dropped: Vec<u32> = Vec::new();
    let mut seq_scratch = MorphScratch::default();

    let process_bench = |z: usize,
                         cand: &[bool],
                         scratch: &mut MorphScratch|
     -> Result<Vec<u32>, MineplanningError> {
        let nodes = &benches.nodes_of_bench[z];
        let mut has_any = false;
        scratch.ensure(nx, ny);
        scratch.clear_input();
        for b in nodes.clone() {
            if cand[b] && !prev[b] {
                scratch.set_input(benches.cell_in_bench(b, z), nx);
                has_any = true;
            }
        }
        if !has_any {
            return Ok(Vec::new());
        }
        disc_runs.open_bits_into(nx, ny, scratch);
        let mut bench_dropped = Vec::new();
        for b in nodes.clone() {
            if cand[b] && !prev[b] {
                let cell = benches.cell_in_bench(b, z);
                if !scratch.get_output(cell, nx) {
                    bench_dropped.push(b as u32);
                } else if check_weights {
                    let w = weight(b);
                    if !(w.is_finite() && w > 0.0) {
                        return Err(MineplanningError::InvalidInput(format!(
                            "minimum-width weight of bench cell {cell} must be finite and > 0; got {w}"
                        )));
                    }
                }
            }
        }
        Ok(bench_dropped)
    };

    loop {
        active_benches.clear();
        for (z, dirty) in dirty_bench.iter_mut().enumerate() {
            if *dirty {
                active_benches.push(z);
                *dirty = false;
            }
        }
        if active_benches.is_empty() {
            return Ok(());
        }

        let per_bench_dropped: Vec<Vec<u32>> = if active_benches.len() >= 2 && nx * ny >= 64 {
            active_benches
                .par_iter()
                .map_init(MorphScratch::default, |scratch, &z| {
                    process_bench(z, cand, scratch)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            active_benches
                .iter()
                .map(|&z| process_bench(z, cand, &mut seq_scratch))
                .collect::<Result<Vec<_>, _>>()?
        };

        dropped.clear();
        for bd in per_bench_dropped {
            for b in bd {
                if cand[b as usize] {
                    cand[b as usize] = false;
                    dropped.push(b);
                }
            }
        }
        if dropped.is_empty() {
            return Ok(());
        }

        // Incremental reverse-DFS closure propagation seeded only from newly dropped blocks.
        // Opening is idempotent, so only benches that lose a block via closure propagation
        // need to be re-opened on the next pass.
        while let Some(u) = dropped.pop() {
            for &s in graph.successors(u) {
                let si = s as usize;
                if cand[si] {
                    cand[si] = false;
                    dropped.push(s);
                    if !prev[si] {
                        dirty_bench[benches.bench_of(si)] = true;
                    }
                }
            }
        }
    }
}

/// Connected components of the increment `members` (sorted block ids), joined
/// along precedence arcs and same-bench edge-adjacent cells, ordered by ascending
/// tonnage-weighted mean ordering value, then by smallest block id.
fn increment_components(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    benches: &Benches,
    members: &[usize],
    rank_value: &dyn Fn(usize) -> f64,
    tonnes: &[f64],
    pos: &mut [u32],
) -> Vec<Vec<usize>> {
    for (i, &b) in members.iter().enumerate() {
        pos[b] = i as u32;
    }
    let mut uf = UnionFind::new(members.len());
    let nx = benches.nx;
    let ny = benches.ny;
    let slice_len = benches.slice_len;
    for (i, &b) in members.iter().enumerate() {
        for &p in graph.predecessors(b as u32) {
            let j = pos[p as usize];
            if j != u32::MAX {
                uf.union(i, j as usize);
            }
        }
        if benches.is_regular {
            let c = b % slice_len;
            let iy = c / nx;
            let ix = c - iy * nx;
            if ix + 1 < nx {
                let j = pos[b + 1];
                if j != u32::MAX {
                    uf.union(i, j as usize);
                }
            }
            if iy + 1 < ny {
                let j = pos[b + nx];
                if j != u32::MAX {
                    uf.union(i, j as usize);
                }
            }
        } else {
            let (ix, iy, iz) = grid.ijk_of_node(b);
            if (ix as usize) + 1 < nx
                && let Some(nb) = grid.node_at(ix as i32 + 1, iy as i32, iz as i32)
            {
                let j = pos[nb as usize];
                if j != u32::MAX {
                    uf.union(i, j as usize);
                }
            }
            if (iy as usize) + 1 < ny
                && let Some(nb) = grid.node_at(ix as i32, iy as i32 + 1, iz as i32)
            {
                let j = pos[nb as usize];
                if j != u32::MAX {
                    uf.union(i, j as usize);
                }
            }
        }
    }
    for &b in members {
        pos[b] = u32::MAX;
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &b) in members.iter().enumerate() {
        groups.entry(uf.find(i)).or_default().push(b);
    }
    let mut comps: Vec<(f64, usize, Vec<usize>)> = groups
        .into_values()
        .map(|g| {
            let mut m = NeumaierSum::new();
            let mut mv = NeumaierSum::new();
            let mut v = NeumaierSum::new();
            for &b in &g {
                m.add(tonnes[b]);
                mv.add(tonnes[b] * rank_value(b));
                v.add(rank_value(b));
            }
            let m = m.total();
            let mean = if m > 0.0 {
                mv.total() / m
            } else {
                v.total() / g.len() as f64
            };
            (mean, g[0], g)
        })
        .collect();
    comps.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    comps.into_iter().map(|c| c.2).collect()
}

/// The columns of `grades` that are grades. Revenue and cost attributes travel in the same map.
fn reported<'a>(
    econ: &EconomicModel,
    grades: &'a BTreeMap<String, Vec<f64>>,
) -> Vec<(&'a str, &'a [f64])> {
    grades
        .iter()
        .filter(|(name, _)| !econ.is_value_attr(name))
        .map(|(name, g)| (name.as_str(), g.as_slice()))
        .collect()
}

/// Partition the envelope of `ordering` into width-enforced, precedence-closed,
/// nested phases and tabulate their reserves at `revenue_factor`.
pub fn select_pushbacks(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    rules: &PushbackRules,
    source: PhaseOrdering,
    revenue_factor: f64,
) -> Result<PushbackResult, MineplanningError> {
    rules.validate()?;
    check_nodes(grid, graph)?;
    let n = grid.n_blocks();
    let val = evaluate_economics(grid, econ, density, grades, Some(revenue_factor))?;
    let ord = ordering(graph, n, source)?;
    let nv = ord.values.len();
    if nv == 0 {
        return Err(MineplanningError::InvalidInput(
            "no block lies inside the phase envelope".into(),
        ));
    }
    let mut masses = vec![NeumaierSum::new(); nv];
    for b in 0..n {
        if ord.rank[b] != OUTSIDE {
            masses[ord.rank[b] as usize].add(val.tonnes[b]);
        }
    }
    let masses: Vec<f64> = masses.into_iter().map(|s| s.total()).collect();
    let k = rules.num_phases;
    let (ends, clustering, cluster_objective) = match cluster_phases_dp(
        &ord.values,
        &masses,
        k,
        rules.tonnage_bounds_ratio,
    ) {
        Some((ends, obj)) => (ends, ClusteringMethod::Dp, obj),
        None => match source {
            PhaseOrdering::Shells(_) => {
                let ends = match_shells(&masses, k);
                let cost = SegmentCost::new(&ord.values, &masses);
                let mut obj = 0.0;
                let mut start = 0;
                for &e in &ends {
                    obj += cost.sse(start, e);
                    start = e;
                }
                (ends, ClusteringMethod::ShellMatching, obj)
            }
            PhaseOrdering::ExtractionTime { .. } => {
                let total: f64 = masses.iter().sum();
                let (lo, hi) = rules.tonnage_bounds_ratio;
                return Err(MineplanningError::InvalidInput(format!(
                    "no partition of the extraction times into K = {k} phases keeps every phase \
                     within [L, U] = [{:.6e}, {:.6e}] t",
                    lo * total / k as f64,
                    hi * total / k as f64
                )));
            }
        },
    };
    let thresholds: Vec<f64> = ends.iter().map(|&e| ord.values[e - 1]).collect();
    let raw_k = ends.len();
    let dropped_raw = k - raw_k;

    let benches = Benches::new(grid);
    let mining_disc = disc_offsets(rules.min_mining_width_m, grid.size[0], grid.size[1]);
    let mining_runs = DiscRuns::new(&mining_disc);
    let pushback_disc = disc_offsets(rules.min_pushback_width_m, grid.size[0], grid.size[1]);
    let pushback_runs = DiscRuns::new(&pushback_disc);
    let mut prev = vec![false; n];
    let mut phases: Vec<Vec<usize>> = Vec::new();
    let mut dropped = dropped_raw;
    let v_of = |b: usize| ord.values[ord.rank[b] as usize];
    for (kk, &e) in ends.iter().enumerate() {
        let tau = thresholds[kk];
        let tau_prev = if kk == 0 {
            ord.values[0]
        } else {
            thresholds[kk - 1]
        };
        let span = tau - tau_prev;
        let mut cand: Vec<bool> = (0..n)
            .map(|b| prev[b] || (ord.rank[b] != OUTSIDE && (ord.rank[b] as usize) < e))
            .collect();
        let weight = |b: usize| val.tonnes[b].max(1e-6) * (tau - v_of(b) + span).max(1e-6);
        let active_runs = if phases.is_empty() {
            &mining_runs
        } else {
            &pushback_runs
        };
        shrinking_deferral(
            graph,
            &benches,
            active_runs,
            &prev,
            &mut cand,
            &weight,
            rules,
        )?;
        let inc: Vec<usize> = (0..n).filter(|&b| cand[b] && !prev[b]).collect();
        if inc.is_empty() {
            dropped += 1;
            continue;
        }
        phases.push(inc);
        prev = cand;
    }

    let mut loss_t = NeumaierSum::new();
    let mut loss_v = NeumaierSum::new();
    for b in 0..n {
        if ord.rank[b] != OUTSIDE && !prev[b] {
            loss_t.add(val.tonnes[b]);
            loss_v.add(val.value[b]);
        }
    }

    let mut phase_of_block = vec![-1i32; n];
    let mut component_tonnes_per_phase = Vec::with_capacity(phases.len());
    let mut phase_parent = Vec::new();
    let mut pos_scratch = vec![u32::MAX; n];
    for (p, inc) in phases.iter().enumerate() {
        let comps = increment_components(
            grid,
            graph,
            &benches,
            inc,
            &v_of,
            &val.tonnes,
            &mut pos_scratch,
        );
        component_tonnes_per_phase.push(
            comps
                .iter()
                .map(|c| NeumaierSum::sum(c.iter().map(|&b| val.tonnes[b])))
                .collect(),
        );
        let groups: Vec<&[usize]> = if rules.split_components {
            comps.iter().map(Vec::as_slice).collect()
        } else {
            vec![inc.as_slice()]
        };
        for group in groups {
            let id = phase_parent.len() as i32;
            for &b in group {
                phase_of_block[b] = id;
            }
            phase_parent.push(p as i32);
        }
    }
    let reserves = evaluate_pit_reserves(grid, &val, &reported(econ, grades), &phase_of_block)?;
    Ok(PushbackResult {
        num_phases: phase_parent.len(),
        phase_of_block,
        thresholds,
        clustering,
        cluster_objective,
        width_loss_tonnes: loss_t.total(),
        width_loss_value: loss_v.total(),
        dropped_empty_phases: dropped,
        component_tonnes_per_phase,
        phase_parent,
        reserves,
    })
}

/// Value the blocks at `revenue_factor` and tabulate the reserves of an
/// existing phase assignment (`-1` outside every phase).
pub fn evaluate_phase_reserves(
    grid: &BlockGrid,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    phase_of_block: &[i32],
    revenue_factor: f64,
) -> Result<(BlockValuation, PitReserves), MineplanningError> {
    let val = evaluate_economics(grid, econ, density, grades, Some(revenue_factor))?;
    let res = evaluate_pit_reserves(grid, &val, &reported(econ, grades), phase_of_block)?;
    Ok((val, res))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(values: &[f64], masses: &[f64], k: usize, r: (f64, f64)) -> Option<f64> {
        let n = values.len();
        let total: f64 = masses.iter().sum();
        let (lo, hi) = (r.0 * total / k as f64, r.1 * total / k as f64);
        let sse = |i: usize, j: usize| {
            let m: f64 = masses[i..j].iter().sum();
            if m <= 0.0 {
                return 0.0;
            }
            let mu = (i..j).map(|a| masses[a] * values[a]).sum::<f64>() / m;
            (i..j)
                .map(|a| masses[a] * (values[a] - mu).powi(2))
                .sum::<f64>()
        };
        let mut best: Option<f64> = None;
        let mut cuts = vec![0usize; k + 1];
        fn rec(pos: usize, k: usize, n: usize, cuts: &mut Vec<usize>, f: &mut dyn FnMut(&[usize])) {
            if pos == k {
                cuts[k] = n;
                f(cuts);
                return;
            }
            for c in cuts[pos - 1] + 1..=n - (k - pos) {
                cuts[pos] = c;
                rec(pos + 1, k, n, cuts, f);
            }
        }
        let mut eval = |cuts: &[usize]| {
            let mut total_c = 0.0;
            for w in cuts.windows(2) {
                let m: f64 = masses[w[0]..w[1]].iter().sum();
                if m < lo - 1e-9 || m > hi + 1e-9 {
                    return;
                }
                total_c += sse(w[0], w[1]);
            }
            if best.is_none_or(|b| total_c < b) {
                best = Some(total_c);
            }
        };
        if k == 1 {
            cuts[1] = n;
            eval(&cuts);
        } else {
            rec(1, k, n, &mut cuts, &mut eval);
        }
        best
    }

    #[test]
    fn dp_matches_brute_force_on_seeded_sequences() {
        let mut state = 202605u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..40 {
            let n = 4 + (next() * 9.0) as usize;
            let mut v = 1.0;
            let values: Vec<f64> = (0..n)
                .map(|_| {
                    v += 0.01 + next();
                    v
                })
                .collect();
            let masses: Vec<f64> = (0..n).map(|_| 100.0 + 900.0 * next()).collect();
            for k in 1..=4.min(n) {
                for r in [(0.0, f64::INFINITY), (0.5, 2.0), (0.8, 1.2)] {
                    let dp = cluster_phases_dp(&values, &masses, k, r);
                    let bf = brute(&values, &masses, k, r);
                    match (dp, bf) {
                        (None, None) => {}
                        (Some((_, a)), Some(b)) => {
                            assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} vs {b}")
                        }
                        (a, b) => panic!("dp {a:?} vs brute force {b:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn shell_matching_picks_closest_cumulative_tonnes() {
        assert_eq!(match_shells(&[10.0, 10.0, 80.0, 100.0], 2), vec![3, 4]);
        assert_eq!(match_shells(&[1.0, 1.0], 3), vec![1, 2]);
    }

    #[test]
    fn largest_closed_subset_drops_dependents() {
        let g = PrecedenceGraph::from_arcs(4, vec![(0, 1), (1, 2), (3, 2)]).unwrap();
        let mut set = vec![true, true, false, true];
        largest_closed_subset(&g, &mut set);
        assert_eq!(set, vec![false, false, false, false]);
        let mut set = vec![true, true, true, false];
        largest_closed_subset(&g, &mut set);
        assert_eq!(set, vec![true, true, true, false]);
    }

    #[test]
    fn rules_allow_independent_mining_and_pushback_widths() {
        let rules = PushbackRules::new(
            3,
            40.0,
            30.0,
            (0.5, 2.0),
            false,
            WidthMethod::Morphology,
            MipSettings::default(),
        )
        .unwrap();
        assert_eq!(rules.min_mining_width_m, 40.0);
        assert_eq!(rules.min_pushback_width_m, 30.0);
    }
}
