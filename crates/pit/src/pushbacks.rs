//! Pushback (phase) selection from nested shells or an expected extraction time,
//! with minimum mining and pushback width enforced by shrinking deferral.

use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, EconomicModel, MineplanningError, NeumaierSum, evaluate_economics,
};
use mineplanning_solver::{MipSettings, PrecedenceGraph};
use serde::{Deserialize, Serialize};

use crate::morphology::{disc_offsets, min_width_mip, open};
use crate::reserves::{PitReserves, evaluate_pit_reserves};
use crate::shells::NestedShellsResult;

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
        if self.min_pushback_width_m < self.min_mining_width_m {
            return Err(MineplanningError::InvalidInput(format!(
                "min_pushback_width_m ({}) must be >= min_mining_width_m ({})",
                self.min_pushback_width_m, self.min_mining_width_m
            )));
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
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let rules: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a PushbackRules JSON: {e}"))
        })?;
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
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a PushbackResult JSON: {e}"))
        })?;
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
    // Integer keys make the monotonicity check exact.
    let mut key: Vec<Option<i64>> = vec![None; n];
    let mut key_value: BTreeMap<i64, f64> = BTreeMap::new();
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
                let k = if increasing { s } else { m - 1 - s } as i64;
                key[b] = Some(k);
                key_value.insert(k, shells.revenue_factors[s]);
            }
        }
        PhaseOrdering::ExtractionTime { times, periods } => {
            if times.len() != n {
                return Err(MineplanningError::InvalidInput(format!(
                    "extraction_time has {} entries; the block model has {n} blocks",
                    times.len()
                )));
            }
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
        }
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

    fn mass(&self, i: usize, j: usize) -> f64 {
        self.w[j] - self.w[i]
    }

    /// Cost of values `i..j` (half open).
    fn sse(&self, i: usize, j: usize) -> f64 {
        let m = self.mass(i, j);
        if m <= 0.0 {
            return 0.0;
        }
        let p = self.p[j] - self.p[i];
        ((self.q[j] - self.q[i]) - p * p / m).max(0.0)
    }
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
    let mut d = vec![vec![inf; n + 1]; k + 1];
    let mut arg = vec![vec![usize::MAX; n + 1]; k + 1];
    d[0][0] = 0.0;
    for kk in 1..=k {
        for j in kk..=n {
            let mut best = inf;
            let mut best_i = usize::MAX;
            for i in (kk - 1..j).rev() {
                let m = cost.mass(i, j);
                if m > hi + tol {
                    break;
                }
                if m < lo - tol || d[kk - 1][i] == inf {
                    continue;
                }
                let c = d[kk - 1][i] + cost.sse(i, j);
                if c < best {
                    best = c;
                    best_i = i;
                }
            }
            d[kk][j] = best;
            arg[kk][j] = best_i;
        }
    }
    if d[k][n] == inf {
        return None;
    }
    let mut ends = vec![0; k];
    let mut j = n;
    for kk in (1..=k).rev() {
        ends[kk - 1] = j;
        j = arg[kk][j];
    }
    Some((ends, d[k][n]))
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
    // d[i][j]: best cost with cut i ending at j.
    let mut d = vec![vec![inf; n + 1]; k + 1];
    let mut arg = vec![vec![0usize; n + 1]; k + 1];
    d[0][0] = 0.0;
    for i in 1..=k {
        for j in i..=n {
            if i == k && j != n {
                continue;
            }
            let c = (w[j] - target(i)).powi(2);
            for prev in (i - 1)..j {
                if d[i - 1][prev] == inf {
                    continue;
                }
                let v = d[i - 1][prev] + c;
                if v < d[i][j] {
                    d[i][j] = v;
                    arg[i][j] = prev;
                }
            }
        }
    }
    let mut ends = vec![0; k];
    let mut j = n;
    for i in (1..=k).rev() {
        ends[i - 1] = j;
        j = arg[i][j];
    }
    ends
}

/// Largest subset of `set` closed under `graph`: drop every member with a
/// predecessor outside, then every dependent of a dropped member.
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
    cell: Vec<usize>,
    bench: Vec<usize>,
    nodes_of_bench: Vec<Vec<usize>>,
}

impl Benches {
    fn new(grid: &BlockGrid) -> Self {
        let (nx, ny, nz) = (grid.nx() as usize, grid.ny() as usize, grid.nz() as usize);
        let n = grid.n_blocks();
        let mut cell = Vec::with_capacity(n);
        let mut bench = Vec::with_capacity(n);
        let mut nodes_of_bench = vec![Vec::new(); nz];
        for b in 0..n {
            let (ix, iy, iz) = grid.ijk_of_node(b);
            cell.push(ix as usize + nx * iy as usize);
            bench.push(iz as usize);
            nodes_of_bench[iz as usize].push(b);
        }
        Self {
            nx,
            ny,
            cell,
            bench,
            nodes_of_bench,
        }
    }
}

/// Shrink the candidate cumulative phase `cand` (a superset of the closed
/// `prev`) until every bench increment over `prev` is a union of width discs
/// and the set is closed.
fn shrinking_deferral(
    graph: &PrecedenceGraph,
    benches: &Benches,
    disc: &[(i32, i32)],
    prev: &[bool],
    cand: &mut [bool],
    weight: &dyn Fn(usize) -> f64,
    rules: &PushbackRules,
) -> Result<(), MineplanningError> {
    let (nx, ny) = (benches.nx, benches.ny);
    let mut mask = vec![false; nx * ny];
    let mut w = vec![0.0; nx * ny];
    loop {
        let mut changed = false;
        for nodes in &benches.nodes_of_bench {
            let inc: Vec<usize> = nodes
                .iter()
                .copied()
                .filter(|&b| cand[b] && !prev[b])
                .collect();
            if inc.is_empty() {
                continue;
            }
            mask.fill(false);
            for &b in &inc {
                mask[benches.cell[b]] = true;
                w[benches.cell[b]] = weight(b);
            }
            let kept = match rules.width_method {
                WidthMethod::Morphology => open(&mask, nx, ny, disc),
                WidthMethod::Mip => min_width_mip(&mask, &w, nx, ny, disc, &rules.mip)?,
            };
            for &b in &inc {
                if !kept[benches.cell[b]] {
                    cand[b] = false;
                    changed = true;
                }
            }
        }
        let before = cand.iter().filter(|&&c| c).count();
        largest_closed_subset(graph, cand);
        changed |= cand.iter().filter(|&&c| c).count() != before;
        if !changed {
            return Ok(());
        }
    }
}

fn find(parent: &mut [usize], mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

/// Connected components of the increment `members` (sorted block ids), joined
/// along precedence arcs and same-bench edge-adjacent cells, ordered by ascending
/// tonnage-weighted mean ordering value, then by smallest block id.
fn increment_components(
    graph: &PrecedenceGraph,
    benches: &Benches,
    members: &[usize],
    rank_value: &dyn Fn(usize) -> f64,
    tonnes: &[f64],
) -> Vec<Vec<usize>> {
    let pos: std::collections::HashMap<usize, usize> =
        members.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let mut parent: Vec<usize> = (0..members.len()).collect();
    let union = |a: usize, b: usize, parent: &mut Vec<usize>| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    };
    let mut by_cell: std::collections::HashMap<(usize, usize), usize> = Default::default();
    for (i, &b) in members.iter().enumerate() {
        by_cell.insert((benches.bench[b], benches.cell[b]), i);
    }
    let nx = benches.nx;
    for (i, &b) in members.iter().enumerate() {
        for &p in graph.predecessors(b as u32) {
            if let Some(&j) = pos.get(&(p as usize)) {
                union(i, j, &mut parent);
            }
        }
        let (z, c) = (benches.bench[b], benches.cell[b]);
        let (ix, iy) = (c % nx, c / nx);
        if ix + 1 < nx
            && let Some(&j) = by_cell.get(&(z, c + 1))
        {
            union(i, j, &mut parent);
        }
        if iy + 1 < benches.ny
            && let Some(&j) = by_cell.get(&(z, c + nx))
        {
            union(i, j, &mut parent);
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..members.len() {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(members[i]);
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
    let n = grid.n_blocks();
    if graph.n_nodes() as usize != n {
        return Err(MineplanningError::InvalidInput(format!(
            "graph has {} nodes; the block model has {n} blocks",
            graph.n_nodes()
        )));
    }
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
    let (ends, clustering) = match cluster_phases_dp(
        &ord.values,
        &masses,
        k,
        rules.tonnage_bounds_ratio,
    ) {
        Some((ends, _)) => (ends, ClusteringMethod::Dp),
        None => match source {
            PhaseOrdering::Shells(_) => (match_shells(&masses, k), ClusteringMethod::ShellMatching),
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
    let cost = SegmentCost::new(&ord.values, &masses);
    let mut cluster_objective = 0.0;
    let mut start = 0;
    for &e in &ends {
        cluster_objective += cost.sse(start, e);
        start = e;
    }
    let thresholds: Vec<f64> = ends.iter().map(|&e| ord.values[e - 1]).collect();
    let raw_k = ends.len();
    let dropped_raw = k - raw_k;

    let benches = Benches::new(grid);
    let disc = disc_offsets(rules.min_pushback_width_m, grid.size[0], grid.size[1]);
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
        shrinking_deferral(graph, &benches, &disc, &prev, &mut cand, &weight, rules)?;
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
    for (p, inc) in phases.iter().enumerate() {
        let comps = increment_components(graph, &benches, inc, &v_of, &val.tonnes);
        component_tonnes_per_phase.push(
            comps
                .iter()
                .map(|c| {
                    let mut s = NeumaierSum::new();
                    for &b in c {
                        s.add(val.tonnes[b]);
                    }
                    s.total()
                })
                .collect(),
        );
        if rules.split_components {
            for c in comps {
                let id = phase_parent.len() as i32;
                for b in c {
                    phase_of_block[b] = id;
                }
                phase_parent.push(p as i32);
            }
        } else {
            let id = phase_parent.len() as i32;
            for &b in inc {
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
    fn rules_reject_a_pushback_width_below_the_mining_width() {
        let err = PushbackRules::new(
            3,
            40.0,
            30.0,
            (0.5, 2.0),
            false,
            WidthMethod::Morphology,
            MipSettings::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("min_pushback_width_m"));
    }
}
