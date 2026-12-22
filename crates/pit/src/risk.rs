//! Pit risk over grade realisations: one ultimate pit per realisation, block mining
//! probabilities, probability shells, the spread and downside risk of block-set totals over
//! realisations, and the frontier of pits that trade expected value against downside risk.

use std::collections::HashMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, DestinationKind, EconomicModel, Layout, MemoryBudget,
    MineplanningError, NeumaierSum, ScenarioAttributes, Table, check_density, check_probabilities,
    from_json_str, is_air_density, to_json_string,
};
use mineplanning_solver::{
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, SolveRecord,
    pseudoflow::{run_workspace, scaled_tie_threshold},
    solve_max_closure,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::upit::{
    InducedSubgraph, PitResult, check_nodes, induce_subgraph, pit_result_from_valuation,
    pit_summary_columns, solve_closure_step, solve_closure_step_with_threshold,
};

/// Probabilities sum to 1 within this tolerance (as in `evaluate_expected_economics`), so
/// thresholds on summed probabilities use it too.
const PROBABILITY_TOL: f64 = 1e-9;

/// Destination routing tie threshold, matching `mineplanning_core::economics`.
const ROUTE_TIE_EPS: f64 = 1e-12;

/// Tile width in blocks for L1/L2-friendly block-major scenario passes.
const BLOCK_TILE: usize = 512;

/// Tile width in f64 elements (16 KB) for L1-resident parallel AVX2+FMA GEMV.
const GEMV_TILE: usize = 2048;

/// Lower-tail share of the probability behind the CVaR when the caller gives none.
pub const DEFAULT_TAIL: f64 = 0.1;

#[derive(Clone, Copy)]
struct EvalDest {
    index: usize,
    kind: DestinationKind,
    unit_cost: f64,
    mining: f64,
    depth: f64,
    z_ref: f64,
    scale_rec_net: f64,
    rev_coeff: f64,
    recovery: f64,
    scale: f64,
    grade_slot: Option<usize>,
    revenue_slot: Option<usize>,
    cost_slot: Option<usize>,
}

struct EvalAttr {
    name: String,
    signed: bool,
}

impl EvalAttr {
    #[inline]
    fn check(&self, value: f64, i: usize) -> Result<(), MineplanningError> {
        if value.is_finite() && (self.signed || value >= 0.0) {
            return Ok(());
        }
        let floor = if self.signed { "" } else { " and >= 0" };
        Err(MineplanningError::InvalidInput(format!(
            "attribute {} at block {i} must be finite{floor} on a rock block",
            self.name
        )))
    }
}

struct ScenarioEvalPlan<'a> {
    rho_stride: usize,
    lambda: f64,
    eval_dests: Vec<EvalDest>,
    attributes: Vec<EvalAttr>,
    grade_cols: Vec<(&'a [f64], usize)>,
    any_depth_cost: bool,
    has_value_attrs: bool,
}

#[inline]
fn scenario_at(stride: usize, i: usize, k: usize) -> usize {
    if stride == 0 { i } else { i * stride + k }
}

fn scenario_stride(len: usize, n: usize, s: usize, what: &str) -> Result<usize, MineplanningError> {
    if len == n {
        Ok(0)
    } else if len == n * s {
        Ok(s)
    } else {
        Err(MineplanningError::InvalidInput(format!(
            "{what} has {len} values; pass N = {n} or N * S = {} block-major values",
            n * s
        )))
    }
}

impl<'a> ScenarioEvalPlan<'a> {
    fn build(
        grid: &BlockGrid,
        econ: &EconomicModel,
        attrs: &ScenarioAttributes<'a>,
        revenue_factor: f64,
    ) -> Result<Self, MineplanningError> {
        if !(revenue_factor.is_finite() && revenue_factor > 0.0) {
            return Err(MineplanningError::InvalidInput(
                "revenue_factor must be finite and > 0".into(),
            ));
        }
        grid.check_level_benches("depth costs")?;
        let (n, s) = (grid.n_blocks(), attrs.n_scenarios);
        let rho_stride = scenario_stride(attrs.density.len(), n, s, "density")?;
        let default_z = grid.top_centroid_z();
        let mut attributes: Vec<EvalAttr> = Vec::new();
        let mut slot_of = |name: &String, signed: bool| -> Result<usize, MineplanningError> {
            if !attrs.grades.contains_key(name.as_str()) {
                return Err(MineplanningError::InvalidInput(format!(
                    "attribute {name} is not on the block model"
                )));
            }
            if let Some(slot) = attributes.iter().position(|a| &a.name == name) {
                attributes[slot].signed &= signed;
                return Ok(slot);
            }
            attributes.push(EvalAttr {
                name: name.clone(),
                signed,
            });
            Ok(attributes.len() - 1)
        };

        let mut eval_dests = Vec::with_capacity(econ.destinations().len());
        for (index, dest) in econ.destinations().iter().enumerate() {
            let grade_slot = match dest.kind {
                DestinationKind::Waste => None,
                DestinationKind::Process => {
                    let name = dest.grade_attr.as_ref().ok_or_else(|| {
                        MineplanningError::InvalidInput(format!(
                            "process destination {} needs grade_attr",
                            dest.name
                        ))
                    })?;
                    Some(slot_of(name, false)?)
                }
            };
            let revenue_slot = match &dest.revenue_per_t_attr {
                Some(name) => Some(slot_of(name, false)?),
                None => None,
            };
            let cost_slot = match &dest.cost_per_t_attr {
                Some(name) => Some(slot_of(name, true)?),
                None => None,
            };
            let scale_rec_net = dest.grade_scale * dest.recovery * (dest.price - dest.selling_cost);
            eval_dests.push(EvalDest {
                index,
                kind: dest.kind,
                unit_cost: dest.mining_cost_per_t + dest.processing_cost_per_t,
                mining: dest.mining_cost_per_t,
                depth: dest.depth_cost_per_t_m,
                z_ref: dest.reference_z.unwrap_or(default_z),
                scale_rec_net,
                rev_coeff: revenue_factor * scale_rec_net,
                recovery: dest.recovery,
                scale: dest.grade_scale,
                grade_slot,
                revenue_slot,
                cost_slot,
            });
        }
        eval_dests.sort_by(|a, b| {
            let rank = |k: DestinationKind| match k {
                DestinationKind::Waste => 0,
                DestinationKind::Process => 1,
            };
            rank(a.kind)
                .cmp(&rank(b.kind))
                .then(a.unit_cost.total_cmp(&b.unit_cost))
                .then(a.index.cmp(&b.index))
        });

        let mut grade_cols = Vec::with_capacity(attributes.len());
        for EvalAttr { name, .. } in &attributes {
            let col = attrs
                .grades
                .get(name.as_str())
                .expect("attribute checked above")
                .as_slice();
            grade_cols.push((
                col,
                scenario_stride(col.len(), n, s, &format!("grade {name}"))?,
            ));
        }
        let any_depth_cost = eval_dests.iter().any(|d| d.depth != 0.0);
        let has_value_attrs = eval_dests
            .iter()
            .any(|d| d.revenue_slot.is_some() || d.cost_slot.is_some());
        Ok(Self {
            rho_stride,
            lambda: revenue_factor,
            eval_dests,
            attributes,
            grade_cols,
            any_depth_cost,
            has_value_attrs,
        })
    }
}

#[inline]
fn route_fast(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    for (pos, dest) in dests.iter().enumerate() {
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => (tonnes * (-dest.mining), 0.0),
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has grade"));
                (tonnes * (grade * dest.rev_coeff - dest.unit_cost), grade)
            }
        };
        let replace = !has_best || f > best_f + ROUTE_TIE_EPS * 1.0_f64.max(best_f.abs());
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

#[inline]
fn route_general_depth(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
    lambda: f64,
    depth_adj: &[f64],
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    let use_depth = !depth_adj.is_empty();
    for (pos, dest) in dests.iter().enumerate() {
        let d_adj = if use_depth { depth_adj[pos] } else { 0.0 };
        let cost_extra = dest.cost_slot.map_or(0.0, &attribute);
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => {
                let mining = dest.mining + d_adj + cost_extra;
                (-tonnes * mining, 0.0)
            }
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has grade"));
                let rev_extra = dest.revenue_slot.map_or(0.0, &attribute);
                let revenue = tonnes * (grade * dest.scale_rec_net) + tonnes * rev_extra;
                let cost = tonnes * (dest.unit_cost + d_adj + cost_extra);
                (lambda * revenue - cost, grade)
            }
        };
        let replace = !has_best || f > best_f + ROUTE_TIE_EPS * 1.0_f64.max(best_f.abs());
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

#[inline]
fn min_key_err<K: Ord>(
    a: Option<(K, MineplanningError)>,
    b: Option<(K, MineplanningError)>,
) -> Option<(K, MineplanningError)> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ea), Some(eb)) => Some(if ea.0 <= eb.0 { ea } else { eb }),
    }
}

fn tag_realisation_error(k: usize, err: MineplanningError) -> MineplanningError {
    match err {
        MineplanningError::InvalidInput(msg) => {
            MineplanningError::InvalidInput(format!("realisation {k}: {msg}"))
        }
        other => other,
    }
}

/// Band contraction `[X_min, X_max]` such that every closure with elementwise weights in
/// `[w_min, w_max]` (and tie threshold `<= eps_hi`) satisfies `X_min <= X <= X_max`.
struct BandContraction {
    x_min: Vec<bool>,
    band: InducedSubgraph,
}

fn build_band_contraction(
    graph: &PrecedenceGraph,
    w_min: &[f64],
    w_max: &[f64],
    eps_hi: f64,
    rule: SelectionRule,
) -> Result<BandContraction, MineplanningError> {
    let n = graph.n_nodes() as usize;
    graph.check_covers(|i| w_max[i] > 0.0)?;
    let out_off = graph.out_offsets();
    let in_off = graph.in_offsets();
    let node_guard = |i: usize| -> f64 {
        let deg = (out_off[i + 1] - out_off[i]) + (in_off[i + 1] - in_off[i]);
        eps_hi * (3.0 + f64::from(deg))
    };

    // Solve inclusive upper bound X_max with positive degree guard on covered blocks.
    let w_max_guard: Vec<f64> = (0..n)
        .map(|i| {
            if graph.covers(i as u32) {
                w_max[i] + node_guard(i)
            } else {
                w_max[i]
            }
        })
        .collect();
    let mut ws_max = PseudoflowWorkspace::with_tie_threshold(graph, &w_max_guard, eps_hi)?;
    run_workspace(graph, &mut ws_max, rule, false)?;
    let x_max = ws_max.closure_mask(graph);

    let sub_max = induce_subgraph(graph, &x_max, None)?;
    if sub_max.nodes.is_empty() {
        return Ok(BandContraction {
            x_min: vec![false; n],
            band: sub_max,
        });
    }

    // Solve strict lower bound X_min inside G[X_max] with negative degree guard.
    let w_min_sub: Vec<f64> = sub_max
        .nodes
        .iter()
        .map(|&orig| w_min[orig as usize] - node_guard(orig as usize))
        .collect();
    let mut ws_min = PseudoflowWorkspace::with_tie_threshold(&sub_max.graph, &w_min_sub, eps_hi)?;
    run_workspace(&sub_max.graph, &mut ws_min, rule, false)?;
    let sub_x_min = ws_min.closure_mask(&sub_max.graph);

    let mut x_min = vec![false; n];
    let mut keep_band = vec![false; sub_max.nodes.len()];
    for (u, &in_min) in sub_x_min.iter().enumerate() {
        if in_min {
            x_min[sub_max.nodes[u] as usize] = true;
        } else {
            keep_band[u] = true;
        }
    }
    let band = induce_subgraph(&sub_max.graph, &keep_band, Some(&sub_max.nodes))?;
    Ok(BandContraction { x_min, band })
}

#[inline]
fn use_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Scalar FMA GEMV tile: `out[j] = sum_k weights[k] * cols[k][base + j]`.
fn gemv_tile_scalar(weights: &[f64], cols: &[Vec<f64>], base: usize, out: &mut [f64]) {
    out.fill(0.0);
    let len = out.len();
    for (&wk, col) in weights.iter().zip(cols) {
        if wk == 0.0 {
            continue;
        }
        let src = &col[base..base + len];
        for j in 0..len {
            out[j] = wk.mul_add(src[j], out[j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile_avx2_fma(weights: &[f64], cols: &[Vec<f64>], base: usize, out: &mut [f64]) {
    use std::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};

    out.fill(0.0);
    let len = out.len();
    if len == 0 {
        return;
    }
    let out_ptr = out.as_mut_ptr();
    let s = weights.len();
    let mut k = 0usize;

    // Unroll 4 scenarios per pass to cut L1 load/store traffic on `out` by 4x.
    while k + 4 <= s {
        let (w0, w1, w2, w3) = (weights[k], weights[k + 1], weights[k + 2], weights[k + 3]);
        if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
            k += 4;
            continue;
        }
        // SAFETY: `base + len <= col.len()` is guaranteed by caller; pointer offsets stay in bounds.
        let (c0, c1, c2, c3) = unsafe {
            (
                cols[k].as_ptr().add(base),
                cols[k + 1].as_ptr().add(base),
                cols[k + 2].as_ptr().add(base),
                cols[k + 3].as_ptr().add(base),
            )
        };
        let (vw0, vw1, vw2, vw3) = (
            _mm256_set1_pd(w0),
            _mm256_set1_pd(w1),
            _mm256_set1_pd(w2),
            _mm256_set1_pd(w3),
        );
        let mut j = 0usize;
        while j + 8 <= len {
            unsafe {
                let mut a0 = _mm256_loadu_pd(out_ptr.add(j));
                let mut a1 = _mm256_loadu_pd(out_ptr.add(j + 4));
                a0 = _mm256_fmadd_pd(vw0, _mm256_loadu_pd(c0.add(j)), a0);
                a1 = _mm256_fmadd_pd(vw0, _mm256_loadu_pd(c0.add(j + 4)), a1);
                a0 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(c1.add(j)), a0);
                a1 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(c1.add(j + 4)), a1);
                a0 = _mm256_fmadd_pd(vw2, _mm256_loadu_pd(c2.add(j)), a0);
                a1 = _mm256_fmadd_pd(vw2, _mm256_loadu_pd(c2.add(j + 4)), a1);
                a0 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(c3.add(j)), a0);
                a1 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(c3.add(j + 4)), a1);
                _mm256_storeu_pd(out_ptr.add(j), a0);
                _mm256_storeu_pd(out_ptr.add(j + 4), a1);
            }
            j += 8;
        }
        while j + 4 <= len {
            unsafe {
                let mut a0 = _mm256_loadu_pd(out_ptr.add(j));
                a0 = _mm256_fmadd_pd(vw0, _mm256_loadu_pd(c0.add(j)), a0);
                a0 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(c1.add(j)), a0);
                a0 = _mm256_fmadd_pd(vw2, _mm256_loadu_pd(c2.add(j)), a0);
                a0 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(c3.add(j)), a0);
                _mm256_storeu_pd(out_ptr.add(j), a0);
            }
            j += 4;
        }
        while j < len {
            let mut acc = out[j];
            acc = w0.mul_add(cols[k][base + j], acc);
            acc = w1.mul_add(cols[k + 1][base + j], acc);
            acc = w2.mul_add(cols[k + 2][base + j], acc);
            acc = w3.mul_add(cols[k + 3][base + j], acc);
            out[j] = acc;
            j += 1;
        }
        k += 4;
    }

    while k < s {
        let wk = weights[k];
        if wk != 0.0 {
            let ck = unsafe { cols[k].as_ptr().add(base) };
            let vwk = _mm256_set1_pd(wk);
            let mut j = 0usize;
            while j + 4 <= len {
                unsafe {
                    let a = _mm256_loadu_pd(out_ptr.add(j));
                    let v = _mm256_loadu_pd(ck.add(j));
                    _mm256_storeu_pd(out_ptr.add(j), _mm256_fmadd_pd(vwk, v, a));
                }
                j += 4;
            }
            while j < len {
                out[j] = wk.mul_add(cols[k][base + j], out[j]);
                j += 1;
            }
        }
        k += 1;
    }
}

/// Tiled parallel weighted column sum `out[i] = sum_k weights[k] * cols[k][i]` using AVX2+FMA
/// when available, with exact scalar FMA fallback.
fn gemv_weighted_sum(weights: &[f64], cols: &[Vec<f64>], out: &mut [f64]) {
    let avx2 = use_avx2_fma();
    let run_tile = |tile_idx: usize, tile_out: &mut [f64]| {
        let base = tile_idx * GEMV_TILE;
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: runtime AVX2 + FMA feature detection succeeded.
            unsafe {
                gemv_tile_avx2_fma(weights, cols, base, tile_out);
            }
            return;
        }
        let _ = avx2;
        gemv_tile_scalar(weights, cols, base, tile_out);
    };

    if out.len() >= GEMV_TILE * 2 {
        out.par_chunks_mut(GEMV_TILE)
            .enumerate()
            .for_each(|(tile_idx, tile_out)| run_tile(tile_idx, tile_out));
    } else {
        for (tile_idx, tile_out) in out.chunks_mut(GEMV_TILE).enumerate() {
            run_tile(tile_idx, tile_out);
        }
    }
}

/// One ultimate pit per realisation and the mining probability of each block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealisationPits {
    /// Probability of each realisation.
    pub probabilities: Vec<f64>,
    /// `pits[s]`: the maximum closure on the block values of realisation `s`.
    pub pits: Vec<PitResult>,
    /// `sum_s p_s [i in pits[s]]`, summed in realisation order.
    pub mining_probability: Vec<f64>,
}

impl RealisationPits {
    /// Probability shells `P_q`: the blocks whose mining probability is at least `q`
    /// (less 1e-9), one mask per `q` in `(0, 1]`. A mined block's predecessors are mined
    /// in every realisation that mines it, so their probability is never lower and each
    /// `P_q` is a closure; a larger `q` gives a subset.
    pub fn probability_shells(&self, qs: &[f64]) -> Result<Vec<Vec<bool>>, MineplanningError> {
        if let Some(q) = qs.iter().find(|q| !(**q > 0.0 && **q <= 1.0)) {
            return Err(MineplanningError::InvalidInput(format!(
                "probability shell thresholds must lie in (0, 1]; got {q}"
            )));
        }
        Ok(qs
            .iter()
            .map(|&q| {
                self.mining_probability
                    .iter()
                    .map(|&p| p >= q - PROBABILITY_TOL)
                    .collect()
            })
            .collect())
    }

    /// One row per realisation: its probability and its pit's totals.
    pub fn to_table(&self) -> Table {
        let mut columns = vec![
            Column::i32("realisation", (0..self.pits.len() as i32).collect()),
            Column::f64("probability", None, self.probabilities.clone()),
        ];
        columns.extend(pit_summary_columns(self.pits.iter(), true));
        Table::new(columns)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "RealisationPits")?;
        let n = res.mining_probability.len();
        if res.pits.is_empty()
            || res.pits.len() != res.probabilities.len()
            || res.pits.iter().any(|p| p.mask.len() != n)
        {
            return Err(MineplanningError::InvalidInput(
                "RealisationPits needs one pit per probability, each with one entry per block"
                    .into(),
            ));
        }
        check_probabilities(&res.probabilities)?;
        Ok(res)
    }
}

/// Totals of each block set in each realisation, with their spread.
#[derive(Clone, Debug, PartialEq)]
pub struct SetRiskProfile {
    /// One row per set: `set`, `blocks`, and for each total its probability-weighted
    /// `_mean`, its `_min` and `_max` over realisations of positive probability, and one
    /// `_p<percent>` column per quantile.
    pub summary: Table,
    /// One row per set and realisation: `set`, `realisation`, `probability` and the totals.
    pub by_realisation: Table,
}

const TOTALS: [(&str, &str); 5] = [
    ("total_tonnes", "t"),
    ("ore_tonnes", "t"),
    ("contained_metal", "t"),
    ("recovered_metal", "t"),
    ("value", "currency"),
];

/// Solve one ultimate pit per realisation of `attrs` at `revenue_factor` (pseudoflow on
/// each realisation's best-destination block values) and count the mining probability of
/// every block.
pub fn solve_realisation_pits(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<RealisationPits, MineplanningError> {
    check_nodes(grid, graph)?;
    let n = grid.n_blocks();
    let probabilities = attrs.validate_probabilities(n)?;
    let s = probabilities.len();
    let plan = ScenarioEvalPlan::build(grid, econ, attrs, revenue_factor)?;
    let volume = grid.cell_volume();
    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);
    let fast_no_depth = !plan.any_depth_cost && !plan.has_value_attrs;
    let n_dest = econ.destinations().len();

    // Compute all S realisations' block values + destination_idx + per-block [w_min, w_max]
    // in ONE parallel block-major pass (zero strided cache misses).
    let mut val_values: Vec<Vec<f64>> = (0..s).map(|_| vec![0.0; n]).collect();
    let mut dest_idxs: Vec<Vec<i32>> = (0..s).map(|_| vec![-1i32; n]).collect();
    let mut w_min = vec![0.0_f64; n];
    let mut w_max = vec![0.0_f64; n];

    let n_chunks = n.div_ceil(BLOCK_TILE);
    let mut val_chunks: Vec<Vec<&mut [f64]>> =
        (0..n_chunks).map(|_| Vec::with_capacity(s)).collect();
    let mut dest_chunks: Vec<Vec<&mut [i32]>> =
        (0..n_chunks).map(|_| Vec::with_capacity(s)).collect();
    for row in &mut val_values {
        for (c, sl) in row.chunks_mut(BLOCK_TILE).enumerate() {
            val_chunks[c].push(sl);
        }
    }
    for row in &mut dest_idxs {
        for (c, sl) in row.chunks_mut(BLOCK_TILE).enumerate() {
            dest_chunks[c].push(sl);
        }
    }

    let first_err = val_chunks
        .into_par_iter()
        .zip(dest_chunks.into_par_iter())
        .zip(w_min.par_chunks_mut(BLOCK_TILE))
        .zip(w_max.par_chunks_mut(BLOCK_TILE))
        .enumerate()
        .map(
            |(chunk, (((mut v_cols, mut d_cols), min_c), max_c))| -> Option<((usize, usize), MineplanningError)> {
                let base = chunk * BLOCK_TILE;
                let len = min_c.len();
                let mut err: Option<((usize, usize), MineplanningError)> = None;
                let mut record_err = |k: usize, i: usize, e: MineplanningError| {
                    let cand = (k, i);
                    if err.as_ref().is_none_or(|(prev, _)| cand < *prev) {
                        err = Some((cand, tag_realisation_error(k, e)));
                    }
                };
                let mut depth_adj = if plan.any_depth_cost {
                    vec![0.0_f64; n_dest]
                } else {
                    Vec::new()
                };
                let mut iz = if plan.any_depth_cost && is_regular {
                    (base / slice_len) as u32
                } else {
                    0
                };
                let mut rem = if plan.any_depth_cost && is_regular {
                    slice_len - (base % slice_len)
                } else {
                    0
                };
                let mut z = if plan.any_depth_cost && is_regular {
                    grid.centroid_z(iz)
                } else {
                    0.0
                };

                for j in 0..len {
                    let i = base + j;
                    let cur_z = if !plan.any_depth_cost {
                        0.0
                    } else if is_regular {
                        let cz = z;
                        rem -= 1;
                        if rem == 0 {
                            iz += 1;
                            rem = slice_len;
                            z = grid.centroid_z(iz);
                        }
                        cz
                    } else {
                        grid.centroid_z(grid.ijk_of_node(i).2)
                    };
                    if plan.any_depth_cost {
                        for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                            depth_adj[d_pos] = if d.depth != 0.0 {
                                d.depth * (d.z_ref - cur_z).max(0.0)
                            } else {
                                0.0
                            };
                        }
                    }

                    if plan.rho_stride == 0 {
                        let rho = match check_density(attrs.density[i], i) {
                            Ok(r) => r,
                            Err(e) => {
                                record_err(0, i, e);
                                continue;
                            }
                        };
                        if is_air_density(rho) {
                            min_c[j] = 0.0;
                            max_c[j] = 0.0;
                            continue;
                        }
                        let tonnes = rho * volume;
                        let mut b_min = f64::INFINITY;
                        let mut b_max = f64::NEG_INFINITY;
                        for k in 0..s {
                            let mut attr_bad = false;
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    record_err(k, i, e);
                                    attr_bad = true;
                                    break;
                                }
                            }
                            if attr_bad {
                                continue;
                            }
                            let (v, d_idx, _, _, _) = if fast_no_depth {
                                route_fast(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    &depth_adj,
                                )
                            };
                            v_cols[k][j] = v;
                            d_cols[k][j] = d_idx;
                            if v < b_min {
                                b_min = v;
                            }
                            if v > b_max {
                                b_max = v;
                            }
                        }
                        min_c[j] = b_min;
                        max_c[j] = b_max;
                    } else {
                        let rho_row = i * plan.rho_stride;
                        let mut b_min = f64::INFINITY;
                        let mut b_max = f64::NEG_INFINITY;
                        for k in 0..s {
                            let rho = match check_density(attrs.density[rho_row + k], i) {
                                Ok(r) => r,
                                Err(e) => {
                                    record_err(k, i, e);
                                    continue;
                                }
                            };
                            if is_air_density(rho) {
                                if 0.0 < b_min {
                                    b_min = 0.0;
                                }
                                if 0.0 > b_max {
                                    b_max = 0.0;
                                }
                                continue;
                            }
                            let mut attr_bad = false;
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    record_err(k, i, e);
                                    attr_bad = true;
                                    break;
                                }
                            }
                            if attr_bad {
                                continue;
                            }
                            let tonnes = rho * volume;
                            let (v, d_idx, _, _, _) = if fast_no_depth {
                                route_fast(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    &depth_adj,
                                )
                            };
                            v_cols[k][j] = v;
                            d_cols[k][j] = d_idx;
                            if v < b_min {
                                b_min = v;
                            }
                            if v > b_max {
                                b_max = v;
                            }
                        }
                        min_c[j] = b_min;
                        max_c[j] = b_max;
                    }
                }
                err
            },
        )
        .reduce(|| None, min_key_err);
    if let Some((_, err)) = first_err {
        return Err(err);
    }

    let is_process: Vec<bool> = econ
        .destinations()
        .iter()
        .map(|d| d.kind == DestinationKind::Process)
        .collect();
    let rho_stride = plan.rho_stride;

    let build_pit =
        |k: usize, mask: Vec<bool>, values_k: &[f64], dest_k: Vec<i32>, record: SolveRecord| {
            let mut total_tonnes = NeumaierSum::new();
            let mut ore_tonnes = NeumaierSum::new();
            let mut waste_tonnes = NeumaierSum::new();
            let mut total_value = NeumaierSum::new();
            for (i, &in_pit) in mask.iter().enumerate() {
                if in_pit {
                    let d = dest_k[i];
                    let (t, o) = if d < 0 {
                        (0.0, 0.0)
                    } else {
                        let t = attrs.density[scenario_at(rho_stride, i, k)] * volume;
                        let o = if is_process[d as usize] { t } else { 0.0 };
                        (t, o)
                    };
                    total_tonnes.add(t);
                    ore_tonnes.add(o);
                    waste_tonnes.add(t - o);
                    total_value.add(values_k[i]);
                }
            }
            let tot_t = total_tonnes.total();
            let ore_t = ore_tonnes.total();
            let waste_t = waste_tonnes.total();
            let strip_ratio = if ore_t > 0.0 { waste_t / ore_t } else { 0.0 };
            PitResult {
                revenue_factor,
                mask,
                total_tonnes: tot_t,
                ore_tonnes: ore_t,
                waste_tonnes: waste_t,
                strip_ratio,
                total_value: total_value.total(),
                destination_idx: dest_k,
                record,
            }
        };

    let pits: Vec<PitResult> = if s == 1 {
        let dest_0 = dest_idxs.into_iter().next().unwrap();
        let (mask, _, record) = solve_max_closure(graph, &val_values[0], rule)?;
        vec![build_pit(0, mask, &val_values[0], dest_0, record)]
    } else {
        let eps_k: Vec<f64> = val_values
            .par_iter()
            .map(|v| scaled_tie_threshold(v))
            .collect();
        let eps_hi = eps_k.iter().copied().fold(0.0_f64, f64::max);
        let contraction = build_band_contraction(graph, &w_min, &w_max, eps_hi, rule)?;

        // Cap parallel solve batch size to fit inside available RAM budget.
        let band_n = contraction.band.nodes.len();
        let band_arcs = contraction.band.graph.n_arcs();
        let ws_bytes = (band_n as u64)
            .saturating_mul(64)
            .saturating_add((band_arcs as u64).saturating_mul(16))
            .max(1);
        let budget = MemoryBudget::resolve(None).bytes();
        let max_concurrent = (budget / ws_bytes).max(1) as usize;
        let solve_one = |k: usize,
                         values_k: &[f64],
                         dest_k: Vec<i32>|
         -> Result<PitResult, MineplanningError> {
            if band_n == 0 {
                let record = SolveRecord {
                    variant_used: match rule {
                        SelectionRule::HighestLabel => SelectionRule::HighestLabel,
                        SelectionRule::LowestLabel | SelectionRule::Race => {
                            SelectionRule::LowestLabel
                        }
                    },
                    solve_time_s: 0.0,
                    warm_started: false,
                    mergers: 0,
                };
                return Ok(build_pit(
                    k,
                    contraction.x_min.clone(),
                    values_k,
                    dest_k,
                    record,
                ));
            }
            let sub_w: Vec<f64> = contraction
                .band
                .nodes
                .iter()
                .map(|&u| values_k[u as usize])
                .collect();
            let mut ws =
                PseudoflowWorkspace::with_tie_threshold(&contraction.band.graph, &sub_w, eps_k[k])?;
            let record = run_workspace(&contraction.band.graph, &mut ws, rule, false)?;
            let sub_mask = ws.closure_mask(&contraction.band.graph);
            let mut mask = contraction.x_min.clone();
            for (u, &on) in sub_mask.iter().enumerate() {
                if on {
                    mask[contraction.band.nodes[u] as usize] = true;
                }
            }
            Ok(build_pit(k, mask, values_k, dest_k, record))
        };

        let items: Vec<(usize, Vec<f64>, Vec<i32>)> = val_values
            .into_iter()
            .zip(dest_idxs)
            .enumerate()
            .map(|(k, (v, d))| (k, v, d))
            .collect();
        if max_concurrent <= 1 {
            items
                .into_iter()
                .map(|(k, v, d)| solve_one(k, &v, d))
                .collect::<Result<Vec<_>, _>>()?
        } else if max_concurrent >= s {
            items
                .into_par_iter()
                .map(|(k, v, d)| solve_one(k, &v, d))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let mut out = Vec::with_capacity(s);
            let mut iter = items.into_iter();
            loop {
                let batch: Vec<_> = iter.by_ref().take(max_concurrent).collect();
                if batch.is_empty() {
                    break;
                }
                let solved: Vec<PitResult> = batch
                    .into_par_iter()
                    .map(|(k, v, d)| solve_one(k, &v, d))
                    .collect::<Result<Vec<_>, _>>()?;
                out.extend(solved);
            }
            out
        }
    };

    // Plain sums in exact realisation order `0..s`, parallelized across blocks.
    let mut mining_probability = vec![0.0_f64; n];
    if n >= 4096 {
        mining_probability
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(chunk, out_c)| {
                let base = chunk * 4096;
                for (k, &p) in probabilities.iter().enumerate() {
                    let mask = &pits[k].mask[base..base + out_c.len()];
                    for (m, &mined) in out_c.iter_mut().zip(mask) {
                        if mined {
                            *m += p;
                        }
                    }
                }
            });
    } else {
        for (k, &p) in probabilities.iter().enumerate() {
            for (m, &mined) in mining_probability.iter_mut().zip(&pits[k].mask) {
                if mined {
                    *m += p;
                }
            }
        }
    }

    Ok(RealisationPits {
        probabilities,
        pits,
        mining_probability,
    })
}

/// Total tonnes, ore tonnes, contained and recovered metal, and value of every block set in
/// every realisation of `attrs` at `revenue_factor`, with the mean, minimum, maximum and
/// the given `quantiles` (strictly increasing in `[0, 1]`) over realisations. A quantile
/// is the smallest total whose cumulative probability reaches it. The downside columns of
/// the value use each set's expected value as target and a tail of [`DEFAULT_TAIL`]; see
/// [`evaluate_set_risk_with`].
pub fn evaluate_set_risk(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    sets: &[&[bool]],
    revenue_factor: f64,
    quantiles: &[f64],
) -> Result<SetRiskProfile, MineplanningError> {
    evaluate_set_risk_with(
        grid,
        econ,
        attrs,
        sets,
        revenue_factor,
        quantiles,
        None,
        DEFAULT_TAIL,
    )
}

/// [`evaluate_set_risk`] with the `target` and the tail `alpha` of the downside columns
/// `value_target`, `value_semi_deviation`, `value_cvar` and `value_cv` (see
/// [`DownsideRisk`]). A `target` of None measures each set against its own expected value.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_set_risk_with(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    sets: &[&[bool]],
    revenue_factor: f64,
    quantiles: &[f64],
    target: Option<f64>,
    alpha: f64,
) -> Result<SetRiskProfile, MineplanningError> {
    check_downside(target, alpha)?;
    let n = grid.n_blocks();
    if sets.is_empty() {
        return Err(MineplanningError::InvalidInput(
            "pass at least one block set".into(),
        ));
    }
    if let Some(k) = sets.iter().position(|m| m.len() != n) {
        return Err(MineplanningError::InvalidInput(format!(
            "block set {k} has {} entries; the block model has {n} blocks",
            sets[k].len()
        )));
    }
    if quantiles.iter().any(|q| !(0.0..=1.0).contains(q))
        || quantiles.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(MineplanningError::InvalidInput(format!(
            "quantiles must be strictly increasing in [0, 1]; got {quantiles:?}"
        )));
    }
    let labels: Vec<String> = quantiles
        .iter()
        .map(|q| format!("p{}", (q * 1e8).round() / 1e6))
        .collect();
    if labels.windows(2).any(|w| w[0] == w[1]) {
        return Err(MineplanningError::InvalidInput(format!(
            "quantiles {quantiles:?} give two columns the same percent label"
        )));
    }
    let probabilities = attrs.validate_probabilities(n)?;
    let s = probabilities.len();
    let plan = ScenarioEvalPlan::build(grid, econ, attrs, revenue_factor)?;
    let volume = grid.cell_volume();
    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);
    let fast_no_depth = !plan.any_depth_cost && !plan.has_value_attrs;
    let n_dest = econ.destinations().len();
    let n_sets = sets.len();

    let mut any_set = vec![false; n];
    for set in sets {
        for (a, &on) in any_set.iter_mut().zip(set.iter()) {
            *a |= on;
        }
    }

    // Bound tile memory to ~10 MB while keeping exact block-major L1/L2 locality and exact
    // 0..N NeumaierSum accumulation order per (set, realisation).
    let tile_size = (256 * 1024 / s.max(1)).clamp(64, 1024);
    // sums[k * n_sets + set_idx] holds [tonnes, ore, cont, rec, value]
    let mut sums: Vec<[NeumaierSum; 5]> = vec![[NeumaierSum::new(); 5]; s * n_sets];
    // Per-tile flat buffer: scenario `k` owns `5 * tile_len` entries `[ton, ore, cont, rec, val]`.
    let mut tile_buf = vec![0.0_f64; s * 5 * tile_size];
    let mut active_in_tile: Vec<Vec<u32>> = vec![Vec::new(); n_sets];
    let mut first_err: Option<((usize, usize), MineplanningError)> = None;

    for base in (0..n).step_by(tile_size) {
        let tlen = (n - base).min(tile_size);
        let tile_stride = 5 * tlen;

        // Pre-extract mined block offsets within this tile for each set.
        for (set_idx, set) in sets.iter().enumerate() {
            let out = &mut active_in_tile[set_idx];
            out.clear();
            for (local_i, &on) in set[base..base + tlen].iter().enumerate() {
                if on {
                    out.push(local_i as u32);
                }
            }
        }

        // Step 1: validate every block in `base..base + tlen` across all scenarios in block-major
        // order, and route active blocks into the tile buffer.
        let sub_chunk = 64usize;
        let n_sub = tlen.div_ceil(sub_chunk);
        // Split tile_buf[..s * tile_stride] into mutable views per sub-chunk? Even cleaner:
        // transpose a tiny sub-chunk [sub_len] per thread or write into disjoint slices.
        // Here we produce per-sub-chunk routed blocks for active entries only when parallelizing.
        let tile_err = if tlen >= 128 && s >= 2 {
            // Each sub-chunk processes `sub_chunk` blocks in block-major order and returns
            // `(sub_base, active_offsets, packed_5_fields_per_active_per_k)`.
            let sub_results: Vec<(
                Option<((usize, usize), MineplanningError)>,
                Vec<u32>,
                Vec<[f64; 5]>,
            )> = (0..n_sub)
                .into_par_iter()
                .map(|sc| {
                    let s_start = sc * sub_chunk;
                    let s_end = (s_start + sub_chunk).min(tlen);
                    let mut local_err: Option<((usize, usize), MineplanningError)> = None;
                    let mut record_err = |k: usize, i: usize, e: MineplanningError| {
                        let cand = (k, i);
                        if local_err.as_ref().is_none_or(|(prev, _)| cand < *prev) {
                            local_err = Some((cand, tag_realisation_error(k, e)));
                        }
                    };
                    let mut depth_adj = if plan.any_depth_cost {
                        vec![0.0_f64; n_dest]
                    } else {
                        Vec::new()
                    };
                    let mut active_locals = Vec::new();
                    let mut packed = Vec::new();
                    for local_i in s_start..s_end {
                        let i = base + local_i;
                        let is_active = any_set[i];
                        if plan.any_depth_cost && is_active {
                            let cur_z = if is_regular {
                                grid.centroid_z((i / slice_len) as u32)
                            } else {
                                grid.centroid_z(grid.ijk_of_node(i).2)
                            };
                            for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                                depth_adj[d_pos] = if d.depth != 0.0 {
                                    d.depth * (d.z_ref - cur_z).max(0.0)
                                } else {
                                    0.0
                                };
                            }
                        }
                        if is_active {
                            active_locals.push(local_i as u32);
                            packed.resize(packed.len() + s, [0.0; 5]);
                        }
                        let row_base = packed.len().saturating_sub(s);
                        if plan.rho_stride == 0 {
                            let rho = match check_density(attrs.density[i], i) {
                                Ok(r) => r,
                                Err(e) => {
                                    record_err(0, i, e);
                                    continue;
                                }
                            };
                            if is_air_density(rho) {
                                continue;
                            }
                            let tonnes = rho * volume;
                            for k in 0..s {
                                let mut bad = false;
                                for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                    if let Err(e) =
                                        plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                    {
                                        record_err(k, i, e);
                                        bad = true;
                                        break;
                                    }
                                }
                                if bad || !is_active {
                                    continue;
                                }
                                let (v, _, ore, cont, rec) = if fast_no_depth {
                                    route_fast(
                                        tonnes,
                                        |slot| {
                                            let (col, st) = plan.grade_cols[slot];
                                            col[scenario_at(st, i, k)]
                                        },
                                        &plan.eval_dests,
                                    )
                                } else {
                                    route_general_depth(
                                        tonnes,
                                        |slot| {
                                            let (col, st) = plan.grade_cols[slot];
                                            col[scenario_at(st, i, k)]
                                        },
                                        &plan.eval_dests,
                                        plan.lambda,
                                        &depth_adj,
                                    )
                                };
                                packed[row_base + k] = [tonnes, ore, cont, rec, v];
                            }
                        } else {
                            let rho_row = i * plan.rho_stride;
                            for k in 0..s {
                                let rho = match check_density(attrs.density[rho_row + k], i) {
                                    Ok(r) => r,
                                    Err(e) => {
                                        record_err(k, i, e);
                                        continue;
                                    }
                                };
                                if is_air_density(rho) {
                                    continue;
                                }
                                let mut bad = false;
                                for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                    if let Err(e) =
                                        plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                    {
                                        record_err(k, i, e);
                                        bad = true;
                                        break;
                                    }
                                }
                                if bad || !is_active {
                                    continue;
                                }
                                let tonnes = rho * volume;
                                let (v, _, ore, cont, rec) = if fast_no_depth {
                                    route_fast(
                                        tonnes,
                                        |slot| {
                                            let (col, st) = plan.grade_cols[slot];
                                            col[scenario_at(st, i, k)]
                                        },
                                        &plan.eval_dests,
                                    )
                                } else {
                                    route_general_depth(
                                        tonnes,
                                        |slot| {
                                            let (col, st) = plan.grade_cols[slot];
                                            col[scenario_at(st, i, k)]
                                        },
                                        &plan.eval_dests,
                                        plan.lambda,
                                        &depth_adj,
                                    )
                                };
                                packed[row_base + k] = [tonnes, ore, cont, rec, v];
                            }
                        }
                    }
                    (local_err, active_locals, packed)
                })
                .collect();

            let mut merged_err: Option<((usize, usize), MineplanningError)> = None;
            for (e, active_locals, packed) in sub_results {
                merged_err = min_key_err(merged_err, e);
                if merged_err.is_some() {
                    continue;
                }
                for (a_idx, &local_i) in active_locals.iter().enumerate() {
                    let li = local_i as usize;
                    let src_row = &packed[a_idx * s..(a_idx + 1) * s];
                    for k in 0..s {
                        let dst = k * tile_stride;
                        let vals = src_row[k];
                        tile_buf[dst + li] = vals[0];
                        tile_buf[dst + tlen + li] = vals[1];
                        tile_buf[dst + 2 * tlen + li] = vals[2];
                        tile_buf[dst + 3 * tlen + li] = vals[3];
                        tile_buf[dst + 4 * tlen + li] = vals[4];
                    }
                }
            }
            merged_err
        } else {
            let mut local_err: Option<((usize, usize), MineplanningError)> = None;
            let mut record_err = |k: usize, i: usize, e: MineplanningError| {
                let cand = (k, i);
                if local_err.as_ref().is_none_or(|(prev, _)| cand < *prev) {
                    local_err = Some((cand, tag_realisation_error(k, e)));
                }
            };
            let mut depth_adj = if plan.any_depth_cost {
                vec![0.0_f64; n_dest]
            } else {
                Vec::new()
            };
            for local_i in 0..tlen {
                let i = base + local_i;
                let is_active = any_set[i];
                if plan.any_depth_cost && is_active {
                    let cur_z = if is_regular {
                        grid.centroid_z((i / slice_len) as u32)
                    } else {
                        grid.centroid_z(grid.ijk_of_node(i).2)
                    };
                    for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                        depth_adj[d_pos] = if d.depth != 0.0 {
                            d.depth * (d.z_ref - cur_z).max(0.0)
                        } else {
                            0.0
                        };
                    }
                }
                if plan.rho_stride == 0 {
                    let rho = match check_density(attrs.density[i], i) {
                        Ok(r) => r,
                        Err(e) => {
                            record_err(0, i, e);
                            continue;
                        }
                    };
                    if is_air_density(rho) {
                        if is_active {
                            for k in 0..s {
                                let dst = k * tile_stride;
                                tile_buf[dst + local_i] = 0.0;
                                tile_buf[dst + tlen + local_i] = 0.0;
                                tile_buf[dst + 2 * tlen + local_i] = 0.0;
                                tile_buf[dst + 3 * tlen + local_i] = 0.0;
                                tile_buf[dst + 4 * tlen + local_i] = 0.0;
                            }
                        }
                        continue;
                    }
                    let tonnes = rho * volume;
                    for k in 0..s {
                        let mut bad = false;
                        for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                            if let Err(e) =
                                plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                            {
                                record_err(k, i, e);
                                bad = true;
                                break;
                            }
                        }
                        if bad || !is_active {
                            continue;
                        }
                        let (v, _, ore, cont, rec) = if fast_no_depth {
                            route_fast(
                                tonnes,
                                |slot| {
                                    let (col, st) = plan.grade_cols[slot];
                                    col[scenario_at(st, i, k)]
                                },
                                &plan.eval_dests,
                            )
                        } else {
                            route_general_depth(
                                tonnes,
                                |slot| {
                                    let (col, st) = plan.grade_cols[slot];
                                    col[scenario_at(st, i, k)]
                                },
                                &plan.eval_dests,
                                plan.lambda,
                                &depth_adj,
                            )
                        };
                        let dst = k * tile_stride;
                        tile_buf[dst + local_i] = tonnes;
                        tile_buf[dst + tlen + local_i] = ore;
                        tile_buf[dst + 2 * tlen + local_i] = cont;
                        tile_buf[dst + 3 * tlen + local_i] = rec;
                        tile_buf[dst + 4 * tlen + local_i] = v;
                    }
                } else {
                    let rho_row = i * plan.rho_stride;
                    for k in 0..s {
                        let rho = match check_density(attrs.density[rho_row + k], i) {
                            Ok(r) => r,
                            Err(e) => {
                                record_err(k, i, e);
                                continue;
                            }
                        };
                        if is_air_density(rho) {
                            if is_active {
                                let dst = k * tile_stride;
                                tile_buf[dst + local_i] = 0.0;
                                tile_buf[dst + tlen + local_i] = 0.0;
                                tile_buf[dst + 2 * tlen + local_i] = 0.0;
                                tile_buf[dst + 3 * tlen + local_i] = 0.0;
                                tile_buf[dst + 4 * tlen + local_i] = 0.0;
                            }
                            continue;
                        }
                        let mut bad = false;
                        for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                            if let Err(e) =
                                plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                            {
                                record_err(k, i, e);
                                bad = true;
                                break;
                            }
                        }
                        if bad || !is_active {
                            continue;
                        }
                        let tonnes = rho * volume;
                        let (v, _, ore, cont, rec) = if fast_no_depth {
                            route_fast(
                                tonnes,
                                |slot| {
                                    let (col, st) = plan.grade_cols[slot];
                                    col[scenario_at(st, i, k)]
                                },
                                &plan.eval_dests,
                            )
                        } else {
                            route_general_depth(
                                tonnes,
                                |slot| {
                                    let (col, st) = plan.grade_cols[slot];
                                    col[scenario_at(st, i, k)]
                                },
                                &plan.eval_dests,
                                plan.lambda,
                                &depth_adj,
                            )
                        };
                        let dst = k * tile_stride;
                        tile_buf[dst + local_i] = tonnes;
                        tile_buf[dst + tlen + local_i] = ore;
                        tile_buf[dst + 2 * tlen + local_i] = cont;
                        tile_buf[dst + 3 * tlen + local_i] = rec;
                        tile_buf[dst + 4 * tlen + local_i] = v;
                    }
                }
            }
            local_err
        };

        first_err = min_key_err(first_err, tile_err);
        if first_err.is_some() {
            // Continue validating remaining tiles only if an earlier realisation index could fail.
            if first_err.as_ref().is_some_and(|((k, _), _)| *k == 0) {
                break;
            }
            continue;
        }

        // Step 2: accumulate each (realisation, set) in exact ascending block order.
        let tile_slice = &tile_buf[..s * tile_stride];
        if s * n_sets >= 16 && tlen >= 64 {
            sums.par_chunks_mut(n_sets)
                .enumerate()
                .for_each(|(k, k_sums)| {
                    let src = &tile_slice[k * tile_stride..(k + 1) * tile_stride];
                    let f0 = &src[0..tlen];
                    let f1 = &src[tlen..2 * tlen];
                    let f2 = &src[2 * tlen..3 * tlen];
                    let f3 = &src[3 * tlen..4 * tlen];
                    let f4 = &src[4 * tlen..5 * tlen];
                    for (set_idx, acc) in k_sums.iter_mut().enumerate() {
                        for &li in &active_in_tile[set_idx] {
                            let idx = li as usize;
                            acc[0].add(f0[idx]);
                            acc[1].add(f1[idx]);
                            acc[2].add(f2[idx]);
                            acc[3].add(f3[idx]);
                            acc[4].add(f4[idx]);
                        }
                    }
                });
        } else {
            for (k, k_sums) in sums.chunks_mut(n_sets).enumerate() {
                let src = &tile_slice[k * tile_stride..(k + 1) * tile_stride];
                let f0 = &src[0..tlen];
                let f1 = &src[tlen..2 * tlen];
                let f2 = &src[2 * tlen..3 * tlen];
                let f3 = &src[3 * tlen..4 * tlen];
                let f4 = &src[4 * tlen..5 * tlen];
                for (set_idx, acc) in k_sums.iter_mut().enumerate() {
                    for &li in &active_in_tile[set_idx] {
                        let idx = li as usize;
                        acc[0].add(f0[idx]);
                        acc[1].add(f1[idx]);
                        acc[2].add(f2[idx]);
                        acc[3].add(f3[idx]);
                        acc[4].add(f4[idx]);
                    }
                }
            }
        }
    }

    if let Some((_, err)) = first_err {
        return Err(err);
    }

    // totals[set][total][realisation]
    let mut totals = vec![[(); 5].map(|_| vec![0.0; s]); n_sets];
    for k in 0..s {
        for set_idx in 0..n_sets {
            let acc = &sums[k * n_sets + set_idx];
            for t in 0..5 {
                totals[set_idx][t][k] = acc[t].total();
            }
        }
    }

    let mut summary = vec![
        Column::i32("set", (0..n_sets as i32).collect()),
        Column::i64(
            "blocks",
            sets.iter()
                .map(|m| m.iter().filter(|&&b| b).count() as i64)
                .collect(),
        ),
    ];
    for (t, (name, unit)) in TOTALS.iter().enumerate() {
        let stats: Vec<Vec<f64>> = totals
            .iter()
            .map(|set| spread(&set[t], &probabilities, quantiles))
            .collect();
        let stat_names = ["mean", "min", "max"]
            .into_iter()
            .map(String::from)
            .chain(labels.iter().cloned());
        for (j, stat) in stat_names.enumerate() {
            summary.push(Column::f64(
                format!("{name}_{stat}"),
                Some(unit),
                stats.iter().map(|v| v[j]).collect(),
            ));
        }
    }
    // totals[set][4] is the value.
    let downside: Vec<DownsideRisk> = totals
        .iter()
        .map(|set| downside(&set[4], &probabilities, target, alpha).0)
        .collect();
    let risk_col = |name: &str, f: fn(&DownsideRisk) -> f64| {
        Column::f64(name, Some("currency"), downside.iter().map(f).collect())
    };
    summary.push(risk_col("value_target", |d| d.target));
    summary.push(risk_col("value_semi_deviation", |d| d.semi_deviation));
    summary.push(risk_col("value_cvar", |d| d.cvar));
    summary.push(Column::f64(
        "value_cv",
        None,
        downside
            .iter()
            .map(DownsideRisk::coefficient_of_variation)
            .collect(),
    ));

    let mut by_realisation = vec![
        Column::i32(
            "set",
            (0..n_sets as i32)
                .flat_map(|k| std::iter::repeat_n(k, s))
                .collect(),
        ),
        Column::i32(
            "realisation",
            (0..n_sets).flat_map(|_| 0..s as i32).collect(),
        ),
        Column::f64("probability", None, probabilities.repeat(n_sets)),
    ];
    for (t, (name, unit)) in TOTALS.iter().enumerate() {
        by_realisation.push(Column::f64(
            *name,
            Some(unit),
            totals
                .iter()
                .flat_map(|set| set[t].iter().copied())
                .collect(),
        ));
    }
    Ok(SetRiskProfile {
        summary: Table::new(summary),
        by_realisation: Table::new(by_realisation),
    })
}

/// Downside risk of the values `V_l` that one block set takes over the realisations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DownsideRisk {
    /// `sum_l p_l V_l`.
    pub expected_value: f64,
    /// Target `T` of the semi-deviation: the caller's, or the expected value.
    pub target: f64,
    /// `sqrt(sum_l p_l max(0, T - V_l)^2)`.
    pub semi_deviation: f64,
    /// Mean value over the worst `alpha` share of the probability; the realisation that
    /// crosses `alpha` counts for the part below it.
    pub cvar: f64,
    /// `sqrt(sum_l p_l (V_l - expected_value)^2)`.
    pub std_deviation: f64,
}

impl DownsideRisk {
    /// Standard deviation over expected value; NaN where the expected value is 0.
    pub fn coefficient_of_variation(&self) -> f64 {
        if self.expected_value == 0.0 {
            f64::NAN
        } else {
            self.std_deviation / self.expected_value
        }
    }
}

/// [`DownsideRisk`] of `values` under `probabilities` (non-negative, summing to 1). A
/// `target` of None measures the shortfalls below the expected value; `alpha` in `(0, 1]`
/// is the tail share of the CVaR.
pub fn downside_risk(
    values: &[f64],
    probabilities: &[f64],
    target: Option<f64>,
    alpha: f64,
) -> Result<DownsideRisk, MineplanningError> {
    if values.is_empty() || values.len() != probabilities.len() {
        return Err(MineplanningError::InvalidInput(format!(
            "downside_risk needs one probability per value and at least one; got {} values and {} probabilities",
            values.len(),
            probabilities.len()
        )));
    }
    if let Some(k) = values.iter().position(|v| !v.is_finite()) {
        return Err(MineplanningError::InvalidInput(format!(
            "values[{k}] is not finite"
        )));
    }
    check_probabilities(probabilities)?;
    check_downside(target, alpha)?;
    Ok(downside(values, probabilities, target, alpha).0)
}

fn check_downside(target: Option<f64>, alpha: f64) -> Result<(), MineplanningError> {
    if target.is_some_and(|t| !t.is_finite()) {
        return Err(MineplanningError::InvalidInput(
            "target must be finite".into(),
        ));
    }
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(MineplanningError::InvalidInput(format!(
            "alpha must be in (0, 1]; got {alpha}"
        )));
    }
    Ok(())
}

fn sorted_positive_indices(x: &[f64], p: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).filter(|&k| p[k] > 0.0).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
    order
}

/// [`DownsideRisk`] of `x` under `p`, and the shortfall `max(0, T - x_l)` of each realisation.
/// Without a `target` the shortfalls and the standard deviation come from the deviations
/// above the smallest value, so values that are all equal give exactly zero.
fn downside(x: &[f64], p: &[f64], target: Option<f64>, alpha: f64) -> (DownsideRisk, Vec<f64>) {
    let weighted =
        |f: &dyn Fn(usize) -> f64| NeumaierSum::sum(p.iter().enumerate().map(|(k, &pk)| pk * f(k)));
    let expected_value = weighted(&|k| x[k]);
    let order = sorted_positive_indices(x, p);
    let base = x[order[0]];
    let above = weighted(&|k| x[k] - base);
    let shortfall: Vec<f64> = x
        .iter()
        .map(|&v| match target {
            Some(t) => (t - v).max(0.0),
            None => (above - (v - base)).max(0.0),
        })
        .collect();
    let (mut tail, mut left) = (NeumaierSum::new(), alpha);
    for &k in &order {
        let share = p[k].min(left);
        tail.add(share * x[k]);
        left -= share;
        if left <= 0.0 {
            break;
        }
    }
    let risk = DownsideRisk {
        expected_value,
        target: target.unwrap_or(expected_value),
        semi_deviation: weighted(&|k| shortfall[k] * shortfall[k]).sqrt(),
        // `left` stays above zero only when rounding leaves the probabilities short of `alpha`.
        cvar: tail.total() / (alpha - left),
        std_deviation: weighted(&|k| (x[k] - base - above).powi(2)).sqrt(),
    };
    (risk, shortfall)
}

/// Settings of [`pit_risk_frontier`].
#[derive(Clone, Debug, PartialEq)]
pub struct FrontierOptions {
    /// Target `T` of the semi-deviation; None measures each pit against its own expected value.
    pub target: Option<f64>,
    /// Tail share of the reported CVaR, in `(0, 1]`.
    pub alpha: f64,
    /// Risk aversions `kappa > 0`, strictly increasing; None uses [`default_risk_aversions`].
    pub risk_aversions: Option<Vec<f64>>,
    /// Most closures solved at one risk aversion.
    pub max_iterations: usize,
    /// Carry the pseudoflow forest from one solve to the next.
    pub warm_start: bool,
}

impl Default for FrontierOptions {
    fn default() -> Self {
        Self {
            target: None,
            alpha: DEFAULT_TAIL,
            risk_aversions: None,
            max_iterations: 20,
            warm_start: true,
        }
    }
}

/// 33 risk aversions from 0.01 to 100, eight per decade.
pub fn default_risk_aversions() -> Vec<f64> {
    (0..=32)
        .map(|j| 10f64.powf(-2.0 + j as f64 / 8.0))
        .collect()
}

/// One pit of a [`PitRiskFrontier`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontierPit {
    /// The closure with its totals on the expected-value block weights, as
    /// [`crate::solve_ultimate_pit_expected`] reports them, and the record of the solve that
    /// returned it.
    pub pit: PitResult,
    /// `V_l`: the value of the pit in each realisation.
    pub realisation_values: Vec<f64>,
    pub risk: DownsideRisk,
    /// Break-even `kappa` against the pit before: the expected value given up per unit of
    /// semi-deviation removed. The pit has the largest `EV - kappa * semi-deviation` of the
    /// solved closures from this `kappa` up to that of the next pit. 0 for the first pit.
    pub risk_aversion: f64,
    /// The `w_l` of the solve that returned the pit: it is the minimal maximum closure of
    /// the block weights `sum_l w_l v_{b,l}`. All 0 for the empty pit, which needs no solve.
    pub scenario_weights: Vec<f64>,
    /// No closure with at most this pit's semi-deviation has an expected value higher by
    /// more than this. At 0 no closure has both more expected value and less semi-deviation.
    pub lagrangian_gap: f64,
}

/// Pits with the largest `EV - kappa * semi-deviation` among the solved closures for some
/// risk aversion `kappa >= 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PitRiskFrontier {
    /// Probability of each realisation.
    pub probabilities: Vec<f64>,
    /// The caller's target; None when each pit is measured against its own expected value.
    pub target: Option<f64>,
    /// Tail share of the CVaR.
    pub alpha: f64,
    /// By descending expected value, so by descending semi-deviation.
    pub points: Vec<FrontierPit>,
    /// Maximum closures solved, the expected-value pit included.
    pub solves: usize,
}

impl PitRiskFrontier {
    /// One row per pit.
    pub fn to_table(&self) -> Table {
        let col = |name: &str, unit: Option<&str>, f: fn(&FrontierPit) -> f64| {
            Column::f64(name, unit, self.points.iter().map(f).collect())
        };
        let mut columns = vec![
            Column::i32("point", (0..self.points.len() as i32).collect()),
            col("risk_aversion", None, |p| p.risk_aversion),
        ];
        columns.extend(pit_summary_columns(
            self.points.iter().map(|p| &p.pit),
            false,
        ));
        columns.extend([
            col("expected_value", Some("currency"), |p| {
                p.risk.expected_value
            }),
            col("target", Some("currency"), |p| p.risk.target),
            col("semi_deviation", Some("currency"), |p| {
                p.risk.semi_deviation
            }),
            col("cvar", Some("currency"), |p| p.risk.cvar),
            col("cv", None, |p| p.risk.coefficient_of_variation()),
            col("lagrangian_gap", Some("currency"), |p| p.lagrangian_gap),
        ]);
        Table::new(columns)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "PitRiskFrontier")?;
        check_probabilities(&res.probabilities)?;
        check_downside(res.target, res.alpha)?;
        let s = res.probabilities.len();
        let n = res.points.first().map_or(0, |p| p.pit.mask.len());
        if res.points.is_empty()
            || res.points.iter().any(|p| {
                p.pit.mask.len() != n
                    || p.realisation_values.len() != s
                    || p.scenario_weights.len() != s
            })
        {
            return Err(MineplanningError::InvalidInput(
                "PitRiskFrontier needs at least one pit, each with one entry per block and one value and weight per realisation"
                    .into(),
            ));
        }
        Ok(res)
    }
}

#[derive(Clone)]
struct Candidate {
    mask: Vec<bool>,
    values: Vec<f64>,
    risk: DownsideRisk,
    record: SolveRecord,
    weights: Vec<f64>,
}

impl Candidate {
    /// `EV - kappa * semi-deviation`.
    fn relaxed(&self, kappa: f64) -> f64 {
        self.risk.expected_value - kappa * self.risk.semi_deviation
    }
}

/// Keep `c` unless a kept pit has at least its expected value and at most its
/// semi-deviation, and drop the pits `c` beats that way.
fn offer(front: &mut Vec<Candidate>, c: Candidate) {
    let beats = |a: &Candidate, b: &Candidate| {
        a.risk.expected_value >= b.risk.expected_value
            && a.risk.semi_deviation <= b.risk.semi_deviation
    };
    if !front.iter().any(|kept| beats(kept, &c)) {
        front.retain(|kept| !beats(&c, kept));
        front.push(c);
    }
}

/// Pits that trade expected value against semi-deviation below a target, found by
/// Lagrangian relaxation of the shortfall of each realisation (after Deutsch, Deutsch and
/// Deutsch, AusIMM Strategic Mine Planning 2026 proceedings, p343 to p345).
///
/// With `V_l(X)` the value of pit `X` in realisation `l`, `s_l = max(0, T - V_l)` its
/// shortfall and `SD = sqrt(sum_l p_l s_l^2)`, a risk aversion `kappa` sets the relaxed
/// objective `F(X) = sum_l p_l V_l - kappa SD`, concave in the `V_l`. Its gradient at a
/// point `c` is one weight per realisation, `w_l = p_l + mu_l` with the multiplier
/// `mu_l = kappa p_l s_l(c) / SD(c) >= 0`. When `T` is the pit's own expected value the
/// target moves with the pit, and `w_l` loses `kappa p_l sum_k p_k s_k(c) / SD(c)`. One
/// pseudoflow solve returns the minimal maximum closure `X` of the block weights
/// `sum_l w_l v_{b,l}`, and by concavity `F(c) + sum_l w_l (V_l(X) - c_l)` bounds `F` from
/// above over every closure.
///
/// The sweep starts at the expected-value pit and walks `risk_aversions` upward. At each
/// `kappa` it starts from the best pit solved so far for `F` and takes Frank-Wolfe steps:
/// solve at the gradient of the current point, then move the point toward the values of
/// the new pit. A first solve that returns the starting pit proves that it maximizes `F`,
/// and the sweep moves on; otherwise it takes `max_iterations` solves. The sweep ends at a
/// `kappa` whose best pit has no semi-deviation. Every solved closure is valued in every
/// realisation, and so is the empty pit.
///
/// The result holds the closures that maximize `F` among the solved ones for some
/// `kappa >= 0`. `lagrangian_gap` is the smallest bound on `F` over the swept `kappa`, less
/// the `F` of the pit: no closure with at most the pit's semi-deviation has an expected
/// value higher by more than it. At 0 no closure has both more expected value and less
/// semi-deviation. A pit that maximizes `F` for no `kappa` is not returned even when no
/// closure beats it on both criteria (the gap problem of p345). Working memory is one
/// value per block and realisation.
pub fn pit_risk_frontier(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    revenue_factor: f64,
    rule: SelectionRule,
    options: &FrontierOptions,
) -> Result<PitRiskFrontier, MineplanningError> {
    check_nodes(grid, graph)?;
    check_downside(options.target, options.alpha)?;
    let default_ladder;
    let ladder: &[f64] = match &options.risk_aversions {
        Some(given) => given,
        None => {
            default_ladder = default_risk_aversions();
            &default_ladder
        }
    };
    if ladder.iter().any(|v| !(v.is_finite() && *v > 0.0))
        || ladder.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(MineplanningError::InvalidInput(format!(
            "risk_aversions must be finite, > 0 and strictly increasing; got {ladder:?}"
        )));
    }
    if options.max_iterations == 0 {
        return Err(MineplanningError::InvalidInput(
            "max_iterations must be at least 1".into(),
        ));
    }
    let n = grid.n_blocks();
    let p = attrs.validate_probabilities(n)?;
    let s = p.len();
    let plan = ScenarioEvalPlan::build(grid, econ, attrs, revenue_factor)?;
    MemoryBudget::resolve(None).ensure(
        8u64.saturating_mul(n as u64).saturating_mul(s as u64),
        "pit_risk_frontier holds one value per block and realisation",
    )?;

    // Fused parallel block-major pass: compute expected-value BlockValuation,
    // per-realisation values[k][i], and per-block [w_min[i], w_max[i]] simultaneously.
    let volume = grid.cell_volume();
    let n_dest = econ.destinations().len();
    let prob_sum: f64 = p.iter().sum();
    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);
    let fast_no_depth = !plan.any_depth_cost && !plan.has_value_attrs;

    let mut ev = BlockValuation {
        value: vec![0.0; n],
        destination_idx: vec![0; n],
        tonnes: vec![0.0; n],
        ore_tonnes: vec![0.0; n],
        contained_metal: vec![0.0; n],
        recovered_metal: vec![0.0; n],
    };
    let mut values: Vec<Vec<f64>> = (0..s).map(|_| vec![0.0; n]).collect();
    let mut w_min = vec![0.0_f64; n];
    let mut w_max = vec![0.0_f64; n];

    let n_chunks = n.div_ceil(BLOCK_TILE);
    let mut val_chunks: Vec<Vec<&mut [f64]>> =
        (0..n_chunks).map(|_| Vec::with_capacity(s)).collect();
    for row in &mut values {
        for (c, sl) in row.chunks_mut(BLOCK_TILE).enumerate() {
            val_chunks[c].push(sl);
        }
    }

    let first_err = ev
        .value
        .par_chunks_mut(BLOCK_TILE)
        .zip(ev.destination_idx.par_chunks_mut(BLOCK_TILE))
        .zip(ev.tonnes.par_chunks_mut(BLOCK_TILE))
        .zip(ev.ore_tonnes.par_chunks_mut(BLOCK_TILE))
        .zip(ev.contained_metal.par_chunks_mut(BLOCK_TILE))
        .zip(ev.recovered_metal.par_chunks_mut(BLOCK_TILE))
        .zip(val_chunks.into_par_iter())
        .zip(w_min.par_chunks_mut(BLOCK_TILE))
        .zip(w_max.par_chunks_mut(BLOCK_TILE))
        .enumerate()
        .map(
            |(
                chunk,
                (
                    (((((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c), mut v_cols), min_c),
                    max_c,
                ),
            )|
             -> Option<((usize, usize), MineplanningError)> {
                let base = chunk * BLOCK_TILE;
                let len = val_c.len();
                let mut stack_mass = [0.0_f64; 16];
                let mut heap_mass = if n_dest > 16 {
                    vec![0.0_f64; n_dest]
                } else {
                    Vec::new()
                };
                let mass: &mut [f64] = if n_dest <= 16 {
                    &mut stack_mass[..n_dest]
                } else {
                    &mut heap_mass
                };
                let mut stack_depth = [0.0_f64; 16];
                let mut heap_depth = if plan.any_depth_cost && n_dest > 16 {
                    vec![0.0_f64; n_dest]
                } else {
                    Vec::new()
                };
                let depth_adj: &mut [f64] = if !plan.any_depth_cost {
                    &mut []
                } else if n_dest <= 16 {
                    &mut stack_depth[..n_dest]
                } else {
                    &mut heap_depth
                };

                let mut iz = if plan.any_depth_cost && is_regular {
                    (base / slice_len) as u32
                } else {
                    0
                };
                let mut rem = if plan.any_depth_cost && is_regular {
                    slice_len - (base % slice_len)
                } else {
                    0
                };
                let mut z = if plan.any_depth_cost && is_regular {
                    grid.centroid_z(iz)
                } else {
                    0.0
                };

                if plan.rho_stride == 0 {
                    for j in 0..len {
                        let i = base + j;
                        let cur_z = if !plan.any_depth_cost {
                            0.0
                        } else if is_regular {
                            let cz = z;
                            rem -= 1;
                            if rem == 0 {
                                iz += 1;
                                rem = slice_len;
                                z = grid.centroid_z(iz);
                            }
                            cz
                        } else {
                            grid.centroid_z(grid.ijk_of_node(i).2)
                        };
                        let rho = match check_density(attrs.density[i], i) {
                            Ok(r) => r,
                            Err(e) => return Some(((i, 0), e)),
                        };
                        if is_air_density(rho) {
                            dest_c[j] = -1;
                            min_c[j] = 0.0;
                            max_c[j] = 0.0;
                            continue;
                        }
                        let tonnes = rho * volume;
                        if plan.any_depth_cost {
                            for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                                depth_adj[d_pos] = if d.depth != 0.0 {
                                    d.depth * (d.z_ref - cur_z).max(0.0)
                                } else {
                                    0.0
                                };
                            }
                        }
                        mass.fill(0.0);
                        let mut acc_val = 0.0;
                        let mut acc_ore = 0.0;
                        let mut acc_cont = 0.0;
                        let mut acc_rec = 0.0;
                        let mut b_min = f64::INFINITY;
                        let mut b_max = f64::NEG_INFINITY;
                        for (k, &pk) in p.iter().enumerate() {
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    return Some(((i, k), e));
                                }
                            }
                            let (v, d_idx, ore, cont, rec) = if fast_no_depth {
                                route_fast(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    depth_adj,
                                )
                            };
                            v_cols[k][j] = v;
                            if v < b_min {
                                b_min = v;
                            }
                            if v > b_max {
                                b_max = v;
                            }
                            acc_val += pk * v;
                            acc_ore += pk * ore;
                            acc_cont += pk * cont;
                            acc_rec += pk * rec;
                            mass[d_idx as usize] += pk;
                        }
                        let mut modal = -1i32;
                        let mut best = 0.0;
                        for d in &plan.eval_dests {
                            if mass[d.index] > best {
                                best = mass[d.index];
                                modal = d.index as i32;
                            }
                        }
                        val_c[j] = acc_val;
                        dest_c[j] = modal;
                        ton_c[j] = prob_sum * tonnes;
                        ore_c[j] = acc_ore;
                        cont_c[j] = acc_cont;
                        rec_c[j] = acc_rec;
                        min_c[j] = b_min;
                        max_c[j] = b_max;
                    }
                } else {
                    for j in 0..len {
                        let i = base + j;
                        let cur_z = if !plan.any_depth_cost {
                            0.0
                        } else if is_regular {
                            let cz = z;
                            rem -= 1;
                            if rem == 0 {
                                iz += 1;
                                rem = slice_len;
                                z = grid.centroid_z(iz);
                            }
                            cz
                        } else {
                            grid.centroid_z(grid.ijk_of_node(i).2)
                        };
                        if plan.any_depth_cost {
                            for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                                depth_adj[d_pos] = if d.depth != 0.0 {
                                    d.depth * (d.z_ref - cur_z).max(0.0)
                                } else {
                                    0.0
                                };
                            }
                        }
                        mass.fill(0.0);
                        let mut acc_val = 0.0;
                        let mut acc_ton = 0.0;
                        let mut acc_ore = 0.0;
                        let mut acc_cont = 0.0;
                        let mut acc_rec = 0.0;
                        let mut b_min = f64::INFINITY;
                        let mut b_max = f64::NEG_INFINITY;
                        let rho_row = i * plan.rho_stride;
                        for (k, &pk) in p.iter().enumerate() {
                            let rho = match check_density(attrs.density[rho_row + k], i) {
                                Ok(r) => r,
                                Err(e) => return Some(((i, k), e)),
                            };
                            if is_air_density(rho) {
                                if 0.0 < b_min {
                                    b_min = 0.0;
                                }
                                if 0.0 > b_max {
                                    b_max = 0.0;
                                }
                                continue;
                            }
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    return Some(((i, k), e));
                                }
                            }
                            let tonnes = rho * volume;
                            let (v, d_idx, ore, cont, rec) = if fast_no_depth {
                                route_fast(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    depth_adj,
                                )
                            };
                            v_cols[k][j] = v;
                            if v < b_min {
                                b_min = v;
                            }
                            if v > b_max {
                                b_max = v;
                            }
                            acc_val += pk * v;
                            acc_ton += pk * tonnes;
                            acc_ore += pk * ore;
                            acc_cont += pk * cont;
                            acc_rec += pk * rec;
                            mass[d_idx as usize] += pk;
                        }
                        let mut modal = -1i32;
                        let mut best = 0.0;
                        for d in &plan.eval_dests {
                            if mass[d.index] > best {
                                best = mass[d.index];
                                modal = d.index as i32;
                            }
                        }
                        val_c[j] = acc_val;
                        dest_c[j] = modal;
                        ton_c[j] = acc_ton;
                        ore_c[j] = acc_ore;
                        cont_c[j] = acc_cont;
                        rec_c[j] = acc_rec;
                        min_c[j] = b_min;
                        max_c[j] = b_max;
                    }
                }
                None
            },
        )
        .reduce(|| None, min_key_err);
    if let Some((_, err)) = first_err {
        return Err(err);
    }

    let mut solves = 0usize;
    let mut full_workspace: Option<PseudoflowWorkspace> = None;
    let candidate = |mask: Vec<bool>, record, weights: Vec<f64>| {
        let mined: Vec<u32> = (0..n as u32).filter(|&i| mask[i as usize]).collect();
        let v: Vec<f64> = if s >= 4 && mined.len() >= 256 {
            values
                .par_iter()
                .map(|col| NeumaierSum::sum(mined.iter().map(|&i| col[i as usize])))
                .collect()
        } else {
            values
                .iter()
                .map(|col| NeumaierSum::sum(mined.iter().map(|&i| col[i as usize])))
                .collect()
        };
        let (risk, _) = downside(&v, &p, options.target, options.alpha);
        Candidate {
            mask,
            values: v,
            risk,
            record,
            weights,
        }
    };
    let dot = |a: &[f64], b: &dyn Fn(usize) -> f64| {
        NeumaierSum::sum(a.iter().enumerate().map(|(k, &ak)| ak * b(k)))
    };

    solves += 1;
    let (mask, record) = solve_closure_step(
        &mut full_workspace,
        graph,
        &ev.value,
        rule,
        options.warm_start,
    )?;
    let first = candidate(mask, record, p.clone());
    // (kappa, upper bound on F over every closure); the expected-value pit is the maximum at 0.
    let mut bounds = vec![(0.0, first.risk.expected_value)];
    // With no shortfall the expected-value pit has the most value and no risk.
    let flat = first.risk.semi_deviation == 0.0;

    // Memoize identical scenario weight vectors (e.g., `semi_deviation == 0` -> `w == p`).
    let w_key = |w: &[f64]| -> Vec<u64> { w.iter().map(|&x| x.to_bits()).collect() };
    let mut memo: HashMap<Vec<u64>, (Vec<bool>, SolveRecord)> = HashMap::new();
    memo.insert(w_key(&p), (first.mask.clone(), first.record.clone()));

    let mut front = vec![first];
    if !flat {
        // No solve: the empty set is the minimal maximum closure of zero weights.
        let unsolved = SolveRecord {
            variant_used: SelectionRule::LowestLabel,
            solve_time_s: 0.0,
            warm_started: false,
            mergers: 0,
        };
        offer(
            &mut front,
            candidate(vec![false; n], unsolved, vec![0.0; s]),
        );
    }

    // Lazily precompute band contraction [X_min, X_max] for all non-negative weight sweeps.
    struct FrontierBand {
        contraction: BandContraction,
        band_values: Vec<Vec<f64>>,
        /// Outside-band indices that can achieve `max_i |sum_k w_k v_{k,i}|` for `w >= 0`.
        /// `None` when too many blocks qualify (fall back to full GEMV for `eps`).
        max_candidates: Option<Vec<u32>>,
        band_workspace: Option<PseudoflowWorkspace>,
        band_weights: Vec<f64>,
    }

    let mut band_state: Option<FrontierBand> = if !flat && !ladder.is_empty() && s >= 2 {
        let global_max_abs = w_min
            .iter()
            .zip(&w_max)
            .fold(1.0_f64, |acc, (&lo, &hi)| acc.max(lo.abs()).max(hi.abs()));
        let eps_hi = 1e-9 * global_max_abs;
        let contraction = build_band_contraction(graph, &w_min, &w_max, eps_hi, rule)?;
        let band_n = contraction.band.nodes.len();
        let band_values: Vec<Vec<f64>> = values
            .par_iter()
            .map(|col| {
                contraction
                    .band
                    .nodes
                    .iter()
                    .map(|&u| col[u as usize])
                    .collect()
            })
            .collect();
        let mut in_band = vec![false; n];
        for &u in &contraction.band.nodes {
            in_band[u as usize] = true;
        }
        let lower_bound = w_min.iter().zip(&w_max).fold(0.0_f64, |acc, (&lo, &hi)| {
            let lb = if lo > 0.0 {
                lo
            } else if hi < 0.0 {
                -hi
            } else {
                0.0
            };
            acc.max(lb)
        });
        let cands: Vec<u32> = (0..n)
            .filter(|&i| !in_band[i] && w_min[i].abs().max(w_max[i].abs()) >= lower_bound)
            .map(|i| i as u32)
            .collect();
        let max_candidates = (cands.len() <= n / 4).then_some(cands);
        Some(FrontierBand {
            contraction,
            band_values,
            max_candidates,
            band_workspace: None,
            band_weights: vec![0.0; band_n],
        })
    } else {
        None
    };

    let mut block_weights = vec![0.0; n];
    for &kappa in if flat { &[][..] } else { ladder } {
        let best = |front: &[Candidate]| {
            let mut best = &front[0];
            for c in front {
                if c.relaxed(kappa) > best.relaxed(kappa) {
                    best = c;
                }
            }
            best.clone()
        };
        let mut centre = best(&front).values;
        let mut bound = f64::INFINITY;
        for step in 0..options.max_iterations {
            let (at, shortfall) = downside(&centre, &p, options.target, options.alpha);
            let moving = if options.target.is_none() {
                dot(&p, &|k| shortfall[k])
            } else {
                0.0
            };
            let w: Vec<f64> = (0..s)
                .map(|k| {
                    if at.semi_deviation > 0.0 {
                        p[k] * (1.0 + kappa * (shortfall[k] - moving) / at.semi_deviation)
                    } else {
                        p[k]
                    }
                })
                .collect();
            let key = w_key(&w);
            let (mask, record) = if let Some((cached_mask, cached_rec)) = memo.get(&key) {
                (cached_mask.clone(), cached_rec.clone())
            } else {
                let all_nonneg = w.iter().all(|&wk| wk >= 0.0);
                let w_sum: f64 = w.iter().sum();
                let res = if all_nonneg
                    && w_sum >= 1.0 - PROBABILITY_TOL
                    && let Some(bs) = band_state.as_mut()
                {
                    solves += 1;
                    if bs.contraction.band.nodes.is_empty() {
                        let rec = SolveRecord {
                            variant_used: match rule {
                                SelectionRule::HighestLabel => SelectionRule::HighestLabel,
                                SelectionRule::LowestLabel | SelectionRule::Race => {
                                    SelectionRule::LowestLabel
                                }
                            },
                            solve_time_s: 0.0,
                            warm_started: false,
                            mergers: 0,
                        };
                        (bs.contraction.x_min.clone(), rec)
                    } else {
                        let eps = if let Some(cands) = &bs.max_candidates {
                            gemv_weighted_sum(&w, &bs.band_values, &mut bs.band_weights);
                            let mut max_abs = bs
                                .band_weights
                                .iter()
                                .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                            for &idx_u32 in cands {
                                let idx = idx_u32 as usize;
                                let mut acc = 0.0_f64;
                                for (k, &wk) in w.iter().enumerate() {
                                    acc = wk.mul_add(values[k][idx], acc);
                                }
                                max_abs = max_abs.max(acc.abs());
                            }
                            1e-9 * max_abs
                        } else {
                            gemv_weighted_sum(&w, &values, &mut block_weights);
                            for (u, &orig) in bs.contraction.band.nodes.iter().enumerate() {
                                bs.band_weights[u] = block_weights[orig as usize];
                            }
                            scaled_tie_threshold(&block_weights)
                        };
                        let (sub_mask, rec) = solve_closure_step_with_threshold(
                            &mut bs.band_workspace,
                            &bs.contraction.band.graph,
                            &bs.band_weights,
                            eps,
                            rule,
                            options.warm_start,
                        )?;
                        let mut full_mask = bs.contraction.x_min.clone();
                        for (u, &on) in sub_mask.iter().enumerate() {
                            if on {
                                full_mask[bs.contraction.band.nodes[u] as usize] = true;
                            }
                        }
                        (full_mask, rec)
                    }
                } else {
                    solves += 1;
                    gemv_weighted_sum(&w, &values, &mut block_weights);
                    solve_closure_step(
                        &mut full_workspace,
                        graph,
                        &block_weights,
                        rule,
                        options.warm_start,
                    )?
                };
                memo.insert(key, res.clone());
                res
            };

            let next = candidate(mask, record, w);
            bound = bound.min(
                at.expected_value - kappa * at.semi_deviation
                    + dot(&next.weights, &|k| next.values[k] - centre[k]),
            );
            let proven = step == 0 && next.values == centre;
            let gamma = 2.0 / (step as f64 + 3.0);
            for (c, v) in centre.iter_mut().zip(&next.values) {
                *c = (1.0 - gamma) * *c + gamma * v;
            }
            offer(&mut front, next);
            if proven {
                break;
            }
        }
        bounds.push((kappa, bound));
        if best(&front).risk.semi_deviation == 0.0 {
            break;
        }
    }

    // The pits that maximize F for some kappa are the corners of the concave envelope of
    // expected value over semi-deviation; a corner's break-even kappa against the corner
    // before it is the slope of the envelope between them.
    front.sort_by(|a, b| b.risk.expected_value.total_cmp(&a.risk.expected_value));
    let slope = |a: &Candidate, b: &Candidate| {
        (a.risk.expected_value - b.risk.expected_value)
            / (a.risk.semi_deviation - b.risk.semi_deviation)
    };
    let mut corners: Vec<Candidate> = Vec::new();
    for c in front {
        while corners.len() >= 2
            && slope(&corners[corners.len() - 2], &corners[corners.len() - 1])
                >= slope(&corners[corners.len() - 1], &c)
        {
            corners.pop();
        }
        corners.push(c);
    }
    let break_even: Vec<f64> = (0..corners.len())
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                slope(&corners[i - 1], &corners[i])
            }
        })
        .collect();
    let points = corners
        .into_iter()
        .zip(break_even)
        .map(|(c, risk_aversion)| FrontierPit {
            lagrangian_gap: bounds
                .iter()
                .map(|&(kappa, bound)| (bound - c.relaxed(kappa)).max(0.0))
                .fold(f64::INFINITY, f64::min),
            pit: pit_result_from_valuation(revenue_factor, c.mask, &ev, c.record),
            realisation_values: c.values,
            risk: c.risk,
            risk_aversion,
            scenario_weights: c.weights,
        })
        .collect();
    Ok(PitRiskFrontier {
        probabilities: p,
        target: options.target,
        alpha: options.alpha,
        points,
        solves,
    })
}

/// `[mean, min, max, quantiles...]` of `x` under `p`; min, max and the quantiles skip
/// realisations of zero probability.
fn spread(x: &[f64], p: &[f64], quantiles: &[f64]) -> Vec<f64> {
    let mean = NeumaierSum::sum(x.iter().zip(p).map(|(&xs, &ps)| xs * ps));
    let order = sorted_positive_indices(x, p);
    let mut out = vec![mean, x[order[0]], x[order[order.len() - 1]]];
    for &q in quantiles {
        let mut cum = 0.0;
        let mut pick = order[order.len() - 1];
        for &k in &order {
            cum += p[k];
            if cum >= q - PROBABILITY_TOL {
                pick = k;
                break;
            }
        }
        out.push(x[pick]);
    }
    out
}

/// Block valuation of realisation `k` alone, tagging validation errors with the realisation index.
#[cfg(test)]
fn realisation_valuation(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    k: usize,
    revenue_factor: f64,
) -> Result<BlockValuation, MineplanningError> {
    mineplanning_core::evaluate_realisation_economics(grid, econ, attrs, k, Some(revenue_factor))
        .map_err(|e| match e {
            MineplanningError::InvalidInput(msg) => {
                MineplanningError::InvalidInput(format!("realisation {k}: {msg}"))
            }
            other => other,
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::upit::{solve_ultimate_pit, solve_ultimate_pit_expected};
    use mineplanning_core::{
        ColumnValues, Destination, DestinationKind, evaluate_economics, evaluate_expected_economics,
    };

    const NX: usize = 8;
    const NZ: usize = 4;
    const S: usize = 12;

    /// A 2D section of 10 m blocks; a block needs the three blocks above it (45 degrees).
    fn section() -> (BlockGrid, PrecedenceGraph) {
        section_of(NX, NZ)
    }

    fn section_of(nx: usize, nz: usize) -> (BlockGrid, PrecedenceGraph) {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [nx as u32, 1, nz as u32],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let mut arcs = Vec::new();
        for iz in 0..nz - 1 {
            for ix in 0..nx {
                for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                    arcs.push(((iz * nx + ix) as u32, ((iz + 1) * nx + jx) as u32));
                }
            }
        }
        let graph = PrecedenceGraph::from_arcs((nx * nz) as u32, arcs).unwrap();
        (grid, graph)
    }

    fn econ() -> EconomicModel {
        let dest = |kind, name: &str, grade: Option<&str>, processing| {
            Destination::new(
                name.into(),
                kind,
                grade.map(str::to_string),
                30.0,
                0.0,
                0.9,
                1.0,
                2.0,
                processing,
                0.0,
                None,
            )
            .unwrap()
        };
        EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 0.0),
            dest(DestinationKind::Process, "mill", Some("au"), 16.0),
        ])
        .unwrap()
    }

    /// Block-major (N, S) gold grades: a shallow body plus a deeper uncertain one.
    fn grades() -> Vec<f64> {
        let mut state = 0x2026_1214_u64;
        let mut unif = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut au = vec![0.0; NX * NZ * S];
        for iz in 0..NZ {
            for ix in 0..NX {
                let depth = (NZ - 1 - iz) as f64;
                let trend =
                    0.3 + 0.9 * (-((ix as f64 - 4.2).powi(2)) / 5.0).exp() * (0.4 + 0.3 * depth);
                for k in 0..S {
                    au[(iz * NX + ix) * S + k] = trend * (0.2 + 1.6 * unif());
                }
            }
        }
        au
    }

    /// Best closure value by enumeration: in this section a closure is a depth profile whose
    /// depth changes by at most one block between neighbouring columns.
    fn brute_force_best(value: &[f64]) -> f64 {
        let mut best = 0.0_f64;
        let mut depth = [0usize; NX];
        loop {
            if depth.windows(2).all(|w| w[0].abs_diff(w[1]) <= 1) {
                let v: f64 = (0..NX)
                    .map(|ix| {
                        (0..depth[ix])
                            .map(|d| value[(NZ - 1 - d) * NX + ix])
                            .sum::<f64>()
                    })
                    .sum();
                best = best.max(v);
            }
            let mut c = 0;
            while c < NX && depth[c] == NZ {
                depth[c] = 0;
                c += 1;
            }
            if c == NX {
                return best;
            }
            depth[c] += 1;
        }
    }

    fn column<'a>(t: &'a Table, name: &str) -> &'a [f64] {
        match &t.columns.iter().find(|c| c.name == name).unwrap().values {
            ColumnValues::F64(v) => v,
            _ => panic!("{name} is not f64"),
        }
    }

    #[test]
    fn probability_shells_are_nested_closures_bounded_by_the_ev_pit_and_balance() {
        let (grid, graph) = section();
        let econ = econ();
        let n = grid.n_blocks();
        let au = grades();
        let density = vec![2.5; n];
        let raw: Vec<f64> = (0..S).map(|k| 1.0 + (k % 3) as f64).collect();
        let total: f64 = raw.iter().sum();
        let p: Vec<f64> = raw.iter().map(|w| w / total).collect();
        let mut g = BTreeMap::new();
        g.insert("au".to_string(), au.clone());
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: S,
            probabilities: Some(&p),
        };
        let rp =
            solve_realisation_pits(&grid, &graph, &econ, &attrs, 1.0, SelectionRule::Race).unwrap();
        assert_eq!(rp.pits.len(), S);
        let mut expect = vec![0.0; n];
        for (k, pit) in rp.pits.iter().enumerate() {
            let mut one = BTreeMap::new();
            one.insert("au".to_string(), (0..n).map(|i| au[i * S + k]).collect());
            let alone = solve_ultimate_pit(
                &grid,
                &graph,
                &econ,
                &density,
                &one,
                1.0,
                SelectionRule::Race,
            )
            .unwrap();
            assert_eq!(pit.mask, alone.mask, "realisation {k}");
            let val = evaluate_economics(&grid, &econ, &density, &one, Some(1.0)).unwrap();
            let best = brute_force_best(&val.value);
            assert!((pit.total_value - best).abs() <= 1e-9 * best.abs().max(1.0));
            for (e, &m) in expect.iter_mut().zip(&pit.mask) {
                *e += if m { p[k] } else { 0.0 };
            }
        }
        assert_eq!(rp.mining_probability, expect);
        let any = rp
            .mining_probability
            .iter()
            .any(|&m| m > 0.0 && m < 1.0 - 1e-9);
        assert!(any, "no block has an uncertain mining probability");

        let qs: Vec<f64> = (1..=20).map(|k| k as f64 * 0.05).collect();
        let shells = rp.probability_shells(&qs).unwrap();
        let ev = evaluate_expected_economics(&grid, &econ, &attrs, Some(1.0)).unwrap();
        let ev_pit =
            solve_ultimate_pit_expected(&grid, &graph, &econ, &attrs, 1.0, SelectionRule::Race)
                .unwrap();
        let sum_on =
            |f: &[f64], m: &[bool]| -> f64 { (0..n).filter(|&i| m[i]).map(|i| f[i]).sum() };
        for (j, shell) in shells.iter().enumerate() {
            assert!(graph.is_closed(shell), "P_{} is not closed", qs[j]);
            if j > 0 {
                assert!(shell.iter().zip(&shells[j - 1]).all(|(a, b)| !a || *b));
            }
            assert!(
                sum_on(&ev.value, shell) <= ev_pit.total_value + 1e-9 * ev_pit.total_value.abs()
            );
        }
        let union: Vec<bool> = (0..n).map(|i| rp.pits.iter().any(|p| p.mask[i])).collect();
        let inter: Vec<bool> = (0..n).map(|i| rp.pits.iter().all(|p| p.mask[i])).collect();
        assert_eq!(rp.probability_shells(&[1e-6]).unwrap()[0], union);
        assert_eq!(shells[19], inter);

        // Shell totals per realisation, and their probability-weighted mean equals the total
        // of the expected block values: mass, metal and value balance.
        let mut sets: Vec<&[bool]> = shells.iter().map(|m| m.as_slice()).collect();
        sets.push(&ev_pit.mask);
        let qv = [0.0, 0.1, 0.5, 0.9, 1.0];
        let prof = evaluate_set_risk(&grid, &econ, &attrs, &sets, 1.0, &qv).unwrap();
        for (name, field) in [
            ("total_tonnes", &ev.tonnes),
            ("ore_tonnes", &ev.ore_tonnes),
            ("contained_metal", &ev.contained_metal),
            ("recovered_metal", &ev.recovered_metal),
            ("value", &ev.value),
        ] {
            let mean = column(&prof.summary, &format!("{name}_mean"));
            let (lo, hi) = (
                column(&prof.summary, &format!("{name}_min")),
                column(&prof.summary, &format!("{name}_max")),
            );
            let per = column(&prof.by_realisation, name);
            for (k, set) in sets.iter().enumerate() {
                let want = sum_on(field, set);
                assert!(
                    (mean[k] - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "{name} {k}"
                );
                let xs = &per[k * S..(k + 1) * S];
                let direct: f64 = xs.iter().zip(&p).map(|(x, w)| x * w).sum();
                assert!((direct - want).abs() <= 1e-9 * want.abs().max(1.0));
                let mut sorted = xs.to_vec();
                sorted.sort_by(f64::total_cmp);
                assert_eq!((lo[k], hi[k]), (sorted[0], sorted[S - 1]));
                assert_eq!(column(&prof.summary, &format!("{name}_p0"))[k], lo[k]);
                assert_eq!(column(&prof.summary, &format!("{name}_p100"))[k], hi[k]);
                let p50 = column(&prof.summary, &format!("{name}_p50"))[k];
                let below: f64 = (0..S).filter(|&s| xs[s] < p50).map(|s| p[s]).sum();
                let upto: f64 = (0..S).filter(|&s| xs[s] <= p50).map(|s| p[s]).sum();
                assert!(below < 0.5 && upto >= 0.5 - 1e-9, "{name} {k} median");
            }
        }
        let ev_value = column(&prof.summary, "value_mean")[sets.len() - 1];
        assert!((ev_value - ev_pit.total_value).abs() <= 1e-9 * ev_pit.total_value.abs());

        let back = RealisationPits::from_json(&rp.to_json().unwrap()).unwrap();
        assert_eq!(back, rp);
        assert_eq!(
            rp.to_table().columns[0].values,
            ColumnValues::I32((0..S as i32).collect())
        );
    }

    #[test]
    fn bad_inputs_are_rejected() {
        let (grid, graph) = section();
        let econ = econ();
        let n = grid.n_blocks();
        let density = vec![2.5; n];
        let mut g = BTreeMap::new();
        g.insert("au".to_string(), grades());
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: S,
            probabilities: None,
        };
        let rp =
            solve_realisation_pits(&grid, &graph, &econ, &attrs, 1.0, SelectionRule::Race).unwrap();
        assert!(rp.probability_shells(&[0.0]).is_err());
        assert!(rp.probability_shells(&[1.5]).is_err());
        let all = vec![true; n];
        let sets: [&[bool]; 1] = [&all];
        for qs in [&[0.5, 0.5][..], &[0.9, 0.1], &[1.2], &[0.5, 0.5 + 1e-12]] {
            assert!(evaluate_set_risk(&grid, &econ, &attrs, &sets, 1.0, qs).is_err());
        }
        let short = [true; 3];
        assert!(evaluate_set_risk(&grid, &econ, &attrs, &[&short], 1.0, &[0.5]).is_err());
        assert!(evaluate_set_risk(&grid, &econ, &attrs, &[], 1.0, &[0.5]).is_err());
        let bad_p = vec![0.5; S];
        let mut bad = attrs;
        bad.probabilities = Some(&bad_p);
        assert!(
            solve_realisation_pits(&grid, &graph, &econ, &bad, 1.0, SelectionRule::Race).is_err()
        );
        let mut neg = g["au"].clone();
        neg[5 * S + 3] = -1.0;
        let mut g2 = BTreeMap::new();
        g2.insert("au".to_string(), neg);
        let bad = ScenarioAttributes {
            grades: &g2,
            ..attrs
        };
        let err = solve_realisation_pits(&grid, &graph, &econ, &bad, 1.0, SelectionRule::Race)
            .unwrap_err();
        assert!(err.to_string().contains("realisation 3"), "{err}");
    }

    const FX: usize = 10;
    const FZ: usize = 4;
    const FS: usize = 20;

    /// Block-major (N, S) gold grades of two ore zones on a `FX` by `FZ` section: a shallow one
    /// that hardly changes between realisations, and a deep, richer one whose grade moves
    /// with one factor per realisation.
    fn two_zone_grades() -> Vec<f64> {
        let mut state = 0x2026_1217_u64;
        let mut unif = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let factor: Vec<f64> = (0..FS).map(|_| 0.15 + 1.7 * unif()).collect();
        let mut au = vec![0.0; FX * FZ * FS];
        for iz in 0..FZ {
            for ix in 0..FX {
                let shallow = (1..=3).contains(&ix) && iz >= FZ - 2;
                let deep = (6..=8).contains(&ix) && iz <= 1;
                for k in 0..FS {
                    au[(iz * FX + ix) * FS + k] = if shallow {
                        1.05 * (0.95 + 0.1 * unif())
                    } else if deep {
                        2.6 * factor[k] * (0.9 + 0.2 * unif())
                    } else {
                        0.3 * unif()
                    };
                }
            }
        }
        au
    }

    /// Every closure of a section as a mask: a depth profile that changes by at most one
    /// block between neighbouring columns.
    fn closures(nx: usize, nz: usize) -> Vec<Vec<bool>> {
        fn grow(depth: &mut Vec<usize>, nx: usize, nz: usize, out: &mut Vec<Vec<bool>>) {
            if depth.len() == nx {
                let mut mask = vec![false; nx * nz];
                for (ix, &d) in depth.iter().enumerate() {
                    for k in 0..d {
                        mask[(nz - 1 - k) * nx + ix] = true;
                    }
                }
                out.push(mask);
                return;
            }
            let (lo, hi) = match depth.last() {
                Some(&d) => (d.saturating_sub(1), (d + 1).min(nz)),
                None => (0, nz),
            };
            for d in lo..=hi {
                depth.push(d);
                grow(depth, nx, nz, out);
                depth.pop();
            }
        }
        let mut out = Vec::new();
        grow(&mut Vec::new(), nx, nz, &mut out);
        out
    }

    /// Expected value and semi-deviation below `target` (the own mean for None) by plain sums.
    fn plain_ev_sd(
        values: &[Vec<f64>],
        p: &[f64],
        mask: &[bool],
        target: Option<f64>,
    ) -> (f64, f64) {
        let v: Vec<f64> = values
            .iter()
            .map(|col| (0..mask.len()).filter(|&i| mask[i]).map(|i| col[i]).sum())
            .collect();
        let ev: f64 = v.iter().zip(p).map(|(v, p)| v * p).sum();
        let t = target.unwrap_or(ev);
        let sv: f64 = v
            .iter()
            .zip(p)
            .map(|(v, p)| p * (t - v).max(0.0).powi(2))
            .sum();
        (ev, sv.sqrt())
    }

    /// Everything of a frontier but the solve times and merger counts.
    fn essence(
        f: &PitRiskFrontier,
    ) -> Vec<(Vec<bool>, Vec<f64>, DownsideRisk, f64, Vec<f64>, f64)> {
        f.points
            .iter()
            .map(|pt| {
                (
                    pt.pit.mask.clone(),
                    pt.realisation_values.clone(),
                    pt.risk,
                    pt.risk_aversion,
                    pt.scenario_weights.clone(),
                    pt.lagrangian_gap,
                )
            })
            .collect()
    }

    #[test]
    fn downside_risk_matches_hand_values() {
        let x = [5.0, 1.0, 3.0, 2.0, 4.0];
        let p = [0.2; 5];
        let r = downside_risk(&x, &p, None, 0.3).unwrap();
        assert!((r.expected_value - 3.0).abs() < 1e-15 && r.target == r.expected_value);
        assert!((r.semi_deviation - 1.0).abs() < 1e-15);
        assert!((r.std_deviation - 2f64.sqrt()).abs() < 1e-15);
        assert!((r.cvar - (1.0 + 0.5 * 2.0) / 1.5).abs() < 1e-15);
        assert!((r.coefficient_of_variation() - 2f64.sqrt() / 3.0).abs() < 1e-15);
        let r = downside_risk(&x, &p, Some(4.0), 1.0).unwrap();
        assert!((r.semi_deviation - 2.8f64.sqrt()).abs() < 1e-15 && r.target == 4.0);
        assert!((r.cvar - 3.0).abs() < 1e-15);

        // Unequal probabilities, one of them zero: its value counts nowhere.
        let r = downside_risk(&[10.0, -50.0, 4.0], &[0.75, 0.0, 0.25], None, 0.5).unwrap();
        assert!((r.expected_value - 8.5).abs() < 1e-15);
        assert!((r.semi_deviation - (0.25f64 * 4.5 * 4.5).sqrt()).abs() < 1e-14);
        assert!((r.cvar - (0.25 * 4.0 + 0.25 * 10.0) / 0.5).abs() < 1e-15);

        // Equal values have no spread at all, whatever the rounding of their mean.
        let r = downside_risk(&[0.1; 3], &[1.0 / 3.0; 3], None, 0.1).unwrap();
        assert_eq!((r.semi_deviation, r.std_deviation), (0.0, 0.0));
        assert!(
            downside_risk(&[0.0, 0.0], &[0.5, 0.5], None, 0.1)
                .unwrap()
                .coefficient_of_variation()
                .is_nan()
        );

        assert!(downside_risk(&x, &p, None, 0.0).is_err());
        assert!(downside_risk(&x, &p, None, 1.5).is_err());
        assert!(downside_risk(&x, &p, Some(f64::NAN), 0.1).is_err());
        assert!(downside_risk(&x, &p[..4], None, 0.1).is_err());
        assert!(downside_risk(&x, &[0.3; 5], None, 0.1).is_err());
        assert!(downside_risk(&[], &[], None, 0.1).is_err());
    }

    #[test]
    fn frontier_pits_are_exact_non_dominated_closures_on_a_two_zone_section() {
        let (grid, graph) = section_of(FX, FZ);
        let econ = econ();
        let n = grid.n_blocks();
        let density = vec![2.5; n];
        let mut g = BTreeMap::new();
        g.insert("au".to_string(), two_zone_grades());
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: FS,
            probabilities: None,
        };
        let p = vec![1.0 / FS as f64; FS];
        let values: Vec<Vec<f64>> = (0..FS)
            .map(|k| {
                realisation_valuation(&grid, &econ, &attrs, k, 1.0)
                    .unwrap()
                    .value
            })
            .collect();
        let all = closures(FX, FZ);
        let ev_pit =
            solve_ultimate_pit_expected(&grid, &graph, &econ, &attrs, 1.0, SelectionRule::Race)
                .unwrap();
        // 1e-9 of the largest expected value, in currency.
        let tol = 1e-9 * ev_pit.total_value;

        // Measured against each pit's own expected value, then against a fixed target.
        for target in [None, Some(1.0e5)] {
            let options = FrontierOptions {
                target,
                ..FrontierOptions::default()
            };
            let run = |rule, options: &FrontierOptions| {
                pit_risk_frontier(&grid, &graph, &econ, &attrs, 1.0, rule, options).unwrap()
            };
            let f = run(SelectionRule::Race, &options);
            let scored: Vec<(f64, f64)> = all
                .iter()
                .map(|m| plain_ev_sd(&values, &p, m, target))
                .collect();
            let beaten = |ev: f64, sd: f64| {
                scored
                    .iter()
                    .any(|&(e, s)| e >= ev - tol && s <= sd + tol && (e > ev + tol || s < sd - tol))
            };
            let exact = scored.iter().filter(|&&(e, s)| !beaten(e, s)).count();
            let least = if target.is_none() { 3 } else { 2 };
            assert!(
                f.points.len() >= least,
                "{target:?}: {} pits",
                f.points.len()
            );
            // The gap problem: the sweep reaches only part of the exact frontier.
            assert!(exact > f.points.len(), "{exact} exact pits");

            for (k, pt) in f.points.iter().enumerate() {
                let mask = &pt.pit.mask;
                assert!(graph.is_closed(mask), "pit {k} is not closed");
                let at = all
                    .iter()
                    .position(|m| m == mask)
                    .expect("an enumerated closure");
                let (ev, sd) = scored[at];
                assert!((pt.risk.expected_value - ev).abs() <= tol, "pit {k} value");
                assert!(
                    (pt.risk.semi_deviation - sd).abs() <= tol,
                    "pit {k} semi-deviation"
                );
                assert_eq!(pt.risk.target, target.unwrap_or(pt.risk.expected_value));
                assert!(!beaten(ev, sd), "{target:?}: a closure beats pit {k}");
                // No closure with at most the pit's semi-deviation beats its value by more
                // than the gap.
                let most = scored
                    .iter()
                    .filter(|&&(_, s)| s <= sd + tol)
                    .map(|&(e, _)| e)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert!(most <= ev + pt.lagrangian_gap + tol, "pit {k} gap");

                // The pit is the minimal maximum closure of its weighted block values.
                let weights: Vec<f64> = (0..n)
                    .map(|i| (0..FS).map(|l| pt.scenario_weights[l] * values[l][i]).sum())
                    .collect();
                let (cold, best, _) =
                    solve_max_closure(&graph, &weights, SelectionRule::LowestLabel).unwrap();
                assert_eq!(&cold, mask, "pit {k} against a cold solve");
                let brute = all
                    .iter()
                    .map(|m| (0..n).filter(|&i| m[i]).map(|i| weights[i]).sum::<f64>())
                    .fold(f64::NEG_INFINITY, f64::max);
                assert!((best - brute).abs() <= tol, "pit {k} against enumeration");
            }

            // The first pit is the expected-value pit; value and risk fall together, and
            // each break-even risk aversion is the slope to the pit before.
            let top = &f.points[0];
            assert_eq!(top.pit.mask, ev_pit.mask);
            assert_eq!(top.pit.total_value, ev_pit.total_value);
            assert_eq!(top.pit.total_tonnes, ev_pit.total_tonnes);
            assert_eq!((top.risk_aversion, top.lagrangian_gap), (0.0, 0.0));
            assert_eq!(top.scenario_weights, p);
            for w in f.points.windows(2) {
                let (a, b) = (&w[0].risk, &w[1].risk);
                assert!(b.expected_value < a.expected_value);
                assert!(b.semi_deviation < a.semi_deviation);
                assert!(b.expected_value <= ev_pit.total_value + tol);
                assert!(w[1].risk_aversion > w[0].risk_aversion);
                let slope =
                    (a.expected_value - b.expected_value) / (a.semi_deviation - b.semi_deviation);
                assert_eq!(w[1].risk_aversion, slope);
            }

            // Mass, metal and value balance: the pit totals are those of the expected block
            // values, and the realisation values are those of `evaluate_set_risk`.
            let ev = evaluate_expected_economics(&grid, &econ, &attrs, Some(1.0)).unwrap();
            let sets: Vec<&[bool]> = f.points.iter().map(|pt| pt.pit.mask.as_slice()).collect();
            let prof = evaluate_set_risk_with(
                &grid,
                &econ,
                &attrs,
                &sets,
                1.0,
                &[0.5],
                target,
                options.alpha,
            )
            .unwrap();
            let table = f.to_table();
            for (k, pt) in f.points.iter().enumerate() {
                let sum_on = |field: &[f64]| -> f64 {
                    (0..n).filter(|&i| pt.pit.mask[i]).map(|i| field[i]).sum()
                };
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
                assert!(close(pt.pit.total_tonnes, sum_on(&ev.tonnes)));
                assert!(close(pt.pit.ore_tonnes, sum_on(&ev.ore_tonnes)));
                assert!(close(
                    pt.pit.ore_tonnes + pt.pit.waste_tonnes,
                    pt.pit.total_tonnes
                ));
                assert!(close(pt.pit.total_value, sum_on(&ev.value)));
                assert!(close(pt.risk.expected_value, pt.pit.total_value));
                assert!(close(
                    column(&prof.summary, "total_tonnes_mean")[k],
                    pt.pit.total_tonnes
                ));
                assert_eq!(
                    &column(&prof.by_realisation, "value")[k * FS..(k + 1) * FS],
                    pt.realisation_values
                );
                for (name, own, tabled) in [
                    ("value_mean", pt.risk.expected_value, "expected_value"),
                    ("value_target", pt.risk.target, "target"),
                    (
                        "value_semi_deviation",
                        pt.risk.semi_deviation,
                        "semi_deviation",
                    ),
                    ("value_cvar", pt.risk.cvar, "cvar"),
                ] {
                    assert_eq!(column(&prof.summary, name)[k], own, "{name}");
                    assert_eq!(column(&table, tabled)[k], own, "{tabled}");
                }
                let again =
                    downside_risk(&pt.realisation_values, &p, target, options.alpha).unwrap();
                assert_eq!(again, pt.risk);
                let cv = column(&prof.summary, "value_cv")[k];
                assert!(cv == again.coefficient_of_variation() || (cv.is_nan() && ev_is_zero(pt)));
            }
            assert_eq!(table.rows(), f.points.len());

            // Determinism: a second run, cold solves and each label rule give the same pits.
            let want = essence(&f);
            assert_eq!(essence(&run(SelectionRule::Race, &options)), want);
            for rule in [SelectionRule::LowestLabel, SelectionRule::HighestLabel] {
                assert_eq!(essence(&run(rule, &options)), want);
            }
            let cold = FrontierOptions {
                warm_start: false,
                ..options.clone()
            };
            assert_eq!(essence(&run(SelectionRule::Race, &cold)), want);
            let back = PitRiskFrontier::from_json(&f.to_json().unwrap()).unwrap();
            assert_eq!(back, f);
        }
    }

    fn ev_is_zero(pt: &FrontierPit) -> bool {
        pt.risk.expected_value == 0.0
    }

    #[test]
    fn one_realisation_or_equal_realisations_give_the_ultimate_pit_alone() {
        let (grid, graph) = section_of(FX, FZ);
        let econ = econ();
        let n = grid.n_blocks();
        let density = vec![2.5; n];
        let au = two_zone_grades();
        let first: Vec<f64> = (0..n).map(|i| au[i * FS]).collect();
        let mut one = BTreeMap::new();
        one.insert("au".to_string(), first.clone());
        let pit = solve_ultimate_pit(
            &grid,
            &graph,
            &econ,
            &density,
            &one,
            1.0,
            SelectionRule::Race,
        )
        .unwrap();
        assert!(pit.mask.iter().any(|&b| b));
        let mut repeated = BTreeMap::new();
        repeated.insert(
            "au".to_string(),
            first
                .iter()
                .flat_map(|&v| std::iter::repeat_n(v, 7))
                .collect(),
        );
        for (grades, s) in [(&one, 1), (&repeated, 7)] {
            let attrs = ScenarioAttributes {
                density: &density,
                grades,
                n_scenarios: s,
                probabilities: None,
            };
            let f = pit_risk_frontier(
                &grid,
                &graph,
                &econ,
                &attrs,
                1.0,
                SelectionRule::Race,
                &FrontierOptions::default(),
            )
            .unwrap();
            assert_eq!((f.points.len(), f.solves), (1, 1));
            let only = &f.points[0];
            assert_eq!(only.pit.mask, pit.mask);
            assert_eq!(only.risk.semi_deviation, 0.0);
            assert!((only.pit.total_value - pit.total_value).abs() <= 1e-9 * pit.total_value);
            assert!((only.risk.expected_value - pit.total_value).abs() <= 1e-9 * pit.total_value);
        }
    }

    #[test]
    fn frontier_rejects_bad_settings() {
        let (grid, graph) = section_of(FX, FZ);
        let econ = econ();
        let density = vec![2.5; grid.n_blocks()];
        let mut g = BTreeMap::new();
        g.insert("au".to_string(), two_zone_grades());
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: FS,
            probabilities: None,
        };
        let base = FrontierOptions::default();
        for bad in [
            FrontierOptions {
                alpha: 0.0,
                ..base.clone()
            },
            FrontierOptions {
                target: Some(f64::INFINITY),
                ..base.clone()
            },
            FrontierOptions {
                max_iterations: 0,
                ..base.clone()
            },
            FrontierOptions {
                risk_aversions: Some(vec![1.0, 1.0]),
                ..base.clone()
            },
            FrontierOptions {
                risk_aversions: Some(vec![0.0, 1.0]),
                ..base.clone()
            },
        ] {
            let res =
                pit_risk_frontier(&grid, &graph, &econ, &attrs, 1.0, SelectionRule::Race, &bad);
            assert!(res.is_err(), "{bad:?}");
        }
        // No risk aversion to sweep: the expected-value pit and the empty pit.
        let none = FrontierOptions {
            risk_aversions: Some(Vec::new()),
            ..base
        };
        let f = pit_risk_frontier(
            &grid,
            &graph,
            &econ,
            &attrs,
            1.0,
            SelectionRule::Race,
            &none,
        )
        .unwrap();
        assert_eq!((f.points.len(), f.solves), (2, 1));
        assert!(!f.points[1].pit.mask.iter().any(|&b| b));
        assert!(PitRiskFrontier::from_json("{}").is_err());
    }

    #[test]
    fn gemv_avx2_fma_matches_scalar_exactly() {
        let mut state = 0xA7C2_F4A0_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 200.0 - 100.0
        };
        for &s in &[1usize, 2, 3, 4, 5, 7, 13] {
            let weights: Vec<f64> = (0..s)
                .map(|k| if k == 2 { 0.0 } else { next() * 0.01 })
                .collect();
            for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 17, 2048, 4500] {
                let cols: Vec<Vec<f64>> =
                    (0..s).map(|_| (0..len).map(|_| next()).collect()).collect();
                let mut got = vec![0.0_f64; len];
                gemv_weighted_sum(&weights, &cols, &mut got);

                let mut want = vec![0.0_f64; len];
                gemv_tile_scalar(&weights, &cols, 0, &mut want);
                assert_eq!(got, want, "s={s} len={len}");
            }
        }
    }
}
