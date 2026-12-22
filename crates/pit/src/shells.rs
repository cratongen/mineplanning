use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, DestinationKind, EconomicModel, MineplanningError,
    ScenarioAttributes, Table, evaluate_economics_slices, evaluate_expected_economics,
    from_json_str, to_json_string,
};
use mineplanning_solver::{
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, SolveRecord,
    pseudoflow::{run_workspace, scaled_tie_threshold},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::upit::{
    InducedSubgraph, PitResult, check_nodes, induce_subgraph, pit_result_from_owned_valuation,
    pit_summary_columns, solve_closure_step, solve_closure_step_with_threshold,
};

/// Leaf threshold for divide-and-conquer shell contraction: once an interval has at most this
/// many shells, solve them sequentially in ascending RF order on the contracted subgraph using a
/// single monotone warm-started pseudoflow workspace (zero label resets, no further inductions).
const DC_LEAF_SHELLS: usize = 4;

/// Default revenue factor count: 49 factors from 0.30 to 1.50 in steps of 0.025.
pub const DEFAULT_REVENUE_FACTORS: usize = 49;

pub fn default_revenue_factors() -> Vec<f64> {
    (0..DEFAULT_REVENUE_FACTORS)
        .map(|k| 0.30 + (k as f64) * 0.025)
        .collect()
}

/// Nested pit shells across a sequence of revenue factors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedShellsResult {
    pub revenue_factors: Vec<f64>,
    pub shells: Vec<PitResult>,
    pub shell_of_block: Vec<i32>,
}

impl NestedShellsResult {
    pub fn to_table(&self) -> Table {
        let mut columns = vec![
            Column::i32("shell", (0..self.shells.len() as i32).collect()),
            Column::f64(
                "revenue_factor",
                None,
                self.shells.iter().map(|s| s.revenue_factor).collect(),
            ),
        ];
        columns.extend(pit_summary_columns(self.shells.iter(), true));
        Table::new(columns)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "NestedShellsResult")?;
        if res.revenue_factors.is_empty() || res.revenue_factors.len() != res.shells.len() {
            return Err(MineplanningError::InvalidInput(
                "NestedShellsResult revenue_factors and shells lengths must match and be non-empty"
                    .into(),
            ));
        }
        for (k, &rf) in res.revenue_factors.iter().enumerate() {
            if !(rf.is_finite() && rf > 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "NestedShellsResult revenue_factors[{k}] must be finite and > 0; got {rf}"
                )));
            }
        }
        let is_increasing = res.revenue_factors.windows(2).all(|w| w[1] > w[0]);
        let is_decreasing = res.revenue_factors.windows(2).all(|w| w[1] < w[0]);
        if !is_increasing && !is_decreasing {
            return Err(MineplanningError::InvalidInput(
                "NestedShellsResult revenue_factors must be strictly increasing or strictly decreasing"
                    .into(),
            ));
        }
        let n = res.shells[0].mask.len();
        if res.shell_of_block.len() != n || res.shells.iter().any(|s| s.mask.len() != n) {
            return Err(MineplanningError::InvalidInput(
                "NestedShellsResult shell_of_block and every shell mask must have the same length"
                    .into(),
            ));
        }
        Ok(res)
    }
}

/// True when every block's value is non-decreasing in the revenue factor, guaranteeing
/// nested closures `X(rf_lo) <= X(rf_hi)` for `0 < rf_lo <= rf_hi`.
fn econ_is_monotonic(econ: &EconomicModel) -> bool {
    econ.destinations()
        .iter()
        .all(|d| d.kind == DestinationKind::Waste || d.price >= d.selling_cost)
}

/// Solve nested pit shells across an increasing or decreasing sequence of `revenue_factors`.
pub fn solve_nested_shells(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    revenue_factors: Option<&[f64]>,
    warm_start: bool,
    rule: SelectionRule,
) -> Result<NestedShellsResult, MineplanningError> {
    let grade_slices: Vec<(&str, &[f64])> = grades
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    solve_nested_shells_slices(
        grid,
        graph,
        econ,
        density,
        &grade_slices,
        revenue_factors,
        warm_start,
        rule,
    )
}

/// Zero-copy slice version of [`solve_nested_shells`].
#[allow(clippy::too_many_arguments)]
pub fn solve_nested_shells_slices(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    revenue_factors: Option<&[f64]>,
    warm_start: bool,
    rule: SelectionRule,
) -> Result<NestedShellsResult, MineplanningError> {
    nested_shells(
        grid,
        graph,
        revenue_factors,
        warm_start,
        econ_is_monotonic(econ),
        rule,
        |rf| evaluate_economics_slices(grid, econ, density, grades, Some(rf)),
    )
}

/// Nested shells on expected-value weights over realisations ([`evaluate_expected_economics`]).
/// Each weight is a probability-weighted sum of per-realisation best-destination values, each
/// non-decreasing in the revenue factor, so the minimal closures stay nested.
pub fn solve_nested_shells_expected(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    revenue_factors: Option<&[f64]>,
    warm_start: bool,
    rule: SelectionRule,
) -> Result<NestedShellsResult, MineplanningError> {
    nested_shells(
        grid,
        graph,
        revenue_factors,
        warm_start,
        econ_is_monotonic(econ),
        rule,
        |rf| evaluate_expected_economics(grid, econ, attrs, Some(rf)),
    )
}

fn zero_merger_record(rule: SelectionRule) -> SolveRecord {
    SolveRecord {
        variant_used: match rule {
            SelectionRule::HighestLabel => SelectionRule::HighestLabel,
            SelectionRule::LowestLabel | SelectionRule::Race => SelectionRule::LowestLabel,
        },
        solve_time_s: 0.0,
        warm_started: true,
        mergers: 0,
    }
}

fn fill_identical_shells(
    rfs: &[f64],
    base_mask: &[bool],
    rule: SelectionRule,
    value_at: &(impl Fn(f64) -> Result<BlockValuation, MineplanningError> + Sync),
    out: &mut [Option<PitResult>],
) -> Result<(), MineplanningError> {
    let results: Result<Vec<PitResult>, MineplanningError> = rfs
        .par_iter()
        .map(|&rf| {
            let val = value_at(rf)?;
            Ok(pit_result_from_owned_valuation(
                rf,
                base_mask.to_vec(),
                val,
                zero_merger_record(rule),
            ))
        })
        .collect();
    for (slot, pit) in out.iter_mut().zip(results?) {
        *slot = Some(pit);
    }
    Ok(())
}

/// Recursively bisect ascending range `start..end` on the contracted induced subgraph
/// `G[X_hi \ X_lo]`, solving disjoint left and right subgraphs in parallel via `rayon::join`
/// and warm-starting small leaf intervals in ascending RF order.
#[allow(clippy::too_many_arguments)]
fn bisect_shells(
    start: usize,
    end: usize,
    base_mask: &[bool],
    sub: &InducedSubgraph,
    rf_asc: &[f64],
    rule: SelectionRule,
    value_at: &(impl Fn(f64) -> Result<BlockValuation, MineplanningError> + Sync),
    out: &mut [Option<PitResult>],
) -> Result<(), MineplanningError> {
    debug_assert_eq!(out.len(), end - start);
    if out.is_empty() {
        return Ok(());
    }
    if sub.nodes.is_empty() {
        return fill_identical_shells(&rf_asc[start..end], base_mask, rule, value_at, out);
    }

    if out.len() <= DC_LEAF_SHELLS {
        let mut ws: Option<PseudoflowWorkspace> = None;
        let mut sub_weights = vec![0.0_f64; sub.nodes.len()];
        for (idx, k) in (start..end).enumerate() {
            let rf = rf_asc[k];
            let val = value_at(rf)?;
            let eps = scaled_tie_threshold(&val.value);
            for (dst, &orig) in sub_weights.iter_mut().zip(&sub.nodes) {
                *dst = val.value[orig as usize];
            }
            let (sub_mask, record) = solve_closure_step_with_threshold(
                &mut ws,
                &sub.graph,
                &sub_weights,
                eps,
                rule,
                true,
            )?;
            let mut full_mask = base_mask.to_vec();
            let mut all_in = true;
            for (u, &on) in sub_mask.iter().enumerate() {
                if on {
                    full_mask[sub.nodes[u] as usize] = true;
                } else {
                    all_in = false;
                }
            }
            out[idx] = Some(pit_result_from_owned_valuation(
                rf,
                full_mask.clone(),
                val,
                record,
            ));
            if all_in && idx + 1 < out.len() {
                return fill_identical_shells(
                    &rf_asc[(k + 1)..end],
                    &full_mask,
                    rule,
                    value_at,
                    &mut out[(idx + 1)..],
                );
            }
        }
        return Ok(());
    }

    let mid_pos = out.len() / 2;
    let mid = start + mid_pos;
    let rf_mid = rf_asc[mid];
    let val_mid = value_at(rf_mid)?;
    let eps_mid = scaled_tie_threshold(&val_mid.value);
    let sub_weights: Vec<f64> = sub
        .nodes
        .iter()
        .map(|&u| val_mid.value[u as usize])
        .collect();
    let mut ws = PseudoflowWorkspace::with_tie_threshold(&sub.graph, &sub_weights, eps_mid)?;
    let record_mid = run_workspace(&sub.graph, &mut ws, rule, true)?;
    let sub_mask_mid = ws.closure_mask(&sub.graph);

    let mut mask_mid = base_mask.to_vec();
    for (u, &in_mid) in sub_mask_mid.iter().enumerate() {
        if in_mid {
            mask_mid[sub.nodes[u] as usize] = true;
        }
    }

    let (left_out, rest) = out.split_at_mut(mid_pos);
    let (mid_slot, right_out) = rest.split_first_mut().expect("mid_pos < out.len()");
    *mid_slot = Some(pit_result_from_owned_valuation(
        rf_mid,
        mask_mid.clone(),
        val_mid,
        record_mid,
    ));

    let left_sub = if !left_out.is_empty() {
        Some(induce_subgraph(
            &sub.graph,
            &sub_mask_mid,
            Some(&sub.nodes),
        )?)
    } else {
        None
    };
    let right_sub = if !right_out.is_empty() {
        let keep_right: Vec<bool> = sub_mask_mid.iter().map(|&in_mid| !in_mid).collect();
        Some(induce_subgraph(&sub.graph, &keep_right, Some(&sub.nodes))?)
    } else {
        None
    };

    let (res_left, res_right) = rayon::join(
        || match &left_sub {
            Some(ls) => bisect_shells(start, mid, base_mask, ls, rf_asc, rule, value_at, left_out),
            None => Ok(()),
        },
        || match &right_sub {
            Some(rs) => bisect_shells(
                mid + 1,
                end,
                &mask_mid,
                rs,
                rf_asc,
                rule,
                value_at,
                right_out,
            ),
            None => Ok(()),
        },
    );
    res_left?;
    res_right?;
    Ok(())
}

fn solve_shells_divide_and_conquer(
    n: usize,
    graph: &PrecedenceGraph,
    rfs: &[f64],
    is_increasing: bool,
    rule: SelectionRule,
    value_at: &(impl Fn(f64) -> Result<BlockValuation, MineplanningError> + Sync),
) -> Result<Vec<PitResult>, MineplanningError> {
    let m = rfs.len();
    let rf_asc: Vec<f64> = if is_increasing {
        rfs.to_vec()
    } else {
        rfs.iter().rev().copied().collect()
    };

    let mut slots: Vec<Option<PitResult>> = (0..m).map(|_| None).collect();

    // Solve the largest revenue factor first on the full graph to prune V \ X(rf_max).
    let val_max = value_at(rf_asc[m - 1])?;
    let mut ws_max = PseudoflowWorkspace::new(graph, &val_max.value)?;
    let rec_max = run_workspace(graph, &mut ws_max, rule, false)?;
    let mask_max = ws_max.closure_mask(graph);
    slots[m - 1] = Some(pit_result_from_owned_valuation(
        rf_asc[m - 1],
        mask_max.clone(),
        val_max,
        rec_max,
    ));

    let sub_max = induce_subgraph(graph, &mask_max, None)?;
    let empty = vec![false; n];
    bisect_shells(
        0,
        m - 1,
        &empty,
        &sub_max,
        &rf_asc,
        rule,
        value_at,
        &mut slots[..(m - 1)],
    )?;

    let mut shells: Vec<PitResult> = if is_increasing {
        slots
            .into_iter()
            .map(|s| s.expect("every shell slot populated"))
            .collect()
    } else {
        slots
            .into_iter()
            .rev()
            .map(|s| s.expect("every shell slot populated"))
            .collect()
    };
    for (k, shell) in shells.iter_mut().enumerate() {
        shell.record.warm_started = k > 0;
    }
    Ok(shells)
}

fn nested_shells(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    revenue_factors: Option<&[f64]>,
    warm_start: bool,
    monotonic: bool,
    rule: SelectionRule,
    value_at: impl Fn(f64) -> Result<BlockValuation, MineplanningError> + Sync,
) -> Result<NestedShellsResult, MineplanningError> {
    check_nodes(grid, graph)?;
    let n = grid.n_blocks();
    let default_rfs;
    let rfs: &[f64] = match revenue_factors {
        Some(slice) => slice,
        None => {
            default_rfs = default_revenue_factors();
            &default_rfs
        }
    };
    if rfs.is_empty() {
        return Err(MineplanningError::InvalidInput(
            "revenue_factors must not be empty".into(),
        ));
    }
    for (k, &rf) in rfs.iter().enumerate() {
        if !(rf.is_finite() && rf > 0.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "revenue_factors[{k}] must be finite and > 0; got {rf}"
            )));
        }
    }
    let is_increasing = rfs.windows(2).all(|w| w[1] > w[0]);
    let is_decreasing = rfs.windows(2).all(|w| w[1] < w[0]);
    if !is_increasing && !is_decreasing {
        return Err(MineplanningError::InvalidInput(
            "revenue_factors must be strictly increasing or strictly decreasing".into(),
        ));
    }

    let shells = if warm_start && monotonic && rfs.len() >= 2 {
        solve_shells_divide_and_conquer(n, graph, rfs, is_increasing, rule, &value_at)?
    } else {
        let mut shells = Vec::with_capacity(rfs.len());
        let mut workspace: Option<PseudoflowWorkspace> = None;

        for &rf in rfs {
            let val = value_at(rf)?;
            let (mask, record) =
                solve_closure_step(&mut workspace, graph, &val.value, rule, warm_start)?;
            shells.push(pit_result_from_owned_valuation(rf, mask, val, record));
        }
        shells
    };

    // `shell_of_block`: 0..m-1 index of first shell containing block (in ascending shell size), -1 if unmined.
    let mut shell_of_block = vec![-1i32; n];
    let m = shells.len();
    for step in 0..m {
        let k = if is_increasing { step } else { m - 1 - step };
        for (i, &in_shell) in shells[k].mask.iter().enumerate() {
            if in_shell && shell_of_block[i] < 0 {
                shell_of_block[i] = k as i32;
            }
        }
    }

    Ok(NestedShellsResult {
        revenue_factors: rfs.to_vec(),
        shells,
        shell_of_block,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precedence::{PrecedenceBuild, build_slope_precedence};
    use mineplanning_core::{AzimuthInterp, Destination, SlopeSectorRow, SlopeSectorTable};

    #[test]
    fn divide_and_conquer_matches_cold_sequential_bit_for_bit() {
        let (nx, ny, nz) = (12u32, 10u32, 6u32);
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [nx, ny, nz],
            [0.0, 0.0, 0.0],
            None,
            Some("m".into()),
        )
        .unwrap();
        let n = grid.n_blocks();
        let domain = vec![1; n];
        let density = vec![2.6; n];
        let berm = 10.0 * (1.0 / 45.0_f64.to_radians().tan() - 1.0 / 65.0_f64.to_radians().tan());
        let slopes = SlopeSectorTable::new(
            vec![SlopeSectorRow {
                domain: 1,
                azimuth_deg: 0.0,
                face_angle_deg: 65.0,
                bench_height_m: 10.0,
                berm_width_m: berm,
                min_berm_width_m: 2.0,
                inter_ramp_deg: Some(45.0),
                ramp_allowance_deg: None,
            }],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let graph = build_slope_precedence(
            &grid,
            &domain,
            Some(&density),
            &slopes,
            None,
            &PrecedenceBuild {
                max_bench_span: 3,
                use_ramp_allowance: false,
                reduce: true,
                memory_budget_bytes: None,
            },
        )
        .unwrap();
        let econ = EconomicModel::new(vec![
            Destination::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                0.0,
                0.0,
                1.0,
                1.0,
                2.5,
                0.0,
                0.0,
                None,
            )
            .unwrap(),
            Destination::new(
                "leach".into(),
                DestinationKind::Process,
                Some("cu".into()),
                90.0,
                5.0,
                0.55,
                0.01,
                2.5,
                5.0,
                0.0,
                None,
            )
            .unwrap(),
            Destination::new(
                "mill".into(),
                DestinationKind::Process,
                Some("cu".into()),
                90.0,
                5.0,
                0.88,
                0.01,
                2.5,
                14.0,
                0.0,
                None,
            )
            .unwrap(),
        ])
        .unwrap();

        let mut state = 0xD1C0_0001_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cu: Vec<f64> = (0..n)
            .map(|i| {
                let (ix, iy, iz) = grid.ijk_of_node(i);
                let d2 = ((ix as f64 - 5.5).powi(2) + (iy as f64 - 4.5).powi(2)) / 10.0;
                (30.0 * (-d2).exp() * (0.4 + 0.15 * (nz - 1 - iz) as f64) * (0.3 + 1.4 * next()))
                    .max(0.0)
            })
            .collect();
        let mut grades = BTreeMap::new();
        grades.insert("cu".to_string(), cu.clone());

        let rfs: Vec<f64> = (0..15).map(|k| 0.30 + k as f64 * 0.08).collect();
        let warm = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs),
            true,
            SelectionRule::HighestLabel,
        )
        .unwrap();
        let cold = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs),
            false,
            SelectionRule::HighestLabel,
        )
        .unwrap();
        let slice_warm = solve_nested_shells_slices(
            &grid,
            &graph,
            &econ,
            &density,
            &[("cu", cu.as_slice())],
            Some(&rfs),
            true,
            SelectionRule::HighestLabel,
        )
        .unwrap();

        assert_eq!(warm.shell_of_block, cold.shell_of_block);
        assert_eq!(slice_warm.shell_of_block, cold.shell_of_block);
        let mut warm_mergers = 0u64;
        let mut cold_mergers = 0u64;
        for k in 0..rfs.len() {
            assert_eq!(warm.shells[k].mask, cold.shells[k].mask, "shell {k}");
            assert_eq!(slice_warm.shells[k].mask, cold.shells[k].mask, "slice {k}");
            assert_eq!(warm.shells[k].total_value, cold.shells[k].total_value);
            assert_eq!(
                warm.shells[k].destination_idx,
                cold.shells[k].destination_idx
            );
            if k > 0 {
                assert!(warm.shells[k].record.warm_started);
                assert!(!cold.shells[k].record.warm_started);
            }
            warm_mergers += warm.shells[k].record.mergers;
            cold_mergers += cold.shells[k].record.mergers;
        }
        assert!(
            warm_mergers < cold_mergers / 2,
            "warm_mergers={warm_mergers} vs cold_mergers={cold_mergers}"
        );

        let rfs_desc: Vec<f64> = rfs.iter().rev().copied().collect();
        let warm_desc = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs_desc),
            true,
            SelectionRule::LowestLabel,
        )
        .unwrap();
        for k in 0..rfs.len() {
            assert_eq!(
                warm_desc.shells[k].mask,
                cold.shells[rfs.len() - 1 - k].mask
            );
            if k > 0 {
                assert!(warm_desc.shells[k].record.warm_started);
            }
        }
    }
}
