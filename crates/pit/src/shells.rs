use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, EconomicModel, MineplanningError, ScenarioAttributes, Table,
    evaluate_economics, evaluate_expected_economics, from_json_str, to_json_string,
};
use mineplanning_solver::{PrecedenceGraph, PseudoflowWorkspace, SelectionRule};
use serde::{Deserialize, Serialize};

use crate::upit::{
    PitResult, check_nodes, pit_result_from_valuation, pit_summary_columns, solve_closure_step,
};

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
    nested_shells(grid, graph, revenue_factors, warm_start, rule, |rf| {
        evaluate_economics(grid, econ, density, grades, Some(rf))
    })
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
    nested_shells(grid, graph, revenue_factors, warm_start, rule, |rf| {
        evaluate_expected_economics(grid, econ, attrs, Some(rf))
    })
}

fn nested_shells(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    revenue_factors: Option<&[f64]>,
    warm_start: bool,
    rule: SelectionRule,
    value_at: impl Fn(f64) -> Result<BlockValuation, MineplanningError>,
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

    let mut shells = Vec::with_capacity(rfs.len());
    let mut workspace: Option<PseudoflowWorkspace> = None;

    for &rf in rfs {
        let val = value_at(rf)?;
        let (mask, record) =
            solve_closure_step(&mut workspace, graph, &val.value, rule, warm_start)?;
        shells.push(pit_result_from_valuation(rf, mask, &val, record));
    }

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
