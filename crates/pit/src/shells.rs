use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, ColumnValues, EconomicModel, MineplanningError,
    ScenarioAttributes, Table, evaluate_economics, evaluate_expected_economics,
};
use mineplanning_solver::{
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, pseudoflow::run_workspace,
};
use serde::{Deserialize, Serialize};

use crate::upit::{PitResult, check_nodes, pit_result_from_valuation};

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
        let m = self.shells.len();
        let mut shell_idx = Vec::with_capacity(m);
        let mut rfs = Vec::with_capacity(m);
        let mut blocks = Vec::with_capacity(m);
        let mut total_tonnes = Vec::with_capacity(m);
        let mut ore_tonnes = Vec::with_capacity(m);
        let mut waste_tonnes = Vec::with_capacity(m);
        let mut strip_ratio = Vec::with_capacity(m);
        let mut total_value = Vec::with_capacity(m);
        for (k, s) in self.shells.iter().enumerate() {
            shell_idx.push(k as i32);
            rfs.push(s.revenue_factor);
            blocks.push(s.mask.iter().filter(|&&b| b).count() as i64);
            total_tonnes.push(s.total_tonnes);
            ore_tonnes.push(s.ore_tonnes);
            waste_tonnes.push(s.waste_tonnes);
            strip_ratio.push(s.strip_ratio);
            total_value.push(s.total_value);
        }
        Table {
            columns: vec![
                Column {
                    name: "shell".into(),
                    unit: None,
                    values: ColumnValues::I32(shell_idx),
                },
                Column {
                    name: "revenue_factor".into(),
                    unit: None,
                    values: ColumnValues::F64(rfs),
                },
                Column {
                    name: "blocks".into(),
                    unit: None,
                    values: ColumnValues::I64(blocks),
                },
                Column {
                    name: "total_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(total_tonnes),
                },
                Column {
                    name: "ore_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(ore_tonnes),
                },
                Column {
                    name: "waste_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(waste_tonnes),
                },
                Column {
                    name: "strip_ratio".into(),
                    unit: None,
                    values: ColumnValues::F64(strip_ratio),
                },
                Column {
                    name: "total_value".into(),
                    unit: Some("currency".into()),
                    values: ColumnValues::F64(total_value),
                },
            ],
            crs: None,
            length_unit: None,
        }
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a NestedShellsResult JSON: {e}"))
        })?;
        if res.revenue_factors.is_empty() || res.revenue_factors.len() != res.shells.len() {
            return Err(MineplanningError::InvalidInput(
                "NestedShellsResult revenue_factors and shells lengths must match and be non-empty"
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
        let (mask, record) = if warm_start {
            if let Some(ws) = &mut workspace {
                ws.warm_update(graph, &val.value)?;
                let rec = run_workspace(graph, ws, rule, true)?;
                (ws.closure_mask(graph), rec)
            } else {
                let mut ws = PseudoflowWorkspace::new(graph, &val.value)?;
                let rec = run_workspace(graph, &mut ws, rule, false)?;
                let mask = ws.closure_mask(graph);
                workspace = Some(ws);
                (mask, rec)
            }
        } else {
            let mut ws = PseudoflowWorkspace::new(graph, &val.value)?;
            let rec = run_workspace(graph, &mut ws, rule, false)?;
            (ws.closure_mask(graph), rec)
        };
        shells.push(pit_result_from_valuation(rf, mask, &val, record));
    }

    // `shell_of_block`: 0..m-1 index of first shell containing block (in ascending shell size), -1 if unmined.
    let mut shell_of_block = vec![-1i32; n];
    if is_increasing {
        for (k, shell) in shells.iter().enumerate() {
            for (i, &in_shell) in shell.mask.iter().enumerate() {
                if in_shell && shell_of_block[i] < 0 {
                    shell_of_block[i] = k as i32;
                }
            }
        }
    } else {
        for (k, shell) in shells.iter().enumerate().rev() {
            for (i, &in_shell) in shell.mask.iter().enumerate() {
                if in_shell && shell_of_block[i] < 0 {
                    shell_of_block[i] = k as i32;
                }
            }
        }
    }

    Ok(NestedShellsResult {
        revenue_factors: rfs.to_vec(),
        shells,
        shell_of_block,
    })
}
