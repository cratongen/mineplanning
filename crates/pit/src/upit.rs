use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, EconomicModel, MineplanningError, NeumaierSum,
    ScenarioAttributes, Table, evaluate_economics, evaluate_expected_economics, from_json_str,
    to_json_string,
};
use mineplanning_solver::{
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, SolveRecord, pseudoflow::run_workspace,
    solve_max_closure,
};
use serde::{Deserialize, Serialize};

/// Ultimate pit or single nested shell result at one revenue factor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PitResult {
    pub revenue_factor: f64,
    pub mask: Vec<bool>,
    pub total_tonnes: f64,
    pub ore_tonnes: f64,
    pub waste_tonnes: f64,
    pub strip_ratio: f64,
    pub total_value: f64,
    pub destination_idx: Vec<i32>,
    pub record: SolveRecord,
}

impl PitResult {
    pub fn to_table(&self) -> Table {
        let mut columns = vec![Column::f64(
            "revenue_factor",
            None,
            vec![self.revenue_factor],
        )];
        columns.extend(pit_summary_columns(std::iter::once(self), true));
        Table::new(columns)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "PitResult")?;
        if !(res.revenue_factor.is_finite() && res.revenue_factor > 0.0) {
            return Err(MineplanningError::InvalidInput(
                "revenue_factor must be finite and > 0".into(),
            ));
        }
        if res.mask.len() != res.destination_idx.len() {
            return Err(MineplanningError::InvalidInput(
                "mask and destination_idx lengths differ".into(),
            ));
        }
        Ok(res)
    }
}

pub(crate) fn pit_summary_columns<'a>(
    pits: impl Iterator<Item = &'a PitResult>,
    include_total_value: bool,
) -> Vec<Column> {
    let mut blocks = Vec::new();
    let mut total_tonnes = Vec::new();
    let mut ore_tonnes = Vec::new();
    let mut waste_tonnes = Vec::new();
    let mut strip_ratio = Vec::new();
    let mut total_value = Vec::new();
    for p in pits {
        blocks.push(p.mask.iter().filter(|&&b| b).count() as i64);
        total_tonnes.push(p.total_tonnes);
        ore_tonnes.push(p.ore_tonnes);
        waste_tonnes.push(p.waste_tonnes);
        strip_ratio.push(p.strip_ratio);
        if include_total_value {
            total_value.push(p.total_value);
        }
    }
    let mut columns = vec![
        Column::i64("blocks", blocks),
        Column::f64("total_tonnes", Some("t"), total_tonnes),
        Column::f64("ore_tonnes", Some("t"), ore_tonnes),
        Column::f64("waste_tonnes", Some("t"), waste_tonnes),
        Column::f64("strip_ratio", None, strip_ratio),
    ];
    if include_total_value {
        columns.push(Column::f64("total_value", Some("currency"), total_value));
    }
    columns
}

pub(crate) fn solve_closure_step(
    workspace: &mut Option<PseudoflowWorkspace>,
    graph: &PrecedenceGraph,
    weights: &[f64],
    rule: SelectionRule,
    warm_start: bool,
) -> Result<(Vec<bool>, SolveRecord), MineplanningError> {
    if let Some(ws) = workspace.as_mut() {
        ws.warm_update(graph, weights)?;
        let record = run_workspace(graph, ws, rule, true)?;
        return Ok((ws.closure_mask(graph), record));
    }
    let mut ws = PseudoflowWorkspace::new(graph, weights)?;
    let record = run_workspace(graph, &mut ws, rule, false)?;
    let mask = ws.closure_mask(graph);
    if warm_start {
        *workspace = Some(ws);
    }
    Ok((mask, record))
}

/// Assemble a [`PitResult`] from a closure `mask`, `val`, and `record`.
pub fn pit_result_from_valuation(
    revenue_factor: f64,
    mask: Vec<bool>,
    val: &BlockValuation,
    record: SolveRecord,
) -> PitResult {
    let mut total_tonnes = NeumaierSum::new();
    let mut ore_tonnes = NeumaierSum::new();
    let mut waste_tonnes = NeumaierSum::new();
    let mut total_value = NeumaierSum::new();
    for (i, &in_pit) in mask.iter().enumerate() {
        if in_pit {
            let t = val.tonnes[i];
            let o = val.ore_tonnes[i];
            total_tonnes.add(t);
            ore_tonnes.add(o);
            waste_tonnes.add(t - o);
            total_value.add(val.value[i]);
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
        destination_idx: val.destination_idx.clone(),
        record,
    }
}

/// Solve the ultimate pit at `revenue_factor` using Hochbaum's pseudoflow algorithm.
pub fn solve_ultimate_pit(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<PitResult, MineplanningError> {
    check_nodes(grid, graph)?;
    let val = evaluate_economics(grid, econ, density, grades, Some(revenue_factor))?;
    closure_pit(graph, &val, revenue_factor, rule)
}

/// Solve the expected-value ultimate pit over realisations: block weights
/// `sum_s p_s max_d f_d(a_{i,s})` from [`evaluate_expected_economics`].
pub fn solve_ultimate_pit_expected(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<PitResult, MineplanningError> {
    check_nodes(grid, graph)?;
    let val = evaluate_expected_economics(grid, econ, attrs, Some(revenue_factor))?;
    closure_pit(graph, &val, revenue_factor, rule)
}

pub(crate) fn check_nodes(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
) -> Result<(), MineplanningError> {
    let n = grid.n_blocks();
    if graph.n_nodes() as usize != n {
        return Err(MineplanningError::InvalidInput(format!(
            "graph has {} nodes; the block model has {n} blocks",
            graph.n_nodes()
        )));
    }
    Ok(())
}

fn closure_pit(
    graph: &PrecedenceGraph,
    val: &BlockValuation,
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<PitResult, MineplanningError> {
    let (mask, _, record) = solve_max_closure(graph, &val.value, rule)?;
    Ok(pit_result_from_valuation(revenue_factor, mask, val, record))
}
