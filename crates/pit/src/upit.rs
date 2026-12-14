use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, ColumnValues, EconomicModel, MineplanningError, NeumaierSum,
    ScenarioAttributes, Table, evaluate_economics, evaluate_expected_economics,
};
use mineplanning_solver::{PrecedenceGraph, SelectionRule, SolveRecord, solve_max_closure};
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
        let blocks = self.mask.iter().filter(|&&b| b).count() as i64;
        Table {
            columns: vec![
                Column {
                    name: "revenue_factor".into(),
                    unit: None,
                    values: ColumnValues::F64(vec![self.revenue_factor]),
                },
                Column {
                    name: "blocks".into(),
                    unit: None,
                    values: ColumnValues::I64(vec![blocks]),
                },
                Column {
                    name: "total_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(vec![self.total_tonnes]),
                },
                Column {
                    name: "ore_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(vec![self.ore_tonnes]),
                },
                Column {
                    name: "waste_tonnes".into(),
                    unit: Some("t".into()),
                    values: ColumnValues::F64(vec![self.waste_tonnes]),
                },
                Column {
                    name: "strip_ratio".into(),
                    unit: None,
                    values: ColumnValues::F64(vec![self.strip_ratio]),
                },
                Column {
                    name: "total_value".into(),
                    unit: Some("currency".into()),
                    values: ColumnValues::F64(vec![self.total_value]),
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
        let res: Self = serde_json::from_str(text)
            .map_err(|e| MineplanningError::InvalidInput(format!("not a PitResult JSON: {e}")))?;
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
