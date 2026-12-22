use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, EconomicModel, MineplanningError, NeumaierSum,
    ScenarioAttributes, Table, evaluate_economics_slices, evaluate_expected_economics,
    from_json_str, to_json_string,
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

pub(crate) fn solve_closure_step_with_threshold(
    workspace: &mut Option<PseudoflowWorkspace>,
    graph: &PrecedenceGraph,
    weights: &[f64],
    tie_threshold: f64,
    rule: SelectionRule,
    warm_start: bool,
) -> Result<(Vec<bool>, SolveRecord), MineplanningError> {
    if let Some(ws) = workspace.as_mut() {
        ws.warm_update_with(graph, weights, tie_threshold)?;
        let record = run_workspace(graph, ws, rule, true)?;
        return Ok((ws.closure_mask(graph), record));
    }
    let mut ws = PseudoflowWorkspace::with_tie_threshold(graph, weights, tie_threshold)?;
    let record = run_workspace(graph, &mut ws, rule, false)?;
    let mask = ws.closure_mask(graph);
    if warm_start {
        *workspace = Some(ws);
    }
    Ok((mask, record))
}

/// Induced subgraph `G[keep]` retaining kept nodes in strictly ascending order.
pub(crate) struct InducedSubgraph {
    pub(crate) graph: PrecedenceGraph,
    /// `nodes[local]` is the original full-graph node id (strictly increasing).
    pub(crate) nodes: Vec<u32>,
}

/// Build the induced subgraph on nodes where `keep[u]` is true. When `parent_orig`
/// is `Some`, `nodes` stores the composed mapping back to the root full graph.
pub(crate) fn induce_subgraph(
    graph: &PrecedenceGraph,
    keep: &[bool],
    parent_orig: Option<&[u32]>,
) -> Result<InducedSubgraph, MineplanningError> {
    let n = graph.n_nodes() as usize;
    debug_assert_eq!(keep.len(), n);
    let mut local_of = vec![u32::MAX; n];
    let mut nodes = Vec::new();
    for (u, &on) in keep.iter().enumerate() {
        if on {
            local_of[u] = nodes.len() as u32;
            nodes.push(match parent_orig {
                Some(orig) => orig[u],
                None => u as u32,
            });
        }
    }
    let m = nodes.len();
    if m == 0 {
        return Ok(InducedSubgraph {
            graph: PrecedenceGraph::from_arcs(0, Vec::new())?,
            nodes,
        });
    }
    let mut lengths = Vec::with_capacity(m);
    let mut targets = Vec::new();
    let mut all_ascending = true;
    for (u, &lu) in local_of.iter().enumerate() {
        if lu == u32::MAX {
            continue;
        }
        let start = targets.len();
        for &v in graph.predecessors(u as u32) {
            let lv = local_of[v as usize];
            if lv != u32::MAX {
                if lv <= lu {
                    all_ascending = false;
                }
                targets.push(lv);
            }
        }
        lengths.push((targets.len() - start) as u32);
    }
    let sub_graph = if all_ascending {
        let sub_covered = graph.covered().map(|c| {
            keep.iter()
                .enumerate()
                .filter_map(|(u, &on)| on.then_some(c[u]))
                .collect()
        });
        PrecedenceGraph::from_ascending_lists(m as u32, vec![(lengths, targets)], sub_covered)?
    } else {
        let mut arcs = Vec::with_capacity(targets.len());
        let mut pos = 0usize;
        for (lu, &len) in lengths.iter().enumerate() {
            let end = pos + len as usize;
            for &lv in &targets[pos..end] {
                arcs.push((lu as u32, lv));
            }
            pos = end;
        }
        PrecedenceGraph::from_arcs(m as u32, arcs)?
    };
    Ok(InducedSubgraph {
        graph: sub_graph,
        nodes,
    })
}

fn pit_totals(mask: &[bool], val: &BlockValuation) -> (f64, f64, f64, f64, f64) {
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
    (tot_t, ore_t, waste_t, strip_ratio, total_value.total())
}

/// Assemble a [`PitResult`] from a closure `mask`, `val`, and `record`.
pub fn pit_result_from_valuation(
    revenue_factor: f64,
    mask: Vec<bool>,
    val: &BlockValuation,
    record: SolveRecord,
) -> PitResult {
    let (total_tonnes, ore_tonnes, waste_tonnes, strip_ratio, total_value) = pit_totals(&mask, val);
    PitResult {
        revenue_factor,
        mask,
        total_tonnes,
        ore_tonnes,
        waste_tonnes,
        strip_ratio,
        total_value,
        destination_idx: val.destination_idx.clone(),
        record,
    }
}

/// Assemble a [`PitResult`] moving `val.destination_idx` without cloning it.
pub(crate) fn pit_result_from_owned_valuation(
    revenue_factor: f64,
    mask: Vec<bool>,
    val: BlockValuation,
    record: SolveRecord,
) -> PitResult {
    let (total_tonnes, ore_tonnes, waste_tonnes, strip_ratio, total_value) =
        pit_totals(&mask, &val);
    PitResult {
        revenue_factor,
        mask,
        total_tonnes,
        ore_tonnes,
        waste_tonnes,
        strip_ratio,
        total_value,
        destination_idx: val.destination_idx,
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
    let grade_slices: Vec<(&str, &[f64])> = grades
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    solve_ultimate_pit_slices(
        grid,
        graph,
        econ,
        density,
        &grade_slices,
        revenue_factor,
        rule,
    )
}

/// Zero-copy slice version of [`solve_ultimate_pit`].
pub fn solve_ultimate_pit_slices(
    grid: &BlockGrid,
    graph: &PrecedenceGraph,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<PitResult, MineplanningError> {
    check_nodes(grid, graph)?;
    let val = evaluate_economics_slices(grid, econ, density, grades, Some(revenue_factor))?;
    closure_pit_owned(graph, val, revenue_factor, rule)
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
    closure_pit_owned(graph, val, revenue_factor, rule)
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

fn closure_pit_owned(
    graph: &PrecedenceGraph,
    val: BlockValuation,
    revenue_factor: f64,
    rule: SelectionRule,
) -> Result<PitResult, MineplanningError> {
    let (mask, _, record) = solve_max_closure(graph, &val.value, rule)?;
    Ok(pit_result_from_owned_valuation(
        revenue_factor,
        mask,
        val,
        record,
    ))
}
