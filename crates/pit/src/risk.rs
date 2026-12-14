//! Pit risk over grade realisations: one ultimate pit per realisation, block mining
//! probabilities, probability shells, and the spread of block-set totals over realisations.

use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, ColumnValues, EconomicModel, MineplanningError, NeumaierSum,
    ScenarioAttributes, Table, evaluate_economics,
};
use mineplanning_solver::{PrecedenceGraph, SelectionRule, solve_max_closure};
use serde::{Deserialize, Serialize};

use crate::upit::{PitResult, check_nodes, pit_result_from_valuation};

/// Probabilities sum to 1 within this tolerance (as in `evaluate_expected_economics`), so
/// thresholds on summed probabilities use it too.
const PROBABILITY_TOL: f64 = 1e-9;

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
        let s = self.pits.len();
        let mut cols: [Vec<f64>; 5] = Default::default();
        for p in &self.pits {
            cols[0].push(p.total_tonnes);
            cols[1].push(p.ore_tonnes);
            cols[2].push(p.waste_tonnes);
            cols[3].push(p.strip_ratio);
            cols[4].push(p.total_value);
        }
        let [total, ore, waste, sr, value] = cols;
        Table {
            columns: vec![
                i32_col("realisation", (0..s as i32).collect()),
                f64_col("probability", None, self.probabilities.clone()),
                Column {
                    name: "blocks".into(),
                    unit: None,
                    values: ColumnValues::I64(
                        self.pits
                            .iter()
                            .map(|p| p.mask.iter().filter(|&&b| b).count() as i64)
                            .collect(),
                    ),
                },
                f64_col("total_tonnes", Some("t"), total),
                f64_col("ore_tonnes", Some("t"), ore),
                f64_col("waste_tonnes", Some("t"), waste),
                f64_col("strip_ratio", None, sr),
                f64_col("total_value", Some("currency"), value),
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
            MineplanningError::InvalidInput(format!("not a RealisationPits JSON: {e}"))
        })?;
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
    let probabilities = scenario_probabilities(grid.n_blocks(), attrs)?;
    let mut mining_probability = vec![0.0; grid.n_blocks()];
    let mut pits = Vec::with_capacity(attrs.n_scenarios);
    for (k, &p) in probabilities.iter().enumerate() {
        let val = realisation_valuation(grid, econ, attrs, k, revenue_factor)?;
        let (mask, _, record) = solve_max_closure(graph, &val.value, rule)?;
        // Plain sums in realisation order: a block mined in a superset of realisations
        // never gets a smaller float sum, which keeps every probability shell closed.
        for (m, &mined) in mining_probability.iter_mut().zip(&mask) {
            if mined {
                *m += p;
            }
        }
        pits.push(pit_result_from_valuation(
            revenue_factor,
            mask,
            &val,
            record,
        ));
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
/// is the smallest total whose cumulative probability reaches it.
pub fn evaluate_set_risk(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    sets: &[&[bool]],
    revenue_factor: f64,
    quantiles: &[f64],
) -> Result<SetRiskProfile, MineplanningError> {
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
    let probabilities = scenario_probabilities(n, attrs)?;
    let s = probabilities.len();
    // totals[set][total][realisation]
    let mut totals = vec![[(); 5].map(|_| vec![0.0; s]); sets.len()];
    for k in 0..s {
        let val = realisation_valuation(grid, econ, attrs, k, revenue_factor)?;
        let fields: [&[f64]; 5] = [
            &val.tonnes,
            &val.ore_tonnes,
            &val.contained_metal,
            &val.recovered_metal,
            &val.value,
        ];
        for (set, out) in sets.iter().zip(totals.iter_mut()) {
            let mut sums = [(); 5].map(|_| NeumaierSum::new());
            for (i, _) in set.iter().enumerate().filter(|(_, b)| **b) {
                for (sum, f) in sums.iter_mut().zip(fields) {
                    sum.add(f[i]);
                }
            }
            for (o, sum) in out.iter_mut().zip(sums) {
                o[k] = sum.total();
            }
        }
    }

    let n_sets = sets.len();
    let mut summary = vec![
        i32_col("set", (0..n_sets as i32).collect()),
        Column {
            name: "blocks".into(),
            unit: None,
            values: ColumnValues::I64(
                sets.iter()
                    .map(|m| m.iter().filter(|&&b| b).count() as i64)
                    .collect(),
            ),
        },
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
            summary.push(f64_col(
                &format!("{name}_{stat}"),
                Some(unit),
                stats.iter().map(|v| v[j]).collect(),
            ));
        }
    }

    let mut by_realisation = vec![
        i32_col(
            "set",
            (0..n_sets as i32)
                .flat_map(|k| std::iter::repeat_n(k, s))
                .collect(),
        ),
        i32_col(
            "realisation",
            (0..n_sets).flat_map(|_| 0..s as i32).collect(),
        ),
        f64_col("probability", None, probabilities.repeat(n_sets)),
    ];
    for (t, (name, unit)) in TOTALS.iter().enumerate() {
        by_realisation.push(f64_col(
            name,
            Some(unit),
            totals
                .iter()
                .flat_map(|set| set[t].iter().copied())
                .collect(),
        ));
    }
    let table = |columns| Table {
        columns,
        crs: None,
        length_unit: None,
    };
    Ok(SetRiskProfile {
        summary: table(summary),
        by_realisation: table(by_realisation),
    })
}

/// `[mean, min, max, quantiles...]` of `x` under `p`; min, max and the quantiles skip
/// realisations of zero probability.
fn spread(x: &[f64], p: &[f64], quantiles: &[f64]) -> Vec<f64> {
    let mut mean = NeumaierSum::new();
    for (xs, ps) in x.iter().zip(p) {
        mean.add(xs * ps);
    }
    let mut order: Vec<usize> = (0..x.len()).filter(|&k| p[k] > 0.0).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
    let mut out = vec![mean.total(), x[order[0]], x[order[order.len() - 1]]];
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

/// Validated realisation probabilities of `attrs` (or `1 / S` each), after checking that
/// density and every grade array hold `n` or `n * S` values.
fn scenario_probabilities(
    n: usize,
    attrs: &ScenarioAttributes<'_>,
) -> Result<Vec<f64>, MineplanningError> {
    let s = attrs.n_scenarios;
    if s == 0 {
        return Err(MineplanningError::InvalidInput(
            "n_scenarios must be at least 1".into(),
        ));
    }
    let arrays = std::iter::once(("density".to_string(), attrs.density.len())).chain(
        attrs
            .grades
            .iter()
            .map(|(k, v)| (format!("grade {k}"), v.len())),
    );
    for (what, len) in arrays {
        if len != n && len != n * s {
            return Err(MineplanningError::InvalidInput(format!(
                "{what} has {len} values; pass N = {n} or N * S = {} block-major values",
                n * s
            )));
        }
    }
    let Some(p) = attrs.probabilities else {
        return Ok(vec![1.0 / s as f64; s]);
    };
    if p.len() != s {
        return Err(MineplanningError::InvalidInput(format!(
            "probabilities has {} values for {s} realisations",
            p.len()
        )));
    }
    if let Some(k) = p.iter().position(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(MineplanningError::InvalidInput(format!(
            "probabilities[{k}] must be finite and >= 0"
        )));
    }
    let total: f64 = p.iter().sum();
    if (total - 1.0).abs() > PROBABILITY_TOL {
        return Err(MineplanningError::InvalidInput(format!(
            "probabilities must sum to 1; they sum to {total}"
        )));
    }
    Ok(p.to_vec())
}

/// Block valuation of realisation `k` alone; lengths were checked by
/// [`scenario_probabilities`].
fn realisation_valuation(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    k: usize,
    revenue_factor: f64,
) -> Result<BlockValuation, MineplanningError> {
    let n = grid.n_blocks();
    let s = attrs.n_scenarios;
    let pick = |v: &[f64]| -> Vec<f64> {
        if v.len() == n {
            v.to_vec()
        } else {
            (0..n).map(|i| v[i * s + k]).collect()
        }
    };
    let density = pick(attrs.density);
    let grades: BTreeMap<String, Vec<f64>> = attrs
        .grades
        .iter()
        .map(|(name, v)| (name.clone(), pick(v)))
        .collect();
    evaluate_economics(grid, econ, &density, &grades, Some(revenue_factor)).map_err(|e| match e {
        MineplanningError::InvalidInput(msg) => {
            MineplanningError::InvalidInput(format!("realisation {k}: {msg}"))
        }
        other => other,
    })
}

fn f64_col(name: &str, unit: Option<&str>, values: Vec<f64>) -> Column {
    Column {
        name: name.into(),
        unit: unit.map(Into::into),
        values: ColumnValues::F64(values),
    }
}

fn i32_col(name: &str, values: Vec<i32>) -> Column {
    Column {
        name: name.into(),
        unit: None,
        values: ColumnValues::I32(values),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upit::{solve_ultimate_pit, solve_ultimate_pit_expected};
    use mineplanning_core::{Destination, DestinationKind, evaluate_expected_economics};

    const NX: usize = 8;
    const NZ: usize = 4;
    const S: usize = 12;

    /// A 2D section of 10 m blocks; a block needs the three blocks above it (45 degrees).
    fn section() -> (BlockGrid, PrecedenceGraph) {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [NX as u32, 1, NZ as u32],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let mut arcs = Vec::new();
        for iz in 0..NZ - 1 {
            for ix in 0..NX {
                for jx in ix.saturating_sub(1)..(ix + 2).min(NX) {
                    arcs.push(((iz * NX + ix) as u32, ((iz + 1) * NX + jx) as u32));
                }
            }
        }
        let graph = PrecedenceGraph::from_arcs((NX * NZ) as u32, arcs).unwrap();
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
}
