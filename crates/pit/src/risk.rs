//! Pit risk over grade realisations: one ultimate pit per realisation, block mining
//! probabilities, probability shells, the spread and downside risk of block-set totals over
//! realisations, and the frontier of pits that trade expected value against downside risk.

use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, ColumnValues, EconomicModel, MemoryBudget,
    MineplanningError, NeumaierSum, ScenarioAttributes, Table, evaluate_economics,
    evaluate_expected_economics,
};
use mineplanning_solver::{
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, SolveRecord, pseudoflow::run_workspace,
    solve_max_closure,
};
use serde::{Deserialize, Serialize};

use crate::upit::{PitResult, check_nodes, pit_result_from_valuation};

/// Probabilities sum to 1 within this tolerance (as in `evaluate_expected_economics`), so
/// thresholds on summed probabilities use it too.
const PROBABILITY_TOL: f64 = 1e-9;

/// Lower-tail share of the probability behind the CVaR when the caller gives none.
pub const DEFAULT_TAIL: f64 = 0.1;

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
    // totals[set][4] is the value.
    let downside: Vec<DownsideRisk> = totals
        .iter()
        .map(|set| downside(&set[4], &probabilities, target, alpha).0)
        .collect();
    let risk_col = |name: &str, f: fn(&DownsideRisk) -> f64| {
        f64_col(name, Some("currency"), downside.iter().map(f).collect())
    };
    summary.push(risk_col("value_target", |d| d.target));
    summary.push(risk_col("value_semi_deviation", |d| d.semi_deviation));
    summary.push(risk_col("value_cvar", |d| d.cvar));
    summary.push(f64_col(
        "value_cv",
        None,
        downside
            .iter()
            .map(DownsideRisk::coefficient_of_variation)
            .collect(),
    ));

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

/// [`DownsideRisk`] of `x` under `p`, and the shortfall `max(0, T - x_l)` of each realisation.
/// Without a `target` the shortfalls and the standard deviation come from the deviations
/// above the smallest value, so values that are all equal give exactly zero.
fn downside(x: &[f64], p: &[f64], target: Option<f64>, alpha: f64) -> (DownsideRisk, Vec<f64>) {
    let weighted = |f: &dyn Fn(usize) -> f64| {
        let mut sum = NeumaierSum::new();
        for (k, pk) in p.iter().enumerate() {
            sum.add(pk * f(k));
        }
        sum.total()
    };
    let expected_value = weighted(&|k| x[k]);
    let mut order: Vec<usize> = (0..x.len()).filter(|&k| p[k] > 0.0).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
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
        let currency = |name: &str, f: &dyn Fn(&FrontierPit) -> f64| {
            f64_col(name, Some("currency"), self.points.iter().map(f).collect())
        };
        let tonnes = |name: &str, f: &dyn Fn(&PitResult) -> f64| {
            f64_col(
                name,
                Some("t"),
                self.points.iter().map(|p| f(&p.pit)).collect(),
            )
        };
        let plain = |name: &str, f: &dyn Fn(&FrontierPit) -> f64| {
            f64_col(name, None, self.points.iter().map(f).collect())
        };
        Table {
            columns: vec![
                i32_col("point", (0..self.points.len() as i32).collect()),
                plain("risk_aversion", &|p| p.risk_aversion),
                Column {
                    name: "blocks".into(),
                    unit: None,
                    values: ColumnValues::I64(
                        self.points
                            .iter()
                            .map(|p| p.pit.mask.iter().filter(|&&b| b).count() as i64)
                            .collect(),
                    ),
                },
                tonnes("total_tonnes", &|p| p.total_tonnes),
                tonnes("ore_tonnes", &|p| p.ore_tonnes),
                tonnes("waste_tonnes", &|p| p.waste_tonnes),
                plain("strip_ratio", &|p| p.pit.strip_ratio),
                currency("expected_value", &|p| p.risk.expected_value),
                currency("target", &|p| p.risk.target),
                currency("semi_deviation", &|p| p.risk.semi_deviation),
                currency("cvar", &|p| p.risk.cvar),
                plain("cv", &|p| p.risk.coefficient_of_variation()),
                currency("lagrangian_gap", &|p| p.lagrangian_gap),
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
            MineplanningError::InvalidInput(format!("not a PitRiskFrontier JSON: {e}"))
        })?;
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
    let p = scenario_probabilities(n, attrs)?;
    let s = p.len();
    let ev = evaluate_expected_economics(grid, econ, attrs, Some(revenue_factor))?;
    MemoryBudget::resolve(None).ensure(
        8 * n as u64 * s as u64,
        "pit_risk_frontier holds one value per block and realisation",
    )?;
    let mut values = Vec::with_capacity(s);
    for k in 0..s {
        values.push(realisation_valuation(grid, econ, attrs, k, revenue_factor)?.value);
    }

    let mut solves = 0;
    let mut workspace: Option<PseudoflowWorkspace> = None;
    let mut solve = |weights: &[f64]| -> Result<(Vec<bool>, SolveRecord), MineplanningError> {
        solves += 1;
        if let Some(ws) = &mut workspace {
            ws.warm_update(graph, weights)?;
            let record = run_workspace(graph, ws, rule, true)?;
            return Ok((ws.closure_mask(graph), record));
        }
        let mut ws = PseudoflowWorkspace::new(graph, weights)?;
        let record = run_workspace(graph, &mut ws, rule, false)?;
        let mask = ws.closure_mask(graph);
        if options.warm_start {
            workspace = Some(ws);
        }
        Ok((mask, record))
    };
    let candidate = |mask: Vec<bool>, record, weights: Vec<f64>| {
        let mined: Vec<u32> = (0..n as u32).filter(|&i| mask[i as usize]).collect();
        let v: Vec<f64> = values
            .iter()
            .map(|col| {
                let mut sum = NeumaierSum::new();
                for &i in &mined {
                    sum.add(col[i as usize]);
                }
                sum.total()
            })
            .collect();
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
        let mut sum = NeumaierSum::new();
        for (k, ak) in a.iter().enumerate() {
            sum.add(ak * b(k));
        }
        sum.total()
    };

    let (mask, record) = solve(&ev.value)?;
    let first = candidate(mask, record, p.clone());
    // (kappa, upper bound on F over every closure); the expected-value pit is the maximum at 0.
    let mut bounds = vec![(0.0, first.risk.expected_value)];
    // With no shortfall the expected-value pit has the most value and no risk.
    let flat = first.risk.semi_deviation == 0.0;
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
            block_weights.iter_mut().for_each(|b| *b = 0.0);
            for (wk, col) in w.iter().zip(&values) {
                for (b, v) in block_weights.iter_mut().zip(col) {
                    *b += wk * v;
                }
            }
            let (mask, record) = solve(&block_weights)?;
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
    check_probabilities(p)?;
    Ok(p.to_vec())
}

fn check_probabilities(p: &[f64]) -> Result<(), MineplanningError> {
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
    Ok(())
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
}
