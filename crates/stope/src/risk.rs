//! Stope inventory risk over grade realisations: one exact stope layout per realisation with
//! the inclusion probability of each block, and the totals of fixed layouts in every
//! realisation by stope, by level and over the whole layout.

use std::collections::BTreeMap;

use mineplanning_core::{
    Column, EconomicModel, MineplanningError, Table, from_json_str, to_json_string,
};
use mineplanning_solver::MipSettings;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conflict::{PillarRules, build_pillar_conflicts};
use crate::dilution::SectionStencil;
use crate::framework::{GridSpec, StopeFramework};
use crate::reserves::{
    BlockAttributes, Realisations, Recourse, StopeSelectionResult, scenario_inputs,
    select_and_evaluate_with_fractions,
};
use crate::rules::StopeRules;
use crate::section_dp::{StopeCandidate, generate_stope_candidates_from_stencils};

/// A block counts as inside a stope when the diluted solid holds more than this fraction of
/// its volume, which leaves out the slivers that clipping a dipping solid can leave on a
/// block it only touches.
const INCLUSION_TOL: f64 = 1e-9;

/// A cumulative frequency reaches a quantile level within this tolerance.
const QUANTILE_TOL: f64 = 1e-9;

type Total = (&'static str, Option<&'static str>);

const LAYOUT_TOTALS: [Total; 4] = [
    ("diluted_tonnes", Some("t")),
    ("diluted_metal", None),
    ("diluted_grade", None),
    ("value", Some("currency")),
];

const PROFILE_TOTALS: [Total; 6] = [
    ("diluted_tonnes", Some("t")),
    ("diluted_metal", None),
    ("diluted_grade", None),
    ("milled_tonnes", Some("t")),
    ("milled_metal", None),
    ("value", Some("currency")),
];

fn invalid(message: String) -> MineplanningError {
    MineplanningError::InvalidInput(message)
}

/// Prefixes an input error with the realisation or layout it came from.
fn named(what: &str, k: usize, e: MineplanningError) -> MineplanningError {
    match e {
        MineplanningError::InvalidInput(msg) => invalid(format!("{what} {k}: {msg}")),
        other => other,
    }
}

fn quantile_label(q: f64) -> String {
    format!("p{}", (q * 1e8).round() / 1e6)
}

fn check_quantiles(quantiles: &[f64]) -> Result<(), MineplanningError> {
    if quantiles.iter().any(|q| !(0.0..=1.0).contains(q))
        || quantiles.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid(format!(
            "quantiles must be strictly increasing in [0, 1]; got {quantiles:?}"
        )));
    }
    if quantiles
        .windows(2)
        .any(|w| quantile_label(w[0]) == quantile_label(w[1]))
    {
        return Err(invalid(format!(
            "quantiles {quantiles:?} give two columns the same percent label"
        )));
    }
    Ok(())
}

/// `[mean, min, max, quantiles...]` of `x` over equally likely realisations. A quantile is
/// the smallest value whose cumulative frequency reaches its level.
fn spread(x: &[f64], quantiles: &[f64]) -> Vec<f64> {
    let s = x.len();
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut out = vec![x.iter().sum::<f64>() / s as f64, sorted[0], sorted[s - 1]];
    for &q in quantiles {
        let rank = ((q - QUANTILE_TOL) * s as f64).ceil().max(1.0) as usize;
        out.push(sorted[rank.min(s) - 1]);
    }
    out
}

/// Tonnes, metal, raw grade-tonnes, and value of one table row in each realisation.
struct Totals {
    tonnes: Vec<f64>,
    metal: Vec<f64>,
    grade_tonnes: Vec<f64>,
    milled_tonnes: Vec<f64>,
    milled_metal: Vec<f64>,
    value: Vec<f64>,
}

impl Totals {
    fn zero(s: usize) -> Self {
        Self {
            tonnes: vec![0.0; s],
            metal: vec![0.0; s],
            grade_tonnes: vec![0.0; s],
            milled_tonnes: vec![0.0; s],
            milled_metal: vec![0.0; s],
            value: vec![0.0; s],
        }
    }

    fn add(&mut self, other: &Self) {
        for (mine, theirs) in [
            (&mut self.tonnes, &other.tonnes),
            (&mut self.metal, &other.metal),
            (&mut self.grade_tonnes, &other.grade_tonnes),
            (&mut self.milled_tonnes, &other.milled_tonnes),
            (&mut self.milled_metal, &other.milled_metal),
            (&mut self.value, &other.value),
        ] {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
    }

    /// The columns of `PROFILE_TOTALS` when `milled`, else those of `LAYOUT_TOTALS`. The
    /// grade of a realisation without tonnes is 0.
    fn columns(self, milled: bool) -> Vec<Vec<f64>> {
        let grade = self
            .tonnes
            .iter()
            .zip(&self.grade_tonnes)
            .map(|(&t, &gt)| if t > 0.0 { gt / t } else { 0.0 })
            .collect();
        if milled {
            vec![
                self.tonnes,
                self.metal,
                grade,
                self.milled_tonnes,
                self.milled_metal,
                self.value,
            ]
        } else {
            vec![self.tonnes, self.metal, grade, self.value]
        }
    }
}

/// Rows of a summary table and of its per-realisation table: integer keys and
/// `data[row][total][realisation]`.
struct Rows {
    names: Vec<&'static str>,
    keys: Vec<Vec<i32>>,
    data: Vec<Vec<Vec<f64>>>,
}

impl Rows {
    fn new(names: &[&'static str]) -> Self {
        Self {
            names: names.to_vec(),
            keys: vec![Vec::new(); names.len()],
            data: Vec::new(),
        }
    }

    fn push(&mut self, key: &[i32], totals: Vec<Vec<f64>>) {
        for (column, &k) in self.keys.iter_mut().zip(key) {
            column.push(k);
        }
        self.data.push(totals);
    }

    /// `(summary, by_realisation)`. The summary holds the keys and, for each total, its
    /// `_mean`, `_min`, `_max` and one `_p<percent>` per quantile; the other table holds the
    /// keys, `realisation` and the totals, one row per row and realisation.
    fn tables(
        &self,
        grid: &GridSpec,
        totals: &[Total],
        s: usize,
        quantiles: &[f64],
    ) -> (Table, Table) {
        let stats: Vec<String> = ["mean", "min", "max"]
            .into_iter()
            .map(String::from)
            .chain(quantiles.iter().map(|&q| quantile_label(q)))
            .collect();
        let mut summary: Vec<Column> = Vec::new();
        let mut by_realisation: Vec<Column> = Vec::new();
        for (name, key) in self.names.iter().zip(&self.keys) {
            summary.push(Column::i32(*name, key.clone()));
            by_realisation.push(Column::i32(
                *name,
                key.iter()
                    .flat_map(|&k| std::iter::repeat_n(k, s))
                    .collect(),
            ));
        }
        by_realisation.push(Column::i32(
            "realisation",
            self.data.iter().flat_map(|_| 0..s as i32).collect(),
        ));
        for (t, (name, unit)) in totals.iter().enumerate() {
            let spreads: Vec<Vec<f64>> = if self.data.len() >= 32 {
                self.data
                    .par_iter()
                    .map(|row| spread(&row[t], quantiles))
                    .collect()
            } else {
                self.data
                    .iter()
                    .map(|row| spread(&row[t], quantiles))
                    .collect()
            };
            for (j, stat) in stats.iter().enumerate() {
                summary.push(Column::f64(
                    format!("{name}_{stat}"),
                    *unit,
                    spreads.iter().map(|v| v[j]).collect(),
                ));
            }
            by_realisation.push(Column::f64(
                *name,
                *unit,
                self.data
                    .iter()
                    .flat_map(|row| row[t].iter().copied())
                    .collect(),
            ));
        }
        let table = |columns| {
            let mut t = Table::new(columns);
            t.crs = grid.crs.clone();
            t.length_unit = grid.length_unit.clone();
            t
        };
        (table(summary), table(by_realisation))
    }
}

/// One exact stope layout per realisation and the inclusion probability of each block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealisationStopes {
    /// `results[s]`: the selection on the candidates generated on realisation `s`, with its
    /// MIP report and its reserves on the density and grade of that realisation. Stope ids
    /// number the pool of that realisation, so one id names different shapes in two results.
    pub results: Vec<StopeSelectionResult>,
    /// Fraction of the realisations in which the diluted solids of the selected stopes hold
    /// more than 1e-9 of each block's volume.
    pub inclusion_probability: Vec<f64>,
    /// Quantile levels of the summary tables.
    pub quantiles: Vec<f64>,
}

impl RealisationStopes {
    /// Totals of the framework's levels (`by_level`) or of each whole layout in every
    /// realisation; a level's value is net of its opening cost. With them, the number of
    /// stopes of each row and realisation.
    fn rows(&self, by_level: bool) -> (Rows, Vec<i32>) {
        let s = self.results.len();
        let n_levels = if by_level {
            self.results[0].framework.v_count as usize
        } else {
            1
        };
        let mut totals: Vec<Totals> = (0..n_levels).map(|_| Totals::zero(s)).collect();
        let mut counts = vec![0i32; n_levels * s];
        for (k, res) in self.results.iter().enumerate() {
            for level in &res.by_level {
                let row = if by_level { level.level as usize } else { 0 };
                let t = &mut totals[row];
                t.tonnes[k] += level.diluted_tonnes;
                t.metal[k] += level.diluted_metal;
                t.grade_tonnes[k] += level.diluted_tonnes * level.diluted_grade;
                t.value[k] += level.value - level.opening_cost;
                counts[row * s + k] += level.n_stopes as i32;
            }
        }
        let mut rows = Rows::new(if by_level { &["level"] } else { &[] });
        for (level, t) in totals.into_iter().enumerate() {
            rows.push(&[level as i32], t.columns(false));
        }
        (rows, counts)
    }

    fn tables(&self, by_level: bool) -> (Table, Table) {
        let (rows, counts) = self.rows(by_level);
        let grid = &self.results[0].framework.grid;
        let (summary, mut by_realisation) =
            rows.tables(grid, &LAYOUT_TOTALS, self.results.len(), &self.quantiles);
        let at = rows.names.len() + 1;
        by_realisation
            .columns
            .insert(at, Column::i32("n_stopes", counts));
        (summary, by_realisation)
    }

    /// `(summary, by_realisation)` of the whole layouts. `by_realisation` has one row per
    /// realisation: `realisation`, `n_stopes`, `diluted_tonnes`, `diluted_metal`,
    /// `diluted_grade` and `value`, the stope values from exact block fractions net of the
    /// level opening costs. `summary` has one row with the `_mean`, `_min`, `_max` and
    /// `_p<percent>` of each total over the realisations.
    pub fn total_tables(&self) -> (Table, Table) {
        self.tables(false)
    }

    /// As [`RealisationStopes::total_tables`] with one row per level of the framework, keyed by
    /// `level`. A level without stopes in a realisation counts 0 there, and the levels add up
    /// to the whole layout in every realisation.
    pub fn level_tables(&self) -> (Table, Table) {
        self.tables(true)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let res: Self = from_json_str(text, "RealisationStopes")?;
        check_quantiles(&res.quantiles)?;
        let Some(first) = res.results.first() else {
            return Err(invalid("RealisationStopes needs one result".into()));
        };
        let levels = 0..first.framework.v_count as i32;
        if res.results.iter().any(|r| {
            r.framework.grid != first.framework.grid
                || r.framework.v_count != first.framework.v_count
                || r.by_level.iter().any(|l| !levels.contains(&l.level))
        }) || first.framework.grid.to_block_grid()?.n_blocks() != res.inclusion_probability.len()
        {
            return Err(invalid(
                "RealisationStopes needs results on one grid and one set of levels, and one \
                 inclusion probability per block"
                    .into(),
            ));
        }
        Ok(res)
    }
}

/// Totals of fixed stope layouts in every realisation, with their spread. Each summary table
/// holds, for each of `diluted_tonnes`, `diluted_metal`, `diluted_grade`, `milled_tonnes`,
/// `milled_metal` and `value`, the `_mean`, `_min`, `_max` and one `_p<percent>` per
/// quantile over the realisations; each `by_realisation` table holds the six totals of every
/// row in every realisation.
#[derive(Clone, Debug, PartialEq)]
pub struct StopeRiskProfile {
    /// One row per layout: `layout`, `n_stopes` and the spread of its totals.
    pub summary: Table,
    /// One row per layout and realisation: `layout`, `n_stopes`, `realisation` and the totals.
    pub by_realisation: Table,
    /// One row per layout and level: `layout`, `level`, `n_stopes` and the spread.
    pub level_summary: Table,
    pub level_by_realisation: Table,
    /// One row per layout and stope: `layout`, `stope_id`, `level` and the spread.
    pub stope_summary: Table,
    pub stope_by_realisation: Table,
}

/// One stope layout per realisation of `real`: section DP candidates on the density, grade
/// and domain of the realisation ([`generate_stope_candidates`]), their pillar conflicts
/// ([`build_pillar_conflicts`]) and the exact selection with reserves on that realisation
/// ([`select_and_evaluate`]), so each layout keeps its proven bound. The candidates read
/// `real.domain` only with `real.test_domains`; the reserves by domain always do.
/// `quantiles` are strictly increasing levels in `[0, 1]` for the summary tables.
#[allow(clippy::too_many_arguments)]
pub fn solve_realisation_stopes(
    framework: &StopeFramework,
    rules: &StopeRules,
    pillars: &PillarRules,
    econ: &EconomicModel,
    real: &Realisations<'_>,
    exclusion: Option<&[f64]>,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    cure_lag_days: f64,
    quantiles: &[f64],
) -> Result<RealisationStopes, MineplanningError> {
    check_quantiles(quantiles)?;
    let grid = framework.grid.to_block_grid()?;
    let n = grid.n_blocks();
    let s = real.n_scenarios;
    real.validate_lengths(n)?;

    // Precompute the prism-to-block geometric stencil ONCE across all (i_v, i_u) sections
    // in parallel so all S realisations replay exact bit-for-bit geometry without repeating
    // prism integration.
    let nu = framework.u_count as usize;
    let nv = framework.v_count as usize;
    let stencils: Vec<SectionStencil> = (0..nv * nu)
        .into_par_iter()
        .map(|idx| {
            let i_v = (idx / nu) as u32;
            let i_u = (idx % nu) as u32;
            SectionStencil::build(framework, &grid, rules, i_u, i_v)
        })
        .collect();

    let per_real_density = real.density.len() != n;
    let per_real_domain = real.domain.is_some_and(|d| d.len() != n);

    let per_real: Vec<Result<(StopeSelectionResult, Vec<usize>), MineplanningError>> = (0..s)
        .into_par_iter()
        .map(|k| {
            let density_owned: Vec<f64>;
            let density: &[f64] = if per_real_density {
                density_owned = (0..n).map(|b| real.density[b * s + k]).collect();
                &density_owned
            } else {
                real.density
            };
            let domain_owned: Vec<i32>;
            let domain: Option<&[i32]> = match real.domain {
                None => None,
                Some(d) if per_real_domain => {
                    domain_owned = (0..n).map(|b| d[b * s + k]).collect();
                    Some(&domain_owned)
                }
                Some(d) => Some(d),
            };
            let grade: Vec<f64> = (0..n).map(|b| real.grades[b * s + k]).collect();
            let layout = || {
                let pool = generate_stope_candidates_from_stencils(
                    framework,
                    &grid,
                    rules,
                    econ,
                    density,
                    &grade,
                    domain.filter(|_| real.test_domains),
                    exclusion,
                    &stencils,
                )?;
                let graph = build_pillar_conflicts(framework, rules, &pool, pillars)?;
                let blocks = BlockAttributes {
                    density,
                    grade: &grade,
                    domain,
                };
                select_and_evaluate_with_fractions(
                    framework,
                    &grid,
                    rules,
                    &pool,
                    &graph,
                    econ,
                    &blocks,
                    level_opening_costs,
                    settings,
                    cure_lag_days,
                )
            };
            let (res, fracs) = layout().map_err(|e| named("realisation", k, e))?;
            // Reuse exact BlockFractions already computed by select_and_evaluate_with_fractions.
            let mut hit_nodes: Vec<usize> = Vec::new();
            for f in fracs.values() {
                for (&b, &diluted) in f.nodes.iter().zip(&f.diluted) {
                    if diluted > INCLUSION_TOL {
                        hit_nodes.push(b);
                    }
                }
            }
            hit_nodes.sort_unstable();
            hit_nodes.dedup();
            Ok((res, hit_nodes))
        })
        .collect();

    let mut included = vec![0u32; n];
    let mut results = Vec::with_capacity(s);
    for item in per_real {
        let (res, hit_nodes) = item?;
        for b in hit_nodes {
            included[b] += 1;
        }
        results.push(res);
    }
    Ok(RealisationStopes {
        results,
        inclusion_probability: included
            .into_iter()
            .map(|c| f64::from(c) / s as f64)
            .collect(),
        quantiles: quantiles.to_vec(),
    })
}

/// Diluted tonnes, metal and grade, milled tonnes and metal, and value of every stope and
/// level of each fixed layout, and of the whole layout, in every equally likely realisation
/// of `real`, with the mean, minimum, maximum and `quantiles` over the realisations.
///
/// Each stope is cut out of the realisation with its exact diluted block fractions and
/// routed by `recourse` as [`select_and_evaluate_cvar`] routes it; its value is net of the
/// development cost of its rules, and a level's value is net of the opening cost the layout
/// paid for it. The layouts must share one block grid and grade attribute, and none may come
/// from caller-supplied fractions, which a result does not keep.
pub fn stope_risk_profile(
    layouts: &[&StopeSelectionResult],
    econ: &EconomicModel,
    real: &Realisations<'_>,
    recourse: Recourse,
    quantiles: &[f64],
) -> Result<StopeRiskProfile, MineplanningError> {
    check_quantiles(quantiles)?;
    let Some(first) = layouts.first() else {
        return Err(invalid("pass at least one layout".into()));
    };
    let s = real.n_scenarios;
    let mut whole = Rows::new(&["layout", "n_stopes"]);
    let mut levels = Rows::new(&["layout", "level", "n_stopes"]);
    let mut stopes = Rows::new(&["layout", "stope_id", "level"]);
    for (k, layout) in layouts.iter().enumerate() {
        let layout_id = k as i32;
        if layout.rules.grade_attr != first.rules.grade_attr {
            return Err(invalid(format!(
                "layout {k} reads grade {:?}; layout 0 reads {:?}",
                layout.rules.grade_attr, first.rules.grade_attr
            )));
        }
        if layout.precomputed_fractions {
            return Err(invalid(format!(
                "layout {k} was evaluated on caller-supplied fractions, which the result does \
                 not keep; select it without fractions"
            )));
        }
        let mut cands: Vec<&StopeCandidate> = layout.selected.iter().collect();
        cands.sort_by_key(|c| c.id);
        let inputs = scenario_inputs(
            &layout.framework,
            &layout.rules,
            &cands,
            econ,
            real,
            0.0,
            recourse,
            None,
        )
        .map_err(|e| named("layout", k, e))?;
        let mut by_level: BTreeMap<i32, (i32, Totals)> = layout
            .by_level
            .iter()
            .map(|l| {
                let mut t = Totals::zero(s);
                t.value.fill(0.0 - l.opening_cost);
                (l.level, (0, t))
            })
            .collect();
        // Route already-accumulated per-stope scenario tonnes & metal in parallel without
        // recomputing block fractions or block sums.
        let cutoff = layout.rules.cutoff_grade;
        let econ_params = &inputs.econ_params;
        let gs = econ_params.grade_scale;
        let stope_totals: Vec<Totals> = (0..inputs.ids.len())
            .into_par_iter()
            .map(|i| {
                let base = i * s;
                let t_slice = &inputs.tonnes[base..base + s];
                let m_slice = &inputs.metal[base..base + s];
                let mut milled_tonnes = vec![0.0; s];
                let mut milled_metal = vec![0.0; s];
                for j in 0..s {
                    let (milled, _) = recourse.route(t_slice[j], m_slice[j], cutoff, econ_params);
                    if milled {
                        milled_tonnes[j] = t_slice[j];
                        milled_metal[j] = m_slice[j] * gs;
                    }
                }
                Totals {
                    tonnes: t_slice.to_vec(),
                    metal: m_slice.iter().map(|&m| m * gs).collect(),
                    grade_tonnes: m_slice.to_vec(),
                    milled_tonnes,
                    milled_metal,
                    value: inputs.values[base..base + s].to_vec(),
                }
            })
            .collect();
        for (i, (id, stope)) in inputs.ids.iter().zip(stope_totals).enumerate() {
            let level = inputs.levels[i];
            let (count, total) = by_level
                .entry(level)
                .or_insert_with(|| (0, Totals::zero(s)));
            *count += 1;
            total.add(&stope);
            stopes.push(&[layout_id, *id as i32, level], stope.columns(true));
        }
        let mut all = Totals::zero(s);
        for (level, (count, total)) in by_level {
            all.add(&total);
            levels.push(&[layout_id, level, count], total.columns(true));
        }
        whole.push(&[layout_id, inputs.ids.len() as i32], all.columns(true));
    }
    let grid = &first.framework.grid;
    let pair = |rows: &Rows| rows.tables(grid, &PROFILE_TOTALS, s, quantiles);
    let (summary, by_realisation) = pair(&whole);
    let (level_summary, level_by_realisation) = pair(&levels);
    let (stope_summary, stope_by_realisation) = pair(&stopes);
    Ok(StopeRiskProfile {
        summary,
        by_realisation,
        level_summary,
        level_by_realisation,
        stope_summary,
        stope_by_realisation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conflict::PillarMode;
    use crate::framework::GridSpec;
    use crate::reserves::{
        CvarOptions, exact_block_fractions, select_and_evaluate, select_and_evaluate_cvar,
    };
    use crate::rules::ObjectiveMode;
    use crate::section_dp::generate_stope_candidates;
    use mineplanning_core::{ColumnValues, Destination, DestinationKind};

    const S: usize = 10;
    const NX: usize = 22;
    const NY: usize = 20;
    const NZ: usize = 32;
    const N: usize = NX * NY * NZ;
    const DIP: f64 = 70.0;

    /// Three 20 m levels of ten 4 m sections on a plane dipping 70 degrees, in 2 m blocks
    /// with one block of margin below and above for the roof and floor skins.
    fn framework() -> StopeFramework {
        let spec = GridSpec {
            origin: [0.0, 0.0, -2.0],
            size: [2.0; 3],
            count: [NX as u32, NY as u32, NZ as u32],
            rotation: [0.0; 3],
            index: None,
            crs: None,
            length_unit: Some("m".into()),
        };
        StopeFramework::planar(spec, [24.0, 0.0, 0.0], 0.0, DIP, 4.0, 20.0, 1.0, 10, 3, 16).unwrap()
    }

    fn rules(cutoff: f64) -> StopeRules {
        StopeRules::new(
            (8.0, 16.0),
            (2.0, 8.0),
            (0.5, 0.5, 0.25, 0.25),
            cutoff,
            "au".into(),
            1,
            ObjectiveMode::TotalSubjectToCutoff,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_stope_development_cost(5_000.0)
        .unwrap()
    }

    /// The mill breaks even at `(30 + processing) / 60` g/t and beats the waste route above
    /// `processing / 60` g/t.
    fn econ_at(processing: f64) -> EconomicModel {
        let dest = |name: &str, kind, grade: Option<&str>, price, processing| {
            Destination::new(
                name.into(),
                kind,
                grade.map(str::to_string),
                price,
                0.0,
                1.0,
                1.0,
                30.0,
                processing,
                0.0,
                None,
            )
            .unwrap()
        };
        EconomicModel::new(vec![
            dest("waste", DestinationKind::Waste, None, 0.0, 0.0),
            dest(
                "mill",
                DestinationKind::Process,
                Some("au"),
                60.0,
                processing,
            ),
        ])
        .unwrap()
    }

    fn econ() -> EconomicModel {
        econ_at(30.0)
    }

    fn pillars() -> PillarRules {
        PillarRules::new(PillarMode::Pillar, 4.0, 3.0, 0.0).unwrap()
    }

    fn costs() -> BTreeMap<i32, f64> {
        (0..3).map(|level| (level, 20_000.0)).collect()
    }

    /// Block-major (N, S) densities and gold grades of a 4 m vein whose position across the
    /// framework changes by level and realisation and whose grade changes by level, section
    /// and realisation.
    fn vein() -> (Vec<f64>, Vec<f64>) {
        let mut state = 0x2026_1217_u64;
        let mut unif = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let shift: Vec<f64> = (0..3 * S).map(|_| 4.0 * unif() - 2.0).collect();
        let factor: Vec<f64> = (0..3 * 10 * S).map(|_| 0.2 + 1.6 * unif()).collect();
        let cot = DIP.to_radians().cos() / DIP.to_radians().sin();
        let (mut density, mut au) = (vec![0.0; N * S], vec![0.1; N * S]);
        for b in 0..N {
            let (ix, iy, iz) = (b % NX, (b / NX) % NY, b / (NX * NY));
            let (u, v) = (2.0 * iy as f64 + 1.0, 2.0 * iz as f64 - 1.0);
            let w = 2.0 * ix as f64 + 1.0 - 24.0 + v * cot;
            for k in 0..S {
                density[b * S + k] = 2.6 + 0.4 * unif();
                if !(0.0..60.0).contains(&v) {
                    continue;
                }
                let (level, section) = ((v / 20.0) as usize, (u / 4.0) as usize);
                if (w - 8.0 - shift[level * S + k]).abs() <= 2.0 {
                    au[b * S + k] = [3.0, 2.5, 3.5][level] * factor[(level * 10 + section) * S + k];
                }
            }
        }
        (density, au)
    }

    fn realisations<'a>(density: &'a [f64], au: &'a [f64]) -> Realisations<'a> {
        Realisations {
            density,
            grades: au,
            n_scenarios: S,
            domain: None,
            test_domains: false,
        }
    }

    fn f64s<'a>(t: &'a Table, name: &str) -> &'a [f64] {
        match &t.columns.iter().find(|c| c.name == name).unwrap().values {
            ColumnValues::F64(v) => v,
            _ => panic!("{name} is not f64"),
        }
    }

    fn i32s<'a>(t: &'a Table, name: &str) -> &'a [i32] {
        match &t.columns.iter().find(|c| c.name == name).unwrap().values {
            ColumnValues::I32(v) => v,
            _ => panic!("{name} is not i32"),
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    /// The result without its wall-clock solve times.
    fn untimed(mut r: StopeSelectionResult) -> StopeSelectionResult {
        r.selection.report.solve_time_s = 0.0;
        for c in &mut r.selection.components {
            c.report.solve_time_s = 0.0;
        }
        r
    }

    fn solve(density: &[f64], au: &[f64]) -> RealisationStopes {
        solve_realisation_stopes(
            &framework(),
            &rules(1.0),
            &pillars(),
            &econ(),
            &realisations(density, au),
            None,
            &costs(),
            &MipSettings::default(),
            0.0,
            &[0.1, 0.5, 0.9],
        )
        .unwrap()
    }

    #[test]
    fn each_realisation_is_its_own_exact_layout_and_inclusion_is_the_frequency() {
        let (fw, r, econ) = (framework(), rules(1.0), econ());
        let (density, au) = vein();
        let rs = solve(&density, &au);
        assert_eq!(rs.results.len(), S);
        let mut expect = vec![0u32; N];
        for (k, res) in rs.results.iter().enumerate() {
            let rho: Vec<f64> = (0..N).map(|b| density[b * S + k]).collect();
            let mut grades = BTreeMap::new();
            grades.insert("au".to_string(), (0..N).map(|b| au[b * S + k]).collect());
            let pool =
                generate_stope_candidates(&fw, &r, &econ, &rho, &grades, None, None).unwrap();
            let graph = build_pillar_conflicts(&fw, &r, &pool, &pillars()).unwrap();
            let blocks = BlockAttributes {
                density: &rho,
                grade: &grades["au"],
                domain: None,
            };
            let alone = select_and_evaluate(
                &fw,
                &r,
                &pool,
                &graph,
                &econ,
                &blocks,
                &costs(),
                &MipSettings::default(),
                None,
                0.0,
            )
            .unwrap();
            assert!(!alone.selection.selected_ids.is_empty(), "realisation {k}");
            assert_eq!(res.selection.selected_ids, alone.selection.selected_ids);
            assert_eq!(
                res.selection.report.incumbent,
                alone.selection.report.incumbent
            );
            assert_eq!(res.selection.report.bound, alone.selection.report.bound);
            assert_eq!(untimed(res.clone()), untimed(alone), "realisation {k}");
            let mut inside = vec![false; N];
            for c in &res.selected {
                let f = exact_block_fractions(&fw, &r, c).unwrap();
                for (&b, &d) in f.nodes.iter().zip(&f.diluted) {
                    inside[b] |= d > 1e-9;
                }
            }
            for (e, hit) in expect.iter_mut().zip(inside) {
                *e += u32::from(hit);
            }
        }
        for (p, &count) in rs.inclusion_probability.iter().zip(&expect) {
            assert!((0.0..=1.0).contains(p));
            assert_eq!(*p, f64::from(count) / S as f64);
        }
        assert!(expect.iter().any(|&c| c > 0 && (c as usize) < S));
        assert!(
            rs.results
                .iter()
                .any(|r| r.selected != rs.results[0].selected),
            "every realisation gave the same layout"
        );

        // Tables: the levels add up to the layout, which adds up to its stopes, in every
        // realisation; the summary is the spread of the per-realisation rows.
        let (summary, per) = rs.total_tables();
        let (level_summary, level_per) = rs.level_tables();
        assert_eq!(i32s(&per, "realisation"), (0..S as i32).collect::<Vec<_>>());
        assert_eq!(i32s(&level_summary, "level"), [0, 1, 2]);
        assert_eq!(level_per.rows(), 3 * S);
        for (k, res) in rs.results.iter().enumerate() {
            let sum = |f: fn(&crate::reserves::StopeReserve) -> f64| -> f64 {
                res.by_stope.iter().map(f).sum()
            };
            let paid: f64 = res.by_level.iter().map(|l| l.opening_cost).sum();
            assert_eq!(i32s(&per, "n_stopes")[k], res.by_stope.len() as i32);
            for (name, want) in [
                ("diluted_tonnes", sum(|s| s.diluted_tonnes)),
                ("diluted_metal", sum(|s| s.diluted_metal)),
                ("value", sum(|s| s.value) - paid),
            ] {
                let total = f64s(&per, name)[k];
                assert!(close(total, want), "{name} {k}: {total} vs {want}");
                let levels: f64 = (0..3).map(|l| f64s(&level_per, name)[l * S + k]).sum();
                assert!(close(levels, total), "{name} {k}");
            }
            let grade = f64s(&per, "diluted_grade")[k];
            assert!(close(
                grade,
                sum(|s| s.diluted_metal) / sum(|s| s.diluted_tonnes)
            ));
            let stopes: i32 = (0..3)
                .map(|l| i32s(&level_per, "n_stopes")[l * S + k])
                .sum();
            assert_eq!(stopes, res.by_stope.len() as i32);
            // Each layout keeps the proven bound of its own MIP.
            let report = &res.selection.report;
            assert!(report.bound >= report.incumbent.unwrap() && report.gap_rel <= 1e-4);
        }
        for (table, by, rows) in [(&summary, &per, 1), (&level_summary, &level_per, 3)] {
            for (name, _) in LAYOUT_TOTALS {
                for row in 0..rows {
                    let xs = &f64s(by, name)[row * S..(row + 1) * S];
                    let mut sorted = xs.to_vec();
                    sorted.sort_by(f64::total_cmp);
                    let stat = |s: &str| f64s(table, &format!("{name}_{s}"))[row];
                    assert!(close(stat("mean"), xs.iter().sum::<f64>() / S as f64));
                    assert_eq!((stat("min"), stat("max")), (sorted[0], sorted[S - 1]));
                    // Inverted CDF: the smallest value reached by the level's share of S.
                    assert_eq!(stat("p10"), sorted[0]);
                    assert_eq!(stat("p50"), sorted[4]);
                    assert_eq!(stat("p90"), sorted[8]);
                }
            }
        }

        let back = RealisationStopes::from_json(&rs.to_json().unwrap()).unwrap();
        assert_eq!(back, rs);
    }

    #[test]
    fn fixed_layout_totals_balance_against_the_mean_model_and_follow_the_recourse() {
        let fw = framework();
        let (density, au) = vein();
        let real = realisations(&density, &au);
        // Mean density, and the tonnage-weighted mean grade that keeps the mean metal.
        let mean_rho: Vec<f64> = (0..N)
            .map(|b| density[b * S..(b + 1) * S].iter().sum::<f64>() / S as f64)
            .collect();
        let mean_au: Vec<f64> = (0..N)
            .map(|b| {
                let metal: f64 = (0..S).map(|k| density[b * S + k] * au[b * S + k]).sum();
                metal / (mean_rho[b] * S as f64)
            })
            .collect();
        let mut grades = BTreeMap::new();
        grades.insert("au".to_string(), mean_au.clone());
        let cell = fw.grid.to_block_grid().unwrap().cell_volume();
        let qs = [0.1, 0.5, 0.9];

        for (recourse, cutoff, processing) in [
            (Recourse::AlwaysMill, 1.0, 30.0),
            (Recourse::CutoffWaste, 1.8, 30.0),
            (Recourse::BestDestination, 1.9, 80.0),
        ] {
            let (r, econ) = (rules(cutoff), econ_at(processing));
            let pool =
                generate_stope_candidates(&fw, &r, &econ, &mean_rho, &grades, None, None).unwrap();
            let graph = build_pillar_conflicts(&fw, &r, &pool, &pillars()).unwrap();
            let options = CvarOptions {
                alpha: 0.2,
                recourse,
                ..CvarOptions::default()
            };
            let layout = select_and_evaluate_cvar(
                &fw,
                &r,
                &pool,
                &graph,
                &econ,
                &real,
                &costs(),
                &options,
                &MipSettings::default(),
                None,
                0.0,
            )
            .unwrap();
            assert!(layout.by_stope.len() >= 2, "{recourse:?}");
            let prof = stope_risk_profile(&[&layout], &econ, &real, recourse, &qs).unwrap();

            // Level means against the exact diluted fractions on the mean model.
            let levels = i32s(&prof.level_summary, "level");
            assert_eq!(
                levels,
                layout.by_level.iter().map(|l| l.level).collect::<Vec<_>>()
            );
            for (row, &level) in levels.iter().enumerate() {
                let (mut tonnes, mut metal) = (0.0, 0.0);
                for c in layout.selected.iter().filter(|c| c.level == level) {
                    let f = exact_block_fractions(&fw, &r, c).unwrap();
                    for (&b, &d) in f.nodes.iter().zip(&f.diluted) {
                        tonnes += d * cell * mean_rho[b];
                        metal += d * cell * mean_rho[b] * mean_au[b];
                    }
                }
                let mean = |name: &str| f64s(&prof.level_summary, name)[row];
                assert!(close(mean("diluted_tonnes_mean"), tonnes), "{level}");
                assert!(close(mean("diluted_metal_mean"), metal), "{level}");
                assert!(close(tonnes, layout.by_level[row].diluted_tonnes));
                assert!(close(metal, layout.by_level[row].diluted_metal));
                assert_eq!(
                    i32s(&prof.level_summary, "n_stopes")[row],
                    layout.by_level[row].n_stopes as i32
                );
            }

            // Stopes add up to their level and levels to the layout in every realisation.
            let stope_level = i32s(&prof.stope_summary, "level");
            assert_eq!(
                i32s(&prof.stope_summary, "stope_id"),
                layout
                    .selection
                    .selected_ids
                    .iter()
                    .map(|&id| id as i32)
                    .collect::<Vec<_>>()
            );
            for (name, _) in PROFILE_TOTALS {
                if name == "diluted_grade" {
                    continue;
                }
                let whole = f64s(&prof.by_realisation, name);
                let by_level = f64s(&prof.level_by_realisation, name);
                let by_stope = f64s(&prof.stope_by_realisation, name);
                for k in 0..S {
                    let sum: f64 = (0..levels.len()).map(|row| by_level[row * S + k]).sum();
                    assert!(close(sum, whole[k]), "{name} {k}");
                    for (row, &level) in levels.iter().enumerate() {
                        let mut stopes: f64 = (0..stope_level.len())
                            .filter(|&i| stope_level[i] == level)
                            .map(|i| by_stope[i * S + k])
                            .sum();
                        if name == "value" {
                            stopes -= layout.by_level[row].opening_cost;
                        }
                        assert!(close(stopes, by_level[row * S + k]), "{name} {level} {k}");
                    }
                }
            }

            // The realisations route each stope as the selection that chose the layout did.
            let col = |name: &str| f64s(&prof.by_realisation, name);
            for k in 0..S {
                assert!(close(col("value")[k], layout.scenario_values[k]), "{k}");
                assert!(close(
                    col("milled_tonnes")[k],
                    layout.scenario_milled_tonnes[k]
                ));
                assert!(close(
                    col("milled_metal")[k],
                    layout.scenario_milled_metal[k]
                ));
                assert!(close(
                    col("diluted_tonnes")[k] - col("milled_tonnes")[k],
                    layout.scenario_waste_tonnes[k]
                ));
            }
            let wasted = layout.scenario_waste_tonnes.iter().any(|&t| t > 0.0);
            assert_eq!(wasted, recourse != Recourse::AlwaysMill, "{recourse:?}");
            assert!(close(
                f64s(&prof.summary, "value_mean")[0],
                layout.expected_value
            ));
            let mut sorted = col("value").to_vec();
            sorted.sort_by(f64::total_cmp);
            assert_eq!(f64s(&prof.summary, "value_p50")[0], sorted[4]);
            assert_eq!(f64s(&prof.summary, "value_min")[0], sorted[0]);
        }
    }

    #[test]
    fn layouts_of_single_realisations_cross_evaluate_over_the_ensemble() {
        let econ = econ();
        let (density, au) = vein();
        let real = realisations(&density, &au);
        let rs = solve(&density, &au);
        let layouts: Vec<&StopeSelectionResult> = rs.results.iter().collect();
        let prof =
            stope_risk_profile(&layouts, &econ, &real, Recourse::AlwaysMill, &[0.5]).unwrap();
        assert_eq!(prof.summary.rows(), S);
        assert_eq!(prof.by_realisation.rows(), S * S);
        let (_, own) = rs.total_tables();
        for k in 0..S {
            // Layout k on realisation k is the layout the driver evaluated there.
            for name in ["diluted_tonnes", "diluted_metal", "diluted_grade", "value"] {
                let cross = f64s(&prof.by_realisation, name)[k * S + k];
                assert!(close(cross, f64s(&own, name)[k]), "{name} {k}");
            }
            assert_eq!(i32s(&prof.by_realisation, "layout")[k * S], k as i32);
            assert_eq!(
                i32s(&prof.summary, "n_stopes")[k],
                rs.results[k].by_stope.len() as i32
            );
        }
        // One layout alone gives the rows it has among several.
        let alone =
            stope_risk_profile(&layouts[3..4], &econ, &real, Recourse::AlwaysMill, &[0.5]).unwrap();
        assert_eq!(
            f64s(&alone.by_realisation, "value"),
            &f64s(&prof.by_realisation, "value")[3 * S..4 * S]
        );
        assert_eq!(
            f64s(&alone.level_summary, "diluted_tonnes_p50"),
            i32s(&prof.level_summary, "layout")
                .iter()
                .zip(f64s(&prof.level_summary, "diluted_tonnes_p50"))
                .filter(|(l, _)| **l == 3)
                .map(|(_, &v)| v)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn bad_inputs_are_rejected() {
        let (fw, r, econ) = (framework(), rules(1.0), econ());
        let (density, au) = vein();
        let real = realisations(&density, &au);
        let run = |real: &Realisations<'_>, qs: &[f64]| {
            solve_realisation_stopes(
                &fw,
                &r,
                &pillars(),
                &econ,
                real,
                None,
                &BTreeMap::new(),
                &MipSettings::default(),
                0.0,
                qs,
            )
        };
        for qs in [&[0.5, 0.5][..], &[0.9, 0.1], &[1.2], &[0.5, 0.5 + 1e-12]] {
            assert!(run(&real, qs).is_err());
        }
        let short = Realisations {
            grades: &au[..N],
            ..real
        };
        assert!(run(&short, &[]).is_err());
        let one_density = Realisations {
            density: &density[..N + 1],
            ..real
        };
        assert!(run(&one_density, &[]).is_err());
        let mut negative = au.clone();
        let rock = (0..N).find(|b| au[b * S + 3] > 0.1).unwrap();
        negative[rock * S + 3] = -1.0;
        let bad = Realisations {
            grades: &negative,
            ..real
        };
        let err = run(&bad, &[]).unwrap_err();
        assert!(err.to_string().contains("realisation 3"), "{err}");

        let rs = run(&real, &[]).unwrap();
        let layout = &rs.results[0];
        let profile = |layouts: &[&StopeSelectionResult], real: &Realisations<'_>, recourse| {
            stope_risk_profile(layouts, &econ, real, recourse, &[0.5])
        };
        assert!(profile(&[], &real, Recourse::AlwaysMill).is_err());
        assert!(profile(&[layout], &short, Recourse::AlwaysMill).is_err());
        let err = profile(&[layout, layout], &bad, Recourse::AlwaysMill).unwrap_err();
        assert!(err.to_string().contains("layout 0"), "{err}");
        let supplied = StopeSelectionResult {
            precomputed_fractions: true,
            ..layout.clone()
        };
        let err = profile(&[layout, &supplied], &real, Recourse::AlwaysMill).unwrap_err();
        assert!(err.to_string().contains("layout 1"), "{err}");
        let mut other = layout.clone();
        other.rules.grade_attr = "cu".into();
        assert!(profile(&[layout, &other], &real, Recourse::AlwaysMill).is_err());
        // A waste route needs the cost objective, as in the CVaR selection.
        let mut net = layout.clone();
        net.rules.objective = ObjectiveMode::NetAboveCutoff;
        assert!(profile(&[&net], &real, Recourse::CutoffWaste).is_err());
        assert!(profile(&[&net], &real, Recourse::AlwaysMill).is_ok());

        assert!(RealisationStopes::from_json("{}").is_err());
        let mut broken = rs.clone();
        broken.inclusion_probability.pop();
        assert!(RealisationStopes::from_json(&broken.to_json().unwrap()).is_err());
    }
}
