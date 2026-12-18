use std::collections::BTreeMap;

use mineplanning_core::{
    Column, ColumnValues, DestinationKind, EconomicModel, MineplanningError, Table,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dilution::{PairEval, SectionEvaluator, true_thickness};
use crate::framework::StopeFramework;
use crate::rules::{ObjectiveMode, RejectReason, StopeRules};

/// One candidate stope evaluated on a level and strike window `[u_start_idx, u_end_idx)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeCandidate {
    pub id: u32,
    pub level: i32,
    pub u_start_idx: u32,
    pub u_end_idx: u32,
    pub walls: Vec<(f64, f64)>,
    pub true_widths: Vec<f64>,
    pub designed_tonnes: f64,
    pub skin_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub skin_metal: f64,
    pub diluted_metal: f64,
    pub diluted_grade: f64,
    pub value: f64,
    pub lattice_bound_loss: f64,
    pub reject_reasons: Vec<RejectReason>,
}

impl StopeCandidate {
    pub fn is_viable(&self) -> bool {
        self.reject_reasons.is_empty()
    }
}

/// Complete pool of evaluated stope candidates (both viable and rejected).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeCandidatePool {
    pub candidates: Vec<StopeCandidate>,
}

impl StopeCandidatePool {
    pub fn viable_candidates(&self) -> Vec<&StopeCandidate> {
        self.candidates.iter().filter(|c| c.is_viable()).collect()
    }

    pub fn to_table(&self, include_rejected: bool) -> Table {
        let rows: Vec<&StopeCandidate> = if include_rejected {
            self.candidates.iter().collect()
        } else {
            self.viable_candidates()
        };
        let n = rows.len();
        let mut id = Vec::with_capacity(n);
        let mut level = Vec::with_capacity(n);
        let mut u_start_idx = Vec::with_capacity(n);
        let mut u_end_idx = Vec::with_capacity(n);
        let mut designed_tonnes = Vec::with_capacity(n);
        let mut skin_tonnes = Vec::with_capacity(n);
        let mut diluted_tonnes = Vec::with_capacity(n);
        let mut designed_metal = Vec::with_capacity(n);
        let mut skin_metal = Vec::with_capacity(n);
        let mut diluted_metal = Vec::with_capacity(n);
        let mut diluted_grade = Vec::with_capacity(n);
        let mut value = Vec::with_capacity(n);
        let mut lattice_bound_loss = Vec::with_capacity(n);
        let mut is_viable = Vec::with_capacity(n);

        for c in rows {
            id.push(c.id as i32);
            level.push(c.level);
            u_start_idx.push(c.u_start_idx as i32);
            u_end_idx.push(c.u_end_idx as i32);
            designed_tonnes.push(c.designed_tonnes);
            skin_tonnes.push(c.skin_tonnes);
            diluted_tonnes.push(c.diluted_tonnes);
            designed_metal.push(c.designed_metal);
            skin_metal.push(c.skin_metal);
            diluted_metal.push(c.diluted_metal);
            diluted_grade.push(c.diluted_grade);
            value.push(c.value);
            lattice_bound_loss.push(c.lattice_bound_loss);
            is_viable.push(c.is_viable());
        }

        let f64_col = |name: &str, values: Vec<f64>, unit: Option<&str>| Column {
            name: name.to_string(),
            unit: unit.map(str::to_string),
            values: ColumnValues::F64(values),
        };
        let i32_col = |name: &str, values: Vec<i32>| Column {
            name: name.to_string(),
            unit: None,
            values: ColumnValues::I32(values),
        };

        Table {
            columns: vec![
                i32_col("id", id),
                i32_col("level", level),
                i32_col("u_start_idx", u_start_idx),
                i32_col("u_end_idx", u_end_idx),
                f64_col("designed_tonnes", designed_tonnes, Some("t")),
                f64_col("skin_tonnes", skin_tonnes, Some("t")),
                f64_col("diluted_tonnes", diluted_tonnes, Some("t")),
                f64_col("designed_metal", designed_metal, Some("t")),
                f64_col("skin_metal", skin_metal, Some("t")),
                f64_col("diluted_metal", diluted_metal, Some("t")),
                f64_col("diluted_grade", diluted_grade, None),
                f64_col("value", value, Some("currency")),
                f64_col("lattice_bound_loss", lattice_bound_loss, Some("currency")),
                Column {
                    name: "is_viable".into(),
                    unit: None,
                    values: ColumnValues::Bool(is_viable),
                },
            ],
            crs: None,
            length_unit: None,
        }
    }

    /// Count of rejected candidates per rejection reason code, ordered deterministically.
    pub fn rejection_counts(&self) -> Vec<(&'static str, i64)> {
        const ORDER: &[&str] = &[
            "below_cutoff",
            "non_positive_value",
            "probability_target_failed",
            "incompatible_domains",
            "filter_failed",
            "true_width_below_min",
            "true_width_above_max",
            "dip_out_of_range",
            "dip_change_exceeded",
            "strike_change_exceeded",
            "waste_fraction_exceeded",
            "exclusion_fraction_exceeded",
            "pillar_width_violated",
            "lost_in_selection",
            "evaluation_failed",
        ];
        let mut counts = BTreeMap::<&'static str, i64>::new();
        for c in &self.candidates {
            for r in &c.reject_reasons {
                *counts.entry(r.code()).or_insert(0) += 1;
            }
        }
        let mut out = Vec::new();
        for &code in ORDER {
            if let Some(&cnt) = counts.get(code)
                && cnt > 0
            {
                out.push((code, cnt));
            }
        }
        out
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a StopeCandidatePool JSON: {e}"))
        })
    }
}

/// Deduplicated union of candidate pools generated on one framework and rules from
/// different value fields, such as the E-type and declared quantile fields of a set of
/// realisations. Two candidates are the same shape when level, strike window, and walls
/// match. The first viable copy of a shape is kept (the first copy when none is viable), at
/// the position of its first appearance, and ids are renumbered `0..M` in that order.
pub fn union_stope_pools(pools: &[&StopeCandidatePool]) -> StopeCandidatePool {
    type Key = (i32, u32, u32, Vec<(u64, u64)>);
    let mut slot: BTreeMap<Key, usize> = BTreeMap::new();
    let mut out: Vec<StopeCandidate> = Vec::new();
    for pool in pools {
        for c in &pool.candidates {
            let walls = c.walls.iter().map(|w| (w.0.to_bits(), w.1.to_bits()));
            let key = (c.level, c.u_start_idx, c.u_end_idx, walls.collect());
            match slot.get(&key) {
                Some(&k) => {
                    if !out[k].is_viable() && c.is_viable() {
                        out[k] = c.clone();
                    }
                }
                None => {
                    slot.insert(key, out.len());
                    out.push(c.clone());
                }
            }
        }
    }
    for (k, c) in out.iter_mut().enumerate() {
        c.id = k as u32;
    }
    StopeCandidatePool { candidates: out }
}

#[derive(Clone, Copy)]
pub(crate) struct EconParams {
    pub(crate) p_net: f64,
    /// Mining plus processing cost per tonne of a milled stope.
    pub(crate) c_stope: f64,
    /// Mining cost per tonne of a blasted stope sent to waste: that of the waste destination,
    /// or of the mill when the model has no waste destination.
    pub(crate) c_waste: f64,
}

pub(crate) fn extract_econ_params(
    econ: &EconomicModel,
    grade_attr: &str,
) -> Result<EconParams, MineplanningError> {
    let dest = econ
        .destinations()
        .iter()
        .find(|d| d.kind == DestinationKind::Process && d.grade_attr.as_deref() == Some(grade_attr))
        .ok_or_else(|| {
            MineplanningError::InvalidInput(format!(
                "no process destination on the economic model uses grade_attr {grade_attr:?}"
            ))
        })?;
    if dest.has_value_attrs() {
        return Err(MineplanningError::InvalidInput(format!(
            "stope candidates take constant prices and costs; destination {} reads revenue or cost \
             from block attributes",
            dest.name
        )));
    }
    let lambda = econ.revenue_factor();
    let p_net = lambda * dest.grade_scale * dest.recovery * (dest.price - dest.selling_cost);
    if !(p_net.is_finite() && p_net > 0.0) {
        return Err(MineplanningError::InvalidInput(format!(
            "destination {} does not define a positive net metal price",
            dest.name
        )));
    }
    let c_stope = dest.mining_cost_per_t + dest.processing_cost_per_t;
    let c_waste = econ
        .destinations()
        .iter()
        .find(|d| d.kind == DestinationKind::Waste)
        .map_or(dest.mining_cost_per_t, |w| w.mining_cost_per_t);
    Ok(EconParams {
        p_net,
        c_stope,
        c_waste,
    })
}

/// Generate stope candidates across all levels and admissible strike windows via section DP.
/// `exclusion` gives the excluded fraction of each block in `[0, 1]`, read against
/// `rules.max_exclusion_fraction`.
pub fn generate_stope_candidates(
    framework: &StopeFramework,
    rules: &StopeRules,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    domain: Option<&[i32]>,
    exclusion: Option<&[f64]>,
) -> Result<StopeCandidatePool, MineplanningError> {
    let grid = framework.grid.to_block_grid()?;
    let n = grid.n_blocks();
    if density.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "density length {} does not match the block count {n}",
            density.len()
        )));
    }
    let grade = grades.get(&rules.grade_attr).ok_or_else(|| {
        MineplanningError::InvalidInput(format!(
            "grade attribute {:?} is not in grades",
            rules.grade_attr
        ))
    })?;
    if grade.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "grade {:?} length {} does not match the block count {n}",
            rules.grade_attr,
            grade.len()
        )));
    }
    if let Some(dom) = domain
        && dom.len() != n
    {
        return Err(MineplanningError::InvalidInput(format!(
            "domain length {} does not match the block count {n}",
            dom.len()
        )));
    }
    if rules.allowed_domains.is_some() && domain.is_none() {
        return Err(MineplanningError::InvalidInput(
            "allowed_domains requires a domain column or array".into(),
        ));
    }
    match (exclusion, rules.max_exclusion_fraction) {
        (Some(x), Some(_)) => {
            if x.len() != n {
                return Err(MineplanningError::InvalidInput(format!(
                    "exclusion length {} does not match the block count {n}",
                    x.len()
                )));
            }
            if let Some(i) = x.iter().position(|v| !(0.0..=1.0).contains(v)) {
                return Err(MineplanningError::InvalidInput(format!(
                    "exclusion[{i}] must be in [0, 1]; got {}",
                    x[i]
                )));
            }
        }
        (None, Some(_)) => {
            return Err(MineplanningError::InvalidInput(
                "max_exclusion_fraction requires an exclusion column or array".into(),
            ));
        }
        (Some(_), None) => {
            return Err(MineplanningError::InvalidInput(
                "an exclusion array needs rules.max_exclusion_fraction".into(),
            ));
        }
        (None, None) => {}
    }

    for i in 0..n {
        let rho = density[i];
        if !rho.is_finite() && !rho.is_nan() {
            return Err(MineplanningError::InvalidInput(format!(
                "density[{i}] is not finite"
            )));
        }
        if rho < 0.0 {
            return Err(MineplanningError::InvalidInput(format!(
                "density[{i}] is negative"
            )));
        }
        if rho == 0.0 || rho.is_nan() {
            continue;
        }
        let g = grade[i];
        if !g.is_finite() || g < 0.0 {
            return Err(MineplanningError::InvalidInput(format!(
                "grade {} at block {i} must be finite and >= 0 on a rock block",
                rules.grade_attr
            )));
        }
    }

    let econ_params = extract_econ_params(econ, &rules.grade_attr)?;

    let du = framework.section_spacing_m;
    let (l_min, l_max) = rules.length_m;
    let mut valid_n_u = Vec::new();
    for n_u in 1..=framework.u_count {
        let length = f64::from(n_u) * du;
        if length >= l_min - 1e-9 && length <= l_max + 1e-9 {
            valid_n_u.push(n_u);
        }
    }
    if valid_n_u.is_empty() {
        return Err(MineplanningError::InvalidInput(format!(
            "no integer section count n_u in 1..={} with section_spacing_m={du} satisfies length_m={:?}",
            framework.u_count, rules.length_m
        )));
    }

    // Precompute section evaluators across (i_v, i_u).
    let nu = framework.u_count as usize;
    let nv = framework.v_count as usize;
    let mut evaluators = Vec::with_capacity(nv * nu);
    for i_v in 0..framework.v_count {
        for i_u in 0..framework.u_count {
            evaluators.push(SectionEvaluator::build(
                framework, &grid, rules, density, grade, domain, exclusion, i_u, i_v,
            ));
        }
    }

    // Enumerate all (i_v, u_0, n_u) windows in deterministic index order.
    let mut windows = Vec::new();
    for i_v in 0..framework.v_count {
        for u_0 in 0..framework.u_count {
            for &n_u in &valid_n_u {
                if u_0 + n_u <= framework.u_count {
                    let id = windows.len() as u32;
                    windows.push((id, i_v, u_0, n_u));
                }
            }
        }
    }

    let candidates: Vec<StopeCandidate> = windows
        .par_iter()
        .map(|&(id, i_v, u_0, n_u)| {
            let level_evals = &evaluators[(i_v as usize) * nu..(i_v as usize + 1) * nu];
            solve_window(
                id,
                i_v,
                u_0,
                n_u,
                framework,
                rules,
                econ_params,
                level_evals,
            )
        })
        .collect();

    Ok(StopeCandidatePool { candidates })
}

#[derive(Clone, Copy)]
struct ValidPair {
    i_f: u32,
    i_h: u32,
    f_m: f64,
    h_m: f64,
}

#[derive(Clone)]
struct SectionPairTable {
    pairs: Vec<ValidPair>,
    evals: Vec<PairEval>,
    dollar_weights: Vec<f64>,
    excess_weights: Vec<f64>,
    below_min_all: bool,
    above_max_all: bool,
    outside_all: bool,
    dip_invalid: bool,
    section_bound_loss: f64,
}

fn build_section_pair_table(
    framework: &StopeFramework,
    rules: &StopeRules,
    econ: EconParams,
    eval: &SectionEvaluator,
    i_u: u32,
    i_v: u32,
) -> SectionPairTable {
    let nw = framework.w_count;
    let dw = framework.cell_m;
    let (w_min, w_max) = rules.true_width_m;
    let dip_invalid = !framework.section_dip_in_range(i_u, i_v);

    let mut pairs = Vec::new();
    let mut evals = Vec::new();
    let mut dollar_weights = Vec::new();
    let mut excess_weights = Vec::new();
    let mut max_t = 0.0_f64;
    let mut min_t = f64::INFINITY;
    let mut outside = 0usize;

    for i_f in 0..nw {
        let f_m = f64::from(i_f) * dw;
        for i_h in (i_f + 1)..=nw {
            let h_m = f64::from(i_h) * dw;
            let t = true_thickness(framework, f_m, h_m);
            max_t = max_t.max(t);
            min_t = min_t.min(t);
            if t >= w_min - 1e-9 && t <= w_max + 1e-9 {
                let pe = eval.evaluate_pair(i_f, i_h);
                // A shape whose core or skins leave the block model cannot be valued.
                if pe.outside {
                    outside += 1;
                    continue;
                }
                let d_w = pe.diluted_metal * econ.p_net - pe.diluted_tonnes * econ.c_stope;
                let e_w = pe.diluted_metal - rules.cutoff_grade * pe.diluted_tonnes;
                pairs.push(ValidPair { i_f, i_h, f_m, h_m });
                evals.push(pe);
                dollar_weights.push(d_w);
                excess_weights.push(e_w);
            }
        }
    }

    let below_min_all = pairs.is_empty() && max_t < w_min - 1e-9;
    let above_max_all = pairs.is_empty() && min_t > w_max + 1e-9;
    let outside_all = pairs.is_empty() && outside > 0;

    // Lattice resolution bound on section k: 2 * max_c |v_{k, c}|.
    let mut max_cell_abs = 0.0_f64;
    for c in eval.core_cells() {
        let v_c = match rules.objective {
            ObjectiveMode::TotalSubjectToCutoff => c.metal * econ.p_net - c.tonnes * econ.c_stope,
            ObjectiveMode::NetAboveCutoff => (c.metal - rules.cutoff_grade * c.tonnes) * econ.p_net,
        };
        max_cell_abs = max_cell_abs.max(v_c.abs());
    }
    let section_bound_loss = 2.0 * max_cell_abs;

    SectionPairTable {
        pairs,
        evals,
        dollar_weights,
        excess_weights,
        below_min_all,
        above_max_all,
        outside_all,
        dip_invalid,
        section_bound_loss,
    }
}

fn solve_window(
    id: u32,
    i_v: u32,
    u_0: u32,
    n_u: u32,
    framework: &StopeFramework,
    rules: &StopeRules,
    econ: EconParams,
    level_evals: &[SectionEvaluator],
) -> StopeCandidate {
    let nu_win = n_u as usize;
    let mut tables = Vec::with_capacity(nu_win);
    let mut lattice_bound_loss = 0.0;
    let mut any_empty = false;
    let mut any_below_min = false;
    let mut any_above_max = false;
    let mut any_outside = false;
    let mut any_dip_invalid = false;

    for s in 0..nu_win {
        let i_u = u_0 + s as u32;
        let tbl =
            build_section_pair_table(framework, rules, econ, &level_evals[i_u as usize], i_u, i_v);
        lattice_bound_loss += tbl.section_bound_loss;
        if tbl.pairs.is_empty() {
            any_empty = true;
            any_below_min |= tbl.below_min_all;
            any_above_max |= tbl.above_max_all;
            any_outside |= tbl.outside_all;
            // No lattice span falls in [W_min, W_max] although spans exist on both sides.
            if !(tbl.below_min_all || tbl.above_max_all || tbl.outside_all) {
                any_below_min = true;
                any_above_max = true;
            }
        }
        any_dip_invalid |= tbl.dip_invalid;
        tables.push(tbl);
    }

    let orientation_reasons = orientation_reasons(framework, rules, i_v, u_0, n_u);

    let delta = rules.wall_step_cells;
    let chosen = if any_empty {
        None
    } else {
        match rules.objective {
            ObjectiveMode::NetAboveCutoff => run_dp(&tables, delta, |s, p| {
                tables[s].excess_weights[p] * econ.p_net
            }),
            ObjectiveMode::TotalSubjectToCutoff => {
                solve_lagrangian_dp(&tables, delta, rules.cutoff_grade, econ.p_net)
            }
        }
    };

    let Some(chosen_indices) = chosen else {
        let mut reject_reasons = Vec::new();
        if any_below_min {
            reject_reasons.push(RejectReason::TrueWidthBelowMin);
        }
        if any_above_max {
            reject_reasons.push(RejectReason::TrueWidthAboveMax);
        }
        if any_dip_invalid {
            reject_reasons.push(RejectReason::DipOutOfRange);
        }
        reject_reasons.extend(orientation_reasons.iter().cloned());
        if any_outside {
            reject_reasons.push(RejectReason::EvaluationFailed {
                detail: "every wall pair on a section reaches outside the block model".into(),
            });
        }
        if !any_empty {
            reject_reasons.push(RejectReason::EvaluationFailed {
                detail: "no wall path keeps every step within wall_step_cells".into(),
            });
        }
        return StopeCandidate {
            id,
            level: i_v as i32,
            u_start_idx: u_0,
            u_end_idx: u_0 + n_u,
            walls: Vec::new(),
            true_widths: Vec::new(),
            designed_tonnes: 0.0,
            skin_tonnes: 0.0,
            diluted_tonnes: 0.0,
            designed_metal: 0.0,
            skin_metal: 0.0,
            diluted_metal: 0.0,
            diluted_grade: 0.0,
            value: 0.0,
            lattice_bound_loss,
            reject_reasons,
        };
    };

    // Aggregate the selected wall path.
    let mut walls = Vec::with_capacity(nu_win);
    let mut true_widths = Vec::with_capacity(nu_win);
    let mut designed_tonnes = 0.0;
    let mut skin_tonnes = 0.0;
    let mut diluted_tonnes = 0.0;
    let mut designed_metal = 0.0;
    let mut skin_metal = 0.0;
    let mut diluted_metal = 0.0;
    let mut diluted_waste_tonnes = 0.0;
    let mut diluted_volume = 0.0;
    let mut excluded_volume = 0.0;
    let mut incompatible_domain = false;
    let mut window_first_domain: Option<i32> = None;

    for (s, &p_idx) in chosen_indices.iter().enumerate() {
        let pair = tables[s].pairs[p_idx];
        let pe = tables[s].evals[p_idx];
        walls.push((pair.f_m, pair.h_m));
        true_widths.push(true_thickness(framework, pair.f_m, pair.h_m));
        designed_tonnes += pe.designed_tonnes;
        skin_tonnes += pe.skin_tonnes;
        diluted_tonnes += pe.diluted_tonnes;
        designed_metal += pe.designed_metal;
        skin_metal += pe.skin_metal;
        diluted_metal += pe.diluted_metal;
        diluted_waste_tonnes += pe.diluted_waste_tonnes;
        diluted_volume += pe.diluted_volume;
        excluded_volume += pe.excluded_volume;
        incompatible_domain |= pe.incompatible_domain;
        if rules.allowed_domains.is_none()
            && let Some(d) = pe.first_domain
        {
            match window_first_domain {
                None => window_first_domain = Some(d),
                Some(prev) if prev != d => incompatible_domain = true,
                _ => {}
            }
        }
    }

    let diluted_grade = if diluted_tonnes > 0.0 {
        diluted_metal / diluted_tonnes
    } else {
        0.0
    };

    // The development cost is the same on every wall path of a window, so it shifts the
    // value without changing the path the DP chose.
    let value = match rules.objective {
        ObjectiveMode::TotalSubjectToCutoff => {
            diluted_metal * econ.p_net - diluted_tonnes * econ.c_stope
        }
        ObjectiveMode::NetAboveCutoff => {
            (diluted_metal - rules.cutoff_grade * diluted_tonnes) * econ.p_net
        }
    } - rules.stope_development_cost;

    // Multi-reason rejection checks (no short-circuiting).
    let mut reject_reasons = Vec::new();
    if diluted_tonnes <= 0.0 || diluted_grade < rules.cutoff_grade - 1e-12 {
        reject_reasons.push(RejectReason::BelowCutoff);
    }
    if value <= 1e-9 {
        reject_reasons.push(RejectReason::NonPositiveValue);
    }
    if incompatible_domain {
        reject_reasons.push(RejectReason::IncompatibleDomains);
    }
    if any_dip_invalid {
        reject_reasons.push(RejectReason::DipOutOfRange);
    }
    reject_reasons.extend(orientation_reasons);
    if let Some(max_wf) = rules.max_waste_fraction {
        let wf = if diluted_tonnes > 0.0 {
            diluted_waste_tonnes / diluted_tonnes
        } else {
            1.0
        };
        if wf > max_wf + 1e-12 {
            reject_reasons.push(RejectReason::WasteFractionExceeded);
        }
    }
    if let Some(max_xf) = rules.max_exclusion_fraction {
        let xf = if diluted_volume > 0.0 {
            excluded_volume / diluted_volume
        } else {
            0.0
        };
        if xf > max_xf + 1e-12 {
            reject_reasons.push(RejectReason::ExclusionFractionExceeded);
        }
    }

    StopeCandidate {
        id,
        level: i_v as i32,
        u_start_idx: u_0,
        u_end_idx: u_0 + n_u,
        walls,
        true_widths,
        designed_tonnes,
        skin_tonnes,
        diluted_tonnes,
        designed_metal,
        skin_metal,
        diluted_metal,
        diluted_grade,
        value,
        lattice_bound_loss,
        reject_reasons,
    }
}

/// `dip_change_exceeded` and `strike_change_exceeded` from the framework orientation of
/// adjacent sections `u_0..u_0 + n_u` on level `i_v`. Strike changes wrap at 360 degrees.
fn orientation_reasons(
    framework: &StopeFramework,
    rules: &StopeRules,
    i_v: u32,
    u_0: u32,
    n_u: u32,
) -> Vec<RejectReason> {
    let (mut dip, mut strike) = (0.0_f64, 0.0_f64);
    let mut prev: Option<(f64, f64)> = None;
    for i_u in u_0..u_0 + n_u {
        let Some(o) = framework.section_orientation(i_u, i_v) else {
            prev = None;
            continue;
        };
        if let Some(p) = prev {
            dip = dip.max((o.0 - p.0).abs());
            let d = (o.1 - p.1).rem_euclid(360.0);
            strike = strike.max(d.min(360.0 - d));
        }
        prev = Some(o);
    }
    let mut out = Vec::new();
    if rules.max_dip_change_deg.is_some_and(|m| dip > m + 1e-9) {
        out.push(RejectReason::DipChangeExceeded);
    }
    if rules
        .max_strike_change_deg
        .is_some_and(|m| strike > m + 1e-9)
    {
        out.push(RejectReason::StrikeChangeExceeded);
    }
    out
}

fn path_metrics(
    tables: &[SectionPairTable],
    path: &[usize],
    cutoff_grade: f64,
) -> (f64, f64, bool) {
    let mut dollar = 0.0;
    let mut excess = 0.0;
    let mut tonnes = 0.0;
    let mut metal = 0.0;
    for (s, &p_idx) in path.iter().enumerate() {
        dollar += tables[s].dollar_weights[p_idx];
        excess += tables[s].excess_weights[p_idx];
        tonnes += tables[s].evals[p_idx].diluted_tonnes;
        metal += tables[s].evals[p_idx].diluted_metal;
    }
    let grade = if tonnes > 0.0 { metal / tonnes } else { 0.0 };
    let feasible = tonnes > 0.0 && grade >= cutoff_grade - 1e-12;
    (dollar, excess, feasible)
}

fn solve_lagrangian_dp(
    tables: &[SectionPairTable],
    delta: u32,
    cutoff_grade: f64,
    p_net: f64,
) -> Option<Vec<usize>> {
    // 1. Direct dollar margin (mu = 0).
    let path_0 = run_dp(tables, delta, |s, p| tables[s].dollar_weights[p])?;
    let (val_0, exc_0, feas_0) = path_metrics(tables, &path_0, cutoff_grade);
    if feas_0 {
        return Some(path_0);
    }

    // 2. Excess-metal surrogate (mu -> infinity). If it misses the cut-off, no path meets it.
    let path_inf = run_dp(tables, delta, |s, p| tables[s].excess_weights[p])?;
    let (val_inf, exc_inf, feas_inf) = path_metrics(tables, &path_inf, cutoff_grade);
    if !feas_inf {
        return Some(path_inf);
    }

    // 3. Seven steps on the multiplier mu > 0, keeping the best cut-off-feasible path.
    let mut best_path = path_inf;
    let mut best_val = val_inf;
    let (mut mu_lo, mut val_lo, mut exc_lo) = (0.0_f64, val_0, exc_0);
    let initial_slope = if exc_inf > exc_0 + 1e-12 {
        ((val_0 - val_inf) / (exc_inf - exc_0)).max(1e-6)
    } else {
        p_net.max(1.0)
    };
    let mut mu_hi = (initial_slope * 8.0).max(p_net * 16.0);
    let (mut val_hi, mut exc_hi) = (val_inf, exc_inf);

    for _ in 0..7 {
        // The chord between the bracketing paths is the multiplier at which they tie.
        let chord = (exc_hi > exc_lo + 1e-12 && val_lo > val_hi)
            .then(|| ((val_lo - val_hi) / (exc_hi - exc_lo)).clamp(mu_lo, mu_hi));
        let mu = match chord {
            Some(c) if (c - mu_lo).abs() > 1e-9 && (c - mu_hi).abs() > 1e-9 => c,
            _ => 0.5 * (mu_lo + mu_hi),
        };
        let path = run_dp(tables, delta, |s, p| {
            tables[s].dollar_weights[p] + mu * tables[s].excess_weights[p]
        })?;
        let (val, exc, feas) = path_metrics(tables, &path, cutoff_grade);
        if feas {
            if val > best_val + 1e-12 {
                best_val = val;
                best_path = path;
            }
            (mu_hi, val_hi, exc_hi) = (mu, val, exc);
        } else {
            (mu_lo, val_lo, exc_lo) = (mu, val, exc);
        }
    }
    Some(best_path)
}

/// Better by more than a relative 1e-13, so near-ties keep the earlier index.
fn beats(cand: f64, best: Option<f64>) -> bool {
    match best {
        None => cand.is_finite(),
        Some(b) => cand > b + 1e-13 * b.abs().max(1.0),
    }
}

/// Exact section DP under the wall-step limit. None when no path keeps every step
/// within `delta` cells.
fn run_dp<F>(tables: &[SectionPairTable], delta: u32, weight_fn: F) -> Option<Vec<usize>>
where
    F: Fn(usize, usize) -> f64,
{
    let n_u = tables.len();
    let mut dp_prev: Vec<Option<f64>> = (0..tables[0].pairs.len())
        .map(|p| Some(weight_fn(0, p)))
        .collect();
    let mut backpointers: Vec<Vec<usize>> = Vec::with_capacity(n_u.saturating_sub(1));

    for s in 1..n_u {
        let pairs_prev = &tables[s - 1].pairs;
        let mut dp_curr = Vec::with_capacity(tables[s].pairs.len());
        let mut prev_row = Vec::with_capacity(tables[s].pairs.len());
        for (p_idx, curr) in tables[s].pairs.iter().enumerate() {
            let mut best: Option<(f64, usize)> = None;
            for (q_idx, prev) in pairs_prev.iter().enumerate() {
                if curr.i_f.abs_diff(prev.i_f) <= delta
                    && curr.i_h.abs_diff(prev.i_h) <= delta
                    && let Some(cand) = dp_prev[q_idx]
                    && beats(cand, best.map(|b| b.0))
                {
                    best = Some((cand, q_idx));
                }
            }
            dp_curr.push(best.map(|(v, _)| v + weight_fn(s, p_idx)));
            prev_row.push(best.map_or(0, |(_, q)| q));
        }
        dp_prev = dp_curr;
        backpointers.push(prev_row);
    }

    let mut best: Option<(f64, usize)> = None;
    for (p_idx, val) in dp_prev.iter().enumerate() {
        if let Some(v) = *val
            && beats(v, best.map(|b| b.0))
        {
            best = Some((v, p_idx));
        }
    }
    let mut path = vec![best?.1; n_u];
    for s in (1..n_u).rev() {
        path[s - 1] = backpointers[s - 1][path[s]];
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::GridSpec;
    use mineplanning_core::Destination;

    fn test_econ() -> EconomicModel {
        let waste = Destination::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
        )
        .unwrap();
        let mill = Destination::new(
            "mill".into(),
            DestinationKind::Process,
            Some("au".into()),
            60.0,
            0.0,
            1.0,
            1.0,
            30.0,
            30.0,
            0.0,
            None,
        )
        .unwrap();
        EconomicModel::new(vec![waste, mill]).unwrap()
    }

    #[test]
    fn planar_true_thickness_scales_by_sin_dip_and_rejects_flat_dip() {
        let grid = GridSpec {
            origin: [0.0, 0.0, 0.0],
            size: [2.0, 1.0, 10.0],
            count: [2, 10, 1],
            rotation: [0.0, 0.0, 0.0],
            index: None,
            crs: None,
            length_unit: Some("m".into()),
        };
        assert!(
            StopeFramework::planar(
                grid.clone(),
                [0.0, 0.0, 0.0],
                90.0,
                0.0,
                2.0,
                10.0,
                1.0,
                2,
                1,
                10
            )
            .is_err()
        );
        assert!(
            StopeFramework::planar(
                grid.clone(),
                [0.0, 0.0, 0.0],
                90.0,
                180.0,
                2.0,
                10.0,
                1.0,
                2,
                1,
                10
            )
            .is_err()
        );

        let fw =
            StopeFramework::planar(grid, [0.0, 0.0, 0.0], 90.0, 30.0, 2.0, 10.0, 1.0, 2, 1, 10)
                .unwrap();
        let t = true_thickness(&fw, 0.0, 6.0);
        assert!((t - 3.0).abs() < 1e-12);
    }

    #[test]
    fn section_dp_keeps_mass_metal_balance_and_true_widths() {
        let nu = 5u32;
        let nw = 6u32;
        // One block row of margin across the vein and one level above and below, so every
        // skin reads model blocks. Strike 90 puts w along -y from the framework origin.
        let grid = GridSpec {
            origin: [0.0, -1.0, -10.0],
            size: [2.0, 1.0, 10.0],
            count: [nu, nw + 2, 3],
            rotation: [0.0, 0.0, 0.0],
            index: None,
            crs: None,
            length_unit: Some("m".into()),
        };
        let fw = StopeFramework::planar(
            grid,
            [0.0, f64::from(nw), 0.0],
            90.0,
            90.0,
            2.0,
            10.0,
            1.0,
            nu,
            1,
            nw,
        )
        .unwrap();
        let rules = StopeRules::new(
            (4.0, 10.0),
            (2.0, 4.0),
            (0.5, 0.5, 0.25, 0.25),
            1.0,
            "au".into(),
            1,
            ObjectiveMode::NetAboveCutoff,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let econ = test_econ();
        let n = (nu * (nw + 2) * 3) as usize;
        let density = vec![2.8; n];
        let mut au = Vec::with_capacity(n);
        for _iz in 0..3 {
            for iy in 0..nw + 2 {
                for ix in 0..nu {
                    let g = if (2..=5).contains(&iy) {
                        2.5 + 0.3 * f64::from(ix) + 0.2 * f64::from(iy)
                    } else {
                        0.2
                    };
                    au.push(g);
                }
            }
        }
        let mut grades = BTreeMap::new();
        grades.insert("au".into(), au);

        let pool =
            generate_stope_candidates(&fw, &rules, &econ, &density, &grades, None, None).unwrap();
        assert!(!pool.viable_candidates().is_empty());
        assert!(pool.candidates.iter().all(|c| !c.walls.is_empty()));
        for c in &pool.candidates {
            assert!((c.designed_tonnes + c.skin_tonnes - c.diluted_tonnes).abs() <= 1e-12);
            assert!((c.designed_metal + c.skin_metal - c.diluted_metal).abs() <= 1e-12);
            for &tw in &c.true_widths {
                assert!((2.0 - 1e-9..=4.0 + 1e-9).contains(&tw));
            }
        }

        // Exclusion: blocks of the first strike column (x index 0) are excluded, so every
        // window starting at section 0 holds excluded volume and no other window does.
        let exclusion: Vec<f64> = (0..n).map(|b| f64::from(b % nu as usize == 0)).collect();
        let strict = StopeRules {
            max_exclusion_fraction: Some(0.0),
            ..rules.clone()
        };
        let pool_x = generate_stope_candidates(
            &fw,
            &strict,
            &econ,
            &density,
            &grades,
            None,
            Some(&exclusion),
        )
        .unwrap();
        for (c, c0) in pool_x.candidates.iter().zip(&pool.candidates) {
            let flagged = c
                .reject_reasons
                .contains(&RejectReason::ExclusionFractionExceeded);
            assert_eq!(flagged, c.u_start_idx == 0, "{c:?}");
            let others: Vec<_> = c
                .reject_reasons
                .iter()
                .filter(|r| **r != RejectReason::ExclusionFractionExceeded)
                .collect();
            assert_eq!(others, c0.reject_reasons.iter().collect::<Vec<_>>());
        }
        assert!(
            pool_x
                .rejection_counts()
                .contains(&("exclusion_fraction_exceeded", 4))
        );
        let loose = StopeRules {
            max_exclusion_fraction: Some(1.0),
            ..rules.clone()
        };
        let all = vec![1.0; n];
        let pool_all =
            generate_stope_candidates(&fw, &loose, &econ, &density, &grades, None, Some(&all))
                .unwrap();
        assert_eq!(pool_all, pool);
        for bad in [Some(&all[..]), None] {
            let rl = if bad.is_some() { &rules } else { &strict };
            assert!(
                generate_stope_candidates(&fw, rl, &econ, &density, &grades, None, bad).is_err()
            );
        }
    }

    #[test]
    fn dip_and_strike_changes_between_sections_reject_the_window() {
        let grid = GridSpec {
            origin: [0.0, 0.0, 0.0],
            size: [2.0, 2.0, 10.0],
            count: [8, 8, 2],
            rotation: [0.0, 0.0, 0.0],
            index: None,
            crs: None,
            length_unit: Some("m".into()),
        };
        // Section normals: dip 60, 60, 75, 75 and strike 0, 0, 0, 30 degrees.
        let normal = |dip: f64, strike: f64| {
            let (d, s) = (dip.to_radians(), strike.to_radians());
            // Strike azimuth s points along (sin s, cos s); the dip direction is s + 90.
            [d.sin() * s.cos(), -d.sin() * s.sin(), d.cos()]
        };
        let normals = vec![
            normal(60.0, 0.0),
            normal(60.0, 0.0),
            normal(75.0, 0.0),
            normal(75.0, 30.0),
        ];
        let coords = vec![
            [4.0, 2.0, 10.0],
            [4.0, 6.0, 10.0],
            [4.0, 10.0, 10.0],
            [4.0, 14.0, 10.0],
        ];
        let fw = StopeFramework::model_derived(grid, coords, normals, 4.0, 20.0, 1.0, 4, 1, 4, 0)
            .unwrap();
        for (i_u, (dip, strike)) in [(0, (60.0, 0.0)), (2, (75.0, 0.0)), (3, (75.0, 30.0))] {
            let (d, s) = fw.section_orientation(i_u, 0).unwrap();
            assert!(
                (d - dip).abs() < 1e-9 && (s - strike).abs() < 1e-9,
                "{d} {s}"
            );
        }
        let rules = |dip: Option<f64>, strike: Option<f64>| {
            StopeRules::new(
                (4.0, 16.0),
                (1.0, 4.0),
                (0.0, 0.0, 0.0, 0.0),
                0.0,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                None,
                None,
                dip,
                strike,
                None,
            )
            .unwrap()
        };
        let both = rules(Some(10.0), Some(20.0));
        let codes = |u_0: u32, n_u: u32| {
            orientation_reasons(&fw, &both, 0, u_0, n_u)
                .iter()
                .map(RejectReason::code)
                .collect::<Vec<_>>()
        };
        assert!(codes(0, 2).is_empty());
        assert_eq!(codes(1, 2), ["dip_change_exceeded"]);
        assert_eq!(codes(2, 2), ["strike_change_exceeded"]);
        assert_eq!(
            codes(0, 4),
            ["dip_change_exceeded", "strike_change_exceeded"]
        );
        // The limits are inclusive, and no limit means no check.
        assert!(orientation_reasons(&fw, &rules(Some(15.0), Some(30.0)), 0, 0, 4).is_empty());
        assert!(orientation_reasons(&fw, &rules(None, None), 0, 0, 4).is_empty());
        // Strike changes wrap: 350 to 10 degrees is a change of 20.
        let wrap = StopeFramework::model_derived(
            fw.grid.clone(),
            vec![[4.0, 2.0, 10.0], [4.0, 6.0, 10.0]],
            vec![normal(60.0, 350.0), normal(60.0, 10.0)],
            4.0,
            20.0,
            1.0,
            2,
            1,
            4,
            0,
        )
        .unwrap();
        assert!(orientation_reasons(&wrap, &rules(None, Some(20.0)), 0, 0, 2).is_empty());
        assert_eq!(
            orientation_reasons(&wrap, &rules(None, Some(19.0)), 0, 0, 2).len(),
            1
        );
        assert!(
            StopeRules::new(
                (4.0, 16.0),
                (1.0, 4.0),
                (0.0, 0.0, 0.0, 0.0),
                0.0,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                None,
                None,
                Some(-1.0),
                None,
                Some(1.5),
            )
            .is_err()
        );
    }

    #[test]
    fn union_of_pools_keeps_one_copy_of_each_shape_preferring_viable_ones() {
        let shape = |id: u32, u0: u32, f: f64, value: f64, viable: bool| StopeCandidate {
            id,
            level: 0,
            u_start_idx: u0,
            u_end_idx: u0 + 2,
            walls: vec![(f, f + 2.0); 2],
            true_widths: vec![2.0; 2],
            designed_tonnes: 1.0,
            skin_tonnes: 0.0,
            diluted_tonnes: 1.0,
            designed_metal: value,
            skin_metal: 0.0,
            diluted_metal: value,
            diluted_grade: value,
            value,
            lattice_bound_loss: 0.0,
            reject_reasons: if viable {
                Vec::new()
            } else {
                vec![RejectReason::BelowCutoff]
            },
        };
        let etype = StopeCandidatePool {
            candidates: vec![shape(0, 0, 1.0, 5.0, true), shape(1, 2, 1.0, -1.0, false)],
        };
        let p90 = StopeCandidatePool {
            candidates: vec![
                shape(0, 0, 1.0, 9.0, true),
                shape(1, 2, 1.0, 3.0, true),
                shape(2, 2, 2.0, 4.0, true),
            ],
        };
        let union = union_stope_pools(&[&etype, &p90]);
        let got: Vec<(u32, u32, f64, bool)> = union
            .candidates
            .iter()
            .map(|c| (c.id, c.u_start_idx, c.value, c.is_viable()))
            .collect();
        assert_eq!(
            got,
            [(0, 0, 5.0, true), (1, 2, 3.0, true), (2, 2, 4.0, true)]
        );
        assert_eq!(union_stope_pools(&[&etype]), etype);
        assert_eq!(union_stope_pools(&[&etype, &etype]), etype);
    }
}
