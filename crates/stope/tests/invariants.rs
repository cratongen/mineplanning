//! Automated invariant property tests for `mineplanning-stope`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{
    BlockGrid, ColumnValues, Destination, DestinationKind, EconomicModel, Table,
};
use mineplanning_solver::{MipSettings, MipStatus};
use mineplanning_stope::conflict::{PillarMode, PillarRules, build_pillar_conflicts};
use mineplanning_stope::dilution::SectionEvaluator;
use mineplanning_stope::framework::{GridSpec, StopeFramework};
use mineplanning_stope::reserves::{
    BlockAttributes, CvarOptions, Realisations, Recourse, exact_block_fractions,
    select_and_evaluate, select_and_evaluate_cvar,
};
use mineplanning_stope::risk::stope_risk_profile;
use mineplanning_stope::rules::{ObjectiveMode, StopeRules};
use mineplanning_stope::section_dp::generate_stope_candidates;
use mineplanning_stope::select::{
    CvarMethod, CvarProblem, SelectionProblem, lower_tail_cvar, solve_cvar_selection,
    solve_selection,
};

struct Rng(SplitMix64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }

    fn f64_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64_unit()
    }
}

fn run_property(
    name: &str,
    seed: u64,
    trials: usize,
    mut body: impl FnMut(&mut Rng, usize) -> Result<(), String>,
) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(trial_seed);
        if let Err(msg) = body(&mut rng, trial) {
            panic!(
                "property `{name}` failed on trial {trial}/{trials} \
                 (base_seed={seed:#018x}, trial_seed={trial_seed:#018x}): {msg}"
            );
        }
    }
}

fn exact_settings() -> MipSettings {
    MipSettings {
        rel_gap: 0.0,
        abs_gap: 1e-9,
        ..MipSettings::default()
    }
}

/// Greedy clique cover of an undirected edge list (every edge lies in at least one clique).
fn greedy_clique_cover(ids: &[u32], edges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, BTreeSet<u32>> =
        ids.iter().map(|&id| (id, BTreeSet::new())).collect();
    let mut uncovered: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(a, b) in edges {
        let (u, v) = (a.min(b), a.max(b));
        adj.entry(u).or_default().insert(v);
        adj.entry(v).or_default().insert(u);
        uncovered.insert((u, v));
    }
    let mut cliques = Vec::new();
    while let Some(&(u, v)) = uncovered.iter().next() {
        let mut clique = vec![u, v];
        for &w in ids {
            if w != u
                && w != v
                && clique
                    .iter()
                    .all(|&member| adj.get(&w).is_some_and(|s| s.contains(&member)))
            {
                clique.push(w);
            }
        }
        for i in 0..clique.len() {
            for j in i + 1..clique.len() {
                let (a, b) = (clique[i].min(clique[j]), clique[i].max(clique[j]));
                uncovered.remove(&(a, b));
            }
        }
        cliques.push(clique);
    }
    cliques
}

fn brute_mwis(
    values: &[f64],
    levels: &[i32],
    edges: &[(usize, usize)],
    costs: &BTreeMap<i32, f64>,
) -> f64 {
    let n = values.len();
    let mut best = 0.0_f64;
    for mask in 0u32..(1u32 << n) {
        if edges
            .iter()
            .any(|&(a, b)| (mask >> a) & 1 == 1 && (mask >> b) & 1 == 1)
        {
            continue;
        }
        let mut total = 0.0;
        let mut opened = BTreeSet::new();
        for i in 0..n {
            if (mask >> i) & 1 == 1 {
                total += values[i];
                opened.insert(levels[i]);
            }
        }
        for l in opened {
            total -= costs.get(&l).copied().unwrap_or(0.0);
        }
        best = best.max(total);
    }
    best
}

fn make_econ(price: f64, mining: f64, processing: f64) -> EconomicModel {
    let waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        mining,
        0.0,
        0.0,
        None,
    )
    .expect("valid waste destination");
    let mill = Destination::new(
        "mill".into(),
        DestinationKind::Process,
        Some("au".into()),
        price,
        0.0,
        1.0,
        1.0,
        mining,
        processing,
        0.0,
        None,
    )
    .expect("valid mill destination");
    EconomicModel::new(vec![waste, mill]).expect("valid economic model")
}

fn col_f64<'a>(table: &'a Table, name: &str) -> &'a [f64] {
    match &table
        .columns
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .values
    {
        ColumnValues::F64(v) => v,
        _ => panic!("column {name} is not f64"),
    }
}

fn col_i32<'a>(table: &'a Table, name: &str) -> &'a [i32] {
    match &table
        .columns
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .values
    {
        ColumnValues::I32(v) => v,
        _ => panic!("column {name} is not i32"),
    }
}

#[test]
fn inv_stope_optimality_independent_set_and_unordered_edge_validation() {
    run_property(
        "stope_optimality_and_unordered_edges",
        0x5709_E001_0000_0001,
        96,
        |rng, _trial| {
            let n = rng.usize_range(5, 11);
            let ids: Vec<u32> = (0..n as u32).map(|i| 10 + 5 * i).collect();
            let values: Vec<f64> = (0..n).map(|_| rng.f64_range(-2.0, 12.0)).collect();
            let levels: Vec<i32> = (0..n).map(|_| rng.usize_range(0, 2) as i32).collect();

            let mut idx_edges = Vec::new();
            let mut unordered_edges = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if rng.f64_unit() < 0.30 {
                        idx_edges.push((a, b));
                        // Deliberately supply unordered (b, a) edges half the time.
                        if rng.bool() {
                            unordered_edges.push((ids[b], ids[a]));
                        } else {
                            unordered_edges.push((ids[a], ids[b]));
                        }
                    }
                }
            }
            let cliques = greedy_clique_cover(&ids, &unordered_edges);
            let mut costs = BTreeMap::new();
            if rng.bool() {
                costs.insert(0, rng.f64_range(0.0, 6.0));
                costs.insert(1, rng.f64_range(0.0, 6.0));
            }

            let prob = SelectionProblem {
                ids: &ids,
                values: &values,
                levels: &levels,
                edges: &unordered_edges,
                cliques: &cliques,
                level_opening_costs: &costs,
                designs: None,
            };
            let sel = solve_selection(&prob, &exact_settings())
                .map_err(|e| format!("solve_selection failed: {e}"))?;

            if sel.report.status != MipStatus::Optimal {
                return Err(format!("expected Optimal, got {:?}", sel.report.status));
            }
            // Independent set invariant: no conflict edge has both endpoints selected.
            let sel_set: BTreeSet<u32> = sel.selected_ids.iter().copied().collect();
            for &(a, b) in &unordered_edges {
                if sel_set.contains(&a) && sel_set.contains(&b) {
                    return Err(format!("conflict edge ({a}, {b}) both selected"));
                }
            }
            // Brute-force MWIS exact optimality.
            let expected = brute_mwis(&values, &levels, &idx_edges, &costs);
            let got = sel
                .report
                .incumbent
                .ok_or_else(|| "missing incumbent".to_string())?;
            if (got - expected).abs() > 1e-8 * expected.abs().max(1.0) {
                return Err(format!(
                    "objective mismatch: got {got}, expected {expected}"
                ));
            }

            // Regression for Fix 1: an uncovered unordered edge (b, a) with both positive
            // values MUST be rejected by validate_clique_cover.
            let pos_ids: Vec<u32> = (0..n)
                .filter(|&i| values[i] > 0.0)
                .map(|i| ids[i])
                .collect();
            if pos_ids.len() >= 2 {
                let (u, v) = (pos_ids[0].min(pos_ids[1]), pos_ids[0].max(pos_ids[1]));
                // Put reversed edge (v, u) in edges, and omit it from cliques.
                let bad_edges = vec![(v, u)];
                let empty_cliques: Vec<Vec<u32>> = Vec::new();
                let bad_prob = SelectionProblem {
                    ids: &ids,
                    values: &values,
                    levels: &levels,
                    edges: &bad_edges,
                    cliques: &empty_cliques,
                    level_opening_costs: &costs,
                    designs: None,
                };
                if solve_selection(&bad_prob, &exact_settings()).is_ok() {
                    return Err(format!(
                        "uncovered unordered edge ({v}, {u}) bypassed clique-cover validation"
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn inv_dilution_mass_metal_and_block_fraction_conservation() {
    run_property(
        "dilution_mass_metal_conservation",
        0x5709_E002_0000_0002,
        32,
        |rng, _trial| {
            let (nx, ny, nz) = (10u32, 8u32, 6u32);
            let grid = BlockGrid::regular(
                [0.0, 0.0, 0.0],
                [4.0, 4.0, 5.0],
                [nx, ny, nz],
                [0.0, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .map_err(|e| format!("grid: {e}"))?;
            let n = grid.n_blocks();
            let cell_vol = grid.cell_volume();
            let spec = GridSpec::from_block_grid(&grid, None);
            let dip = rng.f64_range(65.0, 90.0);
            let fw =
                StopeFramework::planar(spec, [8.0, 4.0, 5.0], 0.0, dip, 4.0, 10.0, 2.0, 6, 2, 10)
                    .map_err(|e| format!("framework: {e}"))?;

            let skins = (
                rng.f64_range(0.0, 1.0),
                rng.f64_range(0.0, 1.0),
                rng.f64_range(0.0, 0.8),
                rng.f64_range(0.0, 0.8),
            );
            let rules = StopeRules::new(
                (4.0, 12.0),
                (2.0, 10.0),
                skins,
                0.5,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                None,
                None,
                None,
                None,
                None,
            )
            .map_err(|e| format!("rules: {e}"))?;

            let mut density = Vec::with_capacity(n);
            let mut grade = Vec::with_capacity(n);
            for b in 0..n {
                let (ix, _, _) = grid.ijk_of_node(b);
                density.push(rng.f64_range(2.4, 3.2));
                // Concentrate ore in the middle columns so candidates are viable.
                let base_g = if (2..=6).contains(&ix) {
                    rng.f64_range(1.5, 6.0)
                } else {
                    rng.f64_range(0.0, 0.5)
                };
                grade.push(base_g);
            }

            // SectionEvaluator conservation on random wall pairs.
            let eval = SectionEvaluator::build(
                &fw,
                &grid,
                &rules,
                &density,
                &grade,
                None,
                None,
                rng.usize_range(0, 5) as u32,
                rng.usize_range(0, 1) as u32,
            );
            let i_f = rng.usize_range(0, 5) as u32;
            let i_h = rng.usize_range(i_f as usize + 1, 10) as u32;
            let pe = eval.evaluate_pair(i_f, i_h);
            let tol = 1e-9 * pe.diluted_tonnes.abs().max(1.0);
            if (pe.diluted_tonnes - (pe.designed_tonnes + pe.skin_tonnes)).abs() > tol {
                return Err(format!(
                    "SectionEvaluator tonnes mismatch: {} != {} + {}",
                    pe.diluted_tonnes, pe.designed_tonnes, pe.skin_tonnes
                ));
            }
            if (pe.diluted_metal - (pe.designed_metal + pe.skin_metal)).abs()
                > 1e-9 * pe.diluted_metal.abs().max(1.0)
            {
                return Err(format!(
                    "SectionEvaluator metal mismatch: {} != {} + {}",
                    pe.diluted_metal, pe.designed_metal, pe.skin_metal
                ));
            }

            // End-to-end candidate generation, conflict graph, selection, and exact reserves.
            let econ = make_econ(60.0, 20.0, 20.0);
            let mut grades_map = BTreeMap::new();
            grades_map.insert("au".to_string(), grade.clone());
            let pool =
                generate_stope_candidates(&fw, &rules, &econ, &density, &grades_map, None, None)
                    .map_err(|e| format!("generate_stope_candidates: {e}"))?;
            let pillars = PillarRules::new(PillarMode::Pillar, 2.0, 2.0, 0.0)
                .map_err(|e| format!("pillars: {e}"))?;
            let graph = build_pillar_conflicts(&fw, &rules, &pool, &pillars)
                .map_err(|e| format!("conflicts: {e}"))?;
            let blocks = BlockAttributes {
                density: &density,
                grade: &grade,
                domain: None,
            };
            let res = select_and_evaluate(
                &fw,
                &rules,
                &pool,
                &graph,
                &econ,
                &blocks,
                &BTreeMap::new(),
                &exact_settings(),
                None,
                0.0,
            )
            .map_err(|e| format!("select_and_evaluate: {e}"))?;

            for (sr, cand) in res.by_stope.iter().zip(&res.selected) {
                let t_tol = 1e-8 * sr.diluted_tonnes.abs().max(1.0);
                let m_tol = 1e-8 * sr.diluted_metal.abs().max(1.0);
                if (sr.diluted_tonnes - (sr.designed_tonnes + sr.skin_tonnes)).abs() > t_tol {
                    return Err(format!(
                        "stope {} tonnes conservation failed: {} != {} + {}",
                        sr.stope_id, sr.diluted_tonnes, sr.designed_tonnes, sr.skin_tonnes
                    ));
                }
                if (sr.diluted_metal - (sr.designed_metal + sr.skin_metal)).abs() > m_tol {
                    return Err(format!(
                        "stope {} metal conservation failed: {} != {} + {}",
                        sr.stope_id, sr.diluted_metal, sr.designed_metal, sr.skin_metal
                    ));
                }
                if sr.diluted_tonnes > 0.0
                    && (sr.diluted_grade * sr.diluted_tonnes - sr.diluted_metal).abs() > m_tol
                {
                    return Err(format!(
                        "stope {} grade*tonnes != metal: {} * {} != {}",
                        sr.stope_id, sr.diluted_grade, sr.diluted_tonnes, sr.diluted_metal
                    ));
                }
                let dilution_pct = if sr.designed_tonnes > 0.0 {
                    100.0 * sr.skin_tonnes / sr.designed_tonnes
                } else {
                    0.0
                };
                if !(dilution_pct >= -1e-12 && sr.skin_tonnes >= -1e-9) {
                    return Err(format!(
                        "stope {} negative dilution_pct={dilution_pct}",
                        sr.stope_id
                    ));
                }

                // Exact block fractions bounds & mass reconstruction.
                let fracs = exact_block_fractions(&fw, &rules, cand)
                    .map_err(|e| format!("exact_block_fractions: {e}"))?;
                let mut sum_core_t = 0.0;
                let mut sum_dil_t = 0.0;
                for ((&node, &fc), &fd) in fracs.nodes.iter().zip(&fracs.core).zip(&fracs.diluted) {
                    if !(fc >= -1e-12 && fd >= fc - 1e-12 && fd <= 1.0 + 1e-9) {
                        return Err(format!(
                            "block {node} fraction out of bounds: core={fc}, diluted={fd}"
                        ));
                    }
                    sum_core_t += fc * cell_vol * density[node];
                    sum_dil_t += fd * cell_vol * density[node];
                }
                if (sum_core_t - sr.designed_tonnes).abs() > t_tol
                    || (sum_dil_t - sr.diluted_tonnes).abs() > t_tol
                {
                    return Err(format!(
                        "block fractions do not sum to reserve tonnes: core {sum_core_t} vs {}, dil {sum_dil_t} vs {}",
                        sr.designed_tonnes, sr.diluted_tonnes
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn inv_cvar_coherence_monotonicity_equivalence_and_infeasibility() {
    run_property(
        "cvar_coherence_and_equivalence",
        0x5709_E003_0000_0003,
        64,
        |rng, _trial| {
            // 1. Direct lower_tail_cvar coherence and alpha monotonicity.
            let s = rng.usize_range(2, 20);
            let sample_vals: Vec<f64> = (0..s).map(|_| rng.f64_range(-50.0, 100.0)).collect();
            let ev = sample_vals.iter().sum::<f64>() / s as f64;
            let alphas = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0];
            let mut prev = f64::NEG_INFINITY;
            for &a in &alphas {
                let cv = lower_tail_cvar(&sample_vals, a)
                    .map_err(|e| format!("lower_tail_cvar({a}): {e}"))?;
                if cv > ev + 1e-11 * ev.abs().max(1.0) {
                    return Err(format!("CVaR({a}) = {cv} exceeds EV = {ev}"));
                }
                if cv < prev - 1e-11 * prev.abs().max(1.0) {
                    return Err(format!("CVaR not monotone in alpha: {cv} < {prev} at {a}"));
                }
                prev = cv;
            }
            let cv1 = lower_tail_cvar(&sample_vals, 1.0).map_err(|e| format!("{e}"))?;
            if (cv1 - ev).abs() > 1e-11 * ev.abs().max(1.0) {
                return Err(format!("CVaR(1.0) = {cv1} != EV = {ev}"));
            }

            // 2. Coupled vs Benders exact equivalence + min_cvar infeasibility regression.
            let n = rng.usize_range(4, 8);
            let n_scen = rng.usize_range(3, 10);
            let ids: Vec<u32> = (0..n as u32).map(|i| 20 + i).collect();
            let levels: Vec<i32> = (0..n).map(|_| rng.usize_range(0, 1) as i32).collect();
            let values: Vec<f64> = (0..n * n_scen).map(|_| rng.f64_range(-5.0, 10.0)).collect();
            let mut edges = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if rng.f64_unit() < 0.25 {
                        if rng.bool() {
                            edges.push((ids[b], ids[a]));
                        } else {
                            edges.push((ids[a], ids[b]));
                        }
                    }
                }
            }
            let cliques = greedy_clique_cover(&ids, &edges);
            let mut costs = BTreeMap::new();
            if rng.bool() {
                costs.insert(0, rng.f64_range(0.0, 3.0));
            }
            let p = CvarProblem {
                ids: &ids,
                levels: &levels,
                values: &values,
                n_scenarios: n_scen,
                edges: &edges,
                cliques: &cliques,
                level_opening_costs: &costs,
                designs: None,
            };
            let alpha = [0.1, 0.25, 0.5][rng.usize_range(0, 2)];
            let lambda = rng.f64_range(0.0, 1.0);

            let coupled = solve_cvar_selection(
                &p,
                lambda,
                alpha,
                None,
                CvarMethod::Coupled,
                &exact_settings(),
            )
            .map_err(|e| format!("coupled: {e}"))?
            .ok_or_else(|| "coupled unexpectedly None".to_string())?;
            let benders = solve_cvar_selection(
                &p,
                lambda,
                alpha,
                None,
                CvarMethod::Benders,
                &exact_settings(),
            )
            .map_err(|e| format!("benders: {e}"))?
            .ok_or_else(|| "benders unexpectedly None".to_string())?;

            let c_obj = lambda * coupled.expected_value + (1.0 - lambda) * coupled.cvar;
            let b_obj = lambda * benders.expected_value + (1.0 - lambda) * benders.cvar;
            let tol = 1e-7 * c_obj.abs().max(1.0);
            if (c_obj - b_obj).abs() > tol {
                return Err(format!("coupled ({c_obj}) != benders ({b_obj})"));
            }
            if coupled.cvar > coupled.expected_value + 1e-9 * coupled.expected_value.abs().max(1.0)
            {
                return Err(format!(
                    "coupled CVaR {} > EV {}",
                    coupled.cvar, coupled.expected_value
                ));
            }
            for (tag, sel) in [("coupled", &coupled), ("benders", &benders)] {
                let rep = &sel.selection.report;
                if rep.incumbent.is_none() || !rep.bound.is_finite() || rep.gap_rel.is_nan() {
                    return Err(format!("{tag} report has invalid fields: {rep:?}"));
                }
            }

            // 3. Regression for Fix 1: near-infeasible tolerance band on min_cvar.
            let best_tail =
                solve_cvar_selection(&p, 0.0, alpha, None, CvarMethod::Benders, &exact_settings())
                    .map_err(|e| format!("best_tail: {e}"))?
                    .ok_or_else(|| "best_tail unexpectedly None".to_string())?;

            // Strictly impossible min_cvar -> both Coupled and Benders return None.
            let unit = values
                .iter()
                .chain(costs.values())
                .fold(0.0_f64, |a, &b| a.max(b.abs()))
                .max(1.0);
            let impossible = best_tail.cvar + 5.0 * unit;
            for method in [CvarMethod::Coupled, CvarMethod::Benders] {
                if let Some(got) = solve_cvar_selection(
                    &p,
                    0.5,
                    alpha,
                    Some(impossible),
                    method,
                    &exact_settings(),
                )
                .map_err(|e| format!("impossible {method:?}: {e}"))?
                {
                    return Err(format!(
                        "{method:?} returned Some for impossible min_cvar={impossible}: {:?}",
                        got.selection.report
                    ));
                }
            }

            // Near-infeasible band: best_tail.cvar + 5e-10 * unit (between 0 and TOL=1e-9).
            // Previously Benders seeded x0 with cv0 >= e - TOL, master returned Infeasible on
            // round 1, and Benders returned Optimal with bound=+inf and gap_rel=NaN!
            let near_infeasible = best_tail.cvar + 5e-10 * unit;
            if let Some(got) = solve_cvar_selection(
                &p,
                0.5,
                alpha,
                Some(near_infeasible),
                CvarMethod::Benders,
                &exact_settings(),
            )
            .map_err(|e| format!("near_infeasible benders: {e}"))?
            {
                let rep = &got.selection.report;
                if !rep.bound.is_finite() || rep.gap_rel.is_nan() {
                    return Err(format!(
                        "near-infeasible Benders produced non-finite bound or NaN gap_rel: {rep:?}"
                    ));
                }
                if got.cvar < near_infeasible - 1e-8 * unit {
                    return Err(format!(
                        "near-infeasible Benders returned cvar={} < min_cvar={near_infeasible}",
                        got.cvar
                    ));
                }
            }

            // 4. Regression for Fix 1: Coupled fallback when min_cvar is None and solver stops early.
            let tight = MipSettings {
                node_limit: Some(1),
                time_limit_s: 1e-9,
                ..MipSettings::default()
            };
            if let Some(fb) =
                solve_cvar_selection(&p, lambda, alpha, None, CvarMethod::Coupled, &tight)
                    .map_err(|e| format!("tight coupled: {e}"))?
            {
                let rep = &fb.selection.report;
                if rep.incumbent.is_none() || rep.gap_rel.is_nan() {
                    return Err(format!(
                        "coupled fallback left incumbent=None or gap_rel=NaN: {rep:?}"
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn inv_stope_risk_profile_stopes_sum_to_levels_and_layout() {
    run_property(
        "stope_risk_profile_conservation",
        0x5709_E004_0000_0004,
        16,
        |rng, _trial| {
            let (nx, ny, nz) = (8u32, 6u32, 6u32);
            let grid = BlockGrid::regular(
                [0.0, 0.0, 0.0],
                [4.0, 4.0, 5.0],
                [nx, ny, nz],
                [0.0, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .map_err(|e| format!("grid: {e}"))?;
            let n = grid.n_blocks();
            let s = rng.usize_range(3, 6);
            let spec = GridSpec::from_block_grid(&grid, None);
            let fw =
                StopeFramework::planar(spec, [4.0, 4.0, 5.0], 0.0, 85.0, 4.0, 10.0, 2.0, 4, 2, 10)
                    .map_err(|e| format!("fw: {e}"))?;
            let rules = StopeRules::new(
                (4.0, 8.0),
                (2.0, 8.0),
                (0.5, 0.5, 0.0, 0.0),
                0.5,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                None,
                None,
                None,
                None,
                None,
            )
            .map_err(|e| format!("rules: {e}"))?;
            let econ = make_econ(60.0, 20.0, 25.0);

            let mut density = vec![0.0; n * s];
            let mut grades = vec![0.0; n * s];
            for b in 0..n {
                let (ix, _, _) = grid.ijk_of_node(b);
                for k in 0..s {
                    density[b * s + k] = rng.f64_range(2.5, 3.0);
                    grades[b * s + k] = if (2..=5).contains(&ix) {
                        rng.f64_range(1.2, 5.0)
                    } else {
                        rng.f64_range(0.0, 0.4)
                    };
                }
            }
            let mean_rho: Vec<f64> = (0..n)
                .map(|b| density[b * s..(b + 1) * s].iter().sum::<f64>() / s as f64)
                .collect();
            let mean_au: Vec<f64> = (0..n)
                .map(|b| grades[b * s..(b + 1) * s].iter().sum::<f64>() / s as f64)
                .collect();
            let mut gmap = BTreeMap::new();
            gmap.insert("au".to_string(), mean_au);

            let pool = generate_stope_candidates(&fw, &rules, &econ, &mean_rho, &gmap, None, None)
                .map_err(|e| format!("pool: {e}"))?;
            let pillars = PillarRules::new(PillarMode::Pillar, 2.0, 2.0, 0.0)
                .map_err(|e| format!("pillars: {e}"))?;
            let graph = build_pillar_conflicts(&fw, &rules, &pool, &pillars)
                .map_err(|e| format!("graph: {e}"))?;
            let real = Realisations {
                density: &density,
                grades: &grades,
                n_scenarios: s,
                domain: None,
                test_domains: false,
            };
            let costs = BTreeMap::from([(0, 1_000.0), (1, 1_500.0)]);
            let recourse = if rng.bool() {
                Recourse::AlwaysMill
            } else {
                Recourse::BestDestination
            };
            let opts = CvarOptions {
                alpha: 0.25,
                recourse,
                ..CvarOptions::default()
            };
            let layout = select_and_evaluate_cvar(
                &fw,
                &rules,
                &pool,
                &graph,
                &econ,
                &real,
                &costs,
                &opts,
                &exact_settings(),
                None,
                0.0,
            )
            .map_err(|e| format!("select_and_evaluate_cvar: {e}"))?;
            if layout.by_stope.is_empty() {
                return Ok(());
            }

            let prof = stope_risk_profile(&[&layout], &econ, &real, recourse, &[0.1, 0.5, 0.9])
                .map_err(|e| format!("stope_risk_profile: {e}"))?;
            let levels = col_i32(&prof.level_summary, "level");
            let stope_levels = col_i32(&prof.stope_summary, "level");

            for name in [
                "diluted_tonnes",
                "diluted_metal",
                "milled_tonnes",
                "milled_metal",
                "value",
            ] {
                let whole = col_f64(&prof.by_realisation, name);
                let by_level = col_f64(&prof.level_by_realisation, name);
                let by_stope = col_f64(&prof.stope_by_realisation, name);
                for k in 0..s {
                    let level_sum: f64 = (0..levels.len()).map(|row| by_level[row * s + k]).sum();
                    let tol = 1e-8 * whole[k].abs().max(1.0);
                    if (level_sum - whole[k]).abs() > tol {
                        return Err(format!(
                            "{name} real {k}: level sum {level_sum} != layout {}",
                            whole[k]
                        ));
                    }
                    for (row, &lv) in levels.iter().enumerate() {
                        let mut stope_sum: f64 = (0..stope_levels.len())
                            .filter(|&i| stope_levels[i] == lv)
                            .map(|i| by_stope[i * s + k])
                            .sum();
                        if name == "value" {
                            stope_sum -= layout.by_level[row].opening_cost;
                        }
                        let lv_val = by_level[row * s + k];
                        if (stope_sum - lv_val).abs() > 1e-8 * lv_val.abs().max(1.0) {
                            return Err(format!(
                                "{name} level {lv} real {k}: stope sum {stope_sum} != level {lv_val}"
                            ));
                        }
                    }
                }
            }
            Ok(())
        },
    );
}
