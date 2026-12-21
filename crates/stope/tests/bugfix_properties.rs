//! Property-based regression tests for historical bugfixes in `mineplanning-stope`.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{BlockGrid, Destination, DestinationKind, EconomicModel, Severity};
use mineplanning_solver::MipSettings;
use mineplanning_stope::conflict::{
    ConflictGraph, PillarMode, PillarRules, build_pillar_conflicts,
};
use mineplanning_stope::framework::{GridSpec, StopeFramework};
use mineplanning_stope::reserves::{
    BlockAttributes, CvarOptions, Realisations, Recourse, exact_block_fractions,
    select_and_evaluate, select_and_evaluate_cvar,
};
use mineplanning_stope::rules::{ObjectiveMode, RejectReason, StopeRules};
use mineplanning_stope::section_dp::{StopeCandidate, StopeCandidatePool, union_stope_pools};
use mineplanning_stope::select::CvarMethod;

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

fn make_econ(price: f64, mining_cost: f64, processing_cost: f64) -> EconomicModel {
    let process = Destination::new(
        "mill".into(),
        DestinationKind::Process,
        Some("au".into()),
        price,
        0.0,
        1.0,
        1.0,
        mining_cost,
        processing_cost,
        0.0,
        None,
    )
    .expect("valid process destination");
    EconomicModel::new(vec![process]).expect("valid economic model")
}

fn make_candidate(
    id: u32,
    level: i32,
    u_start_idx: u32,
    u_end_idx: u32,
    w_fw: f64,
    w_hw: f64,
    value: f64,
    reject_reasons: Vec<RejectReason>,
) -> StopeCandidate {
    let n_sec = (u_end_idx - u_start_idx) as usize;
    StopeCandidate {
        id,
        level,
        u_start_idx,
        u_end_idx,
        walls: vec![(w_fw, w_hw); n_sec],
        true_widths: vec![w_hw - w_fw; n_sec],
        designed_tonnes: 100.0,
        skin_tonnes: 0.0,
        diluted_tonnes: 100.0,
        designed_metal: 100.0,
        skin_metal: 0.0,
        diluted_metal: 100.0,
        diluted_grade: 1.0,
        value,
        lattice_bound_loss: 0.0,
        reject_reasons,
    }
}

fn make_planar_framework(
    nx: u32,
    ny: u32,
    nz: u32,
    dx: f64,
    dy: f64,
    dz: f64,
    dip_deg: f64,
) -> (BlockGrid, StopeFramework) {
    let grid = BlockGrid::regular([0.0; 3], [dx, dy, dz], [nx, ny, nz], [0.0; 3], None, None)
        .expect("valid grid");
    let spec = GridSpec::from_block_grid(&grid, None);
    let fw = StopeFramework::planar(
        spec,
        [0.0, 0.0, 0.0],
        0.0,
        dip_deg,
        dx,
        dz,
        dy / 2.0,
        nx,
        nz,
        ny * 2,
    )
    .expect("valid planar framework");
    (grid, fw)
}

/// Independent BFS bipartiteness check on an undirected graph.
fn is_bipartite(nodes: &[u32], edges: &[(u32, u32)]) -> bool {
    let mut adj: HashMap<u32, Vec<u32>> = nodes.iter().map(|&u| (u, Vec::new())).collect();
    for &(a, b) in edges {
        if a == b {
            return false;
        }
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut colour: HashMap<u32, bool> = HashMap::new();
    for &start in nodes {
        if colour.contains_key(&start) {
            continue;
        }
        colour.insert(start, true);
        let mut q = VecDeque::from([start]);
        while let Some(u) = q.pop_front() {
            let cu = colour[&u];
            for &v in &adj[&u] {
                match colour.get(&v) {
                    None => {
                        colour.insert(v, !cu);
                        q.push_back(v);
                    }
                    Some(&cv) if cv == cu => return false,
                    _ => {}
                }
            }
        }
    }
    true
}

/// Commit `277b6dd` - `fix(stope): apply cut-off and waste rules per realisation in probability_target`.
///
/// Verifies over 64 randomized trials that `select_and_evaluate_cvar` rejects a candidate
/// with `ProbabilityTargetFailed` if and only if the exact fraction of realisations meeting
/// ALL THREE of `value > 0`, `diluted_grade >= cutoff_grade - 1e-12`, and (when declared)
/// `waste_tonnes / diluted_tonnes <= max_waste_fraction + 1e-12` is strictly below
/// `probability_target`, including cases where `value > 0` holds in every realisation.
#[test]
fn prop_277b6dd_probability_target_enforces_cutoff_and_waste_per_realisation() {
    let mut positive_value_rule_rejections = 0usize;

    run_property(
        "277b6dd_cutoff_and_waste_per_realisation",
        0x277B_6DD0_0000_0001,
        64,
        |rng, _trial| {
            let nx = rng.usize_range(6, 10) as u32;
            let ny = rng.usize_range(4, 6) as u32;
            let nz = rng.usize_range(2, 3) as u32;
            let dx = rng.f64_range(4.0, 6.0);
            let dy = rng.f64_range(4.0, 6.0);
            let dz = rng.f64_range(8.0, 12.0);
            let (grid, fw) = make_planar_framework(nx, ny, nz, dx, dy, dz, 90.0);
            let n = grid.n_blocks();
            let cell = grid.cell_volume();

            let s = rng.usize_range(4, 10);
            let cutoff_grade = rng.f64_range(1.2, 3.0);
            let max_waste_fraction = if rng.bool() {
                Some(rng.f64_range(0.15, 0.70))
            } else {
                None
            };
            // High metal price and tiny mining/processing cost so break-even grade is 0.01,
            // far below cutoff_grade: candidates routinely have value > 0 in every realisation
            // while failing cutoff_grade or max_waste_fraction in several realisations.
            let price = 200.0;
            let mining_cost = 1.0;
            let processing_cost = 1.0;
            let p_net = price;
            let c_stope = mining_cost + processing_cost;
            let econ = make_econ(price, mining_cost, processing_cost);

            let skin = if rng.bool() { 0.5 } else { 0.0 };
            let rules = StopeRules::new(
                (dx, dx * 4.0),
                (dy * 0.5, dy * 3.0),
                (skin, skin, 0.0, 0.0),
                cutoff_grade,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                max_waste_fraction,
                None,
                None,
                None,
                None,
            )
            .map_err(|e| format!("rules error: {e}"))?;

            // Build 3..=6 candidates comfortably inside the grid.
            let n_cands = rng.usize_range(3, 6);
            let mut candidates = Vec::with_capacity(n_cands);
            for id in 0..n_cands as u32 {
                let level = rng.usize_range(0, (nz - 1) as usize) as i32;
                let u_start = rng.usize_range(0, (nx - 2) as usize) as u32;
                let max_len = ((nx - u_start) as usize).min(3);
                let len = rng.usize_range(1, max_len) as u32;
                let w_fw = dy * rng.usize_range(1, (ny - 2) as usize) as f64;
                let w_hw = w_fw + dy * rng.usize_range(1, 2) as f64;
                let w_hw = w_hw.min((ny - 1) as f64 * dy);
                candidates.push(make_candidate(
                    id,
                    level,
                    u_start,
                    u_start + len,
                    w_fw,
                    w_hw,
                    100.0 + f64::from(id),
                    Vec::new(),
                ));
            }
            let pool = StopeCandidatePool { candidates };
            let pillars = PillarRules::new(PillarMode::Pillar, 1.0, 1.0, 0.0)
                .map_err(|e| format!("pillar rules: {e}"))?;
            let graph = build_pillar_conflicts(&fw, &rules, &pool, &pillars)
                .map_err(|e| format!("conflict graph: {e}"))?;

            // Density: positive rock on all blocks so every candidate has positive tonnage.
            let density: Vec<f64> = (0..n).map(|_| rng.f64_range(2.4, 3.0)).collect();

            // Per-realisation grades: in most trials keep all grades >= 0.2 so value > 0 in
            // every single realisation while fluctuating around cutoff_grade.
            let force_all_positive_value = rng.usize_range(0, 3) != 0;
            let mut scenario_bias = vec![0.0; s];
            for bias in &mut scenario_bias {
                *bias = rng.f64_range(-0.9, 0.9);
            }
            let mut grades = vec![0.0; n * s];
            for b in 0..n {
                for j in 0..s {
                    let g = if force_all_positive_value {
                        // Mix sub-cutoff (still strongly profitable) and above-cutoff blocks.
                        let raw = cutoff_grade + scenario_bias[j] + rng.f64_range(-1.2, 1.2);
                        raw.max(0.25)
                    } else if rng.usize_range(0, 9) == 0 {
                        0.0
                    } else {
                        (cutoff_grade + scenario_bias[j] + rng.f64_range(-1.5, 1.5)).max(0.0)
                    };
                    grades[b * s + j] = g;
                }
            }

            // Pick probability_target in (0, 1] avoiding floating ties with k/s where possible,
            // while also exercising exact 1.0 and boundary fractions.
            let probability_target = match rng.usize_range(0, 3) {
                0 => 1.0,
                1 => {
                    let k = rng.usize_range(1, s);
                    ((k as f64) - 0.5) / (s as f64)
                }
                _ => rng.f64_range(0.05, 1.0),
            };

            // Independent exact oracle per candidate.
            let mut expected_failed = Vec::new();
            for c in &pool.candidates {
                let f = exact_block_fractions(&fw, &rules, c)
                    .map_err(|e| format!("fractions for {}: {e}", c.id))?;
                let mut passed = 0usize;
                let mut all_values_positive = true;
                for j in 0..s {
                    let mut tonnes = 0.0;
                    let mut metal = 0.0;
                    let mut waste = 0.0;
                    for k in 0..f.nodes.len() {
                        let b = f.nodes[k];
                        let rho = density[b];
                        if !(rho > 0.0) {
                            continue;
                        }
                        let t = f.diluted[k] * cell * rho;
                        let g = grades[b * s + j];
                        tonnes += t;
                        metal += t * g;
                        if g < cutoff_grade {
                            waste += t;
                        }
                    }
                    let val = metal * p_net - tonnes * c_stope;
                    let value_ok = val > 0.0;
                    if !value_ok {
                        all_values_positive = false;
                    }
                    let cutoff_ok = tonnes > 0.0 && metal / tonnes >= cutoff_grade - 1e-12;
                    let waste_ok = max_waste_fraction
                        .is_none_or(|mw| tonnes > 0.0 && waste / tonnes <= mw + 1e-12);
                    if value_ok && cutoff_ok && waste_ok {
                        passed += 1;
                    }
                }
                let pass_frac = passed as f64 / s as f64;
                if pass_frac < probability_target {
                    expected_failed.push(c.id);
                    if all_values_positive {
                        positive_value_rule_rejections += 1;
                    }
                }
            }
            expected_failed.sort_unstable();

            let real = Realisations {
                density: &density,
                grades: &grades,
                n_scenarios: s,
                domain: None,
                test_domains: false,
            };
            let opts = CvarOptions {
                lambda_ev: 0.5,
                alpha: 0.25,
                probability_target,
                method: CvarMethod::Coupled,
                recourse: Recourse::AlwaysMill,
            };
            let res = select_and_evaluate_cvar(
                &fw,
                &rules,
                &pool,
                &graph,
                &econ,
                &real,
                &BTreeMap::new(),
                &opts,
                &MipSettings::default(),
                None,
                0.0,
            )
            .map_err(|e| format!("select_and_evaluate_cvar error: {e}"))?;

            if res.probability_failed != expected_failed {
                return Err(format!(
                    "probability_failed mismatch: got {:?}, expected {:?} \
                     (S={s}, cutoff={cutoff_grade:.4}, max_waste={max_waste_fraction:?}, \
                      prob_target={probability_target:.4})",
                    res.probability_failed, expected_failed
                ));
            }
            for id in &expected_failed {
                if res.selection.selected_ids.contains(id) {
                    return Err(format!(
                        "candidate {id} failed probability_target but appeared in selected_ids {:?}",
                        res.selection.selected_ids
                    ));
                }
            }
            Ok(())
        },
    );

    assert!(
        positive_value_rule_rejections >= 20,
        "expected at least 20 rejections where value > 0 in every realisation but cutoff/waste failed; got {positive_value_rule_rejections}"
    );
}

/// Commit `4a99a26` - embedded fix: `select_stopes_cvar` taking per-realisation domains
/// together with `rules.allowed_domains`.
///
/// Verifies over 64 randomized trials with `(N, S)` block-major domains and random non-empty
/// `rules.allowed_domains` subsets that `select_and_evaluate_cvar` counts a realisation as
/// failing whenever any touched rock block has a domain outside `allowed_domains` (or `< 0`).
#[test]
fn prop_4a99a26_per_realisation_domains_with_allowed_domains() {
    let mut domain_caused_rejections = 0usize;

    run_property(
        "4a99a26_per_realisation_allowed_domains",
        0x4A99_A260_0000_0002,
        64,
        |rng, _trial| {
            let nx = rng.usize_range(6, 9) as u32;
            let ny = rng.usize_range(4, 6) as u32;
            let nz = rng.usize_range(2, 3) as u32;
            let (grid, fw) = make_planar_framework(nx, ny, nz, 5.0, 5.0, 10.0, 90.0);
            let n = grid.n_blocks();
            let s = rng.usize_range(4, 10);

            // Random non-empty subset of domain codes {0, 1, 2, 3} as allowed_domains,
            // never allowing all 4 so disallowed domains exist.
            let mask = rng.usize_range(1, 14);
            let allowed: Vec<i32> = (0..4).filter(|&d| (mask & (1 << d)) != 0).collect();

            let cutoff_grade = 1.0;
            let rules = StopeRules::new(
                (5.0, 20.0),
                (2.5, 15.0),
                (0.0, 0.0, 0.0, 0.0),
                cutoff_grade,
                "au".into(),
                1,
                ObjectiveMode::TotalSubjectToCutoff,
                None,
                Some(allowed.clone()),
                None,
                None,
                None,
            )
            .map_err(|e| format!("rules error: {e}"))?;

            let econ = make_econ(100.0, 5.0, 5.0);

            let n_cands = rng.usize_range(3, 6);
            let mut candidates = Vec::with_capacity(n_cands);
            for id in 0..n_cands as u32 {
                let level = rng.usize_range(0, (nz - 1) as usize) as i32;
                let u_start = rng.usize_range(0, (nx - 2) as usize) as u32;
                let len = rng.usize_range(1, ((nx - u_start) as usize).min(2)) as u32;
                let w_fw = 5.0 * rng.usize_range(1, (ny - 2) as usize) as f64;
                let w_hw = w_fw + 5.0;
                candidates.push(make_candidate(
                    id,
                    level,
                    u_start,
                    u_start + len,
                    w_fw,
                    w_hw,
                    500.0 + f64::from(id),
                    Vec::new(),
                ));
            }
            let pool = StopeCandidatePool { candidates };
            let pillars = PillarRules::new(PillarMode::Pillar, 1.0, 1.0, 0.0)
                .map_err(|e| format!("pillars: {e}"))?;
            let graph = build_pillar_conflicts(&fw, &rules, &pool, &pillars)
                .map_err(|e| format!("conflict graph: {e}"))?;

            // Sprinkle occasional air blocks (density 0.0) to verify air blocks are ignored by
            // the domain check while positive-density blocks are checked.
            let mut density = vec![2.7; n];
            for rho in &mut density {
                if rng.usize_range(0, 19) == 0 {
                    *rho = 0.0;
                }
            }
            // High grades everywhere so value > 0 and grade >= cutoff whenever rock > 0;
            // domain membership drives pass/fail.
            let grades = vec![5.0; n * s];

            // Build per-realisation domains (N * S block-major). Pick a fraction of
            // realisations where disallowed domains (including -1) appear on blocks.
            let mut domains = vec![0i32; n * s];
            let disallowed_pool: Vec<i32> = (-1..4).filter(|d| !allowed.contains(d)).collect();
            for j in 0..s {
                let contaminate_prob_pct = rng.usize_range(0, 40);
                for b in 0..n {
                    let dom = if rng.usize_range(0, 99) < contaminate_prob_pct {
                        disallowed_pool[rng.usize_range(0, disallowed_pool.len() - 1)]
                    } else {
                        allowed[rng.usize_range(0, allowed.len() - 1)]
                    };
                    domains[b * s + j] = dom;
                }
            }

            let probability_target = rng.f64_range(0.15, 1.0);
            let cell = grid.cell_volume();
            let mut expected_failed = Vec::new();
            for c in &pool.candidates {
                let f =
                    exact_block_fractions(&fw, &rules, c).map_err(|e| format!("fractions: {e}"))?;
                let mut passed = 0usize;
                let mut econ_only_passed = 0usize;
                for j in 0..s {
                    let mut tonnes = 0.0;
                    let mut metal = 0.0;
                    let mut bad_dom = false;
                    for k in 0..f.nodes.len() {
                        let b = f.nodes[k];
                        let rho = density[b];
                        if !(rho > 0.0) {
                            continue;
                        }
                        let t = f.diluted[k] * cell * rho;
                        tonnes += t;
                        metal += t * grades[b * s + j];
                        let d = domains[b * s + j];
                        if d < 0 || !allowed.contains(&d) {
                            bad_dom = true;
                        }
                    }
                    let val = metal * 100.0 - tonnes * 10.0;
                    let econ_ok =
                        val > 0.0 && tonnes > 0.0 && metal / tonnes >= cutoff_grade - 1e-12;
                    if econ_ok {
                        econ_only_passed += 1;
                    }
                    if econ_ok && !bad_dom {
                        passed += 1;
                    }
                }
                if (passed as f64 / s as f64) < probability_target {
                    expected_failed.push(c.id);
                    if (econ_only_passed as f64 / s as f64) >= probability_target {
                        domain_caused_rejections += 1;
                    }
                }
            }
            expected_failed.sort_unstable();

            let real = Realisations {
                density: &density,
                grades: &grades,
                n_scenarios: s,
                domain: Some(&domains),
                test_domains: true,
            };
            let opts = CvarOptions {
                lambda_ev: 0.5,
                alpha: 0.25,
                probability_target,
                method: CvarMethod::Coupled,
                recourse: Recourse::AlwaysMill,
            };
            let res = select_and_evaluate_cvar(
                &fw,
                &rules,
                &pool,
                &graph,
                &econ,
                &real,
                &BTreeMap::new(),
                &opts,
                &MipSettings::default(),
                None,
                0.0,
            )
            .map_err(|e| format!("select_and_evaluate_cvar failed: {e}"))?;

            if res.probability_failed != expected_failed {
                return Err(format!(
                    "probability_failed mismatch: got {:?}, expected {:?} \
                     (allowed={allowed:?}, S={s}, prob_target={probability_target:.4})",
                    res.probability_failed, expected_failed
                ));
            }
            for id in &expected_failed {
                if res.selection.selected_ids.contains(id) {
                    return Err(format!(
                        "domain-failed candidate {id} was selected: {:?}",
                        res.selection.selected_ids
                    ));
                }
            }
            let stope_tonnes: f64 = res.by_stope.iter().map(|r| r.diluted_tonnes).sum();
            let domain_tonnes: f64 = res.by_domain.iter().map(|r| r.diluted_tonnes).sum();
            if (stope_tonnes - domain_tonnes).abs() > 1e-6 * stope_tonnes.max(1.0) {
                return Err(format!(
                    "by_domain diluted tonnes ({domain_tonnes}) != by_stope ({stope_tonnes})"
                ));
            }
            Ok(())
        },
    );

    assert!(
        domain_caused_rejections >= 25,
        "expected at least 25 domain-caused rejections across 64 trials; got {domain_caused_rejections}"
    );
}

/// Commit `63a50af` - odd-cycle findings in `PillarMode::Fill`.
///
/// Verifies over 100 randomized trials (50 geometric `build_pillar_conflicts` fill layouts +
/// 50 randomized fill-mode touching graphs) that `select_and_evaluate` emits an `Error`
/// finding mentioning an odd cycle if and only if the selected touching subgraph is
/// non-bipartite, and produces a valid 2-colouring (`is_primary`) if and only if bipartite.
#[test]
fn prop_63a50af_fill_mode_odd_cycle_findings_and_two_colouring() {
    let mut bipartite_count = 0usize;
    let mut non_bipartite_count = 0usize;

    let (grid, fw) = make_planar_framework(12, 4, 4, 4.0, 4.0, 10.0, 90.0);
    let n = grid.n_blocks();
    let density = vec![2.7; n];
    let grade = vec![4.0; n];
    let blocks = BlockAttributes {
        density: &density,
        grade: &grade,
        domain: None,
    };
    let econ = make_econ(50.0, 5.0, 5.0);
    let rules = StopeRules::new(
        (4.0, 16.0),
        (2.0, 12.0),
        (0.0, 0.0, 0.0, 0.0),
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
    .expect("valid rules");
    let pillars = PillarRules::new(PillarMode::Fill, 0.0, 0.0, 0.0).expect("valid fill pillars");

    run_property(
        "63a50af_fill_odd_cycles",
        0x63A5_0AF0_0000_0003,
        100,
        |rng, trial| {
            let (pool, graph) = if trial < 50 {
                // Geometric fill layouts through `build_pillar_conflicts`.
                let mut candidates = Vec::new();
                let mut id = 0u32;
                let make_bipartite_geo = trial % 2 == 0;
                if make_bipartite_geo {
                    // Single-level chain or gapped multi-level columns: guaranteed bipartite.
                    if rng.bool() {
                        let lvl = rng.usize_range(0, 3) as i32;
                        let mut u = 0u32;
                        while u + 2 <= 12 {
                            if rng.usize_range(0, 4) != 0 {
                                candidates.push(make_candidate(
                                    id,
                                    lvl,
                                    u,
                                    u + 2,
                                    4.0,
                                    8.0,
                                    10.0 + f64::from(id),
                                    Vec::new(),
                                ));
                                id += 1;
                            }
                            u += 2;
                        }
                    } else {
                        // Gapped vertical columns at u=[0,2), [4,6), [8,10): no horizontal
                        // or diagonal touching, only vertical paths -> bipartite.
                        for &u in &[0u32, 4, 8] {
                            for lvl in 0..4i32 {
                                if rng.usize_range(0, 3) != 0 {
                                    candidates.push(make_candidate(
                                        id,
                                        lvl,
                                        u,
                                        u + 2,
                                        4.0,
                                        8.0,
                                        10.0 + f64::from(id),
                                        Vec::new(),
                                    ));
                                    id += 1;
                                }
                            }
                        }
                    }
                } else {
                    // Staggered brick-wall across adjacent levels -> geometric odd cycles!
                    let base_lvl = rng.usize_range(0, 2) as i32;
                    let start_u = rng.usize_range(0, 4) as u32;
                    // Guaranteed K_3 triangle: (base_lvl, [s, s+2)), (base_lvl, [s+2, s+4)),
                    // (base_lvl+1, [s+1, s+3)).
                    candidates.push(make_candidate(
                        id,
                        base_lvl,
                        start_u,
                        start_u + 2,
                        4.0,
                        8.0,
                        50.0,
                        Vec::new(),
                    ));
                    id += 1;
                    candidates.push(make_candidate(
                        id,
                        base_lvl,
                        start_u + 2,
                        start_u + 4,
                        4.0,
                        8.0,
                        50.0,
                        Vec::new(),
                    ));
                    id += 1;
                    candidates.push(make_candidate(
                        id,
                        base_lvl + 1,
                        start_u + 1,
                        start_u + 3,
                        4.0,
                        8.0,
                        50.0,
                        Vec::new(),
                    ));
                    id += 1;
                    // Add optional extra non-overlapping bricks on base_lvl and base_lvl+1.
                    if start_u + 6 <= 12 && rng.bool() {
                        candidates.push(make_candidate(
                            id,
                            base_lvl,
                            start_u + 4,
                            start_u + 6,
                            4.0,
                            8.0,
                            20.0,
                            Vec::new(),
                        ));
                        id += 1;
                    }
                    if start_u + 5 <= 12 && rng.bool() {
                        candidates.push(make_candidate(
                            id,
                            base_lvl + 1,
                            start_u + 3,
                            start_u + 5,
                            4.0,
                            8.0,
                            20.0,
                            Vec::new(),
                        ));
                    }
                }
                if candidates.is_empty() {
                    candidates.push(make_candidate(0, 0, 0, 2, 4.0, 8.0, 20.0, Vec::new()));
                }
                let pool = StopeCandidatePool { candidates };
                let graph = build_pillar_conflicts(&fw, &rules, &pool, &pillars)
                    .map_err(|e| format!("build_pillar_conflicts: {e}"))?;
                (pool, graph)
            } else {
                // General randomized fill-mode touching graphs (both bipartite and odd cycles
                // of length 3, 5, or 7, plus optional random conflicts).
                let m = rng.usize_range(3, 10);
                let mut candidates = Vec::with_capacity(m);
                for id in 0..m as u32 {
                    let level = (id / 3) as i32;
                    let slot = id % 3;
                    candidates.push(make_candidate(
                        id,
                        level,
                        slot * 4,
                        slot * 4 + 2,
                        4.0,
                        8.0,
                        20.0 + rng.f64_range(1.0, 30.0),
                        Vec::new(),
                    ));
                }
                let mut touch_set: BTreeSet<(u32, u32)> = BTreeSet::new();
                let want_bipartite = trial % 2 == 0;
                if want_bipartite {
                    let part: Vec<bool> = (0..m).map(|_| rng.bool()).collect();
                    for i in 0..m {
                        for j in (i + 1)..m {
                            if part[i] != part[j] && rng.usize_range(0, 2) == 0 {
                                touch_set.insert((i as u32, j as u32));
                            }
                        }
                    }
                } else {
                    // Plant an odd cycle of length 3, 5, or 7 (within m).
                    let max_odd = if m >= 7 {
                        7
                    } else if m >= 5 {
                        5
                    } else {
                        3
                    };
                    let cycle_len = match rng.usize_range(0, 2) {
                        0 => 3,
                        1 => 5.min(max_odd),
                        _ => max_odd,
                    };
                    let mut perm: Vec<u32> = (0..m as u32).collect();
                    for i in (1..m).rev() {
                        let j = rng.usize_range(0, i);
                        perm.swap(i, j);
                    }
                    for k in 0..cycle_len {
                        let a = perm[k];
                        let b = perm[(k + 1) % cycle_len];
                        touch_set.insert((a.min(b), a.max(b)));
                    }
                    // Add random extra touching edges.
                    for i in 0..m {
                        for j in (i + 1)..m {
                            if rng.usize_range(0, 4) == 0 {
                                touch_set.insert((i as u32, j as u32));
                            }
                        }
                    }
                }
                let candidate_ids: Vec<u32> = (0..m as u32).collect();
                let graph = ConflictGraph {
                    pillars,
                    candidate_ids,
                    edges: Vec::new(),
                    touching: touch_set.into_iter().collect(),
                    cliques: Vec::new(),
                    n_components: m,
                };
                (StopeCandidatePool { candidates }, graph)
            };

            let res = select_and_evaluate(
                &fw,
                &rules,
                &pool,
                &graph,
                &econ,
                &blocks,
                &BTreeMap::new(),
                &MipSettings::default(),
                None,
                0.0,
            )
            .map_err(|e| format!("select_and_evaluate: {e}"))?;

            let bipartite = is_bipartite(&res.selection.selected_ids, &res.shared_faces);
            let odd_cycle_errors: Vec<&str> = res
                .validation
                .findings
                .iter()
                .filter(|f| {
                    f.severity == Severity::Error && f.message.to_lowercase().contains("odd cycle")
                })
                .map(|f| f.message.as_str())
                .collect();

            if bipartite {
                bipartite_count += 1;
                if !odd_cycle_errors.is_empty() {
                    return Err(format!(
                        "bipartite touching graph emitted odd-cycle error: {odd_cycle_errors:?} \
                         (selected={:?}, shared_faces={:?})",
                        res.selection.selected_ids, res.shared_faces
                    ));
                }
                let has_any_error = res
                    .validation
                    .findings
                    .iter()
                    .any(|f| f.severity == Severity::Error);
                if has_any_error {
                    return Err(format!(
                        "bipartite touching graph emitted unexpected error: {:?}",
                        res.validation.findings
                    ));
                }
                let primary: HashMap<u32, bool> = res
                    .by_stope
                    .iter()
                    .map(|s| (s.stope_id, s.is_primary))
                    .collect();
                for &(a, b) in &res.shared_faces {
                    if primary[&a] == primary[&b] {
                        return Err(format!(
                            "bipartite touching pair ({a}, {b}) got identical is_primary={}",
                            primary[&a]
                        ));
                    }
                }
            } else {
                non_bipartite_count += 1;
                if odd_cycle_errors.is_empty() {
                    return Err(format!(
                        "non-bipartite touching graph emitted NO odd-cycle Error finding \
                         (selected={:?}, shared_faces={:?}, findings={:?})",
                        res.selection.selected_ids, res.shared_faces, res.validation.findings
                    ));
                }
            }
            Ok(())
        },
    );

    assert!(
        bipartite_count >= 40 && non_bipartite_count >= 40,
        "expected balanced bipartite ({bipartite_count}) and non-bipartite ({non_bipartite_count}) trials"
    );
}

/// Commit `63a50af` - `union_stope_pools` deduplication.
///
/// Verifies over 64 randomized trials:
/// 1. Idempotence (`union([U, U]) == U` and `union([P, P]) == union([P])`).
/// 2. Deduplication of identical `(level, u_start_idx, u_end_idx, walls)` candidates.
/// 3. Contiguous IDs `0..M`.
/// 4. First-appearance order preserved, preferring the first viable copy when one exists.
#[test]
fn prop_63a50af_union_stope_pools_deduplication_and_idempotence() {
    type ShapeKey = (i32, u32, u32, Vec<(u64, u64)>);

    let shape_key = |c: &StopeCandidate| -> ShapeKey {
        (
            c.level,
            c.u_start_idx,
            c.u_end_idx,
            c.walls
                .iter()
                .map(|w| (w.0.to_bits(), w.1.to_bits()))
                .collect(),
        )
    };

    run_property(
        "63a50af_union_stope_pools",
        0x63A5_0AF0_0000_0004,
        64,
        |rng, _trial| {
            // Create a small universe of distinct shapes so duplicates occur frequently
            // within and across pools.
            let n_shapes = rng.usize_range(3, 12);
            let mut shapes: Vec<(i32, u32, u32, Vec<(f64, f64)>)> = Vec::with_capacity(n_shapes);
            for _ in 0..n_shapes {
                let level = rng.usize_range(0, 3) as i32;
                let u_start = rng.usize_range(0, 6) as u32;
                let len = rng.usize_range(1, 3) as u32;
                let walls: Vec<(f64, f64)> = (0..len)
                    .map(|_| {
                        let fw = (rng.usize_range(0, 6) as f64) * 2.0;
                        let hw = fw + (rng.usize_range(1, 4) as f64) * 2.0;
                        (fw, hw)
                    })
                    .collect();
                shapes.push((level, u_start, u_start + len, walls));
            }

            let n_pools = rng.usize_range(1, 5);
            let mut pools: Vec<StopeCandidatePool> = Vec::with_capacity(n_pools);
            let mut next_raw_id = 100u32;
            for _ in 0..n_pools {
                let len = rng.usize_range(0, 14);
                let mut candidates = Vec::with_capacity(len);
                for _ in 0..len {
                    let (level, u_start, u_end, ref walls) =
                        shapes[rng.usize_range(0, n_shapes - 1)];
                    let viable = rng.bool();
                    let reject_reasons = if viable {
                        Vec::new()
                    } else {
                        vec![if rng.bool() {
                            RejectReason::BelowCutoff
                        } else {
                            RejectReason::NonPositiveValue
                        }]
                    };
                    let mut c = make_candidate(
                        next_raw_id,
                        level,
                        u_start,
                        u_end,
                        walls[0].0,
                        walls[0].1,
                        rng.f64_range(-50.0, 500.0),
                        reject_reasons,
                    );
                    c.walls = walls.clone();
                    c.true_widths = walls.iter().map(|w| w.1 - w.0).collect();
                    candidates.push(c);
                    next_raw_id += 1;
                }
                pools.push(StopeCandidatePool { candidates });
            }

            let refs: Vec<&StopeCandidatePool> = pools.iter().collect();
            let merged = union_stope_pools(&refs);

            // 1. Contiguous IDs 0..M.
            let ids: Vec<u32> = merged.candidates.iter().map(|c| c.id).collect();
            let expected_ids: Vec<u32> = (0..merged.candidates.len() as u32).collect();
            if ids != expected_ids {
                return Err(format!(
                    "IDs not contiguous 0..M: got {ids:?}, expected {expected_ids:?}"
                ));
            }

            // 2. Independent oracle for deduplication, first-appearance order, and viability
            //    preference.
            let mut order: Vec<ShapeKey> = Vec::new();
            let mut chosen: BTreeMap<ShapeKey, StopeCandidate> = BTreeMap::new();
            for p in &pools {
                for c in &p.candidates {
                    let key = shape_key(c);
                    match chosen.get_mut(&key) {
                        None => {
                            order.push(key.clone());
                            chosen.insert(key, c.clone());
                        }
                        Some(existing) => {
                            if !existing.is_viable() && c.is_viable() {
                                *existing = c.clone();
                            }
                        }
                    }
                }
            }

            let merged_keys: Vec<ShapeKey> = merged.candidates.iter().map(shape_key).collect();
            let unique_keys: BTreeSet<ShapeKey> = merged_keys.iter().cloned().collect();
            if unique_keys.len() != merged_keys.len() {
                return Err("union_stope_pools retained duplicate shapes".into());
            }
            if merged_keys != order {
                return Err(format!(
                    "first-appearance order not preserved: got {} shapes, expected {}",
                    merged_keys.len(),
                    order.len()
                ));
            }
            for (idx, (got, key)) in merged.candidates.iter().zip(&order).enumerate() {
                let mut exp = chosen[key].clone();
                exp.id = idx as u32;
                if *got != exp {
                    return Err(format!(
                        "candidate at index {idx} differed from expected first viable/first copy: \
                         got {got:?}, expected {exp:?}"
                    ));
                }
            }

            // 3. Idempotence: union([merged, merged]) == merged, and for each input pool P,
            //    union([P, P]) == union([P]).
            let merged_twice = union_stope_pools(&[&merged, &merged]);
            if merged_twice != merged {
                return Err("union_stope_pools is not idempotent on merged pool".into());
            }
            for (pi, p) in pools.iter().enumerate() {
                let once = union_stope_pools(&[p]);
                let twice = union_stope_pools(&[p, p]);
                if once != twice {
                    return Err(format!(
                        "union_stope_pools([P_{pi}, P_{pi}]) != union([P_{pi}])"
                    ));
                }
            }
            Ok(())
        },
    );
}
