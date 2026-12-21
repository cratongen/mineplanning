use std::collections::BTreeMap;

use mineplanning_core::{
    AzimuthInterp, BlockGrid, ColumnValues, Destination, DestinationKind, EconomicModel,
    ScenarioAttributes, SlopeSectorRow, SlopeSectorTable, Table, evaluate_economics,
    evaluate_expected_economics, evaluate_realisation_economics, splitmix64_mix,
};
use mineplanning_pit::{
    FrontierOptions, NestedShellsResult, PhaseOrdering, PitRiskFrontier, PrecedenceBuild,
    PushbackRules, RealisationPits, WidthMethod, build_slope_precedence, evaluate_pit_reserves,
    pit_risk_frontier, select_pushbacks, solve_nested_shells, solve_nested_shells_expected,
    solve_realisation_pits, solve_ultimate_pit, solve_ultimate_pit_expected,
};
use mineplanning_solver::{MipSettings, PrecedenceGraph, SelectionRule};

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64_mix(self.state)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn usize_range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_inclusive - lo + 1)
    }

    fn bool(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

fn run_property(seed: u64, trials: usize, mut check: impl FnMut(usize, &mut Rng)) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(trial_seed);
        check(trial, &mut rng);
    }
}

fn make_slope_table(rng: &mut Rng) -> SlopeSectorTable {
    let face = rng.range(60.0, 80.0);
    let bench_h = 10.0;
    let berm = rng.range(3.5, 9.0);
    SlopeSectorTable::new(
        vec![SlopeSectorRow {
            domain: 1,
            azimuth_deg: 0.0,
            face_angle_deg: face,
            bench_height_m: bench_h,
            berm_width_m: berm,
            min_berm_width_m: 1.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        }],
        AzimuthInterp::Cosine,
    )
    .unwrap()
}

fn make_econ(rng: &mut Rng) -> EconomicModel {
    let waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        rng.range(1.5, 4.0),
        0.0,
        rng.range(0.0, 0.03),
        None,
    )
    .unwrap();
    let mill = Destination::new(
        "mill".into(),
        DestinationKind::Process,
        Some("cu".into()),
        rng.range(60.0, 140.0),
        rng.range(0.0, 5.0),
        rng.range(0.7, 0.95),
        0.01,
        rng.range(1.5, 4.0),
        rng.range(8.0, 18.0),
        rng.range(0.0, 0.03),
        None,
    )
    .unwrap();
    let mut dests = vec![waste, mill];
    if rng.bool(0.5) {
        let leach = Destination::new(
            "leach".into(),
            DestinationKind::Process,
            Some("cu".into()),
            rng.range(60.0, 140.0),
            rng.range(0.0, 5.0),
            rng.range(0.35, 0.65),
            0.01,
            rng.range(1.5, 4.0),
            rng.range(2.0, 7.0),
            rng.range(0.0, 0.03),
            None,
        )
        .unwrap();
        dests.push(leach);
    }
    EconomicModel::new(dests).unwrap()
}

fn random_pit_model(
    rng: &mut Rng,
    nx_range: (usize, usize),
    ny_range: (usize, usize),
    nz_range: (usize, usize),
    rich_core: bool,
) -> (
    BlockGrid,
    PrecedenceGraph,
    EconomicModel,
    Vec<f64>,
    BTreeMap<String, Vec<f64>>,
) {
    let nx = rng.usize_range(nx_range.0, nx_range.1) as u32;
    let ny = rng.usize_range(ny_range.0, ny_range.1) as u32;
    let nz = rng.usize_range(nz_range.0, nz_range.1) as u32;
    let grid = BlockGrid::regular(
        [0.0, 0.0, 0.0],
        [10.0, 10.0, 10.0],
        [nx, ny, nz],
        [0.0, 0.0, 0.0],
        None,
        Some("m".into()),
    )
    .unwrap();
    let n = grid.n_blocks();
    let slopes = make_slope_table(rng);
    let density: Vec<f64> = (0..n)
        .map(|i| {
            let (_, _, iz) = grid.ijk_of_node(i);
            if iz == nz - 1 && rng.bool(0.08) {
                0.0
            } else {
                rng.range(2.2, 3.0)
            }
        })
        .collect();
    let domain = vec![1i32; n];
    let graph = build_slope_precedence(
        &grid,
        &domain,
        Some(&density),
        &slopes,
        None,
        &PrecedenceBuild {
            max_bench_span: nz.max(2),
            use_ramp_allowance: false,
            reduce: true,
            memory_budget_bytes: None,
        },
    )
    .unwrap();
    let econ = make_econ(rng);
    let cx = (nx as f64 - 1.0) * 0.5;
    let cy = (ny as f64 - 1.0) * 0.5;
    let cu: Vec<f64> = (0..n)
        .map(|i| {
            let (ix, iy, _) = grid.ijk_of_node(i);
            let d2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
            let boost = if rich_core {
                25.0 * (-d2 / 3.0).exp()
            } else {
                18.0 * (-d2 / 4.0).exp()
            };
            (boost * rng.range(0.3, 1.5) + rng.range(0.0, 4.0)).max(0.0)
        })
        .collect();
    let mut grades = BTreeMap::new();
    grades.insert("cu".into(), cu);
    (grid, graph, econ, density, grades)
}

fn col_f64<'a>(t: &'a Table, name: &str) -> &'a [f64] {
    match &t.columns.iter().find(|c| c.name == name).unwrap().values {
        ColumnValues::F64(v) => v,
        _ => panic!("column {name} is not f64"),
    }
}

fn col_i64<'a>(t: &'a Table, name: &str) -> &'a [i64] {
    match &t.columns.iter().find(|c| c.name == name).unwrap().values {
        ColumnValues::I64(v) => v,
        _ => panic!("column {name} is not i64"),
    }
}

#[test]
fn ultimate_pit_closure_nonnegativity_and_conservation_invariants() {
    run_property(0x0F17_0001, 100, |trial, rng| {
        let (grid, graph, econ, density, grades) =
            random_pit_model(rng, (3, 6), (2, 5), (2, 4), false);
        let rf = rng.range(0.4, 1.6);
        let val = evaluate_economics(&grid, &econ, &density, &grades, Some(rf)).unwrap();
        let pit = solve_ultimate_pit(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            rf,
            SelectionRule::Race,
        )
        .unwrap();

        assert!(graph.is_closed(&pit.mask), "trial {trial} pit not closed");
        assert!(
            pit.total_value >= -1e-9,
            "trial {trial}: negative pit value {}",
            pit.total_value
        );

        let sum_t: f64 = pit
            .mask
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| val.tonnes[i])
            .sum();
        let sum_o: f64 = pit
            .mask
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| val.ore_tonnes[i])
            .sum();
        let sum_v: f64 = pit
            .mask
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| val.value[i])
            .sum();

        assert!((pit.total_tonnes - sum_t).abs() <= 1e-9 * sum_t.abs().max(1.0));
        assert!((pit.ore_tonnes - sum_o).abs() <= 1e-9 * sum_o.abs().max(1.0));
        assert!(
            (pit.ore_tonnes + pit.waste_tonnes - pit.total_tonnes).abs()
                <= 1e-9 * pit.total_tonnes.abs().max(1.0)
        );
        assert!((pit.total_value - sum_v).abs() <= 1e-9 * sum_v.abs().max(1.0));

        let expected_sr = if pit.ore_tonnes > 0.0 {
            pit.waste_tonnes / pit.ore_tonnes
        } else {
            0.0
        };
        assert!((pit.strip_ratio - expected_sr).abs() <= 1e-11 * expected_sr.abs().max(1.0));

        // Cross-check with evaluate_pit_reserves.
        let phases: Vec<i32> = pit.mask.iter().map(|&m| if m { 0 } else { -1 }).collect();
        let res = evaluate_pit_reserves(&grid, &val, &[("cu", grades["cu"].as_slice())], &phases)
            .unwrap();
        let p_rock: f64 = col_f64(&res.by_phase, "rock_tonnes").iter().sum();
        let p_ore: f64 = col_f64(&res.by_phase, "ore_tonnes").iter().sum();
        let p_val: f64 = col_f64(&res.by_phase, "value").iter().sum();
        assert!((p_rock - pit.total_tonnes).abs() <= 1e-9 * pit.total_tonnes.max(1.0));
        assert!((p_ore - pit.ore_tonnes).abs() <= 1e-9 * pit.ore_tonnes.max(1.0));
        assert!((p_val - pit.total_value).abs() <= 1e-9 * pit.total_value.abs().max(1.0));
    });
}

#[test]
fn nested_shells_monotonicity_bijection_and_warm_start_invariants() {
    run_property(0x54E1_0002, 100, |trial, rng| {
        let (grid, graph, econ, density, grades) =
            random_pit_model(rng, (3, 6), (2, 4), (2, 4), false);
        let n = grid.n_blocks();
        let m = rng.usize_range(4, 7);
        let mut rfs = Vec::with_capacity(m);
        let mut cur = rng.range(0.25, 0.5);
        for _ in 0..m {
            rfs.push(cur);
            cur += rng.range(0.1, 0.35);
        }

        let warm_inc = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs),
            true,
            SelectionRule::LowestLabel,
        )
        .unwrap();
        let cold_inc = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs),
            false,
            SelectionRule::LowestLabel,
        )
        .unwrap();

        // warm_start == cold_start
        assert_eq!(
            warm_inc.shell_of_block, cold_inc.shell_of_block,
            "trial {trial}"
        );
        for k in 0..m {
            assert_eq!(
                warm_inc.shells[k].mask, cold_inc.shells[k].mask,
                "trial {trial} shell {k}"
            );
            assert!(
                graph.is_closed(&warm_inc.shells[k].mask),
                "trial {trial} shell {k} not closed"
            );
        }

        // Nested pit monotonicity: RF1 <= RF2 => Pit(RF1) subseteq Pit(RF2).
        for k in 0..(m - 1) {
            let a = &warm_inc.shells[k].mask;
            let b = &warm_inc.shells[k + 1].mask;
            for i in 0..n {
                assert!(
                    !a[i] || b[i],
                    "trial {trial} block {i}: nested monotonicity violated between rf {} and {}",
                    rfs[k],
                    rfs[k + 1]
                );
            }
        }

        // Bijection of shell_of_block with incremental shells (ascending RF).
        for i in 0..n {
            let first = (0..m).find(|&k| warm_inc.shells[k].mask[i]);
            let want = first.map_or(-1, |k| k as i32);
            assert_eq!(
                warm_inc.shell_of_block[i], want,
                "trial {trial} block {i} inc shell_of_block"
            );
        }

        // Descending RF sequence matches reversed ascending shells and warm == cold.
        let rfs_desc: Vec<f64> = rfs.iter().rev().copied().collect();
        let warm_dec = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs_desc),
            true,
            SelectionRule::HighestLabel,
        )
        .unwrap();
        let cold_dec = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs_desc),
            false,
            SelectionRule::HighestLabel,
        )
        .unwrap();
        assert_eq!(warm_dec.shell_of_block, cold_dec.shell_of_block);
        for k in 0..m {
            assert_eq!(warm_dec.shells[k].mask, warm_inc.shells[m - 1 - k].mask);
        }
        for i in 0..n {
            let smallest = (0..m).rev().find(|&k| warm_dec.shells[k].mask[i]);
            let want = smallest.map_or(-1, |k| k as i32);
            assert_eq!(
                warm_dec.shell_of_block[i], want,
                "trial {trial} block {i} dec shell_of_block"
            );
        }

        // JSON round-trip.
        let back = NestedShellsResult::from_json(&warm_inc.to_json().unwrap()).unwrap();
        assert_eq!(back, warm_inc);
    });
}

#[test]
fn nested_shells_expected_monotonicity_invariants() {
    run_property(0x54E2_0003, 64, |trial, rng| {
        let (grid, graph, econ, density, _) = random_pit_model(rng, (3, 5), (2, 3), (2, 3), false);
        let n = grid.n_blocks();
        let s = rng.usize_range(3, 6);
        let cu: Vec<f64> = (0..n * s).map(|_| rng.range(0.0, 20.0)).collect();
        let mut g = BTreeMap::new();
        g.insert("cu".into(), cu);
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: s,
            probabilities: None,
        };
        let rfs = [0.4, 0.7, 1.0, 1.3, 1.6];
        let warm = solve_nested_shells_expected(
            &grid,
            &graph,
            &econ,
            &attrs,
            Some(&rfs),
            true,
            SelectionRule::Race,
        )
        .unwrap();
        let cold = solve_nested_shells_expected(
            &grid,
            &graph,
            &econ,
            &attrs,
            Some(&rfs),
            false,
            SelectionRule::Race,
        )
        .unwrap();
        assert_eq!(warm.shell_of_block, cold.shell_of_block, "trial {trial}");
        for k in 0..(rfs.len() - 1) {
            for i in 0..n {
                assert!(
                    !warm.shells[k].mask[i] || warm.shells[k + 1].mask[i],
                    "trial {trial} block {i} expected nested monotonicity failed"
                );
            }
        }
    });
}

#[test]
fn pushbacks_disjointness_closure_and_reserves_conservation_invariants() {
    run_property(0x9058_0004, 64, |trial, rng| {
        let (grid, graph, econ, density, grades) =
            random_pit_model(rng, (5, 7), (4, 6), (2, 4), true);
        let n = grid.n_blocks();
        let rfs = [0.35, 0.5, 0.65, 0.8, 0.95, 1.1, 1.3];
        let shells = solve_nested_shells(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            Some(&rfs),
            true,
            SelectionRule::Race,
        )
        .unwrap();
        let envelope = &shells.shells.last().unwrap().mask;
        if !envelope.iter().any(|&b| b) {
            return;
        }

        let num_phases = rng.usize_range(2, 4);
        // Half the trials use 10 m (single block width: zero width loss), half use 20 m (deferral possible).
        let width = if trial % 2 == 0 { 10.0 } else { 20.0 };
        let split_components = rng.bool(0.5);
        let rules = PushbackRules::new(
            num_phases,
            10.0,
            width,
            (0.2, 2.0),
            split_components,
            WidthMethod::Morphology,
            MipSettings::default(),
        )
        .unwrap();

        let pb = select_pushbacks(
            &grid,
            &graph,
            &econ,
            &density,
            &grades,
            &rules,
            PhaseOrdering::Shells(&shells),
            1.0,
        )
        .unwrap();

        // Phase disjointness & subset of envelope.
        let mut seen = vec![false; n];
        for p in 0..pb.num_phases {
            let inc = pb.phase_mask(p, false).unwrap();
            let cum = pb.phase_mask(p, true).unwrap();
            assert!(
                graph.is_closed(&cum),
                "trial {trial} cumulative phase {p} is not precedence-closed"
            );
            for i in 0..n {
                if inc[i] {
                    assert!(!seen[i], "trial {trial} block {i} in multiple phases");
                    assert!(envelope[i], "trial {trial} block {i} outside envelope");
                    seen[i] = true;
                }
            }
        }
        if width <= 10.0 {
            // Single-cell disc keeps every block in the envelope.
            assert_eq!(
                seen, *envelope,
                "trial {trial}: width=10 should lose no blocks"
            );
            assert_eq!(pb.width_loss_tonnes, 0.0);
        }

        // Exact mass, metal, and value balance across by_phase, by_bench, by_panel, and valuation.
        let val = evaluate_economics(&grid, &econ, &density, &grades, Some(1.0)).unwrap();
        let mut want_blocks = 0i64;
        let (mut want_rock, mut want_ore, mut want_waste) = (0.0, 0.0, 0.0);
        let (mut want_metal, mut want_rec, mut want_val) = (0.0, 0.0, 0.0);
        let (mut env_rock, mut env_val) = (0.0, 0.0);
        for i in 0..n {
            if envelope[i] {
                env_rock += val.tonnes[i];
                env_val += val.value[i];
            }
            if pb.phase_of_block[i] >= 0 {
                want_blocks += 1;
                want_rock += val.tonnes[i];
                want_ore += val.ore_tonnes[i];
                want_waste += val.tonnes[i] - val.ore_tonnes[i];
                want_metal += val.contained_metal[i];
                want_rec += val.recovered_metal[i];
                want_val += val.value[i];
            }
        }
        assert!(
            (want_rock + pb.width_loss_tonnes - env_rock).abs() <= 1e-8 * env_rock.abs().max(1.0)
        );
        assert!((want_val + pb.width_loss_value - env_val).abs() <= 1e-8 * env_val.abs().max(1.0));

        for (label, tbl) in [
            ("by_phase", &pb.reserves.by_phase),
            ("by_bench", &pb.reserves.by_bench),
            ("by_panel", &pb.reserves.by_panel),
        ] {
            let sum_b: i64 = col_i64(tbl, "blocks").iter().sum();
            let rocks = col_f64(tbl, "rock_tonnes");
            let ores = col_f64(tbl, "ore_tonnes");
            let wastes = col_f64(tbl, "waste_tonnes");
            let metals = col_f64(tbl, "contained_metal");
            let recs = col_f64(tbl, "recovered_metal");
            let vals = col_f64(tbl, "value");

            assert_eq!(sum_b, want_blocks, "trial {trial} {label} blocks");
            for r in 0..tbl.rows() {
                assert!(
                    (ores[r] + wastes[r] - rocks[r]).abs() <= 1e-9 * rocks[r].abs().max(1.0),
                    "trial {trial} {label} row {r}: ore + waste != rock"
                );
            }
            let close = |got: f64, want: f64| (got - want).abs() <= 1e-8 * want.abs().max(1.0);
            assert!(
                close(rocks.iter().sum(), want_rock),
                "trial {trial} {label} rock"
            );
            assert!(
                close(ores.iter().sum(), want_ore),
                "trial {trial} {label} ore"
            );
            assert!(
                close(wastes.iter().sum(), want_waste),
                "trial {trial} {label} waste"
            );
            assert!(
                close(metals.iter().sum(), want_metal),
                "trial {trial} {label} metal"
            );
            assert!(
                close(recs.iter().sum(), want_rec),
                "trial {trial} {label} rec"
            );
            assert!(
                close(vals.iter().sum(), want_val),
                "trial {trial} {label} val"
            );
        }
    });
}

fn section_2d(nx: usize, nz: usize) -> (BlockGrid, PrecedenceGraph) {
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

fn all_section_closures(nx: usize, nz: usize) -> Vec<Vec<bool>> {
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

fn ev_sd(values: &[Vec<f64>], p: &[f64], mask: &[bool], target: Option<f64>) -> (f64, f64) {
    let v: Vec<f64> = values
        .iter()
        .map(|col| (0..mask.len()).filter(|&i| mask[i]).map(|i| col[i]).sum())
        .collect();
    let ev: f64 = v.iter().zip(p).map(|(x, w)| x * w).sum();
    let t = target.unwrap_or(ev);
    let sv: f64 = v
        .iter()
        .zip(p)
        .map(|(x, w)| w * (t - x).max(0.0).powi(2))
        .sum();
    (ev, sv.sqrt())
}

#[test]
fn pit_risk_and_frontier_invariants() {
    let (nx, nz) = (5, 3);
    let (grid, graph) = section_2d(nx, nz);
    let all_closures = all_section_closures(nx, nz);
    let n = grid.n_blocks();

    run_property(0x815C_0005, 64, |trial, rng| {
        let econ = EconomicModel::new(vec![
            Destination::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                0.0,
                0.0,
                1.0,
                1.0,
                2.0,
                0.0,
                0.0,
                None,
            )
            .unwrap(),
            Destination::new(
                "mill".into(),
                DestinationKind::Process,
                Some("au".into()),
                35.0,
                0.0,
                0.9,
                1.0,
                2.0,
                14.0,
                0.0,
                None,
            )
            .unwrap(),
        ])
        .unwrap();

        let s = rng.usize_range(4, 9);
        let raw_p: Vec<f64> = (0..s).map(|_| rng.range(0.2, 2.0)).collect();
        let sum_p: f64 = raw_p.iter().sum();
        let probs: Vec<f64> = raw_p.iter().map(|v| v / sum_p).collect();
        let density = vec![2.5; n];

        // Correlated scenario factors + spatial structure so multiple frontier points occur.
        let factors: Vec<f64> = (0..s).map(|_| rng.range(0.15, 2.0)).collect();
        let mut au = vec![0.0; n * s];
        for i in 0..n {
            let (ix, _, iz) = grid.ijk_of_node(i);
            let base = if ix <= 1 && iz == (nz - 1) as u32 {
                rng.range(0.7, 1.3)
            } else if ix >= 3 && iz == 0 {
                rng.range(1.5, 3.0)
            } else {
                rng.range(0.1, 1.2)
            };
            let volatile = ix >= 2;
            for (k, &f) in factors.iter().enumerate() {
                let scale = if volatile { f } else { rng.range(0.9, 1.1) };
                au[i * s + k] = (base * scale * rng.range(0.7, 1.3)).max(0.0);
            }
        }
        let mut g = BTreeMap::new();
        g.insert("au".into(), au);
        let attrs = ScenarioAttributes {
            density: &density,
            grades: &g,
            n_scenarios: s,
            probabilities: Some(&probs),
        };

        // 1) RealisationPits invariants.
        let rp = solve_realisation_pits(
            &grid,
            &graph,
            &econ,
            &attrs,
            1.0,
            SelectionRule::LowestLabel,
        )
        .unwrap();
        assert_eq!(rp.pits.len(), s);
        for (u, v) in graph
            .arcs()
            .into_iter()
            .map(|a| (a[0] as usize, a[1] as usize))
        {
            assert!(
                rp.mining_probability[u] <= rp.mining_probability[v] + 1e-12,
                "trial {trial}: mining_probability not monotone along arc ({u}, {v}): {} > {}",
                rp.mining_probability[u],
                rp.mining_probability[v]
            );
        }
        let qs = [0.05, 0.2, 0.4, 0.6, 0.8, 1.0];
        let pshells = rp.probability_shells(&qs).unwrap();
        for (j, sh) in pshells.iter().enumerate() {
            assert!(graph.is_closed(sh), "trial {trial}: P_{} not closed", qs[j]);
            if j > 0 {
                for i in 0..n {
                    assert!(
                        !sh[i] || pshells[j - 1][i],
                        "trial {trial}: probability shells not nested at q={} vs {}",
                        qs[j],
                        qs[j - 1]
                    );
                }
            }
        }

        // 2) PitRiskFrontier invariants.
        let ev_pit = solve_ultimate_pit_expected(
            &grid,
            &graph,
            &econ,
            &attrs,
            1.0,
            SelectionRule::LowestLabel,
        )
        .unwrap();
        let real_vals: Vec<Vec<f64>> = (0..s)
            .map(|k| {
                evaluate_realisation_economics(&grid, &econ, &attrs, k, Some(1.0))
                    .unwrap()
                    .value
            })
            .collect();
        let ev_val = evaluate_expected_economics(&grid, &econ, &attrs, Some(1.0)).unwrap();

        let target = if trial % 2 == 0 {
            None
        } else {
            Some(0.5 * ev_pit.total_value)
        };
        let opts = FrontierOptions {
            target,
            alpha: rng.range(0.05, 0.5),
            risk_aversions: Some(vec![0.05, 0.2, 0.5, 1.0, 2.5, 6.0, 20.0]),
            max_iterations: 15,
            warm_start: true,
        };
        let frontier = pit_risk_frontier(
            &grid,
            &graph,
            &econ,
            &attrs,
            1.0,
            SelectionRule::LowestLabel,
            &opts,
        )
        .unwrap();
        assert!(!frontier.points.is_empty());
        assert_eq!(frontier.points[0].pit.mask, ev_pit.mask);
        assert_eq!(frontier.points[0].risk_aversion, 0.0);
        assert_eq!(frontier.points[0].lagrangian_gap, 0.0);

        let scored: Vec<(f64, f64)> = all_closures
            .iter()
            .map(|m| ev_sd(&real_vals, &probs, m, target))
            .collect();
        let tol = 1e-8 * ev_pit.total_value.abs().max(1.0);

        for (k, pt) in frontier.points.iter().enumerate() {
            assert!(
                graph.is_closed(&pt.pit.mask),
                "trial {trial} pt {k} not closed"
            );
            assert!(pt.lagrangian_gap >= 0.0);
            let direct_ev: f64 = (0..n)
                .filter(|&i| pt.pit.mask[i])
                .map(|i| ev_val.value[i])
                .sum();
            assert!((pt.risk.expected_value - direct_ev).abs() <= tol);

            // Lagrangian gap bound: max_{SD(X) <= SD(X_k)} EV(X) <= EV(X_k) + gap_k.
            let best_at_sd = scored
                .iter()
                .filter(|&&(_, sd)| sd <= pt.risk.semi_deviation + tol)
                .map(|&(ev, _)| ev)
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                best_at_sd <= pt.risk.expected_value + pt.lagrangian_gap + tol,
                "trial {trial} pt {k}: best_at_sd={best_at_sd} > ev={} + gap={}",
                pt.risk.expected_value,
                pt.lagrangian_gap
            );

            // Zero-gap Pareto undominatedness.
            if pt.lagrangian_gap <= 1e-9 {
                let dominated = scored.iter().any(|&(ev, sd)| {
                    ev >= pt.risk.expected_value - tol
                        && sd <= pt.risk.semi_deviation + tol
                        && (ev > pt.risk.expected_value + tol || sd < pt.risk.semi_deviation - tol)
                });
                assert!(
                    !dominated,
                    "trial {trial} pt {k}: zero-gap frontier point is Pareto dominated"
                );
            }
        }

        // Strict descending EV & SD and ascending risk_aversion.
        for w in frontier.points.windows(2) {
            assert!(
                w[1].risk.expected_value < w[0].risk.expected_value,
                "trial {trial}: EV not strictly descending"
            );
            assert!(
                w[1].risk.semi_deviation < w[0].risk.semi_deviation,
                "trial {trial}: SD not strictly descending"
            );
            assert!(
                w[1].risk_aversion > w[0].risk_aversion,
                "trial {trial}: risk_aversion not strictly ascending"
            );
        }

        // JSON round-trips.
        assert_eq!(
            RealisationPits::from_json(&rp.to_json().unwrap()).unwrap(),
            rp
        );
        assert_eq!(
            PitRiskFrontier::from_json(&frontier.to_json().unwrap()).unwrap(),
            frontier
        );
    });
}

#[test]
fn pit_json_deserialization_rejects_malformed_inputs() {
    let (grid, graph) = section_2d(3, 2);
    let n = grid.n_blocks();
    let econ = EconomicModel::new(vec![
        Destination::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            1.0,
            1.0,
            2.0,
            0.0,
            0.0,
            None,
        )
        .unwrap(),
        Destination::new(
            "mill".into(),
            DestinationKind::Process,
            Some("au".into()),
            40.0,
            0.0,
            0.9,
            1.0,
            2.0,
            10.0,
            0.0,
            None,
        )
        .unwrap(),
    ])
    .unwrap();
    let density = vec![2.5; n];
    let mut g_single = BTreeMap::new();
    g_single.insert("au".into(), vec![1.5; n]);
    let shells = solve_nested_shells(
        &grid,
        &graph,
        &econ,
        &density,
        &g_single,
        Some(&[0.5, 1.0, 1.5]),
        true,
        SelectionRule::LowestLabel,
    )
    .unwrap();

    // Regression for Fix 4: NestedShellsResult::from_json.
    let base_shells: serde_json::Value = serde_json::from_str(&shells.to_json().unwrap()).unwrap();
    let shell_mutations: Vec<Box<dyn Fn(&mut serde_json::Value)>> = vec![
        // Empty revenue_factors
        Box::new(|v| {
            v["revenue_factors"] = serde_json::json!([]);
            v["shells"] = serde_json::json!([]);
        }),
        // Non-positive revenue_factor
        Box::new(|v| v["revenue_factors"] = serde_json::json!([0.0, 1.0, 1.5])),
        Box::new(|v| v["revenue_factors"] = serde_json::json!([-0.5, 1.0, 1.5])),
        // Non-monotonic revenue_factors
        Box::new(|v| v["revenue_factors"] = serde_json::json!([0.5, 1.5, 1.0])),
        // Duplicate revenue_factors
        Box::new(|v| v["revenue_factors"] = serde_json::json!([0.5, 1.0, 1.0])),
        // Mismatched shell_of_block length
        Box::new(|v| v["shell_of_block"] = serde_json::json!([-1, -1])),
        // Mismatched shell mask length
        Box::new(|v| v["shells"][1]["mask"] = serde_json::json!([true, false])),
    ];
    for (idx, mutate) in shell_mutations.iter().enumerate() {
        let mut v = base_shells.clone();
        mutate(&mut v);
        assert!(
            NestedShellsResult::from_json(&serde_json::to_string(&v).unwrap()).is_err(),
            "NestedShellsResult mutation {idx} should be rejected"
        );
    }

    // Regression for Fix 4: RealisationPits::from_json and PitRiskFrontier::from_json.
    let mut g_scen = BTreeMap::new();
    g_scen.insert("au".into(), [0.5, 2.0].repeat(n));
    let attrs = ScenarioAttributes {
        density: &density,
        grades: &g_scen,
        n_scenarios: 2,
        probabilities: Some(&[0.4, 0.6]),
    };
    let rp = solve_realisation_pits(
        &grid,
        &graph,
        &econ,
        &attrs,
        1.0,
        SelectionRule::LowestLabel,
    )
    .unwrap();
    let base_rp: serde_json::Value = serde_json::from_str(&rp.to_json().unwrap()).unwrap();
    let rp_mutations: Vec<Box<dyn Fn(&mut serde_json::Value)>> = vec![
        // Probabilities don't sum to 1
        Box::new(|v| v["probabilities"] = serde_json::json!([0.5, 0.8])),
        // Negative probability
        Box::new(|v| v["probabilities"] = serde_json::json!([-0.2, 1.2])),
        // Empty probabilities / length mismatch
        Box::new(|v| v["probabilities"] = serde_json::json!([])),
        Box::new(|v| v["probabilities"] = serde_json::json!([1.0])),
    ];
    for (idx, mutate) in rp_mutations.iter().enumerate() {
        let mut v = base_rp.clone();
        mutate(&mut v);
        assert!(
            RealisationPits::from_json(&serde_json::to_string(&v).unwrap()).is_err(),
            "RealisationPits mutation {idx} should be rejected"
        );
    }

    let frontier = pit_risk_frontier(
        &grid,
        &graph,
        &econ,
        &attrs,
        1.0,
        SelectionRule::LowestLabel,
        &FrontierOptions::default(),
    )
    .unwrap();
    let base_fr: serde_json::Value = serde_json::from_str(&frontier.to_json().unwrap()).unwrap();
    let fr_mutations: Vec<Box<dyn Fn(&mut serde_json::Value)>> = vec![
        // Empty probabilities
        Box::new(|v| v["probabilities"] = serde_json::json!([])),
        // Probabilities don't sum to 1
        Box::new(|v| v["probabilities"] = serde_json::json!([0.3, 0.3])),
        // Negative probability
        Box::new(|v| v["probabilities"] = serde_json::json!([-0.5, 1.5])),
        // alpha <= 0 or > 1
        Box::new(|v| v["alpha"] = serde_json::json!(0.0)),
        Box::new(|v| v["alpha"] = serde_json::json!(-0.1)),
        Box::new(|v| v["alpha"] = serde_json::json!(1.5)),
    ];
    for (idx, mutate) in fr_mutations.iter().enumerate() {
        let mut v = base_fr.clone();
        mutate(&mut v);
        assert!(
            PitRiskFrontier::from_json(&serde_json::to_string(&v).unwrap()).is_err(),
            "PitRiskFrontier mutation {idx} should be rejected"
        );
    }
}
