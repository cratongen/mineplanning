use std::collections::BTreeMap;

use mineplanning_core::slope_table::bench_angle_deg;
use mineplanning_core::{
    AzimuthInterp, BlockGrid, Destination, DestinationKind, EconomicModel, ScenarioAttributes,
    SlopeSectorRow, SlopeSectorTable, SubBlocks, evaluate_economics, evaluate_expected_economics,
    evaluate_subblock_economics, is_air_density, splitmix64_mix,
};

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

fn random_grid(rng: &mut Rng) -> BlockGrid {
    let origin = [
        rng.range(-500.0, 500.0),
        rng.range(-500.0, 500.0),
        rng.range(-100.0, 200.0),
    ];
    let size = [
        rng.range(2.0, 25.0),
        rng.range(2.0, 25.0),
        rng.range(2.0, 15.0),
    ];
    let count = [
        rng.usize_range(2, 5) as u32,
        rng.usize_range(2, 5) as u32,
        rng.usize_range(2, 4) as u32,
    ];
    let az = rng.range(0.0, 360.0);
    if rng.bool(0.5) {
        BlockGrid::regular(origin, size, count, [az, 0.0, 0.0], None, Some("m".into())).unwrap()
    } else {
        let total = u64::from(count[0]) * u64::from(count[1]) * u64::from(count[2]);
        let keep_p = if rng.bool(0.5) { 0.7 } else { 0.15 };
        let mut idx: Vec<u64> = (0..total).filter(|_| rng.bool(keep_p)).collect();
        if idx.is_empty() {
            idx.push(0);
        }
        BlockGrid::masked(
            origin,
            size,
            count,
            [az, 0.0, 0.0],
            idx,
            None,
            Some("m".into()),
        )
        .unwrap()
    }
}

fn random_econ(rng: &mut Rng, allow_value_attrs: bool) -> (EconomicModel, Vec<String>) {
    let grade_pool = ["cu", "au"];
    let mut dests = Vec::new();
    let waste_mining = rng.range(0.5, 6.0);
    let mut waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        waste_mining,
        0.0,
        rng.range(0.0, 0.05),
        if rng.bool(0.5) {
            Some(rng.range(-50.0, 300.0))
        } else {
            None
        },
    )
    .unwrap();
    let mut used_cost_attr = false;
    let mut used_rev_attr = false;
    if allow_value_attrs && rng.bool(0.3) {
        waste = waste
            .with_value_attrs(None, Some("extra_cost".into()))
            .unwrap();
        used_cost_attr = true;
    }
    dests.push(waste);

    let n_proc = rng.usize_range(1, 3);
    for p in 0..n_proc {
        let g = grade_pool[p % grade_pool.len()].to_string();
        let selling = rng.range(0.0, 10.0);
        let price = selling + rng.range(10.0, 120.0);
        let recovery = rng.range(0.2, 1.0);
        let grade_scale = rng.range(0.005, 1.0);
        let mining = rng.range(0.5, 7.0);
        let proc_cost = rng.range(1.0, 25.0);
        let depth_cost = rng.range(0.0, 0.08);
        let ref_z = if rng.bool(0.5) {
            Some(rng.range(-50.0, 300.0))
        } else {
            None
        };
        let mut d = Destination::new(
            format!("proc_{p}"),
            DestinationKind::Process,
            Some(g),
            price,
            selling,
            recovery,
            grade_scale,
            mining,
            proc_cost,
            depth_cost,
            ref_z,
        )
        .unwrap();
        if allow_value_attrs {
            let rev = if rng.bool(0.25) {
                used_rev_attr = true;
                Some("extra_rev".into())
            } else {
                None
            };
            let cost = if rng.bool(0.25) {
                used_cost_attr = true;
                Some("extra_cost".into())
            } else {
                None
            };
            if rev.is_some() || cost.is_some() {
                d = d.with_value_attrs(rev, cost).unwrap();
            }
        }
        dests.push(d);
    }

    let mut attrs = vec!["cu".to_string(), "au".to_string()];
    if used_rev_attr {
        attrs.push("extra_rev".to_string());
    }
    if used_cost_attr {
        attrs.push("extra_cost".to_string());
    }
    let econ = EconomicModel::new(dests).unwrap();
    (econ, attrs)
}

fn direct_dest_value(
    dest: &Destination,
    rho: f64,
    volume: f64,
    z: f64,
    default_z: f64,
    lambda: f64,
    grades: &BTreeMap<String, Vec<f64>>,
    i: usize,
) -> f64 {
    let tonnes = rho * volume;
    let z_ref = dest.reference_z.unwrap_or(default_z);
    let cost_extra = dest
        .cost_per_t_attr
        .as_ref()
        .map_or(0.0, |name| grades[name][i]);
    let mining =
        dest.mining_cost_per_t + dest.depth_cost_per_t_m * (z_ref - z).max(0.0) + cost_extra;
    match dest.kind {
        DestinationKind::Waste => -tonnes * mining,
        DestinationKind::Process => {
            let grade = grades[dest.grade_attr.as_ref().unwrap()][i];
            let rev_extra = dest
                .revenue_per_t_attr
                .as_ref()
                .map_or(0.0, |name| grades[name][i]);
            let rev = tonnes
                * (grade * dest.grade_scale)
                * dest.recovery
                * (dest.price - dest.selling_cost)
                + tonnes * rev_extra;
            let cost = tonnes * (mining + dest.processing_cost_per_t);
            lambda * rev - cost
        }
    }
}

#[test]
fn economics_valuation_and_cutoff_invariants() {
    run_property(0xEC01_0001, 120, |trial, rng| {
        let grid = random_grid(rng);
        let (econ, attr_names) = random_econ(rng, true);
        let n = grid.n_blocks();

        let density: Vec<f64> = (0..n)
            .map(|_| {
                let u = rng.unit();
                if u < 0.08 {
                    0.0
                } else if u < 0.14 {
                    f64::NAN
                } else {
                    rng.range(1.5, 3.5)
                }
            })
            .collect();

        let mut grades: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for name in &attr_names {
            let vals: Vec<f64> = (0..n)
                .map(|_| {
                    if name == "extra_cost" {
                        rng.range(-2.0, 5.0)
                    } else {
                        rng.range(0.0, 4.0)
                    }
                })
                .collect();
            grades.insert(name.clone(), vals);
        }

        let rf1 = rng.range(0.3, 1.0);
        let rf2 = rf1 + rng.range(0.0, 1.0);
        let val1 = evaluate_economics(&grid, &econ, &density, &grades, Some(rf1)).unwrap();
        let val2 = evaluate_economics(&grid, &econ, &density, &grades, Some(rf2)).unwrap();

        let vol = grid.cell_volume();
        let default_z = grid.top_centroid_z();

        for i in 0..n {
            // Revenue-factor monotonicity: rf1 <= rf2 => value_i(rf1) <= value_i(rf2).
            let scale = 1.0_f64.max(val1.value[i].abs()).max(val2.value[i].abs());
            assert!(
                val1.value[i] <= val2.value[i] + 1e-10 * scale,
                "trial {trial} block {i}: rf1={rf1} val1={} > rf2={rf2} val2={}",
                val1.value[i],
                val2.value[i]
            );

            for (rf, val) in [(rf1, &val1), (rf2, &val2)] {
                if is_air_density(density[i]) {
                    assert_eq!(val.destination_idx[i], -1);
                    assert_eq!(val.value[i], 0.0);
                    assert_eq!(val.tonnes[i], 0.0);
                    assert_eq!(val.ore_tonnes[i], 0.0);
                    assert_eq!(val.contained_metal[i], 0.0);
                    assert_eq!(val.recovered_metal[i], 0.0);
                } else {
                    let z = grid.centroid_z(grid.ijk_of_node(i).2);
                    let best = econ
                        .destinations()
                        .iter()
                        .map(|d| {
                            direct_dest_value(d, density[i], vol, z, default_z, rf, &grades, i)
                        })
                        .fold(f64::NEG_INFINITY, f64::max);
                    let tol = 1e-10 * best.abs().max(1.0);
                    assert!(
                        (val.value[i] - best).abs() <= tol,
                        "trial {trial} block {i}: routed={} vs max_d={best}",
                        val.value[i]
                    );
                    let idx = val.destination_idx[i] as usize;
                    assert!(idx < econ.destinations().len());
                    let chosen = &econ.destinations()[idx];
                    let chosen_v =
                        direct_dest_value(chosen, density[i], vol, z, default_z, rf, &grades, i);
                    assert!(
                        (val.value[i] - chosen_v).abs() <= tol,
                        "trial {trial} block {i}: val={} vs chosen={chosen_v}",
                        val.value[i]
                    );

                    assert!(val.ore_tonnes[i] >= 0.0 && val.ore_tonnes[i] <= val.tonnes[i] + 1e-12);
                    assert!(
                        val.recovered_metal[i] >= 0.0
                            && val.recovered_metal[i] <= val.contained_metal[i] + 1e-12
                    );
                    if chosen.kind == DestinationKind::Waste {
                        assert_eq!(val.ore_tonnes[i], 0.0);
                        assert_eq!(val.contained_metal[i], 0.0);
                        assert_eq!(val.recovered_metal[i], 0.0);
                    } else {
                        assert!((val.ore_tonnes[i] - val.tonnes[i]).abs() <= 1e-12);
                        assert!(
                            (val.recovered_metal[i] - chosen.recovery * val.contained_metal[i])
                                .abs()
                                <= 1e-11 * val.contained_metal[i].max(1.0)
                        );
                    }
                }
            }
        }

        // Cutoff ordering: marginal_cutoff <= breakeven_cutoff when waste mining cost >= 0.
        let waste_mining = econ.destinations()[0].mining_cost_per_t;
        assert!(waste_mining >= 0.0);
        for d in econ.destinations() {
            if d.kind == DestinationKind::Process && !d.has_value_attrs() {
                if let (Some(m), Some(b)) = (d.marginal_cutoff(), d.breakeven_cutoff()) {
                    assert!(m <= b + 1e-12, "trial {trial}: standalone {m} > {b}");
                }
                if let (Ok(Some(m)), Ok(Some(b))) = (
                    econ.marginal_cutoff(&d.name, Some(rf1)),
                    econ.breakeven_cutoff(&d.name, Some(rf1)),
                ) {
                    assert!(m <= b + 1e-12, "trial {trial}: model {m} > {b}");
                }
            }
        }

        // JSON round-trip.
        let econ_rf = econ.with_revenue_factor(rf1).unwrap();
        let back = EconomicModel::from_json(&econ_rf.to_json().unwrap()).unwrap();
        assert_eq!(back, econ_rf);
    });
}

#[test]
fn economics_expected_value_jensen_inequality() {
    run_property(0xEC02_0002, 100, |trial, rng| {
        let grid = random_grid(rng);
        let (econ, attr_names) = random_econ(rng, true);
        let n = grid.n_blocks();
        let s = rng.usize_range(2, 8);

        let raw_p: Vec<f64> = (0..s).map(|_| rng.range(0.1, 2.0)).collect();
        let sum_p: f64 = raw_p.iter().sum();
        let probs: Vec<f64> = raw_p.iter().map(|v| v / sum_p).collect();

        // Varying density across scenarios.
        let density_scen: Vec<f64> = (0..n * s)
            .map(|_| {
                if rng.bool(0.08) {
                    0.0
                } else {
                    rng.range(1.8, 3.2)
                }
            })
            .collect();
        let mut grades_scen: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for name in &attr_names {
            let vals: Vec<f64> = (0..n * s)
                .map(|_| {
                    if name == "extra_cost" {
                        rng.range(-1.5, 4.0)
                    } else {
                        rng.range(0.0, 5.0)
                    }
                })
                .collect();
            grades_scen.insert(name.clone(), vals);
        }

        let rf = rng.range(0.4, 1.5);
        let attrs = ScenarioAttributes {
            density: &density_scen,
            grades: &grades_scen,
            n_scenarios: s,
            probabilities: Some(&probs),
        };
        let ev = evaluate_expected_economics(&grid, &econ, &attrs, Some(rf)).unwrap();

        let vol = grid.cell_volume();
        let default_z = grid.top_centroid_z();
        for i in 0..n {
            let z = grid.centroid_z(grid.ijk_of_node(i).2);
            let mut max_expected_dest = f64::NEG_INFINITY;
            for d in econ.destinations() {
                let mut exp_fd = 0.0;
                for (k, &pk) in probs.iter().enumerate() {
                    let rho = density_scen[i * s + k];
                    if is_air_density(rho) {
                        continue;
                    }
                    let val_k =
                        direct_dest_value(d, rho, vol, z, default_z, rf, &grades_scen, i * s + k);
                    exp_fd += pk * val_k;
                }
                max_expected_dest = max_expected_dest.max(exp_fd);
            }
            let tol = 1e-9 * max_expected_dest.abs().max(ev.value[i].abs()).max(1.0);
            assert!(
                ev.value[i] + tol >= max_expected_dest,
                "trial {trial} block {i}: E[max f_d]={} < max E[f_d]={max_expected_dest}",
                ev.value[i]
            );
        }

        // Fixed density: E[max_d f_d(g)] >= max_d f_d(E[g]).
        let density_fixed: Vec<f64> = (0..n).map(|_| rng.range(1.8, 3.2)).collect();
        let attrs_fixed = ScenarioAttributes {
            density: &density_fixed,
            grades: &grades_scen,
            n_scenarios: s,
            probabilities: Some(&probs),
        };
        let ev_fixed = evaluate_expected_economics(&grid, &econ, &attrs_fixed, Some(rf)).unwrap();
        let mut mean_grades: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (name, vals) in &grades_scen {
            let means: Vec<f64> = (0..n)
                .map(|i| (0..s).map(|k| probs[k] * vals[i * s + k]).sum())
                .collect();
            mean_grades.insert(name.clone(), means);
        }
        let at_mean =
            evaluate_economics(&grid, &econ, &density_fixed, &mean_grades, Some(rf)).unwrap();
        for i in 0..n {
            let tol = 1e-9 * at_mean.value[i].abs().max(ev_fixed.value[i].abs()).max(1.0);
            assert!(
                ev_fixed.value[i] + tol >= at_mean.value[i],
                "trial {trial} block {i}: E[max f_d]={} < f(E[g])={}",
                ev_fixed.value[i],
                at_mean.value[i]
            );
        }
    });
}

#[test]
fn economic_model_rejects_malformed_destinations_via_new_and_json() {
    let valid_proc = Destination::new(
        "mill".into(),
        DestinationKind::Process,
        Some("cu".into()),
        100.0,
        5.0,
        0.85,
        0.01,
        2.0,
        12.0,
        0.01,
        None,
    )
    .unwrap();
    let valid_model = EconomicModel::new(vec![valid_proc.clone()]).unwrap();
    let base: serde_json::Value = serde_json::from_str(&valid_model.to_json().unwrap()).unwrap();

    // Mutate valid JSON into invalid destination states that previously bypassed validation.
    let mutations: Vec<Box<dyn Fn(&mut serde_json::Value)>> = vec![
        // Process without grade_attr
        Box::new(|v| v["destinations"][0]["grade_attr"] = serde_json::Value::Null),
        // Process with empty grade_attr
        Box::new(|v| v["destinations"][0]["grade_attr"] = serde_json::json!("")),
        // Process with recovery <= 0
        Box::new(|v| v["destinations"][0]["recovery"] = serde_json::json!(0.0)),
        Box::new(|v| v["destinations"][0]["recovery"] = serde_json::json!(-0.2)),
        // Process with recovery > 1
        Box::new(|v| v["destinations"][0]["recovery"] = serde_json::json!(1.2)),
        // Process with grade_scale <= 0
        Box::new(|v| v["destinations"][0]["grade_scale"] = serde_json::json!(0.0)),
        Box::new(|v| v["destinations"][0]["grade_scale"] = serde_json::json!(-1.0)),
        // Empty destination name
        Box::new(|v| v["destinations"][0]["name"] = serde_json::json!("")),
        // Waste with grade_attr
        Box::new(|v| v["destinations"][0]["kind"] = serde_json::json!("waste")),
        // Waste with revenue_per_t_attr
        Box::new(|v| {
            v["destinations"][0]["kind"] = serde_json::json!("waste");
            v["destinations"][0]["grade_attr"] = serde_json::Value::Null;
            v["destinations"][0]["revenue_per_t_attr"] = serde_json::json!("rev");
        }),
        // Non-positive revenue_factor
        Box::new(|v| v["revenue_factor"] = serde_json::json!(0.0)),
        Box::new(|v| v["revenue_factor"] = serde_json::json!(-1.0)),
        // Empty destinations
        Box::new(|v| v["destinations"] = serde_json::json!([])),
    ];

    for (idx, mutate) in mutations.iter().enumerate() {
        let mut v = base.clone();
        mutate(&mut v);
        let text = serde_json::to_string(&v).unwrap();
        assert!(
            EconomicModel::from_json(&text).is_err(),
            "mutation {idx} should have been rejected: {text}"
        );
    }

    // Direct struct-literal mutation (non-finite costs / NaN) rejected by Destination::validate & EconomicModel::new.
    for mut bad in [
        {
            let mut d = valid_proc.clone();
            d.mining_cost_per_t = f64::NAN;
            d
        },
        {
            let mut d = valid_proc.clone();
            d.processing_cost_per_t = f64::INFINITY;
            d
        },
        {
            let mut d = valid_proc.clone();
            d.price = f64::NEG_INFINITY;
            d
        },
        {
            let mut d = valid_proc.clone();
            d.reference_z = Some(f64::NAN);
            d
        },
        {
            let mut d = valid_proc.clone();
            d.grade_attr = None;
            d
        },
        {
            let mut d = valid_proc.clone();
            d.recovery = 0.0;
            d
        },
        {
            let mut d = valid_proc.clone();
            d.grade_scale = -0.5;
            d
        },
        {
            let mut d = valid_proc;
            d.name.clear();
            d
        },
    ] {
        assert!(bad.validate().is_err(), "expected invalid dest: {bad:?}");
        assert!(
            EconomicModel::new(vec![bad.clone()]).is_err(),
            "EconomicModel::new should reject: {bad:?}"
        );
        bad.name = "x".into(); // keep `bad` used cleanly
    }
}

#[test]
fn grid_indexing_and_bench_range_invariants() {
    run_property(0x681D_0003, 100, |trial, rng| {
        let grid = random_grid(rng);
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());

        // Round-trip parent_linear <-> ijk on every parent cell.
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let lin = grid.parent_linear(ix, iy, iz);
                    assert_eq!(
                        grid.ijk(lin),
                        (ix, iy, iz),
                        "trial {trial} cell ({ix}, {iy}, {iz})"
                    );
                }
            }
        }

        // bench_node_range partitions 0..n_blocks contiguously and matches ijk_of_node.
        let mut cursor = 0usize;
        for iz in 0..nz {
            let range = grid.bench_node_range(iz);
            assert_eq!(range.start, cursor, "trial {trial} bench {iz} start");
            assert!(range.end >= range.start);
            for node in range.clone() {
                let (ix, iy, z) = grid.ijk_of_node(node);
                assert_eq!(z, iz, "trial {trial} node {node} bench mismatch");
                assert_eq!(
                    grid.node_at(ix as i32, iy as i32, z as i32),
                    Some(node as u32),
                    "trial {trial} node_at mismatch"
                );
            }
            cursor = range.end;
        }
        assert_eq!(cursor, grid.n_blocks(), "trial {trial} full partition");

        // Out-of-bounds queries return None.
        assert_eq!(grid.node_at(-1, 0, 0), None);
        assert_eq!(grid.node_at(0, -1, 0), None);
        assert_eq!(grid.node_at(0, 0, -1), None);
        assert_eq!(grid.node_at(nx as i32, 0, 0), None);
        assert_eq!(grid.node_at(0, ny as i32, 0), None);
        assert_eq!(grid.node_at(0, 0, nz as i32), None);
    });
}

#[test]
fn subblocks_non_overlapping_and_overlap_rejection_invariants() {
    run_property(0x50B0_0004, 120, |trial, rng| {
        let grid = BlockGrid::regular(
            [
                rng.range(-100.0, 100.0),
                rng.range(-100.0, 100.0),
                rng.range(0.0, 100.0),
            ],
            [
                rng.range(4.0, 20.0),
                rng.range(4.0, 20.0),
                rng.range(4.0, 15.0),
            ],
            [2, 2, 2],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();

        // Valid axis-aligned partition of cell 0 (2x2x2 or random split planes).
        let sx = rng.range(0.15, 0.85);
        let sy = rng.range(0.15, 0.85);
        let sz = rng.range(0.15, 0.85);
        let xs = [(0.0, sx), (sx, 1.0)];
        let ys = [(0.0, sy), (sy, 1.0)];
        let zs = [(0.0, sz), (sz, 1.0)];
        let mut parent = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for &(x0, x1) in &xs {
            for &(y0, y1) in &ys {
                for &(z0, z1) in &zs {
                    parent.push(0);
                    lo.push([x0, y0, z0]);
                    hi.push([x1, y1, z1]);
                }
            }
        }
        let subs = SubBlocks::new(&grid, parent, lo, hi).unwrap();
        let total_vol: f64 = (0..subs.len()).map(|i| subs.volume(&grid, i)).sum();
        assert!(
            (total_vol - grid.cell_volume()).abs() <= 1e-10 * grid.cell_volume(),
            "trial {trial}: vol {total_vol} vs {}",
            grid.cell_volume()
        );
        for i in 0..subs.len() {
            let cz = subs.centroid_z(&grid, i);
            assert!(cz >= grid.origin[2] && cz <= grid.origin[2] + grid.size[2]);
        }

        // Sub-block economics matches parent economics for uniform density & grade.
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
                0.02,
                None,
            )
            .unwrap(),
            Destination::new(
                "mill".into(),
                DestinationKind::Process,
                Some("cu".into()),
                80.0,
                2.0,
                0.85,
                0.01,
                2.0,
                8.0,
                0.02,
                None,
            )
            .unwrap(),
        ])
        .unwrap();
        let rho = rng.range(2.0, 3.0);
        let cu = rng.range(0.0, 3.0);
        let mut g_sub = BTreeMap::new();
        g_sub.insert("cu".into(), vec![cu; subs.len()]);
        let sub_val = evaluate_subblock_economics(
            &grid,
            &subs,
            &econ,
            &vec![rho; subs.len()],
            &g_sub,
            Some(1.0),
        )
        .unwrap();
        let mut g_whole = BTreeMap::new();
        g_whole.insert("cu".into(), vec![cu; grid.n_blocks()]);
        let whole_val = evaluate_economics(
            &grid,
            &econ,
            &vec![rho; grid.n_blocks()],
            &g_whole,
            Some(1.0),
        )
        .unwrap();
        let sub_tonnes: f64 = sub_val.tonnes.iter().sum();
        let sub_metal: f64 = sub_val.contained_metal.iter().sum();
        assert!((sub_tonnes - whole_val.tonnes[0]).abs() <= 1e-9 * whole_val.tonnes[0].max(1.0));
        assert!(
            (sub_metal - whole_val.contained_metal[0]).abs()
                <= 1e-9 * whole_val.contained_metal[0].max(1.0)
        );

        // Regression for Fix 2: overlapping 3D boxes in the same parent cell MUST be rejected
        // even when their combined volume is strictly <= 1.0.
        let mut a_lo = [0.0; 3];
        let mut a_hi = [0.0; 3];
        let mut b_lo = [0.0; 3];
        let mut b_hi = [0.0; 3];
        for k in 0..3 {
            let start = rng.range(0.0, 0.35);
            let len_a = rng.range(0.15, 0.35);
            let overlap = rng.range(0.02, len_a - 0.02);
            let len_b = rng.range(overlap + 0.02, 0.4);
            a_lo[k] = start;
            a_hi[k] = (start + len_a).min(0.95);
            b_lo[k] = a_hi[k] - overlap;
            b_hi[k] = (b_lo[k] + len_b).min(1.0);
        }
        let vol_a: f64 = (0..3).map(|k| a_hi[k] - a_lo[k]).product();
        let vol_b: f64 = (0..3).map(|k| b_hi[k] - b_lo[k]).product();
        assert!(vol_a + vol_b <= 1.0, "trial {trial}: vol sum exceeded 1.0");
        let p = rng.usize_range(0, 7) as u64;
        assert!(
            SubBlocks::new(&grid, vec![p, p], vec![a_lo, b_lo], vec![a_hi, b_hi]).is_err(),
            "trial {trial}: overlapping sub-blocks (vol sum {}) should be rejected",
            vol_a + vol_b
        );
    });
}

#[test]
fn slope_sector_table_invariants() {
    run_property(0x510F_0005, 120, |trial, rng| {
        let interps = [
            AzimuthInterp::Cosine,
            AzimuthInterp::Linear,
            AzimuthInterp::Stepped,
        ];
        let interp = interps[trial % 3];
        let n_knots = rng.usize_range(1, 6);
        let bench_h = rng.range(5.0, 20.0);

        let mut azs: Vec<f64> = Vec::with_capacity(n_knots);
        let step = 360.0 / n_knots as f64;
        let offset = rng.range(0.0, step * 0.5);
        for k in 0..n_knots {
            azs.push((offset + k as f64 * step + rng.range(0.0, step * 0.4)).rem_euclid(360.0));
        }
        azs.sort_by(f64::total_cmp);
        // Ensure strictly increasing azimuths.
        for i in 1..azs.len() {
            if azs[i] <= azs[i - 1] + 1e-3 {
                azs[i] = (azs[i - 1] + 1.0).min(359.9);
            }
        }

        let mut rows = Vec::with_capacity(n_knots);
        for &az in &azs {
            let face = rng.range(55.0, 85.0);
            let berm = rng.range(2.0, 12.0);
            let min_berm = rng.range(0.5, berm);
            let beta = bench_angle_deg(face, bench_h, berm);
            // bench_angle_deg bounds: (0, face_angle_deg).
            assert!(
                beta > 0.0 && beta < face,
                "trial {trial}: bench_angle_deg({face}, {bench_h}, {berm}) = {beta}"
            );
            // Monotonicity of bench_angle_deg in berm_width_m.
            assert!(bench_angle_deg(face, bench_h, berm + 1.0) < beta);

            let ramp_allow = if rng.bool(0.5) {
                Some(beta * rng.range(0.6, 0.95))
            } else {
                None
            };
            rows.push(SlopeSectorRow {
                domain: 1,
                azimuth_deg: az,
                face_angle_deg: face,
                bench_height_m: bench_h,
                berm_width_m: berm,
                min_berm_width_m: min_berm,
                inter_ramp_deg: if rng.bool(0.5) { Some(beta) } else { None },
                ramp_allowance_deg: ramp_allow,
            });
        }

        let table = SlopeSectorTable::new(rows, interp).unwrap();
        let stored = table.rows();

        // Exact knot interpolation.
        for row in &stored {
            let expected_no_ramp = row.inter_ramp_deg.unwrap();
            let got_no_ramp = table.inter_ramp_angle(1, row.azimuth_deg, false).unwrap();
            assert!(
                (got_no_ramp - expected_no_ramp).abs() <= 1e-12,
                "trial {trial} az {}: got {got_no_ramp} vs {expected_no_ramp}",
                row.azimuth_deg
            );
            let expected_ramp = row.ramp_allowance_deg.unwrap_or(expected_no_ramp);
            let got_ramp = table.inter_ramp_angle(1, row.azimuth_deg, true).unwrap();
            assert!(
                (got_ramp - expected_ramp).abs() <= 1e-12,
                "trial {trial} az {} ramp: got {got_ramp} vs {expected_ramp}",
                row.azimuth_deg
            );
        }

        let min_beta = stored
            .iter()
            .map(|r| r.inter_ramp_deg.unwrap())
            .fold(f64::INFINITY, f64::min);
        let max_beta = stored
            .iter()
            .map(|r| r.inter_ramp_deg.unwrap())
            .fold(f64::NEG_INFINITY, f64::max);

        // Azimuth periodicity, interpolation bounds, and face_parameters berm clamping.
        for _ in 0..8 {
            let theta = rng.range(0.0, 360.0);
            for use_ramp in [false, true] {
                let base = table.inter_ramp_angle(1, theta, use_ramp).unwrap();
                if !use_ramp {
                    assert!(
                        base >= min_beta - 1e-12 && base <= max_beta + 1e-12,
                        "trial {trial}: {base} not in [{min_beta}, {max_beta}]"
                    );
                }
                for k in [-3, -1, 1, 2, 5] {
                    let shifted = table
                        .inter_ramp_angle(1, theta + 360.0 * k as f64, use_ramp)
                        .unwrap();
                    assert!(
                        (shifted - base).abs() <= 1e-10,
                        "trial {trial} theta={theta} k={k}: {shifted} vs {base}"
                    );
                }
            }

            let (face, h, berm, clamped) = table.face_parameters(1, theta).unwrap();
            let min_berm = table.min_berm_width(1, theta).unwrap();
            assert_eq!(h, bench_h);
            assert!(
                berm >= min_berm - 1e-12,
                "trial {trial} theta={theta}: berm {berm} < min_berm {min_berm}"
            );
            let beta = table.inter_ramp_angle(1, theta, false).unwrap();
            let unclamped = h * (1.0 / beta.to_radians().tan() - 1.0 / face.to_radians().tan());
            assert_eq!(clamped, unclamped < min_berm);
            if !clamped {
                let realized = bench_angle_deg(face, h, berm);
                assert!(
                    (realized - beta).abs() <= 1e-10,
                    "trial {trial}: realized {realized} vs beta {beta}"
                );
            }
        }

        // JSON round-trip.
        let back = SlopeSectorTable::from_json(&table.to_json().unwrap()).unwrap();
        assert_eq!(back, table);
    });
}
