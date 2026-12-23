//! Property-based regression tests for historical bugfixes in `mineplanning-pit`.

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{
    AzimuthInterp, BlockGrid, MineplanningError, SlopeSectorRow, SlopeSectorTable,
};
use mineplanning_pit::{PrecedenceBuild, build_slope_precedence};
use mineplanning_solver::{SelectionRule, solve_max_closure};

struct PropRng {
    inner: SplitMix64,
}

impl PropRng {
    fn new(seed: u64) -> Self {
        Self {
            inner: SplitMix64::new(seed),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    fn gen_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn gen_range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.gen_unit()
    }

    fn gen_range_u32(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = u64::from(hi_inclusive - lo) + 1;
        lo + (self.next_u64() % span) as u32
    }

    fn gen_bool(&mut self, prob: f64) -> bool {
        self.gen_unit() < prob
    }
}

fn run_property(name: &str, seed: u64, trials: usize, mut check: impl FnMut(&mut PropRng, usize)) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = PropRng::new(trial_seed);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check(&mut rng, trial);
        }));
        if let Err(payload) = outcome {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_string()
            };
            panic!(
                "property `{name}` failed on trial {trial}/{trials} (seed=0x{seed:016x}, trial_seed=0x{trial_seed:016x}): {msg}"
            );
        }
    }
}

fn constant_slope_row(domain: i32, beta_deg: f64) -> SlopeSectorRow {
    let face_deg = (beta_deg + 5.0).min(88.0);
    let bench_h = 10.0;
    let berm = bench_h * (1.0 / beta_deg.to_radians().tan() - 1.0 / face_deg.to_radians().tan());
    SlopeSectorRow {
        domain,
        azimuth_deg: 0.0,
        face_angle_deg: face_deg,
        bench_height_m: bench_h,
        berm_width_m: berm,
        min_berm_width_m: berm * 0.5,
        inter_ramp_deg: Some(beta_deg),
        ramp_allowance_deg: None,
    }
}

fn required_bench_span(dx: f64, dy: f64, dz: f64, beta_deg: f64) -> u32 {
    let need = (dx.max(dy) * beta_deg.to_radians().tan() / dz - 1e-9).ceil();
    need.max(1.0) as u32
}

// Commit `48bab6e` - `fix(pit): follow inter-ramp angles above 45 degrees on cubic blocks`.
// Before the fix, the builder unconditionally added the 8 neighbors one bench above, forcing
// any angle steeper than 45 degrees on cubic blocks to collapse into 45-degree pit walls.
#[test]
fn commit_48bab6e_steep_angles_obey_cone_and_monotone_closure() {
    run_property(
        "commit_48bab6e_steep_angles_obey_cone_and_monotone_closure",
        0x48BA_B6E0_0000_0001,
        128,
        |rng, trial| {
            let beta = rng.gen_range_f64(45.5, 78.0);
            let cubic = trial % 2 == 0;
            let dz = rng.gen_range_f64(6.0, 16.0);
            let (dx, dy) = if cubic {
                (dz, dz)
            } else {
                (
                    dz * rng.gen_range_f64(0.6, 1.4),
                    dz * rng.gen_range_f64(0.6, 1.4),
                )
            };

            let beta_steeper = (beta + rng.gen_range_f64(2.0, 6.0)).min(82.0);
            let need_beta = required_bench_span(dx, dy, dz, beta);
            let need_steeper = required_bench_span(dx, dy, dz, beta_steeper);
            let extra = rng.gen_range_u32(0, 2);
            let span = need_steeper + extra;

            let nx = 7u32;
            let ny = 7u32;
            let nz = (span + 2).min(12).max(need_beta + 1);
            let azimuth = rng.gen_range_f64(0.0, 360.0);
            let grid = BlockGrid::regular(
                [0.0, 0.0, 0.0],
                [dx, dy, dz],
                [nx, ny, nz],
                [azimuth, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .expect("valid regular grid");

            let domain = vec![1; grid.n_blocks()];
            let density = vec![2.5; grid.n_blocks()];
            let slopes_beta =
                SlopeSectorTable::new(vec![constant_slope_row(1, beta)], AzimuthInterp::Cosine)
                    .expect("valid slope table");

            let reduce = rng.gen_bool(0.5);
            let build = PrecedenceBuild {
                max_bench_span: span,
                use_ramp_allowance: false,
                reduce,
                memory_budget_bytes: None,
            };
            let graph_beta =
                build_slope_precedence(&grid, &domain, Some(&density), &slopes_beta, None, &build)
                    .expect("steep slope precedence should build with sufficient span");

            // 1. Every arc (u -> v) must obey the exact geometric cone inequality.
            let tan_beta = beta.to_radians().tan();
            let eps = 1e-8;
            for [u, v] in graph_beta.arcs() {
                let (ux, uy, uz) = grid.ijk_of_node(u as usize);
                let (vx, vy, vz) = grid.ijk_of_node(v as usize);
                assert!(vz > uz, "arc ({u}->{v}) must climb: uz={uz}, vz={vz}");
                let dix = vx as i32 - ux as i32;
                let diy = vy as i32 - uy as i32;
                let diz = vz as i32 - uz as i32;
                assert!(
                    diz <= span as i32,
                    "arc ({u}->{v}) diz={diz} exceeds max_bench_span={span}"
                );
                if dix == 0 && diy == 0 {
                    assert_eq!(diz, 1, "vertical arc ({u}->{v}) must have diz=1");
                } else {
                    let r = (f64::from(dix) * dx).hypot(f64::from(diy) * dy);
                    let run = f64::from(diz) * dz / tan_beta;
                    assert!(
                        r <= run + eps,
                        "arc ({u}->{v}) offset=({dix},{diy},{diz}) violates cone at beta={beta:.2}: r={r:.6} > run={run:.6}"
                    );
                }
            }

            // 2. Single deep positive block closure respects the steep wall:
            //    monotonic non-increasing size in beta, and strictly smaller than 45 degrees
            //    whenever beta pushes the first horizontal step higher than 45 degrees.
            let slopes_45 =
                SlopeSectorTable::new(vec![constant_slope_row(1, 45.0)], AzimuthInterp::Cosine)
                    .expect("valid 45-deg slope table");
            let slopes_steeper = SlopeSectorTable::new(
                vec![constant_slope_row(1, beta_steeper)],
                AzimuthInterp::Cosine,
            )
            .expect("valid steeper slope table");

            let graph_45 =
                build_slope_precedence(&grid, &domain, Some(&density), &slopes_45, None, &build)
                    .expect("45-deg precedence should build");
            let graph_steeper = build_slope_precedence(
                &grid,
                &domain,
                Some(&density),
                &slopes_steeper,
                None,
                &build,
            )
            .expect("steeper precedence should build");

            let seed_node = grid.node_at((nx / 2) as i32, (ny / 2) as i32, 0).unwrap() as usize;
            let mut weights = vec![-1.0; grid.n_blocks()];
            weights[seed_node] = 1_000_000.0;

            let (pit_45, _, _) =
                solve_max_closure(&graph_45, &weights, SelectionRule::LowestLabel).unwrap();
            let (pit_beta, _, _) =
                solve_max_closure(&graph_beta, &weights, SelectionRule::LowestLabel).unwrap();
            let (pit_steeper, _, _) =
                solve_max_closure(&graph_steeper, &weights, SelectionRule::LowestLabel).unwrap();

            let count_45 = pit_45.iter().filter(|&&b| b).count();
            let count_beta = pit_beta.iter().filter(|&&b| b).count();
            let count_steeper = pit_steeper.iter().filter(|&&b| b).count();

            assert!(
                count_steeper <= count_beta && count_beta <= count_45,
                "closure size must be monotonically non-increasing in beta: 45deg={count_45}, {beta:.2}deg={count_beta}, {beta_steeper:.2}deg={count_steeper}"
            );

            // Every block in pit_beta must also be in pit_45 (steeper cone is a subset).
            for (i, (&in_beta, &in_45)) in pit_beta.iter().zip(&pit_45).enumerate() {
                assert!(
                    !in_beta || in_45,
                    "block {i} is in {beta:.2}deg pit but not in 45deg pit"
                );
            }

            // Whenever beta is steep enough that the first horizontal step on the 45-degree cone
            // falls outside the beta cone, pit_beta must be strictly smaller than pit_45.
            let need_45 = required_bench_span(dx, dy, dz, 45.0);
            let step_45_outside_beta = dx.min(dy) > f64::from(need_45) * dz / tan_beta + 1e-6;
            if (cubic || step_45_outside_beta) && nz > need_45 {
                assert!(
                    count_beta < count_45,
                    "expected strictly smaller pit at beta={beta:.2} (cubic={cubic}, dx={dx:.2}, dy={dy:.2}, dz={dz:.2}): beta={count_beta} vs 45deg={count_45}"
                );
            }
        },
    );
}

// Commit `48bab6e` - `fix(pit): follow inter-ramp angles above 45 degrees on cubic blocks`.
// A max_bench_span too short for the steep cone to reach the next horizontal block would allow
// vertical walls, so build_slope_precedence must reject it with InvalidInput.
#[test]
fn commit_48bab6e_insufficient_span_rejected_with_invalid_input() {
    run_property(
        "commit_48bab6e_insufficient_span_rejected_with_invalid_input",
        0x48BA_B6E0_0000_0002,
        128,
        |rng, trial| {
            let beta = rng.gen_range_f64(45.5, 80.0);
            let cubic = trial % 2 == 0;
            let dz = rng.gen_range_f64(5.0, 15.0);
            let (dx, dy) = if cubic {
                (dz, dz)
            } else {
                // Ensure at least one horizontal dimension requires >= 2 benches.
                let min_xy = (dz / beta.to_radians().tan()) * 1.15;
                let a = rng.gen_range_f64(min_xy.max(4.0), dz * 1.8);
                let b = rng.gen_range_f64(4.0, dz * 1.8);
                if rng.gen_bool(0.5) { (a, b) } else { (b, a) }
            };

            let need = required_bench_span(dx, dy, dz, beta);
            assert!(
                need >= 2,
                "generator invariant: need={need} must be >= 2 for beta={beta:.2}, dx={dx:.2}, dy={dy:.2}, dz={dz:.2}"
            );
            let bad_span = rng.gen_range_u32(1, need - 1);

            let azimuth = rng.gen_range_f64(0.0, 360.0);
            let grid = BlockGrid::regular(
                [0.0, 0.0, 0.0],
                [dx, dy, dz],
                [4, 4, 4],
                [azimuth, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .expect("valid grid");

            let domain = vec![1; grid.n_blocks()];
            let slopes =
                SlopeSectorTable::new(vec![constant_slope_row(1, beta)], AzimuthInterp::Cosine)
                    .expect("valid slope table");

            let err = build_slope_precedence(
                &grid,
                &domain,
                None,
                &slopes,
                None,
                &PrecedenceBuild {
                    max_bench_span: bad_span,
                    use_ramp_allowance: false,
                    reduce: rng.gen_bool(0.5),
                    memory_budget_bytes: None,
                },
            )
            .expect_err("insufficient max_bench_span must be rejected");
            assert!(
                matches!(err, MineplanningError::InvalidInput(_)),
                "expected InvalidInput for beta={beta:.2}, need={need}, bad_span={bad_span}; got {err:?}"
            );

            // Exact boundary: passing max_bench_span == need must succeed.
            build_slope_precedence(
                &grid,
                &domain,
                None,
                &slopes,
                None,
                &PrecedenceBuild {
                    max_bench_span: need,
                    use_ramp_allowance: false,
                    reduce: true,
                    memory_budget_bytes: None,
                },
            )
            .expect("exact required span should succeed");
        },
    );
}

// Commit `48bab6e` - `fix(pit): follow inter-ramp angles above 45 degrees on cubic blocks`.
// On two-domain contact grids with steep and shallow domains, the 1-bench 8-neighbor ring only
// detects contacts and never injects spurious 45-degree arcs; every arc obeys min(beta_u, beta_v).
#[test]
fn commit_48bab6e_two_domain_contact_obeys_flatter_angle_without_spurious_neighbors() {
    run_property(
        "commit_48bab6e_two_domain_contact_obeys_flatter_angle_without_spurious_neighbors",
        0x48BA_B6E0_0000_0003,
        64,
        |rng, trial| {
            let beta_steep = rng.gen_range_f64(50.0, 76.0);
            // Half the trials pair steep + shallow (<= 45 deg), half pair two distinct steep domains.
            let beta_other = if trial % 2 == 0 {
                rng.gen_range_f64(32.0, 45.0)
            } else {
                rng.gen_range_f64(46.0, 74.0)
            };

            let cubic = rng.gen_bool(0.6);
            let dz = rng.gen_range_f64(8.0, 15.0);
            let (dx, dy) = if cubic {
                (dz, dz)
            } else {
                (
                    dz * rng.gen_range_f64(0.75, 1.3),
                    dz * rng.gen_range_f64(0.75, 1.3),
                )
            };

            let need = required_bench_span(dx, dy, dz, beta_steep)
                .max(required_bench_span(dx, dy, dz, beta_other));
            let span = need + rng.gen_range_u32(0, 1);

            let nx = 6u32;
            let ny = 6u32;
            let nz = (span + 2).min(9);
            let grid = BlockGrid::regular(
                [0.0, 0.0, 0.0],
                [dx, dy, dz],
                [nx, ny, nz],
                [0.0, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .expect("valid grid");

            let n = grid.n_blocks();
            let pattern = trial % 4;
            let mut domain = vec![1; n];
            for i in 0..n {
                let (ix, iy, iz) = grid.ijk_of_node(i);
                let is_second = match pattern {
                    0 => ix >= nx / 2,
                    1 => iy >= ny / 2,
                    2 => ix + iy >= (nx + ny) / 2,
                    _ => iz >= nz / 2 || rng.gen_bool(0.35),
                };
                if is_second {
                    domain[i] = 2;
                }
            }
            // Guarantee both domains appear in the grid.
            domain[0] = 1;
            domain[n - 1] = 2;

            let density: Vec<f64> = (0..n)
                .map(|i| {
                    if i > 0 && i < n - 1 && rng.gen_bool(0.05) {
                        0.0
                    } else {
                        2.5
                    }
                })
                .collect();

            let slopes = SlopeSectorTable::new(
                vec![
                    constant_slope_row(1, beta_steep),
                    constant_slope_row(2, beta_other),
                ],
                AzimuthInterp::Cosine,
            )
            .expect("valid two-domain slope table");

            let dense = build_slope_precedence(
                &grid,
                &domain,
                Some(&density),
                &slopes,
                None,
                &PrecedenceBuild {
                    max_bench_span: span,
                    use_ramp_allowance: false,
                    reduce: false,
                    memory_budget_bytes: None,
                },
            )
            .expect("dense two-domain precedence should build");

            let reduced = build_slope_precedence(
                &grid,
                &domain,
                Some(&density),
                &slopes,
                None,
                &PrecedenceBuild {
                    max_bench_span: span,
                    use_ramp_allowance: false,
                    reduce: true,
                    memory_budget_bytes: None,
                },
            )
            .expect("reduced two-domain precedence should build");

            let beta_of = |code: i32| if code == 1 { beta_steep } else { beta_other };
            let run_of = |code: i32| dz / beta_of(code).to_radians().tan();
            let eps = 1e-8;
            for (label, graph) in [("dense", &dense), ("reduced", &reduced)] {
                for [u, v] in graph.arcs() {
                    let (ux, uy, uz) = grid.ijk_of_node(u as usize);
                    let (vx, vy, vz) = grid.ijk_of_node(v as usize);
                    let dix = vx as i32 - ux as i32;
                    let diy = vy as i32 - uy as i32;
                    let diz = vz as i32 - uz as i32;
                    assert!(diz >= 1 && diz <= span as i32);
                    if dix == 0 && diy == 0 {
                        assert_eq!(diz, 1);
                        continue;
                    }
                    let c_a = run_of(domain[u as usize]);
                    let c_b = run_of(domain[v as usize]);
                    let mut run = 0.5 * (c_a + c_b);
                    for m in 1..diz {
                        let t = f64::from(m) / f64::from(diz);
                        let mx = ux as i32 + (f64::from(dix) * t).round() as i32;
                        let my = uy as i32 + (f64::from(diy) * t).round() as i32;
                        let mz = uz as i32 + m;
                        let c_m = match grid.node_at(mx, my, mz) {
                            Some(mid) if density[mid as usize] > 0.0 => {
                                run_of(domain[mid as usize])
                            }
                            _ => c_a.max(c_b),
                        };
                        run += c_m;
                    }
                    let r = (f64::from(dix) * dx).hypot(f64::from(diy) * dy);
                    assert!(
                        r <= run + eps,
                        "{label} arc ({u}[d={}] -> {v}[d={}]) offset=({dix},{diy},{diz}) violates ray-traced cone: r={r:.6} > run={run:.6}",
                        domain[u as usize],
                        domain[v as usize]
                    );
                }
            }

            // Reduction must preserve the exact closure on sampled blocks across the contact.
            for _ in 0..8 {
                let node = rng.gen_range_u32(0, (n - 1) as u32) as usize;
                let mut mask = vec![false; n];
                mask[node] = true;
                assert_eq!(
                    reduced.closure_of(&mask),
                    dense.closure_of(&mask),
                    "reduced and dense closures differ for block {node}"
                );
            }
        },
    );
}
