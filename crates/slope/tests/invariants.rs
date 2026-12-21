//! Automated invariant property tests for `mineplanning-slope`.

use mineplanning_core::BlockGrid;
use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_slope::gle::{
    EvalParams, Method, Section, SectionGrid, Slices, Slip, evaluate_surface, interslice,
    moment_point, root_f,
};
use mineplanning_slope::montecarlo::{StrengthUncertainty, run_monte_carlo};
use mineplanning_slope::search::SlopeCheckParams;
use mineplanning_slope::section::{SectionCut, block_section_grid};
use mineplanning_slope::strength::{DomainStrength, StrengthModel};

struct Rng(SplitMix64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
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

fn eval_params() -> EvalParams {
    EvalParams {
        n_slices: 30,
        crack: None,
        m_alpha_min: 0.2,
        lambda_max: 3.0,
    }
}

fn make_section(
    height: f64,
    run: f64,
    gamma: f64,
    c: f64,
    phi_deg: f64,
    ru: f64,
) -> Result<Section, String> {
    let top = 20.0 + height;
    let bot = 20.0;
    let mat = DomainStrength::new(
        1,
        gamma,
        StrengthModel::MohrCoulomb {
            cohesion_kpa: c,
            friction_deg: phi_deg,
        },
        ru,
        None,
    )
    .map_err(|e| format!("DomainStrength: {e}"))?;
    Section::new(
        vec![
            [0.0, top],
            [30.0, top],
            [30.0 + run, bot],
            [60.0 + run, bot],
        ],
        vec![],
        vec![mat],
        None,
        90.0,
    )
    .map_err(|e| format!("Section::new: {e}"))
}

fn default_circle(height: f64, run: f64) -> Slip {
    let top = 20.0 + height;
    let xc = 30.0 + 0.45 * run;
    let yc = top + 1.1 * height;
    let r = 1.9 * height;
    Slip::Circle { xc, yc, r }
}

#[test]
fn inv_gle_strength_and_pore_pressure_monotonicity_and_gamma_invariance() {
    run_property(
        "gle_monotonicity_and_scaling",
        0x5109_E001_0000_0001,
        64,
        |rng, _trial| {
            let height = rng.f64_range(8.0, 20.0);
            let run = height * rng.f64_range(1.2, 2.5);
            let gamma = rng.f64_range(16.0, 26.0);
            let c1 = rng.f64_range(2.0, 25.0);
            let c2 = c1 + rng.f64_range(0.0, 25.0);
            let phi1 = rng.f64_range(12.0, 30.0);
            let phi2 = phi1 + rng.f64_range(0.0, 15.0);
            let ru1 = rng.f64_range(0.0, 0.25);
            let ru2 = ru1 + rng.f64_range(0.0, 0.25);
            let slip = default_circle(height, run);
            let ep = eval_params();

            // 1. Strength monotonicity: c1 <= c2, phi1 <= phi2 => FoS1 <= FoS2.
            let sec1 = make_section(height, run, gamma, c1, phi1, ru1)?;
            let sec2 = make_section(height, run, gamma, c2, phi2, ru1)?;
            let (Ok(r1), Ok(r2)) = (
                evaluate_surface(&sec1, &slip, &ep, None),
                evaluate_surface(&sec2, &slip, &ep, None),
            ) else {
                return Ok(());
            };
            for (name, f1, f2) in [
                ("MP", r1.mp.fos, r2.mp.fos),
                ("Spencer", r1.spencer.fos, r2.spencer.fos),
            ] {
                if !(f1.is_finite() && f1 > 0.0 && f2.is_finite() && f2 > 0.0) {
                    return Err(format!("{name}: non-positive/non-finite FoS {f1}, {f2}"));
                }
                if f2 < f1 - 1e-6 {
                    return Err(format!(
                        "{name} strength monotonicity violated: FoS({c1:.2},{phi1:.2})={f1} > FoS({c2:.2},{phi2:.2})={f2}"
                    ));
                }
            }
            if let (Some(b1), Some(b2)) = (r1.bishop, r2.bishop)
                && b2 < b1 - 1e-6
            {
                return Err(format!(
                    "Bishop strength monotonicity violated: {b1} > {b2}"
                ));
            }
            if let (Some(j1), Some(j2)) = (r1.janbu, r2.janbu)
                && j2 < j1 - 1e-6
            {
                return Err(format!("Janbu strength monotonicity violated: {j1} > {j2}"));
            }

            // 2. Pore-pressure monotonicity: ru1 <= ru2 => FoS(ru1) >= FoS(ru2).
            let sec_wet = make_section(height, run, gamma, c1, phi1, ru2)?;
            if let Ok(rw) = evaluate_surface(&sec_wet, &slip, &ep, None) {
                if rw.mp.fos > r1.mp.fos + 1e-6 {
                    return Err(format!(
                        "MP pore-pressure monotonicity violated: ru1={ru1:.3} FoS={} < ru2={ru2:.3} FoS={}",
                        r1.mp.fos, rw.mp.fos
                    ));
                }
                if let (Some(b1), Some(bw)) = (r1.bishop, rw.bishop)
                    && bw > b1 + 1e-6
                {
                    return Err(format!(
                        "Bishop pore-pressure monotonicity violated: {b1} < {bw}"
                    ));
                }
            }

            // 3. Unit-weight scaling invariance for cohesionless dry slope (c = 0, ru = 0).
            let scale = rng.f64_range(0.5, 3.0);
            let sec_dry_1 = make_section(height, run, gamma, 0.0, phi1, 0.0)?;
            let sec_dry_2 = make_section(height, run, gamma * scale, 0.0, phi1, 0.0)?;
            if let (Ok(d1), Ok(d2)) = (
                evaluate_surface(&sec_dry_1, &slip, &ep, None),
                evaluate_surface(&sec_dry_2, &slip, &ep, None),
            ) {
                if (d1.mp.fos - d2.mp.fos).abs() > 1e-8 * d1.mp.fos.max(1.0) {
                    return Err(format!(
                        "MP dry cohesionless FoS not invariant to gamma scaling {scale}: {} vs {}",
                        d1.mp.fos, d2.mp.fos
                    ));
                }
                if (d1.spencer.fos - d2.spencer.fos).abs() > 1e-8 * d1.spencer.fos.max(1.0) {
                    return Err(format!(
                        "Spencer dry cohesionless FoS not invariant to gamma scaling {scale}: {} vs {}",
                        d1.spencer.fos, d2.spencer.fos
                    ));
                }
                if let (Some(b1), Some(b2)) = (d1.bishop, d2.bishop)
                    && (b1 - b2).abs() > 1e-8 * b1.max(1.0)
                {
                    return Err(format!(
                        "Bishop dry cohesionless FoS not invariant to gamma scaling: {b1} vs {b2}"
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn inv_undrained_clay_monte_carlo_and_pof_bounds() {
    // Regression for Fix 2: undrained clay (phi' == 0, friction_sd == 0) must solve cleanly
    // in Monte Carlo without exhausting 10,000 rejection draws and reporting 100% failure.
    run_property(
        "undrained_clay_mc",
        0x5109_E002_0000_0002,
        16,
        |rng, trial| {
            let height = rng.f64_range(8.0, 12.0);
            let run = height * 2.0;
            let cu_mean = rng.f64_range(40.0, 80.0);
            let cu_sd = rng.f64_range(2.0, 8.0);
            let sec = make_section(height, run, 19.0, cu_mean, 0.0, 0.0)?;
            let slip = default_circle(height, run);
            let ep = eval_params();
            let res = evaluate_surface(&sec, &slip, &ep, None)
                .map_err(|r| format!("base undrained clay surface rejected: {r:?}"))?;
            if !(res.mp.fos > 1.0 && res.mp.fos.is_finite()) {
                return Err(format!("unexpected base undrained FoS={}", res.mp.fos));
            }
            let unc = StrengthUncertainty::new(1, true, cu_mean, cu_sd, false, 0.0, 0.0, 0.0)
                .map_err(|e| format!("StrengthUncertainty: {e}"))?;
            let params = SlopeCheckParams {
                n_slices: 30,
                mc_n0: 64,
                mc_n_max: 128,
                mc_cov_target: 0.25,
                seed: 100 + trial as u64,
                ..SlopeCheckParams::default()
            };
            let mc = run_monte_carlo(
                &sec,
                &res.slices,
                res.moment_point,
                res.mp.lambda,
                &[unc],
                &params,
                trial as u64,
                None,
            )
            .map_err(|e| format!("run_monte_carlo: {e}"))?
            .ok_or_else(|| "expected Some(McResult)".to_string())?;

            if mc.unsolved != 0 {
                return Err(format!(
                    "undrained clay MC had {} unsolved trials out of {}",
                    mc.unsolved, mc.samples
                ));
            }
            if !(0.0..=1.0).contains(&mc.pof) {
                return Err(format!("PoF out of [0, 1]: {}", mc.pof));
            }
            if mc.pof >= 0.5 {
                return Err(format!(
                    "stable undrained clay (base FoS={:.2}) returned unexpected PoF={}",
                    res.mp.fos, mc.pof
                ));
            }
            if mc.upper_bound {
                let rule_of_three = 3.0 / mc.samples as f64;
                if (mc.pof - rule_of_three).abs() > 1e-12 {
                    return Err(format!(
                        "zero-failure rule-of-three mismatch: {} vs {rule_of_three}",
                        mc.pof
                    ));
                }
            }
            Ok(())
        },
    );

    // Zero-failure rule-of-three check on very strong slope.
    let sec = make_section(10.0, 20.0, 20.0, 150.0, 35.0, 0.0).unwrap();
    let slip = default_circle(10.0, 20.0);
    let res = evaluate_surface(&sec, &slip, &eval_params(), None).unwrap();
    let unc = StrengthUncertainty::new(1, true, 150.0, 5.0, false, 35.0, 1.0, 0.0).unwrap();
    let params = SlopeCheckParams {
        n_slices: 30,
        mc_n0: 50,
        mc_n_max: 50,
        seed: 77,
        ..SlopeCheckParams::default()
    };
    let mc = run_monte_carlo(
        &sec,
        &res.slices,
        res.moment_point,
        res.mp.lambda,
        &[unc],
        &params,
        1,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(mc.unsolved, 0);
    assert!(mc.upper_bound);
    assert!((mc.pof - 3.0 / mc.samples as f64).abs() < 1e-12);
}

#[test]
fn inv_section_with_grid_and_block_section_grid_regressions() {
    // Regression for Fix 2: Section::with_grid rejects single non-finite x_breaks / z_breaks.
    let mat = DomainStrength::new(
        1,
        20.0,
        StrengthModel::MohrCoulomb {
            cohesion_kpa: 10.0,
            friction_deg: 25.0,
        },
        0.0,
        None,
    )
    .unwrap();
    let base_sec = || {
        Section::new(
            vec![[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]],
            vec![],
            vec![mat.clone()],
            None,
            90.0,
        )
        .unwrap()
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let g_x = SectionGrid {
            x_breaks: vec![bad],
            z_breaks: vec![],
            material: vec![0, 0],
        };
        assert!(
            base_sec().with_grid(g_x, vec![mat.clone()]).is_err(),
            "single non-finite x_break {bad} was not rejected"
        );
        let g_z = SectionGrid {
            x_breaks: vec![],
            z_breaks: vec![bad],
            material: vec![0, 0],
        };
        assert!(
            base_sec().with_grid(g_z, vec![mat.clone()]).is_err(),
            "single non-finite z_break {bad} was not rejected"
        );
    }

    // Regression for Fix 2: block_section_grid rejects tilted grids (non-zero dip or rake).
    let cut = SectionCut {
        sector: 0,
        domain: 1,
        wall_azimuth_deg: 90.0,
        origin: [50.0, 50.0],
        direction: [1.0, 0.0],
        back_offset_m: 30.0,
        wall_height_m: 10.0,
        profile: vec![[0.0, 30.0], [30.0, 30.0], [40.0, 20.0], [60.0, 20.0]],
        windows: vec![],
    };
    for rot in [[0.0, 5.0, 0.0], [0.0, 0.0, -3.0], [15.0, 2.0, 1.0]] {
        let tilted = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [10, 10, 4],
            rot,
            None,
            Some("m".into()),
        )
        .unwrap();
        let dom = vec![1; tilted.n_blocks()];
        assert!(
            block_section_grid(&tilted, &dom, &cut, 1).is_err(),
            "tilted grid with rotation {rot:?} was not rejected"
        );
    }

    // Regression for Fix 2: block_section_grid honors vertical azimuth rotation matching
    // `stope/src/solid.rs::to_local`: lx = dx*c - dy*s, ly = dx*s + dy*c.
    run_property(
        "block_section_grid_vertical_rotation",
        0x5109_E003_0000_0003,
        64,
        |rng, _trial| {
            let az_deg = rng.f64_range(0.0, 360.0);
            let origin = [rng.f64_range(-20.0, 20.0), rng.f64_range(-20.0, 20.0), 0.0];
            let grid = BlockGrid::regular(
                origin,
                [10.0, 10.0, 10.0],
                [8, 8, 4],
                [az_deg, 0.0, 0.0],
                None,
                Some("m".into()),
            )
            .map_err(|e| format!("grid: {e}"))?;
            // Distinct domain code per cell so any mis-indexing is caught immediately.
            let n = grid.n_blocks();
            let domain: Vec<i32> = (0..n).map(|i| 100 + i as i32).collect();

            let dir_ang = rng.f64_range(0.0, std::f64::consts::TAU);
            let direction = [dir_ang.cos(), dir_ang.sin()];
            let cut_origin = [
                origin[0] + rng.f64_range(10.0, 50.0),
                origin[1] + rng.f64_range(10.0, 50.0),
            ];
            let cut = SectionCut {
                sector: 0,
                domain: 999,
                wall_azimuth_deg: 0.0,
                origin: cut_origin,
                direction,
                back_offset_m: 25.0,
                wall_height_m: 15.0,
                profile: vec![[0.0, 35.0], [25.0, 35.0], [40.0, 20.0], [55.0, 20.0]],
                windows: vec![],
            };
            let (sg, codes) = block_section_grid(&grid, &domain, &cut, 999)
                .map_err(|e| format!("block_section_grid: {e}"))?;

            let (s_rot, c_rot) = az_deg.to_radians().sin_cos();
            let to_local = |p: [f64; 2]| {
                let dx = p[0] - origin[0];
                let dy = p[1] - origin[1];
                [dx * c_rot - dy * s_rot, dx * s_rot + dy * c_rot]
            };

            // Sample interior points of each section cell below the ground profile and verify
            // the mapped domain matches the exact rotated block lookup.
            let mut edges = vec![0.0_f64];
            edges.extend(sg.x_breaks.iter().copied());
            edges.push(55.0);
            for w in edges.windows(2) {
                if w[1] - w[0] < 1e-5 {
                    continue;
                }
                let x = 0.5 * (w[0] + w[1]);
                let z = 5.0; // strictly inside layer iz = 0 and well below ground (y >= 20)
                let s_param = cut.back_offset_m - x;
                let world = [
                    cut.origin[0] + s_param * cut.direction[0],
                    cut.origin[1] + s_param * cut.direction[1],
                ];
                let loc = to_local(world);
                let ix = (loc[0] / grid.size[0]).floor() as i32;
                let iy = (loc[1] / grid.size[1]).floor() as i32;
                let expected = grid
                    .node_at(ix, iy, 0)
                    .map(|node| domain[node as usize])
                    .unwrap_or(999);
                let got = codes[sg.material_at(x, z)];
                if got != expected {
                    return Err(format!(
                        "az={az_deg:.2}, x={x:.3}: got domain {got}, expected {expected} (loc={loc:?}, cell=({ix},{iy}))"
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn inv_root_f_exact_top_boundary_does_not_miss_root() {
    // Regression for Fix 2: verify root_f finds a root even when cohesion is high enough
    // that FoS approaches the upper search boundary F_TOP = 20.0.
    let sec = make_section(10.0, 20.0, 20.0, 100.0, 0.0, 0.0).unwrap();
    let slip = default_circle(10.0, 20.0);
    let sl = Slices::build(&sec, &slip, 30, None).unwrap();
    let o = moment_point(&sec, &slip, &sl);
    let f = interslice(&sl, Method::Bishop);
    let base_fos = root_f(&sl, &f, 0.0, o, true).expect("base root");
    // Scale cohesion linearly so the exact Bishop FoS equals 20.0 (F_TOP) for phi = 0.
    let mut sl_top = sl.clone();
    let scale = 20.0 / base_fos;
    for c in &mut sl_top.c {
        *c *= scale;
    }
    let got = root_f(&sl_top, &f, 0.0, o, true);
    assert!(
        got.is_some_and(|v| (v - 20.0).abs() < 1e-6),
        "root_f missed exact root at top=20.0: got {got:?}"
    );
}
