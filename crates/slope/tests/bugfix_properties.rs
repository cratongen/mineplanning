//! Property-based regression tests for historical bugfixes in `mineplanning-slope`.

use std::collections::BTreeMap;

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{ColumnValues, Severity, ValidationReport};
use mineplanning_slope::gle::Section;
use mineplanning_slope::montecarlo::StrengthUncertainty;
use mineplanning_slope::search::{
    SearchMode, SectionSlopeResult, SliceTable, SlopeAcceptance, SlopeCheckParams,
    SlopeCheckResult, Window, check_section, judge,
};
use mineplanning_slope::strength::{DomainStrength, StrengthModel};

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

fn stub_section_result(
    overall: bool,
    fos_mp: f64,
    mc_samples: u64,
    pof: Option<f64>,
    pof_is_upper_bound: bool,
) -> SectionSlopeResult {
    SectionSlopeResult {
        section: 0,
        sector: 1,
        domain: 1,
        overall,
        azimuth_deg: Some(90.0),
        mirrored: false,
        x_sum: 0.0,
        profile_xy: vec![[0.0, 30.0], [30.0, 30.0], [60.0, 0.0], [100.0, 0.0]],
        critical_slip_xy: Vec::new(),
        circle: None,
        moment_point: [0.0, 0.0],
        fos_morgenstern_price: fos_mp,
        lambda_morgenstern_price: 0.0,
        fos_spencer: fos_mp,
        lambda_spencer: 0.0,
        fos_bishop: Some(fos_mp),
        fos_bishop_surface: Some(fos_mp),
        fos_janbu_uncorrected: Some(fos_mp),
        janbu_f0: 1.0,
        min_m_alpha: 0.5,
        tension_crack_x: None,
        water_thrust_kn: 0.0,
        slices: SliceTable::default(),
        rejected_counts: BTreeMap::new(),
        pof,
        pof_is_upper_bound,
        reliability_index: None,
        mc_samples,
        findings: Vec::new(),
    }
}

/// Commit `24c6aa3` - `fix(slope): name the trial count that resolves a zero-failure PoF bound`.
///
/// Verifies over 128 randomized trials of `judge()` with zero-failure upper-bound PoF
/// (`pof = Some(3.0 / mc_samples)`, `pof_is_upper_bound = true`) and adequate FoS:
/// - Whenever `3.0 / mc_samples > pof_max`: `judge()` emits a `Warning` whose message names
///   both `mc_samples` and `(3.0 / pof_max).ceil()` (formatted as `{:.0}`).
/// - Whenever `3.0 / mc_samples <= pof_max`: no PoF warning is added.
#[test]
fn prop_24c6aa3_judge_names_trial_count_resolving_zero_failure_pof_bound() {
    let mut warned_count = 0usize;
    let mut passed_count = 0usize;

    run_property(
        "24c6aa3_judge_zero_failure_pof_bound",
        0x24C6_AA30_0000_0001,
        128,
        |rng, trial| {
            let pof_max = rng.f64_range(0.001, 0.25);
            let fos_min = rng.f64_range(1.0, 1.5);
            let fos_mp = fos_min + rng.f64_range(0.1, 1.5);
            let overall = rng.bool();
            let required = (3.0 / pof_max).ceil();
            let required_u64 = required as u64;

            // Sample across the full [10, 2000] range, plus tight probes right around the
            // rule-of-three boundary so both sides of `3 / n > pof_max` are well covered.
            let mc_samples: u64 = match trial % 4 {
                0 => rng.usize_range(10, 2000) as u64,
                1 => {
                    // Below the resolving trial count (clamped into [10, 2000]).
                    let hi = required_u64.saturating_sub(1).clamp(10, 2000) as usize;
                    rng.usize_range(10, hi) as u64
                }
                2 => {
                    // At or above the resolving trial count (clamped into [10, 2000]).
                    let lo = required_u64.clamp(10, 2000) as usize;
                    rng.usize_range(lo, 2000) as u64
                }
                _ => {
                    // Immediate neighbourhood of the exact threshold.
                    let delta = rng.usize_range(0, 2) as i64 - 1;
                    ((required_u64 as i64 + delta).clamp(10, 2000)) as u64
                }
            };

            let pof_bound = 3.0 / (mc_samples as f64);
            let acceptance =
                SlopeAcceptance::new(overall, fos_min, pof_max, "Read & Stacey (2009)".into())
                    .map_err(|e| format!("acceptance error: {e}"))?;

            let mut r = stub_section_result(overall, fos_mp, mc_samples, Some(pof_bound), true);
            judge(&mut r, "section 0", &[acceptance]);

            let warnings: Vec<&str> = r
                .findings
                .iter()
                .filter(|f| f.severity == Severity::Warning)
                .map(|f| f.message.as_str())
                .collect();

            if pof_bound > pof_max {
                warned_count += 1;
                if warnings.len() != 1 {
                    return Err(format!(
                        "expected exactly 1 PoF warning when 3/{mc_samples} ({pof_bound:.6}) > \
                         pof_max ({pof_max:.6}); got {:?}",
                        r.findings
                    ));
                }
                let msg = warnings[0];
                let samples_str = mc_samples.to_string();
                let resolve_str = format!("{required:.0}");
                if !msg.contains(&samples_str) {
                    return Err(format!(
                        "warning did not mention mc_samples ({samples_str}): {msg:?}"
                    ));
                }
                if !msg.contains(&resolve_str) {
                    return Err(format!(
                        "warning did not mention resolving trial count ({resolve_str}): {msg:?}"
                    ));
                }
            } else {
                passed_count += 1;
                if !warnings.is_empty() {
                    return Err(format!(
                        "unexpected PoF warning when 3/{mc_samples} ({pof_bound:.6}) <= \
                         pof_max ({pof_max:.6}): {warnings:?}"
                    ));
                }
            }
            Ok(())
        },
    );

    assert!(
        warned_count >= 30 && passed_count >= 30,
        "expected both branches well covered; warned={warned_count}, passed={passed_count}"
    );
}

/// Commit `24c6aa3` - end-to-end Monte Carlo rule-of-three threshold check.
///
/// Over 16 randomized trials on very strong Mohr-Coulomb rock (`fos >> 1`, zero failures),
/// runs `check_section` + `judge` + `SlopeCheckResult::by_sector()` right below and right at
/// the rule-of-three threshold `n_req = ceil(3 / pof_max)`, verifying that `by_sector()`
/// `passes` flips from `false` to `true` exactly at that threshold.
#[test]
fn prop_24c6aa3_end_to_end_monte_carlo_passes_flips_at_rule_of_three_threshold() {
    run_property(
        "24c6aa3_e2e_mc_rule_of_three",
        0x24C6_AA30_0000_0002,
        16,
        |rng, _trial| {
            let height = rng.f64_range(20.0, 30.0);
            let face_deg = rng.f64_range(30.0, 40.0);
            let run = height / face_deg.to_radians().tan();
            let profile = vec![
                [0.0, height],
                [50.0, height],
                [50.0 + run, 0.0],
                [50.0 + run + 50.0, 0.0],
            ];

            let gamma = rng.f64_range(20.0, 25.0);
            let cohesion = rng.f64_range(80.0, 140.0);
            let friction = rng.f64_range(24.0, 32.0);
            let strength = DomainStrength::new(
                1,
                gamma,
                StrengthModel::MohrCoulomb {
                    cohesion_kpa: cohesion,
                    friction_deg: friction,
                },
                0.0,
                None,
            )
            .map_err(|e| format!("DomainStrength: {e}"))?;
            let uncertainty = StrengthUncertainty::new(
                1,
                true,
                cohesion,
                cohesion * 0.03,
                false,
                friction,
                1.0,
                -0.2,
            )
            .map_err(|e| format!("StrengthUncertainty: {e}"))?;

            let sec = Section::new(profile.clone(), Vec::new(), vec![strength], None, 90.0)
                .map_err(|e| format!("Section::new: {e}"))?;
            let win = Window::overall(&sec);

            // Pick pof_max in [0.05, 0.15] so the threshold is 20..=60 trials (fast and exact).
            let pof_max = rng.f64_range(0.05, 0.15);
            let fos_min = rng.f64_range(1.1, 1.4);
            let acc = SlopeAcceptance::new(true, fos_min, pof_max, "site criteria".into())
                .map_err(|e| format!("SlopeAcceptance: {e}"))?;

            // Exact integer threshold where 3.0 / n transitions from > pof_max to <= pof_max.
            let mut n_pass = (3.0 / pof_max).ceil() as usize;
            while 3.0 / (n_pass as f64) > pof_max {
                n_pass += 1;
            }
            let n_fail = n_pass - 1;
            if !(3.0 / (n_fail as f64) > pof_max && 3.0 / (n_pass as f64) <= pof_max) {
                return Err(format!(
                    "threshold sanity failed for pof_max={pof_max}: n_fail={n_fail}, n_pass={n_pass}"
                ));
            }

            let mut run_with_samples =
                |n_samples: usize| -> Result<(SectionSlopeResult, bool), String> {
                    let params = SlopeCheckParams {
                        n_slices: 30,
                        search_mode: SearchMode::EntryExit,
                        search_counts: [10, 10, 6],
                        non_circular: false,
                        mc_n0: n_samples,
                        mc_n_max: n_samples,
                        mc_cov_target: 0.10,
                        seed: rng.next_u64(),
                        research: false,
                        ..SlopeCheckParams::default()
                    };
                    let mut r = check_section(
                        &sec,
                        &profile,
                        &win,
                        &params,
                        std::slice::from_ref(&uncertainty),
                        0,
                    )
                    .map_err(|e| format!("check_section(n={n_samples}): {e}"))?;
                    r.section = 0;
                    r.sector = 1;
                    r.domain = 1;
                    judge(&mut r, "section 0", std::slice::from_ref(&acc));
                    let check_res = SlopeCheckResult {
                        sections: vec![r.clone()],
                        validation: ValidationReport::default(),
                        acceptance: vec![acc.clone()],
                    };
                    let table = check_res.by_sector();
                    let passes_col = table
                        .columns
                        .iter()
                        .find(|c| c.name == "passes")
                        .ok_or_else(|| "by_sector missing `passes` column".to_string())?;
                    let passes = match &passes_col.values {
                        ColumnValues::Bool(v) if v.len() == 1 => v[0],
                        other => return Err(format!("unexpected passes column: {other:?}")),
                    };
                    Ok((r, passes))
                };

            let (r_fail, passes_fail) = run_with_samples(n_fail)?;
            let (r_pass, passes_pass) = run_with_samples(n_pass)?;

            if !(r_fail.fos_morgenstern_price > fos_min + 0.5 && r_fail.pof_is_upper_bound) {
                return Err(format!(
                    "expected very strong rock with zero failures at n_fail={n_fail}; \
                     fos={:.3}, upper_bound={}",
                    r_fail.fos_morgenstern_price, r_fail.pof_is_upper_bound
                ));
            }
            if !(r_pass.fos_morgenstern_price > fos_min + 0.5 && r_pass.pof_is_upper_bound) {
                return Err(format!(
                    "expected very strong rock with zero failures at n_pass={n_pass}; \
                     fos={:.3}, upper_bound={}",
                    r_pass.fos_morgenstern_price, r_pass.pof_is_upper_bound
                ));
            }
            if r_fail.mc_samples != n_fail as u64 || r_pass.mc_samples != n_pass as u64 {
                return Err(format!(
                    "unexpected mc_samples: fail={} (want {n_fail}), pass={} (want {n_pass})",
                    r_fail.mc_samples, r_pass.mc_samples
                ));
            }
            if passes_fail {
                return Err(format!(
                    "by_sector passes should be false at n_fail={n_fail} \
                     (3/n={:.6} > pof_max={pof_max:.6})",
                    3.0 / n_fail as f64
                ));
            }
            if !passes_pass {
                return Err(format!(
                    "by_sector passes should be true at n_pass={n_pass} \
                     (3/n={:.6} <= pof_max={pof_max:.6})",
                    3.0 / n_pass as f64
                ));
            }
            let resolve_str = format!("{:.0}", (3.0 / pof_max).ceil());
            let has_named_warning = r_fail.findings.iter().any(|f| {
                f.severity == Severity::Warning
                    && f.message.contains(&n_fail.to_string())
                    && f.message.contains(&resolve_str)
            });
            if !has_named_warning {
                return Err(format!(
                    "n_fail={n_fail} findings lacked zero-failure PoF warning naming {n_fail} and \
                     {resolve_str}: {:?}",
                    r_fail.findings
                ));
            }
            let has_pof_warning_at_pass = r_pass
                .findings
                .iter()
                .any(|f| f.severity == Severity::Warning && f.message.contains("PoF"));
            if has_pof_warning_at_pass {
                return Err(format!(
                    "n_pass={n_pass} emitted unexpected PoF warning: {:?}",
                    r_pass.findings
                ));
            }
            Ok(())
        },
    );
}
