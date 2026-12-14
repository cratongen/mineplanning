use mineplanning_core::rng::Xoshiro256PlusPlus;
use mineplanning_core::{MineplanningError, ValidationReport};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gle::{Method, Section, Slices, solve_method};
use crate::search::{SlopeCheckParams, Window, search_section};
use crate::strength::StrengthModel;

/// Normal or lognormal marginals of one Mohr-Coulomb domain's `(c', phi')`,
/// joined by a Gaussian copula with correlation `rho_c_phi`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrengthUncertainty {
    pub domain: i32,
    pub cohesion_lognormal: bool,
    pub cohesion_mean: f64,
    pub cohesion_sd: f64,
    pub friction_lognormal: bool,
    pub friction_mean_deg: f64,
    pub friction_sd_deg: f64,
    pub rho_c_phi: f64,
}

impl StrengthUncertainty {
    pub fn new(
        domain: i32,
        cohesion_lognormal: bool,
        cohesion_mean: f64,
        cohesion_sd: f64,
        friction_lognormal: bool,
        friction_mean_deg: f64,
        friction_sd_deg: f64,
        rho_c_phi: f64,
    ) -> Result<Self, MineplanningError> {
        let u = Self {
            domain,
            cohesion_lognormal,
            cohesion_mean,
            cohesion_sd,
            friction_lognormal,
            friction_mean_deg,
            friction_sd_deg,
            rho_c_phi,
        };
        let mut report = ValidationReport::default();
        u.check(&mut report);
        report.into_result()?;
        Ok(u)
    }

    /// Appends every input error of this row to `report` instead of stopping
    /// at the first.
    pub fn check(&self, report: &mut ValidationReport) {
        let d = self.domain;
        let mut bad = |m: String| report.push_error(format!("domain {d}: {m}"));
        for (name, mean, sd, log) in [
            (
                "cohesion",
                self.cohesion_mean,
                self.cohesion_sd,
                self.cohesion_lognormal,
            ),
            (
                "friction",
                self.friction_mean_deg,
                self.friction_sd_deg,
                self.friction_lognormal,
            ),
        ] {
            if !(mean.is_finite() && sd.is_finite() && sd >= 0.0) {
                bad(format!("{name} mean must be finite and its sd >= 0"));
            } else if log && !(mean > 0.0) {
                bad(format!("a lognormal {name} needs a positive mean"));
            }
        }
        if !(self.rho_c_phi > -1.0 && self.rho_c_phi < 1.0) {
            bad("rho_c_phi must lie in (-1, 1)".into());
        }
    }
}

struct Marginal {
    log: bool,
    mu: f64,
    sigma: f64,
}

impl Marginal {
    fn new(log: bool, mean: f64, sd: f64) -> Self {
        if log {
            let s2 = (1.0 + (sd / mean).powi(2)).ln();
            Self {
                log,
                mu: mean.ln() - 0.5 * s2,
                sigma: s2.sqrt(),
            }
        } else {
            Self {
                log,
                mu: mean,
                sigma: sd,
            }
        }
    }

    /// Inverse marginal CDF at `Phi(w)`, written directly in `w`.
    fn at(&self, w: f64) -> f64 {
        let x = self.mu + self.sigma * w;
        if self.log { x.exp() } else { x }
    }
}

fn uniform(rng: &mut Xoshiro256PlusPlus) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
}

/// Monte Carlo outcome on one critical surface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McResult {
    pub pof: f64,
    pub upper_bound: bool,
    pub beta: Option<f64>,
    pub samples: u64,
    pub unsolved: u64,
}

/// Morgenstern-Price `F*` on the fixed critical slices for each trial, with
/// adaptive doubling from `mc_n0` to `mc_n_max` until `CoV(p) <= target`.
/// With `p.research`, each trial instead searches `window` again under its own
/// strengths and takes the Morgenstern-Price `F*` of its critical surface.
/// Trial `t` draws from its own stream, so results do not depend on threads.
/// Trials without an admissible solution count as failures.
pub fn run_monte_carlo(
    sec: &Section,
    sl: &Slices,
    o: [f64; 2],
    lam0: f64,
    uncertainty: &[StrengthUncertainty],
    p: &SlopeCheckParams,
    key: u64,
    window: Option<&Window>,
) -> Result<Option<McResult>, MineplanningError> {
    let research = match (p.research, window) {
        (false, _) => None,
        (true, Some(w)) => Some(w),
        (true, None) => {
            return Err(MineplanningError::InvalidInput(
                "research re-searches the slip surface, so it needs a search window; a single given surface has none".into(),
            ));
        }
    };
    let mut active = Vec::new();
    for u in uncertainty {
        for (mi, m) in sec.materials.iter().enumerate() {
            if m.domain == u.domain {
                if !matches!(m.model, StrengthModel::MohrCoulomb { .. }) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "domain {}: strength uncertainty applies to Mohr-Coulomb domains only",
                        u.domain
                    )));
                }
                active.push((
                    mi,
                    Marginal::new(u.cohesion_lognormal, u.cohesion_mean, u.cohesion_sd),
                    Marginal::new(u.friction_lognormal, u.friction_mean_deg, u.friction_sd_deg),
                    u.rho_c_phi,
                ));
            }
        }
    }
    if active.is_empty() {
        return Ok(None);
    }
    let ep = p.eval();
    let stream_seed = p.seed ^ key.wrapping_add(1).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let trial = |t: u64| -> Option<f64> {
        let mut rng = Xoshiro256PlusPlus::stream(stream_seed, t);
        let mut mats = sec.materials.clone();
        for (mi, mc, mf, rho) in &active {
            let mut drawn = None;
            for _ in 0..10_000 {
                let r = (-2.0 * uniform(&mut rng).ln()).sqrt();
                let th = 2.0 * std::f64::consts::PI * uniform(&mut rng);
                let (z1, z2) = (r * th.cos(), r * th.sin());
                let c = mc.at(z1);
                let phi = mf.at(rho * z1 + (1.0 - rho * rho).sqrt() * z2);
                if c >= 0.0 && phi > 0.0 && phi < 90.0 {
                    drawn = Some((c, phi));
                    break;
                }
            }
            let (c, phi) = drawn?;
            mats[*mi].model = StrengthModel::MohrCoulomb {
                cohesion_kpa: c,
                friction_deg: phi,
            };
        }
        if let Some(win) = research {
            let mut trial_sec = sec.clone();
            trial_sec.materials = mats;
            return search_section(&trial_sec, win, p)
                .ok()
                .map(|(sr, _, _)| sr.mp.fos);
        }
        let mut s = sl.clone();
        s.set_strengths(sec, &mats, None);
        solve_method(sec, &mats, &s, Method::MorgensternPrice, o, lam0, &ep)
            .ok()
            .map(|x| x.fos)
    };
    let mut values: Vec<Option<f64>> = Vec::new();
    let mut n = p.mc_n0;
    loop {
        let start = values.len() as u64;
        let batch: Vec<Option<f64>> = (start..n as u64).into_par_iter().map(trial).collect();
        values.extend(batch);
        let k = values.iter().filter(|v| v.is_none_or(|f| f < 1.0)).count();
        let ph = k as f64 / n as f64;
        let converged = k > 0 && ((1.0 - ph) / (n as f64 * ph)).sqrt() <= p.mc_cov_target;
        if converged || n >= p.mc_n_max {
            break;
        }
        n = (2 * n).min(p.mc_n_max);
    }
    let n = values.len();
    let k = values.iter().filter(|v| v.is_none_or(|f| f < 1.0)).count();
    let solved: Vec<f64> = values.iter().filter_map(|v| *v).collect();
    // Equal F in every trial has no spread; the rounding of the mean must not
    // turn that into a huge reliability index.
    let constant = solved.windows(2).all(|w| w[0] == w[1]);
    let beta = if solved.len() >= 2 && !constant {
        let m = solved.iter().sum::<f64>() / solved.len() as f64;
        let var = solved.iter().map(|f| (f - m).powi(2)).sum::<f64>() / (solved.len() - 1) as f64;
        (var > 0.0).then(|| (m - 1.0) / var.sqrt())
    } else {
        None
    };
    Ok(Some(McResult {
        pof: if k == 0 {
            3.0 / n as f64
        } else {
            k as f64 / n as f64
        },
        upper_bound: k == 0,
        beta,
        samples: n as u64,
        unsolved: (n - solved.len()) as u64,
    }))
}
