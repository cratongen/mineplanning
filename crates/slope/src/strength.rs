use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

/// Unit weight of water (kN/m3).
pub const GAMMA_W: f64 = 9.81;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StrengthModel {
    MohrCoulomb {
        cohesion_kpa: f64,
        friction_deg: f64,
    },
    /// Generalized Hoek-Brown (2002), linearised per slice by Balmer's tangent.
    HoekBrown {
        sigma_ci_kpa: f64,
        gsi: f64,
        mi: f64,
        disturbance: f64,
    },
    /// Knots `[delta_deg, cohesion_kpa, friction_deg]`, `delta` the angle between
    /// the slice base and the apparent bedding dip, from 0 to 90 degrees.
    Bedding {
        dip_deg: f64,
        dip_dir_deg: f64,
        knots: Vec<[f64; 3]>,
    },
}

/// Strength, unit weight, and pore pressure of one geotechnical domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainStrength {
    pub domain: i32,
    pub unit_weight_kn_m3: f64,
    pub model: StrengthModel,
    pub ru: f64,
    /// Piezometric line in section coordinates, `x` strictly increasing.
    pub piezometric: Option<Vec<[f64; 2]>>,
}

fn invalid(message: String) -> MineplanningError {
    MineplanningError::InvalidInput(message)
}

impl DomainStrength {
    pub fn new(
        domain: i32,
        unit_weight_kn_m3: f64,
        model: StrengthModel,
        ru: f64,
        piezometric: Option<Vec<[f64; 2]>>,
    ) -> Result<Self, MineplanningError> {
        let d = domain;
        if !(unit_weight_kn_m3 > 0.0 && unit_weight_kn_m3.is_finite()) {
            return Err(invalid(format!(
                "domain {d}: unit_weight_kn_m3 must be positive and finite"
            )));
        }
        if !(0.0..1.0).contains(&ru) {
            return Err(invalid(format!("domain {d}: ru must lie in [0, 1)")));
        }
        if let Some(line) = &piezometric {
            if ru > 0.0 {
                return Err(invalid(format!(
                    "domain {d}: declare either ru or a piezometric line, not both"
                )));
            }
            check_polyline(line, &format!("domain {d} piezometric line"))?;
        }
        match &model {
            StrengthModel::MohrCoulomb {
                cohesion_kpa,
                friction_deg,
            } => check_c_phi(d, *cohesion_kpa, *friction_deg)?,
            StrengthModel::HoekBrown {
                sigma_ci_kpa,
                gsi,
                mi,
                disturbance,
            } => {
                if !(*sigma_ci_kpa > 0.0 && sigma_ci_kpa.is_finite()) {
                    return Err(invalid(format!(
                        "domain {d}: sigma_ci_kpa must be positive"
                    )));
                }
                if !(*gsi > 0.0 && *gsi <= 100.0) {
                    return Err(invalid(format!("domain {d}: gsi must lie in (0, 100]")));
                }
                if !(*mi > 0.0 && mi.is_finite()) {
                    return Err(invalid(format!("domain {d}: mi must be positive")));
                }
                if !(0.0..=1.0).contains(disturbance) {
                    return Err(invalid(format!(
                        "domain {d}: disturbance must lie in [0, 1]"
                    )));
                }
            }
            StrengthModel::Bedding {
                dip_deg,
                dip_dir_deg,
                knots,
            } => {
                if !(0.0..=90.0).contains(dip_deg) || !dip_dir_deg.is_finite() {
                    return Err(invalid(format!(
                        "domain {d}: bedding dip must lie in [0, 90] and dip direction be finite"
                    )));
                }
                if knots.len() < 2 {
                    return Err(invalid(format!(
                        "domain {d}: bedding needs at least two (delta, c, phi) knots"
                    )));
                }
                if knots[0][0] != 0.0 || knots[knots.len() - 1][0] != 90.0 {
                    return Err(invalid(format!(
                        "domain {d}: bedding knots must run from delta 0 to delta 90 degrees"
                    )));
                }
                for w in knots.windows(2) {
                    if !(w[1][0] > w[0][0]) {
                        return Err(invalid(format!(
                            "domain {d}: bedding knot deltas must increase strictly"
                        )));
                    }
                }
                for k in knots {
                    check_c_phi(d, k[1], k[2])?;
                }
            }
        }
        Ok(Self {
            domain,
            unit_weight_kn_m3,
            model,
            ru,
            piezometric,
        })
    }

    pub fn is_hoek_brown(&self) -> bool {
        matches!(self.model, StrengthModel::HoekBrown { .. })
    }

    /// Instantaneous `(c, phi_rad)` at effective normal stress `sigma_n`
    /// (Mohr-Coulomb and Hoek-Brown) or at angle `delta_deg` to the bedding.
    pub fn instantaneous(&self, sigma_n: f64, delta_deg: f64) -> (f64, f64) {
        match &self.model {
            StrengthModel::MohrCoulomb {
                cohesion_kpa,
                friction_deg,
            } => (*cohesion_kpa, friction_deg.to_radians()),
            StrengthModel::HoekBrown {
                sigma_ci_kpa,
                gsi,
                mi,
                disturbance,
            } => HoekBrown::new(*sigma_ci_kpa, *gsi, *mi, *disturbance).tangent(sigma_n),
            StrengthModel::Bedding { knots, .. } => {
                let dlt = delta_deg.clamp(0.0, 90.0);
                let k = knots
                    .windows(2)
                    .position(|w| dlt <= w[1][0])
                    .unwrap_or(knots.len() - 2);
                let (a, b) = (knots[k], knots[k + 1]);
                let t = (dlt - a[0]) / (b[0] - a[0]);
                (
                    a[1] + t * (b[1] - a[1]),
                    (a[2] + t * (b[2] - a[2])).to_radians(),
                )
            }
        }
    }

    /// Apparent bedding dip (degrees, positive down toward the sliding
    /// direction) in a section whose mass slides toward `sliding_azimuth_deg`.
    pub fn apparent_dip_deg(&self, sliding_azimuth_deg: f64) -> f64 {
        match &self.model {
            StrengthModel::Bedding {
                dip_deg,
                dip_dir_deg,
                ..
            } => (dip_deg.to_radians().tan()
                * (dip_dir_deg - sliding_azimuth_deg).to_radians().cos())
            .atan()
            .to_degrees(),
            _ => 0.0,
        }
    }
}

fn check_c_phi(d: i32, c: f64, phi: f64) -> Result<(), MineplanningError> {
    if !(c >= 0.0 && c.is_finite()) {
        return Err(invalid(format!(
            "domain {d}: cohesion must be >= 0 and finite"
        )));
    }
    if !(0.0..90.0).contains(&phi) {
        return Err(invalid(format!(
            "domain {d}: friction angle must lie in [0, 90)"
        )));
    }
    Ok(())
}

pub fn check_polyline_pub(line: &[[f64; 2]], what: &str) -> Result<(), MineplanningError> {
    check_polyline(line, what)
}

pub(crate) fn check_polyline(line: &[[f64; 2]], what: &str) -> Result<(), MineplanningError> {
    if line.len() < 2 {
        return Err(invalid(format!("{what} needs at least two points")));
    }
    if line.iter().any(|p| !(p[0].is_finite() && p[1].is_finite())) {
        return Err(invalid(format!("{what} has a non-finite coordinate")));
    }
    if line.windows(2).any(|w| !(w[1][0] > w[0][0])) {
        return Err(invalid(format!("{what} x must increase strictly")));
    }
    Ok(())
}

/// Generalized Hoek-Brown constants (Hoek, Carranza-Torres, and Corkum, 2002).
#[derive(Clone, Copy, Debug)]
pub struct HoekBrown {
    pub sigma_ci: f64,
    pub mb: f64,
    pub s: f64,
    pub a: f64,
}

impl HoekBrown {
    pub fn new(sigma_ci: f64, gsi: f64, mi: f64, d: f64) -> Self {
        Self {
            sigma_ci,
            mb: mi * ((gsi - 100.0) / (28.0 - 14.0 * d)).exp(),
            s: ((gsi - 100.0) / (9.0 - 3.0 * d)).exp(),
            a: 0.5 + ((-gsi / 15.0).exp() - (-20.0f64 / 3.0).exp()) / 6.0,
        }
    }

    /// Balmer's Mohr-circle tangent point `(sigma_n, tau, k)` at `sigma_3`.
    pub fn point(&self, s3: f64) -> (f64, f64, f64) {
        let w = (self.mb * s3 / self.sigma_ci + self.s).max(1e-300);
        let d = self.sigma_ci * w.powf(self.a);
        let k = 1.0 + self.a * self.mb * w.powf(self.a - 1.0);
        (s3 + d / (k + 1.0), d * k.sqrt() / (k + 1.0), k)
    }

    /// Instantaneous `(c, phi_rad)` of the envelope tangent at normal stress
    /// `sigma_n`; `sigma_n(sigma_3)` increases strictly, so bisection inverts it.
    pub fn tangent(&self, sigma_n: f64) -> (f64, f64) {
        let mut lo = -self.s * self.sigma_ci / self.mb;
        let mut hi = sigma_n.max(0.0) + 1.0;
        while self.point(hi).0 < sigma_n {
            hi = 2.0 * hi + 1.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if self.point(mid).0 < sigma_n {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (sn, tau, k) = self.point(hi);
        let phi = ((k - 1.0) / (k + 1.0)).asin();
        (tau - sn * phi.tan(), phi)
    }
}
