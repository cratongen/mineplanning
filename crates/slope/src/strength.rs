use mineplanning_core::{MineplanningError, ValidationReport};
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

pub(crate) fn invalid(message: impl Into<String>) -> MineplanningError {
    MineplanningError::InvalidInput(message.into())
}

pub(crate) fn check_into_result<T>(
    value: T,
    check: impl FnOnce(&T, &mut ValidationReport),
) -> Result<T, MineplanningError> {
    let mut report = ValidationReport::default();
    check(&value, &mut report);
    report.into_result()?;
    Ok(value)
}

impl DomainStrength {
    pub fn new(
        domain: i32,
        unit_weight_kn_m3: f64,
        model: StrengthModel,
        ru: f64,
        piezometric: Option<Vec<[f64; 2]>>,
    ) -> Result<Self, MineplanningError> {
        check_into_result(
            Self {
                domain,
                unit_weight_kn_m3,
                model,
                ru,
                piezometric,
            },
            Self::check,
        )
    }

    /// Appends every input error of this row to `report` instead of stopping
    /// at the first.
    pub fn check(&self, report: &mut ValidationReport) {
        let d = self.domain;
        let mut bad = |m: String| report.push_error(format!("domain {d}: {m}"));
        if !(self.unit_weight_kn_m3 > 0.0 && self.unit_weight_kn_m3.is_finite()) {
            bad("unit_weight_kn_m3 must be positive and finite".into());
        }
        if !(0.0..1.0).contains(&self.ru) {
            bad("ru must lie in [0, 1)".into());
        }
        if let Some(line) = &self.piezometric {
            if self.ru > 0.0 {
                bad("declare either ru or a piezometric line, not both".into());
            }
            if let Err(e) = check_polyline(line, "piezometric line") {
                bad(message(e));
            }
        }
        match &self.model {
            StrengthModel::MohrCoulomb {
                cohesion_kpa,
                friction_deg,
            } => check_c_phi(*cohesion_kpa, *friction_deg, &mut bad),
            StrengthModel::HoekBrown {
                sigma_ci_kpa,
                gsi,
                mi,
                disturbance,
            } => {
                if !(*sigma_ci_kpa > 0.0 && sigma_ci_kpa.is_finite()) {
                    bad("sigma_ci_kpa must be positive".into());
                }
                if !(*gsi > 0.0 && *gsi <= 100.0) {
                    bad("gsi must lie in (0, 100]".into());
                }
                if !(*mi > 0.0 && mi.is_finite()) {
                    bad("mi must be positive".into());
                }
                if !(0.0..=1.0).contains(disturbance) {
                    bad("disturbance must lie in [0, 1]".into());
                }
            }
            StrengthModel::Bedding {
                dip_deg,
                dip_dir_deg,
                knots,
            } => {
                if !(0.0..=90.0).contains(dip_deg) || !dip_dir_deg.is_finite() {
                    bad("bedding dip must lie in [0, 90] and dip direction be finite".into());
                }
                if knots.len() < 2 {
                    bad("bedding needs at least two (delta, c, phi) knots".into());
                    return;
                }
                if knots[0][0] != 0.0 || knots[knots.len() - 1][0] != 90.0 {
                    bad("bedding knots must run from delta 0 to delta 90 degrees".into());
                }
                if knots.windows(2).any(|w| !(w[1][0] > w[0][0])) {
                    bad("bedding knot deltas must increase strictly".into());
                }
                for k in knots {
                    check_c_phi(k[1], k[2], &mut bad);
                }
            }
        }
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

fn check_c_phi(c: f64, phi: f64, bad: &mut impl FnMut(String)) {
    if !(c >= 0.0 && c.is_finite()) {
        bad("cohesion must be >= 0 and finite".into());
    }
    if !(0.0..90.0).contains(&phi) {
        bad("friction angle must lie in [0, 90)".into());
    }
}

fn message(e: MineplanningError) -> String {
    match e {
        MineplanningError::InvalidInput(m) => m,
        other => other.to_string(),
    }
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

/// Precomputed per-material strength parameters for fast slice evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PreparedModel {
    MohrCoulomb { c: f64, tphi: f64 },
    HoekBrown(HoekBrown),
    Bedding { apparent_dip_deg: f64 },
}

impl PreparedModel {
    pub(crate) fn new(m: &DomainStrength, sliding_azimuth_deg: f64) -> Self {
        match &m.model {
            StrengthModel::MohrCoulomb {
                cohesion_kpa,
                friction_deg,
            } => Self::MohrCoulomb {
                c: *cohesion_kpa,
                tphi: friction_deg.to_radians().tan(),
            },
            StrengthModel::HoekBrown {
                sigma_ci_kpa,
                gsi,
                mi,
                disturbance,
            } => Self::HoekBrown(HoekBrown::new(*sigma_ci_kpa, *gsi, *mi, *disturbance)),
            StrengthModel::Bedding { .. } => Self::Bedding {
                apparent_dip_deg: m.apparent_dip_deg(sliding_azimuth_deg),
            },
        }
    }

    #[inline]
    pub(crate) fn c_tphi(&self, m: &DomainStrength, sigma_n: f64, alpha_rad: f64) -> (f64, f64) {
        match *self {
            Self::MohrCoulomb { c, tphi } => (c, tphi),
            Self::HoekBrown(hb) => hb.tangent_c_tphi(sigma_n),
            Self::Bedding { apparent_dip_deg } => {
                let raw = (alpha_rad.to_degrees() - apparent_dip_deg)
                    .abs()
                    .rem_euclid(180.0);
                let delta = raw.min(180.0 - raw);
                let (c, phi) = m.instantaneous(sigma_n, delta);
                (c, phi.tan())
            }
        }
    }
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
    #[inline]
    pub fn point(&self, s3: f64) -> (f64, f64, f64) {
        let w = (self.mb * s3 / self.sigma_ci + self.s).max(1e-300);
        let w_a = w.powf(self.a);
        let d = self.sigma_ci * w_a;
        let k = 1.0 + self.a * self.mb * (w_a / w);
        let inv_kp1 = 1.0 / (k + 1.0);
        (s3 + d * inv_kp1, d * k.sqrt() * inv_kp1, k)
    }

    /// Inverts `sigma_n(sigma_3) = sigma_n` with safeguarded Newton-Raphson
    /// and returns `(sigma_n, tau, k)` at the converged `sigma_3`.
    #[inline]
    fn solve_point(&self, sigma_n: f64) -> (f64, f64, f64) {
        let mut lo = (-self.s * self.sigma_ci / self.mb).next_up();
        let lo_pt = self.point(lo);
        if sigma_n <= lo_pt.0 {
            return lo_pt;
        }
        let mut hi = sigma_n.max(0.0) + 1.0;
        while self.point(hi).0 < sigma_n {
            hi = 2.0 * hi + 1.0;
        }
        let mut s3 = 0.5 * (lo + hi);
        let tol_sn = 1e-14 * (sigma_n.abs() + 1.0);
        for _ in 0..100 {
            let pt = self.point(s3);
            let err = pt.0 - sigma_n;
            if err < 0.0 {
                lo = s3;
            } else {
                hi = s3;
            }
            if err.abs() <= tol_sn || (hi - lo) <= 1e-14 * (lo.abs() + hi.abs() + 1.0) {
                return pt;
            }
            let k = pt.2;
            let next = if self.a > 0.0 {
                let km1 = k - 1.0;
                let kp1 = k + 1.0;
                let dsn = (2.0 * k * kp1 + ((1.0 - self.a) / self.a) * km1 * km1) / (kp1 * kp1);
                if dsn > 0.0 { s3 - err / dsn } else { f64::NAN }
            } else {
                f64::NAN
            };
            if next > lo && next < hi {
                s3 = next;
            } else {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    return self.point(hi);
                }
                s3 = mid;
            }
        }
        self.point(hi)
    }

    /// Instantaneous `(c, tan(phi))` without trigonometric calls.
    #[inline]
    pub(crate) fn tangent_c_tphi(&self, sigma_n: f64) -> (f64, f64) {
        let (sn, tau, k) = self.solve_point(sigma_n);
        let tphi = (k - 1.0) / (2.0 * k.sqrt());
        (tau - sn * tphi, tphi)
    }

    /// Instantaneous `(c, phi_rad)` of the envelope tangent at normal stress
    /// `sigma_n`; `sigma_n(sigma_3)` increases strictly.
    pub fn tangent(&self, sigma_n: f64) -> (f64, f64) {
        let (sn, tau, k) = self.solve_point(sigma_n);
        let tphi = (k - 1.0) / (2.0 * k.sqrt());
        let phi = ((k - 1.0) / (k + 1.0)).asin();
        (tau - sn * tphi, phi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tangent_bisect_ref(hb: &HoekBrown, sigma_n: f64) -> (f64, f64, f64) {
        let point_ref = |s3: f64| {
            let w = (hb.mb * s3 / hb.sigma_ci + hb.s).max(1e-300);
            let d = hb.sigma_ci * w.powf(hb.a);
            let k = 1.0 + hb.a * hb.mb * w.powf(hb.a - 1.0);
            (s3 + d / (k + 1.0), d * k.sqrt() / (k + 1.0), k)
        };
        let mut lo = -hb.s * hb.sigma_ci / hb.mb;
        let mut hi = sigma_n.max(0.0) + 1.0;
        while point_ref(hi).0 < sigma_n {
            hi = 2.0 * hi + 1.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if point_ref(mid).0 < sigma_n {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (sn, tau, k) = point_ref(hi);
        let phi = ((k - 1.0) / (k + 1.0)).asin();
        let tphi_alg = (k - 1.0) / (2.0 * k.sqrt());
        (tau - sn * tphi_alg, phi, tphi_alg)
    }

    #[test]
    fn hoek_brown_newton_matches_bisection_reference() {
        for &sigma_ci in &[500.0, 25_000.0, 200_000.0] {
            for &gsi in &[5.0, 25.0, 55.0, 85.0, 100.0] {
                for &mi in &[4.0, 12.0, 30.0] {
                    for &d in &[0.0, 0.5, 1.0] {
                        let hb = HoekBrown::new(sigma_ci, gsi, mi, d);
                        let t_cut = -hb.s * hb.sigma_ci / hb.mb;
                        for &sn in &[t_cut - 1.0, t_cut, 0.0, 1.0, 50.0, 500.0, 10_000.0] {
                            let (c_ref, phi_ref, tphi_ref) = tangent_bisect_ref(&hb, sn);
                            let (c_fast, phi_fast) = hb.tangent(sn);
                            let (c_ct, tphi_ct) = hb.tangent_c_tphi(sn);
                            let c_tol = 1e-11 * (c_ref.abs() + 1.0);
                            assert!(
                                (c_fast - c_ref).abs() <= c_tol,
                                "c mismatch: {c_fast} vs {c_ref} at sn={sn}, gsi={gsi}, d={d}"
                            );
                            assert!(
                                (phi_fast - phi_ref).abs() <= 1e-12,
                                "phi mismatch: {phi_fast} vs {phi_ref}"
                            );
                            assert!((c_ct - c_fast).abs() <= 1e-12 * (c_fast.abs() + 1.0));
                            assert!(
                                (tphi_ct - tphi_ref).abs() <= 1e-11 * (tphi_ref.abs() + 1.0),
                                "tphi mismatch: {tphi_ct} vs {tphi_ref}"
                            );
                            if sn >= 0.0 {
                                assert!(
                                    (tphi_ct - phi_ref.tan()).abs()
                                        <= 1e-11 * (phi_ref.tan().abs() + 1.0),
                                    "tphi vs tan(phi) mismatch: {tphi_ct} vs {}",
                                    phi_ref.tan()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bedding_acute_angle_folds_across_90_deg() {
        let knots = vec![[0.0, 5.0, 12.0], [30.0, 15.0, 20.0], [90.0, 60.0, 38.0]];
        let bed = DomainStrength::new(
            1,
            25.0,
            StrengthModel::Bedding {
                dip_deg: 85.0,
                dip_dir_deg: 270.0,
                knots,
            },
            0.0,
            None,
        )
        .unwrap();
        // Sliding east (90 deg) while bedding dips west (270 deg) at 85 deg -> apparent dip = -85 deg.
        let prep = PreparedModel::new(&bed, 90.0);
        // Steep headscarp slice alpha = +68.2 deg: obtuse difference = 153.2 deg, true acute angle = 26.8 deg.
        let alpha_rad = 68.2_f64.to_radians();
        let (c, tphi) = prep.c_tphi(&bed, 100.0, alpha_rad);
        let expected_delta: f64 = 180.0 - (68.2_f64 - (-85.0_f64)).abs();
        let (c_exp, phi_exp) = bed.instantaneous(100.0, expected_delta);
        assert!((expected_delta - 26.8).abs() < 1e-12);
        assert!(
            (c - c_exp).abs() < 1e-12,
            "cohesion {c} != expected {c_exp} at delta={expected_delta}"
        );
        assert!(
            (tphi - phi_exp.tan()).abs() < 1e-12,
            "tan(phi) {tphi} != expected {} at delta={expected_delta}",
            phi_exp.tan()
        );
        // Must NOT clamp to perpendicular intact rock (c = 60, phi = 38 deg).
        assert!(c < 15.0);
    }
}
