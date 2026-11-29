use serde::{Deserialize, Serialize};

use crate::error::{MineplanningError, ValidationReport};

/// How wall azimuth is turned into an inter-ramp angle between sector knots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AzimuthInterp {
    #[serde(rename = "cosine")]
    Cosine,
    #[serde(rename = "linear")]
    Linear,
    #[serde(rename = "none")]
    Stepped,
}

impl AzimuthInterp {
    pub fn parse(text: &str) -> Result<Self, MineplanningError> {
        match text {
            "cosine" => Ok(Self::Cosine),
            "linear" => Ok(Self::Linear),
            "none" => Ok(Self::Stepped),
            other => Err(MineplanningError::InvalidInput(format!(
                "slope interpolation {other:?} is not cosine, linear, or none"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Linear => "linear",
            Self::Stepped => "none",
        }
    }
}

/// One geotechnical knot before the table fills a missing inter-ramp angle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeSectorRow {
    pub domain: i32,
    pub azimuth_deg: f64,
    pub face_angle_deg: f64,
    pub bench_height_m: f64,
    pub berm_width_m: f64,
    pub min_berm_width_m: f64,
    pub inter_ramp_deg: Option<f64>,
    pub ramp_allowance_deg: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct StoredRow {
    domain: i32,
    azimuth_deg: f64,
    face_angle_deg: f64,
    bench_height_m: f64,
    berm_width_m: f64,
    min_berm_width_m: f64,
    inter_ramp_deg: f64,
    ramp_allowance_deg: Option<f64>,
}

/// Domain-by-azimuth slope table. Rows for one domain share a bench height.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeSectorTable {
    interp: AzimuthInterp,
    rows: Vec<StoredRow>,
}

impl SlopeSectorTable {
    pub fn new(
        rows: Vec<SlopeSectorRow>,
        interp: AzimuthInterp,
    ) -> Result<Self, MineplanningError> {
        validate(&rows, interp).into_result()?;
        let mut stored = Vec::with_capacity(rows.len());
        for row in rows {
            let beta = row.inter_ramp_deg.unwrap_or_else(|| {
                bench_angle_deg(row.face_angle_deg, row.bench_height_m, row.berm_width_m)
            });
            stored.push(StoredRow {
                domain: row.domain,
                azimuth_deg: row.azimuth_deg,
                face_angle_deg: row.face_angle_deg,
                bench_height_m: row.bench_height_m,
                berm_width_m: row.berm_width_m,
                min_berm_width_m: row.min_berm_width_m,
                inter_ramp_deg: beta,
                ramp_allowance_deg: row.ramp_allowance_deg,
            });
        }
        stored.sort_by(|a, b| {
            a.domain
                .cmp(&b.domain)
                .then(a.azimuth_deg.total_cmp(&b.azimuth_deg))
        });
        Ok(Self {
            interp,
            rows: stored,
        })
    }

    pub fn validate(rows: &[SlopeSectorRow], interp: AzimuthInterp) -> ValidationReport {
        validate(rows, interp)
    }

    pub fn interp(&self) -> AzimuthInterp {
        self.interp
    }

    pub fn rows(&self) -> Vec<SlopeSectorRow> {
        self.rows
            .iter()
            .map(|r| SlopeSectorRow {
                domain: r.domain,
                azimuth_deg: r.azimuth_deg,
                face_angle_deg: r.face_angle_deg,
                bench_height_m: r.bench_height_m,
                berm_width_m: r.berm_width_m,
                min_berm_width_m: r.min_berm_width_m,
                inter_ramp_deg: Some(r.inter_ramp_deg),
                ramp_allowance_deg: r.ramp_allowance_deg,
            })
            .collect()
    }

    pub fn is_constant_angle(
        &self,
        domain: i32,
        use_ramp_allowance: bool,
    ) -> Result<bool, MineplanningError> {
        let rows = self.domain_rows(domain)?;
        let first = knot_beta(&rows[0], use_ramp_allowance);
        Ok(rows
            .iter()
            .all(|r| (knot_beta(r, use_ramp_allowance) - first).abs() <= 1e-12))
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let raw: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a SlopeSectorTable JSON: {e}"))
        })?;
        let inputs = raw
            .rows
            .iter()
            .map(|r| SlopeSectorRow {
                domain: r.domain,
                azimuth_deg: r.azimuth_deg,
                face_angle_deg: r.face_angle_deg,
                bench_height_m: r.bench_height_m,
                berm_width_m: r.berm_width_m,
                min_berm_width_m: r.min_berm_width_m,
                inter_ramp_deg: Some(r.inter_ramp_deg),
                ramp_allowance_deg: r.ramp_allowance_deg,
            })
            .collect();
        Self::new(inputs, raw.interp)
    }

    pub fn has_domain(&self, domain: i32) -> bool {
        self.rows.iter().any(|r| r.domain == domain)
    }

    /// Smallest effective inter-ramp angle. Ramp allowance counts when `use_ramp_allowance` is set.
    pub fn min_angle_deg(&self, use_ramp_allowance: bool) -> f64 {
        self.rows
            .iter()
            .map(|r| knot_beta(r, use_ramp_allowance))
            .fold(f64::INFINITY, f64::min)
    }

    pub fn inter_ramp_angle(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
        use_ramp_allowance: bool,
    ) -> Result<f64, MineplanningError> {
        if !wall_azimuth_deg.is_finite() {
            return Err(MineplanningError::InvalidInput(
                "wall azimuth is not finite".into(),
            ));
        }
        let rows = self.domain_rows(domain)?;
        Ok(interpolate(
            rows,
            self.interp,
            wall_azimuth_deg,
            use_ramp_allowance,
        ))
    }

    /// `(face_angle_deg, bench_height_m, berm_width_m, clamped)`.
    ///
    /// Face angle and minimum berm come from the sector that contains the azimuth
    /// (stepped, not interpolated). Berm width is the width that realises the
    /// interpolated inter-ramp angle, ignoring ramp allowance.
    pub fn face_parameters(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> Result<(f64, f64, f64, bool), MineplanningError> {
        if !wall_azimuth_deg.is_finite() {
            return Err(MineplanningError::InvalidInput(
                "wall azimuth is not finite".into(),
            ));
        }
        let rows = self.domain_rows(domain)?;
        let (k, _, _) = bracket(rows, wall_azimuth_deg);
        let row = &rows[k];
        let beta = interpolate(rows, self.interp, wall_azimuth_deg, false);
        let alpha = row.face_angle_deg.to_radians();
        let beta_r = beta.to_radians();
        let berm = row.bench_height_m * (1.0 / beta_r.tan() - 1.0 / alpha.tan());
        if berm < row.min_berm_width_m {
            Ok((
                row.face_angle_deg,
                row.bench_height_m,
                row.min_berm_width_m,
                true,
            ))
        } else {
            Ok((row.face_angle_deg, row.bench_height_m, berm, false))
        }
    }

    /// Minimum berm width of the sector that contains the azimuth (stepped).
    pub fn min_berm_width(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> Result<f64, MineplanningError> {
        if !wall_azimuth_deg.is_finite() {
            return Err(MineplanningError::InvalidInput(
                "wall azimuth is not finite".into(),
            ));
        }
        let rows = self.domain_rows(domain)?;
        let (k, _, _) = bracket(rows, wall_azimuth_deg);
        Ok(rows[k].min_berm_width_m)
    }

    fn domain_rows(&self, domain: i32) -> Result<&[StoredRow], MineplanningError> {
        let start = self
            .rows
            .iter()
            .position(|r| r.domain == domain)
            .ok_or_else(|| {
                MineplanningError::InvalidInput(format!(
                    "domain {domain} is not in the slope table"
                ))
            })?;
        let end = self.rows[start..]
            .iter()
            .position(|r| r.domain != domain)
            .map(|n| start + n)
            .unwrap_or(self.rows.len());
        Ok(&self.rows[start..end])
    }
}

pub fn bench_angle_deg(face_angle_deg: f64, bench_height_m: f64, berm_width_m: f64) -> f64 {
    let alpha = face_angle_deg.to_radians();
    let denom = bench_height_m / alpha.tan() + berm_width_m;
    (bench_height_m / denom).atan().to_degrees()
}

fn validate(rows: &[SlopeSectorRow], _interp: AzimuthInterp) -> ValidationReport {
    let mut report = ValidationReport::default();
    if rows.is_empty() {
        report.push_error("slope table has no rows");
        return report;
    }
    for (i, row) in rows.iter().enumerate() {
        let tag = format!(
            "row {i} (domain {}, azimuth {})",
            row.domain, row.azimuth_deg
        );
        if !row.azimuth_deg.is_finite() || !(0.0..360.0).contains(&row.azimuth_deg) {
            report.push_error(format!("{tag} azimuth must be finite and in [0, 360)"));
        }
        if !row.face_angle_deg.is_finite()
            || !(row.face_angle_deg > 0.0 && row.face_angle_deg < 90.0)
        {
            report.push_error(format!(
                "{tag} face angle must be finite and in (0, 90) degrees"
            ));
        }
        if !row.bench_height_m.is_finite() || row.bench_height_m <= 0.0 {
            report.push_error(format!("{tag} bench height must be finite and > 0"));
        }
        if !row.berm_width_m.is_finite() || row.berm_width_m < 0.0 {
            report.push_error(format!("{tag} berm width must be finite and >= 0"));
        }
        if !row.min_berm_width_m.is_finite()
            || row.min_berm_width_m < 0.0
            || row.min_berm_width_m > row.berm_width_m
        {
            report.push_error(format!(
                "{tag} minimum berm width must be finite and in [0, berm width]"
            ));
        }
        let face_ok = row.face_angle_deg.is_finite()
            && row.face_angle_deg > 0.0
            && row.face_angle_deg < 90.0
            && row.bench_height_m.is_finite()
            && row.bench_height_m > 0.0
            && row.berm_width_m.is_finite()
            && row.berm_width_m >= 0.0;
        if face_ok {
            let beta_bench =
                bench_angle_deg(row.face_angle_deg, row.bench_height_m, row.berm_width_m);
            let beta = row.inter_ramp_deg.unwrap_or(beta_bench);
            if !beta.is_finite() {
                report.push_error(format!("{tag} inter-ramp angle is not finite"));
            } else if (beta - beta_bench).abs() > 0.05 {
                report.push_error(format!(
                    "{tag} inter-ramp angle {beta} differs from the bench angle {beta_bench} by more than 0.05 degrees"
                ));
            } else if !(beta > 0.0 && beta < row.face_angle_deg) {
                report.push_error(format!("{tag} inter-ramp angle must be in (0, face angle)"));
            }
            if let Some(allow) = row.ramp_allowance_deg
                && (!allow.is_finite() || !(allow > 0.0 && allow < beta))
            {
                report.push_error(format!(
                    "{tag} ramp allowance must be finite and flatter than the inter-ramp angle"
                ));
            }
        } else if let Some(allow) = row.ramp_allowance_deg
            && !allow.is_finite()
        {
            report.push_error(format!("{tag} ramp allowance is not finite"));
        }
    }

    let mut grouped: Vec<(i32, Vec<usize>)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if let Some((_, idxs)) = grouped.iter_mut().find(|(d, _)| *d == row.domain) {
            idxs.push(i);
        } else {
            grouped.push((row.domain, vec![i]));
        }
    }
    for (domain, idxs) in grouped {
        let height = rows[idxs[0]].bench_height_m;
        for &i in &idxs[1..] {
            if rows[i].bench_height_m != height {
                report.push_error(format!(
                    "domain {domain} mixes bench heights {} and {}",
                    height, rows[i].bench_height_m
                ));
            }
        }
        let mut azimuths: Vec<f64> = idxs
            .iter()
            .map(|&i| rows[i].azimuth_deg)
            .filter(|a| a.is_finite() && (0.0..360.0).contains(a))
            .collect();
        azimuths.sort_by(f64::total_cmp);
        for pair in azimuths.windows(2) {
            if pair[1] <= pair[0] {
                report.push_error(format!(
                    "domain {domain} azimuths must be strictly increasing in [0, 360)"
                ));
                break;
            }
        }
    }
    report
}

fn knot_beta(row: &StoredRow, use_ramp_allowance: bool) -> f64 {
    if use_ramp_allowance && let Some(allow) = row.ramp_allowance_deg {
        return allow;
    }
    row.inter_ramp_deg
}

fn bracket(rows: &[StoredRow], azimuth_deg: f64) -> (usize, usize, f64) {
    let n = rows.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    let theta = azimuth_deg.rem_euclid(360.0);
    let last = n - 1;
    if theta >= rows[last].azimuth_deg || theta < rows[0].azimuth_deg {
        let span = (rows[0].azimuth_deg + 360.0) - rows[last].azimuth_deg;
        let delta = if theta >= rows[last].azimuth_deg {
            theta - rows[last].azimuth_deg
        } else {
            theta + 360.0 - rows[last].azimuth_deg
        };
        return (last, 0, delta / span);
    }
    let mut k = 0;
    for i in 0..last {
        if rows[i].azimuth_deg <= theta && theta < rows[i + 1].azimuth_deg {
            k = i;
            break;
        }
    }
    let span = rows[k + 1].azimuth_deg - rows[k].azimuth_deg;
    (k, k + 1, (theta - rows[k].azimuth_deg) / span)
}

fn weight(interp: AzimuthInterp, t: f64) -> f64 {
    match interp {
        AzimuthInterp::Cosine => 0.5 * (1.0 - (std::f64::consts::PI * t).cos()),
        AzimuthInterp::Linear => t,
        AzimuthInterp::Stepped => 0.0,
    }
}

fn interpolate(rows: &[StoredRow], interp: AzimuthInterp, azimuth_deg: f64, use_ramp: bool) -> f64 {
    let (k, next, t) = bracket(rows, azimuth_deg);
    let beta_k = knot_beta(&rows[k], use_ramp);
    if rows.len() == 1 {
        return beta_k;
    }
    let beta_n = knot_beta(&rows[next], use_ramp);
    beta_k + weight(interp, t) * (beta_n - beta_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(azimuth: f64, face: f64, berm: f64, beta: f64) -> SlopeSectorRow {
        SlopeSectorRow {
            domain: 1,
            azimuth_deg: azimuth,
            face_angle_deg: face,
            bench_height_m: 10.0,
            berm_width_m: berm,
            min_berm_width_m: 0.5,
            inter_ramp_deg: Some(beta),
            ramp_allowance_deg: None,
        }
    }

    fn berm_for(face: f64, beta: f64) -> f64 {
        let a = face.to_radians();
        let b = beta.to_radians();
        10.0 * (1.0 / b.tan() - 1.0 / a.tan())
    }

    #[test]
    fn cosine_midpoints_are_the_knot_average() {
        let rows = vec![
            row(0.0, 70.0, berm_for(70.0, 40.0), 40.0),
            row(90.0, 70.0, berm_for(70.0, 45.0), 45.0),
            row(180.0, 70.0, berm_for(70.0, 50.0), 50.0),
            row(270.0, 80.0, berm_for(80.0, 55.0), 55.0),
        ];
        let table = SlopeSectorTable::new(rows, AzimuthInterp::Cosine).unwrap();
        assert!((table.inter_ramp_angle(1, 0.0, true).unwrap() - 40.0).abs() < 1e-12);
        assert!((table.inter_ramp_angle(1, 45.0, true).unwrap() - 42.5).abs() < 1e-12);
        assert!((table.inter_ramp_angle(1, 315.0, true).unwrap() - 47.5).abs() < 1e-12);
        let a = table.inter_ramp_angle(1, 359.999, true).unwrap();
        let b = table.inter_ramp_angle(1, 0.001, true).unwrap();
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }

    #[test]
    fn five_bad_rows_are_one_report() {
        let rows = vec![
            SlopeSectorRow {
                domain: 1,
                azimuth_deg: 400.0,
                face_angle_deg: 65.0,
                bench_height_m: 10.0,
                berm_width_m: 6.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            },
            SlopeSectorRow {
                domain: 2,
                azimuth_deg: 0.0,
                face_angle_deg: 95.0,
                bench_height_m: 10.0,
                berm_width_m: 6.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            },
            SlopeSectorRow {
                domain: 3,
                azimuth_deg: 0.0,
                face_angle_deg: 65.0,
                bench_height_m: -1.0,
                berm_width_m: 6.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            },
            SlopeSectorRow {
                domain: 4,
                azimuth_deg: 0.0,
                face_angle_deg: 65.0,
                bench_height_m: 10.0,
                berm_width_m: 2.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            },
            SlopeSectorRow {
                domain: 5,
                azimuth_deg: 0.0,
                face_angle_deg: 65.0,
                bench_height_m: 10.0,
                berm_width_m: 6.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: Some(10.0),
                ramp_allowance_deg: None,
            },
        ];
        let report = SlopeSectorTable::validate(&rows, AzimuthInterp::Cosine);
        assert!(report.error_count() >= 5, "{}", report.error_count());
        assert!(SlopeSectorTable::new(rows, AzimuthInterp::Cosine).is_err());
    }
}
