use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::{MineplanningError, ValidationReport, from_json_str, to_json_string};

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

/// Precomputed per-domain lookup arrays so azimuth queries avoid linear scans,
/// redundant trigonometry, and repeated `rem_euclid` / `bracket` work.
#[derive(Clone, Debug)]
struct DomainEntry {
    domain: i32,
    row_start: usize,
    azimuths: Vec<f64>,
    inv_span: Vec<f64>,
    beta_no_ramp: Vec<f64>,
    beta_ramp: Vec<f64>,
    cot_face: Vec<f64>,
    is_constant_no_ramp: bool,
    is_constant_ramp: bool,
    const_beta_no_ramp: f64,
    const_beta_ramp: f64,
    const_cot_beta_no_ramp: f64,
}

const DIRECT_DOMAIN_LIMIT: i32 = 256;
const DOMAIN_ABSENT: u32 = u32::MAX;

#[derive(Clone, Debug, Default)]
struct DomainCache {
    entries: Vec<DomainEntry>,
    /// Direct lookup table for dense non-negative domain codes in `0..256`.
    /// Empty when any domain lies outside `0..256`.
    direct: Vec<u32>,
    min_no_ramp: f64,
    min_ramp: f64,
}

impl DomainCache {
    fn build(rows: &[SlopeSectorRow]) -> Self {
        let mut entries = Vec::new();
        let mut min_no_ramp = f64::INFINITY;
        let mut min_ramp = f64::INFINITY;
        let mut i = 0;
        while i < rows.len() {
            let domain = rows[i].domain;
            let start = i;
            while i < rows.len() && rows[i].domain == domain {
                i += 1;
            }
            let slice = &rows[start..i];
            let n = slice.len();
            let mut azimuths = Vec::with_capacity(n);
            let mut beta_no_ramp = Vec::with_capacity(n);
            let mut beta_ramp = Vec::with_capacity(n);
            let mut cot_face = Vec::with_capacity(n);
            for r in slice {
                azimuths.push(r.azimuth_deg);
                let b_no = r.inter_ramp_deg.unwrap_or_else(|| {
                    bench_angle_deg(r.face_angle_deg, r.bench_height_m, r.berm_width_m)
                });
                let b_ra = r.ramp_allowance_deg.unwrap_or(b_no);
                beta_no_ramp.push(b_no);
                beta_ramp.push(b_ra);
                cot_face.push(1.0 / r.face_angle_deg.to_radians().tan());
                if b_no < min_no_ramp {
                    min_no_ramp = b_no;
                }
                if b_ra < min_ramp {
                    min_ramp = b_ra;
                }
            }
            let mut inv_span = Vec::with_capacity(n);
            if n == 1 {
                inv_span.push(0.0);
            } else {
                for k in 0..n - 1 {
                    inv_span.push(1.0 / (azimuths[k + 1] - azimuths[k]));
                }
                inv_span.push(1.0 / ((azimuths[0] + 360.0) - azimuths[n - 1]));
            }
            let const_beta_no_ramp = beta_no_ramp[0];
            let const_beta_ramp = beta_ramp[0];
            let is_constant_no_ramp = beta_no_ramp
                .iter()
                .all(|&b| (b - const_beta_no_ramp).abs() <= 1e-12);
            let is_constant_ramp = beta_ramp
                .iter()
                .all(|&b| (b - const_beta_ramp).abs() <= 1e-12);
            let const_cot_beta_no_ramp = 1.0 / const_beta_no_ramp.to_radians().tan();
            entries.push(DomainEntry {
                domain,
                row_start: start,
                azimuths,
                inv_span,
                beta_no_ramp,
                beta_ramp,
                cot_face,
                is_constant_no_ramp,
                is_constant_ramp,
                const_beta_no_ramp,
                const_beta_ramp,
                const_cot_beta_no_ramp,
            });
        }
        // Rows constructed via `SlopeSectorTable::new` are already sorted by domain.
        // Keep `entries` sorted even if deserialized directly from unsorted JSON.
        if entries.windows(2).any(|w| w[0].domain > w[1].domain) {
            entries.sort_by_key(|e| e.domain);
        }
        let all_small = !entries.is_empty()
            && entries
                .iter()
                .all(|e| e.domain >= 0 && e.domain < DIRECT_DOMAIN_LIMIT);
        let direct = if all_small {
            let max_d = entries.last().map_or(0, |e| e.domain) as usize;
            let mut table = vec![DOMAIN_ABSENT; max_d + 1];
            for (pos, e) in entries.iter().enumerate() {
                table[e.domain as usize] = pos as u32;
            }
            table
        } else {
            Vec::new()
        };
        Self {
            entries,
            direct,
            min_no_ramp,
            min_ramp,
        }
    }

    #[inline]
    fn get(&self, domain: i32) -> Option<&DomainEntry> {
        if !self.direct.is_empty() {
            let idx = domain as usize;
            if domain >= 0 && idx < self.direct.len() {
                let pos = self.direct[idx];
                if pos != DOMAIN_ABSENT {
                    return Some(&self.entries[pos as usize]);
                }
            }
            return None;
        }
        self.entries
            .binary_search_by_key(&domain, |e| e.domain)
            .ok()
            .map(|pos| &self.entries[pos])
    }
}

#[derive(Deserialize)]
struct SlopeSectorTableWire {
    interp: AzimuthInterp,
    rows: Vec<SlopeSectorRow>,
}

/// Domain-by-azimuth slope table. Rows for one domain share a bench height.
#[derive(Clone, Debug, Serialize)]
pub struct SlopeSectorTable {
    interp: AzimuthInterp,
    rows: Vec<SlopeSectorRow>,
    #[serde(skip)]
    cache: DomainCache,
}

impl PartialEq for SlopeSectorTable {
    fn eq(&self, other: &Self) -> bool {
        self.interp == other.interp && self.rows == other.rows
    }
}

impl<'de> Deserialize<'de> for SlopeSectorTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = SlopeSectorTableWire::deserialize(deserializer)?;
        let cache = DomainCache::build(&wire.rows);
        Ok(Self {
            interp: wire.interp,
            rows: wire.rows,
            cache,
        })
    }
}

impl SlopeSectorTable {
    pub fn new(
        mut rows: Vec<SlopeSectorRow>,
        interp: AzimuthInterp,
    ) -> Result<Self, MineplanningError> {
        validate(&rows, interp).into_result()?;
        for row in &mut rows {
            if row.inter_ramp_deg.is_none() {
                row.inter_ramp_deg = Some(bench_angle_deg(
                    row.face_angle_deg,
                    row.bench_height_m,
                    row.berm_width_m,
                ));
            }
        }
        rows.sort_by(|a, b| {
            a.domain
                .cmp(&b.domain)
                .then(a.azimuth_deg.total_cmp(&b.azimuth_deg))
        });
        let cache = DomainCache::build(&rows);
        Ok(Self {
            interp,
            rows,
            cache,
        })
    }

    pub fn validate(rows: &[SlopeSectorRow], interp: AzimuthInterp) -> ValidationReport {
        validate(rows, interp)
    }

    #[inline]
    pub fn interp(&self) -> AzimuthInterp {
        self.interp
    }

    pub fn rows(&self) -> Vec<SlopeSectorRow> {
        self.rows.clone()
    }

    /// Borrowed view of the stored, sorted sector rows without cloning.
    #[inline]
    pub fn rows_slice(&self) -> &[SlopeSectorRow] {
        &self.rows
    }

    #[inline]
    pub fn is_constant_angle(
        &self,
        domain: i32,
        use_ramp_allowance: bool,
    ) -> Result<bool, MineplanningError> {
        let entry = self.domain_entry(domain)?;
        Ok(if use_ramp_allowance {
            entry.is_constant_ramp
        } else {
            entry.is_constant_no_ramp
        })
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let raw: SlopeSectorTableWire = from_json_str(text, "SlopeSectorTable")?;
        Self::new(raw.rows, raw.interp)
    }

    #[inline]
    pub fn has_domain(&self, domain: i32) -> bool {
        self.cache.get(domain).is_some()
    }

    /// Smallest effective inter-ramp angle. Ramp allowance counts when `use_ramp_allowance` is set.
    #[inline]
    pub fn min_angle_deg(&self, use_ramp_allowance: bool) -> f64 {
        if use_ramp_allowance {
            self.cache.min_ramp
        } else {
            self.cache.min_no_ramp
        }
    }

    #[inline]
    pub fn inter_ramp_angle(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
        use_ramp_allowance: bool,
    ) -> Result<f64, MineplanningError> {
        let entry = self.domain_entry_for_azimuth(domain, wall_azimuth_deg)?;
        if use_ramp_allowance {
            if entry.is_constant_ramp {
                return Ok(entry.const_beta_ramp);
            }
            let (k, next, t) = bracket_cached(&entry.azimuths, &entry.inv_span, wall_azimuth_deg);
            let beta_k = entry.beta_ramp[k];
            let beta_n = entry.beta_ramp[next];
            Ok(beta_k + weight(self.interp, t) * (beta_n - beta_k))
        } else {
            if entry.is_constant_no_ramp {
                return Ok(entry.const_beta_no_ramp);
            }
            let (k, next, t) = bracket_cached(&entry.azimuths, &entry.inv_span, wall_azimuth_deg);
            let beta_k = entry.beta_no_ramp[k];
            let beta_n = entry.beta_no_ramp[next];
            Ok(beta_k + weight(self.interp, t) * (beta_n - beta_k))
        }
    }

    /// `(face_angle_deg, bench_height_m, berm_width_m, clamped)`.
    ///
    /// Face angle and minimum berm come from the sector that contains the azimuth
    /// (stepped, not interpolated). Berm width is the width that realises the
    /// interpolated inter-ramp angle, ignoring ramp allowance.
    #[inline]
    pub fn face_parameters(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> Result<(f64, f64, f64, bool), MineplanningError> {
        let entry = self.domain_entry_for_azimuth(domain, wall_azimuth_deg)?;
        let (k, next, t) = if entry.azimuths.len() == 1 {
            (0, 0, 0.0)
        } else {
            bracket_cached(&entry.azimuths, &entry.inv_span, wall_azimuth_deg)
        };
        let row = &self.rows[entry.row_start + k];
        let cot_beta = if entry.is_constant_no_ramp {
            entry.const_cot_beta_no_ramp
        } else {
            let beta_k = entry.beta_no_ramp[k];
            let beta_n = entry.beta_no_ramp[next];
            let beta = beta_k + weight(self.interp, t) * (beta_n - beta_k);
            1.0 / beta.to_radians().tan()
        };
        let berm = row.bench_height_m * (cot_beta - entry.cot_face[k]);
        let clamped = berm < row.min_berm_width_m;
        Ok((
            row.face_angle_deg,
            row.bench_height_m,
            if clamped { row.min_berm_width_m } else { berm },
            clamped,
        ))
    }

    /// Minimum berm width of the sector that contains the azimuth (stepped).
    #[inline]
    pub fn min_berm_width(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> Result<f64, MineplanningError> {
        let entry = self.domain_entry_for_azimuth(domain, wall_azimuth_deg)?;
        let k = if entry.azimuths.len() == 1 {
            0
        } else {
            bracket_cached(&entry.azimuths, &entry.inv_span, wall_azimuth_deg).0
        };
        Ok(self.rows[entry.row_start + k].min_berm_width_m)
    }

    #[inline]
    fn domain_entry_for_azimuth(
        &self,
        domain: i32,
        wall_azimuth_deg: f64,
    ) -> Result<&DomainEntry, MineplanningError> {
        if !wall_azimuth_deg.is_finite() {
            return Err(MineplanningError::InvalidInput(
                "wall azimuth is not finite".into(),
            ));
        }
        self.domain_entry(domain)
    }

    #[inline]
    fn domain_entry(&self, domain: i32) -> Result<&DomainEntry, MineplanningError> {
        self.cache.get(domain).ok_or_else(|| {
            MineplanningError::InvalidInput(format!("domain {domain} is not in the slope table"))
        })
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
        let alpha_ok =
            row.face_angle_deg.is_finite() && row.face_angle_deg > 0.0 && row.face_angle_deg < 90.0;
        let height_ok = row.bench_height_m.is_finite() && row.bench_height_m > 0.0;
        let berm_ok = row.berm_width_m.is_finite() && row.berm_width_m >= 0.0;
        if !alpha_ok {
            report.push_error(format!(
                "{tag} face angle must be finite and in (0, 90) degrees"
            ));
        }
        if !height_ok {
            report.push_error(format!("{tag} bench height must be finite and > 0"));
        }
        if !berm_ok {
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
        if alpha_ok && height_ok && berm_ok {
            let beta_bench =
                bench_angle_deg(row.face_angle_deg, row.bench_height_m, row.berm_width_m);
            let beta = row.inter_ramp_deg.unwrap_or(beta_bench);
            if !beta.is_finite() {
                report.push_error(format!("{tag} inter-ramp angle is not finite"));
            } else if (beta - beta_bench).abs() > 0.05 {
                report.push_error(format!(
                    "{tag} inter-ramp angle {beta} differs from the bench angle {beta_bench} by more than 0.05 degrees"
                ));
            } else if !(beta > 0.0 && beta <= row.face_angle_deg + 1e-9) {
                report.push_error(format!("{tag} inter-ramp angle must be in (0, face angle]"));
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

    let mut grouped: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        grouped.entry(row.domain).or_default().push(i);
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

#[inline]
fn bracket_cached(azimuths: &[f64], inv_span: &[f64], azimuth_deg: f64) -> (usize, usize, f64) {
    let n = azimuths.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    let theta = if (0.0..360.0).contains(&azimuth_deg) {
        azimuth_deg
    } else {
        azimuth_deg.rem_euclid(360.0)
    };
    let last = n - 1;
    if theta >= azimuths[last] || theta < azimuths[0] {
        let delta = if theta >= azimuths[last] {
            theta - azimuths[last]
        } else {
            theta + 360.0 - azimuths[last]
        };
        return (last, 0, delta * inv_span[last]);
    }
    let next = azimuths.partition_point(|&a| a <= theta);
    let k = next - 1;
    (k, next, (theta - azimuths[k]) * inv_span[k])
}

#[inline]
fn weight(interp: AzimuthInterp, t: f64) -> f64 {
    match interp {
        AzimuthInterp::Cosine => 0.5 * (1.0 - (std::f64::consts::PI * t).cos()),
        AzimuthInterp::Linear => t,
        AzimuthInterp::Stepped => 0.0,
    }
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
    fn cached_direct_and_binary_search_domains_and_serde_roundtrip() {
        let mut r1 = row(0.0, 70.0, berm_for(70.0, 45.0), 45.0);
        r1.domain = -5;
        let mut r2 = row(90.0, 75.0, berm_for(75.0, 45.0), 45.0);
        r2.domain = -5;
        let mut r3 = row(0.0, 70.0, berm_for(70.0, 40.0), 40.0);
        r3.domain = 300;
        let mut r4 = row(180.0, 70.0, berm_for(70.0, 50.0), 50.0);
        r4.domain = 300;

        let table = SlopeSectorTable::new(vec![r3, r1, r4, r2], AzimuthInterp::Linear).unwrap();
        assert_eq!(table.rows_slice(), table.rows().as_slice());
        assert!(table.has_domain(-5));
        assert!(table.has_domain(300));
        assert!(!table.has_domain(1));
        assert!(table.is_constant_angle(-5, false).unwrap());
        assert!(!table.is_constant_angle(300, false).unwrap());
        assert_eq!(table.inter_ramp_angle(-5, 123.0, false).unwrap(), 45.0);
        assert_eq!(table.inter_ramp_angle(-5, -720.0, true).unwrap(), 45.0);
        assert!((table.inter_ramp_angle(300, 90.0, false).unwrap() - 45.0).abs() < 1e-12);
        assert!((table.min_angle_deg(false) - 40.0).abs() < 1e-12);

        // Direct serde Deserialize rebuilds cache and preserves PartialEq and JSON shape.
        let json = table.to_json().unwrap();
        let direct: SlopeSectorTable = serde_json::from_str(&json).unwrap();
        assert_eq!(direct, table);
        assert_eq!(direct.to_json().unwrap(), json);
        assert_eq!(direct.inter_ramp_angle(-5, 45.0, false).unwrap(), 45.0);
        assert!((direct.inter_ramp_angle(300, 90.0, false).unwrap() - 45.0).abs() < 1e-12);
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

    #[test]
    fn zero_berm_width_is_accepted_with_ira_equal_to_face_angle() {
        let row = SlopeSectorRow {
            domain: 1,
            azimuth_deg: 0.0,
            face_angle_deg: 65.0,
            bench_height_m: 10.0,
            berm_width_m: 0.0,
            min_berm_width_m: 0.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        };
        let table = SlopeSectorTable::new(vec![row], AzimuthInterp::Cosine).unwrap();
        let ira = table.inter_ramp_angle(1, 0.0, false).unwrap();
        assert!((ira - 65.0).abs() < 1e-12);
    }
}
