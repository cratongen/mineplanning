use mineplanning_core::{BlockGrid, MineplanningError, SlopeSectorTable};
use mineplanning_design::pit_design::{BenchString, StringKind};
use mineplanning_design::topo::Topography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gle::SectionGrid;
use crate::search::Window;

/// One vertical section cut normal to a designed wall.
///
/// Profile `x` runs from the back of the section toward the pit, so the face
/// descends toward `+x`; the plan position of profile `x` is
/// `origin + (back_offset_m - x) * direction`, `direction` the outward wall normal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionCut {
    pub sector: i32,
    pub domain: i32,
    pub wall_azimuth_deg: f64,
    pub origin: [f64; 2],
    pub direction: [f64; 2],
    pub back_offset_m: f64,
    pub wall_height_m: f64,
    pub profile: Vec<[f64; 2]>,
    pub windows: Vec<Window>,
}

/// Sector id: the slope-table row (sorted by domain, then azimuth) whose knot
/// starts the azimuth interval that holds `az`.
fn sector_of(slopes: &SlopeSectorTable, domain: i32, az: f64) -> Result<i32, MineplanningError> {
    let rows = slopes.rows();
    let az = az.rem_euclid(360.0);
    let idx: Vec<usize> = (0..rows.len())
        .filter(|&i| rows[i].domain == domain)
        .collect();
    if idx.is_empty() {
        return Err(MineplanningError::InvalidInput(format!(
            "domain {domain} is not in the slope table"
        )));
    }
    let k = idx
        .iter()
        .rev()
        .find(|&&i| rows[i].azimuth_deg <= az)
        .copied()
        .unwrap_or(*idx.last().unwrap());
    Ok(k as i32)
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Line parameters `s` where `p + s d` crosses the closed ring.
fn crossings(ring: &[[f64; 2]], p: [f64; 2], d: [f64; 2]) -> Vec<f64> {
    let n = ring.len();
    let mut out = Vec::new();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let den = cross(d, e);
        if den.abs() < 1e-14 * (e[0].hypot(e[1]) + 1e-300) {
            continue;
        }
        let ap = [a[0] - p[0], a[1] - p[1]];
        let s = cross(ap, e) / den;
        let t = cross(ap, d) / den;
        if (0.0..1.0).contains(&t) {
            out.push(s);
        }
    }
    out
}

fn signed_area(r: &[[f64; 2]]) -> f64 {
    let n = r.len();
    (0..n).map(|i| cross(r[i], r[(i + 1) % n])).sum::<f64>() * 0.5
}

/// Topography triangles in plan (counter-clockwise) with their vertex
/// elevations, for ground profiles along section lines.
pub struct Ground {
    facets: Vec<([[f64; 2]; 3], [f64; 3], [f64; 4])>,
}

impl Ground {
    pub fn new(topo: &Topography) -> Self {
        let mut facets = Vec::with_capacity(topo.triangles.len());
        for t in &topo.triangles {
            let v = t.map(|i| topo.vertices[i as usize]);
            let mut p = v.map(|q| [q[0], q[1]]);
            let mut z = v.map(|q| q[2]);
            let a2 = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            if a2 == 0.0 {
                continue;
            }
            if a2 < 0.0 {
                p.swap(1, 2);
                z.swap(1, 2);
            }
            let xs = [p[0][0], p[1][0], p[2][0]];
            let ys = [p[0][1], p[1][1], p[2][1]];
            let bb = [
                xs.iter().copied().fold(f64::INFINITY, f64::min),
                ys.iter().copied().fold(f64::INFINITY, f64::min),
                xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ];
            facets.push((p, z, bb));
        }
        Self { facets }
    }

    /// Ground `(s, z)` points, ascending in `s`, along `p + s d` for
    /// `s` in `[s_a, s_b]`: the ends and every crossing of a triangle edge, so
    /// the ground is linear between consecutive points. `Err` where the line
    /// leaves the topography.
    fn profile(&self, p: [f64; 2], d: [f64; 2], s_a: f64, s_b: f64) -> Result<Vec<(f64, f64)>, ()> {
        let a = [p[0] + s_a * d[0], p[1] + s_a * d[1]];
        let b = [p[0] + s_b * d[0], p[1] + s_b * d[1]];
        let ab = sub(b, a);
        let bb = [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[0].max(b[0]),
            a[1].max(b[1]),
        ];
        // (t0, t1, facet) where the segment runs inside a triangle
        let mut spans: Vec<(f64, f64, usize)> = Vec::new();
        for (f, (tri, _, fb)) in self.facets.iter().enumerate() {
            if fb[0] > bb[2] || fb[2] < bb[0] || fb[1] > bb[3] || fb[3] < bb[1] {
                continue;
            }
            let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
            for i in 0..3 {
                let e = sub(tri[(i + 1) % 3], tri[i]);
                // inside where c0 + t c1 >= 0
                let c0 = cross(e, sub(a, tri[i]));
                let c1 = cross(e, ab);
                if c1.abs() < 1e-300 {
                    if c0 < 0.0 {
                        t1 = -1.0;
                    }
                } else if c1 > 0.0 {
                    t0 = t0.max(-c0 / c1);
                } else {
                    t1 = t1.min(-c0 / c1);
                }
            }
            if t1 > t0 {
                spans.push((t0, t1, f));
            }
        }
        spans.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
        let mut reach = 0.0_f64;
        for s in &spans {
            if s.0 > reach + 1e-9 {
                return Err(());
            }
            reach = reach.max(s.1);
        }
        if reach < 1.0 - 1e-9 {
            return Err(());
        }
        let mut ts: Vec<f64> = spans.iter().flat_map(|s| [s.0, s.1]).collect();
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        let height = |f: usize, q: [f64; 2]| {
            let (tri, z, _) = &self.facets[f];
            let w = [
                cross(sub(tri[2], tri[1]), sub(q, tri[1])),
                cross(sub(tri[0], tri[2]), sub(q, tri[2])),
                cross(sub(tri[1], tri[0]), sub(q, tri[0])),
            ];
            (w[0] * z[0] + w[1] * z[1] + w[2] * z[2]) / (w[0] + w[1] + w[2])
        };
        let mut out = Vec::with_capacity(ts.len());
        for &t in &ts {
            let f = spans
                .iter()
                .find(|s| s.0 <= t + 1e-9 && t <= s.1 + 1e-9)
                .map_or(spans[0].2, |s| s.2);
            let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
            out.push((s_a + t * (s_b - s_a), height(f, q)));
        }
        Ok(out)
    }
}

/// Trace of a surface (a phreatic surface, say) along the line of a section,
/// as a polyline in profile `x` with `x` strictly increasing over the whole
/// profile; `None` where the surface does not cover the section line.
pub fn project_surface(surface: &Ground, cut: &SectionCut) -> Option<Vec<[f64; 2]>> {
    let (x0, x1) = (cut.profile[0][0], cut.profile[cut.profile.len() - 1][0]);
    let b = cut.back_offset_m;
    // plan position of profile x is origin + (b - x) * direction
    let trace = surface
        .profile(cut.origin, cut.direction, b - x1, b - x0)
        .ok()?;
    let mut line: Vec<[f64; 2]> = Vec::with_capacity(trace.len());
    for &(s, z) in trace.iter().rev() {
        let x = b - s;
        if line.last().is_none_or(|q| x > q[0]) {
            line.push([x, z]);
        }
    }
    (line.len() >= 2).then_some(line)
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Linear interpolation on `(s, z)` points ascending in `s`, flat past the ends.
fn interp(pts: &[(f64, f64)], s: f64) -> f64 {
    let i = pts.partition_point(|q| q.0 <= s);
    if i == 0 {
        return pts[0].1;
    }
    if i == pts.len() {
        return pts[i - 1].1;
    }
    let (a, b) = (pts[i - 1], pts[i]);
    if b.0 - a.0 <= 0.0 {
        return b.1;
    }
    a.1 + (s - a.0) / (b.0 - a.0) * (b.1 - a.1)
}

struct Cut {
    profile: Vec<[f64; 2]>,
    back: f64,
    crest_x: Vec<f64>,
    toe_x: Vec<f64>,
    elev_crest: Vec<f64>,
    elev_toe: Vec<f64>,
    /// Where the walls meet the ground: profile `x` and elevation.
    day: [f64; 2],
    /// Benches whose toe lies at or below the ground (benches `0..below`).
    below: usize,
    wall_height: f64,
}

const TOL: f64 = 1e-9;

fn cut_profile(
    strings: &[BenchString],
    top: u32,
    p: [f64; 2],
    d: [f64; 2],
    ground: Option<&Ground>,
) -> Result<Cut, String> {
    let at = |bench: u32, kind: StringKind| -> (Vec<f64>, f64) {
        let mut s = Vec::new();
        let mut z = f64::NAN;
        for st in strings
            .iter()
            .filter(|st| st.bench == bench && st.kind == kind)
        {
            s.extend(crossings(&st.coords, p, d));
            z = st.elevation;
        }
        (s, z)
    };
    let where_ = format!("section at ({:.1}, {:.1})", p[0], p[1]);
    let nb = top as usize + 1;
    let (mut crest_s, mut toe_s) = (vec![f64::NAN; nb], vec![f64::NAN; nb]);
    let (mut crest_z, mut toe_z) = (vec![f64::NAN; nb], vec![f64::NAN; nb]);
    let (c0, z0) = at(top, StringKind::Crest);
    let s0 = c0
        .iter()
        .copied()
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))
        .ok_or_else(|| format!("{where_} misses the top crest"))?;
    crest_s[top as usize] = s0;
    crest_z[top as usize] = z0;
    let mut prev = s0;
    for k in (0..=top).rev() {
        for kind in [StringKind::Crest, StringKind::Toe] {
            if k == top && kind == StringKind::Crest {
                continue;
            }
            let (c, z) = at(k, kind);
            // Every bench string ring encloses the floor toe ring, so a line that
            // reaches the floor crosses each ring below the one above it.
            let s = c
                .into_iter()
                .filter(|&s| s <= prev + TOL)
                .max_by(f64::total_cmp)
                .ok_or_else(|| {
                    format!(
                        "{where_} leaves the pit before it reaches the bench {k} {} (the line runs along the wall, as beside a ramp exit)",
                        kind.as_str()
                    )
                })?;
            prev = s;
            if kind == StringKind::Crest {
                crest_s[k as usize] = s;
                crest_z[k as usize] = z;
            } else {
                toe_s[k as usize] = s;
                toe_z[k as usize] = z;
            }
        }
    }
    let ztop = crest_z[top as usize];
    let h_design = ztop - toe_z[0];
    if !(h_design > 0.0) {
        return Err(format!("{where_} has no wall height"));
    }
    let (opp, _) = at(0, StringKind::Toe);
    let floor_w = opp
        .into_iter()
        .filter(|&s| s < toe_s[0] - 1e-6)
        .max_by(f64::total_cmp)
        .map(|s| toe_s[0] - s);
    // Design surface (s, z) ascending in s, from the floor toe to the top crest.
    let mut des: Vec<(f64, f64)> = Vec::with_capacity(2 * nb);
    for k in 0..nb {
        for q in [(toe_s[k], toe_z[k]), (crest_s[k], crest_z[k])] {
            if let Some(last) = des.last() {
                if (q.0 - last.0).abs() <= TOL && (q.1 - last.1).abs() <= TOL {
                    continue;
                }
                if !(q.0 - last.0 > TOL) {
                    return Err(format!("{where_} crosses a vertical or overhanging face"));
                }
            }
            des.push(q);
        }
    }
    // H never exceeds the design height, so this span holds the whole section.
    let s_lo = toe_s[0] - h_design;
    let s_hi = s0 + 1.5 * h_design;
    let gnd: Vec<(f64, f64)> = match ground {
        Some(g) => g
            .profile(p, d, s_lo, s_hi)
            .map_err(|()| format!("{where_} leaves the topography"))?,
        None => vec![(s_lo, ztop), (s_hi, ztop)],
    };
    let dz = |s: f64| interp(&des, s) - interp(&gnd, s);
    if dz(s0) < -TOL {
        return Err(format!("{where_} has its top crest below the ground"));
    }
    // Breakpoints of the wall from the top crest down to the floor toe.
    let mut wall: Vec<f64> = des.iter().map(|q| q.0).collect();
    wall.extend(gnd.iter().map(|q| q.0).filter(|&s| s > toe_s[0] && s < s0));
    wall.sort_by(|a, b| b.total_cmp(a));
    wall.dedup_by(|a, b| (*a - *b).abs() <= TOL);
    // Daylight: the first point below the top crest where the design meets the ground.
    let mut day = None;
    for w in wall.windows(2) {
        let (fa, fb) = (dz(w[0]).max(0.0), dz(w[1]));
        if fb < -TOL {
            day = Some(w[0] + (fa / (fa - fb)).clamp(0.0, 1.0) * (w[1] - w[0]));
            break;
        }
    }
    let s_d = day.ok_or_else(|| {
        format!("{where_} has the ground at or below the floor toe: the wall stands in air")
    })?;
    let z_d = interp(&des, s_d);
    let h = z_d - toe_z[0];
    if !(h > 0.0) {
        return Err(format!("{where_} has no wall height below the ground"));
    }
    let back = (s_d + 1.5 * h).max(s0);
    let s_end = toe_s[0] - h.min(floor_w.unwrap_or(h));
    // Surface: the design below the ground inside the top crest, the ground elsewhere.
    let surf = |s: f64| {
        let g = interp(&gnd, s);
        if s <= s0 { interp(&des, s).min(g) } else { g }
    };
    let mut ss: Vec<f64> = des
        .iter()
        .map(|q| q.0)
        .filter(|&s| s <= s_d + TOL)
        .chain(gnd.iter().map(|q| q.0))
        .chain([s_end, s_d, back])
        .filter(|&s| s >= s_end - TOL && s <= back + TOL)
        .collect();
    ss.sort_by(f64::total_cmp);
    ss.dedup_by(|a, b| (*a - *b).abs() <= TOL);
    // Below the daylight the ground can still dip under the design (a valley
    // across the wall): add the crossings so the surface stays exact.
    let mut extra = Vec::new();
    for w in ss.windows(2) {
        if w[1] > s_d + TOL {
            break;
        }
        let (fa, fb) = (dz(w[0]), dz(w[1]));
        if (fa > TOL && fb < -TOL) || (fa < -TOL && fb > TOL) {
            extra.push(w[0] + fa / (fa - fb) * (w[1] - w[0]));
        }
    }
    ss.extend(extra);
    ss.sort_by(|a, b| b.total_cmp(a));
    ss.dedup_by(|a, b| (*a - *b).abs() <= TOL);
    let profile: Vec<[f64; 2]> = ss.iter().map(|&s| [back - s, surf(s)]).collect();
    let below = (0..nb).filter(|&k| toe_s[k] <= s_d + TOL).count();
    Ok(Cut {
        profile,
        back,
        crest_x: crest_s.iter().map(|s| back - s).collect(),
        toe_x: toe_s.iter().map(|s| back - s).collect(),
        elev_crest: crest_z,
        elev_toe: toe_z,
        day: [back - s_d, z_d],
        below,
        wall_height: h,
    })
}

/// Windows of a cut: the overall slope, plus one inter-ramp window per bench
/// stack when a berm below the ground is wider than `wide` (a ramp crossing).
/// The top of the overall slope and of the highest stack is the daylight point.
fn windows_of(cut: &Cut, wide: f64) -> Vec<Window> {
    let nbn = cut.below;
    let x_end = cut.profile[cut.profile.len() - 1][0];
    let mut windows = vec![Window {
        overall: true,
        x_lo: 0.0,
        x_hi: x_end,
        x_top: cut.day[0],
        y_top: cut.day[1],
        x_toe: cut.toe_x[0],
        y_toe: cut.elev_toe[0],
    }];
    // berm k sits on bench k, between crest k and toe k + 1
    let ramps: Vec<usize> = (0..nbn.saturating_sub(1))
        .filter(|&k| cut.crest_x[k] - cut.toe_x[k + 1] > wide)
        .collect();
    if ramps.is_empty() {
        return windows;
    }
    let mut hi = nbn - 1;
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    for &k in ramps.iter().rev() {
        bounds.push((k + 1, hi));
        hi = k;
    }
    bounds.push((0, hi));
    for (lo, hi) in bounds {
        let (x_top, y_top) = if hi + 1 == nbn {
            (cut.day[0], cut.day[1])
        } else {
            (cut.crest_x[hi], cut.elev_crest[hi])
        };
        windows.push(Window {
            overall: false,
            x_lo: if hi + 1 < nbn { cut.toe_x[hi + 1] } else { 0.0 },
            x_hi: if lo > 0 { cut.crest_x[lo - 1] } else { x_end },
            x_top,
            y_top,
            x_toe: cut.toe_x[lo],
            y_toe: cut.elev_toe[lo],
        });
    }
    windows
}

/// Sections normal to every wall sector of the top crest rings.
///
/// Each run of crest segments in one slope-table sector is sampled every
/// 2 m of crest (every quarter `spacing` when that is shorter). A sample is a
/// candidate when its normal line reaches the floor toe; lines that leave the
/// pit first (the sides of a ramp exit) do not section a wall. One section
/// goes through the candidate with the largest wall height (ties go to the one
/// nearest the middle of the run), and one through the candidate nearest each
/// point every `spacing` metres of crest from it. A run without a candidate is
/// reported as a warning.
///
/// The wall height is the elevation where the wall meets the ground (the top
/// crest without a topography) minus the floor toe elevation. With a
/// topography the profile follows the ground from the daylight point out to
/// 1.5 wall heights behind it (at least to the top crest), and the benches
/// above the ground drop out of the profile and the windows.
///
/// Windows: the overall slope, plus one inter-ramp window per bench stack
/// when a berm in the section is wider than twice the slope-table berm plus
/// one metre (a ramp crossing).
pub fn cut_slope_sections(
    strings: &[BenchString],
    slopes: &SlopeSectorTable,
    spacing: f64,
    topography: Option<&Topography>,
) -> Result<(Vec<SectionCut>, Vec<String>), MineplanningError> {
    if !(spacing > 0.0 && spacing.is_finite()) {
        return Err(MineplanningError::InvalidInput(
            "section spacing must be positive".into(),
        ));
    }
    let top = strings
        .iter()
        .filter(|s| s.kind == StringKind::Crest)
        .map(|s| s.bench)
        .max()
        .ok_or_else(|| MineplanningError::InvalidInput("the design has no crest strings".into()))?;
    let ground = topography.map(Ground::new);
    let step = 2.0_f64.min(0.25 * spacing);
    let mut cuts = Vec::new();
    let mut warnings = Vec::new();
    for ring in strings
        .iter()
        .filter(|s| s.bench == top && s.kind == StringKind::Crest)
    {
        let r = &ring.coords;
        let n = r.len();
        if n < 3 {
            continue;
        }
        let ccw = signed_area(r) > 0.0;
        let mut sector = Vec::with_capacity(n);
        for i in 0..n {
            sector.push(sector_of(slopes, ring.domain[i], ring.azimuth_deg[i])?);
        }
        let start = (0..n)
            .find(|&i| sector[i] != sector[(i + n - 1) % n])
            .unwrap_or(0);
        let seg_len = |i: usize| {
            let (a, b) = (r[i], r[(i + 1) % n]);
            (b[0] - a[0]).hypot(b[1] - a[1])
        };
        let mut i = 0;
        while i < n {
            let first = (start + i) % n;
            let mut count = 1;
            while i + count < n && sector[(start + i + count) % n] == sector[first] {
                count += 1;
            }
            i += count;
            // (chainage along the run, segment, parameter on the segment)
            let mut samples: Vec<(f64, usize, f64)> = Vec::new();
            let mut total = 0.0;
            for k in 0..count {
                let s = (first + k) % n;
                let l = seg_len(s);
                if !(l > 0.0) {
                    continue;
                }
                let m = (l / step).ceil().max(1.0) as usize;
                for j in 0..m {
                    let t = (j as f64 + 0.5) / m as f64;
                    samples.push((total + t * l, s, t));
                }
                total += l;
            }
            if samples.is_empty() {
                continue;
            }
            let tried: Vec<Result<(Cut, [f64; 2], [f64; 2]), String>> = samples
                .par_iter()
                .map(|&(_, s, t)| {
                    let (a, b) = (r[s], r[(s + 1) % n]);
                    let e = [b[0] - a[0], b[1] - a[1]];
                    let le = e[0].hypot(e[1]).max(1e-300);
                    let geo = if ccw {
                        [e[1] / le, -e[0] / le]
                    } else {
                        [-e[1] / le, e[0] / le]
                    };
                    let az = ring.azimuth_deg[s].to_radians();
                    let naz = [az.sin(), az.cos()];
                    let dir = if naz[0] * geo[0] + naz[1] * geo[1] > 0.0 {
                        naz
                    } else {
                        geo
                    };
                    let p = [a[0] + t * e[0], a[1] + t * e[1]];
                    cut_profile(strings, top, p, dir, ground.as_ref()).map(|c| (c, p, dir))
                })
                .collect();
            let ok: Vec<usize> = (0..samples.len()).filter(|&j| tried[j].is_ok()).collect();
            let height = |j: usize| tried[j].as_ref().map_or(f64::NAN, |c| c.0.wall_height);
            let Some(&first_ok) = ok.first() else {
                let a = r[first];
                let why = tried[samples.len() / 2]
                    .as_ref()
                    .err()
                    .cloned()
                    .unwrap_or_default();
                warnings.push(format!(
                    "sector {} wall from ({:.1}, {:.1}) has no section line that reaches the floor toe: {why}",
                    sector[first], a[0], a[1]
                ));
                continue;
            };
            let mid = 0.5 * total;
            let mut best = first_ok;
            for &j in &ok[1..] {
                let (hj, hb) = (height(j), height(best));
                let tie = (hj - hb).abs() <= 1e-9 * hb.abs().max(1.0);
                if (!tie && hj > hb)
                    || (tie && (samples[j].0 - mid).abs() < (samples[best].0 - mid).abs())
                {
                    best = j;
                }
            }
            let cb = samples[best].0;
            let mut picks = vec![best];
            let below = (cb / spacing + 1e-9).floor() as i64;
            let above = ((total - cb) / spacing + 1e-9).floor() as i64;
            for j in -below..=above {
                if j == 0 {
                    continue;
                }
                let target = cb + j as f64 * spacing;
                let near = ok
                    .iter()
                    .copied()
                    .min_by(|&x, &y| {
                        (samples[x].0 - target)
                            .abs()
                            .total_cmp(&(samples[y].0 - target).abs())
                    })
                    .unwrap_or(best);
                picks.push(near);
            }
            picks.sort_unstable();
            picks.dedup();
            for j in picks {
                let Ok((cut, p, dir)) = &tried[j] else {
                    continue;
                };
                let s = samples[j].1;
                let domain = ring.domain[s];
                let az = ring.azimuth_deg[s];
                let (_, _, berm, _) = slopes.face_parameters(domain, az)?;
                let wide = 2.0 * berm.max(slopes.min_berm_width(domain, az)?) + 1.0;
                cuts.push(SectionCut {
                    sector: sector[s],
                    domain,
                    wall_azimuth_deg: az,
                    origin: *p,
                    direction: *dir,
                    back_offset_m: cut.back,
                    wall_height_m: cut.wall_height,
                    profile: cut.profile.clone(),
                    windows: windows_of(cut, wide),
                });
            }
        }
    }
    Ok((cuts, warnings))
}

/// Domain codes of a block model on the plane of a section, as a
/// [`SectionGrid`] over `codes` (sorted distinct domains, one material each).
///
/// Breaks fall where the section line crosses block edges in plan and at
/// every bench elevation of the model. Columns outside the model, blocks
/// outside a masked layout, blocks with code `-1`, and blocks wholly above
/// the ground of their column take `fallback` (the wall domain of the cut).
pub fn block_section_grid(
    grid: &BlockGrid,
    domain: &[i32],
    cut: &SectionCut,
    fallback: i32,
) -> Result<(SectionGrid, Vec<i32>), MineplanningError> {
    if domain.len() != grid.n_blocks() {
        return Err(MineplanningError::InvalidInput(format!(
            "domain has {} codes for {} blocks",
            domain.len(),
            grid.n_blocks()
        )));
    }
    let prof = &cut.profile;
    let (x0, x1) = (prof[0][0], prof[prof.len() - 1][0]);
    let plan = |x: f64| {
        let s = cut.back_offset_m - x;
        [
            cut.origin[0] + s * cut.direction[0],
            cut.origin[1] + s * cut.direction[1],
        ]
    };
    let mut xb = Vec::new();
    let count = [grid.nx(), grid.ny()];
    for axis in 0..2 {
        let d = -cut.direction[axis];
        if d.abs() < 1e-12 {
            continue;
        }
        let a = plan(0.0)[axis];
        for k in 0..=count[axis] {
            let x = (grid.origin[axis] + f64::from(k) * grid.size[axis] - a) / d;
            if x > x0 && x < x1 {
                xb.push(x);
            }
        }
    }
    xb.sort_by(f64::total_cmp);
    xb.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let zb: Vec<f64> = (0..=grid.nz())
        .map(|k| grid.origin[2] + f64::from(k) * grid.size[2])
        .collect();
    let ground = |x: f64| {
        let mut lo = 0;
        while lo + 1 < prof.len() && prof[lo + 1][0] <= x {
            lo += 1;
        }
        if lo + 1 >= prof.len() {
            return prof[prof.len() - 1][1];
        }
        let (p, q) = (prof[lo], prof[lo + 1]);
        p[1] + (x - p[0]) / (q[0] - p[0]) * (q[1] - p[1])
    };
    let mut raw = Vec::with_capacity((xb.len() + 1) * (zb.len() + 1));
    let mut edges = vec![f64::NEG_INFINITY];
    edges.extend(xb.iter().copied());
    edges.push(f64::INFINITY);
    for w in edges.windows(2) {
        let (a, b) = (w[0].max(x0), w[1].min(x1));
        let mid = 0.5 * (a + b);
        let top = prof
            .iter()
            .filter(|p| p[0] > a && p[0] < b)
            .map(|p| p[1])
            .fold(ground(a).max(ground(b)), f64::max);
        let pt = plan(mid);
        let ix = ((pt[0] - grid.origin[0]) / grid.size[0]).floor();
        let iy = ((pt[1] - grid.origin[1]) / grid.size[1]).floor();
        for band in 0..=zb.len() {
            let code = if band == 0 || band == zb.len() || zb[band - 1] >= top {
                fallback
            } else {
                // ix, iy are cell indices within i32 range or rejected by node_at
                let node = if ix.abs() < 1e9 && iy.abs() < 1e9 {
                    grid.node_at(ix as i32, iy as i32, band as i32 - 1)
                } else {
                    None
                };
                match node.map(|n| domain[n as usize]) {
                    Some(c) if c >= 0 => c,
                    _ => fallback,
                }
            };
            raw.push(code);
        }
    }
    let mut codes = raw.clone();
    codes.sort_unstable();
    codes.dedup();
    let material = raw
        .iter()
        .map(|c| codes.binary_search(c).unwrap_or_default())
        .collect();
    Ok((
        SectionGrid {
            x_breaks: xb,
            z_breaks: zb,
            material,
        },
        codes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_core::{AzimuthInterp, SlopeSectorRow};

    const RUN: f64 = 3.639_702_342_662_023_5; // 10 m / tan(70 deg)

    fn square(bench: u32, kind: StringKind, z: f64, a: f64) -> BenchString {
        BenchString {
            bench,
            elevation: z,
            kind,
            ring: 0,
            coords: vec![[-a, -a], [a, -a], [a, a], [-a, a]],
            domain: vec![1; 4],
            azimuth_deg: vec![180.0, 90.0, 0.0, 270.0],
            offset_m: vec![0.0; 4],
            pinned: vec![false; 4],
        }
    }

    /// Four 10 m benches with 6 m berms around a 40 m square floor, top crest at 40 m.
    fn pit() -> Vec<BenchString> {
        let mut out = Vec::new();
        let mut a = 20.0;
        for k in 0..4 {
            let z = 10.0 * f64::from(k);
            out.push(square(k, StringKind::Toe, z, a));
            a += RUN;
            out.push(square(k, StringKind::Crest, z + 10.0, a));
            a += 6.0;
        }
        out
    }

    fn table() -> SlopeSectorTable {
        let row = SlopeSectorRow {
            domain: 1,
            azimuth_deg: 0.0,
            face_angle_deg: 70.0,
            bench_height_m: 10.0,
            berm_width_m: 6.0,
            min_berm_width_m: 4.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        };
        SlopeSectorTable::new(vec![row], AzimuthInterp::Linear).unwrap()
    }

    fn tilted(z0: f64, gx: f64) -> Topography {
        let v = |x: f64, y: f64| [x, y, z0 + gx * x];
        Topography::new(
            vec![
                v(-500.0, -500.0),
                v(500.0, -500.0),
                v(500.0, 500.0),
                v(-500.0, 500.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
    }

    #[test]
    fn ground_profile_follows_the_plane_and_stops_at_its_edge() {
        let g = Ground::new(&tilted(25.0, 0.1));
        let pts = g.profile([0.0, 0.0], [0.6, 0.8], -100.0, 100.0).unwrap();
        assert!(pts.len() >= 3); // the ends and the shared diagonal
        for (s, z) in pts {
            assert!((z - (25.0 + 0.1 * 0.6 * s)).abs() < 1e-12);
        }
        assert!(g.profile([0.0, 0.0], [1.0, 0.0], 0.0, 600.0).is_err());
    }

    #[test]
    fn flat_ground_keeps_the_top_crest() {
        let (cuts, warnings) = cut_slope_sections(&pit(), &table(), 1e6, None).unwrap();
        assert!(warnings.is_empty());
        // one run for the whole ring: one section, on the straight wall nearest its middle
        assert_eq!(cuts.len(), 1);
        let c = &cuts[0];
        assert_eq!(c.wall_height_m, 40.0);
        assert_eq!(c.windows.len(), 1);
        assert!((c.profile[0][1] - 40.0).abs() < 1e-12);
        let p = &c.profile;
        assert!((p[1][0] - p[0][0] - 60.0).abs() < 1e-9); // 1.5 H behind the crest
    }

    #[test]
    fn tilted_ground_sets_the_daylight_and_the_highest_wall() {
        let pit = pit();
        let (cuts, warnings) =
            cut_slope_sections(&pit, &table(), 1e6, Some(&tilted(25.0, 0.1))).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(cuts.len(), 1);
        let c = &cuts[0];
        // The east wall stands highest. It meets the ground on the bench 2 face,
        // z = 20 + (x - x_toe2) 10 / RUN = 25 + 0.1 x.
        assert!((c.direction[0] - 1.0).abs() < 1e-12);
        let x_toe2 = 20.0 + 2.0 * (RUN + 6.0);
        let slope = 10.0 / RUN;
        let x_day = (5.0 + slope * x_toe2) / (slope - 0.1);
        let z_day = 25.0 + 0.1 * x_day;
        assert!(
            (c.wall_height_m - z_day).abs() < 1e-9,
            "{} {z_day}",
            c.wall_height_m
        );
        let plan_x = |x: f64| c.origin[0] + (c.back_offset_m - x) * c.direction[0];
        let w = &c.windows[0];
        assert!((plan_x(w.x_top) - x_day).abs() < 1e-9 && (w.y_top - z_day).abs() < 1e-9);
        for q in c.profile.iter().filter(|q| q[0] <= w.x_top + 1e-9) {
            assert!((q[1] - (25.0 + 0.1 * plan_x(q[0]))).abs() < 1e-9);
        }
        assert!(w.x_top >= 1.5 * c.wall_height_m - 1e-9);
        // every sampled east-wall section has the same height; no other wall is higher
        let (all, _) = cut_slope_sections(&pit, &table(), 2.0, Some(&tilted(25.0, 0.1))).unwrap();
        let top = all
            .iter()
            .map(|s| s.wall_height_m)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((top - c.wall_height_m).abs() < 1e-9);
        assert!(all.iter().any(|s| s.wall_height_m < c.wall_height_m - 5.0));
    }
}
