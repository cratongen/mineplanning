use mineplanning_core::{BlockGrid, MineplanningError, SlopeSectorTable};
use mineplanning_design::pit_design::{BenchString, StringKind};
use mineplanning_design::topo::Topography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gle::{SectionGrid, interp, interp_cursor};
use crate::search::Window;
use crate::strength::invalid;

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
        return Err(invalid(format!(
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

/// Appends line parameters `s` where `p + s d` crosses the closed ring.
fn crossings_into(ring: &[[f64; 2]], p: [f64; 2], d: [f64; 2], out: &mut Vec<f64>) {
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let den = cross(d, e);
        if den.abs() < 1e-14 * ((e[0] * e[0] + e[1] * e[1]).sqrt() + 1e-300) {
            continue;
        }
        let ap = [a[0] - p[0], a[1] - p[1]];
        let inv_den = 1.0 / den;
        let t = cross(ap, d) * inv_den;
        if (0.0..1.0).contains(&t) {
            out.push(cross(ap, e) * inv_den);
        }
    }
}

fn signed_area(r: &[[f64; 2]]) -> f64 {
    let n = r.len();
    (0..n).map(|i| cross(r[i], r[(i + 1) % n])).sum::<f64>() * 0.5
}

struct Facet {
    tri: [[f64; 2]; 3],
    z0: f64,
    gx: f64,
    gy: f64,
    bb: [f64; 4],
}

impl Facet {
    #[inline]
    fn height(&self, q: [f64; 2]) -> f64 {
        self.z0 + self.gx * (q[0] - self.tri[0][0]) + self.gy * (q[1] - self.tri[0][1])
    }
}

struct GroundGrid {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    dx: f64,
    dy: f64,
    inv_dx: f64,
    inv_dy: f64,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    items: Vec<u32>,
    large_facets: Vec<u32>,
}

impl GroundGrid {
    fn build(facets: &[Facet]) -> Self {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for f in facets {
            min_x = min_x.min(f.bb[0]);
            min_y = min_y.min(f.bb[1]);
            max_x = max_x.max(f.bb[2]);
            max_y = max_y.max(f.bb[3]);
        }
        let span_x = (max_x - min_x).max(1e-9);
        let span_y = (max_y - min_y).max(1e-9);
        let target = (facets.len() as f64).max(1.0);
        let aspect = (span_x / span_y).clamp(1.0 / 64.0, 64.0);
        let nx = ((target * aspect).sqrt().round() as usize).clamp(1, 256);
        let ny = ((target / aspect).sqrt().round() as usize).clamp(1, 256);
        let dx = span_x / nx as f64;
        let dy = span_y / ny as f64;
        let inv_dx = nx as f64 / span_x;
        let inv_dy = ny as f64 / span_y;
        let n_cells = nx * ny;
        let mut counts = vec![0u32; n_cells];
        let mut large_facets = Vec::new();

        let cell_range = |bb: [f64; 4]| {
            let ix0 = (((bb[0] - min_x) * inv_dx - 1e-9).floor() as isize).clamp(0, nx as isize - 1)
                as usize;
            let ix1 = (((bb[2] - min_x) * inv_dx + 1e-9).floor() as isize).clamp(0, nx as isize - 1)
                as usize;
            let iy0 = (((bb[1] - min_y) * inv_dy - 1e-9).floor() as isize).clamp(0, ny as isize - 1)
                as usize;
            let iy1 = (((bb[3] - min_y) * inv_dy + 1e-9).floor() as isize).clamp(0, ny as isize - 1)
                as usize;
            (ix0, ix1, iy0, iy1)
        };

        for (fi, f) in facets.iter().enumerate() {
            let (ix0, ix1, iy0, iy1) = cell_range(f.bb);
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 256 {
                large_facets.push(fi as u32);
                continue;
            }
            for iy in iy0..=iy1 {
                let row = iy * nx;
                for ix in ix0..=ix1 {
                    counts[row + ix] += 1;
                }
            }
        }

        let mut offsets = vec![0u32; n_cells + 1];
        for c in 0..n_cells {
            offsets[c + 1] = offsets[c] + counts[c];
        }
        let mut items = vec![0u32; offsets[n_cells] as usize];
        let mut write = offsets[..n_cells].to_vec();
        for (fi, f) in facets.iter().enumerate() {
            let (ix0, ix1, iy0, iy1) = cell_range(f.bb);
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 256 {
                continue;
            }
            for iy in iy0..=iy1 {
                let row = iy * nx;
                for ix in ix0..=ix1 {
                    let cell = row + ix;
                    let pos = write[cell] as usize;
                    items[pos] = fi as u32;
                    write[cell] += 1;
                }
            }
        }

        Self {
            min_x,
            min_y,
            max_x,
            max_y,
            dx,
            dy,
            inv_dx,
            inv_dy,
            nx,
            ny,
            offsets,
            items,
            large_facets,
        }
    }

    /// Collects candidate facet indices along segment `a -> b` via 2D DDA.
    /// Returns `false` if the segment lies completely outside the grid bbox.
    fn collect_candidates(&self, a: [f64; 2], ab: [f64; 2], out: &mut Vec<u32>) -> bool {
        let eps_x = 1e-9 * (self.max_x - self.min_x).max(1.0);
        let eps_y = 1e-9 * (self.max_y - self.min_y).max(1.0);
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        for (orig, dir, lo, hi) in [
            (a[0], ab[0], self.min_x - eps_x, self.max_x + eps_x),
            (a[1], ab[1], self.min_y - eps_y, self.max_y + eps_y),
        ] {
            if dir.abs() < 1e-30 {
                if orig < lo || orig > hi {
                    return false;
                }
            } else {
                let inv = 1.0 / dir;
                let mut ta = (lo - orig) * inv;
                let mut tb = (hi - orig) * inv;
                if ta > tb {
                    std::mem::swap(&mut ta, &mut tb);
                }
                t0 = t0.max(ta);
                t1 = t1.min(tb);
                if t0 > t1 {
                    return false;
                }
            }
        }
        let p0 = [a[0] + t0 * ab[0], a[1] + t0 * ab[1]];
        let p1 = [a[0] + t1 * ab[0], a[1] + t1 * ab[1]];
        let mut ix =
            (((p0[0] - self.min_x) * self.inv_dx).floor() as isize).clamp(0, self.nx as isize - 1);
        let mut iy =
            (((p0[1] - self.min_y) * self.inv_dy).floor() as isize).clamp(0, self.ny as isize - 1);
        let end_ix =
            (((p1[0] - self.min_x) * self.inv_dx).floor() as isize).clamp(0, self.nx as isize - 1);
        let end_iy =
            (((p1[1] - self.min_y) * self.inv_dy).floor() as isize).clamp(0, self.ny as isize - 1);

        let step_x: isize = if end_ix >= ix { 1 } else { -1 };
        let step_y: isize = if end_iy >= iy { 1 } else { -1 };
        let (mut t_max_x, t_delta_x) = if ab[0].abs() > 1e-30 {
            let next_x = self.min_x + (if step_x > 0 { ix + 1 } else { ix }) as f64 * self.dx;
            ((next_x - a[0]) / ab[0], (self.dx / ab[0]).abs())
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
        let (mut t_max_y, t_delta_y) = if ab[1].abs() > 1e-30 {
            let next_y = self.min_y + (if step_y > 0 { iy + 1 } else { iy }) as f64 * self.dy;
            ((next_y - a[1]) / ab[1], (self.dy / ab[1]).abs())
        } else {
            (f64::INFINITY, f64::INFINITY)
        };

        out.clear();
        loop {
            let cell = (iy as usize) * self.nx + (ix as usize);
            let s = self.offsets[cell] as usize;
            let e = self.offsets[cell + 1] as usize;
            out.extend_from_slice(&self.items[s..e]);
            if ix == end_ix && iy == end_iy {
                break;
            }
            if (t_max_x < t_max_y && ix != end_ix) || iy == end_iy {
                ix += step_x;
                t_max_x += t_delta_x;
            } else {
                iy += step_y;
                t_max_y += t_delta_y;
            }
        }
        out.extend_from_slice(&self.large_facets);
        out.sort_unstable();
        out.dedup();
        true
    }
}

/// Topography triangles in plan (counter-clockwise) with their precomputed
/// plane equations and 2D spatial grid, for ground profiles along section lines.
pub struct Ground {
    facets: Vec<Facet>,
    grid: Option<GroundGrid>,
}

impl Ground {
    pub fn new(topo: &Topography) -> Self {
        let mut facets = Vec::with_capacity(topo.triangles.len());
        for t in &topo.triangles {
            let v = t.map(|i| topo.vertices[i as usize]);
            let mut p = v.map(|q| [q[0], q[1]]);
            let mut z = v.map(|q| q[2]);
            let mut a2 = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            if a2 == 0.0 {
                continue;
            }
            if a2 < 0.0 {
                p.swap(1, 2);
                z.swap(1, 2);
                a2 = -a2;
            }
            let e1 = sub(p[1], p[0]);
            let e2 = sub(p[2], p[0]);
            let dz1 = z[1] - z[0];
            let dz2 = z[2] - z[0];
            let inv_a2 = 1.0 / a2;
            let gx = (dz1 * e2[1] - dz2 * e1[1]) * inv_a2;
            let gy = (dz2 * e1[0] - dz1 * e2[0]) * inv_a2;
            let bb = [
                p[0][0].min(p[1][0]).min(p[2][0]),
                p[0][1].min(p[1][1]).min(p[2][1]),
                p[0][0].max(p[1][0]).max(p[2][0]),
                p[0][1].max(p[1][1]).max(p[2][1]),
            ];
            facets.push(Facet {
                tri: p,
                z0: z[0],
                gx,
                gy,
                bb,
            });
        }
        let grid = (facets.len() > 32).then(|| GroundGrid::build(&facets));
        Self { facets, grid }
    }

    #[inline]
    fn clip_facet(facet: &Facet, a: [f64; 2], ab: [f64; 2], bb: [f64; 4]) -> Option<(f64, f64)> {
        let fb = facet.bb;
        if fb[0] > bb[2] || fb[2] < bb[0] || fb[1] > bb[3] || fb[3] < bb[1] {
            return None;
        }
        let tri = &facet.tri;
        let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
        for i in 0..3 {
            let e = sub(tri[(i + 1) % 3], tri[i]);
            // inside where c0 + t c1 >= 0
            let c0 = cross(e, sub(a, tri[i]));
            let c1 = cross(e, ab);
            if c1.abs() < 1e-300 {
                if c0 < 0.0 {
                    return None;
                }
            } else if c1 > 0.0 {
                t0 = t0.max(-c0 / c1);
            } else {
                t1 = t1.min(-c0 / c1);
            }
        }
        (t1 > t0).then_some((t0, t1))
    }

    /// Ground `[s, z]` points, ascending in `s`, along `p + s d` for
    /// `s` in `[s_a, s_b]`: the ends and every crossing of a triangle edge, so
    /// the ground is linear between consecutive points. `Err` where the line
    /// leaves the topography.
    fn profile(&self, p: [f64; 2], d: [f64; 2], s_a: f64, s_b: f64) -> Result<Vec<[f64; 2]>, ()> {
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
        if let Some(grid) = &self.grid {
            let mut candidates = Vec::new();
            if !grid.collect_candidates(a, ab, &mut candidates) {
                return Err(());
            }
            for fi in candidates {
                let f = fi as usize;
                if let Some((t0, t1)) = Self::clip_facet(&self.facets[f], a, ab, bb) {
                    spans.push((t0, t1, f));
                }
            }
        } else {
            for (f, facet) in self.facets.iter().enumerate() {
                if let Some((t0, t1)) = Self::clip_facet(facet, a, ab, bb) {
                    spans.push((t0, t1, f));
                }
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
        sort_dedup(&mut ts, 1e-12, false);
        let mut out = Vec::with_capacity(ts.len());
        let mut sp = 0usize;
        let ds = s_b - s_a;
        for &t in &ts {
            while sp < spans.len() && spans[sp].1 + 1e-9 < t {
                sp += 1;
            }
            let mut idx = sp;
            let f = loop {
                if idx >= spans.len() || spans[idx].0 > t + 1e-9 {
                    break spans[0].2;
                }
                if spans[idx].1 + 1e-9 >= t {
                    break spans[idx].2;
                }
                idx += 1;
            };
            let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
            out.push([s_a + t * ds, self.facets[f].height(q)]);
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
    for &[s, z] in trace.iter().rev() {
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

fn sort_dedup(xs: &mut Vec<f64>, tol: f64, descending: bool) {
    if descending {
        xs.sort_by(|a, b| b.total_cmp(a));
    } else {
        xs.sort_by(f64::total_cmp);
    }
    xs.dedup_by(|a, b| (*a - *b).abs() <= tol);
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

struct StringIndex<'a> {
    crest: Vec<Vec<&'a BenchString>>,
    toe: Vec<Vec<&'a BenchString>>,
}

impl<'a> StringIndex<'a> {
    fn build(strings: &'a [BenchString], top: u32) -> Self {
        let nb = top as usize + 1;
        let mut crest = vec![Vec::new(); nb];
        let mut toe = vec![Vec::new(); nb];
        for st in strings {
            let b = st.bench as usize;
            if b >= nb {
                continue;
            }
            match st.kind {
                StringKind::Crest => crest[b].push(st),
                StringKind::Toe => toe[b].push(st),
            }
        }
        Self { crest, toe }
    }

    #[inline]
    fn group(&self, bench: u32, kind: StringKind) -> &[&'a BenchString] {
        match kind {
            StringKind::Crest => &self.crest[bench as usize],
            StringKind::Toe => &self.toe[bench as usize],
        }
    }
}

fn cut_profile(
    index: &StringIndex<'_>,
    top: u32,
    p: [f64; 2],
    d: [f64; 2],
    ground: Option<&Ground>,
) -> Result<Cut, String> {
    let mut s_buf: Vec<f64> = Vec::with_capacity(8);
    let fill_crossings = |bench: u32, kind: StringKind, buf: &mut Vec<f64>| -> f64 {
        buf.clear();
        let mut z = f64::NAN;
        for st in index.group(bench, kind) {
            crossings_into(&st.coords, p, d, buf);
            z = st.elevation;
        }
        z
    };
    let where_ = format!("section at ({:.1}, {:.1})", p[0], p[1]);
    let nb = top as usize + 1;
    let (mut crest_s, mut toe_s) = (vec![f64::NAN; nb], vec![f64::NAN; nb]);
    let (mut crest_z, mut toe_z) = (vec![f64::NAN; nb], vec![f64::NAN; nb]);
    let z0 = fill_crossings(top, StringKind::Crest, &mut s_buf);
    let s0 = s_buf
        .iter()
        .copied()
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))
        .ok_or_else(|| format!("{where_} misses the top crest"))?;
    crest_s[top as usize] = s0;
    crest_z[top as usize] = z0;
    let mut prev = s0;
    let mut floor_w = None;
    for k in (0..=top).rev() {
        for kind in [StringKind::Crest, StringKind::Toe] {
            if k == top && kind == StringKind::Crest {
                continue;
            }
            let z = fill_crossings(k, kind, &mut s_buf);
            // Every bench string ring encloses the floor toe ring, so a line that
            // reaches the floor crosses each ring below the one above it.
            let s = s_buf
                .iter()
                .copied()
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
                if k == 0 {
                    floor_w = s_buf
                        .iter()
                        .copied()
                        .filter(|&c| c < s - 1e-6)
                        .max_by(f64::total_cmp)
                        .map(|c| s - c);
                }
            }
        }
    }
    let ztop = crest_z[top as usize];
    let h_design = ztop - toe_z[0];
    if !(h_design > 0.0) {
        return Err(format!("{where_} has no wall height"));
    }
    // Design surface [s, z] ascending in s, from the floor toe to the top crest.
    let mut des: Vec<[f64; 2]> = Vec::with_capacity(2 * nb);
    for k in 0..nb {
        for q in [[toe_s[k], toe_z[k]], [crest_s[k], crest_z[k]]] {
            if let Some(last) = des.last() {
                if (q[0] - last[0]).abs() <= TOL && (q[1] - last[1]).abs() <= TOL {
                    continue;
                }
                if !(q[0] - last[0] > TOL) {
                    return Err(format!("{where_} crosses a vertical or overhanging face"));
                }
            }
            des.push(q);
        }
    }
    // H never exceeds the design height, so this span holds the whole section.
    let s_lo = toe_s[0] - h_design;
    let s_hi = s0 + 1.5 * h_design;
    let gnd: Vec<[f64; 2]> = match ground {
        Some(g) => g
            .profile(p, d, s_lo, s_hi)
            .map_err(|()| format!("{where_} leaves the topography"))?,
        None => vec![[s_lo, ztop], [s_hi, ztop]],
    };
    let dz = |s: f64| interp(&des, s) - interp(&gnd, s);
    if dz(s0) < -TOL {
        return Err(format!("{where_} has its top crest below the ground"));
    }
    // Breakpoints of the wall from the top crest down to the floor toe.
    let mut wall: Vec<f64> = des.iter().map(|q| q[0]).collect();
    wall.extend(gnd.iter().map(|q| q[0]).filter(|&s| s > toe_s[0] && s < s0));
    sort_dedup(&mut wall, TOL, true);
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
        .map(|q| q[0])
        .filter(|&s| s <= s_d + TOL)
        .chain(gnd.iter().map(|q| q[0]))
        .chain([s_end, s_d, back])
        .filter(|&s| s >= s_end - TOL && s <= back + TOL)
        .collect();
    sort_dedup(&mut ss, TOL, false);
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
    sort_dedup(&mut ss, TOL, true);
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
        return Err(invalid("section spacing must be positive"));
    }
    let top = strings
        .iter()
        .filter(|s| s.kind == StringKind::Crest)
        .map(|s| s.bench)
        .max()
        .ok_or_else(|| invalid("the design has no crest strings"))?;
    let index = StringIndex::build(strings, top);
    let ground = topography.map(Ground::new);
    let step = 2.0_f64.min(0.25 * spacing);
    let mut cuts = Vec::new();
    let mut warnings = Vec::new();
    for ring in index.group(top, StringKind::Crest) {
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
                    cut_profile(&index, top, p, dir, ground.as_ref()).map(|c| (c, p, dir))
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
        return Err(invalid(format!(
            "domain has {} codes for {} blocks",
            domain.len(),
            grid.n_blocks()
        )));
    }
    let az_deg = grid.check_level_benches("slope checks")?;
    let (s_rot, c_rot) = az_deg.to_radians().sin_cos();
    let to_local = |p: [f64; 2]| {
        let dx = p[0] - grid.origin[0];
        let dy = p[1] - grid.origin[1];
        [dx * c_rot - dy * s_rot, dx * s_rot + dy * c_rot]
    };
    let prof = &cut.profile;
    let (x0, x1) = (prof[0][0], prof[prof.len() - 1][0]);
    let plan = |x: f64| {
        let s = cut.back_offset_m - x;
        [
            cut.origin[0] + s * cut.direction[0],
            cut.origin[1] + s * cut.direction[1],
        ]
    };
    let a_loc = to_local(plan(0.0));
    let d_loc = [
        -cut.direction[0] * c_rot + cut.direction[1] * s_rot,
        -cut.direction[0] * s_rot - cut.direction[1] * c_rot,
    ];
    let mut xb = Vec::new();
    let count = [grid.nx(), grid.ny()];
    for axis in 0..2 {
        let d = d_loc[axis];
        if d.abs() < 1e-12 {
            continue;
        }
        let a = a_loc[axis];
        for k in 0..=count[axis] {
            let x = (f64::from(k) * grid.size[axis] - a) / d;
            if x > x0 && x < x1 {
                xb.push(x);
            }
        }
    }
    sort_dedup(&mut xb, 1e-9, false);
    let zb: Vec<f64> = (0..=grid.nz())
        .map(|k| grid.origin[2] + f64::from(k) * grid.size[2])
        .collect();
    let mut raw = Vec::with_capacity((xb.len() + 1) * (zb.len() + 1));
    let mut edges = Vec::with_capacity(xb.len() + 2);
    edges.push(f64::NEG_INFINITY);
    edges.extend(xb.iter().copied());
    edges.push(f64::INFINITY);
    let mut p_cur = 0usize;
    let mut p_seg = 1usize;
    let mut ya = prof[0][1];
    let inv_sx = 1.0 / grid.size[0];
    let inv_sy = 1.0 / grid.size[1];
    for w in edges.windows(2) {
        let (a, b) = (w[0].max(x0), w[1].min(x1));
        let mid = 0.5 * (a + b);
        let yb = interp_cursor(prof, b, &mut p_seg);
        let mut top = ya.max(yb);
        while p_cur < prof.len() && prof[p_cur][0] <= a {
            p_cur += 1;
        }
        while p_cur < prof.len() && prof[p_cur][0] < b {
            top = top.max(prof[p_cur][1]);
            p_cur += 1;
        }
        ya = yb;
        let pt = [a_loc[0] + mid * d_loc[0], a_loc[1] + mid * d_loc[1]];
        let ix = (pt[0] * inv_sx).floor();
        let iy = (pt[1] * inv_sy).floor();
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
        for [s, z] in pts {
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

    #[test]
    fn ground_grid_dda_matches_bruteforce_on_dense_mesh() {
        let nx = 20usize;
        let ny = 20usize;
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                let x = -200.0 + 20.0 * i as f64;
                let y = -200.0 + 20.0 * j as f64;
                let z = 100.0 + 0.05 * x - 0.03 * y + 4.0 * (0.02 * x).sin() * (0.02 * y).cos();
                verts.push([x, y, z]);
            }
        }
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let a = (j * (nx + 1) + i) as u32;
                let b = a + 1;
                let c = a + (nx + 1) as u32;
                let d = c + 1;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        let topo = Topography::new(verts, tris).unwrap();
        let g_dda = Ground::new(&topo);
        assert!(g_dda.grid.is_some());
        let g_brute = Ground {
            facets: Ground::new(&topo).facets,
            grid: None,
        };
        let rays = [
            ([0.0, 0.0], [1.0, 0.0], -180.0, 180.0),
            ([0.0, 0.0], [0.0, 1.0], -180.0, 180.0),
            ([0.0, 0.0], [-1.0, 0.0], -180.0, 180.0),
            ([0.0, 0.0], [0.6, 0.8], -150.0, 150.0),
            ([10.0, -30.0], [-0.8, 0.6], -140.0, 140.0),
            (
                [-40.0, 40.0],
                [
                    std::f64::consts::FRAC_1_SQRT_2,
                    -std::f64::consts::FRAC_1_SQRT_2,
                ],
                -120.0,
                120.0,
            ),
            ([0.0, 0.0], [1.0, 0.0], -100.0, 250.0), // exits mesh -> Err
        ];
        for (p, d, sa, sb) in rays {
            let r_dda = g_dda.profile(p, d, sa, sb);
            let r_ref = g_brute.profile(p, d, sa, sb);
            assert_eq!(r_dda.is_ok(), r_ref.is_ok());
            if let (Ok(a), Ok(b)) = (r_dda, r_ref) {
                assert_eq!(a.len(), b.len());
                for (pa, pb) in a.iter().zip(&b) {
                    assert!((pa[0] - pb[0]).abs() < 1e-11);
                    assert!((pa[1] - pb[1]).abs() < 1e-11);
                }
            }
        }
    }
}
