//! Topography as a plan height field: ground elevation, the plan region where the
//! ground stands at or above an elevation, and the excavated void between a pit
//! surface and the ground (clipped at the daylight line).
//!
//! The topography is a triangulated surface whose triangles do not overlap in plan,
//! so the ground elevation is a single-valued piecewise-linear function of (x, y).

use mineplanning_core::MineplanningError;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::geom2d::{
    BoolOp, FillRule, P2, Region, Ring, add, bbox_contains, bbox_of_pts, bbox_overlaps, boolean,
    clip_linear_stack, cross, dist, dist_sq, dot, line_hit, region_area, scale, sub, union_all,
};
use crate::util::{
    FastBuildHasher, FastMap, UnionFind, check_finite, cross3, dot3, invalid, solver_err, sub3,
    trace_boundary_loops,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Topography {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// A topography triangle counter-clockwise in plan with its plane
/// `z = z0 + gx (x - x0) + gy (y - y0)`.
#[derive(Clone, Copy, Debug)]
struct Facet {
    p: [P2; 3],
    z: [f64; 3],
    gx: f64,
    gy: f64,
    bb: [f64; 4],
}

impl Facet {
    fn new(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<Self> {
        let (mut p, mut z) = (
            [[a[0], a[1]], [b[0], b[1]], [c[0], c[1]]],
            [a[2], b[2], c[2]],
        );
        let mut d = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        if d == 0.0 {
            return None;
        }
        if d < 0.0 {
            p.swap(1, 2);
            z.swap(1, 2);
            d = -d;
        }
        let (u, v) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let (dz1, dz2) = (z[1] - z[0], z[2] - z[0]);
        let gx = (dz1 * v[1] - dz2 * u[1]) / d;
        let gy = (u[0] * dz2 - v[0] * dz1) / d;
        let bb = bbox_of_pts(p).expect("three points have a box");
        Some(Self { p, z, gx, gy, bb })
    }

    fn at(&self, q: P2) -> f64 {
        self.z[0] + self.gx * (q[0] - self.p[0][0]) + self.gy * (q[1] - self.p[0][1])
    }

    fn zmin(&self) -> f64 {
        self.z[0].min(self.z[1]).min(self.z[2])
    }

    fn zmax(&self) -> f64 {
        self.z[0].max(self.z[1]).max(self.z[2])
    }

    #[inline]
    fn contains_plan(&self, p: P2) -> bool {
        cross(sub(self.p[1], self.p[0]), sub(p, self.p[0])) >= 0.0
            && cross(sub(self.p[2], self.p[1]), sub(p, self.p[1])) >= 0.0
            && cross(sub(self.p[0], self.p[2]), sub(p, self.p[2])) >= 0.0
    }
}

/// Clips `f` to `bbox` (when given) and to `f.at(q) >= z` using stack buffers,
/// pushing the resulting polygon into `parts` if it has at least 3 vertices.
fn push_ground_facet(f: &Facet, z: f64, bbox: Option<[f64; 4]>, parts: &mut Vec<Ring>) {
    if f.zmax() < z || bbox.is_some_and(|b| !bbox_overlaps(&b, &f.bb)) {
        return;
    }
    let mut a = [[0.0; 2]; 8];
    let mut b = [[0.0; 2]; 8];
    a[..3].copy_from_slice(&f.p);
    let mut len = 3usize;
    if let Some(bb) = bbox {
        if f.bb[0] < bb[0] {
            len = clip_linear_stack(&a[..len], &mut b, |q| q[0] - bb[0]);
            std::mem::swap(&mut a, &mut b);
            if len < 3 {
                return;
            }
        }
        if f.bb[2] > bb[2] {
            len = clip_linear_stack(&a[..len], &mut b, |q| bb[2] - q[0]);
            std::mem::swap(&mut a, &mut b);
            if len < 3 {
                return;
            }
        }
        if f.bb[1] < bb[1] {
            len = clip_linear_stack(&a[..len], &mut b, |q| q[1] - bb[1]);
            std::mem::swap(&mut a, &mut b);
            if len < 3 {
                return;
            }
        }
        if f.bb[3] > bb[3] {
            len = clip_linear_stack(&a[..len], &mut b, |q| bb[3] - q[1]);
            std::mem::swap(&mut a, &mut b);
            if len < 3 {
                return;
            }
        }
    }
    if f.zmin() < z {
        len = clip_linear_stack(&a[..len], &mut b, |q| f.at(q) - z);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 {
        parts.push(a[..len].to_vec());
    }
}

/// Clips triangle `pit` against counter-clockwise triangle `f` using stack buffers.
fn clip_tri_to_tri(pit: &[P2; 3], f: &[P2; 3], a: &mut [P2; 8], b: &mut [P2; 8]) -> usize {
    a[..3].copy_from_slice(pit);
    let mut len = 3usize;
    for i in 0..3 {
        let (p, q) = (f[i], f[(i + 1) % 3]);
        let e = sub(q, p);
        len = clip_linear_stack(&a[..len], b, |r| cross(e, sub(r, p)));
        std::mem::swap(a, b);
        if len < 3 {
            return 0;
        }
    }
    len
}

/// Spatial index over a topography's non-vertical facets using a flat CSR 2D uniform grid.
pub(crate) struct TopoIndex {
    facets: Vec<Facet>,
    bb: [f64; 4],
    cy: f64,
    inv_cx: f64,
    inv_cy: f64,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    entries: Vec<u32>,
}

impl TopoIndex {
    pub(crate) fn new(topo: &Topography) -> Self {
        let facets = topo.facets();
        if facets.is_empty() {
            return Self {
                facets,
                bb: [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ],
                cy: 1.0,
                inv_cx: 1.0,
                inv_cy: 1.0,
                nx: 1,
                ny: 1,
                offsets: vec![0, 0],
                entries: Vec::new(),
            };
        }
        let mut bb = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for f in &facets {
            bb[0] = bb[0].min(f.bb[0]);
            bb[1] = bb[1].min(f.bb[1]);
            bb[2] = bb[2].max(f.bb[2]);
            bb[3] = bb[3].max(f.bb[3]);
        }
        let w = (bb[2] - bb[0]).max(1e-9);
        let h = (bb[3] - bb[1]).max(1e-9);
        let n = facets.len();
        let cell = ((w * h / (n as f64)).sqrt())
            .max(w / 256.0)
            .max(h / 256.0)
            .max(1e-9);
        let nx = ((w / cell).ceil() as usize).clamp(1, 256);
        let ny = ((h / cell).ceil() as usize).clamp(1, 256);
        let cy = h / ny as f64;
        let inv_cx = nx as f64 / w;
        let inv_cy = ny as f64 / h;

        let span = |b: &[f64; 4]| {
            let x0 =
                (((b[0] - bb[0]) * inv_cx).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 =
                (((b[2] - bb[0]) * inv_cx).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 =
                (((b[1] - bb[1]) * inv_cy).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 =
                (((b[3] - bb[1]) * inv_cy).floor() as isize).clamp(0, ny as isize - 1) as usize;
            (x0, y0, x1, y1)
        };

        let mut offsets = vec![0u32; nx * ny + 1];
        for f in &facets {
            let (x0, y0, x1, y1) = span(&f.bb);
            for y in y0..=y1 {
                let row = y * nx;
                for x in x0..=x1 {
                    offsets[row + x + 1] += 1;
                }
            }
        }
        for i in 0..nx * ny {
            offsets[i + 1] += offsets[i];
        }
        let mut entries = vec![0u32; offsets[nx * ny] as usize];
        let mut cursor = offsets[..nx * ny].to_vec();
        for (fi, f) in facets.iter().enumerate() {
            let (x0, y0, x1, y1) = span(&f.bb);
            for y in y0..=y1 {
                let row = y * nx;
                for x in x0..=x1 {
                    let ci = row + x;
                    entries[cursor[ci] as usize] = fi as u32;
                    cursor[ci] += 1;
                }
            }
        }

        Self {
            facets,
            bb,
            cy,
            inv_cx,
            inv_cy,
            nx,
            ny,
            offsets,
            entries,
        }
    }

    pub(crate) fn height(&self, p: P2) -> Option<f64> {
        if !bbox_contains(&self.bb, p) {
            return None;
        }
        let ix = (((p[0] - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let iy = (((p[1] - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let ci = iy * self.nx + ix;
        let start = self.offsets[ci] as usize;
        let end = self.offsets[ci + 1] as usize;
        for &fi in &self.entries[start..end] {
            let f = &self.facets[fi as usize];
            if bbox_contains(&f.bb, p) && f.contains_plan(p) {
                return Some(f.at(p));
            }
        }
        None
    }

    pub(crate) fn query_bbox(&self, bb: &[f64; 4], out: &mut Vec<u32>) {
        out.clear();
        if !bbox_overlaps(&self.bb, bb) {
            return;
        }
        let x0 = (((bb[0] - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let x1 = (((bb[2] - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let y0 = (((bb[1] - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let y1 = (((bb[3] - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        if x0 == x1 && y0 == y1 {
            let ci = y0 * self.nx + x0;
            out.extend_from_slice(
                &self.entries[self.offsets[ci] as usize..self.offsets[ci + 1] as usize],
            );
            return;
        }
        for y in y0..=y1 {
            let row = y * self.nx;
            for x in x0..=x1 {
                let ci = row + x;
                out.extend_from_slice(
                    &self.entries[self.offsets[ci] as usize..self.offsets[ci + 1] as usize],
                );
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    pub(crate) fn crossings(&self, a: P2, b: P2) -> Vec<f64> {
        let seg_len = dist(a, b);
        if seg_len == 0.0 {
            return Vec::new();
        }
        let pad = 1e-9 * seg_len.max(1.0);
        let sbb = [
            a[0].min(b[0]) - pad,
            a[1].min(b[1]) - pad,
            a[0].max(b[0]) + pad,
            a[1].max(b[1]) + pad,
        ];
        if !bbox_overlaps(&self.bb, &sbb) {
            return Vec::new();
        }
        let x0 = (((sbb[0] - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let x1 = (((sbb[2] - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let y0 = (((sbb[1] - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let y1 = (((sbb[3] - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let mut cands: Vec<u32> = Vec::new();
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= 16 || dy.abs() <= 1e-12 * seg_len {
            for y in y0..=y1 {
                let row = y * self.nx;
                for x in x0..=x1 {
                    let ci = row + x;
                    cands.extend_from_slice(
                        &self.entries[self.offsets[ci] as usize..self.offsets[ci + 1] as usize],
                    );
                }
            }
        } else {
            for y in y0..=y1 {
                let ry0 = self.bb[1] + y as f64 * self.cy - pad;
                let ry1 = self.bb[1] + (y + 1) as f64 * self.cy + pad;
                let t0 = ((ry0 - a[1]) / dy).clamp(0.0, 1.0);
                let t1 = ((ry1 - a[1]) / dy).clamp(0.0, 1.0);
                let xa = a[0] + t0 * dx;
                let xb = a[0] + t1 * dx;
                let sx0 = xa.min(xb) - pad;
                let sx1 = xa.max(xb) + pad;
                let cx0 = (((sx0 - self.bb[0]) * self.inv_cx).floor() as isize)
                    .clamp(x0 as isize, x1 as isize) as usize;
                let cx1 = (((sx1 - self.bb[0]) * self.inv_cx).floor() as isize)
                    .clamp(x0 as isize, x1 as isize) as usize;
                let row = y * self.nx;
                for x in cx0..=cx1 {
                    let ci = row + x;
                    cands.extend_from_slice(
                        &self.entries[self.offsets[ci] as usize..self.offsets[ci + 1] as usize],
                    );
                }
            }
        }
        cands.sort_unstable();
        cands.dedup();
        let mut ts = Vec::new();
        for fi in cands {
            let f = &self.facets[fi as usize];
            if !bbox_overlaps(&sbb, &f.bb) {
                continue;
            }
            for i in 0..3 {
                let (p, q) = (f.p[i], f.p[(i + 1) % 3]);
                if let Some((t, u)) = line_hit(a, b, p, q)
                    && t > 1e-12
                    && t < 1.0 - 1e-12
                    && (-1e-12..=1.0 + 1e-12).contains(&u)
                {
                    ts.push(t);
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        ts
    }

    pub(crate) fn ground_at_or_above(&self, z: f64, bbox: Option<[f64; 4]>) -> Region {
        let mut parts: Vec<Ring> = Vec::new();
        match bbox {
            Some(b) => {
                let mut cands = Vec::new();
                self.query_bbox(&b, &mut cands);
                for fi in cands {
                    push_ground_facet(&self.facets[fi as usize], z, Some(b), &mut parts);
                }
            }
            None => {
                for f in &self.facets {
                    push_ground_facet(f, z, None, &mut parts);
                }
            }
        }
        union_all(&parts)
    }

    pub(crate) fn coverage(&self) -> Region {
        let parts: Vec<Ring> = self.facets.iter().map(|f| f.p.to_vec()).collect();
        union_all(&parts)
    }
}

impl Topography {
    /// Checks the surface: finite coordinates, valid indices, no vertical facet, and
    /// no two triangles overlapping in plan.
    pub fn new(
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    ) -> Result<Self, MineplanningError> {
        if triangles.is_empty() {
            return Err(invalid("topography needs at least one triangle"));
        }
        check_finite(
            vertices.iter().flatten().copied(),
            "topography coordinates must be finite",
        )?;
        let nv = vertices.len() as u32;
        if triangles.iter().flatten().any(|&i| i >= nv) {
            return Err(invalid("topography triangles index a missing vertex"));
        }
        let t = Self {
            vertices,
            triangles,
        };
        let facets = t.facets();
        if facets.len() != t.triangles.len() {
            return Err(invalid(
                "topography has a vertical or degenerate triangle; it must be a height field",
            ));
        }
        let total: f64 = facets
            .iter()
            .map(|f| 0.5 * cross(sub(f.p[1], f.p[0]), sub(f.p[2], f.p[0])))
            .sum();
        let union = region_area(&t.coverage());
        if (union - total).abs() > 1e-7 * total {
            return Err(invalid(format!(
                "topography triangles overlap in plan (plan area {total:.6} m2, covered {union:.6} m2); it must be a height field"
            )));
        }
        Ok(t)
    }

    fn facets(&self) -> Vec<Facet> {
        self.triangles
            .iter()
            .filter_map(|t| {
                Facet::new(
                    self.vertices[t[0] as usize],
                    self.vertices[t[1] as usize],
                    self.vertices[t[2] as usize],
                )
            })
            .collect()
    }

    /// Plan region the topography covers.
    pub fn coverage(&self) -> Region {
        let parts: Vec<Ring> = self.facets().iter().map(|f| f.p.to_vec()).collect();
        union_all(&parts)
    }

    /// Plan region where the ground is at or above `z`, inside `bbox` when given.
    pub fn ground_at_or_above(&self, z: f64, bbox: Option<[f64; 4]>) -> Region {
        let mut parts: Vec<Ring> = Vec::new();
        for t in &self.triangles {
            let a = self.vertices[t[0] as usize];
            let b = self.vertices[t[1] as usize];
            let c = self.vertices[t[2] as usize];
            if a[2].max(b[2]).max(c[2]) < z {
                continue;
            }
            if let Some(bb) = bbox {
                let tbb = [
                    a[0].min(b[0]).min(c[0]),
                    a[1].min(b[1]).min(c[1]),
                    a[0].max(b[0]).max(c[0]),
                    a[1].max(b[1]).max(c[1]),
                ];
                if !bbox_overlaps(&bb, &tbb) {
                    continue;
                }
            }
            if let Some(f) = Facet::new(a, b, c) {
                push_ground_facet(&f, z, bbox, &mut parts);
            }
        }
        union_all(&parts)
    }

    /// Ground elevation at `p`, or `None` outside the surface.
    pub fn height(&self, p: P2) -> Option<f64> {
        for t in &self.triangles {
            let a = self.vertices[t[0] as usize];
            let b = self.vertices[t[1] as usize];
            let c = self.vertices[t[2] as usize];
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            if p[0] < min_x || p[0] > max_x {
                continue;
            }
            let min_y = a[1].min(b[1]).min(c[1]);
            let max_y = a[1].max(b[1]).max(c[1]);
            if p[1] < min_y || p[1] > max_y {
                continue;
            }
            let Some(f) = Facet::new(a, b, c) else {
                continue;
            };
            if f.contains_plan(p) {
                return Some(f.at(p));
            }
        }
        None
    }

    /// Plan parameters `t` in (0, 1) where segment `a b` crosses a topography edge.
    pub fn crossings(&self, a: P2, b: P2) -> Vec<f64> {
        let seg_len = dist(a, b);
        if seg_len == 0.0 {
            return Vec::new();
        }
        let pad = 1e-9 * seg_len.max(1.0);
        let sbb = [
            a[0].min(b[0]) - pad,
            a[1].min(b[1]) - pad,
            a[0].max(b[0]) + pad,
            a[1].max(b[1]) + pad,
        ];
        let mut ts = Vec::new();
        for tr in &self.triangles {
            let va = self.vertices[tr[0] as usize];
            let vb = self.vertices[tr[1] as usize];
            let vc = self.vertices[tr[2] as usize];
            let tbb = [
                va[0].min(vb[0]).min(vc[0]),
                va[1].min(vb[1]).min(vc[1]),
                va[0].max(vb[0]).max(vc[0]),
                va[1].max(vb[1]).max(vc[1]),
            ];
            if !bbox_overlaps(&sbb, &tbb) {
                continue;
            }
            let Some(f) = Facet::new(va, vb, vc) else {
                continue;
            };
            for i in 0..3 {
                let (p, q) = (f.p[i], f.p[(i + 1) % 3]);
                if let Some((t, u)) = line_hit(a, b, p, q)
                    && t > 1e-12
                    && t < 1.0 - 1e-12
                    && (-1e-12..=1.0 + 1e-12).contains(&u)
                {
                    ts.push(t);
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        ts
    }

    pub fn min_z_inside(&self, region: &Region) -> Option<f64> {
        self.vertices
            .iter()
            .filter(|v| crate::geom2d::contains(region, [v[0], v[1]]))
            .map(|v| v[2])
            .reduce(f64::min)
    }
}

/// Vertex welding on a 3D grid of cell `eps`, looking in the 27 neighbouring cells.
struct Welder {
    eps: f64,
    cells: FastMap<[i64; 3], Vec<u32>>,
    coords: Vec<[f64; 3]>,
}

impl Welder {
    fn id(&mut self, p: [f64; 3]) -> u32 {
        let key = p.map(|v| (v / self.eps).floor() as i64);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(ids) = self.cells.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                        for &i in ids {
                            let q = self.coords[i as usize];
                            if (0..3).all(|k| (q[k] - p[k]).abs() <= self.eps) {
                                return i;
                            }
                        }
                    }
                }
            }
        }
        let i = self.coords.len() as u32;
        self.coords.push(p);
        self.cells.entry(key).or_default().push(i);
        i
    }
}

/// Deduplicates consecutive and wrapping vertex ids into a stack ring and appends
/// its fan triangulation to `out` (reversing winding when `flip` is true).
fn push_fan(ids: impl IntoIterator<Item = u32>, flip: bool, out: &mut Vec<[u32; 3]>) {
    let mut ring = [0u32; 8];
    let mut len = 0usize;
    for i in ids {
        if (len == 0 || (ring[len - 1] != i && ring[0] != i)) && len < 8 {
            ring[len] = i;
            len += 1;
        }
    }
    for i in 1..len.saturating_sub(1) {
        if flip {
            out.push([ring[0], ring[i + 1], ring[i]]);
        } else {
            out.push([ring[0], ring[i], ring[i + 1]]);
        }
    }
}

/// The excavated void between a closed pit solid and the topography.
#[derive(Clone, Debug)]
pub struct Void {
    pub coords: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Number of leading triangles on the pit surface (the rest are ground).
    pub n_pit: usize,
    /// Closed daylight loops where the pit surface meets the ground.
    pub daylight: Vec<Vec<[f64; 3]>>,
}

struct ClippedPiece {
    poly: [P2; 8],
    len: u8,
    facet_idx: u32,
}

fn clip_pit_triangle(
    pit: &Facet,
    up: bool,
    index: &TopoIndex,
    extent: f64,
    cands: &mut Vec<u32>,
) -> Result<Vec<ClippedPiece>, MineplanningError> {
    index.query_bbox(&pit.bb, cands);
    let mut pieces = Vec::new();
    let mut buf_a = [[0.0; 2]; 8];
    let mut buf_b = [[0.0; 2]; 8];
    for &fi in cands.iter() {
        let f = &index.facets[fi as usize];
        if !bbox_overlaps(&pit.bb, &f.bb) {
            continue;
        }
        let np = clip_tri_to_tri(&pit.p, &f.p, &mut buf_a, &mut buf_b);
        if np < 3 {
            continue;
        }
        let nq = clip_linear_stack(&buf_a[..np], &mut buf_b, |q| f.at(q) - pit.at(q));
        if nq < 3 {
            continue;
        }
        let q = &buf_b[..nq];
        // A pit piece lying on the ground bounds no void.
        let thick = q
            .iter()
            .map(|&p| f.at(p) - pit.at(p))
            .fold(0.0f64, f64::max);
        if thick <= 1e-12 * extent {
            continue;
        }
        if up {
            let area: f64 = (1..nq - 1)
                .map(|i| cross(sub(q[i], q[0]), sub(q[i + 1], q[0])))
                .sum::<f64>();
            if area > 1e-9 * extent.max(1.0) {
                return Err(solver_err(
                    "pit_surface",
                    "the ground stands above the pit rim inside the pit opening; the walls do not daylight",
                ));
            }
            continue;
        }
        pieces.push(ClippedPiece {
            poly: buf_b,
            len: nq as u8,
            facet_idx: fi,
        });
    }
    Ok(pieces)
}

/// Clips the closed, outward-oriented pit solid `(coords, tris)` (floor, walls and a
/// flat cap above the ground) to the part below the topography: the pit-surface
/// pieces where the surface lies below the ground, closed by the ground pieces above
/// them. Each pit triangle is intersected in plan with each topography triangle, on
/// which both surfaces are planes, and then with the half-plane where the pit lies
/// below the ground; shared points are welded within a micrometre-scale tolerance.
/// Where two sheets of the void touch (flat ground at the elevation of a pit
/// surface ridge), `split_pinches` gives each sheet its own vertices, so the void is
/// a closed 2-manifold.
pub fn void_below(
    topo: &Topography,
    coords: &[[f64; 3]],
    tris: &[[u32; 3]],
) -> Result<Void, MineplanningError> {
    let index = TopoIndex::new(topo);
    let extent = coords
        .iter()
        .flat_map(|p| [p[0].abs(), p[1].abs(), p[2].abs()])
        .fold(1.0f64, f64::max);
    let mut weld = Welder {
        eps: 1e-9 * extent.max(1000.0),
        cells: FastMap::with_hasher(FastBuildHasher),
        coords: Vec::new(),
    };
    let mut lower: Vec<[u32; 3]> = Vec::new();
    let mut upper: Vec<[u32; 3]> = Vec::new();
    // Vertical triangles (cut walls), grouped by the plan segment they stand on.
    let mut walls: FastMap<[[u64; 2]; 2], ([P2; 2], Vec<[[f64; 3]; 3]>)> =
        FastMap::with_hasher(FastBuildHasher);
    let mut order: Vec<[[u64; 2]; 2]> = Vec::new();
    let mut pit_facets: Vec<(Facet, bool)> = Vec::with_capacity(tris.len());
    for t in tris {
        let v = t.map(|i| coords[i as usize]);
        let plan = [[v[0][0], v[0][1]], [v[1][0], v[1][1]], [v[2][0], v[2][1]]];
        let a2 = cross(sub(plan[1], plan[0]), sub(plan[2], plan[0]));
        if a2 == 0.0 {
            let (s, e) = wall_segment(&v);
            if s != e {
                let key = if (s[0], s[1]) <= (e[0], e[1]) {
                    [s, e]
                } else {
                    [e, s]
                };
                let k = key.map(|p| p.map(f64::to_bits));
                walls
                    .entry(k)
                    .or_insert_with(|| {
                        order.push(k);
                        (key, Vec::new())
                    })
                    .1
                    .push(v);
            }
            continue;
        }
        let Some(pit) = Facet::new(v[0], v[1], v[2]) else {
            continue;
        };
        pit_facets.push((pit, a2 > 0.0));
    }

    let clipped: Vec<Result<Vec<ClippedPiece>, MineplanningError>> = if pit_facets.len() >= 64 {
        pit_facets
            .par_iter()
            .map_init(
                || Vec::with_capacity(16),
                |cands, (pit, up)| clip_pit_triangle(pit, *up, &index, extent, cands),
            )
            .collect()
    } else {
        let mut cands = Vec::with_capacity(16);
        pit_facets
            .iter()
            .map(|(pit, up)| clip_pit_triangle(pit, *up, &index, extent, &mut cands))
            .collect()
    };

    for ((pit, _), res) in pit_facets.iter().zip(clipped) {
        let pieces = res?;
        for piece in pieces {
            let f = &index.facets[piece.facet_idx as usize];
            let q = &piece.poly[..piece.len as usize];
            // `q` runs counter-clockwise in plan; pit pieces keep the downward
            // orientation of their triangle, ground pieces face up.
            push_fan(
                q.iter().map(|&p| weld.id([p[0], p[1], pit.at(p)])),
                true,
                &mut lower,
            );
            push_fan(
                q.iter().map(|&p| weld.id([p[0], p[1], f.at(p)])),
                false,
                &mut upper,
            );
        }
    }
    let mut wall_cands = Vec::new();
    for k in &order {
        let (seg, group) = &walls[k];
        wall_below(&index, *seg, group, &mut wall_cands, &mut weld, &mut lower);
    }
    let n_pit = lower.len();
    lower.extend(upper);
    let mut coords = weld.coords;
    split_pinches(&mut coords, &mut lower);
    // Daylight: directed edges of the pit pieces with no reversed partner among them.
    let pit_tris = &lower[..n_pit];
    let mut edges: FastMap<(u32, u32), usize> =
        FastMap::with_capacity_and_hasher(3 * pit_tris.len(), FastBuildHasher);
    for t in pit_tris {
        for k in 0..3 {
            *edges.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let mut next: FastMap<u32, u32> = FastMap::with_hasher(FastBuildHasher);
    let mut starts: Vec<u32> = Vec::new();
    for t in pit_tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !edges.contains_key(&(b, a)) {
                next.insert(a, b);
                starts.push(a);
            }
        }
    }
    let daylight: Vec<Vec<[f64; 3]>> = trace_boundary_loops(&starts, &next, false)
        .expect("non-strict tracing never fails")
        .into_iter()
        .filter(|ids| ids.len() >= 3)
        .map(|ids| ids.into_iter().map(|c| coords[c as usize]).collect())
        .collect();
    Ok(Void {
        coords,
        triangles: lower,
        n_pit,
        daylight,
    })
}

/// The plan segment a vertical triangle stands on: its two farthest plan points.
fn wall_segment(v: &[[f64; 3]; 3]) -> (P2, P2) {
    let p: [P2; 3] = v.map(|q| [q[0], q[1]]);
    let (i, j) = [(0, 1), (1, 2), (0, 2)]
        .into_iter()
        .max_by(|x, y| dist_sq(p[x.0], p[x.1]).total_cmp(&dist_sq(p[y.0], p[y.1])))
        .expect("three pairs");
    (p[i], p[j])
}

/// Part below the ground of a vertical cut wall: the vertical triangles standing on
/// plan segment `seg`, merged into their convex hull in the wall plane as `(t, z)`
/// with `t` along the segment, then clipped to each topography facet's span of the
/// segment and to `z <= ground`. Merging first keeps the wall's top on the ground
/// split only where the ground pieces beside it are. Pieces keep the orientation
/// of the triangles.
fn wall_below(
    index: &TopoIndex,
    seg: [P2; 2],
    group: &[[[f64; 3]; 3]],
    cands: &mut Vec<u32>,
    weld: &mut Welder,
    out: &mut Vec<[u32; 3]>,
) {
    let (s, e) = (seg[0], seg[1]);
    let d = sub(e, s);
    let l2 = dot(d, d);
    let tz = |q: [f64; 3]| -> P2 { [dot(sub([q[0], q[1]], s), d) / l2, q[2]] };
    let (mut lo0, mut hi0, mut lo1, mut hi1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for v in group {
        for &q in v {
            let p = tz(q);
            if p[0] < 0.5 {
                lo0 = lo0.min(p[1]);
                hi0 = hi0.max(p[1]);
            } else {
                lo1 = lo1.min(p[1]);
                hi1 = hi1.max(p[1]);
            }
        }
    }
    let mut hull = [[0.0; 2]; 4];
    let mut hull_len = 0usize;
    for p in [[0.0, lo0], [1.0, lo1], [1.0, hi1], [0.0, hi0]] {
        if p[1].is_finite() && (hull_len == 0 || (hull[hull_len - 1] != p && hull[0] != p)) {
            hull[hull_len] = p;
            hull_len += 1;
        }
    }
    if hull_len < 3 {
        return;
    }
    let first = group[0].map(tz);
    if cross(sub(first[1], first[0]), sub(first[2], first[0])) < 0.0 {
        hull[..hull_len].reverse();
    }
    let bb = [
        s[0].min(e[0]),
        s[1].min(e[1]),
        s[0].max(e[0]),
        s[1].max(e[1]),
    ];
    index.query_bbox(&bb, cands);
    let mut buf_a = [[0.0; 2]; 8];
    let mut buf_b = [[0.0; 2]; 8];
    for &fi in cands.iter() {
        let f = &index.facets[fi as usize];
        if !bbox_overlaps(&bb, &f.bb) {
            continue;
        }
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for k in 0..3 {
            let (a, b) = (f.p[k], f.p[(k + 1) % 3]);
            let (g0, g1) = (cross(sub(b, a), sub(s, a)), cross(sub(b, a), sub(e, a)));
            if g0 < 0.0 && g1 < 0.0 {
                hi = lo;
                break;
            }
            if g0 < 0.0 {
                lo = lo.max(g0 / (g0 - g1));
            } else if g1 < 0.0 {
                hi = hi.min(g0 / (g0 - g1));
            }
        }
        if hi <= lo {
            continue;
        }
        let (g0, g1) = (f.at(s), f.at(e));
        let n1 = clip_linear_stack(&hull[..hull_len], &mut buf_a, |q| q[0] - lo);
        if n1 < 3 {
            continue;
        }
        let n2 = clip_linear_stack(&buf_a[..n1], &mut buf_b, |q| hi - q[0]);
        if n2 < 3 {
            continue;
        }
        let n3 = clip_linear_stack(&buf_b[..n2], &mut buf_a, |q| g0 + q[0] * (g1 - g0) - q[1]);
        if n3 < 3 {
            continue;
        }
        push_fan(
            buf_a[..n3].iter().map(|q| {
                let xy = add(s, scale(d, q[0]));
                weld.id([xy[0], xy[1], q[1]])
            }),
            false,
            out,
        );
    }
}

/// Separates the sheets of a closed, outward-oriented triangle mesh that touch
/// along an edge or at a vertex, so every edge has exactly two faces and every
/// vertex one fan. Around an edge shared by more than two faces the faces are
/// sorted by angle about the edge, and each face whose solid side lies ahead is
/// paired with the next face, which closes the solid wedge between them. Each
/// vertex is then duplicated (same coordinates) once per extra fan of faces joined
/// through the paired edges; the first fan keeps the vertex. Nothing moves.
pub(crate) fn split_pinches(coords: &mut Vec<[f64; 3]>, tris: &mut [[u32; 3]]) {
    let n_half = 3 * tris.len();
    let mut by_edge: Vec<((u32, u32), usize)> = Vec::with_capacity(n_half);
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by_edge.push(((a.min(b), a.max(b)), 3 * f + k));
        }
    }
    by_edge.sort_unstable();
    // Partner half-edge of every half-edge (usize::MAX: none).
    let mut partner = vec![usize::MAX; n_half];
    let mut around: Vec<(f64, usize)> = Vec::new();
    let mut idx = 0;
    while idx < by_edge.len() {
        let key = by_edge[idx].0;
        let start = idx;
        while idx < by_edge.len() && by_edge[idx].0 == key {
            idx += 1;
        }
        let run = &by_edge[start..idx];
        let forward = |h: usize| tris[h / 3][h % 3] == key.0;
        if run.len() == 2 {
            let (h0, h1) = (run[0].1, run[1].1);
            if forward(h0) != forward(h1) {
                partner[h0] = h1;
                partner[h1] = h0;
            }
            continue;
        }
        let (u, v) = (coords[key.0 as usize], coords[key.1 as usize]);
        let e = sub3(v, u);
        // A frame normal to the edge.
        let pick = if e[0].abs() <= e[1].abs() && e[0].abs() <= e[2].abs() {
            [1.0, 0.0, 0.0]
        } else if e[1].abs() <= e[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let a = cross3(e, pick);
        let b = cross3(e, a);
        around.clear();
        for &(_, h) in run {
            let w = coords[tris[h / 3][(h % 3 + 2) % 3] as usize];
            let d = sub3(w, u);
            around.push((dot3(d, b).atan2(dot3(d, a)), h));
        }
        around.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        // With the edge running u to v, a face holding v to u has the solid on its
        // larger-angle side and one holding u to v on its smaller-angle side.
        let m = around.len();
        for i in 0..m {
            let (h, g) = (around[i].1, around[(i + 1) % m].1);
            if !forward(h) && forward(g) && partner[h] == usize::MAX && partner[g] == usize::MAX {
                partner[h] = g;
                partner[g] = h;
            }
        }
    }
    // Corners (3 f + c at vertex tris[f][c]) joined through the paired edges.
    let mut uf = UnionFind::new(n_half);
    for h in 0..n_half {
        let g = partner[h];
        if g == usize::MAX {
            continue;
        }
        let (f, k, fg, kg) = (h / 3, h % 3, g / 3, g % 3);
        // Half-edge h runs a -> b; its partner runs b -> a.
        for (c, cg) in [(k, (kg + 1) % 3), ((k + 1) % 3, kg)] {
            uf.union(3 * f + c, 3 * fg + cg);
        }
    }
    let mut owner = vec![usize::MAX; coords.len()];
    let mut copy = vec![u32::MAX; n_half];
    for corner in 0..n_half {
        let r = uf.root(corner);
        let v = tris[corner / 3][corner % 3];
        let v_idx = v as usize;
        if owner[v_idx] == usize::MAX {
            owner[v_idx] = r;
        } else if owner[v_idx] != r {
            let id = if copy[r] != u32::MAX {
                copy[r]
            } else {
                let id = coords.len() as u32;
                coords.push(coords[v_idx]);
                copy[r] = id;
                id
            };
            tris[corner / 3][corner % 3] = id;
        }
    }
}

/// Intersection of a region with the ground-at-or-above region (plan booleans).
pub fn clip_to_ground(region: &Region, ground: &Region) -> Region {
    if region.is_empty() || ground.is_empty() {
        return Vec::new();
    }
    boolean(region, ground, BoolOp::Intersection, FillRule::NonZero)
}

/// Part of a region where the ground lies below (difference with ground-at-or-above).
pub fn below_ground(region: &Region, ground: &Region) -> Region {
    if ground.is_empty() {
        return crate::geom2d::normalize(region);
    }
    boolean(region, ground, BoolOp::Difference, FillRule::NonZero)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(s: f64) -> Topography {
        let v = vec![
            [-100.0, -100.0, -100.0 * s],
            [300.0, -100.0, 300.0 * s],
            [300.0, 300.0, 300.0 * s],
            [-100.0, 300.0, -100.0 * s],
        ];
        Topography::new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
    }

    #[test]
    fn ground_region_of_an_inclined_plane_is_a_half_plane() {
        let t = plane(0.25);
        let g = t.ground_at_or_above(25.0, Some([0.0, 0.0, 200.0, 200.0]));
        assert!((region_area(&g) - 100.0 * 200.0).abs() < 1e-6);
        assert!((t.height([40.0, 7.0]).unwrap() - 10.0).abs() < 1e-12);
    }

    #[test]
    fn two_tetrahedra_on_one_edge_split_into_two_spheres() {
        // Outward tetrahedra on either side of the shared edge 0-1 along z.
        let mut coords = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, -1.0, 0.0],
        ];
        let tet = |a: u32, b: u32, c: u32, d: u32| [[a, c, b], [a, b, d], [a, d, c], [b, c, d]];
        let mut tris: Vec<[u32; 3]> = tet(0, 1, 2, 3).into_iter().chain(tet(0, 1, 4, 5)).collect();
        split_pinches(&mut coords, &mut tris);
        assert_eq!(coords.len(), 8);
        let mut seen: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        for t in &tris {
            for k in 0..3 {
                assert!(seen.insert((t[k], t[(k + 1) % 3])));
            }
        }
        assert!(seen.iter().all(|&(a, b)| seen.contains(&(b, a))));
        // Each tetrahedron keeps its own four vertices.
        let ids = |r: &[[u32; 3]]| {
            let mut v: Vec<u32> = r.iter().flatten().copied().collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (a, b) = (ids(&tris[..4]), ids(&tris[4..]));
        assert_eq!((a.len(), b.len()), (4, 4));
        assert!(a.iter().all(|v| !b.contains(v)));
    }

    #[test]
    fn overlapping_triangles_are_rejected() {
        let v = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
        ];
        assert!(Topography::new(v, vec![[0, 1, 2], [0, 1, 3]]).is_err());
    }

    #[test]
    fn topo_index_matches_streaming_topography_queries() {
        let nx = 10usize;
        let ny = 10usize;
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                let x = i as f64 * 10.0;
                let y = j as f64 * 10.0;
                let z = 0.15 * x - 0.1 * y + 3.0 * (x * 0.05).sin() * (y * 0.05).cos();
                verts.push([x, y, z]);
            }
        }
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let v00 = (j * (nx + 1) + i) as u32;
                let v10 = v00 + 1;
                let v01 = v00 + (nx + 1) as u32;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        let topo = Topography::new(verts, tris).unwrap();
        let idx = TopoIndex::new(&topo);
        for k in 0..50 {
            let p = [k as f64 * 2.1 - 3.0, (k * 7 % 50) as f64 * 2.1 - 3.0];
            assert_eq!(idx.height(p), topo.height(p), "height mismatch at {p:?}");
        }
        for (a, b) in [
            ([5.0, 5.0], [95.0, 85.0]),
            ([12.3, 88.7], [87.1, 14.2]),
            ([0.0, 50.0], [100.0, 50.0]),
        ] {
            let c1 = idx.crossings(a, b);
            let c2 = topo.crossings(a, b);
            assert_eq!(c1.len(), c2.len(), "crossings count for {a:?}->{b:?}");
            for (x, y) in c1.iter().zip(&c2) {
                assert!((x - y).abs() < 1e-12);
            }
        }
        let bb = Some([15.0, 15.0, 85.0, 85.0]);
        let g1 = idx.ground_at_or_above(2.0, bb);
        let g2 = topo.ground_at_or_above(2.0, bb);
        assert!((region_area(&g1) - region_area(&g2)).abs() < 1e-9);
    }
}
