//! Topography as a plan height field: ground elevation, the plan region where the
//! ground stands at or above an elevation, and the excavated void between a pit
//! surface and the ground (clipped at the daylight line).
//!
//! The topography is a triangulated surface whose triangles do not overlap in plan,
//! so the ground elevation is a single-valued piecewise-linear function of (x, y).

use std::collections::HashMap;

use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

use crate::geom2d::{
    BoolOp, FillRule, P2, Region, Ring, add, boolean, cross, dist, dot, region_area, scale, sub,
    union_all,
};

fn invalid(msg: impl Into<String>) -> MineplanningError {
    MineplanningError::InvalidInput(msg.into())
}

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
        let xs = [p[0][0], p[1][0], p[2][0]];
        let ys = [p[0][1], p[1][1], p[2][1]];
        let bb = [
            xs.iter().copied().fold(f64::INFINITY, f64::min),
            ys.iter().copied().fold(f64::INFINITY, f64::min),
            xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ];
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
}

/// Keeps the part of convex polygon `poly` where the linear function with values
/// `f` at its vertices is `>= 0` (Sutherland-Hodgman against one half-plane).
fn clip_linear(poly: &[P2], f: &[f64]) -> Vec<P2> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b, fa, fb) = (poly[i], poly[j], f[i], f[j]);
        if fa >= 0.0 {
            out.push(a);
        }
        if (fa >= 0.0) != (fb >= 0.0) {
            let t = fa / (fa - fb);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    out
}

/// Clips a convex polygon to the left of each edge of a counter-clockwise triangle.
fn clip_to_triangle(poly: &[P2], t: &[P2; 3]) -> Vec<P2> {
    let mut cur = poly.to_vec();
    for i in 0..3 {
        if cur.len() < 3 {
            return Vec::new();
        }
        let (a, b) = (t[i], t[(i + 1) % 3]);
        let f: Vec<f64> = cur.iter().map(|&q| cross(sub(b, a), sub(q, a))).collect();
        cur = clip_linear(&cur, &f);
    }
    if cur.len() < 3 { Vec::new() } else { cur }
}

fn overlaps(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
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
        if vertices.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("topography coordinates must be finite"));
        }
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
        for f in self.facets() {
            if f.zmax() < z || bbox.is_some_and(|b| !overlaps(&b, &f.bb)) {
                continue;
            }
            let mut poly: Vec<P2> = f.p.to_vec();
            if let Some(b) = bbox {
                let rect = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
                for i in 0..4 {
                    let (a, c) = (rect[i], rect[(i + 1) % 4]);
                    let v: Vec<f64> = poly.iter().map(|&q| cross(sub(c, a), sub(q, a))).collect();
                    poly = clip_linear(&poly, &v);
                    if poly.len() < 3 {
                        break;
                    }
                }
                if poly.len() < 3 {
                    continue;
                }
            }
            if f.zmin() < z {
                let v: Vec<f64> = poly.iter().map(|&q| f.at(q) - z).collect();
                poly = clip_linear(&poly, &v);
            }
            if poly.len() >= 3 {
                parts.push(poly);
            }
        }
        union_all(&parts)
    }

    /// Ground elevation at `p`, or `None` outside the surface.
    pub fn height(&self, p: P2) -> Option<f64> {
        for f in self.facets() {
            if p[0] < f.bb[0] || p[0] > f.bb[2] || p[1] < f.bb[1] || p[1] > f.bb[3] {
                continue;
            }
            let inside =
                (0..3).all(|i| cross(sub(f.p[(i + 1) % 3], f.p[i]), sub(p, f.p[i])) >= 0.0);
            if inside {
                return Some(f.at(p));
            }
        }
        None
    }

    /// Plan parameters `t` in (0, 1) where segment `a b` crosses a topography edge.
    pub fn crossings(&self, a: P2, b: P2) -> Vec<f64> {
        let d = sub(b, a);
        let mut ts = Vec::new();
        for f in self.facets() {
            for i in 0..3 {
                let (p, q) = (f.p[i], f.p[(i + 1) % 3]);
                let e = sub(q, p);
                let den = cross(d, e);
                if den.abs() < 1e-300 {
                    continue;
                }
                let t = cross(sub(p, a), e) / den;
                let u = cross(sub(p, a), d) / den;
                if t > 1e-12 && t < 1.0 - 1e-12 && (-1e-12..=1.0 + 1e-12).contains(&u) {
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
    cells: HashMap<[i64; 3], Vec<u32>>,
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
    let facets = topo.facets();
    let extent = coords
        .iter()
        .flat_map(|p| [p[0].abs(), p[1].abs(), p[2].abs()])
        .fold(1.0f64, f64::max);
    let mut weld = Welder {
        eps: 1e-9 * extent.max(1000.0),
        cells: HashMap::new(),
        coords: Vec::new(),
    };
    let mut lower: Vec<[u32; 3]> = Vec::new();
    let mut upper: Vec<[u32; 3]> = Vec::new();
    // Vertical triangles (cut walls), grouped by the plan segment they stand on.
    let mut walls: HashMap<[[u64; 2]; 2], ([P2; 2], Vec<[[f64; 3]; 3]>)> = HashMap::new();
    let mut order: Vec<[[u64; 2]; 2]> = Vec::new();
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
        let up = a2 > 0.0;
        for f in &facets {
            if !overlaps(&pit.bb, &f.bb) {
                continue;
            }
            let piece = clip_to_triangle(&pit.p, &f.p);
            if piece.is_empty() {
                continue;
            }
            let below: Vec<f64> = piece.iter().map(|&q| f.at(q) - pit.at(q)).collect();
            let q = clip_linear(&piece, &below);
            if q.len() < 3 {
                continue;
            }
            // A pit piece lying on the ground bounds no void.
            let thick = q
                .iter()
                .map(|&p| f.at(p) - pit.at(p))
                .fold(0.0f64, f64::max);
            if thick <= 1e-12 * extent {
                continue;
            }
            if up {
                let area: f64 = (1..q.len() - 1)
                    .map(|i| cross(sub(q[i], q[0]), sub(q[i + 1], q[0])))
                    .sum::<f64>();
                if area > 1e-9 * extent.max(1.0) {
                    return Err(MineplanningError::SolverError {
                        solver: "pit_surface",
                        message: "the ground stands above the pit rim inside the pit opening; the walls do not daylight".into(),
                    });
                }
                continue;
            }
            let lo: Vec<u32> = q
                .iter()
                .map(|&p| weld.id([p[0], p[1], pit.at(p)]))
                .collect();
            let hi: Vec<u32> = q.iter().map(|&p| weld.id([p[0], p[1], f.at(p)])).collect();
            for (ids, out, flip) in [(&lo, &mut lower, false), (&hi, &mut upper, true)] {
                let mut ring: Vec<u32> = Vec::with_capacity(ids.len());
                for &i in ids.iter() {
                    if ring.last() != Some(&i) && ring.first() != Some(&i) {
                        ring.push(i);
                    }
                }
                for i in 1..ring.len().saturating_sub(1) {
                    // `q` runs counter-clockwise in plan; pit pieces keep the downward
                    // orientation of their triangle, ground pieces face up.
                    if flip {
                        out.push([ring[0], ring[i], ring[i + 1]]);
                    } else {
                        out.push([ring[0], ring[i + 1], ring[i]]);
                    }
                }
            }
        }
    }
    for k in &order {
        let (seg, group) = &walls[k];
        wall_below(&facets, *seg, group, &mut weld, &mut lower);
    }
    // Daylight: directed edges of the pit pieces with no reversed partner among them.
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    for t in &lower {
        for k in 0..3 {
            *edges.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let mut next: HashMap<u32, u32> = HashMap::new();
    let mut starts: Vec<u32> = Vec::new();
    for t in &lower {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !edges.contains_key(&(b, a)) {
                next.insert(a, b);
                starts.push(a);
            }
        }
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut daylight = Vec::new();
    for s in starts {
        if seen.contains(&s) {
            continue;
        }
        let mut loop_pts = Vec::new();
        let mut c = s;
        while seen.insert(c) {
            loop_pts.push(weld.coords[c as usize]);
            match next.get(&c) {
                Some(&n) => c = n,
                None => break,
            }
        }
        if loop_pts.len() >= 3 {
            daylight.push(loop_pts);
        }
    }
    let n_pit = lower.len();
    lower.extend(upper);
    let mut coords = weld.coords;
    split_pinches(&mut coords, &mut lower);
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
        .max_by(|x, y| dist(p[x.0], p[x.1]).total_cmp(&dist(p[y.0], p[y.1])))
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
    facets: &[Facet],
    seg: [P2; 2],
    group: &[[[f64; 3]; 3]],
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
    let mut hull: Vec<P2> = Vec::with_capacity(4);
    for p in [[0.0, lo0], [1.0, lo1], [1.0, hi1], [0.0, hi0]] {
        if p[1].is_finite() && hull.last() != Some(&p) && hull.first() != Some(&p) {
            hull.push(p);
        }
    }
    if hull.len() < 3 {
        return;
    }
    let first = group[0].map(tz);
    if cross(sub(first[1], first[0]), sub(first[2], first[0])) < 0.0 {
        hull.reverse();
    }
    let bb = [
        s[0].min(e[0]),
        s[1].min(e[1]),
        s[0].max(e[0]),
        s[1].max(e[1]),
    ];
    for f in facets {
        if !overlaps(&bb, &f.bb) {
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
        let mut poly = hull.clone();
        for side in 0..3 {
            let vals: Vec<f64> = poly
                .iter()
                .map(|q| match side {
                    0 => q[0] - lo,
                    1 => hi - q[0],
                    _ => g0 + q[0] * (g1 - g0) - q[1],
                })
                .collect();
            poly = clip_linear(&poly, &vals);
        }
        let mut ring: Vec<u32> = Vec::with_capacity(poly.len());
        for q in &poly {
            let xy = add(s, scale(d, q[0]));
            let id = weld.id([xy[0], xy[1], q[1]]);
            if ring.last() != Some(&id) && ring.first() != Some(&id) {
                ring.push(id);
            }
        }
        for k in 1..ring.len().saturating_sub(1) {
            out.push([ring[0], ring[k], ring[k + 1]]);
        }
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
    let mut by_edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by_edge
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(3 * f + k);
        }
    }
    let mut keys: Vec<(u32, u32)> = by_edge.keys().copied().collect();
    keys.sort_unstable();
    // Partner half-edge of every half-edge (usize::MAX: none).
    let mut partner = vec![usize::MAX; 3 * tris.len()];
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross3 = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    for key in keys {
        let hs = &by_edge[&key];
        let forward = |h: usize| tris[h / 3][h % 3] == key.0;
        if hs.len() == 2 {
            if forward(hs[0]) != forward(hs[1]) {
                partner[hs[0]] = hs[1];
                partner[hs[1]] = hs[0];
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
        let mut around: Vec<(f64, usize)> = hs
            .iter()
            .map(|&h| {
                let w = coords[tris[h / 3][(h % 3 + 2) % 3] as usize];
                let d = sub3(w, u);
                (dot3(d, b).atan2(dot3(d, a)), h)
            })
            .collect();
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
    let mut parent: Vec<usize> = (0..3 * tris.len()).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for h in 0..3 * tris.len() {
        let g = partner[h];
        if g == usize::MAX {
            continue;
        }
        let (f, k, fg, kg) = (h / 3, h % 3, g / 3, g % 3);
        // Half-edge h runs a -> b; its partner runs b -> a.
        for (c, cg) in [(k, (kg + 1) % 3), ((k + 1) % 3, kg)] {
            let (x, y) = (root(&mut parent, 3 * f + c), root(&mut parent, 3 * fg + cg));
            if x != y {
                parent[x.max(y)] = x.min(y);
            }
        }
    }
    let mut owner: HashMap<u32, usize> = HashMap::new();
    let mut copy: HashMap<usize, u32> = HashMap::new();
    for corner in 0..3 * tris.len() {
        let r = root(&mut parent, corner);
        let v = tris[corner / 3][corner % 3];
        let first = *owner.entry(v).or_insert(r);
        if first != r {
            let id = *copy.entry(r).or_insert_with(|| {
                coords.push(coords[v as usize]);
                (coords.len() - 1) as u32
            });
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
}
