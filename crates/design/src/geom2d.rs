//! Plan (2D) geometry kernel: integer-snapped polygon booleans, variable-distance
//! offsets of closed regions and open strings, and string cleanup.
//!
//! Closed rings are vertex lists without a repeated closing vertex. A region is a
//! set of rings: outer rings counter-clockwise, holes clockwise, so the region lies
//! on the left of every directed edge.

use rayon::prelude::*;

use crate::util::{FastBuildHasher, FastMap};

pub type P2 = [f64; 2];
pub type Ring = Vec<P2>;
pub type Region = Vec<Ring>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Intersection,
    Difference,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    Positive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Join {
    #[serde(rename = "mitre")]
    Mitre,
    #[serde(rename = "round")]
    Round,
    #[serde(rename = "square")]
    Square,
}

impl Join {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "mitre" | "miter" => Some(Self::Mitre),
            "round" => Some(Self::Round),
            "square" => Some(Self::Square),
            _ => None,
        }
    }
}

pub fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

pub fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}

pub fn scale(a: P2, s: f64) -> P2 {
    [a[0] * s, a[1] * s]
}

pub fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub fn cross(a: P2, b: P2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
pub(crate) fn norm_sq(a: P2) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

#[inline]
pub(crate) fn dist_sq(a: P2, b: P2) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

pub fn norm(a: P2) -> f64 {
    a[0].hypot(a[1])
}

pub fn dist(a: P2, b: P2) -> f64 {
    norm(sub(a, b))
}

pub(crate) fn unit(v: P2) -> P2 {
    let l = norm(v);
    if l > 0.0 {
        [v[0] / l, v[1] / l]
    } else {
        [0.0, 0.0]
    }
}

pub(crate) fn centroid(ring: &[P2]) -> P2 {
    let n = ring.len();
    let o = ring[0];
    let (mut cx, mut cy, mut a2) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let p = sub(ring[i], o);
        let q = sub(ring[(i + 1) % n], o);
        let c = cross(p, q);
        a2 += c;
        cx += (p[0] + q[0]) * c;
        cy += (p[1] + q[1]) * c;
    }
    if a2.abs() < 1e-300 {
        return o;
    }
    [o[0] + cx / (3.0 * a2), o[1] + cy / (3.0 * a2)]
}

pub(crate) fn angle_about(c: P2, p: P2) -> f64 {
    let d = sub(p, c);
    d[1].atan2(d[0])
}

pub(crate) fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(t) - std::f64::consts::PI
}

pub(crate) fn bbox_overlaps(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

pub(crate) fn bbox_contains(b: &[f64; 4], p: P2) -> bool {
    p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
}

pub(crate) fn bbox_of_pts(pts: impl IntoIterator<Item = P2>) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    for p in pts {
        any = true;
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    any.then_some(b)
}

/// Remaps per-edge values (edge `i`: vertex `i` to `i + 1`) after reversing a ring's vertices.
pub(crate) fn reverse_ring_edges<T>(vals: &mut [T]) {
    let n = vals.len();
    if n > 1 {
        vals[..n - 1].reverse();
    }
}

/// Keeps the part of polygon `poly` where the linear function `f(p) >= 0`
/// (Sutherland-Hodgman against one half-plane), writing into `out`.
pub(crate) fn clip_linear_into(poly: &[P2], out: &mut Vec<P2>, f: impl Fn(P2) -> f64) {
    out.clear();
    let n = poly.len();
    if n == 0 {
        return;
    }
    let (mut a, mut fa) = (poly[0], f(poly[0]));
    let (p0, f0) = (a, fa);
    for i in 0..n {
        let (b, fb) = if i + 1 < n {
            let p = poly[i + 1];
            (p, f(p))
        } else {
            (p0, f0)
        };
        if fa >= 0.0 {
            out.push(a);
        }
        if (fa >= 0.0) != (fb >= 0.0) {
            let t = fa / (fa - fb);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
        (a, fa) = (b, fb);
    }
}

/// Fixed-capacity stack Sutherland-Hodgman clip against one half-plane `f(p) >= 0`.
pub(crate) fn clip_linear_stack<const N: usize>(
    poly: &[P2],
    out: &mut [P2; N],
    f: impl Fn(P2) -> f64,
) -> usize {
    let n = poly.len();
    if n == 0 {
        return 0;
    }
    let mut len = 0usize;
    let (mut a, mut fa) = (poly[0], f(poly[0]));
    let (p0, f0) = (a, fa);
    for i in 0..n {
        let (b, fb) = if i + 1 < n {
            let p = poly[i + 1];
            (p, f(p))
        } else {
            (p0, f0)
        };
        if fa >= 0.0 && len < N {
            out[len] = a;
            len += 1;
        }
        if (fa >= 0.0) != (fb >= 0.0) && len < N {
            let t = fa / (fa - fb);
            out[len] = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            len += 1;
        }
        (a, fa) = (b, fb);
    }
    len
}

/// Keeps the part of polygon `poly` where the linear function `f(p) >= 0`
/// (Sutherland-Hodgman against one half-plane).
#[cfg(test)]
pub(crate) fn clip_linear(poly: &[P2], f: impl Fn(P2) -> f64) -> Vec<P2> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    clip_linear_into(poly, &mut out, f);
    out
}

/// Clips a polygon to the left of each edge of a counter-clockwise convex polygon `clip`.
#[allow(dead_code)]
pub(crate) fn clip_to_convex(poly: &[P2], clip: &[P2]) -> Vec<P2> {
    let m = clip.len();
    let mut cur = poly.to_vec();
    let mut tmp = Vec::with_capacity(poly.len() + m);
    for i in 0..m {
        if cur.len() < 3 {
            return Vec::new();
        }
        let (a, b) = (clip[i], clip[(i + 1) % m]);
        clip_linear_into(&cur, &mut tmp, |q| cross(sub(b, a), sub(q, a)));
        std::mem::swap(&mut cur, &mut tmp);
    }
    if cur.len() < 3 { Vec::new() } else { cur }
}

/// Shoelace signed area, positive when counter-clockwise.
pub fn signed_area(ring: &[P2]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    // Rebase on the first vertex so large map coordinates do not cancel.
    let o = ring[0];
    let mut s = 0.0;
    for i in 1..n - 1 {
        s += cross(sub(ring[i], o), sub(ring[i + 1], o));
    }
    0.5 * s
}

pub fn region_area(region: &[Ring]) -> f64 {
    region.iter().map(|r| signed_area(r)).sum()
}

pub fn perimeter(ring: &[P2]) -> f64 {
    let n = ring.len();
    (0..n).map(|i| dist(ring[i], ring[(i + 1) % n])).sum()
}

/// Sum of the winding numbers of `rings` around `p`.
pub fn winding(p: P2, rings: &[Ring]) -> i32 {
    let mut w = 0;
    for ring in rings {
        let n = ring.len();
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            if a[1] <= p[1] {
                if b[1] > p[1] && cross(sub(b, a), sub(p, a)) > 0.0 {
                    w += 1;
                }
            } else if b[1] <= p[1] && cross(sub(b, a), sub(p, a)) < 0.0 {
                w -= 1;
            }
        }
    }
    w
}

pub fn contains(region: &[Ring], p: P2) -> bool {
    winding(p, region) > 0
}

pub fn bbox(region: &[Ring]) -> Option<[f64; 4]> {
    bbox_of_pts(region.iter().flatten().copied())
}

/// Closest point on segment `ab` to `p`, with its parameter in `[0, 1]`.
pub fn closest_on_segment(p: P2, a: P2, b: P2) -> (P2, f64) {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 == 0.0 {
        return (a, 0.0);
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    (add(a, scale(ab, t)), t)
}

/// Distance from `p` to the boundary of `region`.
pub fn boundary_distance(p: P2, region: &[Ring]) -> f64 {
    let mut best_sq = f64::INFINITY;
    for r in region {
        let n = r.len();
        for i in 0..n {
            let (q, _) = closest_on_segment(p, r[i], r[(i + 1) % n]);
            best_sq = best_sq.min(dist_sq(p, q));
        }
    }
    best_sq.sqrt()
}

// ---------------------------------------------------------------------------
// Booleans
// ---------------------------------------------------------------------------

type IP = [i64; 2];

fn orient(a: IP, b: IP, c: IP) -> i128 {
    let abx = i128::from(b[0] - a[0]);
    let aby = i128::from(b[1] - a[1]);
    let acx = i128::from(c[0] - a[0]);
    let acy = i128::from(c[1] - a[1]);
    abx * acy - aby * acx
}

fn on_segment(p: IP, a: IP, b: IP) -> bool {
    p != a
        && p != b
        && p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
        && orient(a, b, p) == 0
}

/// Extent-rebased snapping frame: `q = round((p - centre) * scale)`.
struct Frame {
    centre: P2,
    scale: f64,
}

impl Frame {
    fn new(b: [f64; 4]) -> Self {
        let centre = [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])];
        let extent = (b[2] - b[0]).max(b[3] - b[1]).max(1e-9);
        // A power of two keeps the scaling exact; 4e8 units over the extent keeps
        // every orientation product far inside i128 and every coordinate exact in f64.
        let exp = (4e8 / extent).log2().floor().clamp(-60.0, 60.0);
        Self {
            centre,
            scale: exp.exp2(),
        }
    }

    fn snap(&self, p: P2) -> IP {
        [
            ((p[0] - self.centre[0]) * self.scale).round() as i64,
            ((p[1] - self.centre[1]) * self.scale).round() as i64,
        ]
    }

    fn back(&self, q: IP) -> P2 {
        [
            q[0] as f64 / self.scale + self.centre[0],
            q[1] as f64 / self.scale + self.centre[1],
        ]
    }
}

#[derive(Clone, Copy)]
struct Edge {
    a: IP,
    b: IP,
    group: u8,
}

fn snap_edges(frame: &Frame, region: &[Ring], group: u8, out: &mut Vec<Edge>) {
    for ring in region {
        let pts: Vec<IP> = ring.iter().map(|&p| frame.snap(p)).collect();
        let n = pts.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if a != b {
                out.push(Edge { a, b, group });
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SweepEdge {
    x0: i64,
    x1: i64,
    y0: i64,
    y1: i64,
    idx: u32,
}

/// Pairs of edges whose x and y ranges overlap, from a sweep in x.
fn candidate_pairs(edges: &[Edge], mut visit: impl FnMut(usize, usize)) {
    let mut order: Vec<SweepEdge> = edges
        .iter()
        .enumerate()
        .map(|(i, e)| SweepEdge {
            x0: e.a[0].min(e.b[0]),
            x1: e.a[0].max(e.b[0]),
            y0: e.a[1].min(e.b[1]),
            y1: e.a[1].max(e.b[1]),
            idx: i as u32,
        })
        .collect();
    order.sort_unstable_by_key(|e| e.x0);
    let n = order.len();
    for oi in 0..n {
        let e = order[oi];
        let i = e.idx as usize;
        for f in &order[oi + 1..] {
            if f.x0 > e.x1 {
                break;
            }
            if f.y1 < e.y0 || f.y0 > e.y1 {
                continue;
            }
            visit(i, f.idx as usize);
        }
    }
}

fn proper_crossing(e: Edge, f: Edge) -> Option<P2> {
    let d1 = orient(f.a, f.b, e.a);
    let d2 = orient(f.a, f.b, e.b);
    let d3 = orient(e.a, e.b, f.a);
    let d4 = orient(e.a, e.b, f.b);
    if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)) {
        let t = d1 as f64 / (d1 - d2) as f64;
        Some([
            e.a[0] as f64 + t * (e.b[0] - e.a[0]) as f64,
            e.a[1] as f64 + t * (e.b[1] - e.a[1]) as f64,
        ])
    } else {
        None
    }
}

/// Whether segment `a b` meets the closed unit square centred on lattice point `h`.
fn meets_pixel(a: IP, b: IP, h: IP) -> bool {
    let (a2, b2) = ([2 * a[0], 2 * a[1]], [2 * b[0], 2 * b[1]]);
    let (cx, cy) = (2 * h[0], 2 * h[1]);
    if a2[0].max(b2[0]) < cx - 1 || a2[0].min(b2[0]) > cx + 1 {
        return false;
    }
    if a2[1].max(b2[1]) < cy - 1 || a2[1].min(b2[1]) > cy + 1 {
        return false;
    }
    let s = [
        [cx - 1, cy - 1],
        [cx + 1, cy - 1],
        [cx + 1, cy + 1],
        [cx - 1, cy + 1],
    ]
    .map(|c| orient(a2, b2, c).signum());
    !(s.iter().all(|&v| v > 0) || s.iter().all(|&v| v < 0))
}

fn push_split_chain(out: &mut Vec<Edge>, e: Edge, via: impl IntoIterator<Item = IP>) {
    let mut prev = e.a;
    for p in via.into_iter().chain(std::iter::once(e.b)) {
        if p != prev {
            out.push(Edge {
                a: prev,
                b: p,
                group: e.group,
            });
            prev = p;
        }
    }
}

/// Snap rounding (Hobby): every vertex and every rounded crossing is a hot pixel,
/// and each edge is rerouted through the centres of the hot pixels it passes
/// through, so the rounded edges meet only at lattice points. Collinear overlaps
/// and T-junctions left over are then split exactly at existing lattice points.
fn split_edges(edges: Vec<Edge>) -> Vec<Edge> {
    let mut hot: Vec<IP> = edges.iter().flat_map(|e| [e.a, e.b]).collect();
    candidate_pairs(&edges, |i, j| {
        if let Some(p) = proper_crossing(edges[i], edges[j]) {
            hot.push([p[0].round() as i64, p[1].round() as i64]);
        }
    });
    hot.sort_unstable();
    hot.dedup();
    let (mut lo, mut hi) = ([i64::MAX; 2], [i64::MIN; 2]);
    for h in &hot {
        for ax in 0..2 {
            lo[ax] = lo[ax].min(h[ax]);
            hi[ax] = hi[ax].max(h[ax]);
        }
    }
    let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1);
    let cell = (extent / ((hot.len() as f64).sqrt().ceil() as i64).max(1)).max(2);
    let nx = ((hi[0] - lo[0]).div_euclid(cell) + 1) as usize;
    let ny = ((hi[1] - lo[1]).div_euclid(cell) + 1) as usize;
    let mut offsets = vec![0u32; nx * ny + 1];
    for &h in &hot {
        let gx = (h[0] - lo[0]).div_euclid(cell) as usize;
        let gy = (h[1] - lo[1]).div_euclid(cell) as usize;
        offsets[gy * nx + gx + 1] += 1;
    }
    for i in 0..nx * ny {
        offsets[i + 1] += offsets[i];
    }
    let mut hot_entries = vec![[0i64; 2]; hot.len()];
    let mut cursor = offsets[..nx * ny].to_vec();
    for &h in &hot {
        let gx = (h[0] - lo[0]).div_euclid(cell) as usize;
        let gy = (h[1] - lo[1]).div_euclid(cell) as usize;
        let ci = gy * nx + gx;
        hot_entries[cursor[ci] as usize] = h;
        cursor[ci] += 1;
    }
    let gx_clamped = |x: i64| (x - lo[0]).div_euclid(cell).clamp(0, nx as i64 - 1) as usize;
    let gy_clamped = |y: i64| (y - lo[1]).div_euclid(cell).clamp(0, ny as i64 - 1) as usize;
    let mut out: Vec<Edge> = Vec::with_capacity(edges.len() * 2);
    let mut via: Vec<(i128, IP)> = Vec::new();
    for e in &edges {
        via.clear();
        let ex0 = e.a[0].min(e.b[0]) - 1;
        let ex1 = e.a[0].max(e.b[0]) + 1;
        let ey0 = e.a[1].min(e.b[1]) - 1;
        let ey1 = e.a[1].max(e.b[1]) + 1;
        let gx0 = gx_clamped(ex0);
        let gx1 = gx_clamped(ex1);
        let gy0 = gy_clamped(ey0);
        let gy1 = gy_clamped(ey1);
        let d = [i128::from(e.b[0] - e.a[0]), i128::from(e.b[1] - e.a[1])];
        let mut visit_cell = |gx: usize, gy: usize| {
            let ci = gy * nx + gx;
            let start = offsets[ci] as usize;
            let end = offsets[ci + 1] as usize;
            for &h in &hot_entries[start..end] {
                if meets_pixel(e.a, e.b, h) {
                    let t = i128::from(h[0] - e.a[0]) * d[0] + i128::from(h[1] - e.a[1]) * d[1];
                    via.push((t, h));
                }
            }
        };
        let n_gx = gx1 - gx0 + 1;
        let n_gy = gy1 - gy0 + 1;
        if n_gx * n_gy <= 16 {
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    visit_cell(gx, gy);
                }
            }
        } else if n_gy <= n_gx {
            let dx = (e.b[0] - e.a[0]) as f64;
            let dy = (e.b[1] - e.a[1]) as f64;
            let ax = e.a[0] as f64;
            let ay = e.a[1] as f64;
            for gy in gy0..=gy1 {
                let ry0 = (lo[1] + gy as i64 * cell - 2) as f64;
                let ry1 = (lo[1] + (gy as i64 + 1) * cell + 2) as f64;
                let t0 = ((ry0 - ay) / dy).clamp(0.0, 1.0);
                let t1 = ((ry1 - ay) / dy).clamp(0.0, 1.0);
                let xa = ax + t0 * dx;
                let xb = ax + t1 * dx;
                let sx0 = (xa.min(xb).floor() as i64 - 2).max(ex0);
                let sx1 = (xa.max(xb).ceil() as i64 + 2).min(ex1);
                let cx0 = gx_clamped(sx0).max(gx0);
                let cx1 = gx_clamped(sx1).min(gx1);
                for gx in cx0..=cx1 {
                    visit_cell(gx, gy);
                }
            }
        } else {
            let dx = (e.b[0] - e.a[0]) as f64;
            let dy = (e.b[1] - e.a[1]) as f64;
            let ax = e.a[0] as f64;
            let ay = e.a[1] as f64;
            for gx in gx0..=gx1 {
                let rx0 = (lo[0] + gx as i64 * cell - 2) as f64;
                let rx1 = (lo[0] + (gx as i64 + 1) * cell + 2) as f64;
                let t0 = ((rx0 - ax) / dx).clamp(0.0, 1.0);
                let t1 = ((rx1 - ax) / dx).clamp(0.0, 1.0);
                let ya = ay + t0 * dy;
                let yb = ay + t1 * dy;
                let sy0 = (ya.min(yb).floor() as i64 - 2).max(ey0);
                let sy1 = (ya.max(yb).ceil() as i64 + 2).min(ey1);
                let cy0 = gy_clamped(sy0).max(gy0);
                let cy1 = gy_clamped(sy1).min(gy1);
                for gy in cy0..=cy1 {
                    visit_cell(gx, gy);
                }
            }
        }
        via.sort_unstable();
        push_split_chain(&mut out, *e, via.iter().map(|&(_, p)| p));
    }
    // Exact splits at lattice points lying inside other edges (no rounding).
    for _round in 0..64 {
        let mut splits: Vec<Vec<IP>> = vec![Vec::new(); out.len()];
        let mut any = false;
        candidate_pairs(&out, |i, j| {
            let (e, f) = (out[i], out[j]);
            for (p, target) in [(e.a, j), (e.b, j), (f.a, i), (f.b, i)] {
                let t = out[target];
                if on_segment(p, t.a, t.b) {
                    splits[target].push(p);
                    any = true;
                }
            }
        });
        if !any {
            break;
        }
        let mut next = Vec::with_capacity(out.len() + 16);
        for (i, e) in out.iter().enumerate() {
            let s = &mut splits[i];
            if s.is_empty() {
                next.push(*e);
                continue;
            }
            let d = [i128::from(e.b[0] - e.a[0]), i128::from(e.b[1] - e.a[1])];
            s.sort_by_key(|p| i128::from(p[0] - e.a[0]) * d[0] + i128::from(p[1] - e.a[1]) * d[1]);
            s.dedup();
            push_split_chain(&mut next, *e, s.iter().copied());
        }
        out = next;
    }
    out
}

/// Exact winding numbers of both groups on the left of a sub-edge, from integer
/// axis-aligned rays cast from the sub-edge midpoint (coordinates doubled so the
/// midpoint is a lattice point). Edges are bucketed by y for horizontal rays and by x
/// for vertical ones in flat CSR arrays.
struct WindingIndex<'a> {
    edges: &'a [Edge],
    lo: [i64; 2],
    step: [i64; 2],
    nb: usize,
    offsets: [Vec<u32>; 2],
    entries: [Vec<u32>; 2],
}

impl<'a> WindingIndex<'a> {
    fn new(edges: &'a [Edge]) -> Self {
        let nb = ((edges.len() as f64).sqrt().ceil() as usize).clamp(1, 4096);
        let mut lo = [i64::MAX; 2];
        let mut hi = [i64::MIN; 2];
        for e in edges {
            for ax in 0..2 {
                lo[ax] = lo[ax].min(e.a[ax].min(e.b[ax]));
                hi[ax] = hi[ax].max(e.a[ax].max(e.b[ax]));
            }
        }
        let mut step = [1i64; 2];
        let mut offsets = [vec![0u32; nb + 1], vec![0u32; nb + 1]];
        let mut entries = [Vec::new(), Vec::new()];
        for ax in 0..2 {
            step[ax] = ((hi[ax] - lo[ax]) / nb as i64 + 1).max(1);
            for e in edges {
                let b0 = (((e.a[ax].min(e.b[ax]) - lo[ax]) / step[ax]) as usize).min(nb - 1);
                let b1 = (((e.a[ax].max(e.b[ax]) - lo[ax]) / step[ax]) as usize).min(nb - 1);
                for b in b0..=b1 {
                    offsets[ax][b + 1] += 1;
                }
            }
            for b in 0..nb {
                offsets[ax][b + 1] += offsets[ax][b];
            }
            let total = offsets[ax][nb] as usize;
            let mut ent = vec![0u32; total];
            let mut cursor = offsets[ax][..nb].to_vec();
            for (k, e) in edges.iter().enumerate() {
                let b0 = (((e.a[ax].min(e.b[ax]) - lo[ax]) / step[ax]) as usize).min(nb - 1);
                let b1 = (((e.a[ax].max(e.b[ax]) - lo[ax]) / step[ax]) as usize).min(nb - 1);
                for c in &mut cursor[b0..=b1] {
                    ent[*c as usize] = k as u32;
                    *c += 1;
                }
            }
            entries[ax] = ent;
        }
        Self {
            edges,
            lo,
            step,
            nb,
            offsets,
            entries,
        }
    }

    /// Winding numbers just left of the directed sub-edge `lo -> hi`, ignoring
    /// edges that coincide with it (their step is added by the caller).
    fn left_of(&self, lo: IP, hi: IP) -> [i32; 2] {
        let d = [hi[0] - lo[0], hi[1] - lo[1]];
        // Axis direction pointing most into the left half-plane of d.
        let dirs: [([i64; 2], i64); 4] = [
            ([1, 0], -d[1]),
            ([0, 1], d[0]),
            ([-1, 0], d[1]),
            ([0, -1], -d[0]),
        ];
        let (r, _) = dirs.into_iter().max_by_key(|&(_, c)| c).unwrap();
        let m = [lo[0] + hi[0], lo[1] + hi[1]];
        // A horizontal ray needs edges spanning m's y (axis 1), a vertical one m's x.
        let ax = if r[1] == 0 { 1 } else { 0 };
        let bi = (m[ax].div_euclid(2) - self.lo[ax]).div_euclid(self.step[ax]);
        let mut w = [0i32; 2];
        if bi < 0 || bi >= self.nb as i64 {
            return w;
        }
        let b = bi as usize;
        let start = self.offsets[ax][b] as usize;
        let end = self.offsets[ax][b + 1] as usize;
        let side = |q: IP| r[0] * (2 * q[1] - m[1]) - r[1] * (2 * q[0] - m[0]);
        for &ei in &self.entries[ax][start..end] {
            let e = self.edges[ei as usize];
            let (sa, sb) = (side(e.a), side(e.b));
            let a2 = [2 * e.a[0], 2 * e.a[1]];
            let b2 = [2 * e.b[0], 2 * e.b[1]];
            if sa <= 0 && sb > 0 {
                if orient(a2, b2, m) > 0 {
                    w[e.group as usize] += 1;
                }
            } else if sb <= 0 && sa > 0 && orient(a2, b2, m) < 0 {
                w[e.group as usize] -= 1;
            }
        }
        w
    }
}

fn filled(w: i32, fill: FillRule) -> bool {
    match fill {
        FillRule::NonZero => w != 0,
        FillRule::Positive => w > 0,
    }
}

fn apply(op: BoolOp, a: bool, b: bool) -> bool {
    match op {
        BoolOp::Union => a || b,
        BoolOp::Intersection => a && b,
        BoolOp::Difference => a && !b,
        BoolOp::Xor => a != b,
    }
}

/// Polygon boolean of subject `a` and clip `b` under one fill rule.
///
/// Coordinates are rebased on the joint bounding-box centre and snapped to a
/// power-of-two integer grid of about `4e8` units across the extent, so the
/// resolution depends only on the extent, never on map-coordinate magnitude.
pub fn boolean(a: &[Ring], b: &[Ring], op: BoolOp, fill: FillRule) -> Region {
    match classify(a, b, op, fill) {
        Some((frame, out)) => assemble(&frame, out, 2),
        None => Vec::new(),
    }
}

/// Directed boundary sub-edges of the boolean result (filled side on the left).
fn classify(a: &[Ring], b: &[Ring], op: BoolOp, fill: FillRule) -> Option<(Frame, Vec<(IP, IP)>)> {
    let bb = bbox_of_pts(a.iter().chain(b).flatten().copied())?;
    let frame = Frame::new(bb);
    let mut edges = Vec::new();
    snap_edges(&frame, a, 0, &mut edges);
    snap_edges(&frame, b, 1, &mut edges);
    if edges.is_empty() {
        return None;
    }
    let edges = split_edges(edges);
    let index = WindingIndex::new(&edges);
    // Net direction of the coincident copies of each sub-edge, per group
    // (+1 for lo -> hi): the winding step from its right side to its left.
    let mut raw: Vec<(IP, IP, u8, i8)> = Vec::with_capacity(edges.len());
    for e in &edges {
        if e.a <= e.b {
            raw.push((e.a, e.b, e.group, 1));
        } else {
            raw.push((e.b, e.a, e.group, -1));
        }
    }
    raw.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut merged: Vec<(IP, IP, [i32; 2])> = Vec::with_capacity(raw.len());
    for (lo, hi, group, s) in raw {
        if let Some(last) = merged.last_mut()
            && last.0 == lo
            && last.1 == hi
        {
            last.2[group as usize] += i32::from(s);
        } else {
            let mut step = [0i32; 2];
            step[group as usize] = i32::from(s);
            merged.push((lo, hi, step));
        }
    }
    let eval = |&(lo, hi, step): &(IP, IP, [i32; 2])| -> Option<(IP, IP)> {
        let wl = index.left_of(lo, hi);
        let wr = [wl[0] - step[0], wl[1] - step[1]];
        let left = apply(op, filled(wl[0], fill), filled(wl[1], fill));
        let right = apply(op, filled(wr[0], fill), filled(wr[1], fill));
        if left && !right {
            Some((lo, hi))
        } else if right && !left {
            Some((hi, lo))
        } else {
            None
        }
    };
    let out: Vec<(IP, IP)> = if merged.len() >= 512 {
        merged.par_iter().filter_map(eval).collect()
    } else {
        merged.iter().filter_map(eval).collect()
    };
    Some((frame, out))
}

fn assemble(frame: &Frame, edges: Vec<(IP, IP)>, slack: i128) -> Region {
    let mut outgoing: FastMap<IP, Vec<usize>> =
        FastMap::with_capacity_and_hasher(edges.len(), FastBuildHasher);
    for (k, e) in edges.iter().enumerate() {
        outgoing.entry(e.0).or_default().push(k);
    }
    let mut used = vec![false; edges.len()];
    let mut rings: Vec<(f64, Ring)> = Vec::new();
    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        let mut ring: Vec<IP> = Vec::new();
        let mut k = start;
        loop {
            used[k] = true;
            let (a, b) = edges[k];
            ring.push(a);
            if b == edges[start].0 {
                break;
            }
            let din = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64];
            let mut best: Option<(f64, usize)> = None;
            if let Some(cands) = outgoing.get(&b) {
                for &c in cands {
                    if used[c] {
                        continue;
                    }
                    let e = edges[c];
                    let dout = [(e.1[0] - e.0[0]) as f64, (e.1[1] - e.0[1]) as f64];
                    let turn = cross(din, dout).atan2(dot(din, dout));
                    if best.is_none_or(|(t, _)| turn > t) {
                        best = Some((turn, c));
                    }
                }
            }
            match best {
                Some((_, c)) => k = c,
                None => break,
            }
        }
        let ring = drop_collinear(ring, slack);
        if ring.len() >= 3 {
            let pts: Ring = ring.into_iter().map(|q| frame.back(q)).collect();
            let area = signed_area(&pts).abs();
            rings.push((area, pts));
        }
    }
    // Deterministic order: largest absolute area first, ties by first vertex.
    rings.sort_by(|(ar, r), (as_, s)| {
        as_.total_cmp(ar)
            .then(r[0][0].total_cmp(&s[0][0]))
            .then(r[0][1].total_cmp(&s[0][1]))
    });
    rings.into_iter().map(|(_, r)| r).collect()
}

/// Drops vertices within `slack` snapped units of the chord of their neighbours (and
/// between them), which removes the near-collinear vertices snap rounding leaves
/// where offset pieces meet; geometry moves by at most `slack` units.
fn drop_collinear(mut ring: Vec<IP>, slack: i128) -> Vec<IP> {
    let mut keep: Vec<IP> = Vec::with_capacity(ring.len());
    let slack2 = slack * slack;
    loop {
        let n = ring.len();
        if n < 3 {
            return ring;
        }
        keep.clear();
        let mut changed = false;
        // A vertex is tested only against neighbours that stay, so one pass never
        // drops two adjacent vertices (which would let the error accumulate).
        let mut first_dropped = false;
        let mut prev_dropped = false;
        for i in 0..n {
            let p = *keep.last().unwrap_or(&ring[(i + n - 1) % n]);
            let c = ring[i];
            let q = ring[(i + 1) % n];
            let pq = [i128::from(q[0] - p[0]), i128::from(q[1] - p[1])];
            let len2 = pq[0] * pq[0] + pq[1] * pq[1];
            let o = orient(p, c, q);
            let between = |u: IP, v: IP, w: IP| {
                i128::from(u[0] - v[0]) * i128::from(w[0] - v[0])
                    + i128::from(u[1] - v[1]) * i128::from(w[1] - v[1])
                    > 0
            };
            let pinned = prev_dropped || (i == n - 1 && first_dropped);
            if p == c || (!pinned && o * o <= slack2 * len2 && between(c, p, q) && between(c, q, p))
            {
                changed = true;
                prev_dropped = true;
                first_dropped |= i == 0;
                continue;
            }
            prev_dropped = false;
            keep.push(c);
        }
        if !changed {
            return keep;
        }
        std::mem::swap(&mut ring, &mut keep);
    }
}

/// Union of many rings under the positive fill rule.
pub fn union_all(parts: &[Ring]) -> Region {
    boolean(parts, &[], BoolOp::Union, FillRule::Positive)
}

/// Self-union under the positive fill rule: splits self-crossing rings and drops
/// inverted loops.
pub fn normalize(region: &[Ring]) -> Region {
    boolean(region, &[], BoolOp::Union, FillRule::Positive)
}

pub fn ccw(mut ring: Ring) -> Ring {
    if signed_area(&ring) < 0.0 {
        ring.reverse();
    }
    ring
}

/// The ring of largest positive area (the main outer ring), if any.
pub fn main_ring(region: &[Ring]) -> Option<&Ring> {
    region
        .iter()
        .filter(|r| signed_area(r) > 0.0)
        .max_by(|a, b| signed_area(a).total_cmp(&signed_area(b)))
}

/// Boundary of the set cells of an @@nx@@ by @@ny@@ raster (x fastest) whose cell
/// @@(0, 0)@@ has minimum corner @@origin@@; diagonal neighbours stay separate rings.
pub fn raster_region(mask: &[bool], nx: usize, ny: usize, origin: P2, cell: P2) -> Region {
    let at = |ix: i64, iy: i64| {
        ix >= 0
            && iy >= 0
            && (ix as usize) < nx
            && (iy as usize) < ny
            && mask[iy as usize * nx + ix as usize]
    };
    let mut edges: Vec<(IP, IP)> = Vec::new();
    for iy in 0..ny as i64 {
        for ix in 0..nx as i64 {
            if !at(ix, iy) {
                continue;
            }
            if !at(ix, iy - 1) {
                edges.push(([ix, iy], [ix + 1, iy]));
            }
            if !at(ix + 1, iy) {
                edges.push(([ix + 1, iy], [ix + 1, iy + 1]));
            }
            if !at(ix, iy + 1) {
                edges.push(([ix + 1, iy + 1], [ix, iy + 1]));
            }
            if !at(ix - 1, iy) {
                edges.push(([ix, iy + 1], [ix, iy]));
            }
        }
    }
    let unit = Frame {
        centre: [0.0, 0.0],
        scale: 1.0,
    };
    assemble(&unit, edges, 0)
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|p| [origin[0] + p[0] * cell[0], origin[1] + p[1] * cell[1]])
                .collect()
        })
        .collect()
}

/// Arc-length view of a closed ring.
#[derive(Clone, Debug)]
pub struct RingPath {
    pub pts: Vec<P2>,
    /// Arc length at each vertex, with the ring length appended.
    pub cum: Vec<f64>,
    pub length: f64,
}

impl RingPath {
    pub fn new(ring: &[P2]) -> Self {
        let n = ring.len();
        let mut cum = Vec::with_capacity(n + 1);
        let mut s = 0.0;
        cum.push(0.0);
        for i in 0..n {
            s += dist(ring[i], ring[(i + 1) % n]);
            cum.push(s);
        }
        Self {
            pts: ring.to_vec(),
            cum,
            length: s,
        }
    }

    /// Point at arc length @@s@@ (taken modulo the ring length).
    pub fn at(&self, s: f64) -> P2 {
        let n = self.pts.len();
        let s = s.rem_euclid(self.length);
        let i = match self.cum.binary_search_by(|c| c.total_cmp(&s)) {
            Ok(i) => i.min(n - 1),
            Err(i) => (i - 1).min(n - 1),
        };
        let seg = self.cum[i + 1] - self.cum[i];
        let t = if seg > 0.0 {
            (s - self.cum[i]) / seg
        } else {
            0.0
        };
        let a = self.pts[i];
        let b = self.pts[(i + 1) % n];
        add(a, scale(sub(b, a), t))
    }

    /// Nearest point: `(arc length, point, distance)`.
    pub fn project(&self, p: P2) -> (f64, P2, f64) {
        let n = self.pts.len();
        let mut best_s = 0.0;
        let mut best_q = self.pts[0];
        let mut best_d2 = f64::INFINITY;
        for i in 0..n {
            let (q, t) = closest_on_segment(p, self.pts[i], self.pts[(i + 1) % n]);
            let d2 = dist_sq(p, q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = self.cum[i] + t * (self.cum[i + 1] - self.cum[i]);
                best_q = q;
            }
        }
        (best_s, best_q, best_d2.sqrt())
    }

    /// Farthest crossing of the ray from @@c@@ at angle @@theta@@ with the ring, or the
    /// nearest point to a far point on the ray when the ray misses.
    pub fn ray_hit(&self, c: P2, theta: f64) -> (f64, P2) {
        let dir = [theta.cos(), theta.sin()];
        let n = self.pts.len();
        let mut best: Option<(f64, f64, P2)> = None;
        for i in 0..n {
            let a = self.pts[i];
            let b = self.pts[(i + 1) % n];
            let e = sub(b, a);
            let den = cross(dir, e);
            if den.abs() < 1e-300 {
                continue;
            }
            let ac = sub(a, c);
            let t = cross(ac, e) / den;
            let u = cross(ac, dir) / den;
            if t >= 0.0 && (0.0..=1.0).contains(&u) && best.is_none_or(|(bt, _, _)| t > bt) {
                let s = self.cum[i] + u * (self.cum[i + 1] - self.cum[i]);
                best = Some((t, s, add(a, scale(e, u))));
            }
        }
        match best {
            Some((_, s, q)) => (s, q),
            None => {
                let far = add(c, scale(dir, 4.0 * self.length.max(1.0)));
                let (s, q, _) = self.project(far);
                (s, q)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Offsets
// ---------------------------------------------------------------------------

fn rotate(v: P2, a: f64) -> P2 {
    let (s, c) = a.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// Circumscribed fan of `m` directions from `ua` (distance `da`) to `ub`
/// (distance `db`). With `clamp_mitre`, each point stays inside both offset
/// half-planes so it never reaches past the mitre.
fn arc_fan(ua: P2, ub: P2, da: f64, db: f64, m: usize, clamp_mitre: bool) -> Vec<P2> {
    let phi = cross(ua, ub).atan2(dot(ua, ub));
    let c = (0.5 * phi / m as f64).cos();
    (0..m)
        .map(|i| {
            let f = (i as f64 + 0.5) / m as f64;
            let u = rotate(ua, phi * f);
            let mut r = (da + (db - da) * f) / c;
            if clamp_mitre {
                for (n, d) in [(ua, da), (ub, db)] {
                    let k = dot(u, n);
                    if k > 1e-12 {
                        r = r.min(d / k);
                    }
                }
            }
            scale(u, r)
        })
        .collect()
}

/// Join fan between offset directions `ua` (distance `da`) and `ub` (distance `db`),
/// relative to the corner and excluding the two tangent points: circumscribed arc
/// pieces of at most `step` radians (round) or one bevel at the bisector (square,
/// and mitres past the limit).
fn join_points(ua: P2, ub: P2, da: f64, db: f64, join: Join, step: f64) -> Vec<P2> {
    let phi = cross(ua, ub).atan2(dot(ua, ub));
    let m = match join {
        Join::Round => ((phi.abs() / step).ceil() as usize).max(1),
        Join::Mitre | Join::Square => 2,
    };
    arc_fan(ua, ub, da, db, m, false)
}

const NIL: usize = usize::MAX;
/// Sine of the angle below which two wavefront lines count as parallel.
const PARALLEL: f64 = 1e-9;

/// Moving line `m . x = c + t d` with unit normal `m` pointing into the swept side.
#[derive(Clone, Copy, Debug)]
struct WLine {
    m: P2,
    c: f64,
    d: f64,
    /// False for the butt lines of open strings, which nothing can hit.
    real: bool,
}

impl WLine {
    fn tangent(&self) -> P2 {
        [self.m[1], -self.m[0]]
    }

    fn gap(&self, p: P2, t: f64) -> f64 {
        dot(self.m, p) - self.c - t * self.d
    }
}

/// Wavefront vertex moving as `p0 + v (t - t0)` between lines `lin` and `lout`.
#[derive(Clone, Copy, Debug)]
struct WVert {
    p0: P2,
    t0: f64,
    v: P2,
    bb: [f64; 4],
    lin: usize,
    lout: usize,
    prev: usize,
    next: usize,
    alive: bool,
    is_reflex: bool,
}

#[derive(Clone, Copy, Debug)]
struct WEvent {
    t: f64,
    split: bool,
    a: usize,
    b: usize,
}

impl PartialEq for WEvent {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}

impl Eq for WEvent {}

impl PartialOrd for WEvent {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for WEvent {
    // Reversed so the max-heap pops the earliest event; ties go edge events first,
    // then by vertex and line index, which keeps the run deterministic.
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.t.total_cmp(&self.t)
            .then(o.split.cmp(&self.split))
            .then(o.a.cmp(&self.a))
            .then(o.b.cmp(&self.b))
    }
}

fn solve(a: &WLine, b: &WLine) -> Option<P2> {
    let det = cross(a.m, b.m);
    if det.abs() <= PARALLEL {
        return None;
    }
    Some([
        (a.d * b.m[1] - b.d * a.m[1]) / det,
        (a.m[0] * b.d - b.m[0] * a.d) / det,
    ])
}

/// Time-parametrized wavefront: every line moves to its offset at `t = 1` and edge
/// (collapse), split, and vanish events are processed in ascending `t`. The swept
/// side is on the left of every directed edge.
struct Wave {
    lines: Vec<WLine>,
    line_bb: Vec<[f64; 4]>,
    verts: Vec<WVert>,
    reflex_verts: Vec<usize>,
    by_line: Vec<Vec<usize>>,
    heap: std::collections::BinaryHeap<WEvent>,
    tol: f64,
    cur_t: f64,
    open: bool,
    scheduled: bool,
    ring_buf: Vec<usize>,
    pts_buf: Vec<P2>,
}

const EMPTY_BB: [f64; 4] = [
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
];

impl Wave {
    fn new(extent: f64, open: bool) -> Self {
        Self {
            lines: Vec::new(),
            line_bb: Vec::new(),
            verts: Vec::new(),
            reflex_verts: Vec::new(),
            by_line: Vec::new(),
            heap: std::collections::BinaryHeap::new(),
            tol: 1e-10 * (1.0 + extent),
            cur_t: 0.0,
            open,
            scheduled: false,
            ring_buf: Vec::new(),
            pts_buf: Vec::new(),
        }
    }

    /// Join fan from line `la` to line `lb`: offset points relative to the corner.
    fn fan_points(&self, la: usize, lb: usize, join: Join, step: f64) -> Vec<P2> {
        let (a, b) = (self.lines[la], self.lines[lb]);
        let mut q = vec![scale(a.m, a.d)];
        q.extend(join_points(a.m, b.m, a.d, b.d, join, step));
        q.push(scale(b.m, b.d));
        // Circumscribed round pieces start and end on the edge lines.
        if (dot(a.m, q[1]) - a.d).abs() <= 1e-12 * (1.0 + a.d) {
            q.remove(0);
        }
        if q.len() > 1 && (dot(b.m, q[q.len() - 2]) - b.d).abs() <= 1e-12 * (1.0 + b.d) {
            q.pop();
        }
        q
    }

    fn at(&self, i: usize, t: f64) -> P2 {
        let v = &self.verts[i];
        add(v.p0, scale(v.v, t - v.t0))
    }

    fn line(&mut self, m: P2, p: P2, t: f64, d: f64, real: bool) -> usize {
        self.lines.push(WLine {
            m,
            c: dot(m, p) - t * d,
            d,
            real,
        });
        self.line_bb.push(EMPTY_BB);
        self.by_line.push(Vec::new());
        self.lines.len() - 1
    }

    fn edge_line(&mut self, a: P2, b: P2, d: f64) -> usize {
        let t = sub(b, a);
        let l = norm(t);
        self.line([-t[1] / l, t[0] / l], a, 0.0, d, true)
    }

    fn vert(&mut self, p: P2, t: f64, v: P2, lin: usize, lout: usize) -> usize {
        let dt = 1.0 - t;
        let x1 = p[0] + v[0] * dt;
        let y1 = p[1] + v[1] * dt;
        let bb = [p[0].min(x1), p[1].min(y1), p[0].max(x1), p[1].max(y1)];
        let is_reflex = cross(self.lines[lin].tangent(), self.lines[lout].tangent()) < -PARALLEL;
        self.verts.push(WVert {
            p0: p,
            t0: t,
            v,
            bb,
            lin,
            lout,
            prev: NIL,
            next: NIL,
            alive: true,
            is_reflex,
        });
        let i = self.verts.len() - 1;
        self.by_line[lout].push(i);
        if is_reflex {
            self.reflex_verts.push(i);
        }
        i
    }

    fn link(&mut self, a: usize, b: usize) {
        if a != NIL {
            self.verts[a].next = b;
        }
        if b != NIL {
            self.verts[b].prev = a;
        }
        if a != NIL && b != NIL {
            let l = self.verts[a].lout;
            if self.lines[l].real {
                let ba = self.verts[a].bb;
                let bb_b = self.verts[b].bb;
                let pad = 4.0 * self.tol;
                let seg_bb = [
                    ba[0].min(bb_b[0]) - pad,
                    ba[1].min(bb_b[1]) - pad,
                    ba[2].max(bb_b[2]) + pad,
                    ba[3].max(bb_b[3]) + pad,
                ];
                let old = self.line_bb[l];
                let new_bb = [
                    old[0].min(seg_bb[0]),
                    old[1].min(seg_bb[1]),
                    old[2].max(seg_bb[2]),
                    old[3].max(seg_bb[3]),
                ];
                if new_bb != old {
                    self.line_bb[l] = new_bb;
                    // If this existing line's swept bbox expanded during the run, schedule
                    // any alive reflex vertex whose swept bbox now overlaps it.
                    if self.scheduled && old[0] <= old[2] {
                        let min_t = self.cur_t - 1e-12;
                        let mut write = 0usize;
                        let len = self.reflex_verts.len();
                        for read in 0..len {
                            let v = self.reflex_verts[read];
                            let vx = self.verts[v];
                            if !vx.alive {
                                continue;
                            }
                            self.reflex_verts[write] = v;
                            write += 1;
                            if !bbox_overlaps(&vx.bb, &old) && bbox_overlaps(&vx.bb, &new_bb) {
                                self.split_candidate_min_t(v, l, vx.t0, min_t);
                            }
                        }
                        self.reflex_verts.truncate(write);
                    }
                }
            }
        }
    }

    #[inline]
    fn reflex(&self, i: usize) -> bool {
        self.verts[i].is_reflex
    }

    /// Chain of vertices at `p` (time `t`) whose velocities are the points `q`
    /// reached at `t + 1`, joined by new lines, from line `la` to line `lb`.
    fn fan(&mut self, p: P2, t: f64, q: &[P2], la: usize, lb: usize) -> (usize, usize) {
        let mut q: Vec<P2> = q.to_vec();
        q.dedup_by(|b, a| dist(*a, *b) <= 1e-15 * (1.0 + norm(*a)));
        let mut lin = la;
        let mut first = NIL;
        let mut last = NIL;
        for k in 0..q.len() {
            let lout = if k + 1 == q.len() {
                lb
            } else {
                let dir = sub(q[k + 1], q[k]);
                let l = norm(dir);
                let m = [-dir[1] / l, dir[0] / l];
                self.line(m, p, t, dot(m, q[k]), true)
            };
            let i = self.vert(p, t, q[k], lin, lout);
            if first == NIL {
                first = i;
            } else {
                self.link(last, i);
            }
            last = i;
            lin = lout;
        }
        (first, last)
    }

    /// Corner born at an event between `la` and `lb`; None for anti-parallel lines.
    fn corner(&mut self, p: P2, t: f64, la: usize, lb: usize) -> Option<(usize, usize)> {
        let (a, b) = (self.lines[la], self.lines[lb]);
        if let Some(v) = solve(&a, &b) {
            let i = self.vert(p, t, v, la, lb);
            return Some((i, i));
        }
        if dot(a.m, b.m) < 0.0 {
            return None;
        }
        if (a.d - b.d).abs() <= 1e-12 * (1.0 + a.d.abs().max(b.d.abs())) {
            let i = self.vert(p, t, scale(a.m, a.d), la, lb);
            return Some((i, i));
        }
        // Parallel lines at different speeds: a zero-speed step edge joins them.
        let before = self.lines.len();
        let r = self.fan(p, t, &[scale(a.m, a.d), scale(b.m, b.d)], la, lb);
        for l in before..self.lines.len() {
            self.splits_against(l, t);
        }
        Some(r)
    }

    /// Corner of the input at `t = 0`. Convex corners mitre (the lines of a convex
    /// corner always meet ahead of both feet; a far mitre on a short edge is resolved
    /// by its edge event). Reflex corners keep the mitre while it is at most twice the
    /// larger distance, or a single round piece is the mitre; otherwise they get the
    /// join fan.
    fn start_corner(
        &mut self,
        p: P2,
        la: usize,
        lb: usize,
        join: Option<(Join, f64)>,
    ) -> (usize, usize) {
        let (a, b) = (self.lines[la], self.lines[lb]);
        let (ta, tb) = (a.tangent(), b.tangent());
        let qa = scale(a.m, a.d);
        let qb = scale(b.m, b.d);
        let turn = cross(ta, tb);
        let v = match solve(&a, &b) {
            Some(v) => v,
            None if dot(a.m, b.m) > 0.0 && (a.d - b.d).abs() <= 1e-12 * (1.0 + a.d.max(b.d)) => qa,
            // Collinear edges at different distances step at the corner normal.
            None => return self.fan(p, 0.0, &[qa, qb], la, lb),
        };
        if turn < -PARALLEL
            && let Some((join, step)) = join
            && (a.d > 0.0 || b.d > 0.0)
        {
            let max_d = 2.0 * a.d.max(b.d);
            let short = norm_sq(v) <= max_d * max_d;
            let pieces = cross(a.m, b.m).atan2(dot(a.m, b.m)).abs() / step;
            let keep = match join {
                Join::Mitre => short,
                Join::Round => pieces <= 1.0 && short,
                Join::Square => false,
            };
            if !keep {
                let q = self.fan_points(la, lb, join, step);
                return self.fan(p, 0.0, &q, la, lb);
            }
        }
        let i = self.vert(p, 0.0, v, la, lb);
        (i, i)
    }

    fn edge_event(&mut self, u: usize, t: f64) {
        if u == NIL {
            return;
        }
        let w = self.verts[u].next;
        if w == NIL {
            return;
        }
        let tau = self.lines[self.verts[u].lout].tangent();
        let len = dot(tau, sub(self.at(w, t), self.at(u, t)));
        let rate = dot(tau, sub(self.verts[w].v, self.verts[u].v));
        if rate < 0.0 {
            let te = t + len.max(0.0) / -rate;
            if te <= 1.0 {
                self.heap.push(WEvent {
                    t: te,
                    split: false,
                    a: u,
                    b: w,
                });
            }
        }
    }

    fn split_candidate(&mut self, v: usize, l: usize, t: f64) {
        self.split_candidate_min_t(v, l, t, f64::NEG_INFINITY);
    }

    #[inline]
    fn split_candidate_min_t(&mut self, v: usize, l: usize, t: f64, min_t: f64) {
        let line = self.lines[l];
        let vx = self.verts[v];
        if !line.real || l == vx.lin || l == vx.lout {
            return;
        }
        let gap = line.gap(self.at(v, t), t);
        let rate = dot(line.m, vx.v) - line.d;
        if gap > self.tol && rate < 0.0 {
            let ts = t + gap / -rate;
            if ts >= min_t && ts <= 1.0 {
                self.heap.push(WEvent {
                    t: ts,
                    split: true,
                    a: v,
                    b: l,
                });
            }
        }
    }

    fn split_events(&mut self, v: usize, t: f64) {
        if !self.reflex(v) {
            return;
        }
        let v_bb = self.verts[v].bb;
        for l in 0..self.lines.len() {
            if bbox_overlaps(&v_bb, &self.line_bb[l]) {
                self.split_candidate(v, l, t);
            }
        }
    }

    fn splits_against(&mut self, l: usize, t: f64) {
        let l_bb = self.line_bb[l];
        if l_bb[0] > l_bb[2] {
            return;
        }
        let mut write = 0usize;
        let len = self.reflex_verts.len();
        for read in 0..len {
            let v = self.reflex_verts[read];
            let vx = self.verts[v];
            if !vx.alive {
                continue;
            }
            self.reflex_verts[write] = v;
            write += 1;
            if bbox_overlaps(&vx.bb, &l_bb) {
                self.split_candidate(v, l, t);
            }
        }
        self.reflex_verts.truncate(write);
    }

    /// Schedules the events of a new chain from `i` to `j` and its two outer edges.
    fn schedule(&mut self, i: usize, j: usize, t: f64) {
        self.edge_event(self.verts[i].prev, t);
        let mut k = i;
        loop {
            self.edge_event(k, t);
            self.split_events(k, t);
            if k == j {
                break;
            }
            k = self.verts[k].next;
        }
    }

    fn kill(&mut self, i: usize) {
        if i != NIL {
            self.verts[i].alive = false;
        }
    }

    fn alive(&self, i: usize) -> bool {
        i != NIL && self.verts[i].alive
    }

    /// Links `p` to `n` through a corner between `la` and `lb` at `x`; folds
    /// zero-width spikes (anti-parallel lines) back until a proper corner exists.
    fn connect(
        &mut self,
        mut p: usize,
        mut n: usize,
        mut la: usize,
        mut lb: usize,
        mut x: P2,
        t: f64,
    ) -> usize {
        loop {
            if la == lb || (p != NIL && p == n) {
                self.kill(p);
                self.kill(n);
                return NIL;
            }
            if let Some((i, j)) = self.corner(x, t, la, lb) {
                self.link(p, i);
                self.link(j, n);
                self.schedule(i, j, t);
                return i;
            }
            if p == NIL || n == NIL {
                // A fold reaching the end of an open string: the end vertex absorbs it.
                let keep = if p == NIL { n } else { p };
                return keep;
            }
            let (xp, xn) = (self.at(p, t), self.at(n, t));
            let (dp, dn) = (dist(xp, x), dist(xn, x));
            if dp > dn + self.tol {
                self.kill(n);
                lb = self.verts[n].lout;
                x = xn;
                n = self.verts[n].next;
            } else if dn > dp + self.tol {
                self.kill(p);
                la = self.verts[p].lin;
                x = xp;
                p = self.verts[p].prev;
            } else {
                self.kill(p);
                self.kill(n);
                la = self.verts[p].lin;
                lb = self.verts[n].lout;
                x = xp;
                p = self.verts[p].prev;
                n = self.verts[n].next;
            }
            if (p != NIL && !self.alive(p)) || (n != NIL && !self.alive(n)) {
                self.kill(p);
                self.kill(n);
                return NIL;
            }
        }
    }

    /// Vanish event: drops the ring through `i` when it has fewer than three vertices
    /// or no area at time `t`; open strings drop the closed loops a split cuts off.
    fn check_ring(&mut self, i: usize, t: f64) -> Result<(), String> {
        if !self.alive(i) {
            return Ok(());
        }
        self.ring_buf.clear();
        self.ring_buf.push(i);
        let mut k = self.verts[i].next;
        while k != i {
            if k == NIL {
                return Ok(());
            }
            if self.ring_buf.len() > self.verts.len() {
                return Err("wavefront ring links are corrupted".into());
            }
            self.ring_buf.push(k);
            k = self.verts[k].next;
        }
        self.pts_buf.clear();
        let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for idx in 0..self.ring_buf.len() {
            let p = self.at(self.ring_buf[idx], t);
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
            self.pts_buf.push(p);
        }
        let ext = if self.pts_buf.is_empty() {
            0.0
        } else {
            (max_x - min_x).max(max_y - min_y)
        };
        if self.open
            || self.ring_buf.len() < 3
            || signed_area(&self.pts_buf).abs() <= self.tol * (self.tol + ext)
        {
            for idx in 0..self.ring_buf.len() {
                let v = self.ring_buf[idx];
                self.kill(v);
            }
        }
        Ok(())
    }

    fn collapse(&mut self, u: usize, w: usize, t: f64) -> Result<bool, String> {
        if !self.alive(u) || !self.alive(w) || self.verts[u].next != w {
            return Ok(false);
        }
        let x = scale(add(self.at(u, t), self.at(w, t)), 0.5);
        let (p, n) = (self.verts[u].prev, self.verts[w].next);
        let (la, lb) = (self.verts[u].lin, self.verts[w].lout);
        self.kill(u);
        self.kill(w);
        if p == w {
            return Ok(true);
        }
        let i = self.connect(p, n, la, lb, x, t);
        self.check_ring(i, t)?;
        Ok(true)
    }

    fn split(&mut self, v: usize, l: usize, t: f64) -> Result<bool, String> {
        if !self.alive(v) {
            return Ok(false);
        }
        let x = self.at(v, t);
        let tau = self.lines[l].tangent();
        let mut hit = NIL;
        for idx in 0..self.by_line[l].len() {
            let s = self.by_line[l][idx];
            let w = self.verts[s].next;
            if !self.verts[s].alive || w == NIL || s == v || w == v {
                continue;
            }
            let (xs, xw) = (self.at(s, t), self.at(w, t));
            let len = dot(tau, sub(xw, xs));
            let a = dot(tau, sub(x, xs));
            if len >= -self.tol && a >= -self.tol && a <= len + self.tol {
                hit = s;
                break;
            }
        }
        if hit == NIL {
            return Ok(false);
        }
        let (s, w) = (hit, self.verts[hit].next);
        let (a, b) = (self.verts[v].prev, self.verts[v].next);
        let (lin, lout) = (self.verts[v].lin, self.verts[v].lout);
        self.kill(v);
        let i = self.connect(a, w, lin, l, x, t);
        let j = self.connect(s, b, l, lout, x, t);
        self.check_ring(i, t)?;
        self.check_ring(j, t)?;
        Ok(true)
    }

    fn run(&mut self) -> Result<(), String> {
        let mut budget = 64 * self.verts.len() + 4096;
        while let Some(ev) = self.heap.pop() {
            if ev.t > 1.0 {
                break;
            }
            self.cur_t = ev.t;
            let done = if ev.split {
                self.split(ev.a, ev.b, ev.t)?
            } else {
                self.collapse(ev.a, ev.b, ev.t)?
            };
            if done {
                budget -= 1;
                if budget == 0 {
                    return Err("the wavefront offset did not terminate".into());
                }
            }
        }
        Ok(())
    }

    fn schedule_all(&mut self) {
        self.scheduled = true;
        for u in 0..self.verts.len() {
            self.edge_event(u, 0.0);
            self.split_events(u, 0.0);
        }
    }

    /// Closed rings (or the open strings) of the wavefront at `t = 1`.
    fn result(&self) -> Result<Vec<Ring>, String> {
        let mut seen = vec![false; self.verts.len()];
        let mut out = Vec::new();
        for i in 0..self.verts.len() {
            if seen[i] || !self.verts[i].alive || (self.open && self.verts[i].prev != NIL) {
                continue;
            }
            let mut ring = Vec::new();
            let mut k = i;
            loop {
                if seen[k] || ring.len() > self.verts.len() {
                    return Err("wavefront ring links are corrupted".into());
                }
                seen[k] = true;
                ring.push(self.at(k, 1.0));
                k = self.verts[k].next;
                if k == i || k == NIL {
                    break;
                }
            }
            if self.open || ring.len() >= 3 {
                out.push(ring);
            }
        }
        Ok(out)
    }
}

/// Drops repeated vertices and zero-width spikes; `d[i]` belongs to edge `i`.
fn clean_chain(pts: &[P2], d: &[f64], tol: f64, closed: bool) -> (Vec<P2>, Vec<f64>) {
    let tol2 = tol * tol;
    let par2 = PARALLEL * PARALLEL;
    let mut p: Vec<P2> = Vec::with_capacity(pts.len());
    let mut e: Vec<f64> = Vec::with_capacity(pts.len());
    for (i, &q) in pts.iter().enumerate() {
        match p.last() {
            Some(&last) if dist_sq(last, q) <= tol2 => {
                *e.last_mut().unwrap() = d[i];
            }
            _ => {
                p.push(q);
                e.push(d[i]);
            }
        }
    }
    if closed && p.len() > 1 && dist_sq(p[0], *p.last().unwrap()) <= tol2 {
        p.pop();
        e.pop();
    }
    loop {
        let n = p.len();
        if n < 3 {
            break;
        }
        let range = if closed { 0..n } else { 1..n - 1 };
        let spike = range.into_iter().find(|&i| {
            let a = sub(p[i], p[(i + n - 1) % n]);
            let b = sub(p[(i + 1) % n], p[i]);
            let c = cross(a, b);
            c * c <= par2 * norm_sq(a) * norm_sq(b) && dot(a, b) < 0.0
        });
        let Some(i) = spike else { break };
        let ip = (i + n - 1) % n;
        e[ip] = e[ip].max(e[i]);
        p.remove(i);
        e.remove(i);
        let n = p.len();
        let ip = if i == 0 { n - 1 } else { i - 1 };
        let inext = i % n;
        if n > 1 && dist_sq(p[ip], p[inext]) <= tol2 && (closed || inext != 0) {
            e[ip] = e[ip].max(e[inext]);
            p.remove(inext);
            e.remove(inext);
        }
    }
    (p, e)
}

fn centre_and_extent(region: &[Ring]) -> Option<(P2, f64)> {
    bbox(region).map(|b| {
        (
            [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])],
            (b[2] - b[0]).max(b[3] - b[1]),
        )
    })
}

/// Edge strips (each edge swept along its outward or inward normal by its own
/// distance) and round corner pieces of at most `step` radians, inside the mitre
/// wedge, at the vertices where the swept side is convex.
fn sweep_pieces(region: &[Ring], dists: &[Vec<f64>], outward: bool, step: f64) -> Vec<Ring> {
    let mut pieces = Vec::new();
    for (ring, d) in region.iter().zip(dists) {
        let n = ring.len();
        if n < 3 {
            continue;
        }
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            let t = sub(ring[(i + 1) % n], ring[i]);
            let l = norm(t);
            let nr = if l > 0.0 {
                [t[1] / l, -t[0] / l]
            } else {
                [0.0, 0.0]
            };
            normals.push(if outward { nr } else { [-nr[0], -nr[1]] });
        }
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            let u = normals[i];
            if d[i] > 0.0 && u != [0.0, 0.0] {
                pieces.push(ccw(vec![
                    a,
                    b,
                    add(b, scale(u, d[i])),
                    add(a, scale(u, d[i])),
                ]));
            }
        }
        for j in 0..n {
            let ia = (j + n - 1) % n;
            let (ua, ub) = (normals[ia], normals[j]);
            let (da, db) = (d[ia], d[j]);
            if ua == [0.0, 0.0] || ub == [0.0, 0.0] || (da <= 0.0 && db <= 0.0) {
                continue;
            }
            let turn = cross(sub(ring[j], ring[ia]), sub(ring[(j + 1) % n], ring[j]));
            // Outward sweeps need joins where the ring turns left, inward ones where
            // it turns right.
            if (outward && turn <= 0.0) || (!outward && turn >= 0.0) {
                continue;
            }
            let p = ring[j];
            let phi = cross(ua, ub).atan2(dot(ua, ub));
            let m = ((phi.abs() / step).ceil() as usize).max(1);
            let mut piece = vec![p, add(p, scale(ua, da))];
            piece.extend(
                arc_fan(ua, ub, da, db, m, true)
                    .into_iter()
                    .map(|q| add(p, q)),
            );
            piece.push(add(p, scale(ub, db)));
            pieces.push(ccw(piece));
        }
    }
    pieces
}

/// Time-parametrized wavefront offset of a region (outer rings counter-clockwise,
/// holes clockwise) outward (`outward = true`) or inward by per-edge distances
/// `dists[r][i] >= 0` for edge `i` (vertex `i` to `i + 1`) of ring `r`.
///
/// Every edge line moves along its normal to its offset at `t = 1`; edge-collapse,
/// split, and vanish events are processed in ascending `t`. An outward offset runs
/// the inward wavefront of the complement (reversed rings). Corners where the swept
/// side is reflex get the join fan: round pieces of at most `arc_step` radians, a square
/// bevel, or the mitre, truncated to the square bevel touching the radius-`d` arc when
/// the mitre is longer than twice the larger distance. The result is normalized by
/// the integer boolean kernel.
pub fn offset_region(
    region: &[Ring],
    dists: &[Vec<f64>],
    outward: bool,
    join: Join,
    arc_step: f64,
) -> Result<Region, String> {
    let Some((ctr, ext)) = centre_and_extent(region) else {
        return Ok(Vec::new());
    };
    if dists.iter().flatten().all(|&d| d <= 0.0) {
        return Ok(normalize(region));
    }
    let dmax = dists.iter().flatten().fold(0.0f64, |a, &b| a.max(b));
    let mut w = Wave::new(ext + dmax, false);
    for (ring, d) in region.iter().zip(dists) {
        let n = ring.len();
        if n < 3 || d.len() != n {
            continue;
        }
        let mut pts: Vec<P2> = ring.iter().map(|p| sub(*p, ctr)).collect();
        let mut ds = d.clone();
        if outward {
            pts.reverse();
            reverse_ring_edges(&mut ds);
        }
        let (pts, ds) = clean_chain(&pts, &ds, w.tol, true);
        let n = pts.len();
        if n < 3 {
            continue;
        }
        let lines: Vec<usize> = (0..n)
            .map(|i| w.edge_line(pts[i], pts[(i + 1) % n], ds[i].max(0.0)))
            .collect();
        let chains: Vec<(usize, usize)> = (0..n)
            .map(|i| {
                w.start_corner(
                    pts[i],
                    lines[(i + n - 1) % n],
                    lines[i],
                    Some((join, arc_step)),
                )
            })
            .collect();
        for i in 0..n {
            w.link(chains[i].1, chains[(i + 1) % n].0);
        }
    }
    w.schedule_all();
    w.run()?;
    let rings: Vec<Ring> = w
        .result()?
        .into_iter()
        .map(|mut r| {
            if outward {
                r.reverse();
            }
            r.into_iter().map(|p| add(p, ctr)).collect()
        })
        .collect();
    if dists.iter().flatten().all(|&x| x == dmax) {
        return Ok(normalize(&rings));
    }
    // A weighted wavefront lets a slower edge overtake part of a faster edge's band
    // (its corner moves along the mitre of unequal distances). Every point within
    // its own distance of an edge must stay swept, so per-edge distances also take
    // each edge's strip and a round corner (the disk of an edge end).
    let pieces = sweep_pieces(region, dists, outward, arc_step.clamp(1e-3, 0.5));
    Ok(if outward {
        boolean(&rings, &pieces, BoolOp::Union, FillRule::Positive)
    } else {
        boolean(&rings, &pieces, BoolOp::Difference, FillRule::Positive)
    })
}

/// Uniform-distance offset; negative `d` offsets inward.
pub fn offset_uniform(
    region: &[Ring],
    d: f64,
    join: Join,
    arc_step: f64,
) -> Result<Region, String> {
    if d == 0.0 {
        return Ok(normalize(region));
    }
    let dists: Vec<Vec<f64>> = region.iter().map(|r| vec![d.abs(); r.len()]).collect();
    offset_region(region, &dists, d > 0.0, join, arc_step)
}

/// Wavefront offset of an open string by `d` to its left (`d > 0`) or right (`d < 0`),
/// with mitred corners and butt ends. Segments that collapse on the inside of a bend
/// are removed by edge events, and loops cut off by split events are dropped, so the
/// result runs from the start to the end without self-crossings.
pub fn offset_open(path: &[P2], d: f64) -> Result<Vec<P2>, String> {
    let zeros = vec![0.0; path.len()];
    let Some((ctr, ext)) = centre_and_extent(&[path.to_vec()]) else {
        return Ok(Vec::new());
    };
    let tol = 1e-10 * (1.0 + ext + d.abs());
    let (clean, _) = clean_chain(path, &zeros, tol, false);
    if clean.len() < 2 || d == 0.0 {
        return Ok(clean);
    }
    if d < 0.0 {
        let rev: Vec<P2> = clean.iter().rev().copied().collect();
        let mut out = offset_open(&rev, -d)?;
        out.reverse();
        return Ok(out);
    }
    let pts: Vec<P2> = clean.iter().map(|p| sub(*p, ctr)).collect();
    let n = pts.len();
    let mut w = Wave::new(ext + d, true);
    let lines: Vec<usize> = (0..n - 1)
        .map(|i| w.edge_line(pts[i], pts[i + 1], d))
        .collect();
    let t0 = w.lines[lines[0]].tangent();
    let t1 = w.lines[lines[n - 2]].tangent();
    let start = w.line(t0, pts[0], 0.0, 0.0, false);
    let end = w.line(scale(t1, -1.0), pts[n - 1], 0.0, 0.0, false);
    let mut prev = NIL;
    for i in 0..n {
        let la = if i == 0 { start } else { lines[i - 1] };
        let lb = if i + 1 == n { end } else { lines[i] };
        let (a, b) = w.start_corner(pts[i], la, lb, None);
        w.link(prev, a);
        prev = b;
    }
    w.schedule_all();
    w.run()?;
    let mut out = w.result()?;
    Ok(out
        .drain(..)
        .next()
        .unwrap_or_default()
        .into_iter()
        .map(|p| add(p, ctr))
        .collect())
}

// ---------------------------------------------------------------------------
// Cleanup
// ---------------------------------------------------------------------------

/// Merges consecutive vertices closer than `eps` (closed rings wrap around).
pub fn merge_close(pts: &[P2], eps: f64, closed: bool) -> Vec<P2> {
    let eps2 = if eps > 0.0 { eps * eps } else { -1.0 };
    let mut out: Vec<P2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if out.last().is_none_or(|&q| dist_sq(p, q) >= eps2) {
            out.push(p);
        }
    }
    if closed && eps > 0.0 {
        while out.len() > 1 && dist_sq(out[0], *out.last().unwrap()) < eps2 {
            out.pop();
        }
    }
    out
}

/// Replaces every segment shorter than `min_len` by its midpoint (open strings keep
/// their end vertices).
pub fn merge_short(pts: &[P2], min_len: f64, closed: bool) -> Vec<P2> {
    let mut v = pts.to_vec();
    if !(min_len > 0.0) {
        return v;
    }
    let min_len2 = min_len * min_len;
    loop {
        let n = v.len();
        let lim = if closed { 3 } else { 2 };
        if n <= lim {
            return v;
        }
        let segs = if closed { n } else { n - 1 };
        let Some(i) = (0..segs).find(|&i| dist_sq(v[i], v[(i + 1) % n]) < min_len2) else {
            return v;
        };
        let j = (i + 1) % n;
        if !closed && i == 0 {
            v.remove(1);
        } else if !closed && j == n - 1 {
            v.remove(n - 2);
        } else {
            v[i] = scale(add(v[i], v[j]), 0.5);
            v.remove(j);
        }
    }
}

/// Removes vertices whose interior angle is below `min_angle` radians.
pub fn remove_spikes(pts: &[P2], min_angle: f64, closed: bool) -> Vec<P2> {
    let mut v = pts.to_vec();
    loop {
        let n = v.len();
        if n < 3 || (closed && n <= 3) {
            return v;
        }
        let range = if closed { 0..n } else { 1..n - 1 };
        let hit = range.into_iter().find(|&i| {
            let a = sub(v[(i + n - 1) % n], v[i]);
            let b = sub(v[(i + 1) % n], v[i]);
            cross(a, b).abs().atan2(dot(a, b)) < min_angle
        });
        match hit {
            Some(i) => {
                v.remove(i);
            }
            None => return v,
        }
    }
}

/// Douglas-Peucker simplification measuring distance to the finite chord segment.
pub fn simplify_dp(pts: &[P2], tol: f64, closed: bool) -> Vec<P2> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    if closed {
        // Split at the vertex farthest from vertex 0 and simplify both chains.
        let far = (1..n)
            .max_by(|&i, &j| dist_sq(pts[i], pts[0]).total_cmp(&dist_sq(pts[j], pts[0])))
            .unwrap();
        let mut a: Vec<P2> = simplify_dp(&pts[..=far], tol, false);
        let mut tail: Vec<P2> = pts[far..].to_vec();
        tail.push(pts[0]);
        let mut b = simplify_dp(&tail, tol, false);
        a.pop();
        b.pop();
        a.extend(b);
        return a;
    }
    let tol2 = if tol >= 0.0 { tol * tol } else { -1.0 };
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((s, e)) = stack.pop() {
        let mut best = (0.0, 0usize);
        for i in s + 1..e {
            let (q, _) = closest_on_segment(pts[i], pts[s], pts[e]);
            let dd2 = dist_sq(pts[i], q);
            if dd2 > best.0 {
                best = (dd2, i);
            }
        }
        if best.0 > tol2 {
            keep[best.1] = true;
            stack.push((s, best.1));
            stack.push((best.1, e));
        }
    }
    pts.iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(p, _)| *p)
        .collect()
}

/// Parameters `(t, u)` where the lines through `a -> b` and `c -> d` meet, or
/// `None` when the segments are parallel.
pub(crate) fn line_hit(a: P2, b: P2, c: P2, d: P2) -> Option<(f64, f64)> {
    let (ab, cd, ca) = (sub(b, a), sub(d, c), sub(c, a));
    let den = cross(ab, cd);
    if den * den <= 1e-24 * norm_sq(ab) * norm_sq(cd) {
        return None;
    }
    Some((cross(ca, cd) / den, cross(ca, ab) / den))
}

/// Pieces of the open path `path` inside (`keep_inside`) or outside `region`
/// under the `NonZero` rule, in path order. The boundary counts as inside, so a
/// stretch along a ring edge is kept as inside. Each piece starts and ends on a
/// boundary crossing or a path end and keeps the path vertices between.
pub fn clip_open(path: &[P2], region: &[Ring], keep_inside: bool) -> Vec<Vec<P2>> {
    let mut p: Vec<P2> = Vec::with_capacity(path.len());
    for &q in path {
        if p.last() != Some(&q) {
            p.push(q);
        }
    }
    let Some(b) = bbox_of_pts(p.iter().copied().chain(region.iter().flatten().copied())) else {
        return Vec::new();
    };
    if p.len() < 2 {
        return Vec::new();
    }
    // Extent-relative length tolerance for collinear stretches and boundary hits.
    let eps = 1e-12 * (b[2] - b[0]).max(b[3] - b[1]);
    // Breakpoints along the path: the vertices plus every boundary crossing.
    let mut bp: Vec<(P2, bool)> = vec![(p[0], true)];
    for w in p.windows(2) {
        let (a, e) = (w[0], w[1]);
        let ab = sub(e, a);
        let l = norm(ab);
        let mut ts: Vec<f64> = Vec::new();
        for ring in region {
            let n = ring.len();
            for k in 0..n {
                let (c, d) = (ring[k], ring[(k + 1) % n]);
                match line_hit(a, e, c, d) {
                    Some((t, u)) => {
                        if t > 0.0 && t < 1.0 && (-1e-12..=1.0 + 1e-12).contains(&u) {
                            ts.push(t);
                        }
                    }
                    // A collinear ring edge splits the segment at its end points.
                    None if (cross(ab, sub(c, a)) / l).abs() <= eps => {
                        for q in [c, d] {
                            let t = dot(sub(q, a), ab) / (l * l);
                            if t > 0.0 && t < 1.0 {
                                ts.push(t);
                            }
                        }
                    }
                    None => {}
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        let mut last = 0.0;
        for t in ts {
            if (t - last) * l > eps && (1.0 - t) * l > eps {
                bp.push((add(a, scale(ab, t)), false));
                last = t;
            }
        }
        bp.push((e, true));
    }
    let kept: Vec<bool> = bp
        .windows(2)
        .map(|w| {
            let m = scale(add(w[0].0, w[1].0), 0.5);
            let inside = winding(m, region) != 0 || boundary_distance(m, region) <= eps;
            inside == keep_inside
        })
        .collect();
    let mut pieces = Vec::new();
    let mut cur: Vec<P2> = Vec::new();
    for (k, &keep) in kept.iter().enumerate() {
        if !keep {
            continue;
        }
        if cur.is_empty() {
            cur.push(bp[k].0);
        }
        let (q, vertex) = bp[k + 1];
        let ends = !kept.get(k + 1).copied().unwrap_or(false);
        if vertex || ends {
            cur.push(q);
        }
        if ends {
            pieces.push(std::mem::take(&mut cur));
        }
    }
    pieces
}

/// Cuts the loops of an open string at its self-crossings. Walking from the start,
/// the path jumps at the first point where it meets a later segment and goes on
/// along that segment, so the start, the end, and the start-to-end order survive
/// and each crossing becomes a vertex. Collinear overlaps are not crossings (spike
/// removal handles a string that folds back on itself).
pub fn remove_open_crossings(pts: &[P2]) -> Vec<P2> {
    let mut p = pts.to_vec();
    let mut i = 0;
    // Segment i is p[i] -> p[i + 1]; a later segment j >= i + 2 needs j + 1 < n.
    while i + 4 <= p.len() {
        let n = p.len();
        let mut best: Option<(f64, usize)> = None;
        for j in i + 2..n - 1 {
            let Some((t, u)) = line_hit(p[i], p[i + 1], p[j], p[j + 1]) else {
                continue;
            };
            // u < 1: a hit on the end vertex of segment j is the start of j + 1, and
            // the string's own end lying on segment i is not a crossing.
            if (-1e-12..=1.0 + 1e-12).contains(&t)
                && (-1e-12..1.0 - 1e-12).contains(&u)
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, j));
            }
        }
        if let Some((t, j)) = best {
            let x = add(p[i], scale(sub(p[i + 1], p[i]), t.clamp(0.0, 1.0)));
            let mut next: Vec<P2> = p[..=i].to_vec();
            if x != p[i] && x != p[j + 1] {
                next.push(x);
            }
            next.extend_from_slice(&p[j + 1..]);
            p = next;
        }
        i += 1;
    }
    p
}

/// First proper crossing of two non-adjacent segments of a string (closed rings
/// include the closing segment), if any.
pub fn self_crossing(pts: &[P2], closed: bool) -> Option<P2> {
    let n = pts.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    for i in 0..segs {
        for j in i + 2..segs {
            if closed && i == 0 && j == n - 1 {
                continue;
            }
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            let (c, d) = (pts[j], pts[(j + 1) % n]);
            if let Some((t, u)) = line_hit(a, b, c, d)
                && t > 1e-12
                && t < 1.0 - 1e-12
                && u > 1e-12
                && u < 1.0 - 1e-12
            {
                return Some(add(a, scale(sub(b, a), t)));
            }
        }
    }
    None
}

/// Centred uniform cubic B-spline of the control polygon `pts` with `steps`
/// samples per span. Span `w` runs between the knots at vertices `w` and
/// `w + 1` over the window `w - 1 .. w + 2`, so the curve is not shifted along
/// the string. An open string reflects a phantom control point past each end
/// (`2 p0 - p1`), which puts the curve's ends on the end vertices; a closed ring
/// wraps. Each span samples `t` in `[0, 1)` and only the last open span adds
/// `t = 1`, so neighbouring spans share no sample.
pub fn smooth_bspline(pts: &[P2], steps: usize, closed: bool) -> Vec<P2> {
    let n = pts.len();
    if steps == 0 || n < if closed { 3 } else { 2 } {
        return pts.to_vec();
    }
    let ctrl = |k: isize| -> P2 {
        if closed {
            pts[k.rem_euclid(n as isize) as usize]
        } else if k < 0 {
            sub(scale(pts[0], 2.0), pts[1])
        } else if k as usize >= n {
            sub(scale(pts[n - 1], 2.0), pts[n - 2])
        } else {
            pts[k as usize]
        }
    };
    let spans = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(spans * steps + 1);
    for w in 0..spans as isize {
        let c = [ctrl(w - 1), ctrl(w), ctrl(w + 1), ctrl(w + 2)];
        let last = !closed && w as usize == spans - 1;
        for s in 0..steps + usize::from(last) {
            let t = s as f64 / steps as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let wts = [
                (1.0 - t).powi(3) / 6.0,
                (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
                t3 / 6.0,
            ];
            let mut q = [0.0; 2];
            for (cp, wt) in c.iter().zip(wts) {
                q = add(q, scale(*cp, wt));
            }
            out.push(q);
        }
    }
    if !closed {
        // The reflected phantoms make the end samples the end vertices; pin them
        // exactly against rounding.
        out[0] = pts[0];
        *out.last_mut().unwrap() = pts[n - 1];
    }
    out
}

/// Chaikin corner cutting: each round replaces every segment by its points at 1/4
/// and 3/4. An open string keeps its end vertices; a closed ring wraps.
pub fn smooth_chaikin(pts: &[P2], rounds: usize, closed: bool) -> Vec<P2> {
    let mut v = pts.to_vec();
    if v.len() < if closed { 3 } else { 2 } {
        return v;
    }
    for _ in 0..rounds {
        let n = v.len();
        let segs = if closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(2 * n + 2);
        if !closed {
            out.push(v[0]);
        }
        for i in 0..segs {
            let (a, b) = (v[i], v[(i + 1) % n]);
            let ab = sub(b, a);
            out.push(add(a, scale(ab, 0.25)));
            out.push(add(a, scale(ab, 0.75)));
        }
        if !closed {
            out.push(v[n - 1]);
        }
        v = out;
    }
    v
}

/// Bench index of elevation `z` above origin `z0` for bench height `h`, inclusive
/// at the lower bench boundary at every elevation magnitude.
pub fn snap_bench(z: f64, z0: f64, h: f64) -> i64 {
    (((z - z0) + 1e-9 * h) / h).floor() as i64
}

fn winding_with_bbs(p: P2, rings: &[Ring], bbs: &[Option<[f64; 4]>]) -> i32 {
    let mut w = 0;
    for (ring, bb) in rings.iter().zip(bbs) {
        let Some(bb) = bb else { continue };
        if !bbox_contains(bb, p) {
            continue;
        }
        let n = ring.len();
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            if a[1] <= p[1] {
                if b[1] > p[1] && cross(sub(b, a), sub(p, a)) > 0.0 {
                    w += 1;
                }
            } else if b[1] <= p[1] && cross(sub(b, a), sub(p, a)) < 0.0 {
                w -= 1;
            }
        }
    }
    w
}

/// Area of `region` inside `[x0, x1] x [y0, y1]`, reusing caller scratch buffers
/// and skipping rings disjoint from or wholly inside the query box.
pub(crate) fn box_overlap_area_with_bufs(
    region: &[Ring],
    ring_bbs: &[Option<[f64; 4]>],
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    buf_a: &mut Vec<P2>,
    buf_b: &mut Vec<P2>,
) -> f64 {
    let mut total = 0.0;
    for (ring, bb) in region.iter().zip(ring_bbs) {
        let Some(rb) = bb else { continue };
        if rb[2] <= x0 || rb[0] >= x1 || rb[3] <= y0 || rb[1] >= y1 {
            continue;
        }
        if rb[0] >= x0 && rb[2] <= x1 && rb[1] >= y0 && rb[3] <= y1 {
            total += signed_area(ring);
            continue;
        }
        buf_a.clear();
        buf_a.extend_from_slice(ring);
        if rb[0] < x0 {
            clip_linear_into(buf_a, buf_b, |p| p[0] - x0);
            std::mem::swap(buf_a, buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[2] > x1 {
            clip_linear_into(buf_a, buf_b, |p| x1 - p[0]);
            std::mem::swap(buf_a, buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[1] < y0 {
            clip_linear_into(buf_a, buf_b, |p| p[1] - y0);
            std::mem::swap(buf_a, buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[3] > y1 {
            clip_linear_into(buf_a, buf_b, |p| y1 - p[1]);
            std::mem::swap(buf_a, buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        total += signed_area(buf_a);
    }
    total
}

/// Area of `region` inside the box `[x0, x1] x [y0, y1]` (Sutherland-Hodgman per
/// ring; signed ring areas sum, so holes subtract).
pub fn box_overlap_area(region: &[Ring], x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    if region.is_empty() || x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let mut buf_a: Vec<P2> = Vec::new();
    let mut buf_b: Vec<P2> = Vec::new();
    let mut total = 0.0;
    for ring in region {
        let Some(rb) = bbox_of_pts(ring.iter().copied()) else {
            continue;
        };
        if rb[2] <= x0 || rb[0] >= x1 || rb[3] <= y0 || rb[1] >= y1 {
            continue;
        }
        if rb[0] >= x0 && rb[2] <= x1 && rb[1] >= y0 && rb[3] <= y1 {
            total += signed_area(ring);
            continue;
        }
        buf_a.clear();
        buf_a.extend_from_slice(ring);
        if rb[0] < x0 {
            clip_linear_into(&buf_a, &mut buf_b, |p| p[0] - x0);
            std::mem::swap(&mut buf_a, &mut buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[2] > x1 {
            clip_linear_into(&buf_a, &mut buf_b, |p| x1 - p[0]);
            std::mem::swap(&mut buf_a, &mut buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[1] < y0 {
            clip_linear_into(&buf_a, &mut buf_b, |p| p[1] - y0);
            std::mem::swap(&mut buf_a, &mut buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        if rb[3] > y1 {
            clip_linear_into(&buf_a, &mut buf_b, |p| y1 - p[1]);
            std::mem::swap(&mut buf_a, &mut buf_b);
            if buf_a.len() < 3 {
                continue;
            }
        }
        total += signed_area(&buf_a);
    }
    total
}

/// Grid-classified accelerator for repeated `box_overlap_area` queries against a
/// fixed region: interior cells return full box area in O(1), exterior cells return
/// 0 in O(1), and only boxes touching boundary cells run zero-alloc clipping.
pub(crate) struct SectionIndex<'a> {
    region: &'a [Ring],
    ring_bbs: Vec<Option<[f64; 4]>>,
    bb: [f64; 4],
    inv_cx: f64,
    inv_cy: f64,
    nx: usize,
    ny: usize,
    /// 0 = exterior (winding 0), 1 = interior (winding 1), 2 = boundary or other winding.
    state: Vec<u8>,
}

impl<'a> SectionIndex<'a> {
    pub(crate) fn new(region: &'a [Ring]) -> Option<Self> {
        let bb = bbox(region)?;
        let w = bb[2] - bb[0];
        let h = bb[3] - bb[1];
        if !(w > 0.0 && h > 0.0) {
            return None;
        }
        let ring_bbs: Vec<Option<[f64; 4]>> = region
            .iter()
            .map(|r| bbox_of_pts(r.iter().copied()))
            .collect();
        let max_dim = w.max(h);
        let cell = (max_dim / 128.0).max(1e-9);
        let nx = ((w / cell).ceil() as usize).clamp(1, 128);
        let ny = ((h / cell).ceil() as usize).clamp(1, 128);
        let cx = w / nx as f64;
        let cy = h / ny as f64;
        let inv_cx = nx as f64 / w;
        let inv_cy = ny as f64 / h;
        let eps = 1e-9 * max_dim.max(1.0);
        let mut state = vec![0u8; nx * ny];

        for ring in region {
            let n = ring.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let (ex0, ex1) = (a[0].min(b[0]), a[0].max(b[0]));
                let (ey0, ey1) = (a[1].min(b[1]), a[1].max(b[1]));
                let ix0_all = (((ex0 - eps - bb[0]) * inv_cx).floor() as isize)
                    .clamp(0, nx as isize - 1) as usize;
                let ix1_all = (((ex1 + eps - bb[0]) * inv_cx).floor() as isize)
                    .clamp(0, nx as isize - 1) as usize;
                let iy0 = (((ey0 - eps - bb[1]) * inv_cy).floor() as isize)
                    .clamp(0, ny as isize - 1) as usize;
                let iy1 = (((ey1 + eps - bb[1]) * inv_cy).floor() as isize)
                    .clamp(0, ny as isize - 1) as usize;
                let dy = b[1] - a[1];
                if (ix1_all - ix0_all + 1) * (iy1 - iy0 + 1) <= 8 || dy.abs() <= 1e-12 * max_dim {
                    for iy in iy0..=iy1 {
                        let row = iy * nx;
                        for ix in ix0_all..=ix1_all {
                            state[row + ix] = 2;
                        }
                    }
                } else {
                    let dx = b[0] - a[0];
                    for iy in iy0..=iy1 {
                        let ry0 = bb[1] + iy as f64 * cy - eps;
                        let ry1 = bb[1] + (iy + 1) as f64 * cy + eps;
                        let t0 = ((ry0 - a[1]) / dy).clamp(0.0, 1.0);
                        let t1 = ((ry1 - a[1]) / dy).clamp(0.0, 1.0);
                        let xa = a[0] + t0 * dx;
                        let xb = a[0] + t1 * dx;
                        let sx0 = xa.min(xb) - eps;
                        let sx1 = xa.max(xb) + eps;
                        let cx0 = (((sx0 - bb[0]) * inv_cx).floor() as isize)
                            .clamp(ix0_all as isize, ix1_all as isize)
                            as usize;
                        let cx1 = (((sx1 - bb[0]) * inv_cx).floor() as isize)
                            .clamp(ix0_all as isize, ix1_all as isize)
                            as usize;
                        let row = iy * nx;
                        for ix in cx0..=cx1 {
                            state[row + ix] = 2;
                        }
                    }
                }
            }
        }

        for iy in 0..ny {
            let py = bb[1] + (iy as f64 + 0.5) * cy;
            let row = iy * nx;
            let mut ix = 0;
            while ix < nx {
                if state[row + ix] == 2 {
                    ix += 1;
                    continue;
                }
                let start = ix;
                while ix < nx && state[row + ix] != 2 {
                    ix += 1;
                }
                let px = bb[0] + (start as f64 + 0.5) * cx;
                let w_num = winding_with_bbs([px, py], region, &ring_bbs);
                let tag = match w_num {
                    0 => 0u8,
                    1 => 1u8,
                    _ => 2u8,
                };
                if tag != 0 {
                    for v in &mut state[row + start..row + ix] {
                        *v = tag;
                    }
                }
            }
        }

        Some(Self {
            region,
            ring_bbs,
            bb,
            inv_cx,
            inv_cy,
            nx,
            ny,
            state,
        })
    }

    pub(crate) fn overlap_area(
        &self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        buf_a: &mut Vec<P2>,
        buf_b: &mut Vec<P2>,
    ) -> f64 {
        if x1 <= self.bb[0] || x0 >= self.bb[2] || y1 <= self.bb[1] || y0 >= self.bb[3] {
            return 0.0;
        }
        let inside_bb =
            x0 >= self.bb[0] && x1 <= self.bb[2] && y0 >= self.bb[1] && y1 <= self.bb[3];
        let cx0 = (((x0 - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let cx1 = (((x1 - self.bb[0]) * self.inv_cx).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let cy0 = (((y0 - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let cy1 = (((y1 - self.bb[1]) * self.inv_cy).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;

        let mut all_zero = true;
        let mut all_one = inside_bb;
        'scan: for iy in cy0..=cy1 {
            let row = iy * self.nx;
            for ix in cx0..=cx1 {
                match self.state[row + ix] {
                    0 => {
                        all_one = false;
                        if !all_zero {
                            break 'scan;
                        }
                    }
                    1 => {
                        all_zero = false;
                        if !all_one {
                            break 'scan;
                        }
                    }
                    _ => {
                        all_zero = false;
                        all_one = false;
                        break 'scan;
                    }
                }
            }
        }
        if all_zero {
            return 0.0;
        }
        if all_one {
            return (x1 - x0) * (y1 - y0);
        }
        box_overlap_area_with_bufs(self.region, &self.ring_bbs, x0, y0, x1, y1, buf_a, buf_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Ring {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    #[test]
    fn union_of_overlapping_squares_has_the_inclusion_exclusion_area() {
        let a = vec![rect(0.0, 0.0, 2.0, 2.0)];
        let b = vec![rect(1.0, 1.0, 3.0, 3.0)];
        let u = boolean(&a, &b, BoolOp::Union, FillRule::NonZero);
        assert_eq!(u.len(), 1);
        assert!((region_area(&u) - 7.0).abs() < 1e-9);
        let i = boolean(&a, &b, BoolOp::Intersection, FillRule::NonZero);
        assert!((region_area(&i) - 1.0).abs() < 1e-9);
        let d = boolean(&a, &b, BoolOp::Difference, FillRule::NonZero);
        assert!((region_area(&d) - 3.0).abs() < 1e-9);
        let x = boolean(&a, &b, BoolOp::Xor, FillRule::NonZero);
        assert!((region_area(&x) - 6.0).abs() < 1e-9);
    }

    #[test]
    fn shared_edges_and_holes_survive_the_union() {
        let parts = vec![
            rect(0.0, 0.0, 1.0, 3.0),
            rect(1.0, 0.0, 2.0, 1.0),
            rect(1.0, 2.0, 2.0, 3.0),
            rect(2.0, 0.0, 3.0, 3.0),
        ];
        let u = union_all(&parts);
        assert_eq!(u.len(), 2);
        assert!((region_area(&u) - 8.0).abs() < 1e-9);
        assert!(signed_area(&u[1]) < 0.0);
        assert!(!contains(&u, [1.5, 1.5]));
        assert!(contains(&u, [0.5, 1.5]));
    }

    #[test]
    fn inward_offset_of_a_rectangle_is_the_shrunken_rectangle() {
        let r = vec![rect(0.0, 0.0, 10.0, 4.0)];
        let o = offset_uniform(&r, -1.0, Join::Mitre, 0.1).unwrap();
        assert!((region_area(&o) - 8.0 * 2.0).abs() < 1e-9);
        assert!(
            offset_uniform(&r, -2.0, Join::Mitre, 0.1)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn open_offset_mitres_the_inside_corner() {
        let p = offset_open(&[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]], 1.0).unwrap();
        assert_eq!(p.len(), 3);
        for (a, b) in p.iter().zip([[0.0, 1.0], [1.0, 1.0], [1.0, 2.0]]) {
            assert!(dist(*a, b) < 1e-12);
        }
    }

    #[test]
    fn inward_offset_by_the_corner_radius_keeps_the_pinched_hole() {
        // Every corner strip of the rounded rectangle meets at the inner corner, where
        // snap rounding leaves one-unit staircases that must not erase the ring.
        let rounded = offset_uniform(
            &[rect(165.0, 165.0, 235.0, 215.0)],
            15.0,
            Join::Round,
            5f64.to_radians(),
        )
        .unwrap();
        let inner = offset_uniform(&rounded, -15.0, Join::Round, 5f64.to_radians()).unwrap();
        assert_eq!(inner.len(), 1);
        assert!((region_area(&inner) - 3500.0).abs() < 1e-3);
    }

    /// Intersection of the inward-shifted half-planes of the directed edges `(a, b, d)`,
    /// clipped from a large box: the closed-form offset of a convex piece.
    fn half_planes(edges: &[(P2, P2, f64)]) -> Ring {
        let mut poly: Vec<P2> = rect(-1e3, -1e3, 1e3, 1e3);
        for &(a, b, d) in edges {
            let t = sub(b, a);
            let l = norm(t);
            let m = [-t[1] / l, t[0] / l];
            let c = dot(m, a) + d;
            poly = clip_linear(&poly, |p| dot(m, p) - c);
        }
        poly
    }

    fn xor_area(a: &[Ring], b: &[Ring]) -> f64 {
        region_area(&boolean(a, b, BoolOp::Xor, FillRule::NonZero))
    }

    #[test]
    fn inward_wavefront_splits_a_notched_rectangle_into_its_closed_form_pieces() {
        // The reflex notch tip moves down until it hits the bottom edge (a split
        // event); each piece then shrinks as a convex polygon, whose offset is the
        // intersection of its shifted edge half-planes. Per-edge distances vary.
        let ring = vec![
            [0.0, 0.0],
            [30.0, 0.0],
            [30.0, 10.0],
            [18.0, 10.0],
            [15.0, 5.0],
            [12.0, 10.0],
            [0.0, 10.0],
        ];
        for d in [[2.5; 7], [2.5, 2.0, 2.2, 2.6, 2.4, 2.3, 2.1]] {
            let e = |i: usize| (ring[i], ring[(i + 1) % 7], d[i]);
            let out = offset_region(
                std::slice::from_ref(&ring),
                &[d.to_vec()],
                false,
                Join::Mitre,
                0.1,
            )
            .unwrap();
            let right = half_planes(&[e(0), e(1), e(2), e(3)]);
            let left = half_planes(&[e(0), e(4), e(5), e(6)]);
            assert_eq!(out.len(), 2, "the split leaves two rings");
            let oracle = vec![left, right];
            assert!(
                xor_area(&out, &oracle) < 1e-6,
                "xor area {}",
                xor_area(&out, &oracle)
            );
            assert!((region_area(&out) - region_area(&oracle)).abs() < 1e-6);
        }
    }

    #[test]
    fn outward_wavefront_merges_two_squares_into_their_union() {
        // In the complement frame the facing corners split the shrinking gap; the
        // mitre offset of two disjoint squares is the union of the grown squares.
        let a = rect(0.0, 0.0, 10.0, 10.0);
        let b = rect(14.0, 3.0, 24.0, 13.0);
        let out = offset_uniform(&[a, b], 3.0, Join::Mitre, 0.1).unwrap();
        assert_eq!(out.len(), 1);
        assert!((region_area(&out) - (2.0 * 256.0 - 2.0 * 13.0)).abs() < 1e-6);
        let oracle = union_all(&[rect(-3.0, -3.0, 13.0, 13.0), rect(11.0, 0.0, 27.0, 16.0)]);
        assert!(xor_area(&out, &oracle) < 1e-6);
        // A C shape with a 4 m mouth: the lips meet (split events), sealing the
        // cavity, which survives as the hole [7, 13] x [7, 13] inside [-3, 23]^2.
        let c = vec![
            [0.0, 0.0],
            [20.0, 0.0],
            [20.0, 8.0],
            [16.0, 8.0],
            [16.0, 4.0],
            [4.0, 4.0],
            [4.0, 16.0],
            [16.0, 16.0],
            [16.0, 12.0],
            [20.0, 12.0],
            [20.0, 20.0],
            [0.0, 20.0],
        ];
        let out = offset_uniform(&[c], 3.0, Join::Mitre, 0.1).unwrap();
        assert_eq!(out.len(), 2);
        let mut hole = rect(7.0, 7.0, 13.0, 13.0);
        hole.reverse();
        assert!(xor_area(&out, &[rect(-3.0, -3.0, 23.0, 23.0), hole]) < 1e-6);
    }

    #[test]
    fn convex_offsets_match_the_closed_form_areas() {
        let tri = vec![[0.0, 0.0], [40.0, 0.0], [10.0, 30.0]];
        let a0 = signed_area(&tri);
        let per = perimeter(&tri);
        let d = 2.0;
        let mut tan_sum = 0.0;
        for i in 0..3 {
            let u = sub(tri[(i + 1) % 3], tri[i]);
            let v = sub(tri[(i + 2) % 3], tri[(i + 1) % 3]);
            tan_sum += (0.5 * cross(u, v).atan2(dot(u, v))).tan();
        }
        // The 45 degree corner mitres past twice the distance and is bevelled.
        let mitre = offset_uniform(std::slice::from_ref(&tri), d, Join::Mitre, 0.1).unwrap();
        let round = offset_uniform(
            std::slice::from_ref(&tri),
            d,
            Join::Round,
            1f64.to_radians(),
        )
        .unwrap();
        let exact_round = a0 + per * d + std::f64::consts::PI * d * d;
        assert!(region_area(&mitre) < a0 + per * d + d * d * tan_sum + 1e-9);
        assert!(region_area(&mitre) > exact_round);
        assert!((region_area(&round) - exact_round).abs() / exact_round < 1e-4);
        // Inward: a convex polygon shrinks to the intersection of its half-planes.
        let inner = offset_uniform(std::slice::from_ref(&tri), -d, Join::Mitre, 0.1).unwrap();
        let oracle = half_planes(&[
            (tri[0], tri[1], d),
            (tri[1], tri[2], d),
            (tri[2], tri[0], d),
        ]);
        assert!(xor_area(&inner, &[oracle]) < 1e-6);
    }

    fn path_length(p: &[P2]) -> f64 {
        p.windows(2).map(|w| dist(w[0], w[1])).sum()
    }

    fn assert_points(got: &[P2], want: &[P2], tol: f64) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (a, b) in got.iter().zip(want) {
            assert!(dist(*a, *b) < tol, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn clip_open_cuts_a_segment_at_a_square_in_either_orientation() {
        let square = rect(1.0, -1.0, 3.0, 1.0);
        let path = [[0.0, 0.0], [4.0, 0.0]];
        let mut cw = square.clone();
        cw.reverse();
        for ring in [square, cw] {
            let inside = clip_open(&path, std::slice::from_ref(&ring), true);
            assert_eq!(inside.len(), 1);
            assert_points(&inside[0], &[[1.0, 0.0], [3.0, 0.0]], 1e-9);
            let outside = clip_open(&path, &[ring], false);
            assert_eq!(outside.len(), 2);
            assert_points(&outside[0], &[[0.0, 0.0], [1.0, 0.0]], 1e-9);
            assert_points(&outside[1], &[[3.0, 0.0], [4.0, 0.0]], 1e-9);
        }
    }

    #[test]
    fn clip_open_returns_every_piece_in_order_and_the_lengths_balance() {
        // A U-shaped ring; the path crosses both arms, runs along the floor edge,
        // and turns at vertices inside and outside.
        let u = vec![
            [0.0, 0.0],
            [6.0, 0.0],
            [6.0, 4.0],
            [4.0, 4.0],
            [4.0, 1.0],
            [2.0, 1.0],
            [2.0, 4.0],
            [0.0, 4.0],
        ];
        let path = [
            [-1.0, 2.0],
            [1.0, 2.0],
            [1.0, 3.0],
            [7.0, 3.0],
            [7.0, 0.0],
            [5.0, 0.0],
        ];
        let region = [u];
        let inside = clip_open(&path, &region, true);
        let outside = clip_open(&path, &region, false);
        assert_eq!(inside.len(), 3);
        assert_points(
            &inside[0],
            &[[0.0, 2.0], [1.0, 2.0], [1.0, 3.0], [2.0, 3.0]],
            1e-9,
        );
        assert_points(&inside[1], &[[4.0, 3.0], [6.0, 3.0]], 1e-9);
        assert_points(&inside[2], &[[6.0, 0.0], [5.0, 0.0]], 1e-9);
        assert_eq!(outside.len(), 3);
        assert_points(&outside[0], &[[-1.0, 2.0], [0.0, 2.0]], 1e-9);
        assert_points(&outside[1], &[[2.0, 3.0], [4.0, 3.0]], 1e-9);
        assert_points(
            &outside[2],
            &[[6.0, 3.0], [7.0, 3.0], [7.0, 0.0], [6.0, 0.0]],
            1e-9,
        );
        // Every metre of the path is in exactly one of the two clips.
        let kept: f64 = inside.iter().chain(&outside).map(|p| path_length(p)).sum();
        assert!((kept - path_length(&path)).abs() < 1e-9);
    }

    #[test]
    fn open_crossings_are_cut_keeping_start_to_end_through_the_crossing() {
        let kept = remove_open_crossings(&[[0.0, 0.0], [2.0, 1.0], [0.0, 1.0], [2.0, 0.0]]);
        assert_points(&kept, &[[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]], 1e-9);
        // Two loops; the first segment also crosses the far end of the second loop,
        // and the walk takes the earliest hit along it.
        let path = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 2.0],
            [8.0, 2.0],
            [8.0, -2.0],
            [12.0, -2.0],
            [12.0, 4.0],
            [4.0, 4.0],
            [4.0, -4.0],
            [20.0, -4.0],
        ];
        let kept = remove_open_crossings(&path);
        assert_points(
            &kept,
            &[[0.0, 0.0], [4.0, 0.0], [4.0, -4.0], [20.0, -4.0]],
            1e-9,
        );
        assert!(self_crossing(&path, false).is_some());
        assert!(self_crossing(&kept, false).is_none());
        // A string without crossings is returned unchanged.
        let clean = [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]];
        assert_eq!(remove_open_crossings(&clean), clean.to_vec());
        assert!(self_crossing(&clean, true).is_none());
        assert!(self_crossing(&[[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]], true).is_some());
    }

    #[test]
    fn smoothing_is_centred_keeps_open_ends_and_emits_no_duplicate_vertices() {
        let ctrl = [
            [0.0, 0.0],
            [10.0, 5.0],
            [20.0, 0.0],
            [30.0, 5.0],
            [40.0, 0.0],
            [50.0, 5.0],
        ];
        let min_step = |p: &[P2], closed: bool| {
            let n = p.len();
            let segs = if closed { n } else { n - 1 };
            (0..segs)
                .map(|i| dist(p[i], p[(i + 1) % n]))
                .fold(f64::INFINITY, f64::min)
        };
        for steps in [1, 4, 8] {
            let sp = smooth_bspline(&ctrl, steps, false);
            assert_eq!(sp.len(), (ctrl.len() - 1) * steps + 1);
            assert_eq!((sp[0], sp[sp.len() - 1]), (ctrl[0], ctrl[5]));
            assert!(min_step(&sp, false) > 1e-6);
            let ring = smooth_bspline(&ctrl[..5], steps, true);
            assert_eq!(ring.len(), 5 * steps);
            assert!(min_step(&ring, true) > 1e-6);
        }
        for rounds in [1, 3] {
            let ch = smooth_chaikin(&ctrl, rounds, false);
            assert_eq!((ch[0], ch[ch.len() - 1]), (ctrl[0], ctrl[5]));
            assert!(min_step(&ch, false) > 1e-6);
            assert!(min_step(&smooth_chaikin(&ctrl[..5], rounds, true), true) > 1e-6);
        }
        // Evenly spaced collinear points: a centred spline reproduces the line with
        // each knot on its own vertex, not shifted along the string.
        let line: Vec<P2> = (0..6).map(|i| [3.0 * i as f64, 1.0 * i as f64]).collect();
        let sp = smooth_bspline(&line, 4, false);
        for (k, q) in sp.iter().enumerate() {
            let s = k as f64 / 4.0;
            assert!(dist(*q, [3.0 * s, s]) < 1e-12, "{k}: {q:?}");
        }
    }

    #[test]
    fn open_offset_drops_the_segment_that_collapses_inside_a_bend() {
        // The 1 m middle segment of the bend collapses at d = (sqrt(5) - 1) / 2 (an
        // edge event); the outer two lines then meet at their own mitre.
        let d = 2.0;
        let p = offset_open(&[[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [0.0, 6.0]], d).unwrap();
        let n2 = [-1.0 / 5f64.sqrt(), -2.0 / 5f64.sqrt()];
        // On y = d and n2 . (x - (10, 1)) = d.
        let x = 10.0 + (d - n2[1] * (d - 1.0)) / n2[0];
        let want = [[0.0, d], [x, d], add([0.0, 6.0], scale(n2, d))];
        assert_eq!(p.len(), 3);
        for (a, b) in p.iter().zip(want) {
            assert!(dist(*a, b) < 1e-9, "{a:?} vs {b:?}");
        }
        // Right offset mirrors the left offset of the reversed string.
        let r = offset_open(&[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]], -1.0).unwrap();
        for (a, b) in r.iter().zip([[0.0, -1.0], [6.0, -1.0], [6.0, 5.0]]) {
            assert!(dist(*a, b) < 1e-12);
        }
    }

    #[test]
    fn section_index_matches_box_overlap_area_with_holes_and_subboxes() {
        let outer = vec![
            [0.0, 0.0],
            [100.0, 10.0],
            [120.0, 80.0],
            [60.0, 110.0],
            [-10.0, 70.0],
        ];
        let mut hole = rect(35.0, 35.0, 65.0, 65.0);
        hole.reverse();
        let region = vec![outer, hole];
        let idx = SectionIndex::new(&region).unwrap();
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        for gy in -2..14 {
            for gx in -2..14 {
                let x0 = gx as f64 * 10.0;
                let y0 = gy as f64 * 10.0;
                for &sz in &[1.5, 10.0, 27.3] {
                    let got = idx.overlap_area(x0, y0, x0 + sz, y0 + sz, &mut buf_a, &mut buf_b);
                    let want = box_overlap_area(&region, x0, y0, x0 + sz, y0 + sz);
                    assert!(
                        (got - want).abs() <= 1e-9 * (sz * sz).max(1.0),
                        "box ({x0},{y0},+{sz}): {got} vs {want}"
                    );
                }
            }
        }
    }
}
