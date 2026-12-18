//! Stope solids in the `(u, v, w)` lattice and in world space: disjoint core and skin
//! boxes, exact distances between envelopes, exact block fractions, and closed meshes.
//!
//! A candidate on level `i_v` holds, on each section `i_u` of its window, the core box
//! `[i_u du, (i_u + 1) du] x [v_floor, v_roof] x [f, h]`, footwall and hangingwall skins
//! beside it across `w`, and roof and floor skins above and below it over `[f, h]`, the
//! same parts the M2 section evaluator integrates. Within one section frame the map to
//! world space is affine, so each box is a parallelepiped in world space.

use mineplanning_core::{BlockGrid, MineplanningError, SubBlocks};

use crate::dilution::transverse_skin_widths;
use crate::framework::{FrameworkKind, StopeFramework};
use crate::rules::StopeRules;
use crate::section_dp::StopeCandidate;

/// One part of a stope solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Core,
    Footwall,
    Hangingwall,
    Roof,
    Floor,
}

/// An axis-aligned box in the lattice frame of section `(i_u, i_v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatticeBox {
    pub i_u: u32,
    pub i_v: u32,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl LatticeBox {
    fn is_empty(&self) -> bool {
        (0..3).any(|k| !(self.hi[k] > self.lo[k]))
    }
}

/// `origin + sum_k t_k edges[k]` for `t` in the unit cube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parallelepiped {
    pub origin: [f64; 3],
    pub edges: [[f64; 3]; 3],
}

impl Parallelepiped {
    pub fn volume(&self) -> f64 {
        det3(self.edges).abs()
    }

    pub fn corners(&self) -> [[f64; 3]; 8] {
        let mut out = [[0.0; 3]; 8];
        for (c, p) in out.iter_mut().enumerate() {
            for k in 0..3 {
                p[k] = self.origin[k]
                    + (0..3)
                        .map(|e| {
                            if c >> e & 1 == 1 {
                                self.edges[e][k]
                            } else {
                                0.0
                            }
                        })
                        .sum::<f64>();
            }
        }
        out
    }

    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in self.corners() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    /// Centroid in world space.
    pub fn centroid(&self) -> [f64; 3] {
        let mut c = self.origin;
        for e in &self.edges {
            for k in 0..3 {
                c[k] += 0.5 * e[k];
            }
        }
        c
    }
}

pub(crate) fn det3(m: [[f64; 3]; 3]) -> f64 {
    let [a, b, c] = m;
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The frame a lattice box lives in: one frame for a planar framework, one per section
/// and level for a model-derived framework.
pub fn frame_of(framework: &StopeFramework, b: &LatticeBox) -> (u32, u32) {
    match framework.kind {
        FrameworkKind::Planar { .. } => (0, 0),
        FrameworkKind::ModelDerived { .. } => (b.i_u, b.i_v),
    }
}

/// Columns of the affine map from lattice metres to world metres on section `(i_u, i_v)`.
pub fn lattice_jacobian(
    framework: &StopeFramework,
    i_u: u32,
    i_v: u32,
) -> Result<([f64; 3], [[f64; 3]; 3]), MineplanningError> {
    let at = |u: f64, v: f64, w: f64| {
        framework.world_point(i_u, i_v, u, v, w).ok_or_else(|| {
            MineplanningError::InvalidInput(format!(
                "section ({i_u}, {i_v}) has a vertical normal; its lattice has no world map"
            ))
        })
    };
    let o = at(0.0, 0.0, 0.0)?;
    let ju = sub(at(1.0, 0.0, 0.0)?, o);
    let jv = sub(at(0.0, 1.0, 0.0)?, o);
    let jw = sub(at(0.0, 0.0, 1.0)?, o);
    Ok((o, [ju, jv, jw]))
}

/// World parallelepiped of a lattice box.
pub fn to_world(
    framework: &StopeFramework,
    b: &LatticeBox,
) -> Result<Parallelepiped, MineplanningError> {
    let (o, j) = lattice_jacobian(framework, b.i_u, b.i_v)?;
    let mut origin = o;
    for k in 0..3 {
        for a in 0..3 {
            origin[k] += j[a][k] * b.lo[a];
        }
    }
    let mut edges = [[0.0; 3]; 3];
    for a in 0..3 {
        let len = b.hi[a] - b.lo[a];
        for k in 0..3 {
            edges[a][k] = j[a][k] * len;
        }
    }
    Ok(Parallelepiped { origin, edges })
}

fn level_range(framework: &StopeFramework, i_v: u32) -> (f64, f64) {
    let vf = f64::from(i_v) * framework.level_interval_m;
    (vf, vf + framework.level_interval_m)
}

fn check_candidate(
    framework: &StopeFramework,
    c: &StopeCandidate,
) -> Result<u32, MineplanningError> {
    if c.walls.is_empty() || c.walls.len() as u32 != c.u_end_idx.saturating_sub(c.u_start_idx) {
        return Err(MineplanningError::InvalidInput(format!(
            "candidate {} has {} wall pairs for sections {}..{}; it has no solid",
            c.id,
            c.walls.len(),
            c.u_start_idx,
            c.u_end_idx
        )));
    }
    if c.level < 0 || c.level as u32 >= framework.v_count || c.u_end_idx > framework.u_count {
        return Err(MineplanningError::InvalidInput(format!(
            "candidate {} lies outside the framework lattice",
            c.id
        )));
    }
    Ok(c.level as u32)
}

/// Disjoint core and skin boxes of a candidate (empty skins left out).
pub fn stope_parts(
    framework: &StopeFramework,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<Vec<(Part, LatticeBox)>, MineplanningError> {
    let i_v = check_candidate(framework, c)?;
    let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
    let (_, _, d_roof, d_floor) = rules.skins_m;
    let (vf, vr) = level_range(framework, i_v);
    let du = framework.section_spacing_m;
    let mut out = Vec::with_capacity(c.walls.len() * 5);
    for (s, &(f, h)) in c.walls.iter().enumerate() {
        let i_u = c.u_start_idx + s as u32;
        let (u0, u1) = (f64::from(i_u) * du, f64::from(i_u + 1) * du);
        let mk = |v: (f64, f64), w: (f64, f64)| LatticeBox {
            i_u,
            i_v,
            lo: [u0, v.0, w.0],
            hi: [u1, v.1, w.1],
        };
        for (part, b) in [
            (Part::Core, mk((vf, vr), (f, h))),
            (Part::Footwall, mk((vf, vr), (f - dw_fw, f))),
            (Part::Hangingwall, mk((vf, vr), (h, h + dw_hw))),
            (Part::Roof, mk((vr, vr + d_roof), (f, h))),
            (Part::Floor, mk((vf - d_floor, vf), (f, h))),
        ] {
            if !b.is_empty() {
                out.push((part, b));
            }
        }
    }
    Ok(out)
}

/// Two boxes per section whose union is the diluted solid: the core widened by the
/// footwall and hangingwall skins, and the core heightened by the floor and roof skins.
pub fn stope_envelope(
    framework: &StopeFramework,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<Vec<LatticeBox>, MineplanningError> {
    let i_v = check_candidate(framework, c)?;
    let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
    let (_, _, d_roof, d_floor) = rules.skins_m;
    let (vf, vr) = level_range(framework, i_v);
    let du = framework.section_spacing_m;
    let mut out = Vec::with_capacity(2 * c.walls.len());
    for (s, &(f, h)) in c.walls.iter().enumerate() {
        let i_u = c.u_start_idx + s as u32;
        let (u0, u1) = (f64::from(i_u) * du, f64::from(i_u + 1) * du);
        out.push(LatticeBox {
            i_u,
            i_v,
            lo: [u0, vf, f - dw_fw],
            hi: [u1, vr, h + dw_hw],
        });
        if d_roof > 0.0 || d_floor > 0.0 {
            out.push(LatticeBox {
                i_u,
                i_v,
                lo: [u0, vf - d_floor, f],
                hi: [u1, vr + d_roof, h],
            });
        }
    }
    Ok(out)
}

/// Minimum of `|c0 + sum_k cols[k] t_k|^2` over `lo <= t <= hi` (at most 6 terms, 3D).
///
/// The minimizer set is a polytope; at one of its vertices the free terms have linearly
/// independent columns and solve the least-squares problem of their face. Enumerating
/// every face with at most three free terms and keeping feasible solutions is exact.
pub fn min_norm_sq_over_box(c0: [f64; 3], cols: &[[f64; 3]], lo: &[f64], hi: &[f64]) -> f64 {
    let k = cols.len();
    let mut best = f64::INFINITY;
    let mut assign = vec![0u8; k];
    loop {
        let free: Vec<usize> = (0..k).filter(|&i| assign[i] == 2).collect();
        if free.len() <= 3 {
            let mut r = c0;
            for i in 0..k {
                if assign[i] < 2 {
                    let t = if assign[i] == 0 { lo[i] } else { hi[i] };
                    for a in 0..3 {
                        r[a] += cols[i][a] * t;
                    }
                }
            }
            let f = free.len();
            let mut ok = true;
            let mut tf = [0.0; 3];
            if f > 0 {
                let mut g = [[0.0; 3]; 3];
                let mut rhs = [0.0; 3];
                for p in 0..f {
                    for q in 0..f {
                        g[p][q] = dot(cols[free[p]], cols[free[q]]);
                    }
                    rhs[p] = -dot(cols[free[p]], r);
                }
                match solve_small(&g, &rhs, f) {
                    Some(sol) => {
                        for p in 0..f {
                            let i = free[p];
                            if sol[p] < lo[i] - 1e-12 || sol[p] > hi[i] + 1e-12 {
                                ok = false;
                            }
                            tf[p] = sol[p].clamp(lo[i], hi[i]);
                        }
                    }
                    None => ok = false,
                }
            }
            if ok {
                for p in 0..f {
                    for a in 0..3 {
                        r[a] += cols[free[p]][a] * tf[p];
                    }
                }
                best = best.min(dot(r, r));
            }
        }
        let mut i = 0;
        loop {
            if i == k {
                return best;
            }
            assign[i] += 1;
            if assign[i] < 3 {
                break;
            }
            assign[i] = 0;
            i += 1;
        }
    }
}

/// Gaussian elimination on the leading `f x f` block; None when nearly singular.
fn solve_small(g: &[[f64; 3]; 3], rhs: &[f64; 3], f: usize) -> Option<[f64; 3]> {
    let mut a = *g;
    let mut b = *rhs;
    let scale: f64 = (0..f).map(|i| a[i][i]).fold(0.0, f64::max).max(1e-300);
    for k in 0..f {
        let p = (k..f).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-10 * scale {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in (k + 1)..f {
            let l = a[i][k] / a[k][k];
            for c in k..f {
                a[i][c] -= l * a[k][c];
            }
            b[i] -= l * b[k];
        }
    }
    let mut x = [0.0; 3];
    for k in (0..f).rev() {
        let s: f64 = ((k + 1)..f).map(|c| a[k][c] * x[c]).sum();
        x[k] = (b[k] - s) / a[k][k];
    }
    Some(x)
}

/// Euclidean distance between two world parallelepipeds (0 when they intersect).
pub fn parallelepiped_distance(a: &Parallelepiped, b: &Parallelepiped) -> f64 {
    let c0 = sub(a.origin, b.origin);
    let cols = [
        a.edges[0],
        a.edges[1],
        a.edges[2],
        b.edges[0].map(|v| -v),
        b.edges[1].map(|v| -v),
        b.edges[2].map(|v| -v),
    ];
    min_norm_sq_over_box(c0, &cols, &[0.0; 6], &[1.0; 6])
        .max(0.0)
        .sqrt()
}

/// Depth by which two parallelepipeds interpenetrate: the smallest overlap of their
/// projections on the separating axes of two convex polyhedra (the face normals of each and
/// the cross products of their edges). Positive when the interiors meet, zero when they
/// touch, negative when they are apart.
pub fn parallelepiped_penetration(a: &Parallelepiped, b: &Parallelepiped) -> f64 {
    let (ca, cb) = (a.corners(), b.corners());
    let mut axes = Vec::with_capacity(15);
    for p in [a, b] {
        for k in 0..3 {
            axes.push((p.edges[k], p.edges[(k + 1) % 3]));
        }
    }
    for ea in a.edges {
        for eb in b.edges {
            axes.push((ea, eb));
        }
    }
    let mut depth = f64::INFINITY;
    for (e, f) in axes {
        let n = cross(e, f);
        let len = dot(n, n).sqrt();
        // Parallel edges span no axis.
        if !(len > 1e-12 * (dot(e, e) * dot(f, f)).sqrt()) {
            continue;
        }
        let span = |corners: &[[f64; 3]; 8]| {
            corners
                .iter()
                .map(|p| dot(*p, n) / len)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                    (lo.min(t), hi.max(t))
                })
        };
        let ((a0, a1), (b0, b1)) = (span(&ca), span(&cb));
        depth = depth.min(a1.min(b1) - a0.max(b0));
    }
    depth
}

/// World distance between two lattice boxes of one frame with Jacobian `jac`: the
/// smallest world length of a lattice vector in the Minkowski difference `a - b`.
pub fn lattice_distance(jac: &[[f64; 3]; 3], a: &LatticeBox, b: &LatticeBox) -> f64 {
    let lo: Vec<f64> = (0..3).map(|k| a.lo[k] - b.hi[k]).collect();
    let hi: Vec<f64> = (0..3).map(|k| a.hi[k] - b.lo[k]).collect();
    min_norm_sq_over_box([0.0; 3], jac, &lo, &hi)
        .max(0.0)
        .sqrt()
}

/// True when the interiors of two boxes of one frame intersect by more than `eps`.
pub fn interiors_overlap(a: &LatticeBox, b: &LatticeBox, eps: f64) -> bool {
    (0..3).all(|k| a.hi[k].min(b.hi[k]) - a.lo[k].max(b.lo[k]) > eps)
}

pub fn aabb_distance(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3])) -> f64 {
    let mut s = 0.0;
    for k in 0..3 {
        let gap = (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]).max(0.0);
        s += gap * gap;
    }
    s.sqrt()
}

/// Grid-local coordinates (block axes, origin at the grid origin) of a world point.
fn to_local(grid: &BlockGrid, p: [f64; 3]) -> [f64; 3] {
    let d = sub(p, grid.origin);
    let (s, c) = grid.rotation[0].to_radians().sin_cos();
    [d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]]
}

/// A convex polyhedron as outward-wound faces.
type Poly = Vec<Vec<[f64; 3]>>;

fn box_poly(lo: [f64; 3], hi: [f64; 3]) -> Poly {
    let p = |x: usize, y: usize, z: usize| {
        [
            if x == 0 { lo[0] } else { hi[0] },
            if y == 0 { lo[1] } else { hi[1] },
            if z == 0 { lo[2] } else { hi[2] },
        ]
    };
    vec![
        vec![p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)],
        vec![p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
        vec![p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)],
        vec![p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)],
        vec![p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)],
        vec![p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
    ]
}

fn parallelepiped_poly(pp: &Parallelepiped) -> Poly {
    // Faces of the unit cube mapped through the edges; a left-handed map reverses winding.
    let c = pp.corners();
    let p = |x: usize, y: usize, z: usize| c[x | (y << 1) | (z << 2)];
    let mut faces = vec![
        vec![p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)],
        vec![p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
        vec![p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)],
        vec![p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)],
        vec![p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)],
        vec![p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
    ];
    if det3(pp.edges) < 0.0 {
        for f in &mut faces {
            f.reverse();
        }
    }
    faces
}

/// Keeps the part of `poly` with `x[axis] <= c` (`keep_below`) or `>= c`.
fn clip(poly: &Poly, axis: usize, c: f64, keep_below: bool) -> Poly {
    // Vertices within 1e-12 of the plane snap onto it, so faces lying in it drop out and
    // the cap rebuilds them once.
    let snap = 1e-12 * (c.abs() + 1.0);
    let side = |p: &[f64; 3]| {
        let s = if keep_below { c - p[axis] } else { p[axis] - c };
        if s.abs() <= snap { 0.0 } else { s }
    };
    let mut out: Poly = Vec::with_capacity(poly.len() + 1);
    let mut cap: Vec<[f64; 3]> = Vec::new();
    for face in poly {
        let n = face.len();
        if face.iter().all(|p| side(p) == 0.0) {
            cap.extend_from_slice(face);
            continue;
        }
        let mut kept = Vec::with_capacity(n + 2);
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            let (sa, sb) = (side(&a), side(&b));
            if sa >= 0.0 {
                kept.push(a);
                if sa == 0.0 {
                    cap.push(a);
                }
            }
            if (sa > 0.0 && sb < 0.0) || (sa < 0.0 && sb > 0.0) {
                let t = sa / (sa - sb);
                let mut q = [0.0; 3];
                for k in 0..3 {
                    q[k] = a[k] + t * (b[k] - a[k]);
                }
                q[axis] = c;
                kept.push(q);
                cap.push(q);
            }
        }
        if kept.len() >= 3 {
            out.push(kept);
        }
    }
    if cap.len() >= 3 {
        let mut centre = [0.0; 3];
        for p in &cap {
            for k in 0..3 {
                centre[k] += p[k] / cap.len() as f64;
            }
        }
        let (b1, b2) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut pts: Vec<(f64, [f64; 3])> = cap
            .iter()
            .map(|p| ((p[b2] - centre[b2]).atan2(p[b1] - centre[b1]), *p))
            .collect();
        pts.sort_by(|x, y| x.0.total_cmp(&y.0));
        let scale = pts
            .iter()
            .map(|(_, p)| (p[b1] - centre[b1]).abs() + (p[b2] - centre[b2]).abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        let mut ring: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
        for (_, p) in pts {
            if ring.last().is_none_or(|q: &[f64; 3]| {
                (q[b1] - p[b1]).abs() + (q[b2] - p[b2]).abs() > 1e-12 * scale
            }) {
                ring.push(p);
            }
        }
        while ring.len() > 1 {
            let (f, l) = (ring[0], ring[ring.len() - 1]);
            if (f[b1] - l[b1]).abs() + (f[b2] - l[b2]).abs() > 1e-12 * scale {
                break;
            }
            ring.pop();
        }
        if ring.len() >= 3 {
            // Counter-clockwise about +axis in the (b1, b2) plane; the kept side's outward
            // normal is +axis when keeping below.
            if !keep_below {
                ring.reverse();
            }
            out.push(ring);
        }
    }
    out
}

fn poly_volume(poly: &Poly) -> f64 {
    let Some(o) = poly.iter().flat_map(|f| f.first()).next().copied() else {
        return 0.0;
    };
    let mut v = 0.0;
    for f in poly {
        for i in 1..f.len().saturating_sub(1) {
            v += dot(sub(f[0], o), cross(sub(f[i], o), sub(f[i + 1], o)));
        }
    }
    v / 6.0
}

/// A world parallelepiped in grid-local coordinates, ready to clip against boxes.
struct LocalSolid {
    local: Parallelepiped,
    lo: [f64; 3],
    hi: [f64; 3],
    axis_aligned: bool,
    poly: Option<Poly>,
    inv: Option<[[f64; 3]; 3]>,
}

impl LocalSolid {
    fn new(grid: &BlockGrid, pp: &Parallelepiped) -> Self {
        let corners = pp.corners().map(|p| to_local(grid, p));
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &corners {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let local = Parallelepiped {
            origin: corners[0],
            edges: [
                sub(corners[1], corners[0]),
                sub(corners[2], corners[0]),
                sub(corners[4], corners[0]),
            ],
        };
        let len: Vec<f64> = local.edges.iter().map(|e| dot(*e, *e).sqrt()).collect();
        // Edges along the block axes: the intersection with each block is a box.
        let axis_aligned = local
            .edges
            .iter()
            .zip(&len)
            .all(|(e, &l)| e.iter().filter(|v| v.abs() > 1e-12 * l).count() <= 1);
        let poly = (!axis_aligned).then(|| parallelepiped_poly(&local));
        let inv = invert3(local.edges);
        Self {
            local,
            lo,
            hi,
            axis_aligned,
            poly,
            inv,
        }
    }

    /// Parent cells `[ix, iy, iz]` whose boxes the solid's bounding box reaches.
    fn cells(&self, grid: &BlockGrid) -> impl Iterator<Item = [i64; 3]> {
        let range = |k: usize| {
            let s = grid.size[k];
            let a = ((self.lo[k] / s).floor() as i64).max(0);
            let b = ((self.hi[k] / s).ceil() as i64).min(i64::from(grid.count[k]));
            a..b
        };
        let (rx, ry, rz) = (range(0), range(1), range(2));
        rz.flat_map(move |iz| {
            let rx = rx.clone();
            ry.clone()
                .flat_map(move |iy| rx.clone().map(move |ix| [ix, iy, iz]))
        })
    }

    /// Exact volume inside the local box `blo..bhi`, whose own volume is `full`.
    fn volume_in(&self, blo: [f64; 3], bhi: [f64; 3], full: f64) -> f64 {
        if self.axis_aligned {
            return (0..3)
                .map(|k| (bhi[k].min(self.hi[k]) - blo[k].max(self.lo[k])).max(0.0))
                .product::<f64>();
        }
        let inside = self.inv.is_some_and(|m| {
            box_poly(blo, bhi).iter().flatten().all(|p| {
                let d = sub(*p, self.local.origin);
                (0..3).all(|r| {
                    let t = dot(m[r], d);
                    (-1e-12..=1.0 + 1e-12).contains(&t)
                })
            })
        });
        if inside {
            full
        } else {
            let mut p = self.poly.clone().expect("general case");
            for k in 0..3 {
                p = clip(&p, k, bhi[k], true);
                p = clip(&p, k, blo[k], false);
            }
            poly_volume(&p).max(0.0)
        }
    }
}

/// Exact volume of a world parallelepiped inside each block, as `(node, volume)` with
/// nodes ascending. Volume outside the grid or on blocks a masked model omits is left out.
pub fn parallelepiped_block_volumes(grid: &BlockGrid, pp: &Parallelepiped) -> Vec<(usize, f64)> {
    let solid = LocalSolid::new(grid, pp);
    let mut out = Vec::new();
    for idx in solid.cells(grid) {
        let Some(node) = grid.node_at(idx[0] as i32, idx[1] as i32, idx[2] as i32) else {
            continue;
        };
        let blo: [f64; 3] = std::array::from_fn(|k| idx[k] as f64 * grid.size[k]);
        let bhi: [f64; 3] = std::array::from_fn(|k| (idx[k] + 1) as f64 * grid.size[k]);
        let vol = solid.volume_in(blo, bhi, grid.cell_volume());
        if vol > 0.0 {
            out.push((node as usize, vol));
        }
    }
    out.sort_by_key(|&(n, _)| n);
    out
}

/// Exact volume of a world parallelepiped inside each sub-block of `grid`'s parent cells,
/// as `(sub-block row, volume)` with rows ascending.
pub fn parallelepiped_subblock_volumes(
    grid: &BlockGrid,
    subs: &SubBlocks,
    pp: &Parallelepiped,
) -> Vec<(usize, f64)> {
    let solid = LocalSolid::new(grid, pp);
    let mut out = Vec::new();
    for idx in solid.cells(grid) {
        let parent = grid.parent_linear(idx[0] as u32, idx[1] as u32, idx[2] as u32);
        for i in subs.of_parent(parent) {
            let (a, b) = (subs.lo()[i], subs.hi()[i]);
            let blo: [f64; 3] = std::array::from_fn(|k| (idx[k] as f64 + a[k]) * grid.size[k]);
            let bhi: [f64; 3] = std::array::from_fn(|k| (idx[k] as f64 + b[k]) * grid.size[k]);
            let vol = solid.volume_in(blo, bhi, subs.volume(grid, i));
            if vol > 0.0 {
                out.push((i, vol));
            }
        }
    }
    out.sort_by_key(|&(n, _)| n);
    out
}

/// Rows of the inverse of the matrix whose columns are `edges`.
fn invert3(edges: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = det3(edges);
    if det.abs() < 1e-300 {
        return None;
    }
    let [a, b, c] = edges;
    let r0 = cross(b, c);
    let r1 = cross(c, a);
    let r2 = cross(a, b);
    Some([
        r0.map(|v| v / det),
        r1.map(|v| v / det),
        r2.map(|v| v / det),
    ])
}

/// Exact block volumes `(node, core_volume, diluted_volume)` of a candidate's solids,
/// nodes ascending, plus the exact world volumes of the core and diluted solids.
pub fn stope_block_volumes(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<(Vec<(usize, f64, f64)>, f64, f64), MineplanningError> {
    solid_volumes(framework, rules, c, |pp| {
        parallelepiped_block_volumes(grid, pp)
    })
}

/// As [`stope_block_volumes`], over the sub-blocks of `grid`'s parent cells: rows of
/// `subs` in place of nodes.
pub fn stope_subblock_volumes(
    framework: &StopeFramework,
    grid: &BlockGrid,
    subs: &SubBlocks,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<(Vec<(usize, f64, f64)>, f64, f64), MineplanningError> {
    solid_volumes(framework, rules, c, |pp| {
        parallelepiped_subblock_volumes(grid, subs, pp)
    })
}

fn solid_volumes(
    framework: &StopeFramework,
    rules: &StopeRules,
    c: &StopeCandidate,
    volumes: impl Fn(&Parallelepiped) -> Vec<(usize, f64)>,
) -> Result<(Vec<(usize, f64, f64)>, f64, f64), MineplanningError> {
    let mut acc: std::collections::BTreeMap<usize, (f64, f64)> = std::collections::BTreeMap::new();
    let mut core_vol = 0.0;
    let mut dil_vol = 0.0;
    for (part, b) in stope_parts(framework, rules, c)? {
        let pp = to_world(framework, &b)?;
        let v = pp.volume();
        dil_vol += v;
        if part == Part::Core {
            core_vol += v;
        }
        for (node, vol) in volumes(&pp) {
            let e = acc.entry(node).or_insert((0.0, 0.0));
            e.1 += vol;
            if part == Part::Core {
                e.0 += vol;
            }
        }
    }
    Ok((
        acc.into_iter().map(|(n, (c, d))| (n, c, d)).collect(),
        core_vol,
        dil_vol,
    ))
}

/// A triangulated surface: vertex coordinates and counter-clockwise (outward) triangles.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMesh {
    pub coords: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

impl TriMesh {
    /// Signed volume, positive for a closed outward-wound solid.
    pub fn signed_volume(&self) -> f64 {
        let Some(&o) = self.coords.first() else {
            return 0.0;
        };
        self.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| sub(self.coords[i as usize], o));
                dot(a, cross(b, c))
            })
            .sum::<f64>()
            / 6.0
    }
}

/// Closed boundary of a union of lattice boxes, mapped to world space.
///
/// Planar: one shell. The boxes' coordinates split each axis into a rectilinear grid;
/// faces between covered and uncovered cells form the surface, so neighbouring faces share
/// whole edges. Model-derived: the affine map changes at every section and level, so the
/// boxes of each section frame get their own closed shell in that frame, and the mesh is
/// the disjoint list of these shells. Its signed volume is the sum of the section
/// volumes, which the reserves integrate; neighbouring shells can overlap or leave a
/// sliver where the frame turns.
pub fn union_mesh(
    framework: &StopeFramework,
    boxes: &[LatticeBox],
) -> Result<TriMesh, MineplanningError> {
    let mut frames: std::collections::BTreeMap<(u32, u32), Vec<LatticeBox>> =
        std::collections::BTreeMap::new();
    for b in boxes {
        frames.entry(frame_of(framework, b)).or_default().push(*b);
    }
    let mut mesh = TriMesh::default();
    for group in frames.values() {
        let shell = frame_mesh(framework, group)?;
        let base = mesh.coords.len() as u32;
        mesh.coords.extend(shell.coords);
        mesh.triangles
            .extend(shell.triangles.into_iter().map(|t| t.map(|i| i + base)));
    }
    Ok(mesh)
}

/// Closed boundary of a union of lattice boxes that share one section frame.
fn frame_mesh(
    framework: &StopeFramework,
    boxes: &[LatticeBox],
) -> Result<TriMesh, MineplanningError> {
    let mut mesh = TriMesh::default();
    if boxes.is_empty() {
        return Ok(mesh);
    }
    let mut ticks: [Vec<f64>; 3] = Default::default();
    for b in boxes {
        for k in 0..3 {
            ticks[k].push(b.lo[k]);
            ticks[k].push(b.hi[k]);
        }
    }
    for t in &mut ticks {
        t.sort_by(f64::total_cmp);
        let span = (t[t.len() - 1] - t[0]).abs().max(1.0);
        t.dedup_by(|b, a| (*b - *a).abs() <= 1e-9 * span);
    }
    let dims = [ticks[0].len() - 1, ticks[1].len() - 1, ticks[2].len() - 1];
    let cell = |i: usize, j: usize, k: usize| (k * dims[1] + j) * dims[0] + i;
    let mut filled = vec![false; dims[0] * dims[1] * dims[2]];
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let c = [
                    0.5 * (ticks[0][i] + ticks[0][i + 1]),
                    0.5 * (ticks[1][j] + ticks[1][j + 1]),
                    0.5 * (ticks[2][k] + ticks[2][k + 1]),
                ];
                filled[cell(i, j, k)] = boxes
                    .iter()
                    .any(|b| (0..3).all(|a| c[a] > b.lo[a] && c[a] < b.hi[a]));
            }
        }
    }
    let (o, jac) = lattice_jacobian(framework, boxes[0].i_u, boxes[0].i_v)?;
    let mut ids = std::collections::HashMap::<[usize; 3], u32>::new();
    let mut vertex = |mesh: &mut TriMesh, g: [usize; 3]| -> u32 {
        *ids.entry(g).or_insert_with(|| {
            let l = [ticks[0][g[0]], ticks[1][g[1]], ticks[2][g[2]]];
            let mut p = o;
            for a in 0..3 {
                for kk in 0..3 {
                    p[kk] += jac[a][kk] * l[a];
                }
            }
            mesh.coords.push(p);
            (mesh.coords.len() - 1) as u32
        })
    };
    let is_filled = |g: [i64; 3]| -> bool {
        (0..3).all(|a| g[a] >= 0 && (g[a] as usize) < dims[a])
            && filled[cell(g[0] as usize, g[1] as usize, g[2] as usize)]
    };
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                if !filled[cell(i, j, k)] {
                    continue;
                }
                let g = [i, j, k];
                for a in 0..3 {
                    for dir in [-1i64, 1] {
                        let mut nb = [i as i64, j as i64, k as i64];
                        nb[a] += dir;
                        if is_filled(nb) {
                            continue;
                        }
                        let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
                        let corner = |s1: usize, s2: usize| {
                            let mut v = g;
                            if dir > 0 {
                                v[a] += 1;
                            }
                            v[b1] += s1;
                            v[b2] += s2;
                            v
                        };
                        let mut q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                        if dir < 0 {
                            q.reverse();
                        }
                        let q = q.map(|v| vertex(&mut mesh, v));
                        mesh.triangles.push([q[0], q[1], q[2]]);
                        mesh.triangles.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::GridSpec;

    fn grid(origin: [f64; 3], size: [f64; 3], count: [u32; 3], az: f64) -> BlockGrid {
        BlockGrid::regular(origin, size, count, [az, 0.0, 0.0], None, None).unwrap()
    }

    #[test]
    fn penetration_separates_overlapping_touching_and_apart_parallelepipeds() {
        let unit = |origin: [f64; 3]| Parallelepiped {
            origin,
            edges: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let a = unit([0.0; 3]);
        // Axis-aligned boxes: the depth is the smallest per-axis overlap.
        assert!((parallelepiped_penetration(&a, &unit([0.75, 0.5, 0.25])) - 0.25).abs() < 1e-12);
        assert!(parallelepiped_penetration(&a, &unit([1.0, 0.3, 0.2])).abs() < 1e-12);
        assert!((parallelepiped_penetration(&a, &unit([1.5, 0.0, 0.0])) + 0.5).abs() < 1e-12);
        // A box turned 45 degrees about z, its corner at x = 1 + gap: face normals of the
        // first box separate them by the gap.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        for gap in [-0.2, 0.0, 0.3] {
            let b = Parallelepiped {
                origin: [1.0 + gap, 0.5, 0.0],
                edges: [[h, h, 0.0], [h, -h, 0.0], [0.0, 0.0, 1.0]],
            };
            assert!(
                (parallelepiped_penetration(&a, &b) + gap).abs() < 1e-12,
                "{gap}"
            );
            assert_eq!(parallelepiped_distance(&a, &b) > 1e-12, gap > 0.0);
        }
        // Skew edges: two rods crossing at right angles, apart by 0.5 along z. Only the cross
        // product of their long edges separates them.
        let rod = |origin: [f64; 3], long: [f64; 3], wide: [f64; 3]| Parallelepiped {
            origin,
            edges: [long, wide, [0.0, 0.0, 0.1]],
        };
        let x_rod = rod([-2.0, -0.05, 0.0], [4.0, 0.0, 0.0], [0.0, 0.1, 0.0]);
        let y_rod = rod([-0.05, -2.0, 0.6], [0.0, 4.0, 0.0], [0.1, 0.0, 0.0]);
        assert!((parallelepiped_penetration(&x_rod, &y_rod) + 0.5).abs() < 1e-12);
    }

    #[test]
    fn block_volumes_partition_any_parallelepiped_inside_the_grid() {
        let g = grid([0.0, 0.0, 0.0], [1.0, 1.5, 2.0], [12, 10, 8], 0.0);
        let g_rot = grid([0.0, 0.0, 0.0], [1.0, 1.5, 2.0], [12, 10, 8], 23.0);
        let shapes = [
            Parallelepiped {
                origin: [2.2, 3.1, 4.3],
                edges: [[3.0, 0.4, 0.2], [-0.5, 4.0, 0.7], [0.3, -0.2, 5.0]],
            },
            Parallelepiped {
                origin: [1.5, 2.5, 2.5],
                edges: [[0.0, 5.3, 0.0], [4.1, 0.0, 0.0], [0.0, 0.0, 6.2]],
            },
        ];
        for pp in &shapes {
            for gg in [&g, &g_rot] {
                let vols = parallelepiped_block_volumes(gg, pp);
                let total: f64 = vols.iter().map(|v| v.1).sum();
                let exact = pp.volume();
                let local_inside = pp.corners().iter().all(|p| {
                    let l = to_local(gg, *p);
                    (0..3).all(|k| l[k] > 0.0 && l[k] < gg.size[k] * f64::from(gg.count[k]))
                });
                if local_inside {
                    assert!((total - exact).abs() < 1e-10 * exact, "{total} vs {exact}");
                }
                assert!(vols.iter().all(|v| v.1 <= gg.cell_volume() * (1.0 + 1e-12)));
            }
        }
    }

    #[test]
    fn clipped_volume_matches_the_closed_form_of_a_sheared_slab() {
        // A slab sheared in x by z: block [0,1]^3 cut by the slab 0 <= x - 0.5 z <= 0.75.
        let pp = Parallelepiped {
            origin: [-0.5, -1.0, -1.0],
            edges: [[0.75, 0.0, 0.0], [0.0, 3.0, 0.0], [1.5, 0.0, 3.0]],
        };
        let g = grid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1, 1, 1], 0.0);
        // Shifted by 0.5 in x the slab is 0.5 <= x - 0.5 z <= 1.25 and leaves
        // integral of (0.5 - 0.5 z) = 0.25 in the block.
        let shifted = Parallelepiped {
            origin: [0.0, -1.0, -1.0],
            ..pp
        };
        let v2 = parallelepiped_block_volumes(&g, &shifted);
        assert!((v2[0].1 - 0.25).abs() < 1e-14, "{}", v2[0].1);
        let vols = parallelepiped_block_volumes(&g, &pp);
        // Cross-section at height z: x in [0.5 z, 0.5 z + 0.75] clipped to [0, 1]:
        // length 0.75 for z <= 0.5, else 1 - 0.5 z. Integral over z in [0, 1]:
        // 0.75 * 0.5 + (1 - 0.5) - 0.25 * (1 - 0.25) = 0.6875.
        assert_eq!(vols.len(), 1);
        assert!((vols[0].1 - 0.6875).abs() < 1e-14, "{}", vols[0].1);
    }

    #[test]
    fn distances_match_closed_forms() {
        let a = Parallelepiped {
            origin: [0.0, 0.0, 0.0],
            edges: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let shift = |d: [f64; 3]| Parallelepiped { origin: d, ..a };
        assert!((parallelepiped_distance(&a, &shift([3.0, 0.0, 0.0])) - 2.0).abs() < 1e-12);
        let corner = parallelepiped_distance(&a, &shift([2.0, 3.0, 1.0 + 2.0]));
        assert!((corner - (1.0f64 + 4.0 + 4.0).sqrt()).abs() < 1e-12);
        assert!(parallelepiped_distance(&a, &shift([0.5, 0.5, 0.5])) < 1e-12);
        // Two parallel plates 0.25 apart in a frame dipping 60 degrees: the perpendicular gap
        // is the horizontal gap times sin(60).
        let jac = [
            [0.0, 1.0, 0.0],
            [
                -(60f64.to_radians().cos() / 60f64.to_radians().sin()),
                0.0,
                1.0,
            ],
            [1.0, 0.0, 0.0],
        ];
        let p = LatticeBox {
            i_u: 0,
            i_v: 0,
            lo: [0.0, 0.0, 0.0],
            hi: [50.0, 50.0, 2.0],
        };
        let q = LatticeBox {
            lo: [0.0, 0.0, 2.25],
            hi: [50.0, 50.0, 4.0],
            ..p
        };
        let d = lattice_distance(&jac, &p, &q);
        assert!((d - 0.25 * 60f64.to_radians().sin()).abs() < 1e-12, "{d}");
    }

    #[test]
    fn union_mesh_is_closed_with_the_union_volume() {
        let spec = GridSpec {
            origin: [0.0; 3],
            size: [1.0; 3],
            count: [4, 4, 4],
            rotation: [0.0; 3],
            index: None,
            crs: None,
            length_unit: None,
        };
        let fw = StopeFramework::planar(spec, [1.0, 2.0, 3.0], 30.0, 70.0, 2.0, 10.0, 1.0, 4, 2, 6)
            .unwrap();
        let boxes = [
            LatticeBox {
                i_u: 0,
                i_v: 1,
                lo: [0.0, 10.0, 1.0],
                hi: [2.0, 20.0, 4.0],
            },
            LatticeBox {
                i_u: 1,
                i_v: 1,
                lo: [2.0, 10.0, 2.0],
                hi: [4.0, 20.0, 5.0],
            },
            LatticeBox {
                i_u: 1,
                i_v: 1,
                lo: [2.0, 9.0, 3.0],
                hi: [4.0, 21.0, 4.0],
            },
        ];
        let mesh = union_mesh(&fw, &boxes).unwrap();
        // Union volume in lattice metres: 2*10*3 + 2*10*3 + 2*2*1; the map has unit determinant.
        let expect = 60.0 + 60.0 + 4.0;
        assert!(
            (mesh.signed_volume() - expect).abs() < 1e-9,
            "{}",
            mesh.signed_volume()
        );
        // Closed: every directed edge appears once and its reverse once.
        let mut edges = std::collections::HashMap::<(u32, u32), i32>::new();
        for t in &mesh.triangles {
            for e in 0..3 {
                *edges.entry((t[e], t[(e + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &cnt) in &edges {
            assert_eq!(cnt, 1);
            assert_eq!(edges.get(&(b, a)), Some(&1));
        }
    }

    #[test]
    fn model_derived_solids_are_closed_per_section_shells_with_the_section_volumes() {
        let fw = crate::conflict::tests::arc_framework();
        let r = crate::conflict::tests::rules((0.5, 1.0, 2.0, 1.5));
        let mut c = crate::conflict::tests::cand(0, 1, 1, 5, 3.0, 7.0, 1.0);
        c.walls = vec![(3.0, 7.0), (2.0, 6.5), (3.5, 8.0), (2.5, 5.0)];
        let boxes: Vec<LatticeBox> = stope_parts(&fw, &r, &c)
            .unwrap()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        let mesh = union_mesh(&fw, &boxes).unwrap();
        let exact: f64 = boxes
            .iter()
            .map(|b| to_world(&fw, b).unwrap().volume())
            .sum();
        assert!(
            (mesh.signed_volume() - exact).abs() < 1e-9 * exact,
            "{} vs {exact}",
            mesh.signed_volume()
        );
        let mut edges = std::collections::HashMap::<(u32, u32), i32>::new();
        for t in &mesh.triangles {
            for e in 0..3 {
                *edges.entry((t[e], t[(e + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &cnt) in &edges {
            assert_eq!(cnt, 1);
            assert_eq!(edges.get(&(b, a)), Some(&1));
        }
        // Every vertex is the world image of a lattice corner in its own section frame.
        for p in &mesh.coords {
            let hit = boxes.iter().any(|b| {
                (0..8).any(|k| {
                    let l = [0, 1, 2].map(|a| if k >> a & 1 == 1 { b.hi[a] } else { b.lo[a] });
                    let q = fw.world_point(b.i_u, b.i_v, l[0], l[1], l[2]).unwrap();
                    (0..3).all(|a| (q[a] - p[a]).abs() < 1e-9)
                })
            });
            assert!(hit, "{p:?}");
        }
    }
}
