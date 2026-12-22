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
        let mut lo = self.origin;
        let mut hi = self.origin;
        for e in &self.edges {
            for k in 0..3 {
                if e[k] >= 0.0 {
                    hi[k] += e[k];
                } else {
                    lo[k] += e[k];
                }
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

fn points_aabb(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

#[inline]
fn apply_lattice(origin: [f64; 3], jac: &[[f64; 3]; 3], l: [f64; 3]) -> [f64; 3] {
    let mut p = origin;
    for a in 0..3 {
        for k in 0..3 {
            p[k] += jac[a][k] * l[a];
        }
    }
    p
}

#[inline]
pub(crate) fn det3(m: [[f64; 3]; 3]) -> f64 {
    let [a, b, c] = m;
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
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

#[inline]
pub(crate) fn to_world_from_jac(o: [f64; 3], j: &[[f64; 3]; 3], b: &LatticeBox) -> Parallelepiped {
    let origin = apply_lattice(o, j, b.lo);
    let mut edges = [[0.0; 3]; 3];
    for a in 0..3 {
        let len = b.hi[a] - b.lo[a];
        for k in 0..3 {
            edges[a][k] = j[a][k] * len;
        }
    }
    Parallelepiped { origin, edges }
}

/// World parallelepiped of a lattice box.
pub fn to_world(
    framework: &StopeFramework,
    b: &LatticeBox,
) -> Result<Parallelepiped, MineplanningError> {
    let (o, j) = lattice_jacobian(framework, b.i_u, b.i_v)?;
    Ok(to_world_from_jac(o, &j, b))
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

/// Boxes whose union is the diluted solid: the core widened by the footwall and hangingwall
/// skins, and the core heightened by the floor and roof skins. On a planar framework,
/// adjacent sections with identical `(f, h)` walls share one frame and are merged into
/// single boxes along `u`.
pub fn stope_envelope(
    framework: &StopeFramework,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<Vec<LatticeBox>, MineplanningError> {
    let i_v = check_candidate(framework, c)?;
    let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
    let (_, _, d_roof, d_floor) = rules.skins_m;
    let has_rf = d_roof > 0.0 || d_floor > 0.0;
    let (vf, vr) = level_range(framework, i_v);
    let du = framework.section_spacing_m;
    let merge_planar = matches!(framework.kind, FrameworkKind::Planar { .. });
    let mut out = Vec::with_capacity(if has_rf { 2 } else { 1 } * c.walls.len());

    let mut s = 0usize;
    while s < c.walls.len() {
        let (f, h) = c.walls[s];
        let mut end = s + 1;
        if merge_planar {
            while end < c.walls.len()
                && c.walls[end].0.to_bits() == f.to_bits()
                && c.walls[end].1.to_bits() == h.to_bits()
            {
                end += 1;
            }
        }
        let i_u_start = c.u_start_idx + s as u32;
        let i_u_end = c.u_start_idx + end as u32;
        let (u0, u1) = (f64::from(i_u_start) * du, f64::from(i_u_end) * du);
        out.push(LatticeBox {
            i_u: i_u_start,
            i_v,
            lo: [u0, vf, f - dw_fw],
            hi: [u1, vr, h + dw_hw],
        });
        if has_rf {
            out.push(LatticeBox {
                i_u: i_u_start,
                i_v,
                lo: [u0, vf - d_floor, f],
                hi: [u1, vr + d_roof, h],
            });
        }
        s = end;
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
    debug_assert!(k <= 6);
    let mut best = f64::INFINITY;
    let mut assign = [0u8; 6];
    loop {
        let mut free = [0usize; 3];
        let mut f = 0usize;
        let mut too_many = false;
        for i in 0..k {
            if assign[i] == 2 {
                if f == 3 {
                    too_many = true;
                    break;
                }
                free[f] = i;
                f += 1;
            }
        }
        if !too_many {
            let mut r = c0;
            for i in 0..k {
                if assign[i] < 2 {
                    let t = if assign[i] == 0 { lo[i] } else { hi[i] };
                    for a in 0..3 {
                        r[a] += cols[i][a] * t;
                    }
                }
            }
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

#[inline]
fn support_diff(a: &Parallelepiped, b: &Parallelepiped, dir: [f64; 3]) -> [f64; 3] {
    let mut pa = a.origin;
    let mut pb = b.origin;
    for k in 0..3 {
        if dot(a.edges[k], dir) > 0.0 {
            pa = add(pa, a.edges[k]);
        }
        if dot(b.edges[k], dir) < 0.0 {
            pb = add(pb, b.edges[k]);
        }
    }
    sub(pa, pb)
}

/// Closest point to the origin on triangle `(a, b, c)`, returning `(closest, minimal_verts, len)`.
#[inline]
fn closest_on_triangle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3], usize) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = [-a[0], -a[1], -a[2]];
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [a, [0.0; 3], [0.0; 3]], 1);
    }

    let bp = [-b[0], -b[1], -b[2]];
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [b, [0.0; 3], [0.0; 3]], 1);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return (add(a, scale3(ab, t)), [a, b, [0.0; 3]], 2);
    }

    let cp = [-c[0], -c[1], -c[2]];
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [c, [0.0; 3], [0.0; 3]], 1);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return (add(a, scale3(ac, t)), [a, c, [0.0; 3]], 2);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, scale3(sub(c, b), w)), [b, c, [0.0; 3]], 2);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let pt = add(a, add(scale3(ab, v), scale3(ac, w)));
    (pt, [a, b, c], 3)
}

/// Reduces simplex `s[..len]` to its minimal face closest to the origin, returning the
/// closest point (and `true` when the origin is enclosed by a non-degenerate tetrahedron).
fn reduce_simplex(s: &mut [[f64; 3]; 4], len: &mut usize, scale_sq: f64) -> ([f64; 3], bool) {
    match *len {
        1 => (s[0], false),
        2 => {
            let (a, b) = (s[0], s[1]);
            let ab = sub(b, a);
            let denom = dot(ab, ab);
            if denom <= 1e-30 * scale_sq {
                *len = 1;
                return (a, false);
            }
            let t = (-dot(a, ab) / denom).clamp(0.0, 1.0);
            if t == 0.0 {
                *len = 1;
                (a, false)
            } else if t == 1.0 {
                s[0] = b;
                *len = 1;
                (b, false)
            } else {
                (add(a, scale3(ab, t)), false)
            }
        }
        3 => {
            let (pt, verts, n) = closest_on_triangle(s[0], s[1], s[2]);
            s[..n].copy_from_slice(&verts[..n]);
            *len = n;
            (pt, false)
        }
        4 => {
            let [a, b, c, d] = *s;
            let vol6 = dot(sub(b, a), cross(sub(c, a), sub(d, a))).abs();
            let non_degenerate = vol6 > 1e-24 * scale_sq * scale_sq.sqrt();
            let faces = [(a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a)];
            let mut best_sq = f64::INFINITY;
            let mut best_pt = [0.0; 3];
            let mut best_verts = [[0.0; 3]; 3];
            let mut best_len = 0usize;
            let mut any_outside = false;
            for (p0, p1, p2, opp) in faces {
                let n = cross(sub(p1, p0), sub(p2, p0));
                let sign_orig = dot([-p0[0], -p0[1], -p0[2]], n);
                let sign_opp = dot(sub(opp, p0), n);
                if !non_degenerate || sign_orig * sign_opp < 0.0 {
                    if sign_orig * sign_opp < 0.0 {
                        any_outside = true;
                    }
                    let (pt, verts, nl) = closest_on_triangle(p0, p1, p2);
                    let dsq = dot(pt, pt);
                    if dsq < best_sq {
                        best_sq = dsq;
                        best_pt = pt;
                        best_verts = verts;
                        best_len = nl;
                    }
                }
            }
            if non_degenerate && !any_outside {
                return ([0.0; 3], true);
            }
            s[..best_len].copy_from_slice(&best_verts[..best_len]);
            *len = best_len;
            (best_pt, false)
        }
        _ => unreachable!(),
    }
}

/// Exact Euclidean distance between two world parallelepipeds via duality-certified GJK,
/// falling back to exact 6D face enumeration if GJK does not certify `< 1e-13` accuracy.
pub fn parallelepiped_distance(a: &Parallelepiped, b: &Parallelepiped) -> f64 {
    let mut scale_sq = 1.0_f64;
    for e in a.edges.iter().chain(b.edges.iter()) {
        scale_sq = scale_sq.max(dot(*e, *e));
    }
    let diff_c = sub(a.centroid(), b.centroid());
    scale_sq = scale_sq.max(dot(diff_c, diff_c));
    let scale = scale_sq.sqrt();

    let mut simplex = [[0.0; 3]; 4];
    let mut len = 1usize;
    let init_dir = if dot(diff_c, diff_c) > 1e-24 * scale_sq {
        [-diff_c[0], -diff_c[1], -diff_c[2]]
    } else {
        [1.0, 0.0, 0.0]
    };
    simplex[0] = support_diff(a, b, init_dir);
    let mut v = simplex[0];

    for _ in 0..32 {
        let v_sq = dot(v, v);
        if v_sq <= 1e-26 * scale_sq {
            return 0.0;
        }
        let dir = [-v[0], -v[1], -v[2]];
        let w = support_diff(a, b, dir);
        let v_norm = v_sq.sqrt();
        let lb = dot(v, w) / v_norm;
        // Certified GJK duality gap: lb <= d* <= v_norm.
        if v_norm - lb <= 1e-13 * v_norm.max(scale) {
            return v_norm;
        }
        // Duplicate support point without closing duality gap: defer to exact fallback.
        if simplex[..len]
            .iter()
            .any(|p| dot(sub(*p, w), sub(*p, w)) <= 1e-26 * scale_sq)
        {
            if v_norm - lb <= 1e-12 * v_norm.max(scale) {
                return v_norm;
            }
            break;
        }
        simplex[len] = w;
        len += 1;
        let (next_v, contains_origin) = reduce_simplex(&mut simplex, &mut len, scale_sq);
        if contains_origin {
            return 0.0;
        }
        v = next_v;
    }

    parallelepiped_distance_exact(a, b)
}

fn parallelepiped_distance_exact(a: &Parallelepiped, b: &Parallelepiped) -> f64 {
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
    let mut axes = [([0.0; 3], [0.0; 3]); 15];
    let mut idx = 0;
    for p in [a, b] {
        for k in 0..3 {
            axes[idx] = (p.edges[k], p.edges[(k + 1) % 3]);
            idx += 1;
        }
    }
    for ea in a.edges {
        for eb in b.edges {
            axes[idx] = (ea, eb);
            idx += 1;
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
    let lo: [f64; 3] = std::array::from_fn(|k| a.lo[k] - b.hi[k]);
    let hi: [f64; 3] = std::array::from_fn(|k| a.hi[k] - b.lo[k]);
    // Fast exact zero check when 0 lies inside [lo, hi].
    if lo[0] <= 0.0 && hi[0] >= 0.0 && lo[1] <= 0.0 && hi[1] >= 0.0 && lo[2] <= 0.0 && hi[2] >= 0.0
    {
        return 0.0;
    }

    let g00 = dot(jac[0], jac[0]);
    let g11 = dot(jac[1], jac[1]);
    let g22 = dot(jac[2], jac[2]);
    let g01 = dot(jac[0], jac[1]);
    let g02 = dot(jac[0], jac[2]);
    let g12 = dot(jac[1], jac[2]);
    let s01 = (g00 * g11).sqrt();
    let s02 = (g00 * g22).sqrt();
    let s12 = (g11 * g22).sqrt();

    if g01.abs() <= 1e-12 * s01 && g02.abs() <= 1e-12 * s02 {
        let t0 = 0.0_f64.clamp(lo[0], hi[0]);
        let d0_sq = g00 * t0 * t0;
        if g12.abs() <= 1e-12 * s12 {
            // Orthogonal Jacobian (vertical planar and all model-derived frames): O(1) 3-clamp.
            let t1 = 0.0_f64.clamp(lo[1], hi[1]);
            let t2 = 0.0_f64.clamp(lo[2], hi[2]);
            return (d0_sq + g11 * t1 * t1 + g22 * t2 * t2).max(0.0).sqrt();
        }
        // Planar dipping frame: u is orthogonal to (v, w); solve exact 2D box QP on (t1, t2).
        let d12_sq = if lo[1] <= 0.0 && hi[1] >= 0.0 && lo[2] <= 0.0 && hi[2] >= 0.0 {
            0.0
        } else {
            let q = |t1: f64, t2: f64| g11 * t1 * t1 + 2.0 * g12 * t1 * t2 + g22 * t2 * t2;
            let mut best = f64::INFINITY;
            if g22 > 1e-300 {
                for t1 in [lo[1], hi[1]] {
                    let t2 = (-g12 * t1 / g22).clamp(lo[2], hi[2]);
                    best = best.min(q(t1, t2));
                }
            }
            if g11 > 1e-300 {
                for t2 in [lo[2], hi[2]] {
                    let t1 = (-g12 * t2 / g11).clamp(lo[1], hi[1]);
                    best = best.min(q(t1, t2));
                }
            }
            best
        };
        return (d0_sq + d12_sq).max(0.0).sqrt();
    }

    min_norm_sq_over_box([0.0; 3], jac, &lo, &hi)
        .max(0.0)
        .sqrt()
}

/// True when the interiors of two boxes of one frame intersect by more than `eps`.
#[inline]
pub fn interiors_overlap(a: &LatticeBox, b: &LatticeBox, eps: f64) -> bool {
    (0..3).all(|k| a.hi[k].min(b.hi[k]) - a.lo[k].max(b.lo[k]) > eps)
}

#[inline]
pub fn aabb_distance(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3])) -> f64 {
    let mut s = 0.0;
    for k in 0..3 {
        let gap = (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]).max(0.0);
        s += gap * gap;
    }
    s.sqrt()
}

/// Grid-local coordinates (block axes, origin at the grid origin) of a world point.
#[cfg(test)]
pub(crate) fn to_local(grid: &BlockGrid, p: [f64; 3]) -> [f64; 3] {
    let d = sub(p, grid.origin);
    let (s, c) = grid.rotation[0].to_radians().sin_cos();
    [d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]]
}

const MAX_FACES: usize = 14;
const MAX_VERTS: usize = 12;
const MAX_CAP: usize = 48;

#[derive(Clone, Copy)]
struct SmallFace {
    len: usize,
    verts: [[f64; 3]; MAX_VERTS],
}

impl SmallFace {
    #[inline]
    fn empty() -> Self {
        Self {
            len: 0,
            verts: [[0.0; 3]; MAX_VERTS],
        }
    }

    #[inline]
    fn from_quad(v: [[f64; 3]; 4]) -> Self {
        let mut verts = [[0.0; 3]; MAX_VERTS];
        verts[0] = v[0];
        verts[1] = v[1];
        verts[2] = v[2];
        verts[3] = v[3];
        Self { len: 4, verts }
    }

    #[inline]
    fn push(&mut self, p: [f64; 3]) {
        debug_assert!(self.len < MAX_VERTS);
        self.verts[self.len] = p;
        self.len += 1;
    }

    #[inline]
    fn as_slice(&self) -> &[[f64; 3]] {
        &self.verts[..self.len]
    }
}

/// Stack-allocated convex polyhedron as outward-wound faces (0 heap allocations).
#[derive(Clone, Copy)]
struct SmallPoly {
    len: usize,
    faces: [SmallFace; MAX_FACES],
}

impl SmallPoly {
    #[inline]
    fn empty() -> Self {
        Self {
            len: 0,
            faces: [SmallFace::empty(); MAX_FACES],
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn push(&mut self, f: SmallFace) {
        debug_assert!(self.len < MAX_FACES);
        self.faces[self.len] = f;
        self.len += 1;
    }

    #[inline]
    fn axis_bounds(&self, axis: usize) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for f in &self.faces[..self.len] {
            for p in f.as_slice() {
                lo = lo.min(p[axis]);
                hi = hi.max(p[axis]);
            }
        }
        (lo, hi)
    }
}

fn parallelepiped_poly(pp: &Parallelepiped) -> SmallPoly {
    // Faces of the unit cube mapped through the edges; a left-handed map reverses winding.
    let c = pp.corners();
    let p = |x: usize, y: usize, z: usize| c[x | (y << 1) | (z << 2)];
    let mut poly = SmallPoly::empty();
    let quads = [
        [p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)],
        [p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
        [p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)],
        [p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)],
        [p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)],
        [p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
    ];
    let rev = det3(pp.edges) < 0.0;
    for mut q in quads {
        if rev {
            q.reverse();
        }
        poly.push(SmallFace::from_quad(q));
    }
    poly
}

/// Keeps the part of `poly` with `x[axis] <= c` (`keep_below`) or `>= c`.
fn clip_small(poly: &SmallPoly, axis: usize, c: f64, keep_below: bool) -> SmallPoly {
    if poly.is_empty() {
        return SmallPoly::empty();
    }
    // Vertices within 1e-12 of the plane snap onto it, so faces lying in it drop out and
    // the cap rebuilds them once.
    let snap = 1e-12 * (c.abs() + 1.0);
    let (ax_lo, ax_hi) = poly.axis_bounds(axis);
    if keep_below {
        if ax_hi < c - snap {
            return *poly;
        }
        if ax_lo >= c - snap {
            return SmallPoly::empty();
        }
    } else {
        if ax_lo > c + snap {
            return *poly;
        }
        if ax_hi <= c + snap {
            return SmallPoly::empty();
        }
    }

    let side = |p: &[f64; 3]| {
        let s = if keep_below { c - p[axis] } else { p[axis] - c };
        if s.abs() <= snap { 0.0 } else { s }
    };
    let mut out = SmallPoly::empty();
    let mut cap = [[0.0; 3]; MAX_CAP];
    let mut cap_len = 0usize;

    for fi in 0..poly.len {
        let face = &poly.faces[fi];
        let n = face.len;
        let mut sides = [0.0; MAX_VERTS];
        let mut all_zero = true;
        for i in 0..n {
            let s = side(&face.verts[i]);
            sides[i] = s;
            if s != 0.0 {
                all_zero = false;
            }
        }
        if all_zero {
            for i in 0..n {
                debug_assert!(cap_len < MAX_CAP);
                cap[cap_len] = face.verts[i];
                cap_len += 1;
            }
            continue;
        }
        let mut kept = SmallFace::empty();
        for i in 0..n {
            let next = if i + 1 == n { 0 } else { i + 1 };
            let a = face.verts[i];
            let b = face.verts[next];
            let (sa, sb) = (sides[i], sides[next]);
            if sa >= 0.0 {
                kept.push(a);
                if sa == 0.0 {
                    debug_assert!(cap_len < MAX_CAP);
                    cap[cap_len] = a;
                    cap_len += 1;
                }
            }
            if (sa > 0.0 && sb < 0.0) || (sa < 0.0 && sb > 0.0) {
                let t = sa / (sa - sb);
                let mut q = [
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                ];
                q[axis] = c;
                kept.push(q);
                debug_assert!(cap_len < MAX_CAP);
                cap[cap_len] = q;
                cap_len += 1;
            }
        }
        if kept.len >= 3 {
            out.push(kept);
        }
    }

    if cap_len >= 3 {
        let mut centre = [0.0; 3];
        let inv_n = 1.0 / cap_len as f64;
        for p in &cap[..cap_len] {
            centre[0] += p[0] * inv_n;
            centre[1] += p[1] * inv_n;
            centre[2] += p[2] * inv_n;
        }
        let (b1, b2) = ((axis + 1) % 3, (axis + 2) % 3);
        let half = |p: &[f64; 3]| -> u8 {
            let dx = p[b1] - centre[b1];
            let dy = p[b2] - centre[b2];
            u8::from(!(dy > 0.0 || (dy == 0.0 && dx >= 0.0)))
        };
        cap[..cap_len].sort_unstable_by(|a, b| {
            half(a).cmp(&half(b)).then_with(|| {
                let ax = a[b1] - centre[b1];
                let ay = a[b2] - centre[b2];
                let bx = b[b1] - centre[b1];
                let by = b[b2] - centre[b2];
                let cr = ax * by - ay * bx;
                if cr > 0.0 {
                    std::cmp::Ordering::Less
                } else if cr < 0.0 {
                    std::cmp::Ordering::Greater
                } else {
                    (ax * ax + ay * ay).total_cmp(&(bx * bx + by * by))
                }
            })
        });
        let mut scale = 1e-300_f64;
        for p in &cap[..cap_len] {
            scale = scale.max((p[b1] - centre[b1]).abs() + (p[b2] - centre[b2]).abs());
        }
        let tol = 1e-12 * scale;
        let mut ring = SmallFace::empty();
        for &p in &cap[..cap_len] {
            if ring.len == 0 || {
                let q = ring.verts[ring.len - 1];
                (q[b1] - p[b1]).abs() + (q[b2] - p[b2]).abs() > tol
            } {
                ring.push(p);
            }
        }
        while ring.len > 1 {
            let (f, l) = (ring.verts[0], ring.verts[ring.len - 1]);
            if (f[b1] - l[b1]).abs() + (f[b2] - l[b2]).abs() > tol {
                break;
            }
            ring.len -= 1;
        }
        if ring.len >= 3 {
            // Counter-clockwise about +axis in the (b1, b2) plane; the kept side's outward
            // normal is +axis when keeping below.
            if !keep_below {
                ring.verts[..ring.len].reverse();
            }
            out.push(ring);
        }
    }
    out
}

#[inline]
fn clip_slab(poly: &SmallPoly, axis: usize, lo: f64, hi: f64) -> SmallPoly {
    let p = clip_small(poly, axis, hi, true);
    if p.is_empty() {
        return p;
    }
    clip_small(&p, axis, lo, false)
}

#[inline]
fn poly_volume_small(poly: &SmallPoly) -> f64 {
    if poly.is_empty() || poly.faces[0].len == 0 {
        return 0.0;
    }
    let o = poly.faces[0].verts[0];
    let mut v = 0.0;
    for fi in 0..poly.len {
        let f = &poly.faces[fi];
        let v0 = sub(f.verts[0], o);
        for i in 1..f.len.saturating_sub(1) {
            v += dot(v0, cross(sub(f.verts[i], o), sub(f.verts[i + 1], o)));
        }
    }
    v / 6.0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxRelation {
    Outside,
    Inside,
    Partial,
}

/// A world parallelepiped in grid-local coordinates, ready to clip against boxes.
struct LocalSolid {
    lo: [f64; 3],
    hi: [f64; 3],
    axis_aligned: bool,
    poly: Option<SmallPoly>,
    inv: Option<[[f64; 3]; 3]>,
    inv_origin: [f64; 3],
}

impl LocalSolid {
    fn new(grid: &BlockGrid, pp: &Parallelepiped) -> Self {
        let (s, c) = grid.rotation[0].to_radians().sin_cos();
        let to_loc = |p: [f64; 3]| {
            let d = sub(p, grid.origin);
            [d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]]
        };
        let corners = pp.corners().map(to_loc);
        let (lo, hi) = points_aabb(&corners);
        let local = Parallelepiped {
            origin: corners[0],
            edges: [
                sub(corners[1], corners[0]),
                sub(corners[2], corners[0]),
                sub(corners[4], corners[0]),
            ],
        };
        let len: [f64; 3] = local.edges.map(|e| dot(e, e).sqrt());
        // Edges along the block axes: the intersection with each block is a box.
        let axis_aligned = local
            .edges
            .iter()
            .zip(&len)
            .all(|(e, &l)| e.iter().filter(|v| v.abs() > 1e-12 * l).count() <= 1);
        let poly = (!axis_aligned).then(|| parallelepiped_poly(&local));
        let inv = invert3(local.edges);
        let inv_origin = inv.map_or([0.0; 3], |m| {
            [
                dot(m[0], local.origin),
                dot(m[1], local.origin),
                dot(m[2], local.origin),
            ]
        });
        Self {
            lo,
            hi,
            axis_aligned,
            poly,
            inv,
            inv_origin,
        }
    }

    #[inline]
    fn axis_range(&self, grid: &BlockGrid, k: usize) -> std::ops::Range<i64> {
        let s = grid.size[k];
        let a = ((self.lo[k] / s).floor() as i64).max(0);
        let b = ((self.hi[k] / s).ceil() as i64).min(i64::from(grid.count[k]));
        a..b
    }

    /// O(1) interval test of box `[blo, bhi]` against the parallelepiped's 6 half-spaces.
    #[inline]
    fn classify_box(&self, blo: [f64; 3], bhi: [f64; 3]) -> BoxRelation {
        let Some(m) = self.inv else {
            return BoxRelation::Partial;
        };
        let mut all_inside = true;
        for r in 0..3 {
            let mut t_lo = -self.inv_origin[r];
            let mut t_hi = t_lo;
            for k in 0..3 {
                let c = m[r][k];
                let a = c * blo[k];
                let b = c * bhi[k];
                if c >= 0.0 {
                    t_lo += a;
                    t_hi += b;
                } else {
                    t_lo += b;
                    t_hi += a;
                }
            }
            if t_hi <= 0.0 || t_lo >= 1.0 {
                return BoxRelation::Outside;
            }
            if t_lo < -1e-12 || t_hi > 1.0 + 1e-12 {
                all_inside = false;
            }
        }
        if all_inside {
            BoxRelation::Inside
        } else {
            BoxRelation::Partial
        }
    }
}

/// Exact volume of a world parallelepiped inside each block, as `(node, volume)` with
/// nodes ascending. Volume outside the grid or on blocks a masked model omits is left out.
pub fn parallelepiped_block_volumes(grid: &BlockGrid, pp: &Parallelepiped) -> Vec<(usize, f64)> {
    let solid = LocalSolid::new(grid, pp);
    let mut out = Vec::new();
    let [sx, sy, sz] = grid.size;
    let [nx, ny, _nz] = grid.count.map(i64::from);
    let rz = solid.axis_range(grid, 2);
    let ry = solid.axis_range(grid, 1);
    let rx = solid.axis_range(grid, 0);

    if solid.axis_aligned {
        for iz in rz {
            let dz = ((iz + 1) as f64 * sz).min(solid.hi[2]) - (iz as f64 * sz).max(solid.lo[2]);
            if !(dz > 0.0) {
                continue;
            }
            for iy in ry.clone() {
                let dy =
                    ((iy + 1) as f64 * sy).min(solid.hi[1]) - (iy as f64 * sy).max(solid.lo[1]);
                if !(dy > 0.0) {
                    continue;
                }
                let dyz = dy * dz;
                for ix in rx.clone() {
                    let dx =
                        ((ix + 1) as f64 * sx).min(solid.hi[0]) - (ix as f64 * sx).max(solid.lo[0]);
                    if !(dx > 0.0) {
                        continue;
                    }
                    if let Some(node) = grid.node_at(ix as i32, iy as i32, iz as i32) {
                        out.push((node as usize, dx * dyz));
                    }
                }
            }
        }
        if !out.is_sorted_by_key(|&(n, _)| n) {
            out.sort_by_key(|&(n, _)| n);
        }
        return out;
    }

    // Z -> Y -> X slab clipping with O(1) exterior rejection and interior acceptance.
    let poly0 = solid.poly.as_ref().expect("general case");
    let cell_vol = grid.cell_volume();
    for iz in rz {
        let z0 = iz as f64 * sz;
        let z1 = (iz + 1) as f64 * sz;
        let poly_z = clip_slab(poly0, 2, z0, z1);
        if poly_z.is_empty() {
            continue;
        }
        let (ylo_z, yhi_z) = poly_z.axis_bounds(1);
        let iy0 = ((ylo_z / sy).floor() as i64).max(ry.start).max(0);
        let iy1 = ((yhi_z / sy).ceil() as i64).min(ry.end).min(ny);
        for iy in iy0..iy1 {
            let y0 = iy as f64 * sy;
            let y1 = (iy + 1) as f64 * sy;
            let poly_zy = clip_slab(&poly_z, 1, y0, y1);
            if poly_zy.is_empty() {
                continue;
            }
            let (xlo_zy, xhi_zy) = poly_zy.axis_bounds(0);
            let ix0 = ((xlo_zy / sx).floor() as i64).max(rx.start).max(0);
            let ix1 = ((xhi_zy / sx).ceil() as i64).min(rx.end).min(nx);
            for ix in ix0..ix1 {
                let Some(node) = grid.node_at(ix as i32, iy as i32, iz as i32) else {
                    continue;
                };
                let x0 = ix as f64 * sx;
                let x1 = (ix + 1) as f64 * sx;
                let vol = match solid.classify_box([x0, y0, z0], [x1, y1, z1]) {
                    BoxRelation::Outside => 0.0,
                    BoxRelation::Inside => cell_vol,
                    BoxRelation::Partial => {
                        let poly_zyx = clip_slab(&poly_zy, 0, x0, x1);
                        poly_volume_small(&poly_zyx).max(0.0)
                    }
                };
                if vol > 0.0 {
                    out.push((node as usize, vol));
                }
            }
        }
    }
    if !out.is_sorted_by_key(|&(n, _)| n) {
        out.sort_by_key(|&(n, _)| n);
    }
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
    let [sx, sy, sz] = grid.size;
    let [nx, ny, _nz] = grid.count.map(i64::from);
    let rz = solid.axis_range(grid, 2);
    let ry = solid.axis_range(grid, 1);
    let rx = solid.axis_range(grid, 0);

    if solid.axis_aligned {
        for iz in rz {
            for iy in ry.clone() {
                for ix in rx.clone() {
                    let parent = grid.parent_linear(ix as u32, iy as u32, iz as u32);
                    for i in subs.of_parent(parent) {
                        let (a, b) = (subs.lo()[i], subs.hi()[i]);
                        let blo = [
                            (ix as f64 + a[0]) * sx,
                            (iy as f64 + a[1]) * sy,
                            (iz as f64 + a[2]) * sz,
                        ];
                        let bhi = [
                            (ix as f64 + b[0]) * sx,
                            (iy as f64 + b[1]) * sy,
                            (iz as f64 + b[2]) * sz,
                        ];
                        let vol = (bhi[0].min(solid.hi[0]) - blo[0].max(solid.lo[0])).max(0.0)
                            * (bhi[1].min(solid.hi[1]) - blo[1].max(solid.lo[1])).max(0.0)
                            * (bhi[2].min(solid.hi[2]) - blo[2].max(solid.lo[2])).max(0.0);
                        if vol > 0.0 {
                            out.push((i, vol));
                        }
                    }
                }
            }
        }
        out.sort_by_key(|&(n, _)| n);
        return out;
    }

    let poly0 = solid.poly.as_ref().expect("general case");
    for iz in rz {
        let z0 = iz as f64 * sz;
        let z1 = (iz + 1) as f64 * sz;
        let poly_z = clip_slab(poly0, 2, z0, z1);
        if poly_z.is_empty() {
            continue;
        }
        let (ylo_z, yhi_z) = poly_z.axis_bounds(1);
        let iy0 = ((ylo_z / sy).floor() as i64).max(ry.start).max(0);
        let iy1 = ((yhi_z / sy).ceil() as i64).min(ry.end).min(ny);
        for iy in iy0..iy1 {
            let y0 = iy as f64 * sy;
            let y1 = (iy + 1) as f64 * sy;
            let poly_zy = clip_slab(&poly_z, 1, y0, y1);
            if poly_zy.is_empty() {
                continue;
            }
            let (xlo_zy, xhi_zy) = poly_zy.axis_bounds(0);
            let ix0 = ((xlo_zy / sx).floor() as i64).max(rx.start).max(0);
            let ix1 = ((xhi_zy / sx).ceil() as i64).min(rx.end).min(nx);
            for ix in ix0..ix1 {
                let parent = grid.parent_linear(ix as u32, iy as u32, iz as u32);
                let sub_range = subs.of_parent(parent);
                if sub_range.is_empty() {
                    continue;
                }
                let x0 = ix as f64 * sx;
                let x1 = (ix + 1) as f64 * sx;
                match solid.classify_box([x0, y0, z0], [x1, y1, z1]) {
                    BoxRelation::Outside => continue,
                    BoxRelation::Inside => {
                        for i in sub_range {
                            let vol = subs.volume(grid, i);
                            if vol > 0.0 {
                                out.push((i, vol));
                            }
                        }
                    }
                    BoxRelation::Partial => {
                        let poly_cell = clip_slab(&poly_zy, 0, x0, x1);
                        if poly_cell.is_empty() {
                            continue;
                        }
                        for i in sub_range {
                            let (a, b) = (subs.lo()[i], subs.hi()[i]);
                            let blo = [
                                (ix as f64 + a[0]) * sx,
                                (iy as f64 + a[1]) * sy,
                                (iz as f64 + a[2]) * sz,
                            ];
                            let bhi = [
                                (ix as f64 + b[0]) * sx,
                                (iy as f64 + b[1]) * sy,
                                (iz as f64 + b[2]) * sz,
                            ];
                            let vol = match solid.classify_box(blo, bhi) {
                                BoxRelation::Outside => 0.0,
                                BoxRelation::Inside => subs.volume(grid, i),
                                BoxRelation::Partial => {
                                    let pz = clip_slab(&poly_cell, 2, blo[2], bhi[2]);
                                    if pz.is_empty() {
                                        0.0
                                    } else {
                                        let pzy = clip_slab(&pz, 1, blo[1], bhi[1]);
                                        if pzy.is_empty() {
                                            0.0
                                        } else {
                                            let pzyx = clip_slab(&pzy, 0, blo[0], bhi[0]);
                                            poly_volume_small(&pzyx).max(0.0)
                                        }
                                    }
                                }
                            };
                            if vol > 0.0 {
                                out.push((i, vol));
                            }
                        }
                    }
                }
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
    let planar_jac = if matches!(framework.kind, FrameworkKind::Planar { .. }) {
        Some(lattice_jacobian(framework, 0, 0)?)
    } else {
        None
    };
    for (part, b) in stope_parts(framework, rules, c)? {
        let pp = match planar_jac {
            Some((o, j)) => to_world_from_jac(o, &j, &b),
            None => to_world(framework, &b)?,
        };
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

/// Range of grid cells `m in 0..t.len()-1` whose midpoint lies strictly in `(lo_v, hi_v)`.
#[inline]
fn tick_cell_range(t: &[f64], lo_v: f64, hi_v: f64) -> std::ops::Range<usize> {
    let d = t.len().saturating_sub(1);
    let (mut l, mut r) = (0, d);
    while l < r {
        let m = (l + r) / 2;
        if 0.5 * (t[m] + t[m + 1]) <= lo_v {
            l = m + 1;
        } else {
            r = m;
        }
    }
    let start = l;
    let (mut l, mut r) = (start, d);
    while l < r {
        let m = (l + r) / 2;
        if 0.5 * (t[m] + t[m + 1]) < hi_v {
            l = m + 1;
        } else {
            r = m;
        }
    }
    start..l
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
    for k in 0..3 {
        ticks[k].reserve(2 * boxes.len());
    }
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
    // Box-splat via binary search on tick midpoints: O(B log B + filled).
    for b in boxes {
        let rx = tick_cell_range(&ticks[0], b.lo[0], b.hi[0]);
        let ry = tick_cell_range(&ticks[1], b.lo[1], b.hi[1]);
        let rz = tick_cell_range(&ticks[2], b.lo[2], b.hi[2]);
        for k in rz {
            let k_base = k * dims[1];
            for j in ry.clone() {
                let row_base = (k_base + j) * dims[0];
                filled[row_base + rx.start..row_base + rx.end].fill(true);
            }
        }
    }
    let (o, jac) = lattice_jacobian(framework, boxes[0].i_u, boxes[0].i_v)?;
    let (vx, vy, vz) = (dims[0] + 1, dims[1] + 1, dims[2] + 1);
    let mut v_ids = vec![u32::MAX; vx * vy * vz];
    let mut vertex = |mesh: &mut TriMesh, g: [usize; 3]| -> u32 {
        let idx = (g[2] * vy + g[1]) * vx + g[0];
        let existing = v_ids[idx];
        if existing != u32::MAX {
            return existing;
        }
        let l = [ticks[0][g[0]], ticks[1][g[1]], ticks[2][g[2]]];
        let id = mesh.coords.len() as u32;
        mesh.coords.push(apply_lattice(o, &jac, l));
        v_ids[idx] = id;
        id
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
    fn gjk_and_analytical_lattice_distances_match_exact_enumeration() {
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut unif = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rand_pp = || Parallelepiped {
            origin: [unif() * 6.0 - 3.0, unif() * 6.0 - 3.0, unif() * 6.0 - 3.0],
            edges: [
                [unif() * 3.0 - 1.5, unif() * 3.0 - 1.5, unif() * 3.0 - 1.5],
                [unif() * 3.0 - 1.5, unif() * 3.0 - 1.5, unif() * 3.0 - 1.5],
                [unif() * 3.0 - 1.5, unif() * 3.0 - 1.5, unif() * 3.0 - 1.5],
            ],
        };
        for trial in 0..500 {
            let a = rand_pp();
            let b = rand_pp();
            let d_fast = parallelepiped_distance(&a, &b);
            let d_ref = parallelepiped_distance_exact(&a, &b);
            assert!(
                (d_fast - d_ref).abs() <= 1e-12 * d_ref.max(1.0),
                "trial {trial}: gjk={d_fast} vs exact={d_ref}"
            );
        }
        // Dipping and vertical lattice Jacobians.
        for dip in [35.0_f64, 60.0, 90.0, 125.0] {
            let strike = (dip * 1.7).to_radians();
            let (ss, cs) = strike.sin_cos();
            let (sd, cd) = dip.to_radians().sin_cos();
            let cot = cd / sd;
            let jac = [[ss, cs, 0.0], [-cot * cs, cot * ss, 1.0], [cs, -ss, 0.0]];
            for trial in 0..100 {
                let mk = |unif: &mut dyn FnMut() -> f64| {
                    let lo = [unif() * 20.0, unif() * 20.0, unif() * 10.0];
                    let hi = [
                        lo[0] + 1.0 + unif() * 5.0,
                        lo[1] + 1.0 + unif() * 5.0,
                        lo[2] + 0.5 + unif() * 4.0,
                    ];
                    LatticeBox {
                        i_u: 0,
                        i_v: 0,
                        lo,
                        hi,
                    }
                };
                let a = mk(&mut unif);
                let b = mk(&mut unif);
                let d_fast = lattice_distance(&jac, &a, &b);
                let lo: [f64; 3] = std::array::from_fn(|k| a.lo[k] - b.hi[k]);
                let hi: [f64; 3] = std::array::from_fn(|k| a.hi[k] - b.lo[k]);
                let d_ref = min_norm_sq_over_box([0.0; 3], &jac, &lo, &hi)
                    .max(0.0)
                    .sqrt();
                assert!(
                    (d_fast - d_ref).abs() <= 1e-12 * d_ref.max(1.0),
                    "dip={dip} trial {trial}: fast={d_fast} vs exact={d_ref}"
                );
            }
        }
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
