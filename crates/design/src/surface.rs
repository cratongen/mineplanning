//! Closed triangulated solid of a designed pit: the floor, the bench faces and
//! berms through the toe and crest strings, the graded ramp road with both road
//! edges as constrained edges, vertical cut walls where the road runs below the
//! rim, and a flat cap at the top crest elevation.
//!
//! The pit surface is a height field over the top crest region. Where a road strip
//! overlaps the strings the road wins: each string is cut where it meets a road
//! edge, the cut points become vertices of that edge (at the road elevation), and
//! the string pieces inside a strip or lying on a road edge are dropped. The road
//! itself is a ladder of station cross-sections (left edge, right edge, and the
//! station elevation), triangulated one station interval at a time. Where the inside
//! edge of a tight turn crosses itself, its loop is cut out at the crossing (the
//! local loop removal of an offset polyline) and the rungs of the stations in the
//! loop end on the crossing vertex, so every segment of both trimmed edges is a
//! constrained edge. The rest of the
//! plan splits into faces bounded by string pieces and road edges, and each face is
//! a constrained Delaunay triangulation of its boundary rings.

use mineplanning_core::MineplanningError;
use rayon::prelude::*;

use crate::cdt;
use crate::geom2d::{
    BoolOp, FillRule, P2, Region, Ring, add, angle_about, bbox_contains, bbox_of_pts, boolean,
    closest_on_segment, contains, cross, dist, dist_sq, dot, line_hit, norm, region_area, scale,
    signed_area, sub, winding,
};
use crate::pit_design::{PitDesign, RampStation, StringKind};
use crate::util::{
    FastBuildHasher, FastMap, FastSet, UnionFind, assign_holes_to_outers, invalid, solver_err,
    trace_boundary_loops,
};

fn fail(message: impl Into<String>) -> MineplanningError {
    solver_err("to_surface", message)
}

fn directed_edges(
    tris: &[[u32; 3]],
    repeat_msg: &str,
) -> Result<FastSet<(u32, u32)>, MineplanningError> {
    let mut edges: FastSet<(u32, u32)> =
        FastSet::with_capacity_and_hasher(3 * tris.len(), FastBuildHasher);
    for t in tris {
        for k in 0..3 {
            if !edges.insert((t[k], t[(k + 1) % 3])) {
                return Err(fail(repeat_msg));
            }
        }
    }
    Ok(edges)
}

/// Uniform plan grid of segment ids.
struct Grid {
    o: P2,
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
}

impl Grid {
    fn new(bb: [f64; 4], cell: f64) -> Self {
        let (w, h) = (bb[2] - bb[0], bb[3] - bb[1]);
        let cell = cell.max(w / 2047.0).max(h / 2047.0).max(1e-9);
        let nx = (w / cell).ceil() as usize + 1;
        let ny = (h / cell).ceil() as usize + 1;
        Grid {
            o: [bb[0], bb[1]],
            cell,
            nx,
            ny,
            cells: vec![Vec::new(); nx * ny],
        }
    }

    /// Cell ranges covering the box of \`a\` and \`b\` grown by \`pad\` (clamped to the grid).
    fn span(&self, a: P2, b: P2, pad: f64) -> [usize; 4] {
        let ix =
            |v: f64, o: f64, n: usize| (((v - o) / self.cell).floor().max(0.0) as usize).min(n - 1);
        [
            ix(a[0].min(b[0]) - pad, self.o[0], self.nx),
            ix(a[1].min(b[1]) - pad, self.o[1], self.ny),
            ix(a[0].max(b[0]) + pad, self.o[0], self.nx),
            ix(a[1].max(b[1]) + pad, self.o[1], self.ny),
        ]
    }

    fn insert(&mut self, id: u32, a: P2, b: P2, pad: f64) {
        let [x0, y0, x1, y1] = self.span(a, b, pad);
        for y in y0..=y1 {
            for x in x0..=x1 {
                self.cells[y * self.nx + x].push(id);
            }
        }
    }

    fn query(&self, a: P2, b: P2, pad: f64, out: &mut Vec<u32>) {
        out.clear();
        let [x0, y0, x1, y1] = self.span(a, b, pad);
        for y in y0..=y1 {
            for x in x0..=x1 {
                out.extend_from_slice(&self.cells[y * self.nx + x]);
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// Boundary loops of the road strips (counter-clockwise), one per ramp, with the
/// vertices that strings add to them.
struct Roads {
    a: Vec<P2>,
    b: Vec<P2>,
    za: Vec<f64>,
    zb: Vec<f64>,
    ia: Vec<u32>,
    ib: Vec<u32>,
    inserted: Vec<Vec<(f64, u32)>>,
    /// First segment and number of stations of each loop.
    loops: Vec<(usize, usize)>,
    rings: Vec<Ring>,
    boxes: Vec<[f64; 4]>,
    grid: Grid,
}

impl Roads {
    /// Nearest boundary segment within `pad` of `p`: (segment, parameter, distance).
    fn nearest(&self, p: P2, pad: f64, cand: &mut Vec<u32>) -> Option<(usize, f64, f64)> {
        self.grid.query(p, p, pad, cand);
        let pad2 = pad * pad;
        let mut best: Option<(usize, f64, f64)> = None;
        for &s in cand.iter() {
            let s = s as usize;
            let (q, t) = closest_on_segment(p, self.a[s], self.b[s]);
            let d2 = dist_sq(p, q);
            if d2 <= pad2 && best.is_none_or(|b| d2 < b.2) {
                best = Some((s, t, d2));
            }
        }
        best.map(|(s, t, d2)| (s, t, d2.sqrt()))
    }

    fn inside(&self, p: P2) -> bool {
        self.rings
            .iter()
            .zip(&self.boxes)
            .any(|(r, b)| bbox_contains(b, p) && winding(p, std::slice::from_ref(r)) != 0)
    }

    /// Vertex of the road boundary at `p` (within `pad`): an existing one within
    /// `merge` along the segment, or a new one at the road elevation.
    fn snap(
        &mut self,
        p: P2,
        pad: f64,
        merge: f64,
        coords: &mut Vec<[f64; 3]>,
        cand: &mut Vec<u32>,
    ) -> Option<u32> {
        let (s, t, _) = self.nearest(p, pad, cand)?;
        let len = dist(self.a[s], self.b[s]);
        if t * len <= merge {
            return Some(self.ia[s]);
        }
        if (1.0 - t) * len <= merge {
            return Some(self.ib[s]);
        }
        if let Some(&(_, id)) = self.inserted[s]
            .iter()
            .find(|(u, _)| (u - t).abs() * len <= merge)
        {
            return Some(id);
        }
        let q = add(self.a[s], scale(sub(self.b[s], self.a[s]), t));
        let id = coords.len() as u32;
        coords.push([q[0], q[1], self.za[s] + t * (self.zb[s] - self.za[s])]);
        self.inserted[s].push((t, id));
        Some(id)
    }

    /// Vertex ids of segment \`s\` from its start, inserted vertices in order.
    fn chain(&self, s: usize) -> Vec<u32> {
        let mut ins = self.inserted[s].clone();
        ins.sort_by(|x, y| x.0.total_cmp(&y.0));
        std::iter::once(self.ia[s])
            .chain(ins.into_iter().map(|x| x.1))
            .collect()
    }
}

/// In-pit stations of each ramp (exit roads left out, repeated stations merged).
fn road_stations(
    stations: &[RampStation],
    tol: f64,
) -> Result<Vec<Vec<&RampStation>>, MineplanningError> {
    let mut groups: Vec<Vec<&RampStation>> = Vec::new();
    let mut last = None;
    for s in stations.iter().filter(|s| !s.exit) {
        if last != Some(s.ramp) {
            groups.push(Vec::new());
            last = Some(s.ramp);
        }
        let g = groups.last_mut().expect("a group was pushed");
        if let Some(prev) = g.last() {
            let (dl, dr) = (dist(prev.left, s.left), dist(prev.right, s.right));
            if dl <= tol && dr <= tol {
                continue;
            }
            if dl <= tol || dr <= tol {
                return Err(fail(format!(
                    "ramp {} pivots on one road edge at chainage {:.3} m (turning radius below half the road width)",
                    s.ramp, s.chainage
                )));
            }
        }
        g.push(s);
    }
    groups.retain(|g| g.len() >= 2);
    Ok(groups)
}

/// One road edge of a ramp after offset-curve cleanup.
struct Edge {
    pts: Vec<P2>,
    z: Vec<f64>,
    /// Position in `pts` of each station's edge vertex (a trimmed station sits on
    /// the crossing that cut its loop).
    at: Vec<usize>,
}

/// Point where segment `a`-`b` crosses segment `c`-`d`, as the parameter along
/// `a`-`b`, when both parameters lie in [0, 1] and the segments are not parallel.
fn crossing(a: P2, b: P2, c: P2, d: P2) -> Option<f64> {
    line_hit(a, b, c, d)
        .and_then(|(t, u)| ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some(t))
}

/// Road edge through the station points `edge` with its local loops cut out (the
/// local loop removal of an offset polyline). On a tight turn (a station-scale
/// turning radius below half the road width) the inside edge steps back against the
/// centreline `centre`. Where it then crosses its own earlier segment, the loop
/// between the two crossing segments is removed and the crossing becomes an edge
/// vertex, which the stations of the loop share. Crossings are searched over the
/// segments within `reach` of chainage, and the farthest one wins, so nested loops
/// go together. A step back that crosses nothing is a loop closed at the last edge
/// vertex: the station shares that vertex. The first and last stations are always
/// kept. A crossing vertex takes its elevation
/// from the kept stations on either side, linear in length along the trimmed edge.
fn trimmed(edge: &[P2], centre: &[P2], z: &[f64], chainage: &[f64], reach: f64, tol: f64) -> Edge {
    let n = edge.len() - 1;
    let mut pts = vec![edge[0]];
    let mut station: Vec<Option<usize>> = vec![Some(0)];
    let mut at = vec![0usize; n + 1];
    let mut k = 0;
    while k < n {
        let cur = *pts.last().expect("the first station is kept");
        let next = edge[k + 1];
        let len = dist(cur, next);
        let mut cut: Option<(usize, f64)> = None;
        for j in k + 2..n {
            if chainage[j] - chainage[k + 1] > reach {
                break;
            }
            if let Some(t) = crossing(cur, next, edge[j], edge[j + 1])
                && t * len > tol
            {
                cut = Some((j, t));
            }
        }
        match cut {
            Some((j, t)) => {
                pts.push(add(cur, scale(sub(next, cur), t)));
                station.push(None);
                for s in &mut at[k + 1..=j] {
                    *s = pts.len() - 1;
                }
                k = j;
            }
            None if k + 1 < n && dot(sub(next, cur), sub(centre[k + 1], centre[k])) <= 0.0 => {
                at[k + 1] = pts.len() - 1;
                k += 1;
            }
            None => {
                pts.push(next);
                station.push(Some(k + 1));
                at[k + 1] = pts.len() - 1;
                k += 1;
            }
        }
    }
    // Crossing vertices: elevation linear in length between the kept stations.
    let mut zs: Vec<f64> = station
        .iter()
        .map(|s| s.map_or(f64::NAN, |j| z[j]))
        .collect();
    let mut i = 0;
    while i < pts.len() {
        if station[i].is_some() {
            i += 1;
            continue;
        }
        let a = i - 1;
        let b = (i..pts.len())
            .find(|&q| station[q].is_some())
            .expect("the last station is kept");
        let mut run = vec![0.0];
        for q in a..b {
            run.push(run[q - a] + dist(pts[q], pts[q + 1]));
        }
        let total = run[b - a];
        for q in a + 1..b {
            let f = if total > 0.0 { run[q - a] / total } else { 0.5 };
            zs[q] = zs[a] + f * (zs[b] - zs[a]);
        }
        i = b;
    }
    Edge { pts, z: zs, at }
}

fn seg_distance(a: P2, b: P2, c: P2, d: P2) -> f64 {
    let o = |p: P2, q: P2, r: P2| cross(sub(q, p), sub(r, p));
    let (d1, d2, d3, d4) = (o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return 0.0;
    }
    [
        dist_sq(c, closest_on_segment(c, a, b).0),
        dist_sq(d, closest_on_segment(d, a, b).0),
        dist_sq(a, closest_on_segment(a, c, d).0),
        dist_sq(b, closest_on_segment(b, c, d).0),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min)
    .sqrt()
}

fn plan(c: &[[f64; 3]], i: u32) -> P2 {
    let p = c[i as usize];
    [p[0], p[1]]
}

fn tri_area(c: &[[f64; 3]], t: &[u32; 3]) -> f64 {
    0.5 * cross(
        sub(plan(c, t[1]), plan(c, t[0])),
        sub(plan(c, t[2]), plan(c, t[0])),
    )
}

struct Overlay {
    coords: Vec<[f64; 3]>,
    edges: Vec<(u32, u32)>,
    edge_set: FastSet<(u32, u32)>,
    roads: Roads,
    tol: f64,
    near_cand: Vec<u32>,
}

impl Overlay {
    fn edge(&mut self, u: u32, v: u32) {
        if u != v && self.edge_set.insert((u.min(v), u.max(v))) {
            self.edges.push((u, v));
        }
    }

    fn path(&mut self, ids: &[u32], closed: bool) {
        let mut v: Vec<u32> = Vec::with_capacity(ids.len());
        for &i in ids {
            if v.last() != Some(&i) {
                v.push(i);
            }
        }
        if closed {
            while v.len() > 1 && v.first() == v.last() {
                v.pop();
            }
            if v.len() < 3 {
                return;
            }
            for i in 0..v.len() {
                self.edge(v[i], v[(i + 1) % v.len()]);
            }
        } else {
            for w in v.windows(2) {
                self.edge(w[0], w[1]);
            }
        }
    }

    /// A string point: a road vertex when it lies on a road edge, else a new vertex.
    fn point(&mut self, p: P2, near: bool, z: f64) -> u32 {
        let tol = self.tol;
        if near
            && let Some(id) = self.roads.snap(
                p,
                3.0 * tol,
                2.0 * tol,
                &mut self.coords,
                &mut self.near_cand,
            )
        {
            return id;
        }
        self.coords.push([p[0], p[1], z]);
        (self.coords.len() - 1) as u32
    }

    /// End of a string piece next to a dropped piece: always on a road edge.
    fn end(&mut self, p: P2) -> Result<u32, MineplanningError> {
        let tol = self.tol;
        self.roads
            .snap(
                p,
                1e3 * tol,
                2.0 * tol,
                &mut self.coords,
                &mut self.near_cand,
            )
            .ok_or_else(|| {
                fail(format!(
                    "a string piece ends off the ramp road at ({:.3}, {:.3})",
                    p[0], p[1]
                ))
            })
    }

    /// Adds the parts of a closed string at elevation `z` that lie outside every road strip.
    fn string(&mut self, ring: &[P2], z: f64) -> Result<(), MineplanningError> {
        let tol = self.tol;
        let n = ring.len();
        // Split points (with a near-road flag) and whether each piece's segment
        // passes near a road edge.
        let mut pts: Vec<(P2, bool)> = Vec::new();
        let mut near_seg: Vec<bool> = Vec::new();
        let mut cand = Vec::new();
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            let d = sub(b, a);
            let len = norm(d);
            if len == 0.0 {
                continue;
            }
            self.roads.grid.query(a, b, 3.0 * tol, &mut cand);
            let near_a = !cand.is_empty()
                && self
                    .roads
                    .nearest(a, 3.0 * tol, &mut self.near_cand)
                    .is_some();
            let mut ts: Vec<f64> = Vec::new();
            for &s in &cand {
                let (p, q) = (self.roads.a[s as usize], self.roads.b[s as usize]);
                if let Some((t, u)) = line_hit(a, b, p, q) {
                    let le = dist(p, q);
                    let (et, eu) = (tol / len, tol / le);
                    if t > -et && t < 1.0 + et && u > -eu && u < 1.0 + eu {
                        ts.push(t.clamp(0.0, 1.0));
                    }
                }
                for c in [p, q] {
                    let (x, t) = closest_on_segment(c, a, b);
                    if dist_sq(x, c) <= (2.0 * tol) * (2.0 * tol) {
                        ts.push(t);
                    }
                }
            }
            ts.sort_by(f64::total_cmp);
            pts.push((a, near_a));
            near_seg.push(!cand.is_empty());
            let mut last = 0.0;
            for t in ts {
                if (t - last) * len > 2.0 * tol && (1.0 - t) * len > 2.0 * tol {
                    pts.push((add(a, scale(d, t)), true));
                    near_seg.push(true);
                    last = t;
                }
            }
        }
        let m = pts.len();
        if m < 3 {
            return Ok(());
        }
        let mut keep = vec![true; m];
        let mut inside: Option<bool> = None;
        for j in 0..m {
            let (p, np) = pts[j];
            let (q, nq) = pts[(j + 1) % m];
            let mid = scale(add(p, q), 0.5);
            match inside {
                Some(ins) if !near_seg[j] && !np => keep[j] = !ins,
                _ => {
                    let on_edge = np
                        && nq
                        && self
                            .roads
                            .nearest(mid, 3.0 * tol, &mut self.near_cand)
                            .is_some();
                    let ins = self.roads.inside(mid);
                    inside = Some(ins);
                    keep[j] = !on_edge && !ins;
                }
            }
        }
        if keep.iter().all(|&k| k) {
            let ids: Vec<u32> = pts
                .iter()
                .map(|&(p, near)| self.point(p, near, z))
                .collect();
            self.path(&ids, true);
            return Ok(());
        }
        let start = (0..m).find(|&j| !keep[j]).expect("a piece is dropped");
        let mut chain: Vec<u32> = Vec::new();
        for step in 1..=m {
            let j = (start + step) % m;
            if !keep[j] {
                if chain.len() >= 2 {
                    let c = std::mem::take(&mut chain);
                    self.path(&c, false);
                }
                chain.clear();
                continue;
            }
            if chain.is_empty() {
                let id = self.end(pts[j].0)?;
                chain.push(id);
            }
            let nj = (j + 1) % m;
            let id = if keep[nj] {
                self.point(pts[nj].0, pts[nj].1, z)
            } else {
                self.end(pts[nj].0)?
            };
            chain.push(id);
        }
        Ok(())
    }
}

/// Closed, outward-oriented solid of the excavated pit void (see the module notes).
pub fn pit_surface(
    design: &PitDesign,
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), MineplanningError> {
    // Every toe and crest of every bench, in climbing order, as (rings, z, name).
    let mut levels: Vec<(Region, f64, String)> = Vec::new();
    for k in 0..design.n_benches {
        for kind in [StringKind::Toe, StringKind::Crest] {
            let mut of_kind: Vec<_> = design
                .strings
                .iter()
                .filter(|s| s.bench == k && s.kind == kind)
                .collect();
            if of_kind.is_empty() {
                return Err(invalid(format!(
                    "to_surface needs a {} string on bench {k}",
                    kind.as_str()
                )));
            }
            of_kind.sort_by_key(|s| s.ring);
            let z = of_kind[0].elevation;
            let rings = of_kind.iter().map(|s| s.coords.clone()).collect();
            levels.push((rings, z, format!("bench {k} {}", kind.as_str())));
        }
    }
    for w in levels.windows(2) {
        let (lo, hi) = (&w[0], &w[1]);
        let outside = region_area(&boolean(
            &lo.0,
            &hi.0,
            BoolOp::Difference,
            FillRule::NonZero,
        ));
        let (aa, ab) = (region_area(&lo.0), region_area(&hi.0));
        if outside > 1e-9 * aa.max(1.0) || ab - aa <= 1e-9 * ab.max(1.0) {
            return Err(fail(format!(
                "the {} strings are not strictly inside the {} strings",
                lo.2, hi.2
            )));
        }
    }
    let top = levels.last().expect("a design has benches");
    let (top_region, z_top) = (top.0.clone(), top.1);
    let bb = bbox_of_pts(
        levels
            .iter()
            .flat_map(|(rings, _, _)| rings.iter().flatten().copied())
            .chain(
                design
                    .ramp
                    .iter()
                    .filter(|s| !s.exit)
                    .flat_map(|s| [s.left, s.right]),
            ),
    )
    .expect("a pit surface has vertices");
    let extent = (bb[2] - bb[0]).max(bb[3] - bb[1]).max(1.0);
    // Strings and road edges closer than this are taken to coincide (the boolean
    // kernel snaps strings to about 1e-8 of the extent).
    let tol = 1e-6 * extent;

    // Road loops: right edge forward, end cross-section, left edge back, start
    // cross-section (swapped when that runs clockwise).
    let mut coords: Vec<[f64; 3]> = Vec::new();
    let mut roads = Roads {
        a: Vec::new(),
        b: Vec::new(),
        za: Vec::new(),
        zb: Vec::new(),
        ia: Vec::new(),
        ib: Vec::new(),
        inserted: Vec::new(),
        loops: Vec::new(),
        rings: Vec::new(),
        boxes: Vec::new(),
        grid: Grid::new(bb, extent / 64.0),
    };
    let groups = road_stations(&design.ramp, tol)?;
    let mut total_len = 0.0;
    // Per ramp: the trimmed right and left edges (right runs counter-clockwise).
    let mut sides: Vec<(Edge, Edge)> = Vec::new();
    for g in &groups {
        let mut right: Vec<P2> = g.iter().map(|s| s.right).collect();
        let mut left: Vec<P2> = g.iter().map(|s| s.left).collect();
        let z: Vec<f64> = g.iter().map(|s| s.p[2]).collect();
        let chainage: Vec<f64> = g.iter().map(|s| s.chainage).collect();
        let c: Vec<P2> = g.iter().map(|s| [s.p[0], s.p[1]]).collect();
        let ring =
            |r: &[P2], l: &[P2]| -> Ring { r.iter().chain(l.iter().rev()).copied().collect() };
        if signed_area(&ring(&right, &left)) < 0.0 {
            std::mem::swap(&mut right, &mut left);
        }
        let reach = std::f64::consts::PI * g.iter().map(|s| s.width).fold(0.0, f64::max);
        let er = trimmed(&right, &c, &z, &chainage, reach, tol);
        let el = trimmed(&left, &c, &z, &chainage, reach, tol);
        let base = coords.len() as u32;
        for (p, &h) in er.pts.iter().zip(&er.z) {
            coords.push([p[0], p[1], h]);
        }
        for (p, &h) in el.pts.iter().zip(&el.z).rev() {
            coords.push([p[0], p[1], h]);
        }
        let m = er.pts.len() + el.pts.len();
        let first = roads.a.len();
        for i in 0..m {
            let (u, v) = (base + i as u32, base + ((i + 1) % m) as u32);
            let (pu, pv) = (coords[u as usize], coords[v as usize]);
            roads.a.push([pu[0], pu[1]]);
            roads.b.push([pv[0], pv[1]]);
            roads.za.push(pu[2]);
            roads.zb.push(pv[2]);
            roads.ia.push(u);
            roads.ib.push(v);
            roads.inserted.push(Vec::new());
            total_len += dist([pu[0], pu[1]], [pv[0], pv[1]]);
        }
        roads.loops.push((first, m));
        let r: Ring = er.pts.iter().chain(el.pts.iter().rev()).copied().collect();
        let b = bbox_of_pts(r.iter().copied()).expect("a road ring is non-empty");
        roads.rings.push(r);
        roads.boxes.push(b);
        sides.push((er, el));
    }
    if !roads.a.is_empty() {
        roads.grid = Grid::new(
            bb,
            (4.0 * total_len / roads.a.len() as f64).max(extent / 2048.0),
        );
        for s in 0..roads.a.len() {
            let (a, b) = (roads.a[s], roads.b[s]);
            roads.grid.insert(s as u32, a, b, 3.0 * tol);
        }
        // The road loops must be simple and apart from each other.
        let mut cand = Vec::new();
        for s in 0..roads.a.len() {
            roads.grid.query(roads.a[s], roads.b[s], 0.0, &mut cand);
            for &c in &cand {
                let c = c as usize;
                if c <= s {
                    continue;
                }
                let shared = [roads.ia[s], roads.ib[s]]
                    .iter()
                    .any(|v| *v == roads.ia[c] || *v == roads.ib[c]);
                if shared {
                    continue;
                }
                if seg_distance(roads.a[s], roads.b[s], roads.a[c], roads.b[c]) <= 1e-9 * extent {
                    let p = roads.a[s];
                    return Err(fail(format!(
                        "the ramp road overlaps itself or another ramp in plan near ({:.3}, {:.3})",
                        p[0], p[1]
                    )));
                }
            }
        }
    }

    let mut ov = Overlay {
        coords,
        edges: Vec::new(),
        edge_set: FastSet::with_hasher(FastBuildHasher),
        roads,
        tol,
        near_cand: Vec::new(),
    };
    for (rings, z, _) in &levels {
        for ring in rings {
            ov.string(ring, *z)?;
        }
    }
    // Road boundary edges, with the vertices the strings added, and the directed
    // (counter-clockwise) edges whose left side is the road.
    let mut road_dir: FastSet<(u32, u32)> = FastSet::with_hasher(FastBuildHasher);
    let mut ladders: Vec<Vec<Vec<u32>>> = Vec::new();
    for li in 0..ov.roads.loops.len() {
        let (first, m) = ov.roads.loops[li];
        let chains: Vec<Vec<u32>> = (0..m).map(|i| ov.roads.chain(first + i)).collect();
        let seq: Vec<u32> = chains.iter().flatten().copied().collect();
        for i in 0..seq.len() {
            let (u, v) = (seq[i], seq[(i + 1) % seq.len()]);
            road_dir.insert((u, v));
            ov.edge(u, v);
        }
        ladders.push(chains);
    }
    let Overlay {
        mut coords, edges, ..
    } = ov;

    // Faces of the planar graph: walk each half-edge with its face on the left.
    let nv = coords.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for &(u, v) in &edges {
        adj[u as usize].push(v);
        adj[v as usize].push(u);
    }
    let mut pos: FastMap<(u32, u32), usize> =
        FastMap::with_capacity_and_hasher(2 * edges.len(), FastBuildHasher);
    for u in 0..nv {
        let pu = plan(&coords, u as u32);
        let ang = |v: &u32| angle_about(pu, plan(&coords, *v));
        let mut nb = std::mem::take(&mut adj[u]);
        nb.sort_by(|x, y| ang(x).total_cmp(&ang(y)).then(x.cmp(y)));
        for w in nb.windows(2) {
            if ang(&w[0]) == ang(&w[1]) {
                return Err(fail(format!(
                    "two surface edges overlap at ({:.3}, {:.3})",
                    pu[0], pu[1]
                )));
            }
        }
        for (i, &v) in nb.iter().enumerate() {
            pos.insert((u as u32, v), i);
        }
        adj[u] = nb;
    }
    let mut off = vec![0usize; nv + 1];
    for u in 0..nv {
        off[u + 1] = off[u] + adj[u].len();
    }
    let mut seen = vec![false; off[nv]];
    let mut cycles: Vec<Vec<u32>> = Vec::new();
    for u in 0..nv {
        for i0 in 0..adj[u].len() {
            if seen[off[u] + i0] {
                continue;
            }
            let mut cyc = Vec::new();
            let (mut a, mut i) = (u, i0);
            loop {
                seen[off[a] + i] = true;
                cyc.push(a as u32);
                let b = adj[a][i] as usize;
                let len = adj[b].len();
                let r = pos[&(b as u32, a as u32)];
                (a, i) = (b, (r + len - 1) % len);
                if a == u && i == i0 {
                    break;
                }
            }
            cycles.push(cyc);
        }
    }
    // Connected components (a hole belongs to a face of another component).
    let mut uf = UnionFind::new(nv);
    for &(u, v) in &edges {
        uf.union(u as usize, v as usize);
    }
    let ring_of = |c: &[u32]| -> Ring { c.iter().map(|&i| plan(&coords, i)).collect() };
    let mut outer: Vec<(usize, Ring, f64, bool)> = Vec::new();
    let mut holes: Vec<(usize, Ring)> = Vec::new();
    for (ci, c) in cycles.iter().enumerate() {
        let r = ring_of(c);
        let a = signed_area(&r);
        if a > 0.0 {
            let road = road_dir.contains(&(c[0], c[1 % c.len()]));
            outer.push((ci, r, a, road));
        } else if a < 0.0 {
            holes.push((ci, r));
        } else {
            return Err(fail(format!(
                "a surface edge dangles at ({:.3}, {:.3})",
                plan(&coords, c[0])[0],
                plan(&coords, c[0])[1]
            )));
        }
    }
    let comp: Vec<usize> = (0..nv).map(|v| uf.root(v)).collect();
    let outer_info: Vec<(&Ring, f64)> = outer.iter().map(|(_, r, a, _)| (r, *a)).collect();
    let hole_rings: Vec<&Ring> = holes.iter().map(|(_, r)| r).collect();
    let mut owned: Vec<Vec<usize>> = vec![Vec::new(); outer.len()];
    for (hi, host) in assign_holes_to_outers(&outer_info, &hole_rings, |oi, hi| {
        comp[cycles[outer[oi].0][0] as usize] != comp[cycles[holes[hi].0][0] as usize]
    })
    .into_iter()
    .enumerate()
    {
        if let Some(o) = host {
            owned[o].push(hi);
        }
    }
    let mut surface: Vec<[u32; 3]> = Vec::new();
    let mut road_area = 0.0;
    let face_tasks: Vec<usize> = outer
        .iter()
        .enumerate()
        .filter_map(|(oi, (_, _, area, road))| {
            if *road {
                road_area += area;
                None
            } else {
                Some(oi)
            }
        })
        .collect();
    let triangulate_face = |oi: usize| -> Result<Option<Vec<[u32; 3]>>, MineplanningError> {
        let (ci, ring, area, _) = &outer[oi];
        let mut rings = Vec::with_capacity(1 + owned[oi].len());
        rings.push((cycles[*ci].clone(), ring.clone()));
        let mut want = *area;
        for &h in &owned[oi] {
            let (hc, hr) = &holes[h];
            want += signed_area(hr);
            rings.push((cycles[*hc].clone(), hr.clone()));
        }
        let p0 = ring[0];
        let tris = cdt::triangulate(&rings)
            .map_err(|e| fail(format!("face at ({:.3}, {:.3}): {e}", p0[0], p0[1])))?;
        let got: f64 = tris.iter().map(|t| tri_area(&coords, t)).sum();
        if (got - want).abs() > 1e-7 * want.abs().max(1.0) {
            return Err(fail(format!(
                "the face at ({:.3}, {:.3}) triangulates to {got:.6} m2 of {want:.6} m2",
                p0[0], p0[1]
            )));
        }
        let Some(big) = tris
            .iter()
            .max_by(|x, y| tri_area(&coords, x).total_cmp(&tri_area(&coords, y)))
        else {
            return Ok(None);
        };
        let c = big.iter().fold([0.0, 0.0], |s, &i| {
            add(s, scale(plan(&coords, i), 1.0 / 3.0))
        });
        Ok(contains(&top_region, c).then_some(tris))
    };
    let face_results: Vec<Result<Option<Vec<[u32; 3]>>, MineplanningError>> =
        if face_tasks.len() > 1 {
            face_tasks
                .par_iter()
                .map(|&oi| triangulate_face(oi))
                .collect()
        } else {
            face_tasks.iter().map(|&oi| triangulate_face(oi)).collect()
        };
    for res in face_results {
        if let Some(tris) = res? {
            surface.extend(tris);
        }
    }
    // The road: one ring per station interval, through the vertices strings added.
    let mut ladder_area = 0.0;
    for (li, chains) in ladders.iter().enumerate() {
        let (er, el) = &sides[li];
        let (nr, nl) = (er.pts.len(), el.pts.len());
        let n = er.at.len() - 1;
        // Loop positions of each station's right and left edge vertex (the left edge
        // runs backward along the loop).
        let at_r = |j: usize| er.at[j];
        let at_l = |j: usize| nl - 1 - el.at[j];
        let triangulate_rung = |f0: usize| -> Result<(f64, Vec<[u32; 3]>), MineplanningError> {
            let f1 = f0 + 1;
            let mut ids: Vec<u32> = Vec::new();
            for ch in &chains[at_r(f0)..at_r(f1)] {
                ids.extend_from_slice(ch);
            }
            ids.push(chains[at_r(f1)][0]);
            if f1 == n {
                ids.extend_from_slice(&chains[nr - 1][1..]);
            }
            for ch in &chains[nr + at_l(f1)..nr + at_l(f0)] {
                ids.extend_from_slice(ch);
            }
            ids.push(chains[nr + at_l(f0)][0]);
            if f0 == 0 {
                ids.extend_from_slice(&chains[nr + nl - 1][1..]);
            }
            // Both edges trimmed to their crossings: the interval is a single rung.
            if ids.len() < 3 {
                return Ok((0.0, Vec::new()));
            }
            let pts: Ring = ids.iter().map(|&i| plan(&coords, i)).collect();
            let tris = cdt::triangulate(&[(ids, pts)]).map_err(|e| {
                fail(format!(
                    "ramp road {li} folds between stations {f0} and {f1}: {e}"
                ))
            })?;
            let area = tris.iter().map(|t| tri_area(&coords, t)).sum::<f64>();
            Ok((area, tris))
        };
        let rung_results: Vec<Result<(f64, Vec<[u32; 3]>), MineplanningError>> = if n >= 32 {
            (0..n).into_par_iter().map(triangulate_rung).collect()
        } else {
            (0..n).map(triangulate_rung).collect()
        };
        for res in rung_results {
            let (area, tris) = res?;
            ladder_area += area;
            surface.extend(tris);
        }
    }
    if (ladder_area - road_area).abs() > 1e-9 * road_area.max(1.0) {
        return Err(fail(format!(
            "the road stations cover {ladder_area:.6} m2 of a {road_area:.6} m2 road"
        )));
    }
    let want = region_area(&top_region);
    let got: f64 = surface.iter().map(|t| tri_area(&coords, t)).sum();
    if (got - want).abs() > 1e-7 * want.max(1.0) + 8.0 * tol * total_len.max(extent) {
        return Err(fail(format!(
            "the surface covers {got:.6} m2 of the {want:.6} m2 top crest region"
        )));
    }

    // Faces flat in the cap plane bound no volume with the cap above them: drop them
    // and cap the rest. Walls face down and out.
    let ztol = 1e-9 * design.bench_height.max(1.0);
    let at_top = |i: u32, c: &[[f64; 3]]| c[i as usize][2] >= z_top - ztol;
    let mut tris: Vec<[u32; 3]> = surface
        .into_iter()
        .filter(|t| !t.iter().all(|&i| at_top(i, &coords)))
        .map(|t| [t[0], t[2], t[1]])
        .collect();
    let directed = directed_edges(&tris, "the pit surface is not a manifold")?;
    // Rim: the surface boundary, raised to the cap by vertical cut walls where the
    // road runs below it.
    let mut twin: FastMap<u32, u32> = FastMap::with_hasher(FastBuildHasher);
    let mut next: FastMap<u32, u32> = FastMap::with_hasher(FastBuildHasher);
    let mut walls: Vec<[u32; 3]> = Vec::new();
    let mut starts: Vec<u32> = Vec::new();
    for t in &tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if directed.contains(&(b, a)) {
                continue;
            }
            let mut lift = |v: u32, coords: &mut Vec<[f64; 3]>| -> u32 {
                if at_top(v, coords) {
                    return v;
                }
                *twin.entry(v).or_insert_with(|| {
                    let p = coords[v as usize];
                    coords.push([p[0], p[1], z_top]);
                    (coords.len() - 1) as u32
                })
            };
            let (a2, b2) = (lift(a, &mut coords), lift(b, &mut coords));
            if a2 != a {
                walls.push([b, a, a2]);
            }
            if b2 != b {
                walls.push([b, a2, b2]);
            }
            if next.insert(b2, a2).is_some() {
                return Err(fail(format!("the cap boundary pinches at vertex {b2}")));
            }
            starts.push(b2);
        }
    }
    starts.sort_unstable();
    let cap_rings: Vec<(Vec<u32>, Ring)> = trace_boundary_loops(&starts, &next, true)
        .map_err(|e| fail(format!("the cap {e}")))?
        .into_iter()
        .map(|ids| {
            let pts = ids.iter().map(|&i| plan(&coords, i)).collect();
            (ids, pts)
        })
        .collect();
    let cap = cdt::triangulate(&cap_rings).map_err(|e| fail(format!("cap: {e}")))?;
    let cap_area: f64 = cap.iter().map(|t| tri_area(&coords, t)).sum();
    let floor_area: f64 = -tris.iter().map(|t| tri_area(&coords, t)).sum::<f64>();
    if (cap_area - floor_area).abs() > 1e-7 * floor_area.max(1.0) {
        return Err(fail(format!(
            "cap: the triangulation covers {cap_area:.6} m2 of a {floor_area:.6} m2 region"
        )));
    }
    tris.extend(walls);
    tris.extend(cap);
    // Every directed edge once, with its reverse: a closed oriented 2-manifold.
    let all = directed_edges(&tris, "the pit solid repeats a directed edge")?;
    if let Some((a, b)) = all.iter().find(|(a, b)| !all.contains(&(*b, *a))) {
        return Err(fail(format!("the pit solid is open along edge {a} to {b}")));
    }
    // Keep only the vertices the triangles use.
    let mut map = vec![u32::MAX; coords.len()];
    let mut out: Vec<[f64; 3]> = Vec::new();
    for t in tris.iter_mut() {
        for v in t.iter_mut() {
            if map[*v as usize] == u32::MAX {
                map[*v as usize] = out.len() as u32;
                out.push(coords[*v as usize]);
            }
            *v = map[*v as usize];
        }
    }
    Ok((out, tris))
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::pit_design::{PitDesignParams, RampRule, design_pit, pit_void};
    use crate::topo::Topography;
    use mineplanning_core::{AzimuthInterp, BlockGrid, SlopeSectorRow, SlopeSectorTable};

    /// The seeded cone shell of the Python M7 acceptance tests, with one spiral ramp.
    fn cone_pit(exit: [f64; 3], topography: Option<Topography>) -> PitDesign {
        let (nx, ny, nz) = (40u32, 40u32, 6u32);
        let grid = BlockGrid::regular(
            [0.0; 3],
            [10.0; 3],
            [nx, ny, nz],
            [0.0; 3],
            None,
            Some("m".into()),
        )
        .unwrap();
        let n = grid.n_blocks();
        let shell: Vec<bool> = (0..n)
            .map(|node| {
                let (i, j, k) = grid.ijk_of_node(node);
                let (cx, cy) = ((i as f64 + 0.5) * 10.0, (j as f64 + 0.5) * 10.0);
                (cx - 200.0).hypot(cy - 200.0) < 50.0 + 18.0 * k as f64
            })
            .collect();
        let slopes = SlopeSectorTable::new(
            vec![SlopeSectorRow {
                domain: 1,
                azimuth_deg: 0.0,
                face_angle_deg: 70.0,
                bench_height_m: 10.0,
                berm_width_m: 6.0,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            }],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let ramp = RampRule {
            exit_point: exit,
            exit_azimuth_deg: 0.0,
            width_m: 20.0,
            max_gradient: 0.10,
            clockwise: false,
            single_lane_width_m: None,
            single_lane_benches: 0,
            min_turn_radius_m: 15.0,
            switchback_radius_m: 25.0,
            switchback_graded: false,
            switchback_azimuths_deg: Vec::new(),
        };
        let params = PitDesignParams {
            min_floor_width_m: 30.0,
            smoothing_radius_m: 20.0,
            arc_step_deg: 5.0,
            ramps: vec![ramp],
            topography,
        };
        design_pit(&grid, &vec![1; n], &shell, &slopes, &params, &[], &[], None).unwrap()
    }

    /// Every directed edge once with its reverse, one fan cycle around every vertex,
    /// every vertex used, and V - E + F = 2.
    fn assert_sphere(coords: &[[f64; 3]], tris: &[[u32; 3]]) {
        let mut next: HashMap<(u32, u32), u32> = HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                assert!(next.insert((a, b), c).is_none(), "edge {a}-{b} repeats");
            }
        }
        for &(a, b) in next.keys() {
            assert!(next.contains_key(&(b, a)), "edge {a}-{b} is open");
        }
        // Fan around a: from b the face (a, b, c) leads to the face holding (a, c).
        let mut around: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(a, b) in next.keys() {
            around.entry(a).or_default().push(b);
        }
        assert_eq!(around.len(), coords.len(), "unused vertices");
        for (&a, nb) in &around {
            let start = nb[0];
            let (mut b, mut steps) = (next[&(a, start)], 1);
            while b != start {
                b = next[&(a, b)];
                steps += 1;
                assert!(steps <= nb.len(), "vertex {a} has more than one fan");
            }
            assert_eq!(steps, nb.len(), "vertex {a} has more than one fan");
        }
        let (v, f) = (coords.len() as i64, tris.len() as i64);
        assert_eq!(v - 3 * f / 2 + f, 2);
    }

    /// Mesh vertices on the plan segment a-b in order, on the straight grade from `za`
    /// to `zb`, each consecutive pair a mesh edge.
    fn assert_chain(
        coords: &[[f64; 3]],
        edges: &HashSet<(u32, u32)>,
        (a, za): (P2, f64),
        (b, zb): (P2, f64),
        tol: f64,
    ) {
        let d = sub(b, a);
        let mut on: Vec<(f64, u32)> = Vec::new();
        for (i, p) in coords.iter().enumerate() {
            let q = [p[0], p[1]];
            let t = dot(sub(q, a), d) / dot(d, d);
            if !(-1e-9..=1.0 + 1e-9).contains(&t) || dist(q, add(a, scale(d, t))) > tol {
                continue;
            }
            // A road edge on the rim also carries the cut wall's twins at the cap.
            if (p[2] - (za + t.clamp(0.0, 1.0) * (zb - za))).abs() <= 1e-9 {
                on.push((t, i as u32));
            }
        }
        on.sort_by(|x, y| x.0.total_cmp(&y.0));
        assert!(on.len() >= 2, "segment {a:?} to {b:?} is not in the mesh");
        assert!(dist(plan(coords, on[0].1), a) <= 1e-9);
        assert!(dist(plan(coords, on[on.len() - 1].1), b) <= 1e-9);
        for w in on.windows(2) {
            let (u, v) = (w[0].1, w[1].1);
            assert!(
                edges.contains(&(u.min(v), u.max(v))),
                "segment {a:?} to {b:?} misses mesh edge {u}-{v}"
            );
        }
    }

    #[test]
    fn spiral_road_edges_and_rungs_are_mesh_edges_of_a_closed_sphere() {
        let pit = cone_pit([200.0, 380.0, 60.0], None);
        let (coords, tris) = pit_surface(&pit).unwrap();
        assert_sphere(&coords, &tris);
        let mut edges: HashSet<(u32, u32)> = HashSet::new();
        for t in &tris {
            for k in 0..3 {
                let (u, v) = (t[k], t[(k + 1) % 3]);
                edges.insert((u.min(v), u.max(v)));
            }
        }
        let (lo, hi) = coords.iter().fold(
            ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
            |(lo, hi), p| {
                (
                    [lo[0].min(p[0]), lo[1].min(p[1])],
                    [hi[0].max(p[0]), hi[1].max(p[1])],
                )
            },
        );
        let tol = 1e-6 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
        let groups = road_stations(&pit.ramp, 1e-9).unwrap();
        assert_eq!(groups.len(), 1);
        let g = &groups[0];
        let z: Vec<f64> = g.iter().map(|s| s.p[2]).collect();
        let ch: Vec<f64> = g.iter().map(|s| s.chainage).collect();
        let c: Vec<P2> = g.iter().map(|s| [s.p[0], s.p[1]]).collect();
        let reach = std::f64::consts::PI * 20.0;
        let (mut segments, mut crossings) = (0, 0);
        let mut sides = Vec::new();
        for pts in [
            g.iter().map(|s| s.left).collect::<Vec<P2>>(),
            g.iter().map(|s| s.right).collect(),
        ] {
            let e = trimmed(&pts, &c, &z, &ch, reach, tol);
            assert_eq!(e.at.len(), g.len());
            crossings +=
                e.z.iter()
                    .zip(&e.pts)
                    .filter(|(_, p)| !pts.contains(p))
                    .count();
            for i in 0..e.pts.len() - 1 {
                assert_chain(
                    &coords,
                    &edges,
                    (e.pts[i], e.z[i]),
                    (e.pts[i + 1], e.z[i + 1]),
                    tol,
                );
                segments += 1;
            }
            sides.push(e);
        }
        assert!(segments > 1000 && crossings >= 1, "{segments} {crossings}");
        let (l, r) = (&sides[0], &sides[1]);
        for j in 0..g.len() {
            let (a, b) = (l.at[j], r.at[j]);
            if l.pts[a] == g[j].left && r.pts[b] == g[j].right {
                assert_eq!((l.z[a], r.z[b]), (z[j], z[j]));
            }
            assert_chain(&coords, &edges, (l.pts[a], l.z[a]), (r.pts[b], r.z[b]), tol);
        }
    }

    #[test]
    fn a_loop_of_the_edge_is_cut_at_its_crossing() {
        // Station 2 steps back across the segment from station 0 to 1, and station 4
        // steps back without crossing anything.
        let edge = [
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [0.5, 0.9],
            [3.0, 2.0],
            [4.0, 2.0],
        ];
        let centre: Vec<P2> = (0..7).map(|i| [i as f64, i as f64]).collect();
        let z: Vec<f64> = (0..7).map(|i| i as f64).collect();
        let e = trimmed(&edge, &centre, &z, &z, 100.0, 1e-9);
        let x = [1.0, 0.0];
        assert_eq!(e.pts[1], x);
        // Stations 1 and 2 sit on the crossing, station 4 on station 3's vertex.
        assert_eq!(e.at, vec![0, 1, 1, 2, 2, 3, 4]);
        assert_eq!(e.pts.len(), 5);
        // The crossing takes z linear in length between stations 0 and 3.
        let (l0, l1) = (dist(edge[0], x), dist(x, edge[3]));
        assert!((e.z[1] - 3.0 * l0 / (l0 + l1)).abs() < 1e-12);
        assert_eq!(e.z[2], 3.0);
    }

    #[test]
    fn flat_ground_at_the_last_station_gives_a_strict_closed_void() {
        // Ground at the elevation where the road reaches the surface.
        let v = vec![
            [-100.0, -100.0, 35.0],
            [500.0, -100.0, 35.0],
            [-100.0, 500.0, 35.0],
            [500.0, 500.0, 35.0],
        ];
        let topo = Topography::new(v, vec![[0, 1, 3], [0, 3, 2]]).unwrap();
        let pit = cone_pit([200.0, 390.0, 35.0], Some(topo));
        let void = pit_void(&pit).unwrap();
        assert_sphere(&void.coords, &void.triangles);
        // The split sheets share positions but not vertices.
        let mut seen: HashSet<[u64; 3]> = HashSet::new();
        let repeats = void
            .coords
            .iter()
            .filter(|p| !seen.insert(p.map(f64::to_bits)))
            .count();
        assert!(repeats >= 1);
    }
}
