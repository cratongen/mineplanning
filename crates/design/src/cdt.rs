//! Constrained Delaunay triangulation of plan regions bounded by closed rings.
//!
//! Each polygon (one outer ring and the holes inside it) is first triangulated by
//! ear clipping with hole bridges (after the Mapbox earcut algorithm), then every
//! edge that is not a ring segment is flipped (Lawson) until each one is locally
//! Delaunay. The result is the constrained Delaunay triangulation of the ring
//! segments. No vertex is added or removed, so regions that share a ring share its
//! vertices and the triangles of neighbouring regions meet edge to edge.

use crate::geom2d::{P2, Ring, bbox_contains, cross, signed_area, sub};
use crate::util::{FastBuildHasher, FastMap, assign_holes_to_outers};

#[derive(Clone, Copy, Debug)]
struct Node {
    i: usize,
    p: P2,
    prev: usize,
    next: usize,
}

struct List {
    n: Vec<Node>,
}

/// Earcut's orientation measure: negative for a counter-clockwise (convex) turn.
/// Computed as `-cross(q - p, r - p)` so its sign matches `folded([p, q, r])` bit for bit.
fn area(p: &Node, q: &Node, r: &Node) -> f64 {
    -cross(sub(q.p, p.p), sub(r.p, p.p))
}

/// Rounding-noise floor for a triangle `(a, b, c)`: ears whose positive cross product
/// sits below this bound are nearly collinear (e.g. a vertex snapped onto a straight
/// road edge with 1-ULP drift) and are deferred so well-shaped ears clip first.
fn sliver_tol(a: P2, b: P2, c: P2) -> f64 {
    let ac = sub(c, a);
    let ac_len = ac[0].hypot(ac[1]);
    let scale = a[0]
        .abs()
        .max(a[1].abs())
        .max(b[0].abs())
        .max(b[1].abs())
        .max(c[0].abs())
        .max(c[1].abs())
        .max(1.0);
    256.0 * f64::EPSILON * ac_len * scale.max(ac_len)
}

fn equals(p: &Node, q: &Node) -> bool {
    p.p == q.p
}

fn point_in_triangle(a: P2, b: P2, c: P2, p: P2) -> bool {
    cross(sub(c, p), sub(a, p)) >= 0.0
        && cross(sub(a, p), sub(b, p)) >= 0.0
        && cross(sub(b, p), sub(c, p)) >= 0.0
}

fn sign(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn on_segment(p: &Node, q: &Node, r: &Node) -> bool {
    bbox_contains(
        &[
            p.p[0].min(r.p[0]),
            p.p[1].min(r.p[1]),
            p.p[0].max(r.p[0]),
            p.p[1].max(r.p[1]),
        ],
        q.p,
    )
}

fn intersects(p1: &Node, q1: &Node, p2: &Node, q2: &Node) -> bool {
    let o1 = sign(area(p1, q1, p2));
    let o2 = sign(area(p1, q1, q2));
    let o3 = sign(area(p2, q2, p1));
    let o4 = sign(area(p2, q2, q1));
    (o1 != o2 && o3 != o4)
        || (o1 == 0 && on_segment(p1, p2, q1))
        || (o2 == 0 && on_segment(p1, q2, q1))
        || (o3 == 0 && on_segment(p2, p1, q2))
        || (o4 == 0 && on_segment(p2, q1, q2))
}

impl List {
    fn insert(&mut self, i: usize, p: P2, last: Option<usize>) -> usize {
        let k = self.n.len();
        let mut node = Node {
            i,
            p,
            prev: k,
            next: k,
        };
        if let Some(l) = last {
            node.next = self.n[l].next;
            node.prev = l;
            let ln = self.n[l].next;
            self.n.push(node);
            self.n[ln].prev = k;
            self.n[l].next = k;
        } else {
            self.n.push(node);
        }
        k
    }

    fn remove(&mut self, p: usize) {
        let (pr, nx) = (self.n[p].prev, self.n[p].next);
        self.n[nx].prev = pr;
        self.n[pr].next = nx;
    }

    fn ring(&mut self, pts: &[P2], ids: &[usize], ccw: bool) -> Option<usize> {
        let forward = ccw == (signed_area(pts) > 0.0);
        let mut last = None;
        if forward {
            for (k, &p) in pts.iter().enumerate() {
                last = Some(self.insert(ids[k], p, last));
            }
        } else {
            for k in (0..pts.len()).rev() {
                last = Some(self.insert(ids[k], pts[k], last));
            }
        }
        let l = last?;
        let nx = self.n[l].next;
        if equals(&self.n[l], &self.n[nx]) && nx != l {
            self.remove(l);
            return Some(nx);
        }
        Some(l)
    }

    fn a(&self, p: usize, q: usize, r: usize) -> f64 {
        area(&self.n[p], &self.n[q], &self.n[r])
    }

    /// Drops coincident and collinear vertices; collinear ring vertices are put back
    /// by splitting the triangle on their edge after clipping.
    fn filter(&mut self, start: usize) -> usize {
        let mut p = start;
        let mut end = start;
        loop {
            let nx = self.n[p].next;
            if nx != p && (equals(&self.n[p], &self.n[nx]) || self.a(self.n[p].prev, p, nx) == 0.0)
            {
                self.remove(p);
                p = self.n[p].prev;
                end = p;
                if p == self.n[p].next {
                    return p;
                }
                continue;
            }
            p = nx;
            if p == end {
                return end;
            }
        }
    }

    fn is_ear(&self, ear: usize, skip_slivers: bool) -> bool {
        let (a, b, c) = (self.n[ear].prev, ear, self.n[ear].next);
        let ar = self.a(a, b, c);
        if ar >= 0.0 {
            return false;
        }
        let (na, nb, nc) = (self.n[a], self.n[b], self.n[c]);
        if skip_slivers && -ar <= sliver_tol(na.p, nb.p, nc.p) {
            return false;
        }
        let min_x = na.p[0].min(nb.p[0]).min(nc.p[0]);
        let min_y = na.p[1].min(nb.p[1]).min(nc.p[1]);
        let max_x = na.p[0].max(nb.p[0]).max(nc.p[0]);
        let max_y = na.p[1].max(nb.p[1]).max(nc.p[1]);
        let mut p = nc.next;
        while p != a {
            let np = self.n[p];
            if np.p[0] >= min_x
                && np.p[0] <= max_x
                && np.p[1] >= min_y
                && np.p[1] <= max_y
                && !(equals(&np, &na) || equals(&np, &nb) || equals(&np, &nc))
                && point_in_triangle(na.p, nb.p, nc.p, np.p)
                && self.a(np.prev, p, np.next) >= 0.0
            {
                return false;
            }
            p = np.next;
        }
        true
    }

    fn locally_inside(&self, a: usize, b: usize) -> bool {
        let na = self.n[a];
        if self.a(na.prev, a, na.next) < 0.0 {
            self.a(a, b, na.next) >= 0.0 && self.a(a, na.prev, b) >= 0.0
        } else {
            self.a(a, b, na.prev) < 0.0 || self.a(a, na.next, b) < 0.0
        }
    }

    fn middle_inside(&self, a: usize, b: usize) -> bool {
        let (px, py) = (
            0.5 * (self.n[a].p[0] + self.n[b].p[0]),
            0.5 * (self.n[a].p[1] + self.n[b].p[1]),
        );
        let mut p = a;
        let mut inside = false;
        loop {
            let (np, nn) = (self.n[p], self.n[self.n[p].next]);
            if (np.p[1] > py) != (nn.p[1] > py)
                && nn.p[1] != np.p[1]
                && px < (nn.p[0] - np.p[0]) * (py - np.p[1]) / (nn.p[1] - np.p[1]) + np.p[0]
            {
                inside = !inside;
            }
            p = np.next;
            if p == a {
                return inside;
            }
        }
    }

    fn intersects_polygon(&self, a: usize, b: usize) -> bool {
        let (na, nb) = (&self.n[a], &self.n[b]);
        let (ia, ib) = (na.i, nb.i);
        let min_x = na.p[0].min(nb.p[0]);
        let max_x = na.p[0].max(nb.p[0]);
        let min_y = na.p[1].min(nb.p[1]);
        let max_y = na.p[1].max(nb.p[1]);
        let mut p = a;
        loop {
            let nx = self.n[p].next;
            let (np, nn) = (&self.n[p], &self.n[nx]);
            let (ip, inx) = (np.i, nn.i);
            if ip != ia
                && inx != ia
                && ip != ib
                && inx != ib
                && np.p[0].max(nn.p[0]) >= min_x
                && np.p[0].min(nn.p[0]) <= max_x
                && np.p[1].max(nn.p[1]) >= min_y
                && np.p[1].min(nn.p[1]) <= max_y
                && intersects(np, nn, na, nb)
            {
                return true;
            }
            p = nx;
            if p == a {
                return false;
            }
        }
    }

    fn valid_diagonal(&self, a: usize, b: usize) -> bool {
        let (na, nb) = (self.n[a], self.n[b]);
        self.n[na.next].i != nb.i
            && self.n[na.prev].i != nb.i
            && !self.intersects_polygon(a, b)
            && ((self.locally_inside(a, b)
                && self.locally_inside(b, a)
                && self.middle_inside(a, b)
                && (self.a(na.prev, a, nb.prev) != 0.0 || self.a(a, nb.prev, b) != 0.0))
                || (equals(&na, &nb)
                    && self.a(na.prev, a, na.next) > 0.0
                    && self.a(nb.prev, b, nb.next) > 0.0))
    }

    /// Links `a` to `b` by a bridge, splitting the list; returns the copy of `b`.
    fn split(&mut self, a: usize, b: usize) -> usize {
        let (na, nb) = (self.n[a], self.n[b]);
        let a2 = self.n.len();
        self.n.push(Node {
            prev: a2,
            next: a2,
            ..na
        });
        let b2 = self.n.len();
        self.n.push(Node {
            prev: b2,
            next: b2,
            ..nb
        });
        let (an, bp) = (na.next, nb.prev);
        self.n[a].next = b;
        self.n[b].prev = a;
        self.n[a2].next = an;
        self.n[an].prev = a2;
        self.n[b2].next = a2;
        self.n[a2].prev = b2;
        self.n[bp].next = b2;
        self.n[b2].prev = bp;
        b2
    }

    fn cure(&mut self, start: usize, out: &mut Vec<[usize; 3]>) -> usize {
        let mut start = start;
        let mut p = start;
        loop {
            let a = self.n[p].prev;
            let pn = self.n[p].next;
            let b = self.n[pn].next;
            if !equals(&self.n[a], &self.n[b])
                && self.a(a, p, b) < 0.0
                && intersects(&self.n[a], &self.n[p], &self.n[pn], &self.n[b])
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                out.push([self.n[a].i, self.n[p].i, self.n[b].i]);
                self.remove(p);
                self.remove(pn);
                p = b;
                start = b;
            }
            p = self.n[p].next;
            if p == start {
                return self.filter(p);
            }
        }
    }

    fn earcut(&mut self, ear: usize, out: &mut Vec<[usize; 3]>, pass: u8) -> bool {
        let mut ear = ear;
        let mut stop = ear;
        while self.n[ear].prev != self.n[ear].next {
            let (prev, next) = (self.n[ear].prev, self.n[ear].next);
            if self.is_ear(ear, pass == 0) {
                out.push([self.n[prev].i, self.n[ear].i, self.n[next].i]);
                self.remove(ear);
                ear = self.n[next].next;
                stop = ear;
                continue;
            }
            ear = next;
            if ear == stop {
                return match pass {
                    0 => {
                        let e = self.filter(ear);
                        self.earcut(e, out, 1)
                    }
                    1 => {
                        let e = self.filter(ear);
                        let e = self.cure(e, out);
                        self.earcut(e, out, 2)
                    }
                    _ => self.split_earcut(ear, out),
                };
            }
        }
        true
    }

    fn split_earcut(&mut self, start: usize, out: &mut Vec<[usize; 3]>) -> bool {
        let mut a = start;
        loop {
            let mut b = self.n[self.n[a].next].next;
            while b != self.n[a].prev {
                if self.n[a].i != self.n[b].i && self.valid_diagonal(a, b) {
                    let c = self.split(a, b);
                    let a1 = self.filter(a);
                    let c1 = self.filter(c);
                    return self.earcut(a1, out, 0) && self.earcut(c1, out, 0);
                }
                b = self.n[b].next;
            }
            a = self.n[a].next;
            if a == start {
                return false;
            }
        }
    }

    fn leftmost(&self, start: usize) -> usize {
        let mut p = start;
        let mut best = start;
        loop {
            let (np, nb) = (self.n[p], self.n[best]);
            if np.p[0] < nb.p[0] || (np.p[0] == nb.p[0] && np.p[1] < nb.p[1]) {
                best = p;
            }
            p = np.next;
            if p == start {
                return best;
            }
        }
    }

    fn sector_contains_sector(&self, m: usize, p: usize) -> bool {
        self.a(self.n[m].prev, m, self.n[p].prev) < 0.0
            && self.a(self.n[p].next, m, self.n[m].next) < 0.0
    }

    fn hole_bridge(&self, hole: usize, outer: usize) -> Option<usize> {
        let [hx, hy] = self.n[hole].p;
        let mut qx = f64::NEG_INFINITY;
        let mut m: Option<usize> = None;
        let mut p = outer;
        loop {
            let (np, nn) = (self.n[p], self.n[self.n[p].next]);
            if hy <= np.p[1] && hy >= nn.p[1] && nn.p[1] != np.p[1] {
                let x = np.p[0] + (hy - np.p[1]) * (nn.p[0] - np.p[0]) / (nn.p[1] - np.p[1]);
                if x <= hx && x > qx {
                    qx = x;
                    m = Some(if np.p[0] < nn.p[0] { p } else { np.next });
                    if x == hx {
                        return m;
                    }
                }
            }
            p = np.next;
            if p == outer {
                break;
            }
        }
        let mut m = m?;
        let stop = m;
        let [mx, my] = self.n[m].p;
        let mut tan_min = f64::INFINITY;
        let mut p = m;
        loop {
            let np = self.n[p];
            let (ax, cx) = if hy < my { (hx, qx) } else { (qx, hx) };
            if hx >= np.p[0]
                && np.p[0] >= mx
                && hx != np.p[0]
                && point_in_triangle([ax, hy], [mx, my], [cx, hy], np.p)
            {
                let tan = (hy - np.p[1]).abs() / (hx - np.p[0]);
                if self.locally_inside(p, hole)
                    && (tan < tan_min
                        || (tan == tan_min
                            && (np.p[0] > self.n[m].p[0]
                                || (np.p[0] == self.n[m].p[0]
                                    && self.sector_contains_sector(m, p)))))
                {
                    m = p;
                    tan_min = tan;
                }
            }
            p = np.next;
            if p == stop {
                return Some(m);
            }
        }
    }
}

/// Ear clipping of one outer ring with holes; triangles are counter-clockwise
/// triples of the given vertex ids.
fn earcut_polygon(
    outer: (&[P2], &[usize]),
    holes: &[(&[P2], &[usize])],
) -> Option<Vec<[usize; 3]>> {
    let mut l = List { n: Vec::new() };
    let mut start = l.ring(outer.0, outer.1, true)?;
    let mut queue: Vec<usize> = Vec::new();
    for h in holes {
        if let Some(s) = l.ring(h.0, h.1, false) {
            queue.push(l.leftmost(s));
        }
    }
    queue.sort_by(|&a, &b| {
        l.n[a].p[0]
            .total_cmp(&l.n[b].p[0])
            .then(l.n[a].p[1].total_cmp(&l.n[b].p[1]))
    });
    for h in queue {
        let bridge = l.hole_bridge(h, start)?;
        let rev = l.split(bridge, h);
        l.filter(rev);
        start = l.filter(bridge);
    }
    let mut out = Vec::new();
    if l.earcut(start, &mut out, 0) {
        Some(out)
    } else {
        None
    }
}

fn edge_owners(tris: &[[usize; 3]]) -> FastMap<(usize, usize), usize> {
    let mut owner = FastMap::with_capacity_and_hasher(3 * tris.len(), FastBuildHasher);
    for (t, tr) in tris.iter().enumerate() {
        for k in 0..3 {
            owner.insert((tr[k], tr[(k + 1) % 3]), t);
        }
    }
    owner
}

fn folded(pts: &[P2], t: &[usize; 3]) -> bool {
    cross(sub(pts[t[1]], pts[t[0]]), sub(pts[t[2]], pts[t[0]])) <= 0.0
}

/// Puts back ring vertices that ear clipping dropped as collinear: each run of
/// them lies on one triangle edge, which is split into a fan from the opposite
/// vertex. Fails when a ring edge is still missing.
fn reinsert(tris: &mut Vec<[usize; 3]>, ranges: &[(usize, usize)]) -> Result<(), String> {
    let mut owner = edge_owners(tris);
    for &(s, e) in ranges {
        let m = e - s;
        let at = |i: usize| s + i % m;
        for i in 0..m {
            let u = at(i);
            if owner.contains_key(&(u, at(i + 1))) {
                continue;
            }
            let Some((k, t)) = (2..m).find_map(|k| owner.get(&(u, at(i + k))).map(|&t| (k, t)))
            else {
                continue;
            };
            let w = at(i + k);
            let tr = tris[t];
            let o = tr
                .iter()
                .copied()
                .find(|&v| v != u && v != w)
                .expect("a triangle has three vertices");
            for j in 0..3 {
                owner.remove(&(tr[j], tr[(j + 1) % 3]));
            }
            let chain: Vec<usize> = (0..=k).map(|j| at(i + j)).collect();
            for (j, pair) in chain.windows(2).enumerate() {
                let nt = [pair[0], pair[1], o];
                let idx = if j == 0 {
                    tris[t] = nt;
                    t
                } else {
                    tris.push(nt);
                    tris.len() - 1
                };
                for q in 0..3 {
                    owner.insert((nt[q], nt[(q + 1) % 3]), idx);
                }
            }
        }
        for i in 0..m {
            if !owner.contains_key(&(at(i), at(i + 1))) {
                return Err(format!(
                    "ring edge {} to {} is missing from the triangulation",
                    at(i),
                    at(i + 1)
                ));
            }
        }
    }
    Ok(())
}

fn incircle(a: P2, b: P2, c: P2, d: P2) -> (f64, f64) {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let (ad, bd, cd) = (
        adx * adx + ady * ady,
        bdx * bdx + bdy * bdy,
        cdx * cdx + cdy * cdy,
    );
    let det =
        ad * (bdx * cdy - cdx * bdy) + bd * (cdx * ady - adx * cdy) + cd * (adx * bdy - bdx * ady);
    let mag = (ad + bd + cd) * (ad + bd + cd);
    (det, mag)
}

/// Lawson flips of every non-constraint edge until all are locally Delaunay.
fn delaunay_flips(pts: &[P2], tris: &mut [[usize; 3]], ranges: &[(usize, usize)]) {
    let nt = tris.len();
    if nt <= 1 {
        return;
    }
    let mut ring_next = vec![usize::MAX; pts.len()];
    for &(s, e) in ranges {
        for i in s..e {
            ring_next[i] = if i + 1 == e { s } else { i + 1 };
        }
    }
    let is_constrained = |u: usize, v: usize| ring_next[u] == v || ring_next[v] == u;

    let mut adj = vec![[u32::MAX; 3]; nt];
    let mut opp = vec![[0u8; 3]; nt];
    let mut constrained = vec![0u8; 3 * nt];

    let mut half_edges: Vec<(u32, u32, u32, u8, bool)> = Vec::with_capacity(3 * nt);
    let mut stack: Vec<(usize, usize, u32, u8)> = Vec::with_capacity(3 * nt);
    for (t, tr) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tr[k], tr[(k + 1) % 3]);
            if is_constrained(a, b) {
                constrained[3 * t + k] = 1;
            } else if a < b {
                stack.push((a, b, t as u32, k as u8));
            }
            let (u, v, fwd) = if a < b {
                (a as u32, b as u32, true)
            } else {
                (b as u32, a as u32, false)
            };
            half_edges.push((u, v, t as u32, k as u8, fwd));
        }
    }
    half_edges.sort_unstable_by_key(|&(u, v, _, _, _)| (u, v));
    let mut idx = 0;
    while idx < half_edges.len() {
        let (u, v, t1, k1, fwd1) = half_edges[idx];
        if idx + 1 < half_edges.len() {
            let (u2, v2, t2, k2, fwd2) = half_edges[idx + 1];
            if u == u2 && v == v2 && fwd1 != fwd2 {
                adj[t1 as usize][k1 as usize] = t2;
                opp[t1 as usize][k1 as usize] = k2;
                adj[t2 as usize][k2 as usize] = t1;
                opp[t2 as usize][k2 as usize] = k1;
                idx += 2;
                continue;
            }
        }
        idx += 1;
    }

    stack.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    let budget = 64 * nt * nt.max(1) + 64;
    let mut flips = 0usize;
    while let Some((ea, eb, t_raw, k_raw)) = stack.pop() {
        let t = t_raw as usize;
        let k = k_raw as usize;
        if tris[t][k] != ea || tris[t][(k + 1) % 3] != eb {
            continue;
        }
        if constrained[3 * t + k] != 0 {
            continue;
        }
        let nb = adj[t][k];
        if nb == u32::MAX {
            continue;
        }
        let nb_k = opp[t][k] as usize;
        let (a, b, t1, k1, t2, k2) = if ea < eb {
            (ea, eb, t, k, nb as usize, nb_k)
        } else {
            (eb, ea, nb as usize, nb_k, t, k)
        };
        let c = tris[t1][(k1 + 2) % 3];
        let d = tris[t2][(k2 + 2) % 3];
        let (pa, pb, pc, pd) = (pts[a], pts[b], pts[c], pts[d]);
        // Strictly convex quad a, d, b, c: a and b on opposite sides of c d.
        let sa = cross(sub(pd, pc), sub(pa, pc));
        let sb = cross(sub(pd, pc), sub(pb, pc));
        if !(sa < 0.0 && sb > 0.0) {
            continue;
        }
        let (det, mag) = incircle(pa, pb, pc, pd);
        if det <= 1e-12 * mag {
            continue;
        }
        flips += 1;
        if flips > budget {
            return;
        }
        let k_bc = (k1 + 1) % 3;
        let k_ca = (k1 + 2) % 3;
        let k_ad = (k2 + 1) % 3;
        let k_db = (k2 + 2) % 3;

        let (n_bc, o_bc, c_bc) = (adj[t1][k_bc], opp[t1][k_bc], constrained[3 * t1 + k_bc]);
        let (n_ca, o_ca, c_ca) = (adj[t1][k_ca], opp[t1][k_ca], constrained[3 * t1 + k_ca]);
        let (n_ad, o_ad, c_ad) = (adj[t2][k_ad], opp[t2][k_ad], constrained[3 * t2 + k_ad]);
        let (n_db, o_db, c_db) = (adj[t2][k_db], opp[t2][k_db], constrained[3 * t2 + k_db]);

        tris[t1] = [a, d, c];
        tris[t2] = [d, b, c];

        adj[t1] = [n_ad, t2 as u32, n_ca];
        opp[t1] = [o_ad, 2, o_ca];
        constrained[3 * t1] = c_ad;
        constrained[3 * t1 + 1] = 0;
        constrained[3 * t1 + 2] = c_ca;

        adj[t2] = [n_db, n_bc, t1 as u32];
        opp[t2] = [o_db, o_bc, 1];
        constrained[3 * t2] = c_db;
        constrained[3 * t2 + 1] = c_bc;
        constrained[3 * t2 + 2] = 0;

        if n_ad != u32::MAX {
            adj[n_ad as usize][o_ad as usize] = t1 as u32;
            opp[n_ad as usize][o_ad as usize] = 0;
        }
        if n_ca != u32::MAX {
            adj[n_ca as usize][o_ca as usize] = t1 as u32;
            opp[n_ca as usize][o_ca as usize] = 2;
        }
        if n_db != u32::MAX {
            adj[n_db as usize][o_db as usize] = t2 as u32;
            opp[n_db as usize][o_db as usize] = 0;
        }
        if n_bc != u32::MAX {
            adj[n_bc as usize][o_bc as usize] = t2 as u32;
            opp[n_bc as usize][o_bc as usize] = 1;
        }

        if c_ad == 0 && n_ad != u32::MAX {
            stack.push((a, d, t1 as u32, 0));
        }
        if c_db == 0 && n_db != u32::MAX {
            stack.push((d, b, t2 as u32, 0));
        }
        if c_bc == 0 && n_bc != u32::MAX {
            stack.push((b, c, t2 as u32, 1));
        }
        if c_ca == 0 && n_ca != u32::MAX {
            stack.push((c, a, t1 as u32, 2));
        }
    }
}

/// Constrained Delaunay triangulation of the region bounded by `rings` (outer rings
/// counter-clockwise, holes clockwise, any number of each, none touching). Each
/// ring is given as its vertex ids and plan positions; triangles are
/// counter-clockwise id triples. Holes go to the smallest outer ring containing
/// them.
pub fn triangulate(rings: &[(Vec<u32>, Vec<P2>)]) -> Result<Vec<[u32; 3]>, String> {
    let mut outers: Vec<usize> = Vec::new();
    let mut holes: Vec<usize> = Vec::new();
    for (k, (ids, pts)) in rings.iter().enumerate() {
        if ids.len() != pts.len() || pts.len() < 3 {
            return Err(format!("ring {k} has fewer than 3 vertices"));
        }
        if (0..pts.len()).any(|i| pts[i] == pts[(i + 1) % pts.len()]) {
            return Err(format!("ring {k} repeats a vertex"));
        }
        let area = signed_area(pts);
        if !area.is_finite() || area.abs() <= 1e-18 {
            return Err(format!("ring {k} has zero area"));
        }
        if area > 0.0 {
            outers.push(k);
        } else {
            holes.push(k);
        }
    }
    let outer_info: Vec<(&Ring, f64)> = outers
        .iter()
        .map(|&o| (&rings[o].1, signed_area(&rings[o].1)))
        .collect();
    let hole_rings: Vec<&Ring> = holes.iter().map(|&h| &rings[h].1).collect();
    let mut owned: Vec<Vec<usize>> = vec![Vec::new(); rings.len()];
    for (&h, host) in holes
        .iter()
        .zip(assign_holes_to_outers(&outer_info, &hole_rings, |_, _| {
            true
        }))
    {
        match host {
            Some(oi) => owned[outers[oi]].push(h),
            None => return Err(format!("hole ring {h} lies in no outer ring")),
        }
    }
    let mut out: Vec<[u32; 3]> = Vec::new();
    for &o in &outers {
        let mut pts: Vec<P2> = Vec::new();
        let mut gid: Vec<u32> = Vec::new();
        let mut ranges = Vec::new();
        for &r in std::iter::once(&o).chain(owned[o].iter()) {
            let s = pts.len();
            pts.extend(rings[r].1.iter().copied());
            gid.extend(rings[r].0.iter().copied());
            ranges.push((s, pts.len()));
        }
        let local: Vec<usize> = (0..pts.len()).collect();
        let (s0, e0) = ranges[0];
        let hole_refs: Vec<(&[P2], &[usize])> = ranges[1..]
            .iter()
            .map(|&(s, e)| (&pts[s..e], &local[s..e]))
            .collect();
        let mut tris = earcut_polygon((&pts[s0..e0], &local[s0..e0]), &hole_refs)
            .ok_or_else(|| format!("ear clipping failed on outer ring {o}"))?;
        reinsert(&mut tris, &ranges)?;
        if let Some(t) = tris.iter().find(|t| folded(&pts, t)) {
            return Err(format!(
                "a triangle {t:?} of outer ring {o} is flat or folded"
            ));
        }
        let expected = pts.len() + 2 * (ranges.len() - 1) - 2;
        if tris.len() != expected {
            return Err(format!(
                "ear clipping of outer ring {o} gave {} triangles; a simple polygon with {} vertices and {} holes has {expected}",
                tris.len(),
                pts.len(),
                ranges.len() - 1
            ));
        }
        delaunay_flips(&pts, &mut tris, &ranges);
        if tris.iter().any(|t| folded(&pts, t)) {
            return Err(format!("edge flips folded a triangle of outer ring {o}"));
        }
        out.extend(tris.iter().map(|t| [gid[t[0]], gid[t[1]], gid[t[2]]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_area(p: &[P2], t: &[u32; 3]) -> f64 {
        let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
        0.5 * cross(sub(b, a), sub(c, a))
    }

    #[test]
    fn square_with_a_hole_is_covered_once_and_delaunay() {
        let outer: Vec<P2> = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let hole: Vec<P2> = vec![[4.0, 4.0], [4.0, 6.0], [6.0, 6.0], [6.0, 4.0]];
        let mut all = outer.clone();
        all.extend(hole.iter().copied());
        let rings = vec![(vec![0, 1, 2, 3], outer), (vec![4, 5, 6, 7], hole)];
        let t = triangulate(&rings).unwrap();
        assert_eq!(t.len(), 8);
        let a: f64 = t.iter().map(|x| tri_area(&all, x)).sum();
        assert!((a - 96.0).abs() < 1e-12);
        assert!(t.iter().all(|x| tri_area(&all, x) > 0.0));
    }

    #[test]
    fn collinear_ring_vertices_are_kept() {
        let ring: Vec<P2> = vec![
            [0.0, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
        ];
        let t = triangulate(&[(vec![0, 1, 2, 3, 4], ring.clone())]).unwrap();
        assert_eq!(t.len(), 3);
        assert!(t.iter().any(|x| x.contains(&1)));
    }

    #[test]
    fn snapped_nearly_collinear_road_rung_vertex_does_not_fold() {
        // Coordinates from trial_seed=0x70cf70198d2c95f2 stations 224-225, where vertex 1
        // is snapped onto segment 0..2 with ~1e-14 rounding drift.
        let p0 = [135.9218031737458, 139.6279316436935];
        let p1_base = [136.6410269320722, 138.67566740526735];
        let p2 = [136.9567028895334, 138.2577071783684];
        let p3 = [152.087311, 150.512158];
        let p4 = [151.789276, 150.911999];
        for eps in [-1e-13, -1e-14, 0.0, 1e-14, 1e-13] {
            let p1 = [p1_base[0] + eps, p1_base[1] - eps];
            let ring = vec![p0, p1, p2, p3, p4];
            let tris = triangulate(&[(vec![0, 1, 2, 3, 4], ring.clone())]).unwrap();
            assert_eq!(tris.len(), 3);
            for tri in &tris {
                let a = tri_area(&ring, tri);
                assert!(
                    a > 1.0,
                    "sliver or folded triangle {tri:?} with area {a} at eps={eps}"
                );
            }
        }
    }
}
