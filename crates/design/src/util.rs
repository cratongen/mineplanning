//! Shared internal helpers for `mineplanning-design`: 3D vector primitives,
//! error/validation shorthands, bisection, union-find, boundary-loop tracing,
//! hole-to-outer assignment, and greedy diagonal chain zipping.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

use mineplanning_core::MineplanningError;

use crate::geom2d::{Region, Ring, bbox_contains, bbox_of_pts, winding};

/// Zero-dependency fast non-cryptographic hasher using SplitMix64 mixing.
#[derive(Clone, Copy, Default)]
pub(crate) struct FastBuildHasher;

pub(crate) struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        let mut x = self.0.wrapping_add(v).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = x ^ (x >> 31);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in chunks.by_ref() {
            self.mix(u64::from_ne_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> FastHasher {
        FastHasher(0x517C_C1B7_2722_0A95)
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub(crate) type FastSet<K> = HashSet<K, FastBuildHasher>;

pub(crate) fn invalid(msg: impl Into<String>) -> MineplanningError {
    MineplanningError::InvalidInput(msg.into())
}

pub(crate) fn solver_err(solver: &'static str, msg: impl Into<String>) -> MineplanningError {
    MineplanningError::SolverError {
        solver,
        message: msg.into(),
    }
}

/// Maps a wavefront offset failure to a solver error.
pub(crate) fn wf(r: Result<Region, String>) -> Result<Region, MineplanningError> {
    r.map_err(|message| solver_err("wavefront offset", message))
}

/// Validates finite scalar bounds: `> 0` when `positive` is true, else `>= 0`.
pub(crate) fn check_scalars(items: &[(&str, f64, bool)]) -> Result<(), MineplanningError> {
    for &(name, v, positive) in items {
        let ok = v.is_finite() && if positive { v > 0.0 } else { v >= 0.0 };
        if !ok {
            let want = if positive { "> 0" } else { ">= 0" };
            return Err(invalid(format!(
                "{name} must be finite and {want}; got {v}"
            )));
        }
    }
    Ok(())
}

/// Returns an `InvalidInput` error if any value in `vals` is non-finite.
pub(crate) fn check_finite(
    vals: impl IntoIterator<Item = f64>,
    msg: &str,
) -> Result<(), MineplanningError> {
    if vals.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(invalid(msg))
    }
}

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

/// Bisects `[lo, hi]` for up to `iters` iterations (stopping early when
/// `hi - lo <= tol`); moves `hi` to `mid` when `move_hi(mid)` is true, else `lo`.
pub(crate) fn bisect(
    mut lo: f64,
    mut hi: f64,
    iters: u32,
    tol: f64,
    mut move_hi: impl FnMut(f64) -> bool,
) -> (f64, f64) {
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        if move_hi(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo <= tol {
            break;
        }
    }
    (lo, hi)
}

/// Fallible variant of [`bisect`].
pub(crate) fn try_bisect<E>(
    mut lo: f64,
    mut hi: f64,
    iters: u32,
    tol: f64,
    mut move_hi: impl FnMut(f64) -> Result<bool, E>,
) -> Result<(f64, f64), E> {
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        if move_hi(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo <= tol {
            break;
        }
    }
    Ok((lo, hi))
}

/// Disjoint-set forest over `0..n` with deterministic smallest-index roots.
pub(crate) struct UnionFind(Vec<usize>);

impl UnionFind {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    pub(crate) fn root(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.root(a), self.root(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Assigns each hole ring to the smallest outer ring containing its first vertex
/// that satisfies `allow(outer_idx, hole_idx)`.
pub(crate) fn assign_holes_to_outers(
    outers: &[(&Ring, f64)],
    holes: &[&Ring],
    mut allow: impl FnMut(usize, usize) -> bool,
) -> Vec<Option<usize>> {
    let outer_bbs: Vec<Option<[f64; 4]>> = outers
        .iter()
        .map(|(ring, _)| bbox_of_pts(ring.iter().copied()))
        .collect();
    holes
        .iter()
        .enumerate()
        .map(|(hi, hr)| {
            let p = hr[0];
            outers
                .iter()
                .enumerate()
                .filter(|&(oi, (ring, _))| {
                    allow(oi, hi)
                        && outer_bbs[oi].is_some_and(|bb| bbox_contains(&bb, p))
                        && winding(p, std::slice::from_ref(ring)) != 0
                })
                .min_by(|(_, (_, ax)), (_, (_, ay))| ax.total_cmp(ay))
                .map(|(oi, _)| oi)
        })
        .collect()
}

/// Traces vertex-id loops along directed links `next` starting from `starts`.
/// When `strict` is true, returns `Err` if a loop breaks or revisits a vertex
/// other than its start.
pub(crate) fn trace_boundary_loops<S: BuildHasher>(
    starts: &[u32],
    next: &HashMap<u32, u32, S>,
    strict: bool,
) -> Result<Vec<Vec<u32>>, String> {
    let mut seen: FastSet<u32> = HashSet::with_capacity_and_hasher(starts.len(), FastBuildHasher);
    let mut loops = Vec::new();
    for &s in starts {
        if seen.contains(&s) {
            continue;
        }
        let mut ids = Vec::new();
        let mut v = s;
        loop {
            if !seen.insert(v) {
                if strict {
                    return Err(format!("boundary revisits vertex {v}"));
                }
                break;
            }
            ids.push(v);
            match next.get(&v) {
                Some(&n) if n == s => break,
                Some(&n) => v = n,
                None if strict => return Err(format!("boundary breaks at vertex {v}")),
                None => break,
            }
        }
        loops.push(ids);
    }
    Ok(loops)
}

/// Greedily zips two vertex chains of `na` and `nb` steps by picking the shorter
/// diagonal `cost(i, j)` at each step.
pub(crate) fn zip_chains(
    na: usize,
    nb: usize,
    ia: impl Fn(usize) -> u32,
    ib: impl Fn(usize) -> u32,
    cost: impl Fn(usize, usize) -> f64,
    out: &mut Vec<[u32; 3]>,
) {
    let (mut i, mut j) = (0usize, 0usize);
    while i < na || j < nb {
        let adv_a = if i == na {
            false
        } else if j == nb {
            true
        } else {
            cost(i + 1, j) <= cost(i, j + 1)
        };
        if adv_a {
            out.push([ia(i), ia(i + 1), ib(j)]);
            i += 1;
        } else {
            out.push([ia(i), ib(j + 1), ib(j)]);
            j += 1;
        }
    }
}
