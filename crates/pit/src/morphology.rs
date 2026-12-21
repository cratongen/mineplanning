//! Per-bench 2D binary morphology on a block grid and the exact minimum-width MIP.
//!
//! A bench mask is a `Vec<bool>` of `nx * ny` cells indexed `ix + nx * iy`. Cells
//! outside the grid count as outside every mask.

use mineplanning_core::MineplanningError;
use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipSettings, Sense};

/// Cell offsets `(dx, dy)` of the discrete disc of diameter `width_m` on a bench
/// with cell spacing `(size_x, size_y)`: every offset whose centre distance is at
/// most `width_m / 2 + 1e-9` metres.
pub fn disc_offsets(width_m: f64, size_x: f64, size_y: f64) -> Vec<(i32, i32)> {
    let r = width_m / 2.0 + 1e-9;
    let mx = (r / size_x).floor() as i32;
    let my = (r / size_y).floor() as i32;
    let mut out = Vec::new();
    for dy in -my..=my {
        for dx in -mx..=mx {
            let d = (f64::from(dx) * size_x).hypot(f64::from(dy) * size_y);
            if d <= r {
                out.push((dx, dy));
            }
        }
    }
    out
}

fn shifted(ix: usize, iy: usize, d: (i32, i32), nx: usize, ny: usize) -> Option<usize> {
    let x = ix as i64 + i64::from(d.0);
    let y = iy as i64 + i64::from(d.1);
    if x < 0 || y < 0 || x >= nx as i64 || y >= ny as i64 {
        return None;
    }
    Some(x as usize + nx * y as usize)
}

/// Cells whose whole disc lies inside `mask`.
pub fn erode(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    debug_assert_eq!(mask.len(), nx * ny);
    let mut out = vec![false; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let c = ix + nx * iy;
            if mask[c] {
                out[c] = disc
                    .iter()
                    .all(|&d| shifted(ix, iy, d, nx, ny).is_some_and(|s| mask[s]));
            }
        }
    }
    out
}

/// Union of the discs centred on the cells of `mask`.
pub fn dilate(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    debug_assert_eq!(mask.len(), nx * ny);
    let mut out = vec![false; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            if mask[ix + nx * iy] {
                for &d in disc {
                    if let Some(s) = shifted(ix, iy, d, nx, ny) {
                        out[s] = true;
                    }
                }
            }
        }
    }
    out
}

/// Morphological opening `(mask - disc) + disc`: the union of every disc that fits
/// inside `mask`, always a subset of `mask`.
pub fn open(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    dilate(&erode(mask, nx, ny, disc), nx, ny, disc)
}

/// Disjoint-set union with path halving, keeping the smallest index as representative.
pub(crate) struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    pub(crate) fn find(&mut self, mut a: usize) -> usize {
        while self.parent[a] != a {
            self.parent[a] = self.parent[self.parent[a]];
            a = self.parent[a];
        }
        a
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Exact per-bench minimum-width selection by branch and bound.
///
/// Over the cells of `mask`, binaries `x_b` (cell kept) and `y_c` (disc centred
/// on `c` active, for every `c` whose disc fits inside `mask`) solve
/// `max sum w_b x_b` subject to `y_c <= x_b` for each cell `b` of disc `c` and
/// `x_b <= sum_{c covers b} y_c`. Every feasible `x` is a union of discs inside
/// `mask`. `weights` must be positive on the cells of `mask`. Independent groups
/// of overlapping discs are solved as separate MIPs, each started from the
/// morphological opening.
pub fn min_width_mip(
    mask: &[bool],
    weights: &[f64],
    nx: usize,
    ny: usize,
    disc: &[(i32, i32)],
    settings: &MipSettings,
) -> Result<Vec<bool>, MineplanningError> {
    let cells = nx * ny;
    if mask.len() != cells || weights.len() != cells {
        return Err(MineplanningError::InvalidInput(format!(
            "bench mask and weights need {cells} cells"
        )));
    }
    let centres = erode(mask, nx, ny, disc);
    let disc_cells = |c: usize| {
        let (ix, iy) = (c % nx, c / nx);
        disc.iter().filter_map(move |&d| shifted(ix, iy, d, nx, ny))
    };
    // Group cells that share an active-able disc; groups do not interact.
    let mut uf = UnionFind::new(cells);
    let mut covered = vec![false; cells];
    for c in 0..cells {
        if centres[c] {
            for s in disc_cells(c) {
                uf.union(c, s);
                covered[s] = true;
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for c in 0..cells {
        if covered[c] {
            groups.entry(uf.find(c)).or_default().push(c);
        }
    }
    let solver = BranchAndBoundSolver::new(*settings);
    let mut out = vec![false; cells];
    for members in groups.values() {
        let mut mip = MipModel::new(Sense::Maximize);
        let mut xcol = std::collections::HashMap::with_capacity(members.len());
        for &b in members {
            let w = weights[b];
            if !(w.is_finite() && w > 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "minimum-width weight of bench cell {b} must be finite and > 0; got {w}"
                )));
            }
            xcol.insert(b, mip.add_binary(w)?);
        }
        let mut cover: std::collections::HashMap<usize, Vec<usize>> = Default::default();
        let mut start = vec![1.0; members.len()];
        for &c in members {
            if !centres[c] {
                continue;
            }
            let y = mip.add_binary(0.0)?;
            start.push(1.0);
            for s in disc_cells(c) {
                mip.add_row(f64::NEG_INFINITY, 0.0, &[(y, 1.0), (xcol[&s], -1.0)])?;
                cover.entry(s).or_default().push(y);
            }
        }
        for &b in members {
            let mut row = vec![(xcol[&b], 1.0)];
            row.extend(cover[&b].iter().map(|&y| (y, -1.0)));
            mip.add_row(f64::NEG_INFINITY, 0.0, &row)?;
        }
        let sol = solver.solve_with_start(&mip, Some(&start))?;
        let x = sol.x.ok_or_else(|| MineplanningError::SolverError {
            solver: "branch_and_bound",
            message: format!(
                "minimum-width MIP returned no integer solution (status {})",
                sol.report.status.as_str()
            ),
        })?;
        for &b in members {
            out[b] = x[xcol[&b]] > 0.5;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: &[&str]) -> (Vec<bool>, usize, usize) {
        let ny = rows.len();
        let nx = rows[0].len();
        let mut m = vec![false; nx * ny];
        for (iy, r) in rows.iter().enumerate() {
            for (ix, ch) in r.chars().enumerate() {
                m[ix + nx * iy] = ch == '#';
            }
        }
        (m, nx, ny)
    }

    #[test]
    fn disc_of_three_cells_is_a_3x3_square_at_10_m() {
        assert_eq!(disc_offsets(30.0, 10.0, 10.0).len(), 9);
        assert_eq!(disc_offsets(10.0, 10.0, 10.0), vec![(0, 0)]);
        assert_eq!(disc_offsets(20.0, 10.0, 10.0).len(), 5);
    }

    #[test]
    fn opening_drops_slivers_and_is_idempotent() {
        let (m, nx, ny) = grid(&[
            "........", ".####...", ".####...", ".####.#.", ".####...", "......#.",
        ]);
        let disc = disc_offsets(20.0, 10.0, 10.0);
        let o = open(&m, nx, ny, &disc);
        assert!(o.iter().zip(&m).all(|(a, b)| !a || *b));
        assert!(!o[6 + nx * 5]);
        assert!(!o[6 + nx * 3]);
        assert!(!o[1 + nx]);
        assert!(o[2 + nx]);
        assert_eq!(open(&o, nx, ny, &disc), o);
    }

    #[test]
    fn mip_with_positive_weights_returns_the_opening() {
        let (m, nx, ny) = grid(&[
            "#####....",
            "#####.###",
            "###...###",
            "##....###",
            "#.......#",
        ]);
        let disc = disc_offsets(30.0, 10.0, 10.0);
        let w: Vec<f64> = (0..nx * ny).map(|i| 1.0 + (i % 7) as f64).collect();
        let settings = MipSettings {
            threads: 1,
            ..MipSettings::default()
        };
        let x = min_width_mip(&m, &w, nx, ny, &disc, &settings).unwrap();
        assert_eq!(x, open(&m, nx, ny, &disc));
    }
}
