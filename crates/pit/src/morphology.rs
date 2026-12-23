//! Per-bench 2D binary morphology on a block grid and the exact minimum-width MIP.
//!
//! A bench mask is a `Vec<bool>` of `nx * ny` cells indexed `ix + nx * iy`. Cells
//! outside the grid count as outside every mask.

use mineplanning_core::MineplanningError;
use mineplanning_solver::MipSettings;

/// Cell offsets `(dx, dy)` of the discrete disc of diameter `width_m` on a bench
/// with cell spacing `(size_x, size_y)`.
///
/// Odd cell spans centre the disc on a cell centre `(0, 0)`; even cell spans
/// (such as a `20 m` width on `10 m` blocks) centre the disc on a cell corner
/// `(0.5, 0.5)` so an even multiple of the block size keeps its true width
/// without jumping to the next odd span.
pub fn disc_offsets(width_m: f64, size_x: f64, size_y: f64) -> Vec<(i32, i32)> {
    let nx_cells = (width_m / size_x).round().max(1.0) as i32;
    let ny_cells = (width_m / size_y).round().max(1.0) as i32;
    let cx = if nx_cells % 2 == 0 { 0.5 } else { 0.0 };
    let cy = if ny_cells % 2 == 0 { 0.5 } else { 0.0 };
    let r = width_m / 2.0 + 1e-9;
    let lo_x = (cx - r / size_x).ceil() as i32;
    let hi_x = (cx + r / size_x).floor() as i32;
    let lo_y = (cy - r / size_y).ceil() as i32;
    let hi_y = (cy + r / size_y).floor() as i32;
    let mut out = Vec::new();
    for dy in lo_y..=hi_y {
        for dx in lo_x..=hi_x {
            let d = ((f64::from(dx) - cx) * size_x).hypot((f64::from(dy) - cy) * size_y);
            if d <= r {
                out.push((dx, dy));
            }
        }
    }
    if out.is_empty() {
        out.push((0, 0));
    }
    out
}

/// Horizontal run `(dy, dx_min, dx_max)` (inclusive) decomposed from an arbitrary 2D offset list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    dy: i32,
    dx_min: i32,
    dx_max: i32,
}

/// Precomputed horizontal run decomposition of a 2D structuring element.
#[derive(Clone, Debug)]
pub(crate) struct DiscRuns {
    runs: Vec<Run>,
}

impl DiscRuns {
    pub(crate) fn new(disc: &[(i32, i32)]) -> Self {
        if disc.is_empty() {
            return Self { runs: Vec::new() };
        }
        let mut sorted: Vec<(i32, i32)> = disc.iter().map(|&(dx, dy)| (dy, dx)).collect();
        sorted.sort_unstable();
        sorted.dedup();
        let mut runs = Vec::new();
        let mut iter = sorted.into_iter();
        if let Some((mut cur_dy, mut dx_min)) = iter.next() {
            let mut dx_max = dx_min;
            for (dy, dx) in iter {
                if dy == cur_dy && dx == dx_max + 1 {
                    dx_max = dx;
                } else {
                    runs.push(Run {
                        dy: cur_dy,
                        dx_min,
                        dx_max,
                    });
                    cur_dy = dy;
                    dx_min = dx;
                    dx_max = dx;
                }
            }
            runs.push(Run {
                dy: cur_dy,
                dx_min,
                dx_max,
            });
        }
        Self { runs }
    }

    pub(crate) fn erode_bits(
        &self,
        src: &[u64],
        dst: &mut [u64],
        nx: usize,
        ny: usize,
        scratch: &mut RowScratch,
    ) {
        let wpr = words_per_row(nx);
        debug_assert_eq!(src.len(), ny * wpr);
        debug_assert_eq!(dst.len(), ny * wpr);
        if nx == 0 || ny == 0 {
            return;
        }
        if self.runs.is_empty() {
            dst.copy_from_slice(src);
            return;
        }
        let last_mask = row_last_mask(nx);
        scratch.ensure(wpr);
        for iy in 0..ny {
            let dst_row = &mut dst[iy * wpr..(iy + 1) * wpr];
            let own_row = &src[iy * wpr..(iy + 1) * wpr];
            if own_row.iter().all(|&w| w == 0) {
                dst_row.fill(0);
                continue;
            }
            dst_row.copy_from_slice(own_row);
            for &run in &self.runs {
                let sy = iy as i64 + i64::from(run.dy);
                if sy < 0 || sy >= ny as i64 {
                    dst_row.fill(0);
                    break;
                }
                let src_row = &src[sy as usize * wpr..(sy as usize + 1) * wpr];
                let len = (i64::from(run.dx_max) - i64::from(run.dx_min) + 1) as usize;
                run_and_right(
                    src_row,
                    len,
                    nx,
                    &mut scratch.cur,
                    &mut scratch.tmp,
                    &mut scratch.acc,
                );
                if run.dx_min == 0 {
                    for i in 0..wpr {
                        dst_row[i] &= scratch.acc[i];
                    }
                } else if run.dx_min > 0 {
                    shift_right_into(&mut scratch.tmp, &scratch.acc, run.dx_min as usize, nx);
                    for i in 0..wpr {
                        dst_row[i] &= scratch.tmp[i];
                    }
                } else {
                    let sh = (-i64::from(run.dx_min)) as usize;
                    shift_left_into(&mut scratch.tmp, &scratch.acc, sh, nx, last_mask);
                    for i in 0..wpr {
                        dst_row[i] &= scratch.tmp[i];
                    }
                }
                if dst_row.iter().all(|&w| w == 0) {
                    break;
                }
            }
        }
    }

    pub(crate) fn dilate_bits(
        &self,
        src: &[u64],
        dst: &mut [u64],
        nx: usize,
        ny: usize,
        scratch: &mut RowScratch,
    ) {
        let wpr = words_per_row(nx);
        debug_assert_eq!(src.len(), ny * wpr);
        debug_assert_eq!(dst.len(), ny * wpr);
        dst.fill(0);
        if nx == 0 || ny == 0 || self.runs.is_empty() {
            return;
        }
        let last_mask = row_last_mask(nx);
        scratch.ensure(wpr);
        for iy in 0..ny {
            let dst_row = &mut dst[iy * wpr..(iy + 1) * wpr];
            for &run in &self.runs {
                let sy = iy as i64 - i64::from(run.dy);
                if sy < 0 || sy >= ny as i64 {
                    continue;
                }
                let src_row = &src[sy as usize * wpr..(sy as usize + 1) * wpr];
                if src_row.iter().all(|&w| w == 0) {
                    continue;
                }
                // Non-negative dx part `[a..=b]`: out[x] |= OR_{dx=a..=b} src[x - dx].
                let a_pos = run.dx_min.max(0);
                if a_pos <= run.dx_max {
                    let len = (i64::from(run.dx_max) - i64::from(a_pos) + 1) as usize;
                    run_or_left(
                        src_row,
                        len,
                        nx,
                        last_mask,
                        &mut scratch.cur,
                        &mut scratch.tmp,
                        &mut scratch.acc,
                    );
                    if a_pos == 0 {
                        for i in 0..wpr {
                            dst_row[i] |= scratch.acc[i];
                        }
                    } else {
                        shift_left_into(
                            &mut scratch.tmp,
                            &scratch.acc,
                            a_pos as usize,
                            nx,
                            last_mask,
                        );
                        for i in 0..wpr {
                            dst_row[i] |= scratch.tmp[i];
                        }
                    }
                }
                // Negative dx part `[a..=b]` with `b <= -1`: out[x] |= OR_{k=-b..=-a} src[x + k].
                let b_neg = run.dx_max.min(-1);
                if run.dx_min <= b_neg {
                    let c = (-i64::from(b_neg)) as usize;
                    let len = (i64::from(b_neg) - i64::from(run.dx_min) + 1) as usize;
                    run_or_right(
                        src_row,
                        len,
                        nx,
                        &mut scratch.cur,
                        &mut scratch.tmp,
                        &mut scratch.acc,
                    );
                    shift_right_into(&mut scratch.tmp, &scratch.acc, c, nx);
                    for i in 0..wpr {
                        dst_row[i] |= scratch.tmp[i];
                    }
                }
            }
        }
    }

    pub(crate) fn open_bits_into(&self, nx: usize, ny: usize, scratch: &mut MorphScratch) {
        let wpr = words_per_row(nx);
        let words = ny * wpr;
        scratch.ensure(nx, ny);
        self.erode_bits(
            &scratch.in_bits[..words],
            &mut scratch.mid_bits[..words],
            nx,
            ny,
            &mut scratch.row,
        );
        self.dilate_bits(
            &scratch.mid_bits[..words],
            &mut scratch.out_bits[..words],
            nx,
            ny,
            &mut scratch.row,
        );
    }
}

#[derive(Clone, Default)]
pub(crate) struct RowScratch {
    cur: Vec<u64>,
    tmp: Vec<u64>,
    acc: Vec<u64>,
}

impl RowScratch {
    fn ensure(&mut self, wpr: usize) {
        if self.cur.len() != wpr {
            self.cur.resize(wpr, 0);
            self.tmp.resize(wpr, 0);
            self.acc.resize(wpr, 0);
        }
    }
}

/// Reusable bitset scratch buffers for repeated per-bench morphological openings.
#[derive(Clone, Default)]
pub(crate) struct MorphScratch {
    pub(crate) in_bits: Vec<u64>,
    mid_bits: Vec<u64>,
    pub(crate) out_bits: Vec<u64>,
    row: RowScratch,
}

impl MorphScratch {
    pub(crate) fn ensure(&mut self, nx: usize, ny: usize) {
        let wpr = words_per_row(nx);
        let words = ny * wpr;
        if self.in_bits.len() != words {
            self.in_bits.resize(words, 0);
            self.mid_bits.resize(words, 0);
            self.out_bits.resize(words, 0);
        }
        self.row.ensure(wpr);
    }

    #[inline]
    pub(crate) fn clear_input(&mut self) {
        self.in_bits.fill(0);
    }

    #[inline]
    pub(crate) fn set_input(&mut self, cell: usize, nx: usize) {
        let wpr = words_per_row(nx);
        let iy = cell / nx;
        let ix = cell - iy * nx;
        self.in_bits[iy * wpr + (ix >> 6)] |= 1u64 << (ix & 63);
    }

    #[inline]
    pub(crate) fn get_output(&self, cell: usize, nx: usize) -> bool {
        let wpr = words_per_row(nx);
        let iy = cell / nx;
        let ix = cell - iy * nx;
        ((self.out_bits[iy * wpr + (ix >> 6)] >> (ix & 63)) & 1) != 0
    }
}

#[inline]
pub(crate) fn words_per_row(nx: usize) -> usize {
    nx.div_ceil(64)
}

#[inline]
fn row_last_mask(nx: usize) -> u64 {
    let rem = nx & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

fn pack_mask(mask: &[bool], nx: usize, ny: usize, bits: &mut [u64]) {
    let wpr = words_per_row(nx);
    bits.fill(0);
    for iy in 0..ny {
        let row_src = &mask[iy * nx..(iy + 1) * nx];
        let row_dst = &mut bits[iy * wpr..(iy + 1) * wpr];
        for (w, word) in row_dst.iter_mut().enumerate() {
            let base = w * 64;
            let end = (base + 64).min(nx);
            let mut v = 0u64;
            for (b, &on) in row_src[base..end].iter().enumerate() {
                v |= u64::from(on) << b;
            }
            *word = v;
        }
    }
}

fn unpack_mask(bits: &[u64], nx: usize, ny: usize, out: &mut [bool]) {
    let wpr = words_per_row(nx);
    for iy in 0..ny {
        let row_src = &bits[iy * wpr..(iy + 1) * wpr];
        let row_dst = &mut out[iy * nx..(iy + 1) * nx];
        for (w, &word) in row_src.iter().enumerate() {
            let base = w * 64;
            let end = (base + 64).min(nx);
            let mut v = word;
            for cell in &mut row_dst[base..end] {
                *cell = (v & 1) != 0;
                v >>= 1;
            }
        }
    }
}

/// `dst[x] = src[x + shift]` (0 when `x + shift >= nx`).
#[inline]
fn shift_right_into(dst: &mut [u64], src: &[u64], shift: usize, nx: usize) {
    let wpr = dst.len();
    if shift >= nx {
        dst.fill(0);
        return;
    }
    let ws = shift >> 6;
    let bs = shift & 63;
    if bs == 0 {
        let keep = wpr - ws;
        dst[..keep].copy_from_slice(&src[ws..wpr]);
        dst[keep..].fill(0);
    } else {
        let inv = 64 - bs;
        let keep = wpr - ws;
        for w in 0..keep {
            let lo = src[w + ws] >> bs;
            let hi = if w + ws + 1 < wpr {
                src[w + ws + 1] << inv
            } else {
                0
            };
            dst[w] = lo | hi;
        }
        dst[keep..].fill(0);
    }
}

/// `dst[x] = src[x - shift]` (0 when `x < shift`), with padding bits above `nx` cleared.
#[inline]
fn shift_left_into(dst: &mut [u64], src: &[u64], shift: usize, nx: usize, last_mask: u64) {
    let wpr = dst.len();
    if shift >= nx {
        dst.fill(0);
        return;
    }
    let ws = shift >> 6;
    let bs = shift & 63;
    dst[..ws].fill(0);
    if bs == 0 {
        dst[ws..wpr].copy_from_slice(&src[..(wpr - ws)]);
    } else {
        let inv = 64 - bs;
        for w in ws..wpr {
            let lo = src[w - ws] << bs;
            let hi = if w > ws { src[w - ws - 1] >> inv } else { 0 };
            dst[w] = lo | hi;
        }
    }
    dst[wpr - 1] &= last_mask;
}

/// `acc[x] = AND_{k=0..len} src[x + k]` (out-of-bounds = 0) in O(log len) word shifts.
fn run_and_right(
    src: &[u64],
    len: usize,
    nx: usize,
    cur: &mut [u64],
    tmp: &mut [u64],
    acc: &mut [u64],
) {
    let wpr = src.len();
    if len > nx {
        acc.fill(0);
        return;
    }
    if len == 1 {
        acc.copy_from_slice(src);
        return;
    }
    cur.copy_from_slice(src);
    let mut rem = len;
    let mut step = 1usize;
    let mut acc_init = false;
    let mut acc_shift = 0usize;
    while rem > 0 {
        if rem & 1 != 0 {
            if !acc_init {
                acc.copy_from_slice(cur);
                acc_init = true;
                acc_shift = step;
            } else {
                shift_right_into(tmp, cur, acc_shift, nx);
                for i in 0..wpr {
                    acc[i] &= tmp[i];
                }
                acc_shift += step;
            }
        }
        rem >>= 1;
        if rem > 0 {
            shift_right_into(tmp, cur, step, nx);
            for i in 0..wpr {
                cur[i] &= tmp[i];
            }
            step <<= 1;
        }
    }
}

/// `acc[x] = OR_{k=0..len} src[x - k]` (out-of-bounds = 0) in O(log len) word shifts.
fn run_or_left(
    src: &[u64],
    len: usize,
    nx: usize,
    last_mask: u64,
    cur: &mut [u64],
    tmp: &mut [u64],
    acc: &mut [u64],
) {
    let wpr = src.len();
    let len = len.min(nx);
    if len == 1 {
        acc.copy_from_slice(src);
        return;
    }
    cur.copy_from_slice(src);
    let mut rem = len;
    let mut step = 1usize;
    let mut acc_init = false;
    let mut acc_shift = 0usize;
    while rem > 0 {
        if rem & 1 != 0 {
            if !acc_init {
                acc.copy_from_slice(cur);
                acc_init = true;
                acc_shift = step;
            } else {
                shift_left_into(tmp, cur, acc_shift, nx, last_mask);
                for i in 0..wpr {
                    acc[i] |= tmp[i];
                }
                acc_shift += step;
            }
        }
        rem >>= 1;
        if rem > 0 {
            shift_left_into(tmp, cur, step, nx, last_mask);
            for i in 0..wpr {
                cur[i] |= tmp[i];
            }
            step <<= 1;
        }
    }
}

/// `acc[x] = OR_{k=0..len} src[x + k]` (out-of-bounds = 0) in O(log len) word shifts.
fn run_or_right(
    src: &[u64],
    len: usize,
    nx: usize,
    cur: &mut [u64],
    tmp: &mut [u64],
    acc: &mut [u64],
) {
    let wpr = src.len();
    let len = len.min(nx);
    if len == 1 {
        acc.copy_from_slice(src);
        return;
    }
    cur.copy_from_slice(src);
    let mut rem = len;
    let mut step = 1usize;
    let mut acc_init = false;
    let mut acc_shift = 0usize;
    while rem > 0 {
        if rem & 1 != 0 {
            if !acc_init {
                acc.copy_from_slice(cur);
                acc_init = true;
                acc_shift = step;
            } else {
                shift_right_into(tmp, cur, acc_shift, nx);
                for i in 0..wpr {
                    acc[i] |= tmp[i];
                }
                acc_shift += step;
            }
        }
        rem >>= 1;
        if rem > 0 {
            shift_right_into(tmp, cur, step, nx);
            for i in 0..wpr {
                cur[i] |= tmp[i];
            }
            step <<= 1;
        }
    }
}

/// Cells whose whole disc lies inside `mask`.
pub fn erode(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    debug_assert_eq!(mask.len(), nx * ny);
    let mut out = vec![false; nx * ny];
    if nx == 0 || ny == 0 {
        return out;
    }
    let runs = DiscRuns::new(disc);
    let wpr = words_per_row(nx);
    let mut src_bits = vec![0u64; ny * wpr];
    let mut dst_bits = vec![0u64; ny * wpr];
    let mut row = RowScratch::default();
    pack_mask(mask, nx, ny, &mut src_bits);
    runs.erode_bits(&src_bits, &mut dst_bits, nx, ny, &mut row);
    unpack_mask(&dst_bits, nx, ny, &mut out);
    out
}

/// Union of the discs centred on the cells of `mask`.
pub fn dilate(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    debug_assert_eq!(mask.len(), nx * ny);
    let mut out = vec![false; nx * ny];
    if nx == 0 || ny == 0 {
        return out;
    }
    let runs = DiscRuns::new(disc);
    let wpr = words_per_row(nx);
    let mut src_bits = vec![0u64; ny * wpr];
    let mut dst_bits = vec![0u64; ny * wpr];
    let mut row = RowScratch::default();
    pack_mask(mask, nx, ny, &mut src_bits);
    runs.dilate_bits(&src_bits, &mut dst_bits, nx, ny, &mut row);
    unpack_mask(&dst_bits, nx, ny, &mut out);
    out
}

/// Morphological opening `(mask - disc) + disc`: the union of every disc that fits
/// inside `mask`, always a subset of `mask`.
pub fn open(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
    debug_assert_eq!(mask.len(), nx * ny);
    let mut out = vec![false; nx * ny];
    let runs = DiscRuns::new(disc);
    let mut scratch = MorphScratch::default();
    open_into(mask, nx, ny, &runs, &mut scratch, &mut out);
    out
}

pub(crate) fn open_into(
    mask: &[bool],
    nx: usize,
    ny: usize,
    runs: &DiscRuns,
    scratch: &mut MorphScratch,
    out: &mut [bool],
) {
    debug_assert_eq!(mask.len(), nx * ny);
    debug_assert_eq!(out.len(), nx * ny);
    if nx == 0 || ny == 0 {
        return;
    }
    scratch.ensure(nx, ny);
    pack_mask(mask, nx, ny, &mut scratch.in_bits);
    runs.open_bits_into(nx, ny, scratch);
    unpack_mask(&scratch.out_bits, nx, ny, out);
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

/// Exact per-bench minimum-width selection.
///
/// Over the cells of `mask`, binaries `x_b` (cell kept) and `y_c` (disc centred
/// on `c` active, for every `c` whose disc fits inside `mask`) solve
/// `max sum w_b x_b` subject to `y_c <= x_b` for each cell `b` of disc `c` and
/// `x_b <= sum_{c covers b} y_c`. Every feasible `x` is a union of discs inside
/// `mask`. Because `weights` are required to be strictly positive on every cell
/// covered by an in-mask disc, activating every in-mask disc (`x = open(mask)`)
/// is feasible and achieves the unique global maximum `sum_{b in open(mask)} w_b`.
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
    settings.validate()?;
    let opened = open(mask, nx, ny, disc);
    for (b, &on) in opened.iter().enumerate() {
        if on {
            let w = weights[b];
            if !(w.is_finite() && w > 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "minimum-width weight of bench cell {b} must be finite and > 0; got {w}"
                )));
            }
        }
    }
    Ok(opened)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_solver::{BranchAndBoundSolver, MipModel, Sense};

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

    fn shifted_ref(ix: usize, iy: usize, d: (i32, i32), nx: usize, ny: usize) -> Option<usize> {
        let x = ix as i64 + i64::from(d.0);
        let y = iy as i64 + i64::from(d.1);
        if x < 0 || y < 0 || x >= nx as i64 || y >= ny as i64 {
            return None;
        }
        Some(x as usize + nx * y as usize)
    }

    fn erode_ref(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
        let mut out = vec![false; nx * ny];
        for iy in 0..ny {
            for ix in 0..nx {
                let c = ix + nx * iy;
                if mask[c] {
                    out[c] = disc
                        .iter()
                        .all(|&d| shifted_ref(ix, iy, d, nx, ny).is_some_and(|s| mask[s]));
                }
            }
        }
        out
    }

    fn dilate_ref(mask: &[bool], nx: usize, ny: usize, disc: &[(i32, i32)]) -> Vec<bool> {
        let mut out = vec![false; nx * ny];
        for iy in 0..ny {
            for ix in 0..nx {
                if mask[ix + nx * iy] {
                    for &d in disc {
                        if let Some(s) = shifted_ref(ix, iy, d, nx, ny) {
                            out[s] = true;
                        }
                    }
                }
            }
        }
        out
    }

    fn solve_mip_reference(
        mask: &[bool],
        weights: &[f64],
        nx: usize,
        ny: usize,
        disc: &[(i32, i32)],
        settings: &MipSettings,
    ) -> Vec<bool> {
        let cells = nx * ny;
        let centres = erode_ref(mask, nx, ny, disc);
        let disc_cells = |c: usize| {
            let (ix, iy) = (c % nx, c / nx);
            disc.iter()
                .filter_map(move |&d| shifted_ref(ix, iy, d, nx, ny))
        };
        let mut covered = vec![false; cells];
        for c in 0..cells {
            if centres[c] {
                for s in disc_cells(c) {
                    covered[s] = true;
                }
            }
        }
        let members: Vec<usize> = (0..cells).filter(|&c| covered[c]).collect();
        if members.is_empty() {
            return vec![false; cells];
        }
        let mut mip = MipModel::new(Sense::Maximize);
        let mut xcol = std::collections::HashMap::with_capacity(members.len());
        for &b in &members {
            xcol.insert(b, mip.add_binary(weights[b]).unwrap());
        }
        let mut cover: std::collections::HashMap<usize, Vec<usize>> = Default::default();
        for &c in &members {
            if !centres[c] {
                continue;
            }
            let y = mip.add_binary(0.0).unwrap();
            for s in disc_cells(c) {
                mip.add_row(f64::NEG_INFINITY, 0.0, &[(y, 1.0), (xcol[&s], -1.0)])
                    .unwrap();
                cover.entry(s).or_default().push(y);
            }
        }
        for &b in &members {
            let mut row = vec![(xcol[&b], 1.0)];
            row.extend(cover[&b].iter().map(|&y| (y, -1.0)));
            mip.add_row(f64::NEG_INFINITY, 0.0, &row).unwrap();
        }
        let sol = BranchAndBoundSolver::new(*settings).solve(&mip).unwrap();
        let x = sol.x.unwrap();
        let mut out = vec![false; cells];
        for &b in &members {
            out[b] = x[xcol[&b]] > 0.5;
        }
        out
    }

    #[test]
    fn disc_of_three_cells_is_a_3x3_square_at_10_m() {
        assert_eq!(disc_offsets(30.0, 10.0, 10.0).len(), 9);
        assert_eq!(disc_offsets(10.0, 10.0, 10.0), vec![(0, 0)]);
        // 20 m on 10 m blocks is a 2x2 square (4 cells) rather than a 3-cell-wide plus.
        assert_eq!(disc_offsets(20.0, 10.0, 10.0).len(), 4);
        assert_eq!(disc_offsets(19.9, 10.0, 10.0).len(), 4);
        // A 20 m x 20 m (2x2) ore square survives opening at 20 m width.
        let (sq, nx, ny) = grid(&["....", ".##.", ".##.", "...."]);
        assert_eq!(open(&sq, nx, ny, &disc_offsets(20.0, 10.0, 10.0)), sq);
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
        assert!(o[1 + nx]);
        assert!(o[2 + nx]);
        assert_eq!(open(&o, nx, ny, &disc), o);
    }

    #[test]
    fn bitset_morphology_matches_scalar_reference_across_word_boundaries_and_arbitrary_discs() {
        let mut state = 0x5EED_0042_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let asymmetric: Vec<(i32, i32)> = vec![(-3, -1), (-2, -1), (0, 0), (1, 0), (2, 0), (4, 1)];
        let no_origin: Vec<(i32, i32)> = vec![(-2, 0), (-1, 0), (1, 0), (2, 0)];
        let wide: Vec<(i32, i32)> = (-7..=7).map(|dx| (dx, 0)).collect();
        let discs: Vec<Vec<(i32, i32)>> = vec![
            vec![],
            vec![(0, 0)],
            disc_offsets(20.0, 10.0, 10.0),
            disc_offsets(50.0, 10.0, 10.0),
            asymmetric,
            no_origin,
            wide,
        ];
        for &(nx, ny) in &[(1, 1), (5, 4), (63, 7), (64, 6), (65, 8), (130, 11)] {
            let mask: Vec<bool> = (0..nx * ny).map(|_| (next() >> 62) != 0).collect();
            for disc in &discs {
                assert_eq!(
                    erode(&mask, nx, ny, disc),
                    erode_ref(&mask, nx, ny, disc),
                    "erode nx={nx} ny={ny} disc={disc:?}"
                );
                assert_eq!(
                    dilate(&mask, nx, ny, disc),
                    dilate_ref(&mask, nx, ny, disc),
                    "dilate nx={nx} ny={ny} disc={disc:?}"
                );
                let ref_open = dilate_ref(&erode_ref(&mask, nx, ny, disc), nx, ny, disc);
                assert_eq!(
                    open(&mask, nx, ny, disc),
                    ref_open,
                    "open nx={nx} ny={ny} disc={disc:?}"
                );
            }
        }
    }

    #[test]
    fn mip_with_positive_weights_matches_branch_and_bound_exact_optimum() {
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
        let exact_mip = solve_mip_reference(&m, &w, nx, ny, &disc, &settings);
        assert_eq!(x, exact_mip);
        assert_eq!(x, open(&m, nx, ny, &disc));

        // Validation errors are still enforced.
        let mut bad_w = w.clone();
        bad_w[0] = 0.0;
        assert!(min_width_mip(&m, &bad_w, nx, ny, &disc, &settings).is_err());
        let bad_settings = MipSettings {
            rel_gap: -1.0,
            ..MipSettings::default()
        };
        assert!(min_width_mip(&m, &w, nx, ny, &disc, &bad_settings).is_err());
    }
}
