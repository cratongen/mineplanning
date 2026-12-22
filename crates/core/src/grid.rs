use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use crate::error::MineplanningError;
use crate::rng::splitmix64_mix;

/// Fast zero-dependency hasher for `u64` parent cell indices in sparse masked grids.
#[derive(Clone, Copy, Debug, Default)]
struct SplitMixBuildHasher;

struct SplitMixHasher(u64);

impl BuildHasher for SplitMixBuildHasher {
    type Hasher = SplitMixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SplitMixHasher(0)
    }
}

impl Hasher for SplitMixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for &b in bytes {
            acc = splitmix64_mix(acc ^ u64::from(b));
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = splitmix64_mix(i);
    }
}

/// Branchless exact unsigned division of any `u64` by a non-zero `u32` using a
/// Granlund-Montgomery reciprocal multiplier (zero hardware `div` instructions).
#[derive(Clone, Copy, Debug)]
struct FastDivU32 {
    d: u64,
    m_lo: u64,
    sh1: u32,
    sh2: u32,
}

impl FastDivU32 {
    const fn new(d: u32) -> Self {
        debug_assert!(d >= 1);
        let d64 = d as u64;
        if d == 1 {
            return Self {
                d: 1,
                m_lo: 0,
                sh1: 0,
                sh2: 0,
            };
        }
        // l = ceil(log2(d)), so 2^(l-1) < d <= 2^l and 1 <= l <= 32.
        let l = 32 - (d - 1).leading_zeros();
        let d128 = d64 as u128;
        // m = ceil(2^(64 + l) / d) = 2^64 + m_lo, with 0 <= m_lo < 2^64.
        let m = (1u128 << (64 + l)).div_ceil(d128);
        let m_lo = (m - (1u128 << 64)) as u64;
        Self {
            d: d64,
            m_lo,
            sh1: 1,
            sh2: l - 1,
        }
    }

    #[inline]
    fn div_rem(&self, x: u64) -> (u64, u32) {
        let t = ((u128::from(x) * u128::from(self.m_lo)) >> 64) as u64;
        let q = (((x - t) >> self.sh1) + t) >> self.sh2;
        let r = (x - q * self.d) as u32;
        (q, r)
    }
}

/// `regular` is one node per parent cell. `masked` keeps a strictly increasing
/// subset of those cells. Sub-blocked models are [`SubBlocks`] of a regular parent grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Regular,
    Masked,
}

/// Axis-aligned parent grid. `origin` is the minimum corner of cell `(0, 0, 0)`.
/// Node `0..n` follows column order: masked rows, or x-fastest parent cells.
#[derive(Clone, Debug)]
pub struct BlockGrid {
    pub origin: [f64; 3],
    pub size: [f64; 3],
    pub count: [u32; 3],
    pub rotation: [f64; 3],
    pub layout: Layout,
    /// Parent linear index of each masked row. Empty when `layout` is regular.
    index: Vec<u64>,
    lookup: Lookup,
    div_nx: FastDivU32,
    div_ny: FastDivU32,
    /// Clamped axis bounds `count[k].min(0x8000_0000)` so `node_at` rejects both
    /// negative and out-of-range `i32` coordinates in 3 unsigned comparisons.
    bound: [u32; 3],
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

/// Parent linear index to node id.
#[derive(Clone, Debug)]
enum Lookup {
    /// A regular layout: the node id is the parent index.
    Identity,
    /// One entry per parent cell, `ABSENT` where the mask has no block.
    Dense(Vec<u32>),
    Sparse(HashMap<u64, u32, SplitMixBuildHasher>),
}

const ABSENT: u32 = u32::MAX;

/// Parent cells per masked block up to which the 4-byte dense table is no bigger than the hash
/// map, whose 16-byte entries fill at most 7/8 of the slots.
const DENSE_RATIO: u64 = 4;

impl BlockGrid {
    pub fn regular(
        origin: [f64; 3],
        size: [f64; 3],
        count: [u32; 3],
        rotation: [f64; 3],
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> Result<Self, MineplanningError> {
        check_geometry(origin, size, count, rotation)?;
        let n = n_parent(count)?;
        if n > u64::from(u32::MAX) {
            return Err(MineplanningError::InvalidInput(format!(
                "block count {n} exceeds the u32 node ids of a precedence graph"
            )));
        }
        Ok(Self {
            origin,
            size,
            count,
            rotation,
            layout: Layout::Regular,
            index: Vec::new(),
            lookup: Lookup::Identity,
            div_nx: FastDivU32::new(count[0]),
            div_ny: FastDivU32::new(count[1]),
            bound: [
                count[0].min(0x8000_0000),
                count[1].min(0x8000_0000),
                count[2].min(0x8000_0000),
            ],
            crs,
            length_unit,
        })
    }

    pub fn masked(
        origin: [f64; 3],
        size: [f64; 3],
        count: [u32; 3],
        rotation: [f64; 3],
        index: Vec<u64>,
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> Result<Self, MineplanningError> {
        check_geometry(origin, size, count, rotation)?;
        let parent_n = n_parent(count)?;
        if index.len() > u32::MAX as usize {
            return Err(MineplanningError::InvalidInput(format!(
                "masked block count {} exceeds the u32 node ids of a precedence graph",
                index.len()
            )));
        }
        let mut lookup = if parent_n / DENSE_RATIO <= index.len() as u64 {
            Lookup::Dense(vec![ABSENT; parent_n as usize])
        } else {
            Lookup::Sparse(HashMap::with_capacity_and_hasher(
                index.len(),
                SplitMixBuildHasher,
            ))
        };
        let mut prev: Option<u64> = None;
        for (row, &parent) in index.iter().enumerate() {
            if parent >= parent_n {
                return Err(MineplanningError::InvalidInput(format!(
                    "masked index[{row}] = {parent} is outside the parent grid of {parent_n} cells"
                )));
            }
            if let Some(p) = prev
                && parent <= p
            {
                return Err(MineplanningError::InvalidInput(format!(
                    "masked index is not strictly increasing at row {row}"
                )));
            }
            prev = Some(parent);
            match &mut lookup {
                Lookup::Dense(table) => table[parent as usize] = row as u32,
                Lookup::Sparse(map) => {
                    map.insert(parent, row as u32);
                }
                Lookup::Identity => {}
            }
        }
        Ok(Self {
            origin,
            size,
            count,
            rotation,
            layout: Layout::Masked,
            index,
            lookup,
            div_nx: FastDivU32::new(count[0]),
            div_ny: FastDivU32::new(count[1]),
            bound: [
                count[0].min(0x8000_0000),
                count[1].min(0x8000_0000),
                count[2].min(0x8000_0000),
            ],
            crs,
            length_unit,
        })
    }

    #[inline]
    pub fn n_blocks(&self) -> usize {
        match self.layout {
            Layout::Regular => {
                self.count[0] as usize * self.count[1] as usize * self.count[2] as usize
            }
            Layout::Masked => self.index.len(),
        }
    }

    #[inline]
    pub fn nx(&self) -> u32 {
        self.count[0]
    }

    #[inline]
    pub fn ny(&self) -> u32 {
        self.count[1]
    }

    #[inline]
    pub fn nz(&self) -> u32 {
        self.count[2]
    }

    /// `(nz, ny, nx)`, the C-contiguous 3D view of a regular column.
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nz() as usize, self.ny() as usize, self.nx() as usize)
    }

    #[inline]
    pub fn cell_volume(&self) -> f64 {
        self.size[0] * self.size[1] * self.size[2]
    }

    /// `z0 + (nz - 0.5) * dz`, the default depth-cost reference.
    #[inline]
    pub fn top_centroid_z(&self) -> f64 {
        let nz = self.nz();
        self.origin[2] + (f64::from(nz) - 0.5) * self.size[2]
    }

    #[inline]
    pub fn centroid_z(&self, iz: u32) -> f64 {
        self.origin[2] + (f64::from(iz) + 0.5) * self.size[2]
    }

    #[inline]
    pub fn parent_linear(&self, ix: u32, iy: u32, iz: u32) -> u64 {
        let nx = u64::from(self.nx());
        let ny = u64::from(self.ny());
        u64::from(ix) + nx * (u64::from(iy) + ny * u64::from(iz))
    }

    #[inline]
    pub fn ijk(&self, parent: u64) -> (u32, u32, u32) {
        let (q, ix) = self.div_nx.div_rem(parent);
        let (iz, iy) = self.div_ny.div_rem(q);
        (ix, iy, iz as u32)
    }

    #[inline]
    pub fn ijk_of_node(&self, node: usize) -> (u32, u32, u32) {
        match self.layout {
            Layout::Regular => self.ijk(node as u64),
            Layout::Masked => self.ijk(self.index[node]),
        }
    }

    /// Contiguous node-index range for bench `iz` (nodes are ordered by ascending `parent_linear`).
    #[inline]
    pub fn bench_node_range(&self, iz: u32) -> std::ops::Range<usize> {
        let per = u64::from(self.nx()) * u64::from(self.ny());
        let lo = u64::from(iz) * per;
        let hi = lo + per;
        match self.layout {
            Layout::Regular => {
                let n = self.n_blocks() as u64;
                (lo.min(n) as usize)..(hi.min(n) as usize)
            }
            Layout::Masked => {
                let a = self.index.partition_point(|&p| p < lo);
                let b = self.index.partition_point(|&p| p < hi);
                a..b
            }
        }
    }

    /// Rejects tilted grids (non-zero dip or rake) and returns the grid's vertical azimuth.
    #[inline]
    pub fn check_level_benches(&self, context: &str) -> Result<f64, MineplanningError> {
        if self.rotation[1] != 0.0 || self.rotation[2] != 0.0 {
            return Err(MineplanningError::InvalidInput(format!(
                "{context} need level benches; the grid rotation has dip {} and rake {}",
                self.rotation[1], self.rotation[2]
            )));
        }
        Ok(self.rotation[0])
    }

    /// Node id of parent cell `(ix, iy, iz)`, or `None` when the cell is outside
    /// the grid or absent from a mask.
    #[inline]
    pub fn node_at(&self, ix: i32, iy: i32, iz: i32) -> Option<u32> {
        let (ux, uy, uz) = (ix as u32, iy as u32, iz as u32);
        if ux >= self.bound[0] || uy >= self.bound[1] || uz >= self.bound[2] {
            return None;
        }
        let parent = self.parent_linear(ux, uy, uz);
        match &self.lookup {
            Lookup::Identity => Some(parent as u32),
            Lookup::Dense(table) => {
                let node = table[parent as usize];
                if node != ABSENT { Some(node) } else { None }
            }
            Lookup::Sparse(map) => map.get(&parent).copied(),
        }
    }
}

fn check_geometry(
    origin: [f64; 3],
    size: [f64; 3],
    count: [u32; 3],
    rotation: [f64; 3],
) -> Result<(), MineplanningError> {
    for (i, v) in origin.iter().enumerate() {
        if !v.is_finite() {
            return Err(MineplanningError::InvalidInput(format!(
                "origin[{i}] is not finite"
            )));
        }
    }
    for (i, v) in size.iter().enumerate() {
        if !v.is_finite() || *v <= 0.0 {
            return Err(MineplanningError::InvalidInput(format!(
                "size[{i}] must be finite and > 0"
            )));
        }
    }
    for (i, v) in count.iter().enumerate() {
        if *v < 1 {
            return Err(MineplanningError::InvalidInput(format!(
                "count[{i}] must be >= 1"
            )));
        }
    }
    for (i, v) in rotation.iter().enumerate() {
        if !v.is_finite() {
            return Err(MineplanningError::InvalidInput(format!(
                "rotation[{i}] is not finite"
            )));
        }
    }
    Ok(())
}

fn n_parent(count: [u32; 3]) -> Result<u64, MineplanningError> {
    let n = u64::from(count[0])
        .checked_mul(u64::from(count[1]))
        .and_then(|n| n.checked_mul(u64::from(count[2])))
        .ok_or_else(|| {
            MineplanningError::InvalidInput(
                "nx * ny * nz does not fit in a signed 64-bit integer".into(),
            )
        })?;
    if n > i64::MAX as u64 {
        return Err(MineplanningError::InvalidInput(
            "nx * ny * nz does not fit in a signed 64-bit integer".into(),
        ));
    }
    Ok(n)
}

/// Sub-blocks of a parent grid, the protocol's `subblocked` layout. Sub-block `i` lies in
/// parent cell `parent[i]`, a linear index over the whole parent grid, and spans
/// `lo[i]..hi[i]` along the grid axes in fractions of that cell.
#[derive(Clone, Debug, PartialEq)]
pub struct SubBlocks {
    parent: Vec<u64>,
    lo: Vec<[f64; 3]>,
    hi: Vec<[f64; 3]>,
}

impl SubBlocks {
    /// Checks that `parent` is non-decreasing and inside `grid`, that each extent lies in
    /// its cell, and that the sub-blocks of a cell neither exceed its volume nor overlap.
    pub fn new(
        grid: &BlockGrid,
        parent: Vec<u64>,
        lo: Vec<[f64; 3]>,
        hi: Vec<[f64; 3]>,
    ) -> Result<Self, MineplanningError> {
        let n = parent.len();
        if lo.len() != n || hi.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "parent, lo and hi need one row per sub-block; got {n}, {} and {}",
                lo.len(),
                hi.len()
            )));
        }
        let n_cells = n_parent(grid.count)?;
        let mut held = 0.0;
        let mut cell_start = 0usize;
        for i in 0..n {
            let p = parent[i];
            if p >= n_cells {
                return Err(MineplanningError::InvalidInput(format!(
                    "sub-block {i} has parent {p} outside the parent grid of {n_cells} cells"
                )));
            }
            if i > 0 && p < parent[i - 1] {
                return Err(MineplanningError::InvalidInput(format!(
                    "sub-block parents must be non-decreasing; row {i} breaks the order"
                )));
            }
            if i == 0 || p != parent[i - 1] {
                held = 0.0;
                cell_start = i;
            }
            let (a, b) = (lo[i], hi[i]);
            if (0..3).any(|k| !(a[k] >= 0.0 && a[k] < b[k] && b[k] <= 1.0)) {
                return Err(MineplanningError::InvalidInput(format!(
                    "sub-block {i} must satisfy 0 <= lo < hi <= 1 on every axis; got {a:?} and {b:?}"
                )));
            }
            held += (0..3).map(|k| b[k] - a[k]).product::<f64>();
            // Extents read from float32 offsets and scales add up to 1 within about 1e-7.
            if held > 1.0 + 1e-6 {
                return Err(MineplanningError::InvalidInput(format!(
                    "the sub-blocks of parent cell {p} hold more than its volume, so they overlap"
                )));
            }
            for j in cell_start..i {
                let (c, d) = (lo[j], hi[j]);
                if (0..3).all(|k| a[k].max(c[k]) + 1e-6 < b[k].min(d[k])) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "sub-blocks {j} and {i} of parent cell {p} overlap"
                    )));
                }
            }
        }
        Ok(Self { parent, lo, hi })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    #[inline]
    pub fn parent(&self) -> &[u64] {
        &self.parent
    }

    #[inline]
    pub fn lo(&self) -> &[[f64; 3]] {
        &self.lo
    }

    #[inline]
    pub fn hi(&self) -> &[[f64; 3]] {
        &self.hi
    }

    /// Rows of the sub-blocks in parent cell `p`.
    #[inline]
    pub fn of_parent(&self, p: u64) -> std::ops::Range<usize> {
        self.parent.partition_point(|&q| q < p)..self.parent.partition_point(|&q| q <= p)
    }

    /// Volume of sub-block `i` on `grid`.
    #[inline]
    pub fn volume(&self, grid: &BlockGrid, i: usize) -> f64 {
        let lo = self.lo[i];
        let hi = self.hi[i];
        let dx = (hi[0] - lo[0]) * grid.size[0];
        let dy = (hi[1] - lo[1]) * grid.size[1];
        let dz = (hi[2] - lo[2]) * grid.size[2];
        dx * dy * dz
    }

    /// Centroid elevation of sub-block `i` on `grid` (a turn about the vertical leaves it).
    #[inline]
    pub fn centroid_z(&self, grid: &BlockGrid, i: usize) -> f64 {
        let iz = grid.ijk(self.parent[i]).2;
        grid.origin[2] + (f64::from(iz) + 0.5 * (self.lo[i][2] + self.hi[i][2])) * grid.size[2]
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockGrid, FastDivU32, SubBlocks};
    use crate::rng::splitmix64_mix;

    #[test]
    fn fast_div_matches_exact_division_and_remainder() {
        let divisors = [
            1u32,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            10,
            15,
            16,
            17,
            31,
            32,
            63,
            64,
            100,
            255,
            256,
            1000,
            65535,
            65536,
            1_000_000,
            0x7FFF_FFFF,
            0x8000_0000,
            u32::MAX - 1,
            u32::MAX,
        ];
        let mut xs = vec![
            0u64,
            1,
            2,
            3,
            6,
            7,
            8,
            u64::from(u32::MAX) - 1,
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
            (1u64 << 40) - 1,
            1u64 << 40,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        for i in 0..256u64 {
            xs.push(splitmix64_mix(0xD1B5_4A32_D192_ED03 ^ i));
        }
        for &d in &divisors {
            let fd = FastDivU32::new(d);
            let d64 = u64::from(d);
            for &x in &xs {
                let (q, r) = fd.div_rem(x);
                assert_eq!(q, x / d64, "quotient mismatch for x={x}, d={d}");
                assert_eq!(r, (x % d64) as u32, "remainder mismatch for x={x}, d={d}");
            }
            // Boundary values around multiples of d.
            for mult in [1u64, 2, 100, u64::MAX / d64] {
                let base = mult * d64;
                for delta in [-1i64, 0, 1] {
                    if let Some(x) = base.checked_add_signed(delta) {
                        let (q, r) = fd.div_rem(x);
                        assert_eq!(q, x / d64, "quotient mismatch for x={x}, d={d}");
                        assert_eq!(r, (x % d64) as u32, "remainder mismatch for x={x}, d={d}");
                    }
                }
            }
        }
    }

    #[test]
    fn ijk_matches_naive_div_rem_across_grid_shapes() {
        for count in [[1, 1, 1], [7, 13, 19], [64, 32, 16], [100, 97, 53]] {
            let grid = BlockGrid::regular([0.0; 3], [1.0; 3], count, [0.0; 3], None, None).unwrap();
            let nx = u64::from(count[0]);
            let ny = u64::from(count[1]);
            let total = nx * ny * u64::from(count[2]);
            let step = (total / 4096).max(1);
            let mut p = 0;
            while p < total {
                let naive = (
                    (p % nx) as u32,
                    ((p / nx) % ny) as u32,
                    (p / (nx * ny)) as u32,
                );
                assert_eq!(grid.ijk(p), naive, "ijk mismatch at p={p} for {count:?}");
                p += step;
            }
            assert_eq!(
                grid.ijk(total - 1),
                (count[0] - 1, count[1] - 1, count[2] - 1)
            );
        }
    }

    #[test]
    fn x_is_fastest_and_origin_is_the_minimum_corner() {
        let grid = BlockGrid::regular(
            [1000.0, 2000.0, 100.0],
            [10.0, 10.0, 10.0],
            [4, 3, 2],
            [0.0, 0.0, 0.0],
            None,
            Some("m".into()),
        )
        .unwrap();
        assert_eq!(grid.n_blocks(), 24);
        assert_eq!(grid.shape(), (2, 3, 4));
        assert_eq!(grid.parent_linear(1, 2, 1), 1 + 4 * (2 + 3));
        assert_eq!(grid.ijk(grid.parent_linear(1, 2, 1)), (1, 2, 1));
        assert_eq!(grid.centroid_z(0), 105.0);
        assert_eq!(
            grid.node_at(1, 2, 1),
            Some(grid.parent_linear(1, 2, 1) as u32)
        );
        assert_eq!(grid.node_at(-1, 0, 0), None);
    }

    #[test]
    fn masked_index_maps_parent_cells_to_rows() {
        let grid = BlockGrid::masked(
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2, 2, 1],
            [0.0, 0.0, 0.0],
            vec![0, 3],
            None,
            None,
        )
        .unwrap();
        assert_eq!(grid.n_blocks(), 2);
        assert_eq!(grid.node_at(0, 0, 0), Some(0));
        assert_eq!(grid.node_at(1, 0, 0), None);
        assert_eq!(grid.node_at(1, 1, 0), Some(1));
    }

    #[test]
    fn dense_and_sparse_lookups_agree_with_the_index() {
        for step in [1u64, 2, 9] {
            let index: Vec<u64> = (0..6 * 5 * 4).step_by(step as usize).collect();
            let grid = BlockGrid::masked(
                [0.0; 3],
                [1.0; 3],
                [6, 5, 4],
                [0.0; 3],
                index.clone(),
                None,
                None,
            )
            .unwrap();
            for parent in 0..6 * 5 * 4 {
                let (x, y, z) = grid.ijk(parent);
                let want = index.binary_search(&parent).ok().map(|row| row as u32);
                assert_eq!(grid.node_at(x as i32, y as i32, z as i32), want);
            }
        }
    }

    #[test]
    fn sub_blocks_check_order_extents_and_overlap() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 100.0],
            [10.0, 10.0, 5.0],
            [2, 1, 2],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let halves = |p: u64| {
            (
                vec![p, p],
                vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
                vec![[1.0, 1.0, 0.5], [1.0, 1.0, 1.0]],
            )
        };
        let (p, lo, hi) = halves(3);
        let subs = SubBlocks::new(&grid, p, lo, hi).unwrap();
        assert_eq!(subs.of_parent(3), 0..2);
        assert_eq!(subs.of_parent(1), 0..0);
        assert_eq!(subs.volume(&grid, 1), 250.0);
        // Parent 3 is (1, 0, 1): its upper half is centred at 100 + 1.75 * 5.
        assert_eq!(subs.centroid_z(&grid, 1), 108.75);
        let (_, lo, hi) = halves(0);
        assert!(SubBlocks::new(&grid, vec![1, 0], lo.clone(), hi.clone()).is_err());
        assert!(SubBlocks::new(&grid, vec![4, 4], lo.clone(), hi.clone()).is_err());
        assert!(SubBlocks::new(&grid, vec![0, 0], vec![[0.0; 3]; 2], vec![[1.0; 3]; 2]).is_err());
        assert!(
            SubBlocks::new(&grid, vec![0], vec![[0.5, 0.0, 0.0]], vec![[0.5, 1.0, 1.0]]).is_err()
        );
    }
}
