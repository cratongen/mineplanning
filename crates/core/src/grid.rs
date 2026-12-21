use std::collections::HashMap;

use crate::error::MineplanningError;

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
    Sparse(HashMap<u64, u32>),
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
            Lookup::Sparse(HashMap::with_capacity(index.len()))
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
            crs,
            length_unit,
        })
    }

    pub fn n_blocks(&self) -> usize {
        match self.layout {
            Layout::Regular => {
                self.count[0] as usize * self.count[1] as usize * self.count[2] as usize
            }
            Layout::Masked => self.index.len(),
        }
    }

    pub fn nx(&self) -> u32 {
        self.count[0]
    }

    pub fn ny(&self) -> u32 {
        self.count[1]
    }

    pub fn nz(&self) -> u32 {
        self.count[2]
    }

    /// `(nz, ny, nx)`, the C-contiguous 3D view of a regular column.
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nz() as usize, self.ny() as usize, self.nx() as usize)
    }

    pub fn cell_volume(&self) -> f64 {
        self.size[0] * self.size[1] * self.size[2]
    }

    /// `z0 + (nz - 0.5) * dz`, the default depth-cost reference.
    pub fn top_centroid_z(&self) -> f64 {
        let nz = self.nz();
        self.origin[2] + (f64::from(nz) - 0.5) * self.size[2]
    }

    pub fn centroid_z(&self, iz: u32) -> f64 {
        self.origin[2] + (f64::from(iz) + 0.5) * self.size[2]
    }

    pub fn parent_linear(&self, ix: u32, iy: u32, iz: u32) -> u64 {
        let nx = u64::from(self.nx());
        let ny = u64::from(self.ny());
        u64::from(ix) + nx * (u64::from(iy) + ny * u64::from(iz))
    }

    pub fn ijk(&self, parent: u64) -> (u32, u32, u32) {
        let nx = u64::from(self.nx());
        let ny = u64::from(self.ny());
        let ix = (parent % nx) as u32;
        let iy = ((parent / nx) % ny) as u32;
        let iz = (parent / (nx * ny)) as u32;
        (ix, iy, iz)
    }

    pub fn ijk_of_node(&self, node: usize) -> (u32, u32, u32) {
        match self.layout {
            Layout::Regular => self.ijk(node as u64),
            Layout::Masked => self.ijk(self.index[node]),
        }
    }

    /// Contiguous node-index range for bench `iz` (nodes are ordered by ascending `parent_linear`).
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
    pub fn node_at(&self, ix: i32, iy: i32, iz: i32) -> Option<u32> {
        if ix < 0 || iy < 0 || iz < 0 {
            return None;
        }
        let (ix, iy, iz) = (ix as u32, iy as u32, iz as u32);
        if ix >= self.nx() || iy >= self.ny() || iz >= self.nz() {
            return None;
        }
        let parent = self.parent_linear(ix, iy, iz);
        match &self.lookup {
            Lookup::Identity => Some(parent as u32),
            Lookup::Dense(table) => Some(table[parent as usize]).filter(|&node| node != ABSENT),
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

    pub fn len(&self) -> usize {
        self.parent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    pub fn parent(&self) -> &[u64] {
        &self.parent
    }

    pub fn lo(&self) -> &[[f64; 3]] {
        &self.lo
    }

    pub fn hi(&self) -> &[[f64; 3]] {
        &self.hi
    }

    /// Rows of the sub-blocks in parent cell `p`.
    pub fn of_parent(&self, p: u64) -> std::ops::Range<usize> {
        self.parent.partition_point(|&q| q < p)..self.parent.partition_point(|&q| q <= p)
    }

    /// Volume of sub-block `i` on `grid`.
    pub fn volume(&self, grid: &BlockGrid, i: usize) -> f64 {
        (0..3)
            .map(|k| (self.hi[i][k] - self.lo[i][k]) * grid.size[k])
            .product()
    }

    /// Centroid elevation of sub-block `i` on `grid` (a turn about the vertical leaves it).
    pub fn centroid_z(&self, grid: &BlockGrid, i: usize) -> f64 {
        let iz = grid.ijk(self.parent[i]).2;
        grid.origin[2] + (f64::from(iz) + 0.5 * (self.lo[i][2] + self.hi[i][2])) * grid.size[2]
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockGrid, SubBlocks};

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
