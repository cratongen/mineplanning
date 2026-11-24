use std::collections::HashMap;

use crate::error::MineplanningError;

/// `regular` is one node per parent cell. `masked` keeps a strictly increasing
/// subset of those cells. Sub-blocked models are rejected by M1 entry points.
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
    /// Parent linear index to node id. `None` when the layout is regular.
    lookup: Option<HashMap<u64, u32>>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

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
            lookup: None,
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
        let mut lookup = HashMap::with_capacity(index.len());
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
            lookup.insert(parent, row as u32);
        }
        Ok(Self {
            origin,
            size,
            count,
            rotation,
            layout: Layout::Masked,
            index,
            lookup: Some(lookup),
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
            None => Some(parent as u32),
            Some(map) => map.get(&parent).copied(),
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

#[cfg(test)]
mod tests {
    use super::BlockGrid;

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
}
