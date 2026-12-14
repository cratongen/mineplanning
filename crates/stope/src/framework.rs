use mineplanning_core::{BlockGrid, Layout, MineplanningError};
use serde::{Deserialize, Serialize};

/// Serializable copy of the parent block-model geometry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub origin: [f64; 3],
    pub size: [f64; 3],
    pub count: [u32; 3],
    pub rotation: [f64; 3],
    pub index: Option<Vec<u64>>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

impl GridSpec {
    pub fn from_block_grid(grid: &BlockGrid, index: Option<Vec<u64>>) -> Self {
        Self {
            origin: grid.origin,
            size: grid.size,
            count: grid.count,
            rotation: grid.rotation,
            index: match grid.layout {
                Layout::Regular => None,
                Layout::Masked => index,
            },
            crs: grid.crs.clone(),
            length_unit: grid.length_unit.clone(),
        }
    }

    pub fn to_block_grid(&self) -> Result<BlockGrid, MineplanningError> {
        match &self.index {
            None => BlockGrid::regular(
                self.origin,
                self.size,
                self.count,
                self.rotation,
                self.crs.clone(),
                self.length_unit.clone(),
            ),
            Some(index) => BlockGrid::masked(
                self.origin,
                self.size,
                self.count,
                self.rotation,
                index.clone(),
                self.crs.clone(),
                self.length_unit.clone(),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FrameworkKind {
    Planar {
        origin: [f64; 3],
        strike_deg: f64,
        dip_deg: f64,
    },
    ModelDerived {
        mid_surface_coords: Vec<[f64; 3]>,
        mid_surface_normals: Vec<[f64; 3]>,
        fault_block_id: i32,
    },
}

impl FrameworkKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Planar { .. } => "planar",
            Self::ModelDerived { .. } => "model_derived",
        }
    }
}

/// 3D `(u, v, w)` stope coordinate framework.
///
/// `u` runs along strike (`u_count` sections of `section_spacing_m`), `v` indexes
/// levels (`v_count` levels of `level_interval_m`), and `w` crosses the orebody
/// from footwall to hangingwall (`w_count` cells of `cell_m`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeFramework {
    pub grid: GridSpec,
    pub kind: FrameworkKind,
    pub section_spacing_m: f64,
    pub level_interval_m: f64,
    pub cell_m: f64,
    pub u_count: u32,
    pub v_count: u32,
    pub w_count: u32,
}

impl StopeFramework {
    pub fn planar(
        grid: GridSpec,
        origin: [f64; 3],
        strike_deg: f64,
        dip_deg: f64,
        section_spacing_m: f64,
        level_interval_m: f64,
        cell_m: f64,
        u_count: u32,
        v_count: u32,
        w_count: u32,
    ) -> Result<Self, MineplanningError> {
        check_grid(&grid)?;
        for (i, v) in origin.iter().enumerate() {
            if !v.is_finite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "origin[{i}] must be finite"
                )));
            }
        }
        if !strike_deg.is_finite() {
            return Err(MineplanningError::InvalidInput(
                "strike_deg must be finite".into(),
            ));
        }
        if !(dip_deg.is_finite() && dip_deg > 0.0 && dip_deg < 180.0) {
            return Err(MineplanningError::InvalidInput(
                "dip_deg must be in (0, 180)".into(),
            ));
        }
        validate_lattice_params(
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count,
            v_count,
            w_count,
        )?;
        Ok(Self {
            grid,
            kind: FrameworkKind::Planar {
                origin,
                strike_deg,
                dip_deg,
            },
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count,
            v_count,
            w_count,
        })
    }

    pub fn model_derived(
        grid: GridSpec,
        mid_surface_coords: Vec<[f64; 3]>,
        mid_surface_normals: Vec<[f64; 3]>,
        section_spacing_m: f64,
        level_interval_m: f64,
        cell_m: f64,
        u_count: u32,
        v_count: u32,
        w_count: u32,
        fault_block_id: i32,
    ) -> Result<Self, MineplanningError> {
        check_grid(&grid)?;
        validate_lattice_params(
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count,
            v_count,
            w_count,
        )?;
        let sections = (u_count as usize) * (v_count as usize);
        for (name, len) in [
            ("mid_surface_coords", mid_surface_coords.len()),
            ("mid_surface_normals", mid_surface_normals.len()),
        ] {
            if len != sections {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} has {len} points; the framework needs u_count * v_count = {sections}, one per section in (u, v) order"
                )));
            }
        }
        let mut unit_normals = Vec::with_capacity(mid_surface_normals.len());
        for (i, (c, n)) in mid_surface_coords
            .iter()
            .zip(mid_surface_normals.iter())
            .enumerate()
        {
            if !c.iter().all(|v| v.is_finite()) {
                return Err(MineplanningError::InvalidInput(format!(
                    "mid_surface_coords[{i}] is not finite"
                )));
            }
            if !n.iter().all(|v| v.is_finite()) {
                return Err(MineplanningError::InvalidInput(format!(
                    "mid_surface_normals[{i}] is not finite"
                )));
            }
            let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if !(norm > 1e-12) {
                return Err(MineplanningError::InvalidInput(format!(
                    "mid_surface_normals[{i}] has zero length"
                )));
            }
            unit_normals.push([n[0] / norm, n[1] / norm, n[2] / norm]);
        }
        Ok(Self {
            grid,
            kind: FrameworkKind::ModelDerived {
                mid_surface_coords,
                mid_surface_normals: unit_normals,
                fault_block_id,
            },
            section_spacing_m,
            level_interval_m,
            cell_m,
            u_count,
            v_count,
            w_count,
        })
    }

    pub fn kind_str(&self) -> &'static str {
        self.kind.as_str()
    }

    pub fn dims(&self) -> (u32, u32, u32) {
        (self.u_count, self.v_count, self.w_count)
    }

    /// Sine of the section dip angle on `(i_u, i_v)`.
    pub fn section_sin_dip(&self, i_u: u32, i_v: u32) -> f64 {
        match &self.kind {
            FrameworkKind::Planar { dip_deg, .. } => dip_deg.to_radians().sin(),
            FrameworkKind::ModelDerived {
                mid_surface_normals,
                ..
            } => {
                let n = self.section_normal(mid_surface_normals, i_u, i_v);
                (n[0] * n[0] + n[1] * n[1]).sqrt()
            }
        }
    }

    /// True when the local dip angle on section `(i_u, i_v)` lies strictly in `(0, 180)` degrees.
    pub fn section_dip_in_range(&self, i_u: u32, i_v: u32) -> bool {
        match &self.kind {
            FrameworkKind::Planar { dip_deg, .. } => *dip_deg > 0.0 && *dip_deg < 180.0,
            FrameworkKind::ModelDerived {
                mid_surface_normals,
                ..
            } => {
                let n = self.section_normal(mid_surface_normals, i_u, i_v);
                let horiz = (n[0] * n[0] + n[1] * n[1]).sqrt();
                horiz > 1e-12
            }
        }
    }

    /// `(dip, strike)` in degrees of section `(i_u, i_v)`: dip in `[0, 180]` from the
    /// footwall-to-hangingwall normal, strike as the azimuth of the horizontal `u` axis.
    /// None when a model-derived normal is vertical.
    pub fn section_orientation(&self, i_u: u32, i_v: u32) -> Option<(f64, f64)> {
        match &self.kind {
            FrameworkKind::Planar {
                strike_deg,
                dip_deg,
                ..
            } => Some((*dip_deg, *strike_deg)),
            FrameworkKind::ModelDerived {
                mid_surface_normals,
                ..
            } => {
                let [t, _, n] = self.section_axes(mid_surface_normals, i_u, i_v)?;
                let horiz = (n[0] * n[0] + n[1] * n[1]).sqrt();
                Some((
                    horiz.atan2(n[2]).to_degrees(),
                    t[0].atan2(t[1]).to_degrees(),
                ))
            }
        }
    }

    fn section_index(&self, i_u: u32, i_v: u32) -> usize {
        (i_u as usize) * (self.v_count as usize) + (i_v as usize)
    }

    pub fn section_coord(&self, coords: &[[f64; 3]], i_u: u32, i_v: u32) -> [f64; 3] {
        coords[self.section_index(i_u, i_v)]
    }

    pub fn section_normal(&self, normals: &[[f64; 3]], i_u: u32, i_v: u32) -> [f64; 3] {
        normals[self.section_index(i_u, i_v)]
    }

    /// Unit axes `(u_hat, w_hat)` of a planar framework. `u_hat` points along the strike
    /// azimuth and `w_hat` along the dip direction, strike + 90 degrees by the right-hand
    /// rule, which runs from the footwall to the hangingwall.
    pub fn planar_axes(strike_deg: f64) -> ([f64; 3], [f64; 3]) {
        let (s, c) = strike_deg.to_radians().sin_cos();
        ([s, c, 0.0], [c, -s, 0.0])
    }

    /// Local axes `(t, d, n)` of model-derived section `(i_u, i_v)`: horizontal strike
    /// `t = z x n / |z x n|`, up-dip `d = n x t` with `d_z = sin(dip)`, and the unit
    /// footwall-to-hangingwall normal `n`. None when the normal is vertical.
    fn section_axes(&self, normals: &[[f64; 3]], i_u: u32, i_v: u32) -> Option<[[f64; 3]; 3]> {
        let n = self.section_normal(normals, i_u, i_v);
        let s = (n[0] * n[0] + n[1] * n[1]).sqrt();
        if !(s > 1e-12) {
            return None;
        }
        let t = [-n[1] / s, n[0] / s, 0.0];
        let d = [
            n[1] * t[2] - n[2] * t[1],
            n[2] * t[0] - n[0] * t[2],
            n[0] * t[1] - n[1] * t[0],
        ];
        Some([t, d, n])
    }

    /// World coordinates of lattice point `(u, v, w)` in metres on section `(i_u, i_v)`.
    ///
    /// Planar: `origin + u u_hat + (w - v cot(dip)) w_hat + v z`, so planes of constant
    /// `w` are parallel to the declared vein plane and `origin` is the footwall corner of
    /// the bottom level at `u = 0`. Model-derived: the section's mid-surface point sits at
    /// `w = w_count * cell_m / 2` and the level mid-height, `w` runs along the normal, `u`
    /// along strike, and `v` is vertical distance taken along the up-dip direction.
    pub fn world_point(&self, i_u: u32, i_v: u32, u: f64, v: f64, w: f64) -> Option<[f64; 3]> {
        match &self.kind {
            FrameworkKind::Planar {
                origin,
                strike_deg,
                dip_deg,
            } => {
                let (u_hat, w_hat) = Self::planar_axes(*strike_deg);
                let a = dip_deg.to_radians();
                let shift = w - v * a.cos() / a.sin();
                Some([
                    origin[0] + u * u_hat[0] + shift * w_hat[0],
                    origin[1] + u * u_hat[1] + shift * w_hat[1],
                    origin[2] + v,
                ])
            }
            FrameworkKind::ModelDerived {
                mid_surface_coords,
                mid_surface_normals,
                ..
            } => {
                let [t, d, n] = self.section_axes(mid_surface_normals, i_u, i_v)?;
                let c = self.section_coord(mid_surface_coords, i_u, i_v);
                let du = u - (f64::from(i_u) + 0.5) * self.section_spacing_m;
                let dv = (v - (f64::from(i_v) + 0.5) * self.level_interval_m) / d[2];
                let dw = w - 0.5 * f64::from(self.w_count) * self.cell_m;
                Some([
                    c[0] + du * t[0] + dv * d[0] + dw * n[0],
                    c[1] + du * t[1] + dv * d[1] + dw * n[1],
                    c[2] + du * t[2] + dv * d[2] + dw * n[2],
                ])
            }
        }
    }

    /// World volume of one cubic metre of lattice `(u, v, w)` on section `(i_u, i_v)`.
    /// A model-derived section measures `v` vertically but `w` along the normal, so its
    /// cells are `1 / sin(dip)` larger than `du dv dw`.
    pub fn volume_factor(&self, i_u: u32, i_v: u32) -> f64 {
        match &self.kind {
            FrameworkKind::Planar { .. } => 1.0,
            FrameworkKind::ModelDerived {
                mid_surface_normals,
                ..
            } => match self.section_axes(mid_surface_normals, i_u, i_v) {
                Some([_, d, _]) => 1.0 / d[2],
                None => 0.0,
            },
        }
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let parsed: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a StopeFramework JSON: {e}"))
        })?;
        match parsed.kind {
            FrameworkKind::Planar {
                origin,
                strike_deg,
                dip_deg,
            } => Self::planar(
                parsed.grid,
                origin,
                strike_deg,
                dip_deg,
                parsed.section_spacing_m,
                parsed.level_interval_m,
                parsed.cell_m,
                parsed.u_count,
                parsed.v_count,
                parsed.w_count,
            ),
            FrameworkKind::ModelDerived {
                mid_surface_coords,
                mid_surface_normals,
                fault_block_id,
            } => Self::model_derived(
                parsed.grid,
                mid_surface_coords,
                mid_surface_normals,
                parsed.section_spacing_m,
                parsed.level_interval_m,
                parsed.cell_m,
                parsed.u_count,
                parsed.v_count,
                parsed.w_count,
                fault_block_id,
            ),
        }
    }
}

fn check_grid(grid: &GridSpec) -> Result<(), MineplanningError> {
    let _ = grid.to_block_grid()?;
    if grid.rotation[1] != 0.0 || grid.rotation[2] != 0.0 {
        return Err(MineplanningError::InvalidInput(format!(
            "stope frameworks read grids turned about the vertical only; rotation {:?} has dip or rake",
            grid.rotation
        )));
    }
    if !matches!(grid.length_unit.as_deref(), None | Some("m")) {
        return Err(MineplanningError::InvalidInput(format!(
            "stope frameworks need lengths in metres; the model's length_unit is {:?}",
            grid.length_unit
        )));
    }
    Ok(())
}

fn validate_lattice_params(
    section_spacing_m: f64,
    level_interval_m: f64,
    cell_m: f64,
    u_count: u32,
    v_count: u32,
    w_count: u32,
) -> Result<(), MineplanningError> {
    if !(section_spacing_m.is_finite() && section_spacing_m > 0.0) {
        return Err(MineplanningError::InvalidInput(
            "section_spacing_m must be finite and > 0".into(),
        ));
    }
    if !(level_interval_m.is_finite() && level_interval_m > 0.0) {
        return Err(MineplanningError::InvalidInput(
            "level_interval_m must be finite and > 0".into(),
        ));
    }
    if !(cell_m.is_finite() && cell_m > 0.0) {
        return Err(MineplanningError::InvalidInput(
            "cell_m must be finite and > 0".into(),
        ));
    }
    if u_count < 1 || v_count < 1 || w_count < 1 {
        return Err(MineplanningError::InvalidInput(
            "u_count, v_count, and w_count must be >= 1".into(),
        ));
    }
    Ok(())
}
