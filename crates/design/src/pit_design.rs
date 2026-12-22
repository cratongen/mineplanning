//! Parametric open-pit design: floor opening, bench face and berm projection
//! from a target shell, an inside-edge graded spiral haul ramp carved into the
//! walls, pinned-vertex and segment edits replayed from a recipe, a design
//! validator, and shell-versus-design block fractions. Ramps may reverse in
//! switchbacks (flat or graded Dubins turns), leave the rim through a Dubins exit
//! connector that ends on the exit pose, and stop where they reach the
//! topography. With a topography the benches continue until the walls daylight.
//!
//! Plan coordinates are metres in the block model frame (x east, y north).
//! Bench `k` spans `z_k = z_f + k H` to `z_k + H`, where `z_f` is the bottom of block
//! layer `floor_layer` and `H` the bench height: its toe string sits at `z_k` and its
//! crest string at `z_k + H`. When the slope table's bench height equals the block
//! height, bench `k` is block layer `floor_layer + k`; otherwise benches and block
//! layers are not aligned and each block counts on every bench slab it crosses.

use mineplanning_core::{
    BlockGrid, MineplanningError, Severity, SlopeSectorTable, SubBlocks, ValidationFinding,
    ValidationReport,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cdt;
use crate::dubins::{Centreline, azimuth_of, heading_of, shortest_planar};
use crate::geom2d::{
    BoolOp, FillRule, Join, P2, Region, Ring, RingPath, SectionIndex as RegionSectionIndex, add,
    angle_about, boolean, boundary_distance, centroid, contains, cross, dist, dist_sq, main_ring,
    norm, offset_region, offset_uniform, raster_region, region_area, scale, signed_area, sub,
    union_all, unit, wrap,
};
use crate::topo::{TopoIndex, Topography, Void, clip_to_ground, void_below};
use crate::util::{bisect, dist3, invalid, solver_err, wf, zip_chains};

fn default_switchback_radius() -> f64 {
    25.0
}

/// Haul ramp rule: exit pose, running width, gradient limit, turning radius, and
/// switchbacks (plan azimuths about the floor centroid where the ramp reverses).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RampRule {
    pub exit_point: [f64; 3],
    pub exit_azimuth_deg: f64,
    pub width_m: f64,
    pub max_gradient: f64,
    pub clockwise: bool,
    pub single_lane_width_m: Option<f64>,
    pub single_lane_benches: u32,
    pub min_turn_radius_m: f64,
    #[serde(default = "default_switchback_radius")]
    pub switchback_radius_m: f64,
    #[serde(default)]
    pub switchback_graded: bool,
    #[serde(default)]
    pub switchback_azimuths_deg: Vec<f64>,
}

impl RampRule {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        if !self.exit_point.iter().all(|v| v.is_finite()) || !self.exit_azimuth_deg.is_finite() {
            return Err(invalid(
                "ramp exit_point and exit_azimuth_deg must be finite",
            ));
        }
        if !(self.width_m > 0.0 && self.width_m.is_finite()) {
            return Err(invalid(format!(
                "ramp width_m must be > 0; got {}",
                self.width_m
            )));
        }
        if !(self.max_gradient > 0.0 && self.max_gradient < 1.0) {
            return Err(invalid(format!(
                "ramp max_gradient must be in (0, 1); got {}",
                self.max_gradient
            )));
        }
        if let Some(w1) = self.single_lane_width_m
            && !(w1 > 0.0 && w1 <= self.width_m)
        {
            return Err(invalid(format!(
                "single_lane_width_m must be in (0, width_m]; got {w1}"
            )));
        }
        if self.single_lane_benches > 0 && self.single_lane_width_m.is_none() {
            return Err(invalid("single_lane_benches > 0 needs single_lane_width_m"));
        }
        if !(self.min_turn_radius_m > 0.5 * self.width_m && self.min_turn_radius_m.is_finite()) {
            return Err(invalid(format!(
                "min_turn_radius_m must exceed half the ramp width ({}); got {}",
                0.5 * self.width_m,
                self.min_turn_radius_m
            )));
        }
        if !(self.switchback_radius_m > 0.5 * self.width_m && self.switchback_radius_m.is_finite())
        {
            return Err(invalid(format!(
                "switchback_radius_m must exceed half the ramp width ({}); got {}",
                0.5 * self.width_m,
                self.switchback_radius_m
            )));
        }
        if !self.switchback_azimuths_deg.is_empty()
            && self.switchback_radius_m < self.min_turn_radius_m
        {
            return Err(invalid(format!(
                "switchback_radius_m ({}) must be at least min_turn_radius_m ({})",
                self.switchback_radius_m, self.min_turn_radius_m
            )));
        }
        if self.switchback_azimuths_deg.iter().any(|a| !a.is_finite()) {
            return Err(invalid("switchback_azimuths_deg must be finite"));
        }
        Ok(())
    }

    fn width_at(&self, level: u32, u: f64) -> f64 {
        let w1 = self.single_lane_width_m.unwrap_or(self.width_m);
        let n1 = self.single_lane_benches;
        if level < n1 {
            w1
        } else if level == n1 && n1 > 0 {
            w1 + (self.width_m - w1) * u
        } else {
            self.width_m
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StringKind {
    Toe,
    Crest,
}

impl StringKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Toe => "toe",
            Self::Crest => "crest",
        }
    }

    pub fn parse(text: &str) -> Result<Self, MineplanningError> {
        match text {
            "toe" => Ok(Self::Toe),
            "crest" => Ok(Self::Crest),
            other => Err(invalid(format!(
                "string kind {other:?} is not toe or crest"
            ))),
        }
    }
}

/// Vertices of the main string of one bench moved to fixed plan positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VertexPin {
    pub bench: u32,
    pub kind: StringKind,
    pub indices: Vec<u32>,
    pub coords: Vec<[f64; 2]>,
}

/// A face angle on one toe segment or a berm width on one crest segment of a
/// bench's main string.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SegmentOverride {
    pub bench: u32,
    pub segment: u32,
    pub face_angle_deg: Option<f64>,
    pub berm_width_m: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PitDesignParams {
    pub min_floor_width_m: f64,
    pub smoothing_radius_m: f64,
    pub arc_step_deg: f64,
    pub ramps: Vec<RampRule>,
    #[serde(default)]
    pub topography: Option<Topography>,
}

impl PitDesignParams {
    fn validate(&self) -> Result<(), MineplanningError> {
        if !(self.min_floor_width_m > 0.0 && self.min_floor_width_m.is_finite()) {
            return Err(invalid(format!(
                "min_floor_width_m must be > 0; got {}",
                self.min_floor_width_m
            )));
        }
        if !(self.smoothing_radius_m >= 0.0 && self.smoothing_radius_m.is_finite()) {
            return Err(invalid(format!(
                "smoothing_radius_m must be >= 0; got {}",
                self.smoothing_radius_m
            )));
        }
        if !(self.arc_step_deg > 0.0 && self.arc_step_deg <= 45.0) {
            return Err(invalid(format!(
                "arc_step_deg must be in (0, 45]; got {}",
                self.arc_step_deg
            )));
        }
        for r in &self.ramps {
            r.validate()?;
        }
        if let Some(t) = &self.topography {
            Topography::new(t.vertices.clone(), t.triangles.clone())?;
        }
        Ok(())
    }
}

/// Every input of one design except the block model and slope table, plus the
/// resolved ramp anchor, so a replay rebuilds the same strings bit for bit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignRecipe {
    pub version: u32,
    pub n_blocks: u64,
    pub shell: Vec<u64>,
    pub params: PitDesignParams,
    pub pins: Vec<VertexPin>,
    pub overrides: Vec<SegmentOverride>,
    pub ramp_anchor_rad: Option<f64>,
    #[serde(default)]
    pub ramp_anchors_rad: Vec<f64>,
    pub steps: Vec<String>,
}

/// One horizontal toe or crest string with per-segment wall parameters
/// (segment `i` runs from vertex `i` to vertex `i + 1`, closing at the end).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchString {
    pub bench: u32,
    pub elevation: f64,
    pub kind: StringKind,
    pub ring: u32,
    pub coords: Vec<[f64; 2]>,
    pub domain: Vec<i32>,
    pub azimuth_deg: Vec<f64>,
    pub offset_m: Vec<f64>,
    pub pinned: Vec<bool>,
}

/// JSON has no infinity: serde writes it as null, read back here as infinity.
fn inf_from_null<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::INFINITY))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RampStation {
    pub chainage: f64,
    pub p: [f64; 3],
    pub width: f64,
    #[serde(deserialize_with = "inf_from_null")]
    pub radius: f64,
    pub left: [f64; 2],
    pub right: [f64; 2],
    pub level: u32,
    pub centre_gradient: f64,
    #[serde(deserialize_with = "inf_from_null")]
    pub inside_gradient: f64,
    #[serde(default)]
    pub ramp: u32,
    #[serde(default)]
    pub switchback: bool,
    #[serde(default)]
    pub exit: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PitDesign {
    pub floor_layer: u32,
    pub bench_height: f64,
    pub floor_elevation: f64,
    pub n_benches: u32,
    pub strings: Vec<BenchString>,
    /// Toe and crest regions cut to where the ground stands above them (empty
    /// without a topography).
    #[serde(default)]
    pub clipped_strings: Vec<BenchString>,
    pub ramp: Vec<RampStation>,
    pub sections: Vec<Region>,
    /// Bench sections of the same design without its ramps (empty when loaded from a
    /// JSON written before they were stored).
    #[serde(default)]
    pub sections_no_ramp: Vec<Region>,
    pub fractions: Vec<f64>,
    pub fractions_no_ramp: Vec<f64>,
    pub bench_of_block: Vec<i32>,
    pub validation: ValidationReport,
    pub recipe: DesignRecipe,
    pub ramp_passes: u32,
}

#[derive(Clone, Copy, Debug)]
struct Seg {
    domain: i32,
    az: f64,
    alpha: f64,
    berm: f64,
    min_berm: f64,
    clamped: bool,
}

struct Ctx<'a> {
    grid: &'a BlockGrid,
    domain: &'a [i32],
    slopes: &'a SlopeSectorTable,
    h: f64,
    /// Block height over bench height; exactly 1 when blocks align with benches.
    ratio: f64,
    floor_layer: u32,
    /// Block layer whose domains the walls of bench k read (the layer at mid-bench).
    wall_layer: Vec<u32>,
    n: u32,
    floor: Region,
    layers: Vec<Region>,
    arc: f64,
    floor_steps: Vec<String>,
    topo: Option<&'a Topography>,
    topo_index: Option<TopoIndex>,
    /// Ground at or above the toe elevation of bench k (index k = 0 ..= n).
    ground: Vec<Region>,
    /// Ground at or above the mid-height of bench k.
    ground_mid: Vec<Region>,
    centre: P2,
}

fn smooth(
    region: &Region,
    r_open: f64,
    r_close: f64,
    arc: f64,
) -> Result<Region, MineplanningError> {
    let mut r = region.clone();
    if r_open > 0.0 {
        r = wf(offset_uniform(&r, -r_open, Join::Round, arc))?;
        if r.is_empty() {
            return Ok(r);
        }
        r = wf(offset_uniform(&r, r_open, Join::Round, arc))?;
    }
    if r_close > 0.0 && !r.is_empty() {
        r = wf(offset_uniform(&r, r_close, Join::Round, arc))?;
        r = wf(offset_uniform(&r, -r_close, Join::Round, arc))?;
    }
    Ok(r)
}

fn or_layer_mask(grid: &BlockGrid, shell: &[bool], iz: u32, mask: &mut [bool]) {
    let (nx, ny) = (grid.nx() as usize, grid.ny() as usize);
    for iy in 0..ny {
        for ix in 0..nx {
            if let Some(node) = grid.node_at(ix as i32, iy as i32, iz as i32)
                && shell[node as usize]
            {
                mask[iy * nx + ix] = true;
            }
        }
    }
}

fn layer_mask(grid: &BlockGrid, shell: &[bool], iz: u32) -> Vec<bool> {
    let mut m = vec![false; grid.nx() as usize * grid.ny() as usize];
    or_layer_mask(grid, shell, iz, &mut m);
    m
}

/// Bench height and block height over bench height. The bench height is the slope
/// table's when every row shares one that differs from the block height `dz`;
/// otherwise it is `dz` (ratio exactly 1), and each wall segment checks its own row
/// against it.
fn bench_height(slopes: &SlopeSectorTable, dz: f64) -> (f64, f64) {
    let rows = slopes.rows();
    match rows.first() {
        Some(r0)
            if rows.iter().all(|r| r.bench_height_m == r0.bench_height_m)
                && (r0.bench_height_m - dz).abs() > 1e-9 * dz.max(1.0) =>
        {
            (r0.bench_height_m, dz / r0.bench_height_m)
        }
        _ => (dz, 1.0),
    }
}

/// Toe elevation of bench `k`: `z_f + k H` with `z_f` the bottom of the floor layer.
fn bench_z(grid: &BlockGrid, floor_layer: u32, h: f64, ratio: f64, k: u32) -> f64 {
    if ratio == 1.0 {
        grid.origin[2] + f64::from(floor_layer + k) * h
    } else {
        grid.origin[2] + f64::from(floor_layer) * grid.size[2] + f64::from(k) * h
    }
}

/// First and last block layer that bench `k` overlaps with a positive height, within
/// the grid (`None` above it).
fn bench_layers(floor_layer: u32, k: u32, ratio: f64, nz: u32) -> Option<(u32, u32)> {
    let lo = f64::from(floor_layer) + (f64::from(k) / ratio + 1e-9).floor();
    let hi = (f64::from(floor_layer) + (f64::from(k + 1) / ratio - 1e-9).ceil() - 1.0)
        .min(f64::from(nz) - 1.0);
    (lo <= hi).then_some((lo as u32, hi as u32))
}

fn context<'a>(
    grid: &'a BlockGrid,
    domain: &'a [i32],
    shell: &[bool],
    slopes: &'a SlopeSectorTable,
    params: &'a PitDesignParams,
) -> Result<Ctx<'a>, MineplanningError> {
    params.validate()?;
    let n = grid.n_blocks();
    if domain.len() != n || shell.len() != n {
        return Err(invalid(format!(
            "domain and shell need one value per block ({n}); got {} and {}",
            domain.len(),
            shell.len()
        )));
    }
    if grid.rotation.iter().any(|&r| r != 0.0) {
        return Err(invalid("design_pit needs an unrotated block model"));
    }
    let mut layers_with: Vec<bool> = vec![false; grid.nz() as usize];
    for (node, &s) in shell.iter().enumerate() {
        if s {
            layers_with[grid.ijk_of_node(node).2 as usize] = true;
        }
    }
    let Some(lo) = layers_with.iter().position(|&b| b) else {
        return Err(invalid("the target shell holds no blocks"));
    };
    let hi = layers_with.iter().rposition(|&b| b).unwrap();
    let arc = params.arc_step_deg.to_radians();
    let r_open = (0.5 * params.min_floor_width_m).max(params.smoothing_radius_m);
    let r_close = params.smoothing_radius_m;
    let origin = [grid.origin[0], grid.origin[1]];
    let cell = [grid.size[0], grid.size[1]];
    let (nx, ny) = (grid.nx() as usize, grid.ny() as usize);
    let mut floor_layer = None;
    let mut floor = Vec::new();
    let mut steps = Vec::new();
    for iz in lo..=hi {
        let raw = raster_region(&layer_mask(grid, shell, iz as u32), nx, ny, origin, cell);
        if raw.is_empty() {
            continue;
        }
        let f = smooth(&raw, r_open, r_close, arc)?;
        if !f.is_empty() {
            steps.push(format!(
                "FloorOpen(layer={iz}, open_radius_m={r_open}, close_radius_m={r_close})"
            ));
            floor_layer = Some(iz as u32);
            floor = f;
            break;
        }
        steps.push(format!("FloorTooNarrow(layer={iz})"));
    }
    let Some(floor_layer) = floor_layer else {
        return Err(solver_err(
            "design_pit",
            format!(
                "no shell bench footprint is at least min_floor_width_m = {} wide",
                params.min_floor_width_m
            ),
        ));
    };
    let topo = params.topography.as_ref();
    let (h, ratio) = bench_height(slopes, grid.size[2]);
    // With a topography the walls continue above the shell until they daylight.
    let top_layer = match topo {
        Some(_) => grid.nz(),
        None => hi as u32 + 1,
    };
    let nb = if ratio == 1.0 {
        top_layer - floor_layer
    } else {
        (f64::from(top_layer - floor_layer) * ratio - 1e-9)
            .ceil()
            .max(1.0) as u32
    };
    let mut layers = vec![Vec::new(); nb as usize];
    let build_layer = |k: u32| -> Result<Region, MineplanningError> {
        // The shell footprint of a bench is every shell layer the bench slab overlaps.
        let Some((a, b)) = bench_layers(floor_layer, k, ratio, grid.nz()) else {
            return Ok(Vec::new());
        };
        let mut mask = vec![false; nx * ny];
        for iz in a..=b {
            or_layer_mask(grid, shell, iz, &mut mask);
        }
        let raw = raster_region(&mask, nx, ny, origin, cell);
        if raw.is_empty() {
            Ok(Vec::new())
        } else {
            smooth(&raw, r_open, r_close, arc)
        }
    };
    let layer_results: Vec<Result<Region, MineplanningError>> = if nb > 2 {
        (1..nb).into_par_iter().map(build_layer).collect()
    } else {
        (1..nb).map(build_layer).collect()
    };
    for (idx, res) in layer_results.into_iter().enumerate() {
        layers[idx + 1] = res?;
    }
    let wall_layer = (0..nb)
        .map(|k| {
            let mid = ((f64::from(k) + 0.5) / ratio).floor() as u32;
            (floor_layer + mid).min(grid.nz() - 1)
        })
        .collect();
    let zk = |k: u32| bench_z(grid, floor_layer, h, ratio, k);
    let topo_index = topo.map(TopoIndex::new);
    let (ground, ground_mid) = if let Some(ti) = topo_index.as_ref() {
        let (w, d) = (
            f64::from(grid.nx()) * grid.size[0],
            f64::from(grid.ny()) * grid.size[1],
        );
        let m = w.max(d);
        let bb = [
            origin[0] - m,
            origin[1] - m,
            origin[0] + w + m,
            origin[1] + d + m,
        ];
        let g: Vec<Region> = (0..=nb)
            .into_par_iter()
            .map(|k| ti.ground_at_or_above(zk(k), Some(bb)))
            .collect();
        let gm: Vec<Region> = (0..nb)
            .into_par_iter()
            .map(|k| ti.ground_at_or_above(zk(k) + 0.5 * h, Some(bb)))
            .collect();
        (g, gm)
    } else {
        (Vec::new(), Vec::new())
    };
    let centre = main_ring(&floor).map(|r| centroid(r)).unwrap_or([0.0, 0.0]);
    Ok(Ctx {
        grid,
        domain,
        slopes,
        h,
        ratio,
        floor_layer,
        wall_layer,
        n: nb,
        floor,
        layers,
        arc,
        floor_steps: steps,
        topo,
        topo_index,
        ground,
        ground_mid,
        centre,
    })
}

impl Ctx<'_> {
    fn z(&self, k: u32) -> f64 {
        bench_z(self.grid, self.floor_layer, self.h, self.ratio, k)
    }

    fn domain_at(&self, p: P2, layer: u32) -> Result<i32, MineplanningError> {
        let g = self.grid;
        let ix = ((p[0] - g.origin[0]) / g.size[0])
            .floor()
            .clamp(0.0, f64::from(g.nx() - 1));
        let iy = ((p[1] - g.origin[1]) / g.size[1])
            .floor()
            .clamp(0.0, f64::from(g.ny() - 1));
        let d = g
            .node_at(ix as i32, iy as i32, layer as i32)
            .map(|node| self.domain[node as usize])
            .unwrap_or(-1);
        if d < 0 {
            return Err(invalid(format!(
                "no geotechnical domain at ({:.3}, {:.3}) on block layer {layer}; the wall needs a domain code there",
                p[0], p[1]
            )));
        }
        Ok(d)
    }

    fn seg(&self, domain: i32, t: P2) -> Result<Seg, MineplanningError> {
        let az = t[1].atan2(-t[0]).to_degrees().rem_euclid(360.0);
        let (alpha, h, berm, clamped) = self.slopes.face_parameters(domain, az)?;
        if (h - self.h).abs() > 1e-9 * self.h.max(1.0) {
            return Err(invalid(format!(
                "domain {domain} has bench height {h} m at azimuth {az:.1}; the design bench height is {} m (a slope table whose rows share one bench height sets it, else the block height does)",
                self.h
            )));
        }
        let min_berm = self.slopes.min_berm_width(domain, az)?;
        Ok(Seg {
            domain,
            az,
            alpha,
            berm,
            min_berm,
            clamped,
        })
    }

    /// Splits each ring where the wall-rock domain changes and looks up the wall
    /// parameters of every segment (with `split = false` only the lookups).
    fn wall(
        &self,
        region: &Region,
        layer: u32,
        split: bool,
    ) -> Result<(Region, Vec<Vec<Seg>>), MineplanningError> {
        let g = self.grid;
        let eps = 0.25 * g.size[0].min(g.size[1]);
        let mut out_r = Vec::with_capacity(region.len());
        let mut out_s = Vec::with_capacity(region.len());
        for ring in region {
            let n = ring.len();
            let mut pts = Vec::with_capacity(n);
            let mut doms = Vec::with_capacity(n);
            for i in 0..n {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                let t = sub(b, a);
                let l = norm(t);
                let nr = [t[1] / l, -t[0] / l];
                let sa = add(a, scale(nr, eps));
                let sb = add(b, scale(nr, eps));
                let mut ts = vec![0.0, 1.0];
                if split {
                    for axis in 0..2 {
                        let (o, c) = (g.origin[axis], g.size[axis]);
                        let (u0, u1) = (sa[axis], sb[axis]);
                        if (u1 - u0).abs() < 1e-12 {
                            continue;
                        }
                        let (lo, hi) = (u0.min(u1), u0.max(u1));
                        let mut kk = ((lo - o) / c).ceil();
                        while o + kk * c < hi {
                            let tt = (o + kk * c - u0) / (u1 - u0);
                            if tt > 1e-9 && tt < 1.0 - 1e-9 {
                                ts.push(tt);
                            }
                            kk += 1.0;
                        }
                    }
                    ts.sort_by(f64::total_cmp);
                }
                let mut last_dom = None;
                for w in ts.windows(2) {
                    let tm = 0.5 * (w[0] + w[1]);
                    let d = self.domain_at(add(sa, scale(sub(sb, sa), tm)), layer)?;
                    if last_dom != Some(d) {
                        pts.push(add(a, scale(t, w[0])));
                        doms.push(d);
                        last_dom = Some(d);
                    }
                }
            }
            let m = pts.len();
            let mut segs = Vec::with_capacity(m);
            // Wall azimuth from the chord one block either side of the segment
            // midpoint, so a block staircase reads as its mean direction rather
            // than alternating between the sectors of its two step directions.
            let path = RingPath::new(&pts);
            let span = g.size[0].max(g.size[1]);
            for i in 0..m {
                let own = sub(pts[(i + 1) % m], pts[i]);
                let l = norm(own);
                let mut t = own;
                if l < 2.0 * span && path.length > 4.0 * span {
                    let s = path.cum[i] + 0.5 * l;
                    let chord = sub(path.at(s + span), path.at(s - span));
                    if norm(chord) > 1e-9 * span {
                        t = chord;
                    }
                }
                segs.push(self.seg(doms[i], t)?);
            }
            out_r.push(pts);
            out_s.push(segs);
        }
        Ok((out_r, out_s))
    }
}

struct Level {
    toe: Region,
    toe_segs: Vec<Vec<Seg>>,
    toe_pinned: Vec<bool>,
    crest: Region,
    crest_segs: Vec<Vec<Seg>>,
    crest_pinned: Vec<bool>,
}

struct Built {
    levels: Vec<Level>,
    ramp: Vec<RampStation>,
    /// Stations of each ramp, in ramp order.
    ramp_sets: Vec<Vec<RampStation>>,
    /// In-pit end of each ramp (before any exit connector) and the guide it ran on.
    ramp_ends: Vec<RampEnd>,
    top_strip: Region,
    top_crest_raw: Region,
    steps: Vec<String>,
}

#[derive(Clone)]
struct RampEnd {
    end: P2,
    dir: f64,
    guide: Option<RingPath>,
    unreached_switchbacks: Vec<f64>,
    reached_ground: bool,
    /// Integrated end heading (azimuth) of the exit connector.
    exit_heading: Option<f64>,
    /// Plan length of the exit connector.
    exit_length: Option<f64>,
}

fn apply_pins(
    region: &mut Region,
    pinned: &mut Vec<bool>,
    pins: &[VertexPin],
    bench: u32,
    kind: StringKind,
) -> Result<bool, MineplanningError> {
    let mut any = false;
    for pin in pins.iter().filter(|p| p.bench == bench && p.kind == kind) {
        let Some(ring) = region.first_mut() else {
            return Err(invalid(format!(
                "bench {bench} has no {} string to pin",
                kind.as_str()
            )));
        };
        if pinned.len() != ring.len() {
            pinned.resize(ring.len(), false);
        }
        for (&i, &c) in pin.indices.iter().zip(&pin.coords) {
            let i = i as usize;
            if i >= ring.len() {
                return Err(invalid(format!(
                    "pin vertex {i} is outside the {} string of bench {bench} ({} vertices)",
                    kind.as_str(),
                    ring.len()
                )));
            }
            ring[i] = c;
            pinned[i] = true;
            any = true;
        }
    }
    Ok(any)
}

fn apply_overrides(
    segs: &mut [Vec<Seg>],
    overrides: &[SegmentOverride],
    bench: u32,
    kind: StringKind,
) -> Result<(), MineplanningError> {
    for o in overrides.iter().filter(|o| o.bench == bench) {
        let value = match kind {
            StringKind::Toe => o.face_angle_deg,
            StringKind::Crest => o.berm_width_m,
        };
        let Some(v) = value else { continue };
        let Some(main) = segs.first_mut() else {
            return Err(invalid(format!("bench {bench} has no string to override")));
        };
        let j = o.segment as usize;
        if j >= main.len() {
            return Err(invalid(format!(
                "override segment {j} is outside the {} string of bench {bench} ({} segments)",
                kind.as_str(),
                main.len()
            )));
        }
        match kind {
            StringKind::Toe => {
                if !(v > 0.0 && v < 90.0) {
                    return Err(invalid(format!(
                        "face_angle_deg must be in (0, 90); got {v}"
                    )));
                }
                main[j].alpha = v;
            }
            StringKind::Crest => {
                if !(v >= 0.0 && v.is_finite()) {
                    return Err(invalid(format!("berm_width_m must be >= 0; got {v}")));
                }
                main[j].berm = v;
            }
        }
    }
    Ok(())
}

fn face_dists(h: f64, segs: &[Vec<Seg>], factor: f64) -> Vec<Vec<f64>> {
    segs.iter()
        .map(|r| {
            r.iter()
                .map(|s| factor * h / s.alpha.to_radians().tan())
                .collect()
        })
        .collect()
}

fn berm_dists(segs: &[Vec<Seg>]) -> Vec<Vec<f64>> {
    segs.iter()
        .map(|r| r.iter().map(|s| s.berm).collect())
        .collect()
}

/// One bench run of the ramp: stations blend from guide ring `a` (start, `u = 0`)
/// to guide ring `b` (end, `u = 1`) while the road climbs one bench height.
struct Run {
    p: Vec<P2>,
    width: Vec<f64>,
    left: Vec<P2>,
    right: Vec<P2>,
    z: Vec<f64>,
}

/// Binomial smoothing passes on the raw centreline of each run (ends fixed).
const SMOOTH_PASSES: usize = 24;

fn smooth_open(p: &mut [P2], passes: usize) {
    let n = p.len();
    if n < 3 || passes == 0 {
        return;
    }
    let mut buf = p.to_vec();
    for pass in 0..passes {
        let (src, dst): (&[P2], &mut [P2]) = if pass % 2 == 0 {
            (&*p, &mut buf)
        } else {
            (&buf, &mut *p)
        };
        for i in 1..n - 1 {
            dst[i] = [
                0.25 * src[i - 1][0] + 0.5 * src[i][0] + 0.25 * src[i + 1][0],
                0.25 * src[i - 1][1] + 0.5 * src[i][1] + 0.25 * src[i + 1][1],
            ];
        }
    }
    if passes % 2 == 1 {
        p.copy_from_slice(&buf);
    }
}

fn min_edge_step(p: &[P2], left: &[P2], right: &[P2], i: usize, j: usize) -> f64 {
    dist(left[j], left[i])
        .min(dist(right[j], right[i]))
        .min(dist(p[j], p[i]))
}

fn run_geometry(
    a: &RingPath,
    b: &RingPath,
    start: f64,
    dir: f64,
    len: f64,
    stations: usize,
    widths: &dyn Fn(f64) -> f64,
    t0: Option<P2>,
    radius: f64,
    hist: &[P2],
) -> (Run, f64) {
    let mut p = Vec::with_capacity(stations + 1);
    let mut width = Vec::with_capacity(stations + 1);
    for j in 0..=stations {
        let u = j as f64 / stations as f64;
        let pa = a.at(start + dir * len * u);
        let pb = b.project(pa).1;
        p.push(add(pa, scale(sub(pb, pa), u)));
        width.push(widths(u));
    }
    smooth_open(&mut p, SMOOTH_PASSES);
    if let Some(t) = t0 {
        lead_in(&mut p, t, radius);
    }
    hold_radius(&mut p, hist, radius);
    let n = p.len();
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    for j in 0..n {
        // The first station reuses the previous run's end tangent, so both runs
        // put identical road-edge points on the shared station.
        let t = match (j, t0) {
            (0, Some(t)) => t,
            _ => unit(sub(p[(j + 1).min(n - 1)], p[j.saturating_sub(1)])),
        };
        let nl = [-t[1], t[0]];
        left.push(add(p[j], scale(nl, 0.5 * width[j])));
        right.push(add(p[j], scale(nl, -0.5 * width[j])));
    }
    // Climb per station is the shortest of the two road-edge steps and the
    // centreline step, so no window of either edge or the centreline is steeper
    // than the run's gradient.
    let mut short = 0.0;
    let mut steps = Vec::with_capacity(n);
    for j in 0..n - 1 {
        let m = min_edge_step(&p, &left, &right, j, j + 1);
        steps.push(m);
        short += m;
    }
    let run = Run {
        p,
        width,
        left,
        right,
        z: steps,
    };
    (run, short)
}

/// Bends the start of a run onto the incoming tangent `t`: the stations follow
/// `raw + w (line - raw)`, with `line` the straight continuation of `t` and `w` a
/// smoothstep falling from 1 to 0 over a lead length that keeps the extra
/// curvature (at most `1.5 theta / lead` for a heading change `theta`) within
/// `1 / radius`.
fn lead_in(p: &mut [P2], t: P2, radius: f64) {
    let n = p.len();
    if n < 3 || norm(t) < 1e-12 {
        return;
    }
    let mut s = vec![0.0; n];
    for j in 1..n {
        s[j] = s[j - 1] + dist(p[j], p[j - 1]);
    }
    let total = s[n - 1];
    let ahead = p
        .iter()
        .zip(&s)
        .find(|(_, sj)| **sj >= 2.0)
        .map_or(p[n - 1], |(q, _)| *q);
    let raw = unit(sub(ahead, p[0]));
    let theta = cross(t, raw).atan2(t[0] * raw[0] + t[1] * raw[1]).abs();
    if theta < 1e-9 {
        return;
    }
    let lead = (3.0 * theta * radius + 2.0).min(0.45 * total);
    let p0 = p[0];
    for j in 1..n {
        let u = s[j] / lead;
        if u >= 1.0 {
            break;
        }
        let w = 1.0 - u * u * (3.0 - 2.0 * u);
        let line = add(p0, scale(t, s[j]));
        p[j] = add(p[j], scale(sub(line, p[j]), w));
    }
}

/// Relaxes the interior stations of a run (both ends fixed) where the turning
/// radius measured as the validator does (circumradius over `WINDOW` stations
/// either side, reaching back into the previous stations `hist`) falls below
/// `radius`. Each pass moves the stations of a tight window towards their
/// neighbours' mean by a weight that grows from 0 with the radius deficit, so the
/// stations (and the run length and end) move continuously with the input.
fn hold_radius(p: &mut [P2], hist: &[P2], radius: f64) {
    const PASSES: usize = 1500;
    let n = p.len();
    if n < 3 {
        return;
    }
    let h = hist.len();
    // The next run leaves along the end tangent, so `WINDOW` stations continue the
    // end straight (rebuilt every pass, never moved) to measure the last windows.
    let mut q: Vec<P2> = hist.iter().copied().chain(p.iter().copied()).collect();
    let e = q.len();
    q.extend(std::iter::repeat_n([0.0, 0.0], WINDOW));
    let m = q.len();
    let extend = |q: &mut [P2]| {
        let step = sub(q[e - 1], q[e - 2]);
        for k in 0..WINDOW {
            q[e + k] = add(q[e - 1], scale(step, (k + 1) as f64));
        }
    };
    let target = radius * 1.005;
    let four_target_sq = 4.0 * target * target;
    let band = 0.02 * radius;
    let mut weight = vec![0.0f64; m];
    let mut prev = vec![[0.0; 2]; m];
    for _ in 0..PASSES {
        extend(&mut q);
        weight.fill(0.0);
        let mut tight = false;
        for c in WINDOW..m.saturating_sub(WINDOW) {
            if c + WINDOW <= h {
                continue;
            }
            let Some(r) =
                circumradius_if_below(q[c - WINDOW], q[c], q[c + WINDOW], target, four_target_sq)
            else {
                continue;
            };
            tight = true;
            let w = ((target - r) / band).min(1.0);
            for v in &mut weight[(c - WINDOW).max(h + 1)..(c + WINDOW + 1).min(e - 1)] {
                *v = v.max(w);
            }
        }
        if !tight {
            break;
        }
        prev.copy_from_slice(&q);
        for i in h + 1..e - 1 {
            let w = 0.5 * weight[i];
            if w > 0.0 {
                let mid = scale(add(prev[i - 1], prev[i + 1]), 0.5);
                q[i] = add(prev[i], scale(sub(mid, prev[i]), w));
            }
        }
    }
    p.copy_from_slice(&q[h..e]);
}

/// Plan length along `a` whose shortest edge measure is `h / g`, then the
/// stations of that run with elevations that climb exactly `h`.
fn ramp_run(
    a: &RingPath,
    b: &RingPath,
    start: f64,
    dir: f64,
    h: f64,
    g: f64,
    z0: f64,
    widths: &dyn Fn(f64) -> f64,
    t0: Option<P2>,
    radius: f64,
    hist: &[P2],
) -> Run {
    // One percent of margin keeps every window strictly below the limit.
    let target = 1.01 * h / g;
    let need = h / g;
    let stations = (target.ceil() as usize).max(8);
    let short_of = |l: f64| run_geometry(a, b, start, dir, l, stations, widths, t0, radius, hist).1;
    // Evaluated (length, short) pairs; the chosen length is the one closest to the
    // target among those whose short measure reaches `h / g`.
    let mut seen: Vec<(f64, f64)> = Vec::new();
    let mut l0 = target;
    let s0 = short_of(l0);
    seen.push((l0, s0));
    let mut f0 = s0 - target;
    let mut l1 = if s0 > 0.0 { l0 * target / s0 } else { 2.0 * l0 };
    for _ in 0..16 {
        let s1 = short_of(l1);
        seen.push((l1, s1));
        let f1 = s1 - target;
        if f1.abs() <= 1e-10 * target {
            break;
        }
        let denom = f1 - f0;
        let next = if denom.abs() > 1e-300 {
            l1 - f1 * (l1 - l0) / denom
        } else {
            l1 * target / s1.max(1e-9)
        };
        l0 = l1;
        f0 = f1;
        l1 = next.clamp(0.25 * target, 4.0 * target + a.length);
    }
    let pick = |seen: &[(f64, f64)]| {
        seen.iter()
            .filter(|(_, s)| *s >= need)
            .min_by(|x, y| (x.1 - target).abs().total_cmp(&(y.1 - target).abs()))
            .copied()
    };
    if pick(&seen).is_none_or(|(_, s)| s - target > 0.005 * target) {
        // The secant stalled (the short measure is not smooth in the length where
        // the radius hold kicks in): bisect between the longest length that falls
        // short and the shortest that reaches the target.
        let mut lo = seen
            .iter()
            .filter(|(_, s)| *s < target)
            .map(|p| p.0)
            .fold(0.0f64, f64::max);
        let mut hi = seen
            .iter()
            .filter(|(_, s)| *s >= target)
            .map(|p| p.0)
            .fold(f64::INFINITY, f64::min);
        let cap = 4.0 * target + a.length;
        while !hi.is_finite() {
            let l = (2.0 * lo.max(target)).min(cap);
            let s = short_of(l);
            seen.push((l, s));
            if s >= target || l >= cap {
                hi = l;
            } else {
                lo = l;
            }
        }
        bisect(lo, hi, 40, 1e-9 * target, |mid| {
            let s = short_of(mid);
            seen.push((mid, s));
            s >= target
        });
    }
    let l_best = pick(&seen).map_or_else(
        || {
            seen.iter()
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .map_or(target, |p| p.0)
        },
        |p| p.0,
    );
    let (mut run, short) =
        run_geometry(a, b, start, dir, l_best, stations, widths, t0, radius, hist);
    let g_eff = if short > 0.0 {
        h / short
    } else {
        f64::INFINITY
    };
    let mut z = Vec::with_capacity(run.p.len());
    z.push(z0);
    let mut acc = 0.0;
    let last = run.z.len();
    for (j, step) in run.z.iter().enumerate() {
        acc += step;
        z.push(if j + 1 == last {
            z0 + h
        } else {
            z0 + g_eff * acc
        });
    }
    run.z = z;
    run
}

fn strip_region(run: &Run) -> Region {
    let mut ring: Ring = run.left.clone();
    ring.extend(run.right.iter().rev().copied());
    let ring = if signed_area(&ring) < 0.0 {
        ring.into_iter().rev().collect()
    } else {
        ring
    };
    union_all(&[ring])
}

fn guide(region: &Region, d: f64, arc: f64, what: &str) -> Result<RingPath, MineplanningError> {
    let off = wf(offset_uniform(region, d, Join::Round, arc))?;
    main_ring(&off).map(|r| RingPath::new(r)).ok_or_else(|| {
        solver_err(
            "design_pit",
            format!("the ramp guide ring vanished: {what}"),
        )
    })
}

struct RampState<'r> {
    rule: &'r RampRule,
    id: u32,
    anchor: f64,
    prev_guide: Option<RingPath>,
    pos: Option<f64>,
    prev_tan: Option<P2>,
    dir: f64,
    /// Start elevation of the next leg when a graded switchback climbed.
    z_start: Option<f64>,
    pending_az: Vec<f64>,
    stations: Vec<RampStation>,
    reached_ground: bool,
}

impl RampState<'_> {
    /// Appends stations; the first point is shared with the previous run and skipped.
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        p: &[P2],
        z: &[f64],
        width: &[f64],
        left: &[P2],
        right: &[P2],
        level: u32,
        switchback: bool,
        exit: bool,
    ) {
        let skip = usize::from(!self.stations.is_empty());
        let mut last_p = self.stations.last().map(|s| [s.p[0], s.p[1]]);
        let mut chain = self.stations.last().map_or(0.0, |s| s.chainage);
        for j in skip..p.len() {
            if let Some(lp) = last_p {
                chain += dist(lp, p[j]);
            }
            last_p = Some(p[j]);
            self.stations.push(RampStation {
                chainage: chain,
                p: [p[j][0], p[j][1], z[j]],
                width: width[j],
                radius: f64::INFINITY,
                left: left[j],
                right: right[j],
                level,
                centre_gradient: 0.0,
                inside_gradient: 0.0,
                ramp: self.id,
                switchback,
                exit,
            });
        }
    }

    fn end(&self) -> P2 {
        let s = self.stations.last().expect("a ramp leg has stations");
        [s.p[0], s.p[1]]
    }
}

/// Cuts a run at the first station that reaches the ground, interpolating the
/// crossing; returns whether it reached the ground.
fn truncate_at_ground(run: &mut Run, topo: &TopoIndex) -> bool {
    let gap = |p: P2, z: f64| topo.height(p).map_or(f64::NEG_INFINITY, |g| g - z);
    let n = run.p.len();
    let mut prev = gap(run.p[0], run.z[0]);
    for j in 1..n {
        let cur = gap(run.p[j], run.z[j]);
        if cur <= 0.0 {
            let f = if prev.is_finite() && cur.is_finite() && prev > cur {
                (prev / (prev - cur)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let p = add(run.p[j - 1], scale(sub(run.p[j], run.p[j - 1]), f));
            let z = run.z[j - 1] + f * (run.z[j] - run.z[j - 1]);
            let w = run.width[j - 1] + f * (run.width[j] - run.width[j - 1]);
            // Road edges along the interpolated normal keep the full width at the cut
            // and step by about `f` of their own step, like the elevation.
            let normal = |k: usize| unit(sub(run.left[k], run.right[k]));
            let nl = unit(add(scale(normal(j - 1), 1.0 - f), scale(normal(j), f)));
            let (l, r) = (add(p, scale(nl, 0.5 * w)), add(p, scale(nl, -0.5 * w)));
            run.p.truncate(j);
            run.left.truncate(j);
            run.right.truncate(j);
            run.z.truncate(j);
            run.width.truncate(j);
            run.p.push(p);
            run.left.push(l);
            run.right.push(r);
            run.z.push(z);
            run.width.push(w);
            return true;
        }
        prev = cur;
    }
    false
}

/// Stations every metre along a planar Dubins path, with road edges and
/// elevations: flat at `z0`, or climbing `g` times the shortest of the
/// two edge steps and the centreline step. Returns `(run, end_psi, plan_length)`.
fn dubins_run(
    start: [f64; 4],
    end: [f64; 4],
    radius: f64,
    width: f64,
    g: Option<f64>,
) -> (Run, f64, f64) {
    let word = shortest_planar(start, end, radius);
    let plan_len = word.length();
    let line = Centreline {
        start,
        segments: word.segments(0.0, 0.0),
    };
    let end_psi = line.end().1;
    let mut states = line.sample(1.0);
    // A near-zero last segment leaves a sample next to the end; drop it so no
    // station pair is too short to measure a radius on.
    let k = states.len();
    let (a, b) = (states[k - 1].p, states[k.saturating_sub(2)].p);
    if k >= 3 && dist([a[0], a[1]], [b[0], b[1]]) < 1e-3 {
        states.remove(k - 2);
    }
    let n = states.len();
    let mut run = Run {
        p: Vec::with_capacity(n),
        width: vec![width; n],
        left: Vec::with_capacity(n),
        right: Vec::with_capacity(n),
        z: Vec::with_capacity(n),
    };
    for st in &states {
        let p = [st.p[0], st.p[1]];
        let nl = [-st.psi.sin(), st.psi.cos()];
        run.p.push(p);
        run.left.push(add(p, scale(nl, 0.5 * width)));
        run.right.push(add(p, scale(nl, -0.5 * width)));
    }
    let mut z = start[2];
    run.z.push(z);
    for j in 1..n {
        if let Some(g) = g {
            z += g * min_edge_step(&run.p, &run.left, &run.right, j - 1, j);
        }
        run.z.push(z);
    }
    (run, end_psi, plan_len)
}

/// Signed plan sweep (in the travel direction) of a run about `c`.
fn sweep(c: P2, pts: &[P2], dir: f64) -> f64 {
    let mut total = 0.0;
    for w in pts.windows(2) {
        total += wrap(angle_about(c, w[1]) - angle_about(c, w[0]));
    }
    dir * total
}

/// Point on `guide` (with its travel heading) whose flat Dubins connector to
/// the exit pose is shortest within 2 m either side, searched every metre within a
/// turning-circle reach of the exit's projection; returns the point and that length.
fn exit_target(guide: &RingPath, dir: f64, rule: &RampRule, z: f64) -> (P2, f64) {
    let exit = [rule.exit_point[0], rule.exit_point[1]];
    let end = [exit[0], exit[1], z, rule.exit_azimuth_deg];
    let s0 = guide.project(exit).0;
    let reach = (4.0 * rule.min_turn_radius_m + 2.0 * rule.width_m).min(0.5 * guide.length);
    let m = reach.ceil() as i64;
    let point = |s: f64| {
        let p = guide.at(s);
        let t = sub(guide.at(s + 0.5 * dir), guide.at(s - 0.5 * dir));
        if norm(t) < 1e-12 {
            return f64::INFINITY;
        }
        let az = azimuth_of(t[1].atan2(t[0]));
        shortest_planar([p[0], p[1], z, az], end, rule.min_turn_radius_m).length()
    };
    // The shortest connector jumps to a loop just past the best point, and a ramp end
    // lands only near its target, so each point is scored by the longest connector
    // within 2 m either side of it.
    let cost = |s: f64| {
        (-2..=2)
            .map(|k| point(s + dir * f64::from(k)))
            .fold(0.0f64, f64::max)
    };
    let mut best = (f64::INFINITY, s0);
    let total_pts = (2 * m + 5) as usize;
    let mut win = [0.0f64; 5];
    for idx in 0..total_pts {
        let j = -m - 2 + idx as i64;
        win[idx % 5] = point(s0 + j as f64);
        if idx >= 4 {
            let i = -m + (idx - 4) as i64;
            let len = win[0].max(win[1]).max(win[2]).max(win[3]).max(win[4]);
            if len < best.0 {
                best = (len, s0 + i as f64);
            }
        }
    }
    // Golden-section refinement within a metre either side, so the target moves
    // continuously with the guide.
    let phi = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = (best.1 - 1.0, best.1 + 1.0);
    let (mut c, mut d) = (b - phi * (b - a), a + phi * (b - a));
    let (mut fc, mut fd) = (cost(c), cost(d));
    for _ in 0..40 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = cost(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = cost(d);
        }
    }
    let s = 0.5 * (a + b);
    let len = cost(s);
    if len <= best.0 {
        (guide.at(s), len)
    } else {
        (guide.at(best.1), best.0)
    }
}

fn build(
    ctx: &Ctx,
    pins: &[VertexPin],
    overrides: &[SegmentOverride],
    ramps: &[(&RampRule, f64)],
) -> Result<Built, MineplanningError> {
    let n = ctx.n;
    let h = ctx.h;
    let arc = ctx.arc;
    let mut steps = ctx.floor_steps.clone();
    let mut levels: Vec<Level> = Vec::with_capacity(n as usize);
    let mut pending_strip: Region = Vec::new();
    let mut top_strip: Region = Vec::new();
    let mut top_crest_raw: Region = Vec::new();
    let mut states: Vec<RampState> = ramps
        .iter()
        .enumerate()
        .map(|(i, &(rule, anchor))| RampState {
            rule,
            id: i as u32,
            anchor,
            prev_guide: None,
            pos: None,
            prev_tan: None,
            dir: if rule.clockwise { -1.0 } else { 1.0 },
            z_start: None,
            pending_az: rule.switchback_azimuths_deg.clone(),
            stations: Vec::new(),
            reached_ground: false,
        })
        .collect();
    for k in 0..n {
        let layer = ctx.wall_layer[k as usize];
        let raw_toe = if k == 0 {
            ctx.floor.clone()
        } else {
            let prev = &levels[k as usize - 1];
            let berm = wf(offset_region(
                &prev.crest,
                &berm_dists(&prev.crest_segs),
                true,
                Join::Round,
                arc,
            ))?;
            steps.push(format!("BermOffset(bench={k})"));
            let mut parts: Vec<Ring> = berm;
            parts.extend(ctx.layers[k as usize].iter().cloned());
            if !pending_strip.is_empty() {
                parts.append(&mut pending_strip);
                steps.push(format!("RampCut(bench={k})"));
            }
            union_all(&parts)
        };
        if raw_toe.is_empty() {
            return Err(solver_err("design_pit", format!("bench {k} toe vanished")));
        }
        let (mut toe, mut toe_segs) = ctx.wall(&raw_toe, layer, true)?;
        let mut toe_pinned = vec![false; toe[0].len()];
        if apply_pins(&mut toe, &mut toe_pinned, pins, k, StringKind::Toe)? {
            toe_segs = ctx.wall(&toe, layer, false)?.1;
            steps.push(format!("PinVertices(bench={k}, kind=toe)"));
        }
        apply_overrides(&mut toe_segs, overrides, k, StringKind::Toe)?;
        let crest_raw = wf(offset_region(
            &toe,
            &face_dists(h, &toe_segs, 1.0),
            true,
            Join::Mitre,
            arc,
        ))?;
        steps.push(format!("FaceOffset(bench={k})"));

        let mut strips: Vec<Ring> = Vec::new();
        let mut legs: Vec<(usize, Vec<P2>, P2)> = Vec::new();
        for (i, st) in states.iter_mut().enumerate() {
            if st.reached_ground {
                continue;
            }
            let rule = st.rule;
            let w_start = rule.width_at(k, 0.0);
            let w_end = rule.width_at(k, 1.0);
            let a = match st.prev_guide.take() {
                Some(g) => g,
                None => guide(
                    &toe,
                    -0.5 * w_start,
                    arc,
                    "floor inset by half the ramp width",
                )?,
            };
            let start = match st.pos {
                Some(s) => s,
                None => a.ray_hit(ctx.centre, st.anchor).0,
            };
            let b = guide(
                &crest_raw,
                0.5 * w_end,
                arc,
                "crest outset by half the ramp width",
            )?;
            let widths = |u: f64| rule.width_at(k, u);
            let z0 = st.z_start.take().unwrap_or(ctx.z(k));
            let ns = st.stations.len();
            let hist: Vec<P2> = st.stations
                [ns.saturating_sub(2 * WINDOW + 1)..ns.saturating_sub(1)]
                .iter()
                .map(|s| [s.p[0], s.p[1]])
                .collect();
            let mut run = ramp_run(
                &a,
                &b,
                start,
                st.dir,
                ctx.z(k + 1) - z0,
                rule.max_gradient,
                z0,
                &widths,
                st.prev_tan,
                rule.min_turn_radius_m,
                &hist,
            );
            if let Some(ti) = ctx.topo_index.as_ref()
                && truncate_at_ground(&mut run, ti)
            {
                st.reached_ground = true;
                steps.push(format!("RampDaylight(ramp={i}, bench={k})"));
            }
            let np = run.p.len();
            if np >= 2 {
                st.prev_tan = Some(unit(sub(run.p[np - 1], run.p[np - 2])));
                strips.extend(strip_region(&run));
            }
            st.push(
                &run.p, &run.z, &run.width, &run.left, &run.right, k, false, false,
            );
            let end = st.end();
            st.pos = Some(b.project(end).0);
            st.prev_guide = Some(b);
            legs.push((i, run.p, end));
        }

        let top = match ctx.topo {
            None => k + 1 == n,
            Some(_) => {
                let mut parts = crest_raw.clone();
                parts.extend(strips.iter().cloned());
                let test = union_all(&parts);
                let wet = clip_to_ground(&test, &ctx.ground[k as usize + 1]);
                let daylit = region_area(&wet) <= 1e-9 * region_area(&test).max(1.0);
                if !daylit && k + 1 == n {
                    return Err(solver_err(
                        "design_pit",
                        format!(
                            "the pit walls reach the top of the block model (z = {}) before they daylight; extend the model above the topography",
                            ctx.z(n)
                        ),
                    ));
                }
                daylit
            }
        };

        if !top {
            for (i, pts, end) in &legs {
                let st = &mut states[*i];
                if st.reached_ground {
                    continue;
                }
                let Some(&az) = st.pending_az.first() else {
                    continue;
                };
                let a0 = angle_about(ctx.centre, pts[0]);
                let reach = sweep(ctx.centre, pts, st.dir);
                let to_az = (st.dir * (heading_of(az) - a0)).rem_euclid(std::f64::consts::TAU);
                if to_az > reach {
                    continue;
                }
                st.pending_az.remove(0);
                let rule = st.rule;
                let r_s = rule.switchback_radius_m;
                let w = rule.width_at(k + 1, 0.0);
                let b_ring = st
                    .prev_guide
                    .as_ref()
                    .expect("a leg leaves its guide")
                    .pts
                    .clone();
                let lane = wf(offset_uniform(&[b_ring], 2.0 * r_s, Join::Round, arc))?;
                let lane = main_ring(&lane).map(|r| RingPath::new(r)).ok_or_else(|| {
                    solver_err(
                        "design_pit",
                        format!("the switchback lane of ramp {i} vanished on bench {k}"),
                    )
                })?;
                let q = lane.project(*end).1;
                let t = st.prev_tan.unwrap_or([1.0, 0.0]);
                let psi = t[1].atan2(t[0]);
                let z = ctx.z(k + 1);
                let g = rule.switchback_graded.then_some(rule.max_gradient / 1.01);
                let (pad, pad_psi, _) = dubins_run(
                    [end[0], end[1], z, azimuth_of(psi)],
                    [q[0], q[1], z, azimuth_of(psi + std::f64::consts::PI)],
                    r_s,
                    w,
                    g,
                );
                let climb = pad.z.last().copied().unwrap_or(z) - z;
                if climb >= h {
                    return Err(solver_err(
                        "design_pit",
                        format!(
                            "the graded switchback of ramp {i} on bench {k} climbs {climb:.3} m, at least a bench height ({h} m)"
                        ),
                    ));
                }
                if g.is_some() {
                    st.z_start = Some(z + climb);
                }
                st.prev_tan = Some([pad_psi.cos(), pad_psi.sin()]);
                st.push(
                    &pad.p, &pad.z, &pad.width, &pad.left, &pad.right, k, true, false,
                );
                strips.extend(strip_region(&pad));
                let qe = st.end();
                st.pos = Some(lane.project(qe).0);
                st.prev_guide = Some(lane);
                st.dir = -st.dir;
                steps.push(format!(
                    "Switchback(ramp={i}, bench={k}, azimuth_deg={az}, radius_m={r_s}, graded={})",
                    rule.switchback_graded
                ));
            }
        }

        let crest_region = if top {
            top_crest_raw = crest_raw.clone();
            if strips.is_empty() {
                crest_raw
            } else {
                let mut parts = crest_raw;
                top_strip = union_all(&strips);
                parts.extend(top_strip.iter().cloned());
                steps.push(format!("RampCut(bench={k}, rim)"));
                union_all(&parts)
            }
        } else {
            pending_strip = strips;
            crest_raw
        };
        let (mut crest, mut crest_segs) = ctx.wall(&crest_region, layer, true)?;
        let mut crest_pinned = vec![false; crest[0].len()];
        if apply_pins(&mut crest, &mut crest_pinned, pins, k, StringKind::Crest)? {
            crest_segs = ctx.wall(&crest, layer, false)?.1;
            steps.push(format!("PinVertices(bench={k}, kind=crest)"));
        }
        apply_overrides(&mut crest_segs, overrides, k, StringKind::Crest)?;
        if overrides.iter().any(|o| o.bench == k) {
            steps.push(format!("SegmentOverride(bench={k})"));
        }
        levels.push(Level {
            toe,
            toe_segs,
            toe_pinned,
            crest,
            crest_segs,
            crest_pinned,
        });
        if top {
            break;
        }
    }
    let nl = levels.len() as u32;
    let z_top = ctx.z(nl);
    let mut ramp_ends = Vec::with_capacity(states.len());
    let mut ramp_sets = Vec::with_capacity(states.len());
    for (i, mut st) in states.into_iter().enumerate() {
        let end = st.end();
        let tan = st.prev_tan.unwrap_or([1.0, 0.0]);
        ramp_ends.push(RampEnd {
            end,
            dir: st.dir,
            guide: st.prev_guide.clone(),
            unreached_switchbacks: st.pending_az.clone(),
            reached_ground: st.reached_ground,
            exit_heading: None,
            exit_length: None,
        });
        if ctx.topo.is_none() || st.reached_ground {
            // Flat connector off the rim, or an exit road running on the ground
            // from the daylight point to the exit pose.
            let rule = st.rule;
            let z0 = if ctx.topo.is_some() {
                st.stations.last().map_or(z_top, |s| s.p[2])
            } else {
                z_top
            };
            let exit = [rule.exit_point[0], rule.exit_point[1]];
            let az = azimuth_of(tan[1].atan2(tan[0]));
            let (mut conn, end_psi, len) = dubins_run(
                [end[0], end[1], z0, az],
                [exit[0], exit[1], z0, rule.exit_azimuth_deg],
                rule.min_turn_radius_m,
                rule.width_at(nl - 1, 1.0),
                None,
            );
            if let Some(ti) = ctx.topo_index.as_ref() {
                for (j, p) in conn.p.iter().enumerate().skip(1) {
                    conn.z[j] = ti.height(*p).ok_or_else(|| {
                        solver_err(
                            "design_pit",
                            format!(
                                "the exit road of ramp {i} leaves the topography at ({:.3}, {:.3})",
                                p[0], p[1]
                            ),
                        )
                    })?;
                }
            }
            ramp_ends[i].exit_heading = Some(azimuth_of(end_psi));
            ramp_ends[i].exit_length = Some(len);
            if conn.p.len() >= 2 {
                st.push(
                    &conn.p,
                    &conn.z,
                    &conn.width,
                    &conn.left,
                    &conn.right,
                    nl - 1,
                    false,
                    true,
                );
                let label = if ctx.topo.is_some() {
                    "ExitRoad"
                } else {
                    "ExitConnector"
                };
                steps.push(format!("{label}(ramp={i})"));
            }
        }
        finish_stations(&mut st.stations);
        ramp_sets.push(st.stations);
    }
    Ok(Built {
        levels,
        ramp: ramp_sets.iter().flatten().cloned().collect(),
        ramp_sets,
        ramp_ends,
        top_strip,
        top_crest_raw,
        steps,
    })
}

const WINDOW: usize = 5;
const MAX_RAMP_PASSES: u32 = 12;

#[inline]
fn circumradius_if_below(a: P2, b: P2, c: P2, target: f64, four_target_sq: f64) -> Option<f64> {
    let ab2 = dist_sq(a, b);
    let bc2 = dist_sq(b, c);
    let ca2 = dist_sq(c, a);
    let area2 = cross(sub(b, a), sub(c, a)).abs();
    let rhs = four_target_sq * area2 * area2;
    let lhs = ab2 * bc2 * ca2;
    if rhs.is_finite() && lhs >= rhs {
        return None;
    }
    let ab = ab2.sqrt();
    let bc = bc2.sqrt();
    let ca = ca2.sqrt();
    if area2 <= 1e-12 * (ab * bc).max(1e-300) {
        return None;
    }
    let r = ab * bc * ca / (2.0 * area2);
    (r < target).then_some(r)
}

fn circumradius(a: P2, b: P2, c: P2) -> f64 {
    let ab = dist_sq(a, b).sqrt();
    let bc = dist_sq(b, c).sqrt();
    let ca = dist_sq(c, a).sqrt();
    let area2 = cross(sub(b, a), sub(c, a)).abs();
    if area2 <= 1e-12 * (ab * bc).max(1e-300) {
        f64::INFINITY
    } else {
        ab * bc * ca / (2.0 * area2)
    }
}

fn finish_stations(st: &mut [RampStation]) {
    let n = st.len();
    if n < 2 {
        return;
    }
    let xy = |s: &RampStation| [s.p[0], s.p[1]];
    for j in 0..n {
        let (lo, hi) = (j.saturating_sub(WINDOW), (j + WINDOW).min(n - 1));
        st[j].radius = if lo < j && j < hi {
            circumradius(xy(&st[lo]), xy(&st[j]), xy(&st[hi]))
        } else {
            f64::INFINITY
        };
    }
    for j in 0..n {
        let (i0, i1) = if j + 1 < n { (j, j + 1) } else { (j - 1, j) };
        let dz = st[i1].p[2] - st[i0].p[2];
        let ds = dist(xy(&st[i0]), xy(&st[i1]));
        let dl = dist(st[i0].left, st[i1].left);
        let dr = dist(st[i0].right, st[i1].right);
        st[j].centre_gradient = if ds > 0.0 { dz / ds } else { 0.0 };
        let edge = dl.min(dr);
        st[j].inside_gradient = if edge > 0.0 {
            dz / edge
        } else if dz == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
    }
}

fn push(report: &mut ValidationReport, severity: Severity, message: String) {
    report
        .findings
        .push(ValidationFinding { severity, message });
}

fn error_if(report: &mut ValidationReport, count: usize, msg: impl FnOnce() -> String) {
    if count > 0 {
        push(report, Severity::Error, msg());
    }
}

/// Nearest segment to `p`; among segments tied within 1e-6 m (at a shared vertex)
/// `steepest` keeps the one with the steepest face angle, the others the first.
fn nearest_seg(p: P2, region: &Region, segs: &[Vec<Seg>], steepest: bool) -> (f64, Option<Seg>) {
    let mut best: (f64, Option<Seg>) = (f64::INFINITY, None);
    let mut cutoff_sq = f64::INFINITY;
    for (ring, rs) in region.iter().zip(segs) {
        let n = ring.len();
        for i in 0..n {
            let (q, _) = crate::geom2d::closest_on_segment(p, ring[i], ring[(i + 1) % n]);
            let d2 = dist_sq(p, q);
            if d2 > cutoff_sq {
                continue;
            }
            let d = d2.sqrt();
            let tied = (d - best.0).abs() <= 1e-6;
            if (d < best.0 && !tied)
                || (tied && steepest && best.1.is_some_and(|b| rs[i].alpha > b.alpha))
            {
                let nd = d.min(best.0);
                best = (nd, Some(rs[i]));
                let c = nd + 1e-6;
                cutoff_sq = c * c;
            } else if tied {
                let nd = best.0.min(d);
                best.0 = nd;
                let c = nd + 1e-6;
                cutoff_sq = c * c;
            }
        }
    }
    best
}

fn validate(ctx: &Ctx, built: &Built, params: &PitDesignParams) -> ValidationReport {
    let mut report = ValidationReport::default();
    let h = ctx.h;
    // Snap rounding moves vertices by micrometres; findings start at 10 micrometres.
    let tol = 1e-5;
    let nl = built.levels.len();
    let floor_ok = offset_uniform(
        &built.levels[0].toe,
        -0.5 * params.min_floor_width_m * (1.0 - 1e-9),
        Join::Round,
        ctx.arc,
    )
    .is_ok_and(|r| !r.is_empty());
    if !floor_ok {
        push(
            &mut report,
            Severity::Error,
            format!(
                "floor width: the bench 0 toe is narrower than min_floor_width_m = {}",
                params.min_floor_width_m
            ),
        );
    }
    let check_bench = |k: usize| -> (Option<String>, Option<String>, usize) {
        let lv = &built.levels[k];
        // Face angle: every crest vertex sits at least H cot(alpha) from the toe,
        // with alpha the slope-table face angle of its nearest toe segment.
        let (mut bad, mut worst) = (0usize, 0.0f64);
        for ring in &lv.crest {
            for &v in ring {
                let (d_act, seg) = nearest_seg(v, &lv.toe, &lv.toe_segs, true);
                let Some(seg) = seg else { continue };
                let table_alpha = ctx
                    .slopes
                    .face_parameters(seg.domain, seg.az)
                    .map(|p| p.0)
                    .unwrap_or(seg.alpha);
                let d_req = h / table_alpha.to_radians().tan();
                let inside = contains(&lv.toe, v);
                if inside || d_act < d_req - tol * d_req.max(1.0) {
                    bad += 1;
                    let achieved = if inside {
                        90.0
                    } else {
                        (h / d_act).atan().to_degrees()
                    };
                    worst = worst.max(achieved - table_alpha);
                }
            }
        }
        let face_err = (bad > 0).then(|| {
            format!(
                "face angle: {bad} crest vertices on bench {k} are steeper than the slope table (worst by {worst:.4} deg)"
            )
        });
        let clamped_k = lv.crest_segs.iter().flatten().filter(|s| s.clamped).count();
        let berm_err = if k + 1 < nl {
            let next = &built.levels[k + 1];
            let (mut bad, mut worst) = (0usize, f64::INFINITY);
            for ring in &next.toe {
                for &v in ring {
                    let (d_act, seg) = nearest_seg(v, &lv.crest, &lv.crest_segs, false);
                    let Some(seg) = seg else { continue };
                    if contains(&lv.crest, v) || d_act < seg.min_berm - tol * seg.min_berm.max(1.0)
                    {
                        bad += 1;
                        worst = worst.min(d_act);
                    }
                }
            }
            (bad > 0).then(|| {
                format!(
                    "berm width: {bad} toe vertices on bench {} are closer than the minimum berm to the bench {k} crest (narrowest {worst:.4} m)",
                    k + 1
                )
            })
        } else {
            None
        };
        (face_err, berm_err, clamped_k)
    };
    let bench_results: Vec<(Option<String>, Option<String>, usize)> = if nl > 1 {
        (0..nl).into_par_iter().map(check_bench).collect()
    } else {
        (0..nl).map(check_bench).collect()
    };
    let mut clamped = 0usize;
    for (face_err, berm_err, c) in bench_results {
        if let Some(msg) = face_err {
            push(&mut report, Severity::Error, msg);
        }
        if let Some(msg) = berm_err {
            push(&mut report, Severity::Error, msg);
        }
        clamped += c;
    }
    if clamped > 0 {
        push(
            &mut report,
            Severity::Warning,
            format!("berm width held at the slope-table minimum on {clamped} crest segments"),
        );
    }
    for (i, rule) in params.ramps.iter().enumerate() {
        validate_ramp(ctx, built, i, rule, &mut report);
    }
    validate_ramp_overlap(ctx, built, params, &mut report);
    if let Some(ti) = ctx.topo_index.as_ref() {
        let top = &built.levels[nl - 1].crest;
        let outside = region_area(&boolean(
            top,
            &ti.coverage(),
            BoolOp::Difference,
            FillRule::NonZero,
        ));
        if outside > 1e-6 * region_area(top).max(1.0) {
            push(
                &mut report,
                Severity::Error,
                format!(
                    "topography coverage: {outside:.3} m2 of the top crest lies outside the topography, so the daylight line there is unknown"
                ),
            );
        }
    }
    report
}

/// Plan overlap of road stations at different elevations: between ramps, and
/// along one ramp beyond a switchback's reach in chainage.
fn validate_ramp_overlap(
    ctx: &Ctx,
    built: &Built,
    params: &PitDesignParams,
    report: &mut ValidationReport,
) {
    let st = &built.ramp;
    if st.len() < 2 {
        return;
    }
    let max_w = st.iter().map(|s| s.width).fold(0.0f64, f64::max);
    let mut order: Vec<usize> = (0..st.len()).collect();
    order.sort_unstable_by(|&i, &j| st[i].p[0].total_cmp(&st[j].p[0]));
    let reaches: Vec<f64> = params
        .ramps
        .iter()
        .map(|rule| 4.0 * rule.width_m + std::f64::consts::PI * rule.switchback_radius_m)
        .collect();
    let z_thresh = 0.25 * ctx.h;
    let mut bad = 0usize;
    for oi in 0..order.len() {
        let a = &st[order[oi]];
        for &j in &order[oi + 1..] {
            let b = &st[j];
            let dx = b.p[0] - a.p[0];
            if dx >= max_w {
                break;
            }
            if (a.p[2] - b.p[2]).abs() < z_thresh {
                continue;
            }
            if a.ramp == b.ramp && (b.chainage - a.chainage).abs() < reaches[a.ramp as usize] {
                continue;
            }
            let thresh = 0.5 * (a.width + b.width) - 1e-6;
            if thresh > 0.0 && dx < thresh {
                let dy = b.p[1] - a.p[1];
                if dy.abs() < thresh && dx * dx + dy * dy < thresh * thresh {
                    bad += 1;
                }
            }
        }
    }
    if bad > 0 {
        push(
            report,
            Severity::Error,
            format!("ramp overlap: {bad} station pairs share road in plan at different elevations"),
        );
    }
}

fn validate_ramp(
    ctx: &Ctx,
    built: &Built,
    id: usize,
    rule: &RampRule,
    report: &mut ValidationReport,
) {
    let st = &built.ramp_sets[id];
    let end = &built.ramp_ends[id];
    let n = st.len();
    let g = rule.max_gradient;
    let (mut w_bad, mut r_bad, mut gi_bad, mut gc_bad, mut cut_bad) = (0, 0, 0, 0, 0);
    let (mut sw_bad, mut sw_min, mut sw_n) = (0, f64::INFINITY, 0usize);
    let (mut conn_bad, mut fold_bad) = (0, 0);
    let (mut r_min, mut gi_max, mut gc_max) = (f64::INFINITY, 0.0f64, 0.0f64);
    let nb = built.levels.len();
    let tag = if id == 0 {
        String::new()
    } else {
        format!(" (ramp {id})")
    };
    for s in st {
        if dist(s.left, s.right) < s.width - 1e-5 {
            w_bad += 1;
        }
        if s.radius < rule.min_turn_radius_m * (1.0 - 1e-6) {
            r_bad += 1;
        }
        // A negative inside radius: the inside road edge runs backward.
        if s.radius < 0.5 * s.width {
            fold_bad += 1;
        }
        r_min = r_min.min(s.radius);
        if s.switchback {
            sw_n += 1;
            sw_min = sw_min.min(s.radius);
            if s.radius < rule.switchback_radius_m * (1.0 - 1e-6) {
                sw_bad += 1;
            }
        }
        if s.exit {
            let p = [s.p[0], s.p[1]];
            let inside = match ctx.topo_index.as_ref() {
                None => contains(&built.top_crest_raw, p),
                // Over the pit opening: inside a bench crest that lies below the ground.
                Some(ti) => ti.height(p).is_some_and(|g| {
                    built
                        .levels
                        .iter()
                        .enumerate()
                        .any(|(k, l)| g > ctx.z(k as u32 + 1) + 1e-6 && contains(&l.crest, p))
                }),
            };
            if inside {
                conn_bad += 1;
            }
            continue;
        }
        let lv = s.level as usize;
        let cut: &Region = if lv + 1 < nb {
            &built.levels[lv + 1].toe
        } else {
            &built.levels[nb - 1].crest
        };
        for e in [s.left, s.right] {
            if !contains(cut, e) && boundary_distance(e, cut) > 1e-5 {
                cut_bad += 1;
            }
        }
    }
    // Gradients over windows of stations along both road edges and the centreline.
    let xy = |s: &RampStation| [s.p[0], s.p[1]];
    for j in 0..n.saturating_sub(1) {
        let hi = (j + WINDOW).min(n - 1);
        let dz = st[hi].p[2] - st[j].p[2];
        let (mut dl, mut dr, mut dc) = (0.0, 0.0, 0.0);
        for i in j..hi {
            dl += dist(st[i].left, st[i + 1].left);
            dr += dist(st[i].right, st[i + 1].right);
            dc += dist(xy(&st[i]), xy(&st[i + 1]));
        }
        let edge = dl.min(dr);
        let gi = if edge > 0.0 {
            dz.abs() / edge
        } else if dz.abs() == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        let gc = if dc > 0.0 {
            dz.abs() / dc
        } else if dz.abs() == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        gi_max = gi_max.max(gi);
        gc_max = gc_max.max(gc);
        if gi > g * (1.0 + 1e-9) {
            gi_bad += 1;
        }
        if gc > g * (1.0 + 1e-9) {
            gc_bad += 1;
        }
    }
    error_if(report, w_bad, || {
        format!("ramp width{tag}: {w_bad} stations narrower than the rule width")
    });
    error_if(report, r_bad, || {
        format!(
            "turn radius{tag}: {r_bad} stations turn tighter than {} m (tightest {r_min:.3} m)",
            rule.min_turn_radius_m
        )
    });
    error_if(report, fold_bad, || {
        format!(
            "inside radius{tag}: {fold_bad} stations turn tighter than half the road width (tightest {r_min:.3} m), so the inside road edge folds back"
        )
    });
    error_if(report, sw_bad, || {
        format!(
            "switchback radius{tag}: {sw_bad} of {sw_n} switchback stations turn tighter than {} m (tightest {sw_min:.3} m)",
            rule.switchback_radius_m
        )
    });
    error_if(report, gi_bad, || {
        format!("inside gradient{tag}: {gi_bad} windows exceed {g} (steepest {gi_max:.6})")
    });
    error_if(report, gc_bad, || {
        format!("centreline gradient{tag}: {gc_bad} windows exceed {g} (steepest {gc_max:.6})")
    });
    error_if(report, cut_bad, || {
        format!("ramp cut{tag}: {cut_bad} road edge points lie outside the excavated bench")
    });
    error_if(report, conn_bad, || {
        format!(
            "exit connector{tag}: {conn_bad} centreline points run inside the {}",
            if ctx.topo.is_some() {
                "pit opening"
            } else {
                "top crest"
            }
        )
    });
    if !end.unreached_switchbacks.is_empty() {
        push(
            report,
            Severity::Warning,
            format!(
                "switchbacks{tag}: azimuths {:?} were never reached before the ramp left the pit",
                end.unreached_switchbacks
            ),
        );
    }
    let Some(last) = st.last() else { return };
    let miss = dist(xy(last), [rule.exit_point[0], rule.exit_point[1]]);
    let heading = end.exit_heading.or_else(|| end_heading(st).map(azimuth_of));
    let turn = heading.map_or(0.0, |a| {
        wrap((a - rule.exit_azimuth_deg).to_radians())
            .abs()
            .to_degrees()
    });
    if ctx.topo.is_some() && !end.reached_ground {
        push(
            report,
            Severity::Error,
            format!(
                "ramp{tag} reaches the top bench without meeting the topography, so no exit road joins it to exit_point"
            ),
        );
        return;
    }
    if miss > 1e-6 * rule.width_m.max(1.0) + 1e-6 {
        push(
            report,
            Severity::Error,
            format!("ramp exit{tag} ends {miss:.6} m from exit_point in plan"),
        );
    }
    if turn > 0.5 {
        push(
            report,
            Severity::Error,
            format!(
                "exit azimuth{tag}: the ramp leaves heading {:.3} deg, {turn:.3} deg off exit_azimuth_deg",
                heading.unwrap_or(0.0)
            ),
        );
    }
    let (rim, what) = match ctx.topo {
        None => (ctx.z(nb as u32), "the rim elevation"),
        Some(_) => (last.p[2], "the ground"),
    };
    if (rule.exit_point[2] - rim).abs() > 0.5 * ctx.h {
        push(
            report,
            Severity::Warning,
            format!(
                "ramp{tag} exits on {what} at {rim} m, not at exit_point z = {}",
                rule.exit_point[2]
            ),
        );
    }
}

/// Plan heading at the last station: the last chord's heading plus half its turn
/// from the chord before (exact on an arc sampled at equal steps).
fn end_heading(st: &[RampStation]) -> Option<f64> {
    let n = st.len();
    let xy = |s: &RampStation| [s.p[0], s.p[1]];
    let chord = |i: usize| {
        let t = sub(xy(&st[i + 1]), xy(&st[i]));
        t[1].atan2(t[0])
    };
    match n {
        0 | 1 => None,
        2 => Some(chord(0)),
        _ => {
            let (c1, c0) = (chord(n - 2), chord(n - 3));
            Some(c1 + 0.5 * wrap(c1 - c0))
        }
    }
}

fn sections(ctx: &Ctx, built: &Built) -> Result<Vec<Region>, MineplanningError> {
    let n = built.levels.len();
    let eval_bench = |k: usize| -> Result<Region, MineplanningError> {
        let lv = &built.levels[k];
        let mid = wf(offset_region(
            &lv.toe,
            &face_dists(ctx.h, &lv.toe_segs, 0.5),
            true,
            Join::Mitre,
            ctx.arc,
        ))?;
        let sec = if k + 1 == n && !built.top_strip.is_empty() {
            let mut parts = mid;
            parts.extend(built.top_strip.iter().cloned());
            union_all(&parts)
        } else {
            mid
        };
        Ok(match ctx.topo {
            Some(_) => clip_to_ground(&sec, &ctx.ground_mid[k]),
            None => sec,
        })
    };
    let results: Vec<Result<Region, MineplanningError>> = if n > 1 {
        (0..n).into_par_iter().map(eval_bench).collect()
    } else {
        (0..n).map(eval_bench).collect()
    };
    results.into_iter().collect()
}

/// Calls `f(bench, share)` for each bench slab crossed by the height `t` (fractions of
/// the block height, `[0, 1]` for a whole block) of a cell on block layer `iz`, with the
/// share of that height on the slab. Bench `k` spans `[k, k + 1] / ratio` block heights
/// above the bottom of layer `floor_layer`. Ends within 1e-9 bench heights of a bench
/// boundary snap to it, so a cell aligned with the benches gives one piece of share 1.
fn bench_pieces(iz: u32, t: [f64; 2], floor_layer: u32, ratio: f64, mut f: impl FnMut(i64, f64)) {
    let base = f64::from(iz) - f64::from(floor_layer);
    let snap = |u: f64| {
        let r = u.round();
        if (u - r).abs() <= 1e-9 { r } else { u }
    };
    let (u0, u1) = (snap((base + t[0]) * ratio), snap((base + t[1]) * ratio));
    let mut k = u0.floor();
    while k < u1 {
        let share = (u1.min(k + 1.0) - u0.max(k)) / (u1 - u0);
        if share > 0.0 {
            f(k as i64, share);
        }
        k += 1.0;
    }
}

/// Bench sections backed by grid-classified spatial indices for O(1) interior/exterior
/// block queries and zero-alloc clipping on boundary blocks.
struct SectionIndex<'a> {
    grids: Vec<Option<RegionSectionIndex<'a>>>,
}

impl<'a> SectionIndex<'a> {
    fn new(secs: &'a [Region]) -> Self {
        let grids = if secs.len() > 1 {
            secs.par_iter()
                .map(|s| RegionSectionIndex::new(s))
                .collect()
        } else {
            secs.iter().map(|s| RegionSectionIndex::new(s)).collect()
        };
        Self { grids }
    }

    #[inline]
    fn share(
        &self,
        k: i64,
        r: [f64; 4],
        area: f64,
        buf_a: &mut Vec<P2>,
        buf_b: &mut Vec<P2>,
    ) -> f64 {
        if !(0..self.grids.len() as i64).contains(&k) {
            return 0.0;
        }
        let Some(grid) = &self.grids[k as usize] else {
            return 0.0;
        };
        // Round-off can push a fully covered footprint a few ulps past one.
        (grid.overlap_area(r[0], r[1], r[2], r[3], buf_a, buf_b) / area).clamp(0.0, 1.0)
    }
}

fn cell_rect(grid: &BlockGrid, ix: u32, iy: u32) -> [f64; 4] {
    let x0 = grid.origin[0] + f64::from(ix) * grid.size[0];
    let y0 = grid.origin[1] + f64::from(iy) * grid.size[1];
    [x0, y0, x0 + grid.size[0], y0 + grid.size[1]]
}

/// Design fraction of every block, the height-weighted sum of its plan shares inside
/// the sections of the bench slabs it crosses, and the bench of its centre (-1 off the
/// designed benches).
fn fractions(ctx: &Ctx, secs: &[Region]) -> (Vec<f64>, Vec<i32>) {
    let g = ctx.grid;
    let nblk = g.n_blocks();
    let n = secs.len() as i64;
    let mut f = vec![0.0; nblk];
    let mut bench = vec![-1i32; nblk];
    let idx = SectionIndex::new(secs);
    let cell_area = g.size[0] * g.size[1];
    let floor_layer = ctx.floor_layer;
    let ratio = ctx.ratio;
    const CHUNK: usize = 2048;
    f.par_chunks_mut(CHUNK)
        .zip(bench.par_chunks_mut(CHUNK))
        .enumerate()
        .for_each(|(ci, (f_chunk, b_chunk))| {
            let base_node = ci * CHUNK;
            let mut buf_a = Vec::new();
            let mut buf_b = Vec::new();
            for j in 0..f_chunk.len() {
                let node = base_node + j;
                let (ix, iy, iz) = g.ijk_of_node(node);
                let kc = (((f64::from(iz) - f64::from(floor_layer)) + 0.5) * ratio).floor() as i64;
                if (0..n).contains(&kc) {
                    b_chunk[j] = kc as i32;
                }
                let r = cell_rect(g, ix, iy);
                let mut sum = 0.0;
                bench_pieces(iz, [0.0, 1.0], floor_layer, ratio, |k, share| {
                    sum += share * idx.share(k, r, cell_area, &mut buf_a, &mut buf_b);
                });
                f_chunk[j] = sum;
            }
        });
    (f, bench)
}

/// One piece of a block or sub-block on one bench slab of a design.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchShare {
    /// Block (node) or sub-block index.
    pub item: usize,
    /// Bench counted from the design floor: negative below it, `n_benches` and up above the top.
    pub bench: i64,
    /// Share of the item's height on this bench.
    pub height: f64,
    /// Share of the item's plan footprint inside the bench section (0 off the designed benches).
    pub design: f64,
    /// As `design`, for the sections of the same design without its ramps.
    pub no_ramp: f64,
}

/// Splits every block of `grid` (or every sub-block of `subs`) across the bench slabs of
/// `design` it crosses. A bench is the vertical prism of its mid-height section, so the
/// design fraction of an item is the sum of `height * design` over its pieces, and the
/// pieces of each item cover its whole height (`height` sums to 1). When blocks align
/// with benches every item has one piece of height 1.
pub fn bench_shares(
    design: &PitDesign,
    grid: &BlockGrid,
    subs: Option<&SubBlocks>,
) -> Result<Vec<BenchShare>, MineplanningError> {
    if grid.rotation.iter().any(|&r| r != 0.0) {
        return Err(invalid("bench shares need an unrotated block model"));
    }
    if design.sections_no_ramp.len() != design.sections.len() {
        return Err(invalid(
            "this design carries no no-ramp sections; rebuild it with replay_pit_design",
        ));
    }
    let (dz, h) = (grid.size[2], design.bench_height);
    let z_floor = grid.origin[2] + f64::from(design.floor_layer) * dz;
    if (z_floor - design.floor_elevation).abs() > 1e-9 * dz.max(design.floor_elevation.abs()) {
        return Err(invalid(format!(
            "the floor layer {} of the design sits at {z_floor} m on this grid, not at the design floor {} m; use the grid the pit was designed on",
            design.floor_layer, design.floor_elevation
        )));
    }
    let ratio = if (dz - h).abs() <= 1e-9 * dz.max(1.0) {
        1.0
    } else {
        dz / h
    };
    let idx = SectionIndex::new(&design.sections);
    let idx0 = SectionIndex::new(&design.sections_no_ramp);
    let floor_layer = design.floor_layer;
    const CHUNK: usize = 2048;
    let out = match subs {
        None if ratio == 1.0 => {
            let nblk = grid.n_blocks();
            let cell_area = grid.size[0] * grid.size[1];
            let mut out = vec![
                BenchShare {
                    item: 0,
                    bench: 0,
                    height: 1.0,
                    design: 0.0,
                    no_ramp: 0.0,
                };
                nblk
            ];
            out.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = ci * CHUNK;
                    let mut buf_a = Vec::new();
                    let mut buf_b = Vec::new();
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        let node = base + j;
                        let (ix, iy, iz) = grid.ijk_of_node(node);
                        let k = i64::from(iz) - i64::from(floor_layer);
                        let r = cell_rect(grid, ix, iy);
                        *slot = BenchShare {
                            item: node,
                            bench: k,
                            height: 1.0,
                            design: idx.share(k, r, cell_area, &mut buf_a, &mut buf_b),
                            no_ramp: idx0.share(k, r, cell_area, &mut buf_a, &mut buf_b),
                        };
                    }
                });
            out
        }
        None => {
            let nblk = grid.n_blocks();
            let cell_area = grid.size[0] * grid.size[1];
            let n_chunks = nblk.div_ceil(CHUNK);
            let chunks: Vec<Vec<BenchShare>> = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let lo = ci * CHUNK;
                    let hi = (lo + CHUNK).min(nblk);
                    let mut local = Vec::with_capacity(hi - lo);
                    let mut buf_a = Vec::new();
                    let mut buf_b = Vec::new();
                    for node in lo..hi {
                        let (ix, iy, iz) = grid.ijk_of_node(node);
                        let r = cell_rect(grid, ix, iy);
                        bench_pieces(iz, [0.0, 1.0], floor_layer, ratio, |k, height| {
                            local.push(BenchShare {
                                item: node,
                                bench: k,
                                height,
                                design: idx.share(k, r, cell_area, &mut buf_a, &mut buf_b),
                                no_ramp: idx0.share(k, r, cell_area, &mut buf_a, &mut buf_b),
                            });
                        });
                    }
                    local
                })
                .collect();
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for c in chunks {
                out.extend(c);
            }
            out
        }
        Some(subs) => {
            let parents = subs.parent();
            let (lo, hi) = (subs.lo(), subs.hi());
            let n_subs = parents.len();
            let n_chunks = n_subs.div_ceil(CHUNK);
            let chunks: Vec<Vec<BenchShare>> = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * CHUNK;
                    let end = (start + CHUNK).min(n_subs);
                    let mut local = Vec::with_capacity(end - start);
                    let mut buf_a = Vec::new();
                    let mut buf_b = Vec::new();
                    for i in start..end {
                        let (ix, iy, iz) = grid.ijk(parents[i]);
                        let x0 = grid.origin[0] + (f64::from(ix) + lo[i][0]) * grid.size[0];
                        let y0 = grid.origin[1] + (f64::from(iy) + lo[i][1]) * grid.size[1];
                        let x1 = grid.origin[0] + (f64::from(ix) + hi[i][0]) * grid.size[0];
                        let y1 = grid.origin[1] + (f64::from(iy) + hi[i][1]) * grid.size[1];
                        let r = [x0, y0, x1, y1];
                        let area = (x1 - x0) * (y1 - y0);
                        bench_pieces(iz, [lo[i][2], hi[i][2]], floor_layer, ratio, |k, height| {
                            local.push(BenchShare {
                                item: i,
                                bench: k,
                                height,
                                design: idx.share(k, r, area, &mut buf_a, &mut buf_b),
                                no_ramp: idx0.share(k, r, area, &mut buf_a, &mut buf_b),
                            });
                        });
                    }
                    local
                })
                .collect();
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for c in chunks {
                out.extend(c);
            }
            out
        }
    };
    Ok(out)
}

impl PitDesign {
    /// Volume the ramps add on each bench: the bench height times the plan area of the
    /// bench section less that of the same design without ramps. This is the bench-slice
    /// difference of the bench-prism design, independent of the block model.
    pub fn ramp_slice_volumes(&self) -> Result<Vec<f64>, MineplanningError> {
        if self.sections_no_ramp.len() != self.sections.len() {
            return Err(invalid(
                "this design carries no no-ramp sections; rebuild it with replay_pit_design",
            ));
        }
        Ok(self
            .sections
            .iter()
            .zip(&self.sections_no_ramp)
            .map(|(a, b)| self.bench_height * (region_area(a) - region_area(b)))
            .collect())
    }
}

/// Toe and crest regions cut to the ground standing above their elevation.
fn clipped_strings(ctx: &Ctx, built: &Built) -> Vec<BenchString> {
    let mut out = Vec::new();
    if ctx.topo.is_none() {
        return out;
    }
    for (k, lv) in built.levels.iter().enumerate() {
        for (kind, region, kz) in [
            (StringKind::Toe, &lv.toe, k),
            (StringKind::Crest, &lv.crest, k + 1),
        ] {
            let cut = clip_to_ground(region, &ctx.ground[kz]);
            for (r, ring) in cut.into_iter().enumerate() {
                out.push(BenchString {
                    bench: k as u32,
                    elevation: ctx.z(kz as u32),
                    kind,
                    ring: r as u32,
                    coords: ring,
                    domain: Vec::new(),
                    azimuth_deg: Vec::new(),
                    offset_m: Vec::new(),
                    pinned: Vec::new(),
                });
            }
        }
    }
    out
}

fn strings(ctx: &Ctx, built: &Built) -> Vec<BenchString> {
    let mut out = Vec::new();
    for (k, lv) in built.levels.iter().enumerate() {
        for (kind, region, segs, pinned, z, dists) in [
            (
                StringKind::Toe,
                &lv.toe,
                &lv.toe_segs,
                &lv.toe_pinned,
                ctx.z(k as u32),
                face_dists(ctx.h, &lv.toe_segs, 1.0),
            ),
            (
                StringKind::Crest,
                &lv.crest,
                &lv.crest_segs,
                &lv.crest_pinned,
                ctx.z(k as u32 + 1),
                berm_dists(&lv.crest_segs),
            ),
        ] {
            for (r, ring) in region.iter().enumerate() {
                let pin = if r == 0 {
                    let mut p = pinned.clone();
                    p.resize(ring.len(), false);
                    p
                } else {
                    vec![false; ring.len()]
                };
                out.push(BenchString {
                    bench: k as u32,
                    elevation: z,
                    kind,
                    ring: r as u32,
                    coords: ring.clone(),
                    domain: segs[r].iter().map(|s| s.domain).collect(),
                    azimuth_deg: segs[r].iter().map(|s| s.az).collect(),
                    offset_m: dists[r].clone(),
                    pinned: pin,
                });
            }
        }
    }
    out
}

/// Designs the pit around a target shell. Without `anchors` each ramp's floor
/// anchor is retraced (at most `MAX_RAMP_PASSES` passes) until its in-pit end lands
/// within 0.5 m of its target: the point of the rim guide with the shortest Dubins
/// exit connector, or the exit point itself when the ramp daylights on a topography.
#[allow(clippy::too_many_arguments)]
pub fn design_pit(
    grid: &BlockGrid,
    domain: &[i32],
    shell: &[bool],
    slopes: &SlopeSectorTable,
    params: &PitDesignParams,
    pins: &[VertexPin],
    overrides: &[SegmentOverride],
    anchors: Option<&[f64]>,
) -> Result<PitDesign, MineplanningError> {
    let ctx = context(grid, domain, shell, slopes, params)?;
    for p in pins {
        if p.indices.len() != p.coords.len() {
            return Err(invalid(
                "each pinned vertex index needs one coordinate pair",
            ));
        }
        if p.coords.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("pinned coordinates must be finite"));
        }
    }
    let rules: Vec<&RampRule> = params.ramps.iter().collect();
    let m = rules.len();
    let mut passes = 0;
    let (built, anchors) = match anchors {
        _ if m == 0 => (build(&ctx, pins, overrides, &[])?, Vec::new()),
        Some(a) => {
            if a.len() != m || a.iter().any(|t| !t.is_finite()) {
                return Err(invalid(format!(
                    "need one finite ramp anchor per ramp ({m}); got {}",
                    a.len()
                )));
            }
            let pairs: Vec<(&RampRule, f64)> =
                rules.iter().copied().zip(a.iter().copied()).collect();
            (build(&ctx, pins, overrides, &pairs)?, a.to_vec())
        }
        None => {
            let c = ctx.centre;
            let mut thetas: Vec<f64> = rules
                .iter()
                .map(|r| angle_about(c, [r.exit_point[0], r.exit_point[1]]))
                .collect();
            let mut prev: Vec<Option<(f64, f64)>> = vec![None; m];
            let mut best: Option<(f64, Built, Vec<f64>)> = None;
            let mut stale = 0;
            for _ in 0..MAX_RAMP_PASSES {
                passes += 1;
                let pairs: Vec<(&RampRule, f64)> =
                    rules.iter().copied().zip(thetas.iter().copied()).collect();
                let b = build(&ctx, pins, overrides, &pairs)?;
                let z_top = ctx.z(b.levels.len() as u32);
                let mut worst = 0.0f64;
                let mut score = 0.0f64;
                let mut moving = false;
                let mut steps = vec![0.0; m];
                for i in 0..m {
                    let e = &b.ramp_ends[i];
                    let exit = [rules[i].exit_point[0], rules[i].exit_point[1]];
                    let (target, best_len) = match (ctx.topo, &e.guide) {
                        (None, Some(g)) => exit_target(g, e.dir, rules[i], z_top),
                        _ => (exit, 0.0),
                    };
                    let miss = dist(e.end, target);
                    worst = worst.max(miss);
                    // Ends move in jumps, and just past the target the connector turns
                    // into a loop, so passes are ranked by how much longer the actual
                    // connector is than the best one (by the miss on a topography).
                    score = score.max(match e.exit_length {
                        Some(len) => (len - best_len).max(0.0),
                        None => miss,
                    });
                    let err = wrap(angle_about(c, target) - angle_about(c, e.end));
                    let step = match prev[i] {
                        Some((pt, pe)) if (thetas[i] - pt).abs() > 1e-12 => {
                            let slope = (err - pe) / (thetas[i] - pt);
                            if slope < -0.2 { -err / slope } else { err }
                        }
                        _ => err,
                    };
                    prev[i] = Some((thetas[i], err));
                    // The end point moves in small jumps with the anchor (stations are
                    // discrete), so a ramp stops once its next step would move it by under 5 cm.
                    if miss > 0.5 && step.abs() * dist(e.end, c) >= 0.05 {
                        steps[i] = step;
                        moving = true;
                    }
                }
                if best.as_ref().is_none_or(|(w, _, _)| score < *w) {
                    best = Some((score, b, thetas.clone()));
                    stale = 0;
                } else {
                    stale += 1;
                }
                // Ramp ends move in jumps where a guide turns a corner, so stop after
                // three passes without a closer end; the exit connector bridges the rest.
                if !moving || stale >= 3 {
                    break;
                }
                for i in 0..m {
                    thetas[i] += steps[i];
                }
            }
            let (_, b, t) = best.expect("at least one retrace pass");
            (b, t)
        }
    };
    let validation = validate(&ctx, &built, params);
    let secs = sections(&ctx, &built)?;
    let (fractions_design, bench_of_block) = fractions(&ctx, &secs);
    let (sections_no_ramp, fractions_no_ramp) = if params.ramps.is_empty() {
        (secs.clone(), fractions_design.clone())
    } else {
        let base = sections(&ctx, &build(&ctx, &[], &[], &[])?)?;
        let f = fractions(&ctx, &base).0;
        (base, f)
    };
    let recipe = DesignRecipe {
        version: 1,
        n_blocks: grid.n_blocks() as u64,
        shell: shell
            .iter()
            .enumerate()
            .filter(|(_, s)| **s)
            .map(|(i, _)| i as u64)
            .collect(),
        params: params.clone(),
        pins: pins.to_vec(),
        overrides: overrides.to_vec(),
        ramp_anchor_rad: anchors.first().copied(),
        ramp_anchors_rad: anchors,
        steps: built.steps.clone(),
    };
    Ok(PitDesign {
        floor_layer: ctx.floor_layer,
        bench_height: ctx.h,
        floor_elevation: ctx.z(0),
        n_benches: built.levels.len() as u32,
        strings: strings(&ctx, &built),
        clipped_strings: clipped_strings(&ctx, &built),
        ramp: built.ramp.clone(),
        sections: secs,
        sections_no_ramp,
        fractions: fractions_design,
        fractions_no_ramp,
        bench_of_block,
        validation,
        recipe,
        ramp_passes: passes,
    })
}

/// Rebuilds a design from its recipe with the recorded ramp anchor.
pub fn replay_pit_design(
    recipe: &DesignRecipe,
    grid: &BlockGrid,
    domain: &[i32],
    slopes: &SlopeSectorTable,
) -> Result<PitDesign, MineplanningError> {
    let n = grid.n_blocks();
    if recipe.n_blocks != n as u64 {
        return Err(invalid(format!(
            "the recipe was recorded on {} blocks; this model has {n}",
            recipe.n_blocks
        )));
    }
    let mut shell = vec![false; n];
    for &i in &recipe.shell {
        let i = i as usize;
        if i >= n {
            return Err(invalid(format!(
                "recipe shell block {i} is outside the model"
            )));
        }
        shell[i] = true;
    }
    let anchors: Vec<f64> = if recipe.ramp_anchors_rad.is_empty() {
        recipe.ramp_anchor_rad.into_iter().collect()
    } else {
        recipe.ramp_anchors_rad.clone()
    };
    if anchors.len() != recipe.params.ramps.len() {
        return Err(invalid(format!(
            "the recipe has {} ramps but {} recorded ramp anchors",
            recipe.params.ramps.len(),
            anchors.len()
        )));
    }
    design_pit(
        grid,
        domain,
        &shell,
        slopes,
        &recipe.params,
        &recipe.pins,
        &recipe.overrides,
        Some(&anchors),
    )
}

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

/// Triangulation of a simple counter-clockwise ring (indices into it), delegating
/// to the constrained Delaunay triangulator with a fan fallback on degenerate rings.
pub fn triangulate_ring(ring: &[P2]) -> Vec<[u32; 3]> {
    let ids: Vec<u32> = (0..ring.len() as u32).collect();
    cdt::triangulate(&[(ids, ring.to_vec())]).unwrap_or_else(|_| {
        (1..ring.len().saturating_sub(1))
            .map(|i| [0, i as u32, (i + 1) as u32])
            .collect()
    })
}

/// Triangles joining ring `a` (vertex ids `ia`) to ring `b` (ids `ib`), both
/// counter-clockwise, advancing along the shorter diagonal.
pub fn zip_rings(a: &[[f64; 3]], ia: &[u32], b: &[[f64; 3]], ib: &[u32]) -> Vec<[u32; 3]> {
    let (n, m) = (a.len(), b.len());
    let j0 = (0..m)
        .min_by(|&x, &y| dist3(a[0], b[x]).total_cmp(&dist3(a[0], b[y])))
        .unwrap_or(0);
    let mut tris = Vec::with_capacity(n + m);
    zip_chains(
        n,
        m,
        |k| ia[k % n],
        |k| ib[(j0 + k) % m],
        |i, j| dist3(a[i % n], b[(j0 + j) % m]),
        &mut tris,
    );
    tris
}

pub use crate::surface::pit_surface;

/// The pit void cut by the design's topography: the closed solid below the
/// ground, and the daylight loops where the walls meet the ground.
pub fn pit_void(design: &PitDesign) -> Result<Void, MineplanningError> {
    let Some(topo) = design.recipe.params.topography.as_ref() else {
        return Err(invalid("the design has no topography to clip against"));
    };
    let (coords, tris) = pit_surface(design)?;
    void_below(topo, &coords, &tris)
}

/// Plan area of the bench sections (used by tests and reports).
pub fn section_area(region: &Region) -> f64 {
    region_area(region)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_core::{AzimuthInterp, SlopeSectorRow};

    /// x of the ring crossings with the line `y = at` (or y of those with `x = at`).
    fn crossings(ring: &[[f64; 2]], horizontal: bool, at: f64) -> Vec<f64> {
        let (u, v) = if horizontal { (0, 1) } else { (1, 0) };
        let n = ring.len();
        (0..n)
            .filter_map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                if (a[v] - at) * (b[v] - at) > 0.0 || a[v] == b[v] {
                    return None;
                }
                Some(a[u] + (b[u] - a[u]) * (at - a[v]) / (b[v] - a[v]))
            })
            .collect()
    }

    #[test]
    fn bench_pieces_split_a_cell_height_across_bench_slabs() {
        let pieces = |iz, t, ratio| {
            let mut v = Vec::new();
            bench_pieces(iz, t, 2, ratio, |k, s| v.push((k, s)));
            v
        };
        // Aligned: one piece of share exactly 1, below the floor too.
        assert_eq!(pieces(5, [0.0, 1.0], 1.0), vec![(3, 1.0)]);
        assert_eq!(pieces(0, [0.0, 1.0], 1.0), vec![(-2, 1.0)]);
        // 4 m blocks on 10 m benches: layer 4 spans 8..12 m above the floor, half on each bench.
        let p = pieces(4, [0.0, 1.0], 0.4);
        assert_eq!(p.iter().map(|q| q.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!(p.iter().all(|q| (q.1 - 0.5).abs() < 1e-15));
        // 25 m blocks on 10 m benches: shares 10, 10 and 5 of 25 m.
        let p = pieces(2, [0.0, 1.0], 2.5);
        assert_eq!(p.iter().map(|q| q.0).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert!((p.iter().map(|q| q.1).sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((p[2].1 - 0.2).abs() < 1e-15);
    }

    #[test]
    fn box_pit_walls_sit_at_the_closed_form_bench_offsets() {
        let (nx, ny, nz) = (40u32, 40u32, 4u32);
        let grid = BlockGrid::regular(
            [0.0; 3],
            [10.0; 3],
            [nx, ny, nz],
            [0.0; 3],
            None,
            Some("m".into()),
        )
        .unwrap();
        let (x0, x1, y0, y1) = (150.0, 250.0, 150.0, 230.0);
        let n = grid.n_blocks();
        let shell: Vec<bool> = (0..n)
            .map(|node| {
                let (i, j, _) = grid.ijk_of_node(node);
                let (cx, cy) = ((i as f64 + 0.5) * 10.0, (j as f64 + 0.5) * 10.0);
                cx > x0 && cx < x1 && cy > y0 && cy < y1
            })
            .collect();
        let (face, h, berm) = (70.0f64, 10.0, 6.0);
        let slopes = SlopeSectorTable::new(
            vec![SlopeSectorRow {
                domain: 1,
                azimuth_deg: 0.0,
                face_angle_deg: face,
                bench_height_m: h,
                berm_width_m: berm,
                min_berm_width_m: 4.0,
                inter_ramp_deg: None,
                ramp_allowance_deg: None,
            }],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let params = PitDesignParams {
            min_floor_width_m: 30.0,
            smoothing_radius_m: 0.0,
            arc_step_deg: 5.0,
            ramps: Vec::new(),
            topography: None,
        };
        let pit = design_pit(&grid, &vec![1; n], &shell, &slopes, &params, &[], &[], None).unwrap();
        assert_eq!(pit.n_benches, nz);
        assert!(
            pit.validation
                .findings
                .iter()
                .all(|f| f.severity != Severity::Error),
            "{:?}",
            pit.validation.findings
        );
        let run = h / face.to_radians().tan();
        let (xm, ym) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        for k in 0..nz {
            for kind in [StringKind::Toe, StringKind::Crest] {
                let s = pit
                    .strings
                    .iter()
                    .find(|s| s.bench == k && s.kind == kind)
                    .unwrap();
                assert_eq!(
                    s.elevation,
                    h * f64::from(k + u32::from(kind == StringKind::Crest))
                );
                let out =
                    f64::from(k) * (run + berm) + if kind == StringKind::Crest { run } else { 0.0 };
                let xs = crossings(&s.coords, true, ym);
                let ys = crossings(&s.coords, false, xm);
                let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
                for (got, want) in [
                    (max(&xs), x1 + out),
                    (min(&xs), x0 - out),
                    (max(&ys), y1 + out),
                    (min(&ys), y0 - out),
                ] {
                    assert!(
                        (got - want).abs() < 1e-6,
                        "bench {k} {kind:?}: {got} vs {want}"
                    );
                }
            }
        }

        // Plan quarters of every cell, the two upper ones split in height: the
        // volume-weighted sub-block fractions of a cell add up to its own fraction.
        let mut parts: Vec<([f64; 3], [f64; 3])> = Vec::new();
        for q in 0..4u32 {
            let (a, b) = (f64::from(q & 1) * 0.5, f64::from(q >> 1) * 0.5);
            if q < 2 {
                parts.push(([a, b, 0.0], [a + 0.5, b + 0.5, 1.0]));
            } else {
                parts.push(([a, b, 0.0], [a + 0.5, b + 0.5, 0.3]));
                parts.push(([a, b, 0.3], [a + 0.5, b + 0.5, 1.0]));
            }
        }
        let parent: Vec<u64> = (0..n as u64)
            .flat_map(|p| std::iter::repeat_n(p, parts.len()))
            .collect();
        let lo = (0..n).flat_map(|_| parts.iter().map(|p| p.0)).collect();
        let hi = (0..n).flat_map(|_| parts.iter().map(|p| p.1)).collect();
        let subs = SubBlocks::new(&grid, parent, lo, hi).unwrap();
        let cell = grid.cell_volume();
        let mut sums = vec![0.0; n];
        for s in bench_shares(&pit, &grid, Some(&subs)).unwrap() {
            let p = subs.parent()[s.item] as usize;
            sums[p] += s.height * s.design * subs.volume(&grid, s.item) / cell;
        }
        for (node, (&got, &want)) in sums.iter().zip(&pit.fractions).enumerate() {
            assert!((got - want).abs() < 1e-12, "block {node}: {got} vs {want}");
        }
        assert!(sums.iter().any(|&s| s > 0.0 && s < 1.0));
    }

    #[test]
    fn validate_ramp_handles_zero_run_without_nan_bypass() {
        let grid = BlockGrid::regular(
            [0.0; 3],
            [10.0; 3],
            [10, 10, 2],
            [0.0; 3],
            None,
            Some("m".into()),
        )
        .unwrap();
        let n = grid.n_blocks();
        let domain = vec![1; n];
        let shell = vec![true; n];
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
        let rule = RampRule {
            exit_point: [50.0, 50.0, 20.0],
            exit_azimuth_deg: 0.0,
            width_m: 10.0,
            max_gradient: 0.10,
            clockwise: true,
            single_lane_width_m: None,
            single_lane_benches: 0,
            min_turn_radius_m: 15.0,
            switchback_radius_m: 15.0,
            switchback_graded: false,
            switchback_azimuths_deg: Vec::new(),
        };
        let params = PitDesignParams {
            min_floor_width_m: 20.0,
            smoothing_radius_m: 0.0,
            arc_step_deg: 5.0,
            ramps: vec![rule.clone()],
            topography: None,
        };
        let ctx = context(&grid, &domain, &shell, &slopes, &params).unwrap();
        let square_ring = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
        let make_station = |z: f64| RampStation {
            chainage: 0.0,
            p: [50.0, 50.0, z],
            width: 10.0,
            radius: f64::INFINITY,
            left: [45.0, 50.0],
            right: [55.0, 50.0],
            level: 0,
            centre_gradient: 0.0,
            inside_gradient: 0.0,
            ramp: 0,
            switchback: false,
            exit: false,
        };
        let mk_built = |z1: f64| Built {
            levels: vec![Level {
                toe: vec![square_ring.clone()],
                toe_segs: vec![],
                toe_pinned: vec![],
                crest: vec![square_ring.clone()],
                crest_segs: vec![],
                crest_pinned: vec![],
            }],
            ramp: vec![make_station(0.0), make_station(z1)],
            ramp_sets: vec![vec![make_station(0.0), make_station(z1)]],
            ramp_ends: vec![RampEnd {
                end: [50.0, 50.0],
                dir: 1.0,
                guide: None,
                unreached_switchbacks: Vec::new(),
                reached_ground: false,
                exit_heading: Some(0.0),
                exit_length: None,
            }],
            top_strip: Vec::new(),
            top_crest_raw: vec![square_ring.clone()],
            steps: Vec::new(),
        };

        // Case 1: zero run, non-zero rise -> must flag both inside and centreline gradient errors.
        let mut rep_rise = ValidationReport::default();
        validate_ramp(&ctx, &mk_built(5.0), 0, &rule, &mut rep_rise);
        assert!(
            rep_rise
                .findings
                .iter()
                .any(|f| f.severity == Severity::Error && f.message.contains("inside gradient")),
            "expected inside gradient error, got {:?}",
            rep_rise.findings
        );
        assert!(
            rep_rise
                .findings
                .iter()
                .any(|f| f.severity == Severity::Error && f.message.contains("centreline gradient")),
            "expected centreline gradient error, got {:?}",
            rep_rise.findings
        );

        // Case 2: zero run, zero rise -> gradient is 0.0 (not NaN), no gradient errors.
        let mut rep_flat = ValidationReport::default();
        validate_ramp(&ctx, &mk_built(0.0), 0, &rule, &mut rep_flat);
        assert!(
            !rep_flat
                .findings
                .iter()
                .any(|f| f.message.contains("gradient")),
            "unexpected gradient error for zero-run zero-rise: {:?}",
            rep_flat.findings
        );
    }
}
