use mineplanning_core::BlockGrid;

use crate::framework::{FrameworkKind, StopeFramework};
use crate::rules::StopeRules;

/// True mining thickness of the wall pair `(f_k, h_k)` in metres: the span along a
/// model-derived normal, or the horizontal span times `sin(dip)` in a planar framework.
pub fn true_thickness(framework: &StopeFramework, f_k: f64, h_k: f64) -> f64 {
    let span = h_k - f_k;
    match &framework.kind {
        FrameworkKind::ModelDerived { .. } => span,
        FrameworkKind::Planar { dip_deg, .. } => span * dip_deg.to_radians().sin(),
    }
}

/// Footwall and hangingwall skin widths `(dw_fw, dw_hw)` along the `w` axis in metres.
pub fn transverse_skin_widths(framework: &StopeFramework, rules: &StopeRules) -> (f64, f64) {
    let (d_fw, d_hw, _, _) = rules.skins_m;
    match &framework.kind {
        FrameworkKind::ModelDerived { .. } => (d_fw, d_hw),
        FrameworkKind::Planar { dip_deg, .. } => {
            let sin_a = dip_deg.to_radians().sin();
            (d_fw / sin_a, d_hw / sin_a)
        }
    }
}

/// Fast allowed-domain check: uses a single 64-bit mask when all allowed codes lie in `0..64`.
#[derive(Clone, Copy)]
pub(crate) enum DomainFilter<'a> {
    Any,
    Bitmask(u64),
    Slice(&'a [i32]),
}

impl<'a> DomainFilter<'a> {
    pub(crate) fn from_rules(allowed: Option<&'a [i32]>) -> Self {
        let Some(slice) = allowed else {
            return Self::Any;
        };
        let mut mask = 0u64;
        for &d in slice {
            if !(0..64).contains(&d) {
                return Self::Slice(slice);
            }
            mask |= 1u64 << (d as u32);
        }
        Self::Bitmask(mask)
    }

    #[inline]
    pub(crate) fn is_allowed(self, d: i32) -> bool {
        match self {
            Self::Any => true,
            Self::Bitmask(mask) => (d as u64) < 64 && ((mask >> (d as u32)) & 1) != 0,
            Self::Slice(slice) => slice.contains(&d),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CellStats {
    pub tonnes: f64,
    pub metal: f64,
    pub waste_tonnes: f64,
    /// Volume inside the block model, rock or air.
    pub volume: f64,
    /// Volume times the exclusion fraction of each block.
    pub excluded_volume: f64,
    /// Some volume lies outside the block model or on a block a masked model omits.
    pub outside: bool,
    /// A rock block has domain -1 or a domain outside `allowed_domains`.
    pub invalid_domain: bool,
    pub multi_domain: bool,
    pub first_domain: Option<i32>,
}

impl CellStats {
    #[inline]
    fn add_domain(&mut self, d: i32) {
        match self.first_domain {
            None => self.first_domain = Some(d),
            Some(prev) if prev != d => self.multi_domain = true,
            _ => {}
        }
    }

    /// Merge the flags of `other` without its tonnes.
    #[inline]
    fn merge_flags(&mut self, other: &Self) {
        self.outside |= other.outside;
        self.invalid_domain |= other.invalid_domain;
        self.multi_domain |= other.multi_domain;
        if let Some(d) = other.first_domain {
            self.add_domain(d);
        }
    }

    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.tonnes += other.tonnes;
        self.metal += other.metal;
        self.waste_tonnes += other.waste_tonnes;
        self.volume += other.volume;
        self.excluded_volume += other.excluded_volume;
        self.merge_flags(other);
    }

    #[inline]
    fn metrics(&self) -> [f64; 5] {
        [
            self.tonnes,
            self.metal,
            self.waste_tonnes,
            self.volume,
            self.excluded_volume,
        ]
    }

    #[inline]
    fn from_metrics([tonnes, metal, waste_tonnes, volume, excluded_volume]: [f64; 5]) -> Self {
        Self {
            tonnes,
            metal,
            waste_tonnes,
            volume,
            excluded_volume,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PairEval {
    pub designed_tonnes: f64,
    pub skin_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub skin_metal: f64,
    pub diluted_metal: f64,
    pub diluted_waste_tonnes: f64,
    pub diluted_volume: f64,
    pub excluded_volume: f64,
    pub outside: bool,
    pub incompatible_domain: bool,
    pub first_domain: Option<i32>,
}

/// Prefix sums of `[tonnes, metal, waste_tonnes, volume, excluded_volume]` and O(1) flag
/// lookup tables over a row of cells.
#[derive(Clone, Debug)]
struct Prefix {
    metrics: Vec<[f64; 5]>,
    outside: Vec<u32>,
    invalid: Vec<u32>,
    multi: Vec<u32>,
    next_present: Vec<u32>,
    next_diff: Vec<u32>,
}

impl Prefix {
    fn new(cells: &[CellStats]) -> Self {
        let n = cells.len();
        let mut metrics = Vec::with_capacity(n + 1);
        let mut outside = Vec::with_capacity(n + 1);
        let mut invalid = Vec::with_capacity(n + 1);
        let mut multi = Vec::with_capacity(n + 1);
        let mut acc = [0.0; 5];
        let (mut out_acc, mut inv_acc, mut mul_acc) = (0u32, 0u32, 0u32);
        metrics.push(acc);
        outside.push(0);
        invalid.push(0);
        multi.push(0);
        for s in cells {
            for (a, v) in acc.iter_mut().zip(s.metrics()) {
                *a += v;
            }
            out_acc += u32::from(s.outside);
            inv_acc += u32::from(s.invalid_domain);
            mul_acc += u32::from(s.multi_domain);
            metrics.push(acc);
            outside.push(out_acc);
            invalid.push(inv_acc);
            multi.push(mul_acc);
        }
        let mut next_present = vec![n as u32; n + 1];
        let mut next_diff = vec![n as u32; n + 1];
        for i in (0..n).rev() {
            let p = next_present[i + 1] as usize;
            if let Some(d) = cells[i].first_domain {
                next_present[i] = i as u32;
                if p < n {
                    next_diff[i] = if cells[p].first_domain == Some(d) {
                        next_diff[p]
                    } else {
                        p as u32
                    };
                }
            } else {
                next_present[i] = p as u32;
            }
        }
        Self {
            metrics,
            outside,
            invalid,
            multi,
            next_present,
            next_diff,
        }
    }

    #[inline]
    fn fill_flags(&self, cells: &[CellStats], a: usize, b: usize, out: &mut CellStats) {
        if a >= b {
            return;
        }
        out.outside = self.outside[b] > self.outside[a];
        out.invalid_domain = self.invalid[b] > self.invalid[a];
        let p = self.next_present[a] as usize;
        if p < b {
            out.first_domain = cells[p].first_domain;
            out.multi_domain =
                (self.multi[b] > self.multi[a]) || ((self.next_diff[p] as usize) < b);
        } else {
            out.first_domain = None;
            out.multi_domain = self.multi[b] > self.multi[a];
        }
    }
}

/// Cell tonnes and metal of one `(i_u, i_v)` section, for `O(1)` wall-pair evaluation.
///
/// `cells` covers the lattice row `0..w_count` plus `pad_lo` cells below `w = 0` and
/// `pad_hi` above `w_count * cell_m`, sampled from the block model, so footwall and
/// hangingwall skins past the lattice edge read real grades.
#[derive(Clone, Debug)]
pub struct SectionEvaluator {
    pub cell_m: f64,
    pub w_count: u32,
    pub dw_fw: f64,
    pub dw_hw: f64,
    pad_lo: usize,
    cells: Vec<CellStats>,
    roof_floor: Vec<CellStats>,
    cells_pre: Prefix,
    rf_pre: Prefix,
    check_domain: bool,
    single_domain: bool,
}

/// Precomputed per-section geometry transform, hoisting trig and axis checks out of the
/// per-cell and per-sub-cell loops.
enum SectionTransform {
    AxisAligned {
        /// `0` when strike `u` runs along grid `x` and `w` along `y`; `1` when swapped.
        u_axis: usize,
        origin: [f64; 3],
        u_hat_u: f64,
        w_hat_w: f64,
    },
    Affine {
        f0: [f64; 3],
        fu: [f64; 3],
        fv: [f64; 3],
        fw: [f64; 3],
        jacobian: f64,
        step: f64,
        count: [f64; 3],
    },
    VerticalNormal,
}

impl SectionTransform {
    fn new(framework: &StopeFramework, grid: &BlockGrid, i_u: u32, i_v: u32) -> Self {
        if let FrameworkKind::Planar {
            origin,
            strike_deg,
            dip_deg,
        } = &framework.kind
            && grid.rotation[0] == 0.0
            && *dip_deg == 90.0
        {
            let (u_hat, w_hat) = StopeFramework::planar_axes(*strike_deg);
            if (u_hat[0].abs() - 1.0).abs() < 1e-12 {
                return Self::AxisAligned {
                    u_axis: 0,
                    origin: *origin,
                    u_hat_u: u_hat[0],
                    w_hat_w: w_hat[1],
                };
            }
            if (u_hat[1].abs() - 1.0).abs() < 1e-12 {
                return Self::AxisAligned {
                    u_axis: 1,
                    origin: *origin,
                    u_hat_u: u_hat[1],
                    w_hat_w: w_hat[0],
                };
            }
        }

        let (p0, pu, pv, pw, jacobian) = match &framework.kind {
            FrameworkKind::Planar {
                origin,
                strike_deg,
                dip_deg,
            } => {
                let (u_hat, w_hat) = StopeFramework::planar_axes(*strike_deg);
                let (sin_d, cos_d) = dip_deg.to_radians().sin_cos();
                let cot_d = cos_d / sin_d;
                (
                    *origin,
                    u_hat,
                    [-cot_d * w_hat[0], -cot_d * w_hat[1], 1.0],
                    w_hat,
                    1.0,
                )
            }
            FrameworkKind::ModelDerived {
                mid_surface_coords,
                mid_surface_normals,
                ..
            } => {
                let Some([t, d, n]) = framework.section_axes(mid_surface_normals, i_u, i_v) else {
                    return Self::VerticalNormal;
                };
                let c = framework.section_coord(mid_surface_coords, i_u, i_v);
                let u_mid = (f64::from(i_u) + 0.5) * framework.section_spacing_m;
                let v_mid = (f64::from(i_v) + 0.5) * framework.level_interval_m;
                let w_mid = 0.5 * f64::from(framework.w_count) * framework.cell_m;
                let inv_dz = 1.0 / d[2];
                let pv = [d[0] * inv_dz, d[1] * inv_dz, d[2] * inv_dz];
                let p0 = [
                    c[0] - u_mid * t[0] - v_mid * pv[0] - w_mid * n[0],
                    c[1] - u_mid * t[1] - v_mid * pv[1] - w_mid * n[1],
                    c[2] - u_mid * t[2] - v_mid * pv[2] - w_mid * n[2],
                ];
                (p0, t, pv, n, inv_dz)
            }
        };

        let (sin_g, cos_g) = grid.rotation[0].to_radians().sin_cos();
        let inv_sz = [1.0 / grid.size[0], 1.0 / grid.size[1], 1.0 / grid.size[2]];
        let rot_scale = |v: [f64; 3]| {
            [
                (v[0] * cos_g - v[1] * sin_g) * inv_sz[0],
                (v[0] * sin_g + v[1] * cos_g) * inv_sz[1],
                v[2] * inv_sz[2],
            ]
        };
        let d0 = [
            p0[0] - grid.origin[0],
            p0[1] - grid.origin[1],
            p0[2] - grid.origin[2],
        ];
        let step = 0.5 * grid.size[0].min(grid.size[1]).min(grid.size[2]);
        Self::Affine {
            f0: rot_scale(d0),
            fu: rot_scale(pu),
            fv: rot_scale(pv),
            fw: rot_scale(pw),
            jacobian,
            step,
            count: [
                f64::from(grid.count[0]),
                f64::from(grid.count[1]),
                f64::from(grid.count[2]),
            ],
        }
    }
}

/// Precomputed `u` and `v` overlaps for one `(i_u, v_range)` slab on an axis-aligned grid.
struct AxisAlignedSlab {
    u_axis: usize,
    origin_w: f64,
    w_hat_w: f64,
    u_overlaps: Vec<(i32, f64)>,
    v_overlaps: Vec<(i32, f64)>,
    uv_outside: bool,
}

impl AxisAlignedSlab {
    fn new(
        grid: &BlockGrid,
        u_axis: usize,
        origin: [f64; 3],
        u_hat_u: f64,
        w_hat_w: f64,
        u_range: (f64, f64),
        v_range: (f64, f64),
    ) -> Self {
        let ua0 = origin[u_axis] + u_hat_u * u_range.0;
        let ua1 = origin[u_axis] + u_hat_u * u_range.1;
        let (u_lo, u_hi) = (ua0.min(ua1), ua0.max(ua1));
        let (v_lo, v_hi) = (origin[2] + v_range.0, origin[2] + v_range.1);
        let mut u_overlaps = Vec::new();
        let mut v_overlaps = Vec::new();
        let u_out = axis_overlaps_into(grid, u_axis, u_lo, u_hi, &mut u_overlaps);
        let v_out = axis_overlaps_into(grid, 2, v_lo, v_hi, &mut v_overlaps);
        Self {
            u_axis,
            origin_w: origin[1 - u_axis],
            w_hat_w,
            u_overlaps,
            v_overlaps,
            uv_outside: u_out || v_out,
        }
    }

    #[inline]
    fn visit_cell(
        &self,
        grid: &BlockGrid,
        w_range: (f64, f64),
        w_buf: &mut Vec<(i32, f64)>,
        mut on_block: impl FnMut(usize, f64),
    ) -> bool {
        let w_axis = 1 - self.u_axis;
        let wa0 = self.origin_w + self.w_hat_w * w_range.0;
        let wa1 = self.origin_w + self.w_hat_w * w_range.1;
        let (w_lo, w_hi) = (wa0.min(wa1), wa0.max(wa1));
        let w_out = axis_overlaps_into(grid, w_axis, w_lo, w_hi, w_buf);
        let mut outside = self.uv_outside || w_out;
        let (xs, ys): (&[(i32, f64)], &[(i32, f64)]) = if self.u_axis == 0 {
            (&self.u_overlaps, w_buf.as_slice())
        } else {
            (w_buf.as_slice(), &self.u_overlaps)
        };
        for &(iz, dz) in &self.v_overlaps {
            for &(iy, dy) in ys {
                for &(ix, dx) in xs {
                    match grid.node_at(ix, iy, iz) {
                        Some(node) => on_block(node as usize, dx * dy * dz),
                        None => outside = true,
                    }
                }
            }
        }
        outside
    }
}

/// Visits every `(node, vol)` sample of an affine/oblique prism in deterministic `(su, sv, sw)`
/// order without trig, sqrt, or divisions in the inner loop. Returns `true` if any sub-cell
/// fell outside the grid or on an omitted masked block.
#[allow(clippy::too_many_arguments)]
#[inline]
fn visit_affine_prism(
    grid: &BlockGrid,
    f0: [f64; 3],
    fu: [f64; 3],
    fv: [f64; 3],
    fw: [f64; 3],
    jacobian: f64,
    step: f64,
    count: [f64; 3],
    u_range: (f64, f64),
    v_range: (f64, f64),
    w_range: (f64, f64),
    mut on_block: impl FnMut(usize, f64),
) -> bool {
    let du = u_range.1 - u_range.0;
    let dv = v_range.1 - v_range.0;
    let dw = w_range.1 - w_range.0;
    if !(dv > 0.0 && dw > 0.0) {
        return false;
    }
    let nu_s = ((du / step).ceil() as usize).max(1);
    let nv_s = ((dv / step).ceil() as usize).max(1);
    let nw_s = ((dw / step).ceil() as usize).max(1);
    let sub_vol = du * dv * dw * jacobian / ((nu_s * nv_s * nw_s) as f64);
    let step_u = du / nu_s as f64;
    let step_v = dv / nv_s as f64;
    let step_w = dw / nw_s as f64;
    let dfx = step_w * fw[0];
    let dfy = step_w * fw[1];
    let dfz = step_w * fw[2];
    let w_start = w_range.0 + 0.5 * step_w;
    let [cx, cy, cz] = count;
    let bw0 = f0[0] + w_start * fw[0];
    let bw1 = f0[1] + w_start * fw[1];
    let bw2 = f0[2] + w_start * fw[2];
    let mut outside = false;

    for su in 0..nu_s {
        let u = u_range.0 + (su as f64 + 0.5) * step_u;
        let bu0 = bw0 + u * fu[0];
        let bu1 = bw1 + u * fu[1];
        let bu2 = bw2 + u * fu[2];
        for sv in 0..nv_s {
            let v = v_range.0 + (sv as f64 + 0.5) * step_v;
            let mut fx = bu0 + v * fv[0];
            let mut fy = bu1 + v * fv[1];
            let mut fz = bu2 + v * fv[2];
            for _sw in 0..nw_s {
                if fx >= 0.0 && fx < cx && fy >= 0.0 && fy < cy && fz >= 0.0 && fz < cz {
                    match grid.node_at(fx as i32, fy as i32, fz as i32) {
                        Some(node) => on_block(node as usize, sub_vol),
                        None => outside = true,
                    }
                } else {
                    outside = true;
                }
                fx += dfx;
                fy += dfy;
                fz += dfz;
            }
        }
    }
    outside
}

/// Recorded prism-to-block geometric stencil for one section `(i_u, i_v)`.
///
/// Replaying this stencil against per-realisation `(density, grade, domain)` executes the
/// exact same floating-point accumulation sequence as [`SectionEvaluator::build`], yielding
/// bit-for-bit identical [`SectionEvaluator`] instances without repeating geometry work.
pub(crate) struct SectionStencil {
    cell_m: f64,
    w_count: u32,
    dw_fw: f64,
    dw_hw: f64,
    pad_lo: usize,
    cells: CellStencilGroup,
    roof_floor: CellStencilGroup,
}

enum CellStencilGroup {
    /// General per-entry `(node, vol)` samples (axis-aligned prisms or mixed roof/floor).
    Weighted {
        offsets: Vec<u32>,
        outside: Vec<bool>,
        nodes: Vec<u32>,
        vols: Vec<f64>,
    },
    /// Constant `sub_vol` per cell (oblique/dipping/model-derived core cells).
    UniformVol {
        offsets: Vec<u32>,
        outside: Vec<bool>,
        sub_vols: Vec<f64>,
        nodes: Vec<u32>,
    },
}

impl CellStencilGroup {
    fn replay(
        &self,
        cutoff_grade: f64,
        domain_filter: DomainFilter<'_>,
        density: &[f64],
        grade: &[f64],
        domain: Option<&[i32]>,
        exclusion: Option<&[f64]>,
    ) -> Vec<CellStats> {
        match self {
            Self::Weighted {
                offsets,
                outside,
                nodes,
                vols,
            } => {
                let n = outside.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let mut stats = CellStats {
                        outside: outside[i],
                        ..CellStats::default()
                    };
                    let start = offsets[i] as usize;
                    let end = offsets[i + 1] as usize;
                    for j in start..end {
                        accumulate_block(
                            &mut stats,
                            nodes[j] as usize,
                            vols[j],
                            cutoff_grade,
                            domain_filter,
                            density,
                            grade,
                            domain,
                            exclusion,
                        );
                    }
                    out.push(stats);
                }
                out
            }
            Self::UniformVol {
                offsets,
                outside,
                sub_vols,
                nodes,
            } => {
                let n = outside.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let mut stats = CellStats {
                        outside: outside[i],
                        ..CellStats::default()
                    };
                    let vol = sub_vols[i];
                    let start = offsets[i] as usize;
                    let end = offsets[i + 1] as usize;
                    for &node in &nodes[start..end] {
                        accumulate_block(
                            &mut stats,
                            node as usize,
                            vol,
                            cutoff_grade,
                            domain_filter,
                            density,
                            grade,
                            domain,
                            exclusion,
                        );
                    }
                    out.push(stats);
                }
                out
            }
        }
    }
}

impl SectionStencil {
    pub(crate) fn build(
        framework: &StopeFramework,
        grid: &BlockGrid,
        rules: &StopeRules,
        i_u: u32,
        i_v: u32,
    ) -> Self {
        let nw = framework.w_count as usize;
        let dw = framework.cell_m;
        let du = framework.section_spacing_m;
        let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
        let pad_lo = (dw_fw / dw - 1e-9).ceil().max(0.0) as usize;
        let pad_hi = (dw_hw / dw - 1e-9).ceil().max(0.0) as usize;
        let (_, _, d_roof, d_floor) = rules.skins_m;
        let v_floor = f64::from(i_v) * framework.level_interval_m;
        let v_roof = v_floor + framework.level_interval_m;
        let u_range = (f64::from(i_u) * du, f64::from(i_u + 1) * du);
        let xform = SectionTransform::new(framework, grid, i_u, i_v);
        let n_cells = pad_lo + nw + pad_hi;

        let (cells, roof_floor) = match xform {
            SectionTransform::AxisAligned {
                u_axis,
                origin,
                u_hat_u,
                w_hat_w,
            } => {
                let mut w_buf = Vec::new();
                let core_slab = AxisAlignedSlab::new(
                    grid,
                    u_axis,
                    origin,
                    u_hat_u,
                    w_hat_w,
                    u_range,
                    (v_floor, v_roof),
                );
                let mut c_offsets = Vec::with_capacity(n_cells + 1);
                let mut c_outside = Vec::with_capacity(n_cells);
                let mut c_nodes = Vec::new();
                let mut c_vols = Vec::new();
                c_offsets.push(0);
                for i_w in -(pad_lo as i64)..(nw + pad_hi) as i64 {
                    let w0 = i_w as f64 * dw;
                    let out_flag =
                        core_slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                            c_nodes.push(node as u32);
                            c_vols.push(vol);
                        });
                    c_outside.push(out_flag);
                    c_offsets.push(c_nodes.len() as u32);
                }

                let floor_slab = (d_floor > 0.0).then(|| {
                    AxisAlignedSlab::new(
                        grid,
                        u_axis,
                        origin,
                        u_hat_u,
                        w_hat_w,
                        u_range,
                        (v_floor - d_floor, v_floor),
                    )
                });
                let roof_slab = (d_roof > 0.0).then(|| {
                    AxisAlignedSlab::new(
                        grid,
                        u_axis,
                        origin,
                        u_hat_u,
                        w_hat_w,
                        u_range,
                        (v_roof, v_roof + d_roof),
                    )
                });
                let mut rf_offsets = Vec::with_capacity(nw + 1);
                let mut rf_outside = Vec::with_capacity(nw);
                let mut rf_nodes = Vec::new();
                let mut rf_vols = Vec::new();
                rf_offsets.push(0);
                for i_w in 0..nw as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut out_flag = false;
                    if let Some(ref slab) = floor_slab {
                        out_flag |=
                            slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                                rf_nodes.push(node as u32);
                                rf_vols.push(vol);
                            });
                    }
                    if let Some(ref slab) = roof_slab {
                        out_flag |=
                            slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                                rf_nodes.push(node as u32);
                                rf_vols.push(vol);
                            });
                    }
                    rf_outside.push(out_flag);
                    rf_offsets.push(rf_nodes.len() as u32);
                }
                (
                    CellStencilGroup::Weighted {
                        offsets: c_offsets,
                        outside: c_outside,
                        nodes: c_nodes,
                        vols: c_vols,
                    },
                    CellStencilGroup::Weighted {
                        offsets: rf_offsets,
                        outside: rf_outside,
                        nodes: rf_nodes,
                        vols: rf_vols,
                    },
                )
            }
            SectionTransform::Affine {
                f0,
                fu,
                fv,
                fw,
                jacobian,
                step,
                count,
            } => {
                let mut c_offsets = Vec::with_capacity(n_cells + 1);
                let mut c_outside = Vec::with_capacity(n_cells);
                let mut c_sub_vols = Vec::with_capacity(n_cells);
                let mut c_nodes = Vec::new();
                c_offsets.push(0);
                for i_w in -(pad_lo as i64)..(nw + pad_hi) as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut sv = 0.0;
                    let out_flag = visit_affine_prism(
                        grid,
                        f0,
                        fu,
                        fv,
                        fw,
                        jacobian,
                        step,
                        count,
                        u_range,
                        (v_floor, v_roof),
                        (w0, w0 + dw),
                        |node, vol| {
                            sv = vol;
                            c_nodes.push(node as u32);
                        },
                    );
                    c_outside.push(out_flag);
                    c_sub_vols.push(sv);
                    c_offsets.push(c_nodes.len() as u32);
                }

                let mut rf_offsets = Vec::with_capacity(nw + 1);
                let mut rf_outside = Vec::with_capacity(nw);
                let mut rf_nodes = Vec::new();
                let mut rf_vols = Vec::new();
                rf_offsets.push(0);
                for i_w in 0..nw as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut out_flag = false;
                    if d_floor > 0.0 {
                        out_flag |= visit_affine_prism(
                            grid,
                            f0,
                            fu,
                            fv,
                            fw,
                            jacobian,
                            step,
                            count,
                            u_range,
                            (v_floor - d_floor, v_floor),
                            (w0, w0 + dw),
                            |node, vol| {
                                rf_nodes.push(node as u32);
                                rf_vols.push(vol);
                            },
                        );
                    }
                    if d_roof > 0.0 {
                        out_flag |= visit_affine_prism(
                            grid,
                            f0,
                            fu,
                            fv,
                            fw,
                            jacobian,
                            step,
                            count,
                            u_range,
                            (v_roof, v_roof + d_roof),
                            (w0, w0 + dw),
                            |node, vol| {
                                rf_nodes.push(node as u32);
                                rf_vols.push(vol);
                            },
                        );
                    }
                    rf_outside.push(out_flag);
                    rf_offsets.push(rf_nodes.len() as u32);
                }
                (
                    CellStencilGroup::UniformVol {
                        offsets: c_offsets,
                        outside: c_outside,
                        sub_vols: c_sub_vols,
                        nodes: c_nodes,
                    },
                    CellStencilGroup::Weighted {
                        offsets: rf_offsets,
                        outside: rf_outside,
                        nodes: rf_nodes,
                        vols: rf_vols,
                    },
                )
            }
            SectionTransform::VerticalNormal => (
                CellStencilGroup::Weighted {
                    offsets: vec![0; n_cells + 1],
                    outside: vec![true; n_cells],
                    nodes: Vec::new(),
                    vols: Vec::new(),
                },
                CellStencilGroup::Weighted {
                    offsets: vec![0; nw + 1],
                    outside: vec![d_floor > 0.0 || d_roof > 0.0; nw],
                    nodes: Vec::new(),
                    vols: Vec::new(),
                },
            ),
        };

        Self {
            cell_m: dw,
            w_count: framework.w_count,
            dw_fw,
            dw_hw,
            pad_lo,
            cells,
            roof_floor,
        }
    }

    pub(crate) fn evaluate(
        &self,
        rules: &StopeRules,
        density: &[f64],
        grade: &[f64],
        domain: Option<&[i32]>,
        exclusion: Option<&[f64]>,
    ) -> SectionEvaluator {
        let domain_filter = DomainFilter::from_rules(rules.allowed_domains.as_deref());
        let cells = self.cells.replay(
            rules.cutoff_grade,
            domain_filter,
            density,
            grade,
            domain,
            exclusion,
        );
        let roof_floor = self.roof_floor.replay(
            rules.cutoff_grade,
            domain_filter,
            density,
            grade,
            domain,
            exclusion,
        );
        SectionEvaluator {
            cell_m: self.cell_m,
            w_count: self.w_count,
            dw_fw: self.dw_fw,
            dw_hw: self.dw_hw,
            pad_lo: self.pad_lo,
            cells_pre: Prefix::new(&cells),
            rf_pre: Prefix::new(&roof_floor),
            cells,
            roof_floor,
            check_domain: domain.is_some(),
            single_domain: rules.allowed_domains.is_none(),
        }
    }
}

impl SectionEvaluator {
    pub fn build(
        framework: &StopeFramework,
        grid: &BlockGrid,
        rules: &StopeRules,
        density: &[f64],
        grade: &[f64],
        domain: Option<&[i32]>,
        exclusion: Option<&[f64]>,
        i_u: u32,
        i_v: u32,
    ) -> Self {
        let nw = framework.w_count as usize;
        let dw = framework.cell_m;
        let du = framework.section_spacing_m;
        let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
        let pad_lo = (dw_fw / dw - 1e-9).ceil().max(0.0) as usize;
        let pad_hi = (dw_hw / dw - 1e-9).ceil().max(0.0) as usize;
        let (_, _, d_roof, d_floor) = rules.skins_m;
        let v_floor = f64::from(i_v) * framework.level_interval_m;
        let v_roof = v_floor + framework.level_interval_m;
        let u_range = (f64::from(i_u) * du, f64::from(i_u + 1) * du);
        let cutoff_grade = rules.cutoff_grade;
        let domain_filter = DomainFilter::from_rules(rules.allowed_domains.as_deref());
        let xform = SectionTransform::new(framework, grid, i_u, i_v);
        let n_cells = pad_lo + nw + pad_hi;

        let (cells, roof_floor) = match xform {
            SectionTransform::AxisAligned {
                u_axis,
                origin,
                u_hat_u,
                w_hat_w,
            } => {
                let mut w_buf = Vec::new();
                let core_slab = AxisAlignedSlab::new(
                    grid,
                    u_axis,
                    origin,
                    u_hat_u,
                    w_hat_w,
                    u_range,
                    (v_floor, v_roof),
                );
                let mut cells = Vec::with_capacity(n_cells);
                for i_w in -(pad_lo as i64)..(nw + pad_hi) as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut stats = CellStats::default();
                    let out = core_slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                        accumulate_block(
                            &mut stats,
                            node,
                            vol,
                            cutoff_grade,
                            domain_filter,
                            density,
                            grade,
                            domain,
                            exclusion,
                        );
                    });
                    stats.outside |= out;
                    cells.push(stats);
                }

                let floor_slab = (d_floor > 0.0).then(|| {
                    AxisAlignedSlab::new(
                        grid,
                        u_axis,
                        origin,
                        u_hat_u,
                        w_hat_w,
                        u_range,
                        (v_floor - d_floor, v_floor),
                    )
                });
                let roof_slab = (d_roof > 0.0).then(|| {
                    AxisAlignedSlab::new(
                        grid,
                        u_axis,
                        origin,
                        u_hat_u,
                        w_hat_w,
                        u_range,
                        (v_roof, v_roof + d_roof),
                    )
                });
                let mut roof_floor = Vec::with_capacity(nw);
                for i_w in 0..nw as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut rf = CellStats::default();
                    if let Some(ref slab) = floor_slab {
                        let out = slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                            accumulate_block(
                                &mut rf,
                                node,
                                vol,
                                cutoff_grade,
                                domain_filter,
                                density,
                                grade,
                                domain,
                                exclusion,
                            );
                        });
                        rf.outside |= out;
                    }
                    if let Some(ref slab) = roof_slab {
                        let out = slab.visit_cell(grid, (w0, w0 + dw), &mut w_buf, |node, vol| {
                            accumulate_block(
                                &mut rf,
                                node,
                                vol,
                                cutoff_grade,
                                domain_filter,
                                density,
                                grade,
                                domain,
                                exclusion,
                            );
                        });
                        rf.outside |= out;
                    }
                    roof_floor.push(rf);
                }
                (cells, roof_floor)
            }
            SectionTransform::Affine {
                f0,
                fu,
                fv,
                fw,
                jacobian,
                step,
                count,
            } => {
                let mut cells = Vec::with_capacity(n_cells);
                for i_w in -(pad_lo as i64)..(nw + pad_hi) as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut stats = CellStats::default();
                    let out = visit_affine_prism(
                        grid,
                        f0,
                        fu,
                        fv,
                        fw,
                        jacobian,
                        step,
                        count,
                        u_range,
                        (v_floor, v_roof),
                        (w0, w0 + dw),
                        |node, vol| {
                            accumulate_block(
                                &mut stats,
                                node,
                                vol,
                                cutoff_grade,
                                domain_filter,
                                density,
                                grade,
                                domain,
                                exclusion,
                            );
                        },
                    );
                    stats.outside |= out;
                    cells.push(stats);
                }

                let mut roof_floor = Vec::with_capacity(nw);
                for i_w in 0..nw as i64 {
                    let w0 = i_w as f64 * dw;
                    let mut rf = CellStats::default();
                    if d_floor > 0.0 {
                        let out = visit_affine_prism(
                            grid,
                            f0,
                            fu,
                            fv,
                            fw,
                            jacobian,
                            step,
                            count,
                            u_range,
                            (v_floor - d_floor, v_floor),
                            (w0, w0 + dw),
                            |node, vol| {
                                accumulate_block(
                                    &mut rf,
                                    node,
                                    vol,
                                    cutoff_grade,
                                    domain_filter,
                                    density,
                                    grade,
                                    domain,
                                    exclusion,
                                );
                            },
                        );
                        rf.outside |= out;
                    }
                    if d_roof > 0.0 {
                        let out = visit_affine_prism(
                            grid,
                            f0,
                            fu,
                            fv,
                            fw,
                            jacobian,
                            step,
                            count,
                            u_range,
                            (v_roof, v_roof + d_roof),
                            (w0, w0 + dw),
                            |node, vol| {
                                accumulate_block(
                                    &mut rf,
                                    node,
                                    vol,
                                    cutoff_grade,
                                    domain_filter,
                                    density,
                                    grade,
                                    domain,
                                    exclusion,
                                );
                            },
                        );
                        rf.outside |= out;
                    }
                    roof_floor.push(rf);
                }
                (cells, roof_floor)
            }
            SectionTransform::VerticalNormal => {
                let cells = vec![
                    CellStats {
                        outside: true,
                        ..CellStats::default()
                    };
                    n_cells
                ];
                let roof_floor = vec![
                    CellStats {
                        outside: d_floor > 0.0 || d_roof > 0.0,
                        ..CellStats::default()
                    };
                    nw
                ];
                (cells, roof_floor)
            }
        };

        Self {
            cell_m: dw,
            w_count: framework.w_count,
            dw_fw,
            dw_hw,
            pad_lo,
            cells_pre: Prefix::new(&cells),
            rf_pre: Prefix::new(&roof_floor),
            cells,
            roof_floor,
            check_domain: domain.is_some(),
            single_domain: rules.allowed_domains.is_none(),
        }
    }

    /// Core lattice cells `0..w_count` of this section.
    pub fn core_cells(&self) -> &[CellStats] {
        &self.cells[self.pad_lo..self.pad_lo + self.w_count as usize]
    }

    /// Core and all four dilution skins of wall index pair `(i_f, i_h)` in strict `O(1)` time.
    #[inline]
    pub fn evaluate_pair(&self, i_f: u32, i_h: u32) -> PairEval {
        let (f, h) = (i_f as usize, i_h as usize);
        let core = self.span(self.pad_lo + f, self.pad_lo + h);
        let rf = span_of(&self.rf_pre, &self.roof_floor, f, h);
        let f_m = f64::from(i_f) * self.cell_m;
        let h_m = f64::from(i_h) * self.cell_m;
        let fw = self.interval(f_m - self.dw_fw, f_m);
        let hw = self.interval(h_m, h_m + self.dw_hw);

        let mut all = core;
        for part in [&rf, &fw, &hw] {
            all.merge(part);
        }
        let skin_tonnes = rf.tonnes + fw.tonnes + hw.tonnes;
        let skin_metal = rf.metal + fw.metal + hw.metal;
        let incompatible_domain =
            self.check_domain && (all.invalid_domain || (self.single_domain && all.multi_domain));
        PairEval {
            designed_tonnes: core.tonnes,
            skin_tonnes,
            diluted_tonnes: core.tonnes + skin_tonnes,
            designed_metal: core.metal,
            skin_metal,
            diluted_metal: core.metal + skin_metal,
            diluted_waste_tonnes: all.waste_tonnes,
            diluted_volume: all.volume,
            excluded_volume: all.excluded_volume,
            outside: all.outside,
            incompatible_domain,
            first_domain: all.first_domain,
        }
    }

    /// Whole extended cells `a..b`.
    #[inline]
    fn span(&self, a: usize, b: usize) -> CellStats {
        span_of(&self.cells_pre, &self.cells, a, b)
    }

    /// Tonnes, metal, and flags over `[w_a, w_b]` in metres, pro rata in partial cells.
    #[inline]
    fn interval(&self, w_a: f64, w_b: f64) -> CellStats {
        if !(w_b > w_a) {
            return CellStats::default();
        }
        let dw = self.cell_m;
        let n = self.cells.len();
        let lo = self.pad_lo as f64;
        let xa = (w_a / dw + lo).clamp(0.0, n as f64);
        let xb = (w_b / dw + lo).clamp(0.0, n as f64);
        let pre = &self.cells_pre.metrics;
        let at = |x: f64| {
            let i = (x.floor() as usize).min(n - 1);
            let frac = x - i as f64;
            let m = self.cells[i].metrics();
            std::array::from_fn::<f64, 5, _>(|k| pre[i][k] + frac * m[k])
        };
        let a = at(xa);
        let b = at(xb);
        let mut out = CellStats::from_metrics(std::array::from_fn(|k| b[k] - a[k]));
        let first = (xa.floor() as usize).min(n - 1);
        let last = ((xb.ceil() as usize).max(first + 1)).min(n);
        self.cells_pre
            .fill_flags(&self.cells, first, last, &mut out);
        out
    }
}

#[inline]
fn span_of(pre: &Prefix, cells: &[CellStats], a: usize, b: usize) -> CellStats {
    let mut out = CellStats::from_metrics(std::array::from_fn(|k| {
        pre.metrics[b][k] - pre.metrics[a][k]
    }));
    pre.fill_flags(cells, a, b, &mut out);
    out
}

/// Fills `buf` with `(index, overlap_length)` along `axis` for `[a, b]` and returns `true`
/// when part of `[a, b]` lies outside the grid.
#[inline]
fn axis_overlaps_into(
    grid: &BlockGrid,
    axis: usize,
    a: f64,
    b: f64,
    buf: &mut Vec<(i32, f64)>,
) -> bool {
    buf.clear();
    let origin = grid.origin[axis];
    let step = grid.size[axis];
    let count = grid.count[axis] as i32;
    let lo = (((a - origin) / step).floor() as i32).max(0);
    let hi = (((b - origin) / step).ceil() as i32).min(count);
    let mut len_sum = 0.0;
    for i in lo..hi {
        let c0 = origin + f64::from(i) * step;
        let len = b.min(c0 + step) - a.max(c0);
        if len > 0.0 {
            len_sum += len;
            buf.push((i, len));
        }
    }
    len_sum < (b - a) * (1.0 - 1e-12)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_block(
    stats: &mut CellStats,
    node: usize,
    vol: f64,
    cutoff_grade: f64,
    domain_filter: DomainFilter<'_>,
    density: &[f64],
    grade: &[f64],
    domain: Option<&[i32]>,
    exclusion: Option<&[f64]>,
) {
    stats.volume += vol;
    if let Some(x) = exclusion {
        stats.excluded_volume += vol * x[node];
    }
    let rho = density[node];
    if !(rho > 0.0) {
        return;
    }
    let g = grade[node];
    let t = rho * vol;
    stats.tonnes += t;
    stats.metal += t * g;
    if g < cutoff_grade {
        stats.waste_tonnes += t;
    }
    if let Some(doms) = domain {
        let d = doms[node];
        if d < 0 || !domain_filter.is_allowed(d) {
            stats.invalid_domain = true;
        }
        stats.add_domain(d);
    }
}
