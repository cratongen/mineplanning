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
    fn add_domain(&mut self, d: i32) {
        match self.first_domain {
            None => self.first_domain = Some(d),
            Some(prev) if prev != d => self.multi_domain = true,
            _ => {}
        }
    }

    /// Merge the flags of `other` without its tonnes.
    fn merge_flags(&mut self, other: &Self) {
        self.outside |= other.outside;
        self.invalid_domain |= other.invalid_domain;
        self.multi_domain |= other.multi_domain;
        if let Some(d) = other.first_domain {
            self.add_domain(d);
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.tonnes += other.tonnes;
        self.metal += other.metal;
        self.waste_tonnes += other.waste_tonnes;
        self.volume += other.volume;
        self.excluded_volume += other.excluded_volume;
        self.merge_flags(other);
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

/// Prefix sums of tonnes, metal, waste tonnes, volume, and excluded volume over a row of
/// cells.
#[derive(Clone, Debug)]
struct Prefix {
    t: Vec<f64>,
    m: Vec<f64>,
    w: Vec<f64>,
    v: Vec<f64>,
    x: Vec<f64>,
}

impl Prefix {
    fn new(cells: &[CellStats]) -> Self {
        let mut p = Self {
            t: vec![0.0; cells.len() + 1],
            m: vec![0.0; cells.len() + 1],
            w: vec![0.0; cells.len() + 1],
            v: vec![0.0; cells.len() + 1],
            x: vec![0.0; cells.len() + 1],
        };
        for (c, s) in cells.iter().enumerate() {
            p.t[c + 1] = p.t[c] + s.tonnes;
            p.m[c + 1] = p.m[c] + s.metal;
            p.w[c + 1] = p.w[c] + s.waste_tonnes;
            p.v[c + 1] = p.v[c] + s.volume;
            p.x[c + 1] = p.x[c] + s.excluded_volume;
        }
        p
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
        let (dw_fw, dw_hw) = transverse_skin_widths(framework, rules);
        let pad_lo = (dw_fw / dw - 1e-9).ceil().max(0.0) as usize;
        let pad_hi = (dw_hw / dw - 1e-9).ceil().max(0.0) as usize;
        let (_, _, d_roof, d_floor) = rules.skins_m;
        let v_floor = f64::from(i_v) * framework.level_interval_m;
        let v_roof = v_floor + framework.level_interval_m;
        let sample = |v_range: (f64, f64), i_w: i64| {
            let w0 = i_w as f64 * dw;
            integrate_prism(
                framework,
                grid,
                rules,
                density,
                grade,
                domain,
                exclusion,
                i_u,
                i_v,
                v_range,
                (w0, w0 + dw),
            )
        };

        let cells: Vec<CellStats> = (-(pad_lo as i64)..(nw + pad_hi) as i64)
            .map(|i_w| sample((v_floor, v_roof), i_w))
            .collect();
        let roof_floor: Vec<CellStats> = (0..nw as i64)
            .map(|i_w| {
                let mut rf = CellStats::default();
                if d_floor > 0.0 {
                    rf.merge(&sample((v_floor - d_floor, v_floor), i_w));
                }
                if d_roof > 0.0 {
                    rf.merge(&sample((v_roof, v_roof + d_roof), i_w));
                }
                rf
            })
            .collect();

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

    /// Core and all four dilution skins of wall index pair `(i_f, i_h)` in `O(1)` time
    /// (plus a pass over the cells for domain checks when a domain column is given).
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
    fn span(&self, a: usize, b: usize) -> CellStats {
        span_of(&self.cells_pre, &self.cells, a, b)
    }

    /// Tonnes, metal, and flags over `[w_a, w_b]` in metres, pro rata in partial cells.
    fn interval(&self, w_a: f64, w_b: f64) -> CellStats {
        if !(w_b > w_a) {
            return CellStats::default();
        }
        let dw = self.cell_m;
        let n = self.cells.len();
        let lo = self.pad_lo as f64;
        let xa = (w_a / dw + lo).clamp(0.0, n as f64);
        let xb = (w_b / dw + lo).clamp(0.0, n as f64);
        let pre = &self.cells_pre;
        let at = |x: f64| {
            let i = (x.floor() as usize).min(n - 1);
            let frac = x - i as f64;
            let c = &self.cells[i];
            [
                pre.t[i] + frac * c.tonnes,
                pre.m[i] + frac * c.metal,
                pre.w[i] + frac * c.waste_tonnes,
                pre.v[i] + frac * c.volume,
                pre.x[i] + frac * c.excluded_volume,
            ]
        };
        let [ta, ma, wa, va, xa_] = at(xa);
        let [tb, mb, wb, vb, xb_] = at(xb);
        let mut out = CellStats {
            tonnes: tb - ta,
            metal: mb - ma,
            waste_tonnes: wb - wa,
            volume: vb - va,
            excluded_volume: xb_ - xa_,
            ..CellStats::default()
        };
        let first = (xa.floor() as usize).min(n - 1);
        let last = ((xb.ceil() as usize).max(first + 1)).min(n);
        for c in &self.cells[first..last] {
            out.merge_flags(c);
        }
        out
    }
}

fn span_of(pre: &Prefix, cells: &[CellStats], a: usize, b: usize) -> CellStats {
    let mut out = CellStats {
        tonnes: pre.t[b] - pre.t[a],
        metal: pre.m[b] - pre.m[a],
        waste_tonnes: pre.w[b] - pre.w[a],
        volume: pre.v[b] - pre.v[a],
        excluded_volume: pre.x[b] - pre.x[a],
        ..CellStats::default()
    };
    for c in &cells[a..b] {
        out.merge_flags(c);
    }
    out
}

fn integrate_prism(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    density: &[f64],
    grade: &[f64],
    domain: Option<&[i32]>,
    exclusion: Option<&[f64]>,
    i_u: u32,
    i_v: u32,
    v_range: (f64, f64),
    w_range: (f64, f64),
) -> CellStats {
    let du = framework.section_spacing_m;
    let dv = v_range.1 - v_range.0;
    let dw = w_range.1 - w_range.0;
    let mut stats = CellStats::default();
    if !(dv > 0.0 && dw > 0.0) {
        return stats;
    }
    let u_range = (f64::from(i_u) * du, f64::from(i_u + 1) * du);

    if let Some(boxed) = axis_aligned_box(framework, grid, u_range, v_range, w_range) {
        let [xs, ys, zs] = boxed.map(|(axis, (a, b))| axis_overlaps(grid, axis, a, b));
        for (axis, overlaps) in [&xs, &ys, &zs].into_iter().enumerate() {
            let len: f64 = overlaps.iter().map(|&(_, l)| l).sum();
            let (a, b) = boxed[axis].1;
            if len < (b - a) * (1.0 - 1e-12) {
                stats.outside = true;
            }
        }
        for &(iz, dz) in &zs {
            for &(iy, dy) in &ys {
                for &(ix, dx) in &xs {
                    match grid.node_at(ix, iy, iz) {
                        Some(node) => accumulate_block(
                            &mut stats,
                            node as usize,
                            dx * dy * dz,
                            rules,
                            density,
                            grade,
                            domain,
                            exclusion,
                        ),
                        None => stats.outside = true,
                    }
                }
            }
        }
        return stats;
    }

    // Oblique, dipping, or curved frameworks: midpoint rule on sub-cells at most half the
    // smallest block edge, each assigned to the block holding its centre.
    let step = 0.5 * grid.size[0].min(grid.size[1]).min(grid.size[2]);
    let subdivisions = |len: f64| ((len / step).ceil() as usize).max(1);
    let (nu_s, nv_s, nw_s) = (subdivisions(du), subdivisions(dv), subdivisions(dw));
    let jacobian = framework.volume_factor(i_u, i_v);
    let sub_vol = du * dv * dw * jacobian / ((nu_s * nv_s * nw_s) as f64);
    for su in 0..nu_s {
        let u = u_range.0 + (su as f64 + 0.5) * du / nu_s as f64;
        for sv in 0..nv_s {
            let v = v_range.0 + (sv as f64 + 0.5) * dv / nv_s as f64;
            for sw in 0..nw_s {
                let w = w_range.0 + (sw as f64 + 0.5) * dw / nw_s as f64;
                let node = framework
                    .world_point(i_u, i_v, u, v, w)
                    .and_then(|pt| block_at(grid, pt));
                match node {
                    Some(node) => accumulate_block(
                        &mut stats, node, sub_vol, rules, density, grade, domain, exclusion,
                    ),
                    None => stats.outside = true,
                }
            }
        }
    }
    stats
}

/// The world box of a lattice prism when a vertical planar framework runs along the
/// axes of an unrotated grid: `[(axis, range); 3]` for x, y, and z.
fn axis_aligned_box(
    framework: &StopeFramework,
    grid: &BlockGrid,
    u_range: (f64, f64),
    v_range: (f64, f64),
    w_range: (f64, f64),
) -> Option<[(usize, (f64, f64)); 3]> {
    let FrameworkKind::Planar {
        origin,
        strike_deg,
        dip_deg,
    } = &framework.kind
    else {
        return None;
    };
    if grid.rotation[0] != 0.0 || *dip_deg != 90.0 {
        return None;
    }
    let (u_hat, w_hat) = StopeFramework::planar_axes(*strike_deg);
    let along = |hat: [f64; 3], axis: usize, r: (f64, f64)| {
        let a = origin[axis] + hat[axis] * r.0;
        let b = origin[axis] + hat[axis] * r.1;
        (a.min(b), a.max(b))
    };
    let z = (2, (origin[2] + v_range.0, origin[2] + v_range.1));
    if (u_hat[0].abs() - 1.0).abs() < 1e-12 {
        Some([
            (0, along(u_hat, 0, u_range)),
            (1, along(w_hat, 1, w_range)),
            z,
        ])
    } else if (u_hat[1].abs() - 1.0).abs() < 1e-12 {
        Some([
            (0, along(w_hat, 0, w_range)),
            (1, along(u_hat, 1, u_range)),
            z,
        ])
    } else {
        None
    }
}

/// Block indices along `axis` that overlap `[a, b]`, with the overlap lengths. Parts of
/// `[a, b]` outside the grid are left out.
fn axis_overlaps(grid: &BlockGrid, axis: usize, a: f64, b: f64) -> Vec<(i32, f64)> {
    let origin = grid.origin[axis];
    let step = grid.size[axis];
    let count = grid.count[axis] as i32;
    let lo = (((a - origin) / step).floor() as i32).max(0);
    let hi = (((b - origin) / step).ceil() as i32).min(count);
    (lo..hi)
        .filter_map(|i| {
            let c0 = origin + f64::from(i) * step;
            let len = b.min(c0 + step) - a.max(c0);
            (len > 0.0).then_some((i, len))
        })
        .collect()
}

/// The block holding world point `pt`, or None outside the grid or on an omitted block.
fn block_at(grid: &BlockGrid, pt: [f64; 3]) -> Option<usize> {
    let dx = pt[0] - grid.origin[0];
    let dy = pt[1] - grid.origin[1];
    let dz = pt[2] - grid.origin[2];
    // Local +y points at the azimuth (clockwise from north) and local +x at azimuth + 90.
    let (s, c) = grid.rotation[0].to_radians().sin_cos();
    let local = [dx * c - dy * s, dx * s + dy * c, dz];
    let mut idx = [0i32; 3];
    for k in 0..3 {
        let f = (local[k] / grid.size[k]).floor();
        if !(f >= 0.0 && f < f64::from(grid.count[k])) {
            return None;
        }
        idx[k] = f as i32;
    }
    grid.node_at(idx[0], idx[1], idx[2]).map(|n| n as usize)
}

fn accumulate_block(
    stats: &mut CellStats,
    node: usize,
    vol: f64,
    rules: &StopeRules,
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
    if g < rules.cutoff_grade {
        stats.waste_tonnes += t;
    }
    if let Some(doms) = domain {
        let d = doms[node];
        let allowed = rules
            .allowed_domains
            .as_ref()
            .is_none_or(|a| a.contains(&d));
        if d < 0 || !allowed {
            stats.invalid_domain = true;
        }
        stats.add_domain(d);
    }
}
