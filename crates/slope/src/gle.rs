use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

use crate::strength::{
    DomainStrength, GAMMA_W, PreparedModel, StrengthModel, check_polyline, invalid,
};

/// Why a trial slip surface was dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Reject {
    /// No admissible sign change of the force or moment residual, or no
    /// lambda bracket within the limit.
    NoRoot,
    /// Converged with some slice denominator below the m_alpha threshold.
    MAlpha,
    /// The circle does not cut the ground exactly twice, or the mass is empty.
    Geometry,
    /// The slip surface passes below the section bottom.
    BelowBottom,
    /// The slip surface rises above the ground between entry and exit.
    AboveGround,
    /// The slip surface never reaches the declared tension crack depth.
    TensionCrack,
}

impl Reject {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoRoot => "no_root",
            Self::MAlpha => "m_alpha",
            Self::Geometry => "geometry",
            Self::BelowBottom => "below_bottom",
            Self::AboveGround => "above_ground",
            Self::TensionCrack => "tension_crack",
        }
    }
}

/// Piecewise-linear `y(x)` with flat extension past both ends.
pub fn interp(pts: &[[f64; 2]], x: f64) -> f64 {
    let n = pts.len();
    if x <= pts[0][0] {
        return pts[0][1];
    }
    if x >= pts[n - 1][0] {
        return pts[n - 1][1];
    }
    let k = pts.partition_point(|p| p[0] <= x);
    let (a, b) = (pts[k - 1], pts[k]);
    a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
}

/// Piecewise-linear `y(x)` using an advancing segment cursor (O(1) amortized
/// when `x` advances monotonically).
#[inline]
pub(crate) fn interp_cursor(pts: &[[f64; 2]], x: f64, cur: &mut usize) -> f64 {
    let n = pts.len();
    if x <= pts[0][0] {
        return pts[0][1];
    }
    if x >= pts[n - 1][0] {
        return pts[n - 1][1];
    }
    let mut k = (*cur).clamp(1, n - 1);
    while k < n - 1 && pts[k][0] <= x {
        k += 1;
    }
    while k > 1 && pts[k - 1][0] > x {
        k -= 1;
    }
    *cur = k;
    let (a, b) = (pts[k - 1], pts[k]);
    a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
}

/// A 2D section in the solve frame: the face descends toward `+x`.
#[derive(Clone, Debug)]
pub struct Section {
    pub ground: Vec<[f64; 2]>,
    /// Layer boundaries; a point lies in layer `j` when exactly `j`
    /// boundaries pass above it.
    pub boundaries: Vec<Vec<[f64; 2]>>,
    pub materials: Vec<DomainStrength>,
    pub bottom_y: f64,
    pub height: f64,
    pub sliding_azimuth_deg: f64,
    /// True when the input profile was flipped: `x_solve = x_sum - x_input`.
    pub mirrored: bool,
    pub x_sum: f64,
    pub has_hb: bool,
    /// Block-model domains on the section plane; replaces `boundaries`.
    pub grid: Option<SectionGrid>,
}

/// Piecewise-constant materials on the section plane: cell `c` spans
/// `[x_breaks[c - 1], x_breaks[c])` and band `b` spans `[z_breaks[b - 1], z_breaks[b])`,
/// unbounded at both ends; `material[c * n_bands + b]` indexes `Section::materials`.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionGrid {
    pub x_breaks: Vec<f64>,
    pub z_breaks: Vec<f64>,
    pub material: Vec<usize>,
}

impl SectionGrid {
    fn n_bands(&self) -> usize {
        self.z_breaks.len() + 1
    }

    fn cell(&self, x: f64) -> usize {
        self.x_breaks.partition_point(|&b| b <= x)
    }

    fn band(&self, y: f64) -> usize {
        self.z_breaks.partition_point(|&b| b <= y)
    }

    pub fn material_at(&self, x: f64, y: f64) -> usize {
        self.material[self.cell(x) * self.n_bands() + self.band(y)]
    }
}

fn mirror(line: &[[f64; 2]], x_sum: f64) -> Vec<[f64; 2]> {
    line.iter().rev().map(|p| [x_sum - p[0], p[1]]).collect()
}

impl Section {
    /// `section_azimuth_deg` is the plan azimuth of the input `+x` axis,
    /// used only to resolve apparent bedding dips.
    pub fn new(
        profile: Vec<[f64; 2]>,
        boundaries: Vec<Vec<[f64; 2]>>,
        mut materials: Vec<DomainStrength>,
        bottom_y: Option<f64>,
        section_azimuth_deg: f64,
    ) -> Result<Self, MineplanningError> {
        check_polyline(&profile, "profile_xy")?;
        for (k, b) in boundaries.iter().enumerate() {
            check_polyline(b, &format!("layer boundary {k}"))?;
        }
        if materials.len() != boundaries.len() + 1 {
            return Err(invalid(format!(
                "{} layer boundaries need {} strengths (top layer first), got {}",
                boundaries.len(),
                boundaries.len() + 1,
                materials.len()
            )));
        }
        if !section_azimuth_deg.is_finite() {
            return Err(invalid("section azimuth must be finite"));
        }
        let n = profile.len();
        let mirrored = profile[0][1] < profile[n - 1][1];
        let x_sum = profile[0][0] + profile[n - 1][0];
        let (ground, boundaries) = if mirrored {
            for m in &mut materials {
                if let Some(line) = &m.piezometric {
                    m.piezometric = Some(mirror(line, x_sum));
                }
            }
            (
                mirror(&profile, x_sum),
                boundaries.iter().map(|b| mirror(b, x_sum)).collect(),
            )
        } else {
            (profile, boundaries)
        };
        let ymin = ground.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let ymax = ground
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let height = ymax - ymin;
        if !(height > 0.0) {
            return Err(invalid("profile_xy is flat: the slope has no height"));
        }
        let bottom_y = bottom_y.unwrap_or(ymin - height);
        if !(bottom_y < ymin) {
            return Err(invalid(format!(
                "bottom_y {bottom_y} must lie below the lowest ground point {ymin}"
            )));
        }
        let az = if mirrored {
            section_azimuth_deg + 180.0
        } else {
            section_azimuth_deg
        };
        let has_hb = materials.iter().any(|m| m.is_hoek_brown());
        Ok(Self {
            ground,
            boundaries,
            materials,
            bottom_y,
            height,
            sliding_azimuth_deg: az.rem_euclid(360.0),
            mirrored,
            x_sum,
            has_hb,
            grid: None,
        })
    }

    /// Attaches block-model materials. The grid is in the solve frame, so the
    /// profile must not be mirrored (pit sections never are).
    pub fn with_grid(
        mut self,
        grid: SectionGrid,
        materials: Vec<DomainStrength>,
    ) -> Result<Self, MineplanningError> {
        self.has_hb = materials.iter().any(|m| m.is_hoek_brown());
        self.materials = materials;
        if self.mirrored || !self.boundaries.is_empty() {
            return Err(invalid(
                "a block-model section needs a face descending toward +x and no layer boundaries",
            ));
        }
        let nc = grid.x_breaks.len() + 1;
        if grid.material.len() != nc * grid.n_bands()
            || grid.material.iter().any(|&m| m >= self.materials.len())
            || !grid.x_breaks.iter().all(|v| v.is_finite())
            || !grid.z_breaks.iter().all(|v| v.is_finite())
            || grid.x_breaks.windows(2).any(|w| !(w[1] > w[0]))
            || grid.z_breaks.windows(2).any(|w| !(w[1] > w[0]))
        {
            return Err(invalid("section grid does not match its materials"));
        }
        self.grid = Some(grid);
        Ok(self)
    }

    pub fn ground_y(&self, x: f64) -> f64 {
        interp(&self.ground, x)
    }

    pub fn layer_at(&self, x: f64, y: f64) -> usize {
        if let Some(g) = &self.grid {
            return g.material_at(x, y);
        }
        self.boundaries.iter().filter(|b| interp(b, x) > y).count()
    }

    /// Input-frame `x` of a solve-frame `x` (the flip is its own inverse).
    pub fn input_x(&self, x: f64) -> f64 {
        if self.mirrored { self.x_sum - x } else { x }
    }

    pub fn x_range(&self) -> (f64, f64) {
        (self.ground[0][0], self.ground[self.ground.len() - 1][0])
    }
}

/// Borrowed view of a trial slip surface (avoids heap allocations for
/// temporary polylines during non-circular search).
#[derive(Clone, Copy, Debug)]
pub(crate) enum SlipRef<'a> {
    Circle { xc: f64, yc: f64, r: f64 },
    Polyline(&'a [[f64; 2]]),
}

impl<'a> SlipRef<'a> {
    #[inline]
    pub(crate) fn from_slip(slip: &'a Slip) -> Self {
        match slip {
            Slip::Circle { xc, yc, r } => Self::Circle {
                xc: *xc,
                yc: *yc,
                r: *r,
            },
            Slip::Polyline(p) => Self::Polyline(p),
        }
    }

    #[inline]
    pub(crate) fn base(&self, x: f64) -> f64 {
        match self {
            Self::Circle { xc, yc, r } => yc - (r * r - (x - xc) * (x - xc)).max(0.0).sqrt(),
            Self::Polyline(p) => interp(p, x),
        }
    }

    #[inline]
    fn base_cursor(&self, x: f64, poly_cur: &mut usize) -> f64 {
        match self {
            Self::Circle { xc, yc, r } => yc - (r * r - (x - xc) * (x - xc)).max(0.0).sqrt(),
            Self::Polyline(p) => interp_cursor(p, x, poly_cur),
        }
    }

    pub(crate) fn ends_into(&self, sec: &Section, xs: &mut Vec<f64>) -> Result<(f64, f64), Reject> {
        match self {
            Self::Polyline(p) => Ok((p[0][0], p[p.len() - 1][0])),
            Self::Circle { xc, yc, r } => {
                let g = &sec.ground;
                let tiny = 1e-9 * sec.height;
                xs.clear();
                let r2 = r * r;
                let last = g.len() - 2;
                for j in 0..=last {
                    let (p, q) = (g[j], g[j + 1]);
                    let d = [q[0] - p[0], q[1] - p[1]];
                    let f = [p[0] - xc, p[1] - yc];
                    let a = d[0] * d[0] + d[1] * d[1];
                    let b = 2.0 * (f[0] * d[0] + f[1] * d[1]);
                    let c = f[0] * f[0] + f[1] * f[1] - r2;
                    let disc = b * b - 4.0 * a * c;
                    if disc < 0.0 {
                        continue;
                    }
                    let sq = disc.sqrt();
                    let inv_2a = 0.5 / a;
                    for t in [(-b - sq) * inv_2a, (-b + sq) * inv_2a] {
                        if t >= 0.0 && (t < 1.0 || (j == last && t <= 1.0)) {
                            let y = p[1] + t * d[1];
                            if y < *yc {
                                xs.push(p[0] + t * d[0]);
                            }
                        }
                    }
                }
                xs.sort_by(f64::total_cmp);
                xs.dedup_by(|a, b| (*a - *b).abs() <= tiny);
                if xs.len() != 2 {
                    return Err(Reject::Geometry);
                }
                let (x0, x1) = sec.x_range();
                let depth = |x: f64| sec.ground_y(x) - self.base(x);
                let left = x0.max(xc - r);
                let right = x1.min(xc + r);
                if depth(0.5 * (xs[0] + xs[1])) <= 0.0
                    || (left < xs[0] - tiny && depth(left) > tiny)
                    || (right > xs[1] + tiny && depth(right) > tiny)
                {
                    return Err(Reject::Geometry);
                }
                Ok((xs[0], xs[1]))
            }
        }
    }
}

/// A trial slip surface in the solve frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Slip {
    Circle {
        xc: f64,
        yc: f64,
        r: f64,
    },
    /// Vertices with `x` increasing; the ends lie on the ground.
    Polyline(Vec<[f64; 2]>),
}

impl Slip {
    pub fn base(&self, x: f64) -> f64 {
        SlipRef::from_slip(self).base(x)
    }

    /// Entry and exit `x` of the slip surface.
    pub fn ends(&self, sec: &Section) -> Result<(f64, f64), Reject> {
        let mut xs = Vec::with_capacity(8);
        SlipRef::from_slip(self).ends_into(sec, &mut xs)
    }
}

/// Vertical slices of one sliding mass, in the solve frame.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Slices {
    /// Slice boundaries, `n + 1` values; `x[0]` is the entry or crack.
    pub x: Vec<f64>,
    pub yb: Vec<f64>,
    pub w: Vec<f64>,
    pub xbar: Vec<f64>,
    pub alpha: Vec<f64>,
    pub sin: Vec<f64>,
    pub cos: Vec<f64>,
    pub len: Vec<f64>,
    pub xm: Vec<f64>,
    pub ym: Vec<f64>,
    pub mat: Vec<usize>,
    pub u: Vec<f64>,
    pub c: Vec<f64>,
    pub tphi: Vec<f64>,
    /// Water thrust in the tension crack and the height it acts at.
    pub pw: f64,
    pub yw: f64,
    pub x_entry: f64,
    pub crack_x: Option<f64>,
}

impl Slices {
    pub(crate) fn empty() -> Self {
        Self {
            x: Vec::new(),
            yb: Vec::new(),
            w: Vec::new(),
            xbar: Vec::new(),
            alpha: Vec::new(),
            sin: Vec::new(),
            cos: Vec::new(),
            len: Vec::new(),
            xm: Vec::new(),
            ym: Vec::new(),
            mat: Vec::new(),
            u: Vec::new(),
            c: Vec::new(),
            tphi: Vec::new(),
            pw: 0.0,
            yw: 0.0,
            x_entry: 0.0,
            crack_x: None,
        }
    }
}

/// Reusable workspace for building `Slices` without per-surface heap allocations.
#[derive(Clone, Debug)]
pub(crate) struct SliceScratch {
    pub(crate) slices: Slices,
    pub(crate) ends_xs: Vec<f64>,
    area: Vec<f64>,
    xmom: Vec<f64>,
    bp: Vec<f64>,
    cuts: Vec<f64>,
    vp: Vec<f64>,
    vq: Vec<f64>,
    sorted: Vec<f64>,
    ts: Vec<f64>,
    te: Vec<f64>,
    b_curs: Vec<usize>,
    b_segs: Vec<usize>,
    piezo_segs: Vec<usize>,
    prep: Vec<PreparedModel>,
}

impl Default for SliceScratch {
    fn default() -> Self {
        Self {
            slices: Slices::empty(),
            ends_xs: Vec::new(),
            area: Vec::new(),
            xmom: Vec::new(),
            bp: Vec::new(),
            cuts: Vec::new(),
            vp: Vec::new(),
            vq: Vec::new(),
            sorted: Vec::new(),
            ts: Vec::new(),
            te: Vec::new(),
            b_curs: Vec::new(),
            b_segs: Vec::new(),
            piezo_segs: Vec::new(),
            prep: Vec::new(),
        }
    }
}

#[inline]
fn push_crossing(cuts: &mut Vec<f64>, p: f64, q: f64, dp: f64, dq: f64) {
    if dp * dq < 0.0 {
        cuts.push(p + dp / (dp - dq) * (q - p));
    }
}

#[inline]
fn add_trapezoid(area: &mut f64, xmom: &mut f64, s: f64, e: f64, ts: f64, te: f64) {
    let dx = e - s;
    *area += 0.5 * (ts + te) * dx;
    *xmom += dx * (2.0 * s * ts + s * te + e * ts + 2.0 * e * te) / 6.0;
}

#[inline]
fn add_1mat_span(
    area: &mut f64,
    xmom: &mut f64,
    p: f64,
    q: f64,
    gp: f64,
    gq: f64,
    cp: f64,
    cq: f64,
) {
    let dp = gp - cp;
    let dq = gq - cq;
    if dp >= 0.0 && dq >= 0.0 {
        add_trapezoid(area, xmom, p, q, dp, dq);
    } else if dp * dq < 0.0 {
        let xc = p + dp / (dp - dq) * (q - p);
        if dp > 0.0 {
            add_trapezoid(area, xmom, p, xc, dp, 0.0);
        } else {
            add_trapezoid(area, xmom, xc, q, 0.0, dq);
        }
    }
}

/// Fast 1-material column integration when there are no layer boundaries or
/// section grids. Uses monotone ground cursors and zero scratch vectors.
#[inline]
#[allow(clippy::too_many_arguments)]
fn column_single(
    ground: &[[f64; 2]],
    xl: f64,
    xr: f64,
    bl: f64,
    br: f64,
    g_left: f64,
    g_right: f64,
    g_cur: &mut usize,
) -> (f64, f64) {
    let mut area = 0.0;
    let mut xmom = 0.0;
    let n_g = ground.len();
    let mut k = *g_cur;
    while k < n_g && ground[k][0] <= xl {
        k += 1;
    }
    if k >= n_g || ground[k][0] >= xr {
        *g_cur = k;
        add_1mat_span(&mut area, &mut xmom, xl, xr, g_left, g_right, bl, br);
        return (area, xmom);
    }
    let slope = (br - bl) / (xr - xl);
    let mut p = xl;
    let mut gp = g_left;
    let mut cp = bl;
    while k < n_g && ground[k][0] < xr {
        let q = ground[k][0];
        let gq = ground[k][1];
        let cq = bl + (q - xl) * slope;
        add_1mat_span(&mut area, &mut xmom, p, q, gp, gq, cp, cq);
        p = q;
        gp = gq;
        cp = cq;
        k += 1;
    }
    *g_cur = k;
    add_1mat_span(&mut area, &mut xmom, p, xr, gp, g_right, cp, br);
    (area, xmom)
}

/// Exact area and x-moment of each layer in the column between the base
/// chord `(xl, bl)-(xr, br)` and the ground, reusing scratch buffers and
/// advancing monotone cursors across `sec.ground` and `sec.boundaries`.
#[allow(clippy::too_many_arguments)]
fn column_layers_scratch(
    sec: &Section,
    xl: f64,
    xr: f64,
    bl: f64,
    br: f64,
    g_cur: &mut usize,
    g_seg: &mut usize,
    scratch: &mut SliceScratch,
) {
    let nb = sec.boundaries.len();
    scratch.area.fill(0.0);
    scratch.xmom.fill(0.0);
    scratch.bp.clear();
    scratch.bp.push(xl);
    scratch.bp.push(xr);
    let n_g = sec.ground.len();
    while *g_cur < n_g && sec.ground[*g_cur][0] <= xl {
        *g_cur += 1;
    }
    let mut k = *g_cur;
    while k < n_g && sec.ground[k][0] < xr {
        scratch.bp.push(sec.ground[k][0]);
        k += 1;
    }
    *g_cur = k;
    for (bi, b) in sec.boundaries.iter().enumerate() {
        let mut bc = scratch.b_curs[bi];
        let n_b = b.len();
        while bc < n_b && b[bc][0] <= xl {
            bc += 1;
        }
        while bc < n_b && b[bc][0] < xr {
            scratch.bp.push(b[bc][0]);
            bc += 1;
        }
        scratch.b_curs[bi] = bc;
    }
    if scratch.bp.len() > 2 {
        scratch.bp.sort_by(f64::total_cmp);
        scratch.bp.dedup();
    }
    let inv_b = 1.0 / (xr - xl);
    let db = br - bl;
    let n_bp = scratch.bp.len();
    for wi in 0..n_bp - 1 {
        let p = scratch.bp[wi];
        let q = scratch.bp[wi + 1];
        if !(q > p) {
            continue;
        }
        scratch.cuts.clear();
        scratch.cuts.push(p);
        scratch.cuts.push(q);
        scratch.vp[0] = interp_cursor(&sec.ground, p, g_seg);
        scratch.vq[0] = interp_cursor(&sec.ground, q, g_seg);
        scratch.vp[1] = bl + (p - xl) * inv_b * db;
        scratch.vq[1] = bl + (q - xl) * inv_b * db;
        for (bi, b) in sec.boundaries.iter().enumerate() {
            scratch.vp[bi + 2] = interp_cursor(b, p, &mut scratch.b_segs[bi]);
            scratch.vq[bi + 2] = interp_cursor(b, q, &mut scratch.b_segs[bi]);
        }
        let n_v = nb + 2;
        for i in 0..n_v {
            let vpi = scratch.vp[i];
            let vqi = scratch.vq[i];
            for j in i + 1..n_v {
                push_crossing(
                    &mut scratch.cuts,
                    p,
                    q,
                    vpi - scratch.vp[j],
                    vqi - scratch.vq[j],
                );
            }
        }
        if scratch.cuts.len() > 2 {
            scratch.cuts.sort_by(f64::total_cmp);
        }
        let inv_pq = 1.0 / (q - p);
        let n_cuts = scratch.cuts.len();
        for ci in 0..n_cuts - 1 {
            let s = scratch.cuts[ci];
            let e = scratch.cuts[ci + 1];
            if !(e > s) {
                continue;
            }
            for (x, out) in [(s, &mut scratch.ts), (e, &mut scratch.te)] {
                let t = (x - p) * inv_pq;
                let g = scratch.vp[0] + t * (scratch.vq[0] - scratch.vp[0]);
                let b = scratch.vp[1] + t * (scratch.vq[1] - scratch.vp[1]);
                for kk in 0..nb {
                    scratch.sorted[kk] =
                        scratch.vp[kk + 2] + t * (scratch.vq[kk + 2] - scratch.vp[kk + 2]);
                }
                scratch.sorted[..nb].sort_by(|a, b| b.total_cmp(a));
                for j in 0..=nb {
                    let upper = if j == 0 {
                        f64::INFINITY
                    } else {
                        scratch.sorted[j - 1]
                    };
                    let lower = if j == nb {
                        f64::NEG_INFINITY
                    } else {
                        scratch.sorted[j]
                    };
                    out[j] = (g.min(upper) - b.max(lower)).max(0.0);
                }
            }
            for j in 0..=nb {
                add_trapezoid(
                    &mut scratch.area[j],
                    &mut scratch.xmom[j],
                    s,
                    e,
                    scratch.ts[j],
                    scratch.te[j],
                );
            }
        }
    }
}

/// Exact area and x-moment of each material in the column between the base
/// chord and the ground, on a block-model section grid. Uses monotone cursors
/// and prunes the vertical loop to `g.band(lo)..=g.band(hi)`.
#[allow(clippy::too_many_arguments)]
fn column_grid_scratch(
    sec: &Section,
    g: &SectionGrid,
    xl: f64,
    xr: f64,
    bl: f64,
    br: f64,
    g_cur: &mut usize,
    g_seg: &mut usize,
    xb_cur: &mut usize,
    scratch: &mut SliceScratch,
) {
    let nb = g.n_bands();
    scratch.area.fill(0.0);
    scratch.xmom.fill(0.0);
    scratch.bp.clear();
    scratch.bp.push(xl);
    scratch.bp.push(xr);
    let n_g = sec.ground.len();
    while *g_cur < n_g && sec.ground[*g_cur][0] <= xl {
        *g_cur += 1;
    }
    let mut k = *g_cur;
    while k < n_g && sec.ground[k][0] < xr {
        scratch.bp.push(sec.ground[k][0]);
        k += 1;
    }
    *g_cur = k;
    let n_xb = g.x_breaks.len();
    while *xb_cur < n_xb && g.x_breaks[*xb_cur] <= xl {
        *xb_cur += 1;
    }
    let mut xk = *xb_cur;
    while xk < n_xb && g.x_breaks[xk] < xr {
        scratch.bp.push(g.x_breaks[xk]);
        xk += 1;
    }
    *xb_cur = xk;
    if scratch.bp.len() > 2 {
        scratch.bp.sort_by(f64::total_cmp);
        scratch.bp.dedup();
    }
    let inv_b = 1.0 / (xr - xl);
    let db = br - bl;
    let n_bp = scratch.bp.len();
    for wi in 0..n_bp - 1 {
        let p = scratch.bp[wi];
        let q = scratch.bp[wi + 1];
        if !(q > p) {
            continue;
        }
        let gp = interp_cursor(&sec.ground, p, g_seg);
        let gq = interp_cursor(&sec.ground, q, g_seg);
        let cp = bl + (p - xl) * inv_b * db;
        let cq = bl + (q - xl) * inv_b * db;
        let lo = cp.min(cq);
        let hi = gp.max(gq);
        if hi <= lo {
            continue;
        }
        let band_lo = g.band(lo);
        let band_hi = g.band(hi);
        scratch.cuts.clear();
        scratch.cuts.push(p);
        scratch.cuts.push(q);
        push_crossing(&mut scratch.cuts, p, q, gp - cp, gq - cq);
        for &z in &g.z_breaks[band_lo..band_hi] {
            if z < hi {
                push_crossing(&mut scratch.cuts, p, q, gp - z, gq - z);
                push_crossing(&mut scratch.cuts, p, q, cp - z, cq - z);
            }
        }
        if scratch.cuts.len() > 2 {
            scratch.cuts.sort_by(f64::total_cmp);
        }
        let cell = g.cell(0.5 * (p + q)) * nb;
        let inv_pq = 1.0 / (q - p);
        let dg = gq - gp;
        let dc = cq - cp;
        let n_cuts = scratch.cuts.len();
        let last_band = band_hi.min(nb - 1);
        for ci in 0..n_cuts - 1 {
            let s = scratch.cuts[ci];
            let e = scratch.cuts[ci + 1];
            if !(e > s) {
                continue;
            }
            let ts_frac = (s - p) * inv_pq;
            let te_frac = (e - p) * inv_pq;
            let gs = gp + ts_frac * dg;
            let ge = gp + te_frac * dg;
            let bs = cp + ts_frac * dc;
            let be = cp + te_frac * dc;
            for band in band_lo..=last_band {
                let bot = if band == 0 {
                    f64::NEG_INFINITY
                } else {
                    g.z_breaks[band - 1]
                };
                let top = if band == nb - 1 {
                    f64::INFINITY
                } else {
                    g.z_breaks[band]
                };
                let ts = (gs.min(top) - bs.max(bot)).max(0.0);
                let te = (ge.min(top) - be.max(bot)).max(0.0);
                if ts == 0.0 && te == 0.0 {
                    continue;
                }
                let m = g.material[cell + band];
                add_trapezoid(&mut scratch.area[m], &mut scratch.xmom[m], s, e, ts, te);
            }
        }
    }
}

impl Slices {
    pub fn build(
        sec: &Section,
        slip: &Slip,
        n: usize,
        crack: Option<(f64, f64)>,
    ) -> Result<Self, Reject> {
        let mut scratch = SliceScratch::default();
        let slip_ref = SlipRef::from_slip(slip);
        let ends = slip_ref.ends_into(sec, &mut scratch.ends_xs)?;
        Self::build_with_ends_into(sec, slip_ref, ends, n, crack, true, &mut scratch)?;
        Ok(scratch.slices)
    }

    pub(crate) fn build_with_ends_into(
        sec: &Section,
        slip: SlipRef<'_>,
        ends: (f64, f64),
        n: usize,
        crack: Option<(f64, f64)>,
        need_alpha: bool,
        scratch: &mut SliceScratch,
    ) -> Result<(), Reject> {
        let h = sec.height;
        let (xe, xx) = ends;
        if !(xx - xe > 1e-6 * h) {
            return Err(Reject::Geometry);
        }
        let (x0, pw, yw, crack_x) = match crack {
            None => (xe, 0.0, 0.0, None),
            Some((zc, zw)) => {
                let m = 400;
                let mut prev = xe;
                let mut found = None;
                let mut g_seg = 1usize;
                let mut p_cur = 1usize;
                let inv_m = 1.0 / m as f64;
                for k in 1..=m {
                    let x = xe + (xx - xe) * k as f64 * inv_m;
                    let d =
                        interp_cursor(&sec.ground, x, &mut g_seg) - slip.base_cursor(x, &mut p_cur);
                    if d >= zc {
                        found = Some((prev, x));
                        break;
                    }
                    prev = x;
                }
                let (mut lo, mut hi) = found.ok_or(Reject::TensionCrack)?;
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if sec.ground_y(mid) - slip.base(mid) >= zc {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let yb = slip.base(hi);
                (hi, 0.5 * GAMMA_W * zw * zw, yb + zw / 3.0, Some(hi))
            }
        };

        let out = &mut scratch.slices;
        out.x.clear();
        out.yb.clear();
        out.x.reserve(n + 1);
        out.yb.reserve(n + 1);
        let inv_n = 1.0 / n as f64;
        let span = xx - x0;
        let mut p_cur = 1usize;
        let mut lowest = f64::INFINITY;
        for i in 0..=n {
            let x = if i == n {
                xx
            } else {
                x0 + span * i as f64 * inv_n
            };
            let y = slip.base_cursor(x, &mut p_cur);
            out.x.push(x);
            out.yb.push(y);
            if y < lowest {
                lowest = y;
            }
        }
        match slip {
            SlipRef::Circle { xc, yc, r } if xc > x0 && xc < xx => lowest = lowest.min(yc - r),
            SlipRef::Polyline(p) => {
                for v in p.iter().filter(|v| v[0] > x0 && v[0] < xx) {
                    lowest = lowest.min(v[1]);
                }
            }
            _ => {}
        }
        if lowest < sec.bottom_y - 1e-9 * h {
            return Err(Reject::BelowBottom);
        }
        let above_tol = -1e-9 * h;
        let mut g_seg_chk = 1usize;
        for i in 1..n {
            if interp_cursor(&sec.ground, out.x[i], &mut g_seg_chk) - out.yb[i] < above_tol {
                return Err(Reject::AboveGround);
            }
        }

        let nm = sec.materials.len();
        let nb = sec.boundaries.len();
        scratch.prep.clear();
        let mut has_bedding = false;
        for m in &sec.materials {
            if matches!(m.model, StrengthModel::Bedding { .. }) {
                has_bedding = true;
            }
            scratch
                .prep
                .push(PreparedModel::new(m, sec.sliding_azimuth_deg));
        }
        let compute_alpha = need_alpha || has_bedding;

        scratch.piezo_segs.clear();
        scratch.piezo_segs.resize(nm, 1);

        let out = &mut scratch.slices;
        out.w.clear();
        out.xbar.clear();
        out.alpha.clear();
        out.sin.clear();
        out.cos.clear();
        out.len.clear();
        out.xm.clear();
        out.ym.clear();
        out.mat.clear();
        out.u.clear();
        out.c.clear();
        out.tphi.clear();
        out.w.reserve(n);
        out.xbar.reserve(n);
        out.alpha.reserve(n);
        out.sin.reserve(n);
        out.cos.reserve(n);
        out.len.reserve(n);
        out.xm.reserve(n);
        out.ym.reserve(n);
        out.mat.reserve(n);
        out.u.reserve(n);
        out.c.reserve(n);
        out.tphi.reserve(n);
        out.pw = pw;
        out.yw = yw;
        out.x_entry = xe;
        out.crack_x = crack_x;

        let mut g_cur = 0usize;
        let mut g_seg = 1usize;

        if sec.grid.is_none() && nb == 0 {
            let gamma = sec.materials[0].unit_weight_kn_m3;
            let m0 = &sec.materials[0];
            let prep0 = scratch.prep[0];
            let mut g_left = interp_cursor(&sec.ground, scratch.slices.x[0], &mut g_seg);
            let mut piezo_seg = 1usize;
            for i in 0..n {
                let xl = scratch.slices.x[i];
                let xr = scratch.slices.x[i + 1];
                let bl = scratch.slices.yb[i];
                let br = scratch.slices.yb[i + 1];
                let b = xr - xl;
                let g_right = interp_cursor(&sec.ground, xr, &mut g_seg);
                let (area0, xmom0) =
                    column_single(&sec.ground, xl, xr, bl, br, g_left, g_right, &mut g_cur);
                g_left = g_right;
                let w = gamma * area0;
                let mx = gamma * xmom0;
                if !(w > 0.0) {
                    return Err(Reject::Geometry);
                }
                let dy = bl - br;
                let len = (b * b + dy * dy).sqrt();
                let inv_len = 1.0 / len;
                let sin = dy * inv_len;
                let cos = b * inv_len;
                let alpha = if compute_alpha { (dy / b).atan() } else { 0.0 };
                let xm = 0.5 * (xl + xr);
                let ym = 0.5 * (bl + br);
                let u = match &m0.piezometric {
                    Some(line) => GAMMA_W * (interp_cursor(line, xm, &mut piezo_seg) - ym).max(0.0),
                    None => m0.ru * w / b,
                };
                let (c_val, tphi_val) = match prep0 {
                    PreparedModel::MohrCoulomb { c, tphi } => (c, tphi),
                    _ => {
                        let sn = (w * cos * cos / b - u).max(0.0);
                        prep0.c_tphi(m0, sn, alpha)
                    }
                };
                let out = &mut scratch.slices;
                out.w.push(w);
                out.xbar.push(mx / w);
                out.alpha.push(alpha);
                out.sin.push(sin);
                out.cos.push(cos);
                out.len.push(len);
                out.xm.push(xm);
                out.ym.push(ym);
                out.mat.push(0);
                out.u.push(u);
                out.c.push(c_val);
                out.tphi.push(tphi_val);
            }
            return Ok(());
        }

        scratch.area.resize(nm, 0.0);
        scratch.xmom.resize(nm, 0.0);
        let mut xb_cur = 0usize;
        if sec.grid.is_none() {
            scratch.vp.resize(nb + 2, 0.0);
            scratch.vq.resize(nb + 2, 0.0);
            scratch.sorted.resize(nb, 0.0);
            scratch.ts.resize(nb + 1, 0.0);
            scratch.te.resize(nb + 1, 0.0);
            scratch.b_curs.clear();
            scratch.b_curs.resize(nb, 0);
            scratch.b_segs.clear();
            scratch.b_segs.resize(nb, 1);
        }

        for i in 0..n {
            let xl = scratch.slices.x[i];
            let xr = scratch.slices.x[i + 1];
            let bl = scratch.slices.yb[i];
            let br = scratch.slices.yb[i + 1];
            let b = xr - xl;
            match &sec.grid {
                Some(g) => column_grid_scratch(
                    sec,
                    g,
                    xl,
                    xr,
                    bl,
                    br,
                    &mut g_cur,
                    &mut g_seg,
                    &mut xb_cur,
                    scratch,
                ),
                None => column_layers_scratch(sec, xl, xr, bl, br, &mut g_cur, &mut g_seg, scratch),
            }
            let mut w = 0.0;
            let mut mx = 0.0;
            for j in 0..nm {
                let g = sec.materials[j].unit_weight_kn_m3;
                w += g * scratch.area[j];
                mx += g * scratch.xmom[j];
            }
            if !(w > 0.0) {
                return Err(Reject::Geometry);
            }
            let dy = bl - br;
            let len = (b * b + dy * dy).sqrt();
            let inv_len = 1.0 / len;
            let sin = dy * inv_len;
            let cos = b * inv_len;
            let alpha = if compute_alpha { (dy / b).atan() } else { 0.0 };
            let xm = 0.5 * (xl + xr);
            let ym = 0.5 * (bl + br);
            let mat = match &sec.grid {
                Some(g) => g.material_at(xm, ym),
                None => {
                    let mut count = 0usize;
                    for (bi, bnd) in sec.boundaries.iter().enumerate() {
                        if interp_cursor(bnd, xm, &mut scratch.b_segs[bi]) > ym {
                            count += 1;
                        }
                    }
                    count
                }
            };
            let m = &sec.materials[mat];
            let u = match &m.piezometric {
                Some(line) => {
                    GAMMA_W * (interp_cursor(line, xm, &mut scratch.piezo_segs[mat]) - ym).max(0.0)
                }
                None => m.ru * w / b,
            };
            let prep_m = scratch.prep[mat];
            let (c_val, tphi_val) = match prep_m {
                PreparedModel::MohrCoulomb { c, tphi } => (c, tphi),
                _ => {
                    let sn = (w * cos * cos / b - u).max(0.0);
                    prep_m.c_tphi(m, sn, alpha)
                }
            };
            let out = &mut scratch.slices;
            out.w.push(w);
            out.xbar.push(mx / w);
            out.alpha.push(alpha);
            out.sin.push(sin);
            out.cos.push(cos);
            out.len.push(len);
            out.xm.push(xm);
            out.ym.push(ym);
            out.mat.push(mat);
            out.u.push(u);
            out.c.push(c_val);
            out.tphi.push(tphi_val);
        }
        Ok(())
    }

    pub fn n(&self) -> usize {
        self.w.len()
    }

    /// Fills `c` and `tan(phi)` per slice. Hoek-Brown slices use `sigma_n`
    /// when given, else the Fellenius normal stress `W cos^2(alpha) / b - u`.
    pub fn set_strengths(
        &mut self,
        sec: &Section,
        materials: &[DomainStrength],
        sigma_n: Option<&[f64]>,
    ) {
        let nm = materials.len();
        let mut stack_prep = [PreparedModel::MohrCoulomb { c: 0.0, tphi: 0.0 }; 16];
        let mut heap_prep = Vec::new();
        let prep: &mut [PreparedModel] = if nm <= 16 {
            &mut stack_prep[..nm]
        } else {
            heap_prep.resize(nm, PreparedModel::MohrCoulomb { c: 0.0, tphi: 0.0 });
            &mut heap_prep
        };
        for (j, m) in materials.iter().enumerate() {
            prep[j] = PreparedModel::new(m, sec.sliding_azimuth_deg);
        }
        fill_strengths_with_prep(
            &self.mat,
            &self.x,
            &self.w,
            &self.cos,
            &self.u,
            &self.alpha,
            materials,
            prep,
            sigma_n,
            &mut self.c,
            &mut self.tphi,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_strengths_with_prep(
    mat: &[usize],
    x: &[f64],
    w: &[f64],
    cos: &[f64],
    u: &[f64],
    alpha: &[f64],
    materials: &[DomainStrength],
    prep: &[PreparedModel],
    sigma_n: Option<&[f64]>,
    out_c: &mut [f64],
    out_tphi: &mut [f64],
) {
    let n = mat.len();
    for i in 0..n {
        let mi = mat[i];
        let p = prep[mi];
        let (c, tphi) = match p {
            PreparedModel::MohrCoulomb { c, tphi } => (c, tphi),
            _ => {
                let sn = match sigma_n {
                    Some(s) => s[i],
                    None => {
                        let b = x[i + 1] - x[i];
                        (w[i] * cos[i] * cos[i] / b - u[i]).max(0.0)
                    }
                };
                p.c_tphi(&materials[mi], sn, alpha[i])
            }
        };
        out_c[i] = c;
        out_tphi[i] = tphi;
    }
}

/// Interslice force function method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    /// Moment equilibrium at lambda = 0 about the circle centre.
    Bishop,
    /// Force equilibrium at lambda = 0.
    Janbu,
    /// Constant `f = 1`.
    Spencer,
    /// Half-sine `f = sin(pi xi)`.
    MorgensternPrice,
}

/// `f` at slice boundaries; `f[0] = 0` so the entry face carries no shear.
pub fn interslice(sl: &Slices, method: Method) -> Vec<f64> {
    let mut out = Vec::with_capacity(sl.n() + 1);
    interslice_into(sl, method, &mut out);
    out
}

pub(crate) fn interslice_into(sl: &Slices, method: Method, out: &mut Vec<f64>) {
    let n = sl.n();
    out.clear();
    out.reserve(n + 1);
    let x0 = sl.x[0];
    let inv_span = 1.0 / (sl.x[n] - x0);
    out.push(0.0);
    match method {
        Method::MorgensternPrice => {
            let k = std::f64::consts::PI * inv_span;
            for i in 1..n {
                out.push((k * (sl.x[i] - x0)).sin());
            }
            if n > 0 {
                out.push(0.0);
            }
        }
        Method::Spencer => {
            out.resize(n + 1, 1.0);
            if n > 0 {
                out[n] = 0.0;
            }
        }
        Method::Bishop | Method::Janbu => {
            out.resize(n + 1, 0.0);
        }
    }
}

/// Slice forces of one march.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Detail {
    pub normal: Vec<f64>,
    pub shear: Vec<f64>,
    /// Interslice normal force at the `n + 1` boundaries (`e[0]` is the crack water thrust).
    pub e: Vec<f64>,
    /// Interslice shear `X = lambda f E` at the boundaries.
    pub xs: Vec<f64>,
    pub d: Vec<f64>,
}

fn march_with_ctphi(
    sl: &Slices,
    c_arr: &[f64],
    tphi_arr: &[f64],
    f: &[f64],
    big_f: f64,
    lam: f64,
    o: [f64; 2],
    mut detail: Option<&mut Detail>,
) -> (f64, f64) {
    let n = sl.n();
    let inv_f = 1.0 / big_f;
    let mut e = sl.pw;
    let mut rm = -sl.pw * (sl.yw - o[1]);
    if let Some(d) = detail.as_deref_mut() {
        d.normal.clear();
        d.shear.clear();
        d.e.clear();
        d.xs.clear();
        d.d.clear();
        d.normal.reserve(n);
        d.shear.reserve(n);
        d.e.reserve(n + 1);
        d.xs.reserve(n + 1);
        d.d.reserve(n);
        d.e.push(e);
        d.xs.push(0.0);
    }
    for i in 0..n {
        let (s, c) = (sl.sin[i], sl.cos[i]);
        let m = tphi_arr[i] * inv_f;
        let a = (c_arr[i] - sl.u[i] * tphi_arr[i]) * sl.len[i] * inv_f;
        let (fl, fr) = (f[i], f[i + 1]);
        let lam_fr = lam * fr;
        let den = c + m * s - lam_fr * (s - m * c);
        let nn = (sl.w[i] - a * s - lam * fl * e + lam_fr * (e - a * c)) / den;
        let ul = sl.u[i] * sl.len[i];
        let (nn, ss, used_den) = if nn < ul {
            let a0 = c_arr[i] * sl.len[i] * inv_f;
            let den0 = c - lam_fr * s;
            if den0 > 1e-12 {
                let nn0 = (sl.w[i] - a0 * s - lam * fl * e + lam_fr * (e - a0 * c)) / den0;
                (nn0, a0, den0)
            } else {
                (nn, (m * nn + a).max(0.0), den)
            }
        } else {
            (nn, m * nn + a, den)
        };
        e += nn * s - ss * c;
        let fx = nn * s - ss * c;
        let fy = nn * c + ss * s;
        rm += -sl.w[i] * (sl.xbar[i] - o[0]) + (sl.xm[i] - o[0]) * fy - (sl.ym[i] - o[1]) * fx;
        if let Some(d) = detail.as_deref_mut() {
            d.normal.push(nn);
            d.shear.push(ss);
            d.e.push(e);
            d.xs.push(lam_fr * e);
            d.d.push(used_den);
        }
    }
    (e, rm)
}

/// Left-to-right slice march. Returns the end force `E_n` and the moment
/// residual about `o`. `X_{i-1}` acts upward on the left face of slice `i`.
pub fn march(
    sl: &Slices,
    f: &[f64],
    big_f: f64,
    lam: f64,
    o: [f64; 2],
    detail: Option<&mut Detail>,
) -> (f64, f64) {
    march_with_ctphi(sl, &sl.c, &sl.tphi, f, big_f, lam, o, detail)
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn bishop_rm_scalar(
    w: &[f64],
    sin: &[f64],
    cos: &[f64],
    ul: &[f64],
    c_len: &[f64],
    cl_utl: &[f64],
    p_as: &[f64],
    p_ts: &[f64],
    p_arm_n: &[f64],
    arm_s: &[f64],
    p_t_arm_s: &[f64],
    rm0: f64,
    rm_a_const: f64,
    inv_f: f64,
) -> f64 {
    let n = w.len();
    let mut sum = 0.0;
    for i in 0..n {
        let num = w[i] - inv_f * p_as[i];
        let den = cos[i] + inv_f * p_ts[i];
        let nn = num / den;
        if nn < ul[i] {
            let a0 = inv_f * c_len[i];
            let nn0 = (w[i] - a0 * sin[i]) / cos[i];
            sum += nn0 * p_arm_n[i] + (a0 - inv_f * cl_utl[i]) * arm_s[i];
        } else {
            sum += nn * (p_arm_n[i] + inv_f * p_t_arm_s[i]);
        }
    }
    rm0 + inv_f * rm_a_const + sum
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bishop_rm_avx2(
    w: &[f64],
    sin: &[f64],
    cos: &[f64],
    ul: &[f64],
    c_len: &[f64],
    cl_utl: &[f64],
    p_as: &[f64],
    p_ts: &[f64],
    p_arm_n: &[f64],
    arm_s: &[f64],
    p_t_arm_s: &[f64],
    rm0: f64,
    rm_a_const: f64,
    inv_f: f64,
) -> f64 {
    use std::arch::x86_64::*;
    let n = w.len();
    debug_assert!(
        p_as.len() >= n
            && cos.len() >= n
            && ul.len() >= n
            && p_ts.len() >= n
            && p_arm_n.len() >= n
            && p_t_arm_s.len() >= n
    );
    let v_inv = _mm256_set1_pd(inv_f);
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and every slice has length >= `n`.
        let (vw, vas, vcos, vul, vts, varm_n, vt_arm_s) = unsafe {
            (
                _mm256_loadu_pd(w.as_ptr().add(i)),
                _mm256_loadu_pd(p_as.as_ptr().add(i)),
                _mm256_loadu_pd(cos.as_ptr().add(i)),
                _mm256_loadu_pd(ul.as_ptr().add(i)),
                _mm256_loadu_pd(p_ts.as_ptr().add(i)),
                _mm256_loadu_pd(p_arm_n.as_ptr().add(i)),
                _mm256_loadu_pd(p_t_arm_s.as_ptr().add(i)),
            )
        };
        let num = _mm256_fnmadd_pd(v_inv, vas, vw);
        let den = _mm256_fmadd_pd(v_inv, vts, vcos);
        let nn = _mm256_div_pd(num, den);
        if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(nn, vul)) != 0 {
            return bishop_rm_scalar(
                w, sin, cos, ul, c_len, cl_utl, p_as, p_ts, p_arm_n, arm_s, p_t_arm_s, rm0,
                rm_a_const, inv_f,
            );
        }
        let arm = _mm256_fmadd_pd(v_inv, vt_arm_s, varm_n);
        acc = _mm256_fmadd_pd(nn, arm, acc);
        i += 4;
    }
    let mut tmp = [0.0f64; 4];
    // SAFETY: `tmp` has 4 `f64` elements.
    unsafe {
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    }
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < n {
        let num = w[i] - inv_f * p_as[i];
        let den = cos[i] + inv_f * p_ts[i];
        let nn = num / den;
        if nn < ul[i] {
            let a0 = inv_f * c_len[i];
            let nn0 = (w[i] - a0 * sin[i]) / cos[i];
            sum += nn0 * p_arm_n[i] + (a0 - inv_f * cl_utl[i]) * arm_s[i];
        } else {
            sum += nn * (p_arm_n[i] + inv_f * p_t_arm_s[i]);
        }
        i += 1;
    }
    rm0 + inv_f * rm_a_const + sum
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn janbu_e_scalar(
    w: &[f64],
    ul: &[f64],
    c_len: &[f64],
    p_ac: &[f64],
    p_as: &[f64],
    cos: &[f64],
    p_ts: &[f64],
    sin: &[f64],
    p_tc: &[f64],
    pw: f64,
    e_a_const: f64,
    inv_f: f64,
) -> f64 {
    let n = w.len();
    let mut sum = 0.0;
    for i in 0..n {
        let num = w[i] - inv_f * p_as[i];
        let den = cos[i] + inv_f * p_ts[i];
        let nn = num / den;
        if nn < ul[i] {
            let a0 = inv_f * c_len[i];
            let nn0 = (w[i] - a0 * sin[i]) / cos[i];
            sum += nn0 * sin[i] - (a0 * cos[i] - inv_f * p_ac[i]);
        } else {
            sum += nn * (sin[i] - inv_f * p_tc[i]);
        }
    }
    pw - inv_f * e_a_const + sum
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn janbu_e_avx2(
    w: &[f64],
    ul: &[f64],
    c_len: &[f64],
    p_ac: &[f64],
    p_as: &[f64],
    cos: &[f64],
    p_ts: &[f64],
    sin: &[f64],
    p_tc: &[f64],
    pw: f64,
    e_a_const: f64,
    inv_f: f64,
) -> f64 {
    use std::arch::x86_64::*;
    let n = w.len();
    debug_assert!(
        p_as.len() >= n
            && cos.len() >= n
            && ul.len() >= n
            && p_ts.len() >= n
            && sin.len() >= n
            && p_tc.len() >= n
    );
    let v_inv = _mm256_set1_pd(inv_f);
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and every slice has length >= `n`.
        let (vw, vas, vcos, vul, vts, vsin, vtc) = unsafe {
            (
                _mm256_loadu_pd(w.as_ptr().add(i)),
                _mm256_loadu_pd(p_as.as_ptr().add(i)),
                _mm256_loadu_pd(cos.as_ptr().add(i)),
                _mm256_loadu_pd(ul.as_ptr().add(i)),
                _mm256_loadu_pd(p_ts.as_ptr().add(i)),
                _mm256_loadu_pd(sin.as_ptr().add(i)),
                _mm256_loadu_pd(p_tc.as_ptr().add(i)),
            )
        };
        let num = _mm256_fnmadd_pd(v_inv, vas, vw);
        let den = _mm256_fmadd_pd(v_inv, vts, vcos);
        let nn = _mm256_div_pd(num, den);
        if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(nn, vul)) != 0 {
            return janbu_e_scalar(
                w, ul, c_len, p_ac, p_as, cos, p_ts, sin, p_tc, pw, e_a_const, inv_f,
            );
        }
        let fac = _mm256_fnmadd_pd(v_inv, vtc, vsin);
        acc = _mm256_fmadd_pd(nn, fac, acc);
        i += 4;
    }
    let mut tmp = [0.0f64; 4];
    // SAFETY: `tmp` has 4 `f64` elements.
    unsafe {
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    }
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < n {
        let num = w[i] - inv_f * p_as[i];
        let den = cos[i] + inv_f * p_ts[i];
        let nn = num / den;
        if nn < ul[i] {
            let a0 = inv_f * c_len[i];
            let nn0 = (w[i] - a0 * sin[i]) / cos[i];
            sum += nn0 * sin[i] - (a0 * cos[i] - inv_f * p_ac[i]);
        } else {
            sum += nn * (sin[i] - inv_f * p_tc[i]);
        }
        i += 1;
    }
    pw - inv_f * e_a_const + sum
}

/// Reusable workspace for zero-allocation GLE solves (Bishop, Janbu, Spencer,
/// and Morgenstern-Price), including precomputed `lam`-invariant buffers.
#[derive(Clone, Debug, Default)]
pub(crate) struct SolveScratch {
    pub(crate) f: Vec<f64>,
    c: Vec<f64>,
    tphi: Vec<f64>,
    ul: Vec<f64>,
    c_len: Vec<f64>,
    cl_utl: Vec<f64>,
    p_as: Vec<f64>,
    p_ac: Vec<f64>,
    p_ts: Vec<f64>,
    p_tc: Vec<f64>,
    p_arm_n: Vec<f64>,
    arm_s: Vec<f64>,
    p_t_arm_s: Vec<f64>,
    k_a: Vec<f64>,
    k_b: Vec<f64>,
    d_lam_f: Vec<f64>,
    s_plus_lfc: Vec<f64>,
    a_num: Vec<f64>,
    sn: Vec<f64>,
    prep: Vec<PreparedModel>,
    rm0: f64,
    rm_a_const: f64,
    e_a_const: f64,
    pw: f64,
}

impl SolveScratch {
    /// Precomputes slice-geometry quantities that depend only on `(sl, o)`
    /// (invariant across all `big_f`, `lam`, and Monte Carlo strength draws).
    pub(crate) fn prepare_geom(&mut self, sl: &Slices, o: [f64; 2]) {
        let n = sl.n();
        self.ul.clear();
        self.p_arm_n.clear();
        self.arm_s.clear();
        self.ul.reserve(n);
        self.p_arm_n.reserve(n);
        self.arm_s.reserve(n);
        let mut rm0 = -sl.pw * (sl.yw - o[1]);
        for i in 0..n {
            let rx = sl.xm[i] - o[0];
            let ry = sl.ym[i] - o[1];
            let s = sl.sin[i];
            let c = sl.cos[i];
            rm0 -= sl.w[i] * (sl.xbar[i] - o[0]);
            self.ul.push(sl.u[i] * sl.len[i]);
            self.p_arm_n.push(rx * c - ry * s);
            self.arm_s.push(rx * s + ry * c);
        }
        self.rm0 = rm0;
        self.pw = sl.pw;
    }

    /// Precomputes strength-dependent arrays for Bishop (`lam == 0`, moment only).
    fn prepare_bishop(&mut self, sl: &Slices, c_arr: &[f64], tphi_arr: &[f64], o: [f64; 2]) {
        let n = sl.n();
        self.ul.clear();
        self.c_len.clear();
        self.cl_utl.clear();
        self.p_as.clear();
        self.p_ts.clear();
        self.p_arm_n.clear();
        self.arm_s.clear();
        self.p_t_arm_s.clear();
        self.ul.reserve(n);
        self.c_len.reserve(n);
        self.cl_utl.reserve(n);
        self.p_as.reserve(n);
        self.p_ts.reserve(n);
        self.p_arm_n.reserve(n);
        self.arm_s.reserve(n);
        self.p_t_arm_s.reserve(n);
        let mut rm0 = -sl.pw * (sl.yw - o[1]);
        let mut rm_a_const = 0.0;
        for i in 0..n {
            let s = sl.sin[i];
            let c = sl.cos[i];
            let tp = tphi_arr[i];
            let cl_utl = (c_arr[i] - sl.u[i] * tp) * sl.len[i];
            let rx = sl.xm[i] - o[0];
            let ry = sl.ym[i] - o[1];
            let arm_n = rx * c - ry * s;
            let arm_s = rx * s + ry * c;
            rm0 -= sl.w[i] * (sl.xbar[i] - o[0]);
            rm_a_const += cl_utl * arm_s;
            self.ul.push(sl.u[i] * sl.len[i]);
            self.c_len.push(c_arr[i] * sl.len[i]);
            self.cl_utl.push(cl_utl);
            self.p_as.push(cl_utl * s);
            self.p_ts.push(tp * s);
            self.p_arm_n.push(arm_n);
            self.arm_s.push(arm_s);
            self.p_t_arm_s.push(tp * arm_s);
        }
        self.rm0 = rm0;
        self.rm_a_const = rm_a_const;
        self.pw = sl.pw;
    }

    /// Updates only strength-dependent arrays for Bishop when geometry is unchanged.
    fn update_bishop_strengths(&mut self, sl: &Slices, c_arr: &[f64], tphi_arr: &[f64]) {
        let n = sl.n();
        self.c_len.clear();
        self.cl_utl.clear();
        self.p_as.clear();
        self.p_ts.clear();
        self.p_t_arm_s.clear();
        self.c_len.reserve(n);
        self.cl_utl.reserve(n);
        self.p_as.reserve(n);
        self.p_ts.reserve(n);
        self.p_t_arm_s.reserve(n);
        let mut rm_a_const = 0.0;
        for i in 0..n {
            let s = sl.sin[i];
            let tp = tphi_arr[i];
            let cl_utl = (c_arr[i] - sl.u[i] * tp) * sl.len[i];
            let arm_s = self.arm_s[i];
            rm_a_const += cl_utl * arm_s;
            self.c_len.push(c_arr[i] * sl.len[i]);
            self.cl_utl.push(cl_utl);
            self.p_as.push(cl_utl * s);
            self.p_ts.push(tp * s);
            self.p_t_arm_s.push(tp * arm_s);
        }
        self.rm_a_const = rm_a_const;
    }

    /// Precomputes strength-dependent arrays for Janbu (`lam == 0`, force only).
    fn prepare_janbu(&mut self, sl: &Slices, c_arr: &[f64], tphi_arr: &[f64]) {
        let n = sl.n();
        self.ul.clear();
        self.c_len.clear();
        self.p_ac.clear();
        self.p_as.clear();
        self.p_ts.clear();
        self.p_tc.clear();
        self.ul.reserve(n);
        self.c_len.reserve(n);
        self.p_ac.reserve(n);
        self.p_as.reserve(n);
        self.p_ts.reserve(n);
        self.p_tc.reserve(n);
        let mut e_a_const = 0.0;
        for i in 0..n {
            let s = sl.sin[i];
            let c = sl.cos[i];
            let tp = tphi_arr[i];
            let cl_utl = (c_arr[i] - sl.u[i] * tp) * sl.len[i];
            let ac = cl_utl * c;
            e_a_const += ac;
            self.ul.push(sl.u[i] * sl.len[i]);
            self.c_len.push(c_arr[i] * sl.len[i]);
            self.p_ac.push(ac);
            self.p_as.push(cl_utl * s);
            self.p_ts.push(tp * s);
            self.p_tc.push(tp * c);
        }
        self.e_a_const = e_a_const;
        self.pw = sl.pw;
    }

    /// Precomputes strength-dependent arrays for general GLE (`lam != 0`),
    /// assuming `prepare_geom` has already been called for `(sl, o)`.
    pub(crate) fn prepare_strengths_full(&mut self, sl: &Slices, c_arr: &[f64], tphi_arr: &[f64]) {
        let n = sl.n();
        self.c_len.clear();
        self.cl_utl.clear();
        self.p_ac.clear();
        self.p_tc.clear();
        self.p_t_arm_s.clear();
        self.c_len.reserve(n);
        self.cl_utl.reserve(n);
        self.p_ac.reserve(n);
        self.p_tc.reserve(n);
        self.p_t_arm_s.reserve(n);
        let mut rm_a_const = 0.0;
        let mut e_a_const = 0.0;
        for i in 0..n {
            let c = sl.cos[i];
            let tp = tphi_arr[i];
            let cl_utl = (c_arr[i] - sl.u[i] * tp) * sl.len[i];
            let ac = cl_utl * c;
            let arm_s = self.arm_s[i];
            rm_a_const += cl_utl * arm_s;
            e_a_const += ac;
            self.c_len.push(c_arr[i] * sl.len[i]);
            self.cl_utl.push(cl_utl);
            self.p_ac.push(ac);
            self.p_tc.push(tp * c);
            self.p_t_arm_s.push(tp * arm_s);
        }
        self.rm_a_const = rm_a_const;
        self.e_a_const = e_a_const;
    }

    /// Precomputes `lam`-invariant arrays (`k_a`, `k_b`, `d_lam_f`, `s_plus_lfc`, `a_num`)
    /// and returns the exact admissible `F` interval `(lo, hi)` in one pass.
    fn prepare_lam(
        &mut self,
        sl: &Slices,
        tphi_arr: &[f64],
        f: &[f64],
        lam: f64,
    ) -> Option<(f64, f64)> {
        let n = sl.n();
        self.k_a.clear();
        self.k_b.clear();
        self.d_lam_f.clear();
        self.s_plus_lfc.clear();
        self.a_num.clear();
        self.k_a.reserve(n);
        self.k_b.reserve(n);
        self.d_lam_f.reserve(n);
        self.s_plus_lfc.reserve(n);
        self.a_num.reserve(n);
        let mut lo = 0.0f64;
        let mut hi = f64::INFINITY;
        for i in 0..n {
            let s = sl.sin[i];
            let c = sl.cos[i];
            let lam_fl = lam * f[i];
            let lam_fr = lam * f[i + 1];
            let ka = c - lam_fr * s;
            let s_plus_lfc = s + lam_fr * c;
            let kb = tphi_arr[i] * s_plus_lfc;
            if ka > 0.0 {
                if kb < 0.0 {
                    lo = lo.max(-kb / ka);
                }
            } else if ka < 0.0 {
                if kb > 0.0 {
                    hi = hi.min(kb / -ka);
                } else {
                    return None;
                }
            } else if kb <= 0.0 {
                return None;
            }
            self.k_a.push(ka);
            self.k_b.push(kb);
            self.d_lam_f.push(lam_fr - lam_fl);
            self.s_plus_lfc.push(s_plus_lfc);
            self.a_num.push(self.cl_utl[i] * s_plus_lfc);
        }
        (hi > lo).then_some((lo, hi))
    }

    #[inline]
    fn bishop_rm(&self, sl: &Slices, inv_f: f64, use_avx2: bool) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` was verified with `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            return unsafe {
                bishop_rm_avx2(
                    &sl.w,
                    &sl.sin,
                    &sl.cos,
                    &self.ul,
                    &self.c_len,
                    &self.cl_utl,
                    &self.p_as,
                    &self.p_ts,
                    &self.p_arm_n,
                    &self.arm_s,
                    &self.p_t_arm_s,
                    self.rm0,
                    self.rm_a_const,
                    inv_f,
                )
            };
        }
        let _ = use_avx2;
        bishop_rm_scalar(
            &sl.w,
            &sl.sin,
            &sl.cos,
            &self.ul,
            &self.c_len,
            &self.cl_utl,
            &self.p_as,
            &self.p_ts,
            &self.p_arm_n,
            &self.arm_s,
            &self.p_t_arm_s,
            self.rm0,
            self.rm_a_const,
            inv_f,
        )
    }

    #[inline]
    fn janbu_e(&self, sl: &Slices, inv_f: f64, use_avx2: bool) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` was verified with `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
            return unsafe {
                janbu_e_avx2(
                    &sl.w,
                    &self.ul,
                    &self.c_len,
                    &self.p_ac,
                    &self.p_as,
                    &sl.cos,
                    &self.p_ts,
                    &sl.sin,
                    &self.p_tc,
                    self.pw,
                    self.e_a_const,
                    inv_f,
                )
            };
        }
        let _ = use_avx2;
        janbu_e_scalar(
            &sl.w,
            &self.ul,
            &self.c_len,
            &self.p_ac,
            &self.p_as,
            &sl.cos,
            &self.p_ts,
            &sl.sin,
            &self.p_tc,
            self.pw,
            self.e_a_const,
            inv_f,
        )
    }

    /// Fast precomputed left-to-right march returning `(E_n, R_m)`.
    #[inline]
    fn march_lam_both(&self, sl: &Slices, inv_f: f64) -> (f64, f64) {
        let n = sl.n();
        let mut e = self.pw;
        let mut rm_sum = 0.0;
        for i in 0..n {
            let num = sl.w[i] + self.d_lam_f[i] * e - inv_f * self.a_num[i];
            let den = self.k_a[i] + inv_f * self.k_b[i];
            let nn = num / den;
            if nn < self.ul[i] && self.k_a[i] > 1e-12 {
                let a0 = inv_f * self.c_len[i];
                let nn0 = (sl.w[i] + self.d_lam_f[i] * e - a0 * self.s_plus_lfc[i]) / self.k_a[i];
                e += nn0 * sl.sin[i] - a0 * sl.cos[i];
                rm_sum += nn0 * self.p_arm_n[i] + (a0 - inv_f * self.cl_utl[i]) * self.arm_s[i];
            } else {
                e += nn * (sl.sin[i] - inv_f * self.p_tc[i]) - inv_f * self.p_ac[i];
                rm_sum += nn * (self.p_arm_n[i] + inv_f * self.p_t_arm_s[i]);
            }
        }
        (e, self.rm0 + inv_f * self.rm_a_const + rm_sum)
    }

    /// Fast precomputed left-to-right march returning only `E_n`.
    #[inline]
    fn march_lam_e(&self, sl: &Slices, inv_f: f64) -> f64 {
        let n = sl.n();
        let mut e = self.pw;
        for i in 0..n {
            let num = sl.w[i] + self.d_lam_f[i] * e - inv_f * self.a_num[i];
            let den = self.k_a[i] + inv_f * self.k_b[i];
            let nn = num / den;
            if nn < self.ul[i] && self.k_a[i] > 1e-12 {
                let a0 = inv_f * self.c_len[i];
                let nn0 = (sl.w[i] + self.d_lam_f[i] * e - a0 * self.s_plus_lfc[i]) / self.k_a[i];
                e += nn0 * sl.sin[i] - a0 * sl.cos[i];
            } else {
                e += nn * (sl.sin[i] - inv_f * self.p_tc[i]) - inv_f * self.p_ac[i];
            }
        }
        e
    }

    /// Writes effective base normal stress `sigma_n[i] = max(N_i / l_i - u_i, 0)`
    /// into `self.sn` for Hoek-Brown iteration without allocating `Detail`.
    fn fill_effective_sn_lam0(&mut self, sl: &Slices, big_f: f64) {
        let n = sl.n();
        let inv_f = 1.0 / big_f;
        self.sn.clear();
        self.sn.reserve(n);
        for i in 0..n {
            let nn = (sl.w[i] - inv_f * self.p_as[i]) / (sl.cos[i] + inv_f * self.p_ts[i]);
            self.sn.push((nn / sl.len[i] - sl.u[i]).max(0.0));
        }
    }

    fn fill_effective_sn_lam(
        &mut self,
        sl: &Slices,
        tphi_arr: &[f64],
        f: &[f64],
        big_f: f64,
        lam: f64,
    ) {
        let n = sl.n();
        let inv_f = 1.0 / big_f;
        self.sn.clear();
        self.sn.reserve(n);
        let mut e = self.pw;
        for i in 0..n {
            let s = sl.sin[i];
            let c = sl.cos[i];
            let lam_fl = lam * f[i];
            let lam_fr = lam * f[i + 1];
            let s_plus_lfc = s + lam_fr * c;
            let ka = c - lam_fr * s;
            let kb = tphi_arr[i] * s_plus_lfc;
            let num = sl.w[i] + (lam_fr - lam_fl) * e - inv_f * self.cl_utl[i] * s_plus_lfc;
            let nn = num / (ka + inv_f * kb);
            if nn < self.ul[i] && ka > 1e-12 {
                let a0 = inv_f * self.c_len[i];
                let nn0 = (sl.w[i] + (lam_fr - lam_fl) * e - a0 * s_plus_lfc) / ka;
                e += nn0 * s - a0 * c;
                self.sn.push(0.0);
            } else {
                e += nn * (s - inv_f * self.p_tc[i]) - inv_f * self.p_ac[i];
                self.sn.push((nn / sl.len[i] - sl.u[i]).max(0.0));
            }
        }
    }

    /// Admissible interval `(lo, hi)` for `lam == 0` using `sl.cos` and `self.p_ts`.
    fn admissible_lam0(&self, sl: &Slices) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
        for i in 0..sl.n() {
            let a = sl.cos[i];
            let b = self.p_ts[i];
            if a > 0.0 {
                if b < 0.0 {
                    lo = lo.max(-b / a);
                }
            } else if a < 0.0 {
                if b > 0.0 {
                    hi = hi.min(b / -a);
                } else {
                    return None;
                }
            } else if b <= 0.0 {
                return None;
            }
        }
        (hi > lo).then_some((lo, hi))
    }

    /// `F_m(0)` (Bishop) or `F_f(0)` (Janbu) using AVX2+FMA kernels and Brent.
    fn root_f_lam0(&self, sl: &Slices, moment: bool) -> Option<f64> {
        let (lo, hi) = self.admissible_lam0(sl)?;
        let top = (F_TOP * (1.0 + 1e-11)).min(hi * (1.0 - 1e-9));
        let bot = F_BOTTOM.max(lo * (1.0 + 1e-9));
        if !(top > bot) {
            return None;
        }
        let use_avx2 = has_avx2_fma();
        let resid = |x: f64| {
            let inv_f = 1.0 / x;
            if moment {
                self.bishop_rm(sl, inv_f, use_avx2)
            } else {
                self.janbu_e(sl, inv_f, use_avx2)
            }
        };
        let ratio = (F_TOP / F_BOTTOM).powf(1.0 / 59.0);
        let mut grid = F_TOP;
        while grid >= top * (1.0 - 1e-12) {
            grid /= ratio;
        }
        let (mut fa, mut ra) = (top, resid(top));
        if !ra.is_finite() {
            return None;
        }
        if ra == 0.0 {
            return Some(top.min(F_TOP));
        }
        loop {
            let fb = grid.max(bot);
            let rb = resid(fb);
            if !rb.is_finite() {
                return None;
            }
            if rb == 0.0 {
                return Some(fb);
            }
            if (ra > 0.0) != (rb > 0.0) {
                return bracket_root(|x| Some(resid(x)), fb, rb, fa, ra, 1e-14 * fa);
            }
            if fb <= bot {
                return None;
            }
            fa = fb;
            ra = rb;
            grid /= ratio;
        }
    }

    /// Single-method `root_f` for arbitrary `lam` using precomputed `k_a`/`k_b`.
    fn root_f_lam(
        &mut self,
        sl: &Slices,
        tphi_arr: &[f64],
        f: &[f64],
        lam: f64,
        moment: bool,
    ) -> Option<f64> {
        let (lo, hi) = self.prepare_lam(sl, tphi_arr, f, lam)?;
        let top = (F_TOP * (1.0 + 1e-11)).min(hi * (1.0 - 1e-9));
        let bot = F_BOTTOM.max(lo * (1.0 + 1e-9));
        if !(top > bot) {
            return None;
        }
        let resid = |x: f64| {
            let inv_f = 1.0 / x;
            if moment {
                self.march_lam_both(sl, inv_f).1
            } else {
                self.march_lam_e(sl, inv_f)
            }
        };
        let ratio = (F_TOP / F_BOTTOM).powf(1.0 / 59.0);
        let mut grid = F_TOP;
        while grid >= top * (1.0 - 1e-12) {
            grid /= ratio;
        }
        let (mut fa, mut ra) = (top, resid(top));
        if !ra.is_finite() {
            return None;
        }
        if ra == 0.0 {
            return Some(top.min(F_TOP));
        }
        loop {
            let fb = grid.max(bot);
            let rb = resid(fb);
            if !rb.is_finite() {
                return None;
            }
            if rb == 0.0 {
                return Some(fb);
            }
            if (ra > 0.0) != (rb > 0.0) {
                return bracket_root(|x| Some(resid(x)), fb, rb, fa, ra, 1e-14 * fa);
            }
            if fb <= bot {
                return None;
            }
            fa = fb;
            ra = rb;
            grid /= ratio;
        }
    }

    /// Simultaneous `(F_m(lam), F_f(lam))` in ONE downward geometric scan.
    fn fm_ff_lam(
        &mut self,
        sl: &Slices,
        tphi_arr: &[f64],
        f: &[f64],
        lam: f64,
    ) -> Option<(f64, f64)> {
        #[derive(Clone, Copy)]
        enum ScanState {
            Searching,
            Found(f64),
            Bracket(f64, f64, f64, f64),
        }

        let (lo, hi) = self.prepare_lam(sl, tphi_arr, f, lam)?;
        let top = (F_TOP * (1.0 + 1e-11)).min(hi * (1.0 - 1e-9));
        let bot = F_BOTTOM.max(lo * (1.0 + 1e-9));
        if !(top > bot) {
            return None;
        }
        let ratio = (F_TOP / F_BOTTOM).powf(1.0 / 59.0);
        let mut grid = F_TOP;
        while grid >= top * (1.0 - 1e-12) {
            grid /= ratio;
        }

        let (mut ea, mut ra) = self.march_lam_both(sl, 1.0 / top);
        if !ra.is_finite() || !ea.is_finite() {
            return None;
        }
        let mut fm_state = if ra == 0.0 {
            ScanState::Found(top.min(F_TOP))
        } else {
            ScanState::Searching
        };
        let mut ff_state = if ea == 0.0 {
            ScanState::Found(top.min(F_TOP))
        } else {
            ScanState::Searching
        };
        let mut fa = top;

        while matches!(fm_state, ScanState::Searching) || matches!(ff_state, ScanState::Searching) {
            let fb = grid.max(bot);
            let inv_fb = 1.0 / fb;
            if matches!(fm_state, ScanState::Searching) {
                let (eb, rb) = self.march_lam_both(sl, inv_fb);
                if !rb.is_finite() {
                    return None;
                }
                if rb == 0.0 {
                    fm_state = ScanState::Found(fb);
                } else if (ra > 0.0) != (rb > 0.0) {
                    fm_state = ScanState::Bracket(fb, rb, fa, ra);
                }
                if matches!(ff_state, ScanState::Searching) {
                    if !eb.is_finite() {
                        return None;
                    }
                    if eb == 0.0 {
                        ff_state = ScanState::Found(fb);
                    } else if (ea > 0.0) != (eb > 0.0) {
                        ff_state = ScanState::Bracket(fb, eb, fa, ea);
                    }
                    ea = eb;
                }
                ra = rb;
            } else {
                let eb = self.march_lam_e(sl, inv_fb);
                if !eb.is_finite() {
                    return None;
                }
                if eb == 0.0 {
                    ff_state = ScanState::Found(fb);
                } else if (ea > 0.0) != (eb > 0.0) {
                    ff_state = ScanState::Bracket(fb, eb, fa, ea);
                }
                ea = eb;
            }
            if !matches!(fm_state, ScanState::Searching)
                && !matches!(ff_state, ScanState::Searching)
            {
                break;
            }
            if fb <= bot {
                return None;
            }
            fa = fb;
            grid /= ratio;
        }

        let fm = match fm_state {
            ScanState::Found(v) => v,
            ScanState::Bracket(a, fa_v, b, fb_v) => bracket_root(
                |x| Some(self.march_lam_both(sl, 1.0 / x).1),
                a,
                fa_v,
                b,
                fb_v,
                1e-14 * b,
            )?,
            ScanState::Searching => return None,
        };
        let ff = match ff_state {
            ScanState::Found(v) => v,
            ScanState::Bracket(a, fa_v, b, fb_v) => bracket_root(
                |x| Some(self.march_lam_e(sl, 1.0 / x)),
                a,
                fa_v,
                b,
                fb_v,
                1e-14 * b,
            )?,
            ScanState::Searching => return None,
        };
        Some((fm, ff))
    }

    /// `(F*, lambda*)` where `F_m(lambda) = F_f(lambda)`, using simultaneous
    /// downward scan, Brent's method, and a 2-slot cache to avoid re-evaluating
    /// `fm_ff(lam)` at convergence.
    fn solve_lambda_with(
        &mut self,
        sl: &Slices,
        tphi_arr: &[f64],
        f: &[f64],
        lam0: f64,
        lambda_max: f64,
    ) -> Option<(f64, f64)> {
        let mut cache: [Option<(f64, f64, f64)>; 2] = [None, None];
        let mut eval_diff = |me: &mut Self, lam: f64| -> Option<f64> {
            let (m, q) = me.fm_ff_lam(sl, tphi_arr, f, lam)?;
            cache[1] = cache[0];
            cache[0] = Some((lam, m, q));
            Some(m - q)
        };
        let lam0 = lam0.clamp(-lambda_max, lambda_max);
        let d0 = eval_diff(self, lam0);
        let step = 0.05;
        let mut bracket = None;
        if d0 == Some(0.0) {
            bracket = Some((lam0, 0.0, lam0, 0.0));
        }
        let mut prev = [(lam0, d0), (lam0, d0)];
        let mut k = 1;
        while bracket.is_none() {
            let mut any = false;
            for (side, dir) in [(0usize, 1.0f64), (1usize, -1.0f64)] {
                let lam = lam0 + dir * step * k as f64;
                if lam.abs() > lambda_max + 1e-12 {
                    continue;
                }
                any = true;
                let d = eval_diff(self, lam);
                if let (Some(dp), Some(dn)) = (prev[side].1, d)
                    && ((dp > 0.0) != (dn > 0.0) || dn == 0.0)
                {
                    let (a, fa, b, fb) = if prev[side].0 < lam {
                        (prev[side].0, dp, lam, dn)
                    } else {
                        (lam, dn, prev[side].0, dp)
                    };
                    bracket = Some((a, fa, b, fb));
                    break;
                }
                prev[side] = (lam, d);
            }
            if !any {
                break;
            }
            k += 1;
        }
        let (a, fa, b, fb) = bracket?;
        let lam = if a == b {
            a
        } else {
            bracket_root(|l| eval_diff(self, l), a, fa, b, fb, 1e-13)?
        };
        let (m, q) = if let Some((_, m, q)) = cache.into_iter().flatten().find(|c| c.0 == lam) {
            (m, q)
        } else {
            self.fm_ff_lam(sl, tphi_arr, f, lam)?
        };
        Some((0.5 * (m + q), lam))
    }

    /// Scalar `min_d` check without allocating `Detail`.
    #[inline]
    fn check_m_alpha(
        sl: &Slices,
        tphi_arr: &[f64],
        f: Option<&[f64]>,
        fos: f64,
        lam: f64,
        m_alpha_min: f64,
    ) -> Result<f64, Reject> {
        let inv_f = 1.0 / fos;
        let mut min_d = f64::INFINITY;
        match f {
            None => {
                for i in 0..sl.n() {
                    let den = sl.cos[i] + tphi_arr[i] * inv_f * sl.sin[i];
                    if !den.is_finite() || den < m_alpha_min {
                        return Err(Reject::MAlpha);
                    }
                    if den < min_d {
                        min_d = den;
                    }
                }
            }
            Some(f_arr) => {
                for i in 0..sl.n() {
                    let s = sl.sin[i];
                    let c = sl.cos[i];
                    let m = tphi_arr[i] * inv_f;
                    let den = c + m * s - lam * f_arr[i + 1] * (s - m * c);
                    if !den.is_finite() || den < m_alpha_min {
                        return Err(Reject::MAlpha);
                    }
                    if den < min_d {
                        min_d = den;
                    }
                }
            }
        }
        Ok(min_d)
    }

    /// Zero-allocation fast solver returning `(fos, lambda)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_method_fast(
        &mut self,
        sec: &Section,
        materials: &[DomainStrength],
        sl: &Slices,
        method: Method,
        o: [f64; 2],
        lam0: f64,
        p: &EvalParams,
    ) -> Result<(f64, f64), Reject> {
        let has_hb = materials.iter().any(|m| m.is_hoek_brown());
        match method {
            Method::Bishop => {
                if !has_hb {
                    self.prepare_bishop(sl, &sl.c, &sl.tphi, o);
                    let fos = self.root_f_lam0(sl, true).ok_or(Reject::NoRoot)?;
                    Self::check_m_alpha(sl, &sl.tphi, None, fos, 0.0, p.m_alpha_min)?;
                    Ok((fos, 0.0))
                } else {
                    self.solve_lam0_hb(sec, materials, sl, o, true, p)
                }
            }
            Method::Janbu => {
                if !has_hb {
                    self.prepare_janbu(sl, &sl.c, &sl.tphi);
                    let fos = self.root_f_lam0(sl, false).ok_or(Reject::NoRoot)?;
                    Self::check_m_alpha(sl, &sl.tphi, None, fos, 0.0, p.m_alpha_min)?;
                    Ok((fos, 0.0))
                } else {
                    self.solve_lam0_hb(sec, materials, sl, o, false, p)
                }
            }
            Method::Spencer | Method::MorgensternPrice => {
                let mut f_buf = std::mem::take(&mut self.f);
                interslice_into(sl, method, &mut f_buf);
                self.prepare_geom(sl, o);
                let res = self
                    .solve_gle_with_f(sec, materials, sl, &sl.c, &sl.tphi, &f_buf, lam0, p, has_hb);
                self.f = f_buf;
                res
            }
        }
    }

    fn solve_lam0_hb(
        &mut self,
        sec: &Section,
        materials: &[DomainStrength],
        sl: &Slices,
        o: [f64; 2],
        moment: bool,
        p: &EvalParams,
    ) -> Result<(f64, f64), Reject> {
        self.c.clear();
        self.c.extend_from_slice(&sl.c);
        self.tphi.clear();
        self.tphi.extend_from_slice(&sl.tphi);
        self.prep.clear();
        for m in materials {
            self.prep
                .push(PreparedModel::new(m, sec.sliding_azimuth_deg));
        }
        let mut c_buf = std::mem::take(&mut self.c);
        let mut tphi_buf = std::mem::take(&mut self.tphi);
        let prep_buf = std::mem::take(&mut self.prep);

        if moment {
            self.prepare_bishop(sl, &c_buf, &tphi_buf, o);
        } else {
            self.prepare_janbu(sl, &c_buf, &tphi_buf);
        }

        let mut last = f64::NAN;
        let mut done = None;
        for _ in 0..100 {
            let Some(x) = self.root_f_lam0(sl, moment) else {
                self.c = c_buf;
                self.tphi = tphi_buf;
                self.prep = prep_buf;
                return Err(Reject::NoRoot);
            };
            if (x - last).abs() <= 1e-10 * x {
                done = Some(x);
                break;
            }
            last = x;
            self.fill_effective_sn_lam0(sl, x);
            fill_strengths_with_prep(
                &sl.mat,
                &sl.x,
                &sl.w,
                &sl.cos,
                &sl.u,
                &sl.alpha,
                materials,
                &prep_buf,
                Some(&self.sn),
                &mut c_buf,
                &mut tphi_buf,
            );
            if moment {
                self.update_bishop_strengths(sl, &c_buf, &tphi_buf);
            } else {
                self.prepare_janbu(sl, &c_buf, &tphi_buf);
            }
        }
        let res = match done {
            Some(fos) => Self::check_m_alpha(sl, &tphi_buf, None, fos, 0.0, p.m_alpha_min)
                .map(|_| (fos, 0.0)),
            None => Err(Reject::NoRoot),
        };
        self.c = c_buf;
        self.tphi = tphi_buf;
        self.prep = prep_buf;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_gle_with_f(
        &mut self,
        sec: &Section,
        materials: &[DomainStrength],
        sl: &Slices,
        c_init: &[f64],
        tphi_init: &[f64],
        f: &[f64],
        lam0: f64,
        p: &EvalParams,
        has_hb: bool,
    ) -> Result<(f64, f64), Reject> {
        if !has_hb {
            self.prepare_strengths_full(sl, c_init, tphi_init);
            let (fos, lam) = self
                .solve_lambda_with(sl, tphi_init, f, lam0, p.lambda_max)
                .ok_or(Reject::NoRoot)?;
            Self::check_m_alpha(sl, tphi_init, Some(f), fos, lam, p.m_alpha_min)?;
            return Ok((fos, lam));
        }

        self.c.clear();
        self.c.extend_from_slice(c_init);
        self.tphi.clear();
        self.tphi.extend_from_slice(tphi_init);
        self.prep.clear();
        for m in materials {
            self.prep
                .push(PreparedModel::new(m, sec.sliding_azimuth_deg));
        }
        let mut c_buf = std::mem::take(&mut self.c);
        let mut tphi_buf = std::mem::take(&mut self.tphi);
        let prep_buf = std::mem::take(&mut self.prep);

        self.prepare_strengths_full(sl, &c_buf, &tphi_buf);
        let mut last = f64::NAN;
        let mut done = None;
        for _ in 0..100 {
            let Some((x, l)) = self.solve_lambda_with(sl, &tphi_buf, f, lam0, p.lambda_max) else {
                self.c = c_buf;
                self.tphi = tphi_buf;
                self.prep = prep_buf;
                return Err(Reject::NoRoot);
            };
            if (x - last).abs() <= 1e-10 * x {
                done = Some((x, l));
                break;
            }
            last = x;
            self.fill_effective_sn_lam(sl, &tphi_buf, f, x, l);
            fill_strengths_with_prep(
                &sl.mat,
                &sl.x,
                &sl.w,
                &sl.cos,
                &sl.u,
                &sl.alpha,
                materials,
                &prep_buf,
                Some(&self.sn),
                &mut c_buf,
                &mut tphi_buf,
            );
            self.prepare_strengths_full(sl, &c_buf, &tphi_buf);
        }
        let res = match done {
            Some((fos, lam)) => {
                Self::check_m_alpha(sl, &tphi_buf, Some(f), fos, lam, p.m_alpha_min)
                    .map(|_| (fos, lam))
            }
            None => Err(Reject::NoRoot),
        };
        self.c = c_buf;
        self.tphi = tphi_buf;
        self.prep = prep_buf;
        res
    }

    /// Zero-allocation Morgenstern-Price solver for fixed-slice Monte Carlo.
    /// Caller must have called `prepare_geom(sl, o)` once beforehand.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_mp_fixed_geom(
        &mut self,
        sec: &Section,
        materials: &[DomainStrength],
        sl: &Slices,
        c_arr: &[f64],
        tphi_arr: &[f64],
        f: &[f64],
        lam0: f64,
        p: &EvalParams,
        has_hb: bool,
    ) -> Result<f64, Reject> {
        self.solve_gle_with_f(sec, materials, sl, c_arr, tphi_arr, f, lam0, p, has_hb)
            .map(|(fos, _)| fos)
    }
}

/// Brent's method on a sign-change bracket `a < b`.
pub fn bracket_root<G: FnMut(f64) -> Option<f64>>(
    mut g: G,
    mut a: f64,
    mut fa: f64,
    mut b: f64,
    mut fb: f64,
    xtol: f64,
) -> Option<f64> {
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..400 {
        if (fb > 0.0) == (fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * xtol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Some(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if q != 0.0 && 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = g(b)?;
    }
    Some(0.5 * (b + c))
}

const F_TOP: f64 = 20.0;
const F_BOTTOM: f64 = 0.05;

/// `F_m(lambda)` (moment) or `F_f(lambda)` (force): scans `F` downward from 20
/// on a 60-point geometric grid inside the admissible interval and refines the
/// first sign change.
pub fn root_f(sl: &Slices, f: &[f64], lam: f64, o: [f64; 2], moment: bool) -> Option<f64> {
    let mut sc = SolveScratch::default();
    if lam == 0.0 {
        if moment {
            sc.prepare_bishop(sl, &sl.c, &sl.tphi, o);
        } else {
            sc.prepare_janbu(sl, &sl.c, &sl.tphi);
        }
        sc.root_f_lam0(sl, moment)
    } else {
        sc.prepare_geom(sl, o);
        sc.prepare_strengths_full(sl, &sl.c, &sl.tphi);
        sc.root_f_lam(sl, &sl.tphi, f, lam, moment)
    }
}

/// `(F*, lambda*)` where `F_m(lambda) = F_f(lambda)`, scanning lambda outward
/// from `lam0` in steps of 0.05 to `|lambda| <= lambda_max`.
pub fn solve_lambda(
    sl: &Slices,
    f: &[f64],
    o: [f64; 2],
    lam0: f64,
    lambda_max: f64,
) -> Option<(f64, f64)> {
    let mut sc = SolveScratch::default();
    sc.prepare_geom(sl, o);
    sc.prepare_strengths_full(sl, &sl.c, &sl.tphi);
    sc.solve_lambda_with(sl, &sl.tphi, f, lam0, lambda_max)
}

/// Settings shared by every surface evaluation.
#[derive(Clone, Copy, Debug)]
pub struct EvalParams {
    pub n_slices: usize,
    pub crack: Option<(f64, f64)>,
    pub m_alpha_min: f64,
    pub lambda_max: f64,
}

/// One converged method on one surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub fos: f64,
    pub lambda: f64,
    pub min_d: f64,
    pub detail: Detail,
    pub c: Vec<f64>,
    pub tphi: Vec<f64>,
}

/// Solves one method; Hoek-Brown slices alternate between the GLE solve and
/// the Balmer tangent at the solved normal stress until `F` settles.
pub fn solve_method(
    sec: &Section,
    materials: &[DomainStrength],
    sl: &Slices,
    method: Method,
    o: [f64; 2],
    lam0: f64,
    p: &EvalParams,
) -> Result<Solution, Reject> {
    let mut sc = SolveScratch::default();
    let has_hb = materials.iter().any(|m| m.is_hoek_brown());
    let (fos, lam) = sc.solve_method_fast(sec, materials, sl, method, o, lam0, p)?;
    let (c, tphi) = if has_hb {
        (std::mem::take(&mut sc.c), std::mem::take(&mut sc.tphi))
    } else {
        (sl.c.clone(), sl.tphi.clone())
    };
    let f = if matches!(method, Method::Spencer | Method::MorgensternPrice) {
        std::mem::take(&mut sc.f)
    } else {
        interslice(sl, method)
    };
    let mut detail = Detail::default();
    march_with_ctphi(sl, &c, &tphi, &f, fos, lam, o, Some(&mut detail));
    if detail
        .d
        .iter()
        .any(|&d| !d.is_finite() || d < p.m_alpha_min)
    {
        return Err(Reject::MAlpha);
    }
    let min_d = detail.d.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(Solution {
        fos,
        lambda: lam,
        min_d,
        detail,
        c,
        tphi,
    })
}

pub(crate) fn moment_point_ref(sec: &Section, slip: SlipRef<'_>, sl: &Slices) -> [f64; 2] {
    match slip {
        SlipRef::Circle { xc, yc, .. } => [xc, yc],
        SlipRef::Polyline(_) => {
            let n = sl.n();
            let mut g_seg = 1usize;
            let mut top = f64::NEG_INFINITY;
            for i in 0..=n {
                let y = interp_cursor(&sec.ground, sl.x[i], &mut g_seg);
                if y > top {
                    top = y;
                }
            }
            [0.5 * (sl.x[0] + sl.x[n]), top + (sl.x[n] - sl.x[0])]
        }
    }
}

/// Default moment point: the circle centre, or a point above the mass.
pub fn moment_point(sec: &Section, slip: &Slip, sl: &Slices) -> [f64; 2] {
    moment_point_ref(sec, SlipRef::from_slip(slip), sl)
}

/// Every method on one surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceResult {
    pub slip: Slip,
    pub slices: Slices,
    pub moment_point: [f64; 2],
    pub mp: Solution,
    pub spencer: Solution,
    pub bishop: Option<f64>,
    pub janbu: Option<f64>,
    pub janbu_f0: f64,
}

/// Janbu's empirical correction `f0 = 1 + b1 (d/L - 1.4 (d/L)^2)` with `d/L <= 0.35`.
pub fn janbu_f0(sec: &Section, sl: &Slices) -> f64 {
    let n = sl.n();
    let a = [sl.x[0], sec.ground_y(sl.x[0])];
    let b = [sl.x[n], sec.ground_y(sl.x[n])];
    let l = (b[0] - a[0]).hypot(b[1] - a[1]);
    let d = (0..=n)
        .map(|i| ((b[0] - a[0]) * (a[1] - sl.yb[i]) - (b[1] - a[1]) * (a[0] - sl.x[i])).abs() / l)
        .fold(0.0, f64::max);
    let r = (d / l).min(0.35);
    let b1 = if sl.tphi.iter().all(|&t| t == 0.0) {
        0.69
    } else if sl.c.iter().all(|&c| c == 0.0) {
        0.31
    } else {
        0.5
    };
    1.0 + b1 * (r - 1.4 * r * r)
}

pub fn evaluate_surface(
    sec: &Section,
    slip: &Slip,
    p: &EvalParams,
    o: Option<[f64; 2]>,
) -> Result<SurfaceResult, Reject> {
    let sl = Slices::build(sec, slip, p.n_slices, p.crack)?;
    let o = o.unwrap_or_else(|| moment_point(sec, slip, &sl));
    let mp = solve_method(
        sec,
        &sec.materials,
        &sl,
        Method::MorgensternPrice,
        o,
        0.0,
        p,
    )?;
    let spencer = solve_method(sec, &sec.materials, &sl, Method::Spencer, o, mp.lambda, p)?;
    let mut fast_sc = SolveScratch::default();
    let bishop = match slip {
        Slip::Circle { xc, yc, .. } => fast_sc
            .solve_method_fast(sec, &sec.materials, &sl, Method::Bishop, [*xc, *yc], 0.0, p)
            .ok()
            .map(|(fos, _)| fos),
        Slip::Polyline(_) => None,
    };
    let janbu = fast_sc
        .solve_method_fast(sec, &sec.materials, &sl, Method::Janbu, o, 0.0, p)
        .ok()
        .map(|(fos, _)| fos);
    let mut f0_sl = sl.clone();
    f0_sl.c.clone_from(&mp.c);
    f0_sl.tphi.clone_from(&mp.tphi);
    let janbu_f0 = janbu_f0(sec, &f0_sl);
    Ok(SurfaceResult {
        slip: slip.clone(),
        slices: sl,
        moment_point: o,
        mp,
        spencer,
        bishop,
        janbu,
        janbu_f0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strength::{DomainStrength, StrengthModel};

    /// ACADS 1(a) (design doc section 5) with the face descending toward +x.
    fn facing() -> Section {
        let soil = DomainStrength::new(
            1,
            20.0,
            StrengthModel::MohrCoulomb {
                cohesion_kpa: 3.0,
                friction_deg: 19.6,
            },
            0.0,
            None,
        )
        .unwrap();
        Section::new(
            vec![[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]],
            vec![],
            vec![soil],
            None,
            90.0,
        )
        .unwrap()
    }

    fn params() -> EvalParams {
        EvalParams {
            n_slices: 50,
            crack: None,
            m_alpha_min: 0.2,
            lambda_max: 3.0,
        }
    }

    /// Fixed point of a lambda = 0 ratio, N from slice vertical balance.
    fn fixed_point(sl: &Slices, ratio: impl Fn(&[f64]) -> f64) -> f64 {
        let mut f = 1.0;
        for _ in 0..500 {
            let n: Vec<f64> = (0..sl.n())
                .map(|i| {
                    let m = sl.cos[i] + sl.sin[i] * sl.tphi[i] / f;
                    (sl.w[i] - sl.c[i] * sl.len[i] * sl.sin[i] / f) / m
                })
                .collect();
            let next = ratio(&n);
            if (next - f).abs() < 1e-14 {
                return next;
            }
            f = next;
        }
        f
    }

    #[test]
    fn lambda_zero_matches_bishop_and_janbu_ratios() {
        let sec = facing();
        let (xc, yc, r) = (38.0, 52.0, 26.0);
        let res = evaluate_surface(&sec, &Slip::Circle { xc, yc, r }, &params(), None).unwrap();
        let sl = &res.slices;
        let n = sl.n();
        for i in 0..=n {
            assert!(((sl.x[i] - xc).hypot(sl.yb[i] - yc) - r).abs() < 1e-9 * r);
        }
        let drive: f64 = (0..n).map(|i| sl.w[i] * (xc - sl.xbar[i])).sum();
        let bishop = fixed_point(sl, |nn| {
            (0..n)
                .map(|i| {
                    let arm = (-sl.sin[i] * (sl.xm[i] - xc) - sl.cos[i] * (sl.ym[i] - yc)).abs();
                    (sl.c[i] * sl.len[i] + nn[i] * sl.tphi[i]) * arm
                })
                .sum::<f64>()
                / drive
        });
        let janbu = fixed_point(sl, |nn| {
            let resist: f64 = (0..n)
                .map(|i| (sl.c[i] * sl.len[i] + nn[i] * sl.tphi[i]) * sl.cos[i])
                .sum();
            resist / (0..n).map(|i| nn[i] * sl.sin[i]).sum::<f64>()
        });
        assert!(
            (res.bishop.unwrap() - bishop).abs() <= 1e-7,
            "{:?} {bishop}",
            res.bishop
        );
        assert!(
            (res.janbu.unwrap() - janbu).abs() <= 1e-7,
            "{:?} {janbu}",
            res.janbu
        );
        // Bishop and Morgenstern-Price agree closely on circles
        assert!((res.bishop.unwrap() - res.mp.fos).abs() < 0.02);
    }

    #[test]
    fn every_slice_closes_its_force_balance() {
        let sec = facing();
        let slip = Slip::Polyline(vec![
            [22.0, 35.0],
            [30.0, 29.0],
            [40.0, 25.5],
            [48.0, 24.0],
            [56.0, 25.0],
        ]);
        let res = evaluate_surface(&sec, &slip, &params(), None).unwrap();
        let sl = &res.slices;
        for sol in [&res.mp, &res.spencer] {
            let d = &sol.detail;
            let total: f64 = sl.w.iter().sum();
            let (mut sx, mut sy) = (0.0, 0.0);
            for i in 0..sl.n() {
                let fx = d.normal[i] * sl.sin[i] - d.shear[i] * sl.cos[i];
                let fy = d.normal[i] * sl.cos[i] + d.shear[i] * sl.sin[i];
                assert!((d.e[i] - d.e[i + 1] + fx).abs() <= 1e-11 * sl.w[i]);
                assert!((d.xs[i] - d.xs[i + 1] + fy - sl.w[i]).abs() <= 1e-11 * sl.w[i]);
                sx += fx;
                sy += fy - sl.w[i];
            }
            assert!((d.e[0] - d.e[sl.n()] + sx).abs() <= 1e-7 * total);
            assert!(sy.abs() <= 1e-7 * total);
        }
        // F and lambda do not depend on the moment point
        let o = res.moment_point;
        let far =
            evaluate_surface(&sec, &slip, &params(), Some([o[0] + 25.0, o[1] + 40.0])).unwrap();
        assert!((far.mp.fos - res.mp.fos).abs() <= 1e-6);
        assert!((far.mp.lambda - res.mp.lambda).abs() <= 1e-6);
        assert!((far.spencer.fos - res.spencer.fos).abs() <= 1e-6);
    }

    #[test]
    fn avx2_bishop_and_janbu_match_scalar_and_march() {
        let soil = DomainStrength::new(
            1,
            21.5,
            StrengthModel::MohrCoulomb {
                cohesion_kpa: 12.0,
                friction_deg: 26.0,
            },
            0.15,
            None,
        )
        .unwrap();
        let sec = Section::new(
            vec![[0.0, 40.0], [25.0, 40.0], [55.0, 20.0], [85.0, 20.0]],
            vec![],
            vec![soil],
            None,
            90.0,
        )
        .unwrap();
        let slip = Slip::Circle {
            xc: 42.0,
            yc: 58.0,
            r: 36.0,
        };
        let o = [42.0, 58.0];
        // Test remainders 0, 1, 2, 3 mod 4 as well as default 50.
        for &n_slices in &[5usize, 6, 7, 8, 17, 50, 51, 52, 53] {
            for &crack in &[None, Some((3.0, 1.5))] {
                let sl = Slices::build(&sec, &slip, n_slices, crack).unwrap();
                let f0 = interslice(&sl, Method::Bishop);
                let mut sc_b = SolveScratch::default();
                sc_b.prepare_bishop(&sl, &sl.c, &sl.tphi, o);
                let mut sc_j = SolveScratch::default();
                sc_j.prepare_janbu(&sl, &sl.c, &sl.tphi);

                for &big_f in &[0.6, 1.0, 1.5, 2.75, 10.0] {
                    let inv_f = 1.0 / big_f;
                    let (e_ref, rm_ref) = march(&sl, &f0, big_f, 0.0, o, None);
                    let rm_scalar = sc_b.bishop_rm(&sl, inv_f, false);
                    let e_scalar = sc_j.janbu_e(&sl, inv_f, false);
                    let rm_tol = 1e-11 * (rm_ref.abs() + 1.0);
                    let e_tol = 1e-11 * (e_ref.abs() + 1.0);
                    assert!(
                        (rm_scalar - rm_ref).abs() <= rm_tol,
                        "bishop scalar vs march: {rm_scalar} vs {rm_ref} (n={n_slices}, F={big_f})"
                    );
                    assert!(
                        (e_scalar - e_ref).abs() <= e_tol,
                        "janbu scalar vs march: {e_scalar} vs {e_ref} (n={n_slices}, F={big_f})"
                    );
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma() {
                        let rm_avx = sc_b.bishop_rm(&sl, inv_f, true);
                        let e_avx = sc_j.janbu_e(&sl, inv_f, true);
                        assert!(
                            (rm_avx - rm_scalar).abs() <= 1e-12 * (rm_scalar.abs() + 1.0),
                            "bishop avx2 vs scalar: {rm_avx} vs {rm_scalar} (n={n_slices}, F={big_f})"
                        );
                        assert!(
                            (e_avx - e_scalar).abs() <= 1e-12 * (e_scalar.abs() + 1.0),
                            "janbu avx2 vs scalar: {e_avx} vs {e_scalar} (n={n_slices}, F={big_f})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn precomputed_lam_march_matches_reference_march() {
        let sec = facing();
        let slip = Slip::Polyline(vec![
            [22.0, 35.0],
            [30.0, 29.0],
            [40.0, 25.5],
            [48.0, 24.0],
            [56.0, 25.0],
        ]);
        let sl = Slices::build(&sec, &slip, 50, Some((2.0, 1.0))).unwrap();
        let o = moment_point(&sec, &slip, &sl);
        let f_mp = interslice(&sl, Method::MorgensternPrice);
        let mut sc = SolveScratch::default();
        sc.prepare_geom(&sl, o);
        sc.prepare_strengths_full(&sl, &sl.c, &sl.tphi);
        for &lam in &[-0.4, 0.0, 0.25, 0.7] {
            assert!(sc.prepare_lam(&sl, &sl.tphi, &f_mp, lam).is_some());
            for &big_f in &[0.8, 1.3, 3.0] {
                let (e_ref, rm_ref) = march(&sl, &f_mp, big_f, lam, o, None);
                let (e_fast, rm_fast) = sc.march_lam_both(&sl, 1.0 / big_f);
                let e_only = sc.march_lam_e(&sl, 1.0 / big_f);
                assert!((e_fast - e_ref).abs() <= 1e-11 * (e_ref.abs() + 1.0));
                assert!((rm_fast - rm_ref).abs() <= 1e-11 * (rm_ref.abs() + 1.0));
                assert!((e_only - e_fast).abs() <= 1e-12 * (e_fast.abs() + 1.0));
            }
        }
    }

    #[test]
    fn slice_scratch_reuse_and_hoek_brown_bedding_solve() {
        let mc = DomainStrength::new(
            1,
            20.0,
            StrengthModel::MohrCoulomb {
                cohesion_kpa: 10.0,
                friction_deg: 25.0,
            },
            0.0,
            None,
        )
        .unwrap();
        let hb = DomainStrength::new(
            2,
            24.0,
            StrengthModel::HoekBrown {
                sigma_ci_kpa: 30_000.0,
                gsi: 45.0,
                mi: 12.0,
                disturbance: 0.7,
            },
            0.0,
            None,
        )
        .unwrap();
        let bed = DomainStrength::new(
            3,
            22.0,
            StrengthModel::Bedding {
                dip_deg: 25.0,
                dip_dir_deg: 90.0,
                knots: vec![[0.0, 5.0, 18.0], [30.0, 15.0, 28.0], [90.0, 25.0, 34.0]],
            },
            0.0,
            None,
        )
        .unwrap();
        let sec = Section::new(
            vec![[0.0, 40.0], [25.0, 40.0], [50.0, 20.0], [80.0, 20.0]],
            vec![
                vec![[0.0, 32.0], [80.0, 30.0]],
                vec![[0.0, 24.0], [80.0, 22.0]],
            ],
            vec![mc, hb, bed],
            None,
            90.0,
        )
        .unwrap();
        let slips = [
            Slip::Circle {
                xc: 42.0,
                yc: 56.0,
                r: 34.0,
            },
            Slip::Circle {
                xc: 40.0,
                yc: 52.0,
                r: 31.0,
            },
        ];
        let ep = params();
        let mut sl_sc = SliceScratch::default();
        let mut sv_sc = SolveScratch::default();
        for slip in &slips {
            let fresh = Slices::build(&sec, slip, ep.n_slices, None).unwrap();
            let sref = SlipRef::from_slip(slip);
            let ends = sref.ends_into(&sec, &mut sl_sc.ends_xs).unwrap();
            Slices::build_with_ends_into(&sec, sref, ends, ep.n_slices, None, true, &mut sl_sc)
                .unwrap();
            assert_eq!(sl_sc.slices.n(), fresh.n());
            for i in 0..fresh.n() {
                assert!((sl_sc.slices.w[i] - fresh.w[i]).abs() <= 1e-12);
                assert!((sl_sc.slices.c[i] - fresh.c[i]).abs() <= 1e-12);
                assert!((sl_sc.slices.tphi[i] - fresh.tphi[i]).abs() <= 1e-12);
            }
            let o = moment_point(&sec, slip, &fresh);
            let full = solve_method(
                &sec,
                &sec.materials,
                &fresh,
                Method::MorgensternPrice,
                o,
                0.0,
                &ep,
            )
            .unwrap();
            let (fast_fos, fast_lam) = sv_sc
                .solve_method_fast(
                    &sec,
                    &sec.materials,
                    &sl_sc.slices,
                    Method::MorgensternPrice,
                    o,
                    0.0,
                    &ep,
                )
                .unwrap();
            assert!((fast_fos - full.fos).abs() <= 1e-12);
            assert!((fast_lam - full.lambda).abs() <= 1e-12);
        }
    }

    #[test]
    fn spencer_free_toe_boundary_is_zero_and_artesian_pore_pressure_keeps_shear_non_negative() {
        // Phreatic line sits below the crest (y = 16 vs ground 20) and rises slightly above the
        // toe (y = 12 vs ground 10), creating artesian pore pressure on the shallow toe slices.
        let mat = DomainStrength::new(
            1,
            20.0,
            StrengthModel::MohrCoulomb {
                cohesion_kpa: 5.0,
                friction_deg: 30.0,
            },
            0.0,
            Some(vec![[0.0, 16.0], [20.0, 16.0], [40.0, 12.0], [60.0, 12.0]]),
        )
        .unwrap();
        let sec = Section::new(
            vec![[0.0, 20.0], [20.0, 20.0], [40.0, 10.0], [60.0, 10.0]],
            vec![],
            vec![mat],
            None,
            90.0,
        )
        .unwrap();
        let slip = Slip::Circle {
            xc: 36.0,
            yc: 34.0,
            r: 25.0,
        };
        let ep = params();
        let sl = Slices::build(&sec, &slip, ep.n_slices, None).unwrap();
        let f_sp = interslice(&sl, Method::Spencer);
        assert_eq!(f_sp[0], 0.0);
        assert_eq!(*f_sp.last().unwrap(), 0.0);
        assert!(f_sp[1..f_sp.len() - 1].iter().all(|&v| v == 1.0));

        let eval = evaluate_surface(&sec, &slip, &ep, None).unwrap();
        // Verify at least one toe slice actually experienced artesian pore pressure (N < u * l).
        assert!(
            (0..sl.n()).any(|i| eval.mp.detail.normal[i] < sl.u[i] * sl.len[i]),
            "test slip should have an artesian toe slice"
        );
        // Mobilized shear must stay non-negative on every slice and vertical balance must close.
        assert!(eval.mp.detail.shear.iter().all(|&s| s >= -1e-12));
        for i in 0..sl.n() {
            let fy = eval.mp.detail.normal[i] * sl.cos[i] + eval.mp.detail.shear[i] * sl.sin[i];
            let dx = eval.mp.detail.xs[i] - eval.mp.detail.xs[i + 1];
            assert!(
                (dx + fy - sl.w[i]).abs() <= 1e-8 * sl.w[i].abs().max(1.0),
                "slice {i} vertical balance: {} vs {}",
                dx + fy,
                sl.w[i]
            );
        }
    }
}
