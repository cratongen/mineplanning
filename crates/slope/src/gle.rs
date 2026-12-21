use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

use crate::strength::{DomainStrength, GAMMA_W, check_polyline, invalid};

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
        match self {
            Self::Circle { xc, yc, r } => yc - (r * r - (x - xc) * (x - xc)).max(0.0).sqrt(),
            Self::Polyline(p) => interp(p, x),
        }
    }

    /// Entry and exit `x` of the slip surface.
    pub fn ends(&self, sec: &Section) -> Result<(f64, f64), Reject> {
        match self {
            Self::Polyline(p) => Ok((p[0][0], p[p.len() - 1][0])),
            Self::Circle { xc, yc, r } => {
                let g = &sec.ground;
                let tiny = 1e-9 * sec.height;
                let mut xs: Vec<f64> = Vec::new();
                let last = g.len() - 2;
                for j in 0..=last {
                    let (p, q) = (g[j], g[j + 1]);
                    let d = [q[0] - p[0], q[1] - p[1]];
                    let f = [p[0] - xc, p[1] - yc];
                    let a = d[0] * d[0] + d[1] * d[1];
                    let b = 2.0 * (f[0] * d[0] + f[1] * d[1]);
                    let c = f[0] * f[0] + f[1] * f[1] - r * r;
                    let disc = b * b - 4.0 * a * c;
                    if disc < 0.0 {
                        continue;
                    }
                    let sq = disc.sqrt();
                    for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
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

fn push_crossing(cuts: &mut Vec<f64>, p: f64, q: f64, dp: f64, dq: f64) {
    if dp * dq < 0.0 {
        cuts.push(p + dp / (dp - dq) * (q - p));
    }
}

fn add_trapezoid(area: &mut f64, xmom: &mut f64, s: f64, e: f64, ts: f64, te: f64) {
    let dx = e - s;
    *area += 0.5 * (ts + te) * dx;
    *xmom += dx * (2.0 * s * ts + s * te + e * ts + 2.0 * e * te) / 6.0;
}

fn integrate_column_spans(
    sec: &Section,
    xl: f64,
    xr: f64,
    bl: f64,
    br: f64,
    extra_x: impl Iterator<Item = f64>,
    area: &mut [f64],
    xmom: &mut [f64],
    mut on_span: impl FnMut(f64, f64, f64, f64, f64, f64, &mut Vec<f64>, &mut [f64], &mut [f64]),
) {
    area.fill(0.0);
    xmom.fill(0.0);
    let mut bp = vec![xl, xr];
    bp.extend(
        sec.ground
            .iter()
            .map(|p| p[0])
            .chain(extra_x)
            .filter(|&x| x > xl && x < xr),
    );
    bp.sort_by(f64::total_cmp);
    bp.dedup();
    let chord = |x: f64| bl + (x - xl) / (xr - xl) * (br - bl);
    let mut cuts = Vec::new();
    for w in bp.windows(2) {
        let (p, q) = (w[0], w[1]);
        if !(q > p) {
            continue;
        }
        cuts.clear();
        cuts.push(p);
        cuts.push(q);
        on_span(
            p,
            q,
            sec.ground_y(p),
            sec.ground_y(q),
            chord(p),
            chord(q),
            &mut cuts,
            area,
            xmom,
        );
    }
}

/// Exact area and x-moment of each layer in the column between the base
/// chord `(xl, bl)-(xr, br)` and the ground.
fn column(sec: &Section, xl: f64, xr: f64, bl: f64, br: f64, area: &mut [f64], xmom: &mut [f64]) {
    let nb = sec.boundaries.len();
    let mut vp = vec![0.0; nb + 2];
    let mut vq = vec![0.0; nb + 2];
    let mut sorted = vec![0.0; nb];
    let mut ts = vec![0.0; nb + 1];
    let mut te = vec![0.0; nb + 1];
    let extra = sec.boundaries.iter().flat_map(|b| b.iter().map(|p| p[0]));
    integrate_column_spans(
        sec,
        xl,
        xr,
        bl,
        br,
        extra,
        area,
        xmom,
        |p, q, gp, gq, cp, cq, cuts, area, xmom| {
            vp[0] = gp;
            vq[0] = gq;
            vp[1] = cp;
            vq[1] = cq;
            for (k, b) in sec.boundaries.iter().enumerate() {
                vp[k + 2] = interp(b, p);
                vq[k + 2] = interp(b, q);
            }
            for i in 0..vp.len() {
                for j in i + 1..vp.len() {
                    push_crossing(cuts, p, q, vp[i] - vp[j], vq[i] - vq[j]);
                }
            }
            cuts.sort_by(f64::total_cmp);
            let at = |x: f64, k: usize| vp[k] + (x - p) / (q - p) * (vq[k] - vp[k]);
            let mut thick = |x: f64, out: &mut [f64]| {
                let g = at(x, 0);
                let b = at(x, 1);
                for k in 0..nb {
                    sorted[k] = at(x, k + 2);
                }
                sorted.sort_by(|a, b| b.total_cmp(a));
                for j in 0..=nb {
                    let upper = if j == 0 { f64::INFINITY } else { sorted[j - 1] };
                    let lower = if j == nb {
                        f64::NEG_INFINITY
                    } else {
                        sorted[j]
                    };
                    out[j] = (g.min(upper) - b.max(lower)).max(0.0);
                }
            };
            for c in cuts.windows(2) {
                let (s, e) = (c[0], c[1]);
                if !(e > s) {
                    continue;
                }
                thick(s, &mut ts);
                thick(e, &mut te);
                for j in 0..=nb {
                    add_trapezoid(&mut area[j], &mut xmom[j], s, e, ts[j], te[j]);
                }
            }
        },
    );
}

/// Exact area and x-moment of each material in the column between the base
/// chord and the ground, on a block-model section grid.
fn column_grid(
    sec: &Section,
    g: &SectionGrid,
    xl: f64,
    xr: f64,
    bl: f64,
    br: f64,
    area: &mut [f64],
    xmom: &mut [f64],
) {
    let nb = g.n_bands();
    integrate_column_spans(
        sec,
        xl,
        xr,
        bl,
        br,
        g.x_breaks.iter().copied(),
        area,
        xmom,
        |p, q, gp, gq, cp, cq, cuts, area, xmom| {
            push_crossing(cuts, p, q, gp - cp, gq - cq);
            let (lo, hi) = (cp.min(cq), gp.max(gq));
            for &z in g.z_breaks.iter().filter(|&&z| z > lo && z < hi) {
                push_crossing(cuts, p, q, gp - z, gq - z);
                push_crossing(cuts, p, q, cp - z, cq - z);
            }
            cuts.sort_by(f64::total_cmp);
            let cell = g.cell(0.5 * (p + q)) * nb;
            let at = |v0: f64, v1: f64, x: f64| v0 + (x - p) / (q - p) * (v1 - v0);
            for c in cuts.windows(2) {
                let (s, e) = (c[0], c[1]);
                if !(e > s) {
                    continue;
                }
                let (gs, ge, bs, be) = (at(gp, gq, s), at(gp, gq, e), at(cp, cq, s), at(cp, cq, e));
                for band in 0..nb {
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
                    add_trapezoid(&mut area[m], &mut xmom[m], s, e, ts, te);
                }
            }
        },
    );
}

impl Slices {
    pub fn build(
        sec: &Section,
        slip: &Slip,
        n: usize,
        crack: Option<(f64, f64)>,
    ) -> Result<Self, Reject> {
        let h = sec.height;
        let (xe, xx) = slip.ends(sec)?;
        if !(xx - xe > 1e-6 * h) {
            return Err(Reject::Geometry);
        }
        let depth = |x: f64| sec.ground_y(x) - slip.base(x);
        let (x0, pw, yw, crack_x) = match crack {
            None => (xe, 0.0, 0.0, None),
            Some((zc, zw)) => {
                let m = 400;
                let mut prev = xe;
                let mut found = None;
                for k in 1..=m {
                    let x = xe + (xx - xe) * k as f64 / m as f64;
                    if depth(x) >= zc {
                        found = Some((prev, x));
                        break;
                    }
                    prev = x;
                }
                let (mut lo, mut hi) = found.ok_or(Reject::TensionCrack)?;
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if depth(mid) >= zc {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let yb = slip.base(hi);
                (hi, 0.5 * GAMMA_W * zw * zw, yb + zw / 3.0, Some(hi))
            }
        };
        let xs: Vec<f64> = (0..=n)
            .map(|i| {
                if i == n {
                    xx
                } else {
                    x0 + (xx - x0) * i as f64 / n as f64
                }
            })
            .collect();
        let yb: Vec<f64> = xs.iter().map(|&x| slip.base(x)).collect();
        let mut lowest = yb.iter().copied().fold(f64::INFINITY, f64::min);
        match slip {
            Slip::Circle { xc, yc, r } if *xc > x0 && *xc < xx => lowest = lowest.min(yc - r),
            Slip::Polyline(p) => {
                for v in p.iter().filter(|v| v[0] > x0 && v[0] < xx) {
                    lowest = lowest.min(v[1]);
                }
            }
            _ => {}
        }
        if lowest < sec.bottom_y - 1e-9 * h {
            return Err(Reject::BelowBottom);
        }
        if (1..n).any(|i| depth(xs[i]) < -1e-9 * h) {
            return Err(Reject::AboveGround);
        }
        let nm = sec.materials.len();
        let (mut area, mut xmom) = (vec![0.0; nm], vec![0.0; nm]);
        let mut out = Slices {
            x: xs.clone(),
            yb: yb.clone(),
            w: Vec::with_capacity(n),
            xbar: Vec::with_capacity(n),
            alpha: Vec::with_capacity(n),
            sin: Vec::with_capacity(n),
            cos: Vec::with_capacity(n),
            len: Vec::with_capacity(n),
            xm: Vec::with_capacity(n),
            ym: Vec::with_capacity(n),
            mat: Vec::with_capacity(n),
            u: Vec::with_capacity(n),
            c: vec![0.0; n],
            tphi: vec![0.0; n],
            pw,
            yw,
            x_entry: xe,
            crack_x,
        };
        for i in 0..n {
            let (xl, xr) = (xs[i], xs[i + 1]);
            let b = xr - xl;
            match &sec.grid {
                Some(g) => column_grid(sec, g, xl, xr, yb[i], yb[i + 1], &mut area, &mut xmom),
                None => column(sec, xl, xr, yb[i], yb[i + 1], &mut area, &mut xmom),
            }
            let mut w = 0.0;
            let mut mx = 0.0;
            for j in 0..nm {
                let g = sec.materials[j].unit_weight_kn_m3;
                w += g * area[j];
                mx += g * xmom[j];
            }
            if !(w > 0.0) {
                return Err(Reject::Geometry);
            }
            let alpha = ((yb[i] - yb[i + 1]) / b).atan();
            let xm = 0.5 * (xl + xr);
            let ym = 0.5 * (yb[i] + yb[i + 1]);
            let mat = sec.layer_at(xm, ym);
            let m = &sec.materials[mat];
            let u = match &m.piezometric {
                Some(line) => GAMMA_W * (interp(line, xm) - ym).max(0.0),
                None => m.ru * w / b,
            };
            out.w.push(w);
            out.xbar.push(mx / w);
            out.alpha.push(alpha);
            out.sin.push(alpha.sin());
            out.cos.push(alpha.cos());
            out.len.push(b.hypot(yb[i] - yb[i + 1]));
            out.xm.push(xm);
            out.ym.push(ym);
            out.mat.push(mat);
            out.u.push(u);
        }
        out.set_strengths(sec, &sec.materials, None);
        Ok(out)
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
        for i in 0..self.n() {
            let m = &materials[self.mat[i]];
            let b = self.x[i + 1] - self.x[i];
            let sn = match sigma_n {
                Some(s) => s[i],
                None => (self.w[i] * self.cos[i] * self.cos[i] / b - self.u[i]).max(0.0),
            };
            let delta = (self.alpha[i].to_degrees() - m.apparent_dip_deg(sec.sliding_azimuth_deg))
                .abs()
                .min(90.0);
            let (c, phi) = m.instantaneous(sn, delta);
            self.c[i] = c;
            self.tphi[i] = phi.tan();
        }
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
    let n = sl.n();
    let span = sl.x[n] - sl.x[0];
    (0..=n)
        .map(|i| {
            if i == 0 {
                return 0.0;
            }
            match method {
                Method::MorgensternPrice => {
                    (std::f64::consts::PI * (sl.x[i] - sl.x[0]) / span).sin()
                }
                Method::Spencer => 1.0,
                _ => 0.0,
            }
        })
        .collect()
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

/// Left-to-right slice march. Returns the end force `E_n` and the moment
/// residual about `o`. `X_{i-1}` acts upward on the left face of slice `i`.
pub fn march(
    sl: &Slices,
    f: &[f64],
    big_f: f64,
    lam: f64,
    o: [f64; 2],
    mut detail: Option<&mut Detail>,
) -> (f64, f64) {
    let mut e = sl.pw;
    let mut rm = -sl.pw * (sl.yw - o[1]);
    if let Some(d) = detail.as_deref_mut() {
        *d = Detail::default();
        d.e.push(e);
        d.xs.push(0.0);
    }
    for i in 0..sl.n() {
        let (s, c) = (sl.sin[i], sl.cos[i]);
        let m = sl.tphi[i] / big_f;
        let a = (sl.c[i] - sl.u[i] * sl.tphi[i]) * sl.len[i] / big_f;
        let (fl, fr) = (f[i], f[i + 1]);
        let den = c + m * s - lam * fr * (s - m * c);
        let nn = (sl.w[i] - a * s - lam * fl * e + lam * fr * (e - a * c)) / den;
        let ss = m * nn + a;
        e += nn * (s - m * c) - a * c;
        let fx = nn * s - ss * c;
        let fy = nn * c + ss * s;
        rm += -sl.w[i] * (sl.xbar[i] - o[0]) + (sl.xm[i] - o[0]) * fy - (sl.ym[i] - o[1]) * fx;
        if let Some(d) = detail.as_deref_mut() {
            d.normal.push(nn);
            d.shear.push(ss);
            d.e.push(e);
            d.xs.push(lam * fr * e);
            d.d.push(den);
        }
    }
    (e, rm)
}

/// Open interval of `F > 0` on which every slice denominator is positive.
/// `D_i F = A_i F + B_i` is linear in `F`, so the bound is exact.
fn admissible(sl: &Slices, f: &[f64], lam: f64) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
    for i in 0..sl.n() {
        let (s, c) = (sl.sin[i], sl.cos[i]);
        let a = c - lam * f[i + 1] * s;
        let b = sl.tphi[i] * (s + lam * f[i + 1] * c);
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

/// Regula falsi with bisection safeguards on a sign-change bracket `a < b`.
pub fn bracket_root<G: FnMut(f64) -> Option<f64>>(
    mut g: G,
    mut a: f64,
    mut fa: f64,
    mut b: f64,
    mut fb: f64,
    xtol: f64,
) -> Option<f64> {
    let mut side = 0i32;
    for _ in 0..400 {
        if fa == 0.0 {
            return Some(a);
        }
        if fb == 0.0 {
            return Some(b);
        }
        let w = b - a;
        if w <= xtol {
            return Some(0.5 * (a + b));
        }
        let mut x = b - fb * w / (fb - fa);
        if !(x > a + 0.02 * w && x < b - 0.02 * w) || side.abs() >= 2 {
            x = 0.5 * (a + b);
            side = 0;
        }
        let fx = g(x)?;
        if (fx > 0.0) == (fa > 0.0) && fx != 0.0 {
            a = x;
            fa = fx;
            side = if side > 0 { side + 1 } else { 1 };
        } else {
            b = x;
            fb = fx;
            side = if side < 0 { side - 1 } else { -1 };
        }
    }
    Some(0.5 * (a + b))
}

const F_TOP: f64 = 20.0;
const F_BOTTOM: f64 = 0.05;

/// `F_m(lambda)` (moment) or `F_f(lambda)` (force): scans `F` downward from 20
/// on a 60-point geometric grid inside the admissible interval and refines the
/// first sign change.
pub fn root_f(sl: &Slices, f: &[f64], lam: f64, o: [f64; 2], moment: bool) -> Option<f64> {
    let (lo, hi) = admissible(sl, f, lam)?;
    let top = F_TOP.min(hi * (1.0 - 1e-9));
    let bot = F_BOTTOM.max(lo * (1.0 + 1e-9));
    if !(top > bot) {
        return None;
    }
    let resid = |x: f64| {
        let (e, r) = march(sl, f, x, lam, o, None);
        if moment { r } else { e }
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
        return Some(top);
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
            let r = |x: f64| Some(resid(x));
            return bracket_root(r, fb, rb, fa, ra, 1e-14 * fa);
        }
        if fb <= bot {
            return None;
        }
        fa = fb;
        ra = rb;
        grid /= ratio;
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
    let fm_ff = |lam: f64| -> Option<(f64, f64)> {
        Some((root_f(sl, f, lam, o, true)?, root_f(sl, f, lam, o, false)?))
    };
    let diff = |lam: f64| fm_ff(lam).map(|(m, q)| m - q);
    let lam0 = lam0.clamp(-lambda_max, lambda_max);
    let d0 = diff(lam0);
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
            let d = diff(lam);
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
        bracket_root(diff, a, fa, b, fb, 1e-13)?
    };
    let (m, q) = fm_ff(lam)?;
    Some((0.5 * (m + q), lam))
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
    let f = interslice(sl, method);
    let once = |work: &Slices| -> Option<(f64, f64)> {
        match method {
            Method::Bishop => root_f(work, &f, 0.0, o, true).map(|x| (x, 0.0)),
            Method::Janbu => root_f(work, &f, 0.0, o, false).map(|x| (x, 0.0)),
            _ => solve_lambda(work, &f, o, lam0, p.lambda_max),
        }
    };
    let mut work = sl.clone();
    let mut detail = Detail::default();
    let (fos, lam) = if !materials.iter().any(|m| m.is_hoek_brown()) {
        once(&work).ok_or(Reject::NoRoot)?
    } else {
        let mut last = f64::NAN;
        let mut done = None;
        for _ in 0..100 {
            let (x, l) = once(&work).ok_or(Reject::NoRoot)?;
            if (x - last).abs() <= 1e-10 * x {
                done = Some((x, l));
                break;
            }
            last = x;
            march(&work, &f, x, l, o, Some(&mut detail));
            let sn: Vec<f64> = (0..work.n())
                .map(|i| (detail.normal[i] / work.len[i] - work.u[i]).max(0.0))
                .collect();
            work.set_strengths(sec, materials, Some(&sn));
        }
        done.ok_or(Reject::NoRoot)?
    };
    march(&work, &f, fos, lam, o, Some(&mut detail));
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
        c: work.c,
        tphi: work.tphi,
    })
}

/// Default moment point: the circle centre, or a point above the mass.
pub fn moment_point(sec: &Section, slip: &Slip, sl: &Slices) -> [f64; 2] {
    match slip {
        Slip::Circle { xc, yc, .. } => [*xc, *yc],
        Slip::Polyline(_) => {
            let n = sl.n();
            let top = (0..=n)
                .map(|i| sec.ground_y(sl.x[i]))
                .fold(f64::NEG_INFINITY, f64::max);
            [0.5 * (sl.x[0] + sl.x[n]), top + (sl.x[n] - sl.x[0])]
        }
    }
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
    let bishop = match slip {
        Slip::Circle { xc, yc, .. } => {
            solve_method(sec, &sec.materials, &sl, Method::Bishop, [*xc, *yc], 0.0, p)
                .ok()
                .map(|s| s.fos)
        }
        Slip::Polyline(_) => None,
    };
    let janbu = solve_method(sec, &sec.materials, &sl, Method::Janbu, o, 0.0, p)
        .ok()
        .map(|s| s.fos);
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
}
