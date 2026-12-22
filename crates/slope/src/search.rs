use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, Column, MineplanningError, Severity, SlopeSectorTable, Table, ValidationFinding,
    ValidationReport,
};
use mineplanning_design::pit_design::BenchString;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gle::{
    EvalParams, Method, Section, SliceScratch, Slices, Slip, SlipRef, SolveScratch, SurfaceResult,
    evaluate_surface, moment_point_ref,
};
use crate::montecarlo::{StrengthUncertainty, run_monte_carlo};
use crate::section::{Ground, block_section_grid, cut_slope_sections, project_surface};
use crate::strength::{DomainStrength, StrengthModel, check_into_result, invalid};
use mineplanning_design::topo::Topography;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchMode {
    EntryExit,
    GridRadius,
}

impl SearchMode {
    pub fn parse(text: &str) -> Result<Self, MineplanningError> {
        match text {
            "entry_exit" => Ok(Self::EntryExit),
            "grid_radius" => Ok(Self::GridRadius),
            other => Err(invalid(format!(
                "search_mode {other:?} is not entry_exit or grid_radius"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EntryExit => "entry_exit",
            Self::GridRadius => "grid_radius",
        }
    }
}

/// Slice count, search, tension crack, and Monte Carlo settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeCheckParams {
    pub n_slices: usize,
    pub section_spacing_m: f64,
    pub search_mode: SearchMode,
    pub search_counts: [usize; 3],
    pub non_circular: bool,
    pub m_alpha_min: f64,
    pub fos_tol: f64,
    pub lambda_max: f64,
    pub tension_crack_depth_m: Option<f64>,
    pub tension_crack_water_m: f64,
    pub mc_n0: usize,
    pub mc_n_max: usize,
    pub mc_cov_target: f64,
    pub seed: u64,
    /// Re-search the critical slip surface in every Monte Carlo trial.
    #[serde(default)]
    pub research: bool,
}

impl Default for SlopeCheckParams {
    fn default() -> Self {
        Self {
            n_slices: 50,
            section_spacing_m: 100.0,
            search_mode: SearchMode::EntryExit,
            search_counts: [20, 20, 10],
            non_circular: true,
            m_alpha_min: 0.2,
            fos_tol: 1e-4,
            lambda_max: 3.0,
            tension_crack_depth_m: None,
            tension_crack_water_m: 0.0,
            mc_n0: 2000,
            mc_n_max: 100_000,
            mc_cov_target: 0.10,
            seed: 42,
            research: false,
        }
    }
}

impl SlopeCheckParams {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        if !(5..=100_000).contains(&self.n_slices) {
            return Err(invalid("n_slices must lie in [5, 100000]"));
        }
        if !(self.section_spacing_m > 0.0 && self.section_spacing_m.is_finite()) {
            return Err(invalid("section_spacing_m must be positive"));
        }
        if self.search_counts.contains(&0) {
            return Err(invalid("every search count must be at least 1"));
        }
        if !(0.0..1.0).contains(&self.m_alpha_min) {
            return Err(invalid("m_alpha_min must lie in [0, 1)"));
        }
        if !(self.fos_tol > 0.0 && self.fos_tol.is_finite()) {
            return Err(invalid("fos_tol must be positive"));
        }
        if !(self.lambda_max > 0.0 && self.lambda_max.is_finite()) {
            return Err(invalid("lambda_max must be positive"));
        }
        match self.tension_crack_depth_m {
            Some(d) => {
                if !(d > 0.0 && d.is_finite()) {
                    return Err(invalid("tension_crack_depth_m must be positive"));
                }
                if !(0.0..=d).contains(&self.tension_crack_water_m) {
                    return Err(invalid(
                        "tension_crack_water_m must lie between 0 and the crack depth",
                    ));
                }
            }
            None => {
                if self.tension_crack_water_m != 0.0 {
                    return Err(invalid(
                        "tension_crack_water_m needs a declared tension_crack_depth_m",
                    ));
                }
            }
        }
        if self.mc_n0 == 0 || self.mc_n_max < self.mc_n0 {
            return Err(invalid("Monte Carlo needs 1 <= mc_n0 <= mc_n_max"));
        }
        if !(self.mc_cov_target > 0.0 && self.mc_cov_target.is_finite()) {
            return Err(invalid("mc_cov_target must be positive"));
        }
        Ok(())
    }

    pub fn eval(&self) -> EvalParams {
        EvalParams {
            n_slices: self.n_slices,
            crack: self
                .tension_crack_depth_m
                .map(|d| (d, self.tension_crack_water_m)),
            m_alpha_min: self.m_alpha_min,
            lambda_max: self.lambda_max,
        }
    }
}

/// Where trial surfaces may enter and exit, and the slope they test.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Window {
    pub overall: bool,
    pub x_lo: f64,
    pub x_hi: f64,
    pub x_top: f64,
    pub y_top: f64,
    pub x_toe: f64,
    pub y_toe: f64,
}

impl Window {
    /// The whole section: crest at the end of the top plateau, toe at the
    /// start of the bottom flat.
    pub fn overall(sec: &Section) -> Self {
        let g = &sec.ground;
        let eps = 1e-9 * sec.height;
        let ymax = g.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let ymin = g.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let first_drop = g.iter().position(|p| p[1] < ymax - eps).unwrap_or(1);
        let last_high = g
            .iter()
            .rposition(|p| p[1] > ymin + eps)
            .unwrap_or(g.len() - 2);
        let top = g[first_drop.saturating_sub(1)];
        let toe = g[(last_high + 1).min(g.len() - 1)];
        let (x0, x1) = sec.x_range();
        Self {
            overall: true,
            x_lo: x0,
            x_hi: x1,
            x_top: top[0],
            y_top: top[1],
            x_toe: toe[0],
            y_toe: toe[1],
        }
    }

    fn h(&self) -> f64 {
        self.y_top - self.y_toe
    }
}

fn lin(a: f64, b: f64, n: usize, k: usize) -> f64 {
    if n == 1 {
        0.5 * (a + b)
    } else {
        a + (b - a) * k as f64 / (n - 1) as f64
    }
}

/// Trial circles `[xc, yc, r]` of the initial search.
pub fn candidates(sec: &Section, win: &Window, p: &SlopeCheckParams) -> Vec<[f64; 3]> {
    let h = win.h();
    let l = (win.x_toe - win.x_top).max(0.1 * h);
    let [n1, n2, n3] = p.search_counts;
    let mut out = Vec::with_capacity(n1 * n2 * n3);
    match p.search_mode {
        SearchMode::EntryExit => {
            let (e0, e1) = ((win.x_top - h).max(win.x_lo), win.x_top + 0.3 * l);
            let (x0, x1) = (win.x_top + 0.3 * l, (win.x_toe + 0.75 * h).min(win.x_hi));
            for i in 0..n1 {
                let xe = lin(e0, e1, n1, i);
                for j in 0..n2 {
                    let xx = lin(x0, x1, n2, j);
                    if !(xx > xe + 0.05 * h) {
                        continue;
                    }
                    let pe = [xe, sec.ground_y(xe)];
                    let px = [xx, sec.ground_y(xx)];
                    let d = [px[0] - pe[0], px[1] - pe[1]];
                    let c = d[0].hypot(d[1]);
                    let t = [d[0] / c, d[1] / c];
                    let nrm = if t[0] >= 0.0 {
                        [-t[1], t[0]]
                    } else {
                        [t[1], -t[0]]
                    };
                    let mid = [0.5 * (pe[0] + px[0]), 0.5 * (pe[1] + px[1])];
                    for k in 0..n3 {
                        let ratio = if n3 == 1 {
                            0.15
                        } else {
                            0.02 * (0.45f64 / 0.02).powf(k as f64 / (n3 - 1) as f64)
                        };
                        let s = ratio * c;
                        let r = (0.25 * c * c + s * s) / (2.0 * s);
                        out.push([mid[0] + nrm[0] * (r - s), mid[1] + nrm[1] * (r - s), r]);
                    }
                }
            }
        }
        SearchMode::GridRadius => {
            let (cx0, cx1) = (win.x_top - 0.25 * (l + h), win.x_toe + 0.25 * h);
            let (cy0, cy1) = (win.y_top + 0.1 * h, win.y_top + 2.5 * h);
            let (t0, t1) = ((win.y_toe - h).max(sec.bottom_y), win.y_top - 0.1 * h);
            for i in 0..n1 {
                let xc = lin(cx0, cx1, n1, i);
                for j in 0..n2 {
                    let yc = lin(cy0, cy1, n2, j);
                    for k in 0..n3 {
                        out.push([xc, yc, yc - lin(t0, t1, n3, k)]);
                    }
                }
            }
        }
    }
    out
}

fn circle_ref(c: &[f64]) -> Option<SlipRef<'static>> {
    (c.iter().all(|v| v.is_finite()) && c[2] > 0.0).then_some(SlipRef::Circle {
        xc: c[0],
        yc: c[1],
        r: c[2],
    })
}

fn circle(c: &[f64]) -> Option<Slip> {
    (c.iter().all(|v| v.is_finite()) && c[2] > 0.0).then(|| Slip::Circle {
        xc: c[0],
        yc: c[1],
        r: c[2],
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_in_window_scratch(
    sec: &Section,
    win: &Window,
    slip: SlipRef<'_>,
    method: Method,
    ep: &EvalParams,
    lam0: f64,
    sl_sc: &mut SliceScratch,
    sv_sc: &mut SolveScratch,
) -> Result<(f64, f64), crate::gle::Reject> {
    let ends = slip.ends_into(sec, &mut sl_sc.ends_xs)?;
    let tiny = 1e-9 * sec.height;
    if ends.0 < win.x_lo - tiny || ends.1 > win.x_hi + tiny {
        return Err(crate::gle::Reject::Geometry);
    }
    Slices::build_with_ends_into(sec, slip, ends, ep.n_slices, ep.crack, false, sl_sc)?;
    let o = moment_point_ref(sec, slip, &sl_sc.slices);
    sv_sc.solve_method_fast(sec, &sec.materials, &sl_sc.slices, method, o, lam0, ep)
}

fn bishop_scratch(
    sec: &Section,
    win: &Window,
    c: &[f64],
    ep: &EvalParams,
    sl_sc: &mut SliceScratch,
    sv_sc: &mut SolveScratch,
) -> Result<f64, crate::gle::Reject> {
    let slip = circle_ref(c).ok_or(crate::gle::Reject::Geometry)?;
    eval_in_window_scratch(sec, win, slip, Method::Bishop, ep, 0.0, sl_sc, sv_sc).map(|(f, _)| f)
}

/// Compass search. Halves the step when no axis move improves; stops below
/// `step_min`, after `max_eval` evaluations, or once a step level gains less
/// than `tol` after the step has been halved twice.
fn compass(
    f: &mut impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    step0: f64,
    step_min: f64,
    tol: f64,
    max_eval: usize,
) -> (Vec<f64>, f64) {
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    let mut evals = 1;
    let mut step = step0;
    let mut halvings = 0;
    let mut level_start = fx;
    while step >= step_min && evals < max_eval {
        let mut improved = false;
        'axes: for d in 0..x.len() {
            let orig = x[d];
            for sgn in [1.0, -1.0] {
                x[d] = orig + sgn * step;
                let ft = f(&x);
                evals += 1;
                if ft < fx - 1e-12 {
                    fx = ft;
                    improved = true;
                    break 'axes;
                }
            }
            x[d] = orig;
        }
        if !improved {
            if halvings >= 2 && level_start - fx < tol {
                break;
            }
            step *= 0.5;
            halvings += 1;
            level_start = fx;
        }
    }
    (x, fx)
}

const N_VERTS: usize = 12;

/// Fills a 12-vertex concave-up polyline with its ends on the ground into `pts`,
/// returning `true` if feasible.
fn polyline_into(
    sec: &Section,
    ends: (f64, f64),
    base0: &[f64; N_VERTS],
    v: &[f64],
    pts: &mut [[f64; 2]; N_VERTS],
) -> bool {
    let (xe, xx) = (ends.0 + v[0], ends.1 + v[1]);
    if !(xx > xe) {
        return false;
    }
    let h = sec.height;
    let mut g_seg = 1usize;
    let span = xx - xe;
    let inv_nm1 = 1.0 / (N_VERTS - 1) as f64;
    for j in 0..N_VERTS {
        let x = xe + span * j as f64 * inv_nm1;
        let gy = crate::gle::interp_cursor(&sec.ground, x, &mut g_seg);
        let y = if j == 0 || j == N_VERTS - 1 {
            gy
        } else {
            let y = base0[j] + v[j + 1];
            if !(y < gy) {
                return false;
            }
            y
        };
        pts[j] = [x, y];
    }
    if (1..N_VERTS - 1).any(|j| pts[j - 1][1] - 2.0 * pts[j][1] + pts[j + 1][1] < -1e-9 * h) {
        return false;
    }
    true
}

/// Critical surface of one window: circular search ranked by Bishop, top 10
/// distinct circles refined, Morgenstern-Price refinement, then an optional
/// 12-vertex non-circular refinement.
pub fn search_section(
    sec: &Section,
    win: &Window,
    p: &SlopeCheckParams,
) -> Result<(SurfaceResult, Option<f64>, BTreeMap<String, u64>), MineplanningError> {
    let ep = p.eval();
    let h = win.h().max(1e-9 * sec.height);
    let cands = candidates(sec, win, p);
    let res: Vec<Result<f64, crate::gle::Reject>> = cands
        .par_iter()
        .map_init(
            || (SliceScratch::default(), SolveScratch::default()),
            |(sl_sc, sv_sc), c| bishop_scratch(sec, win, c, &ep, sl_sc, sv_sc),
        )
        .collect();
    let mut rejected = BTreeMap::new();
    for r in &res {
        if let Err(e) = r {
            *rejected.entry(e.as_str().to_string()).or_insert(0u64) += 1;
        }
    }
    let mut order: Vec<usize> = (0..res.len()).filter(|&i| res[i].is_ok()).collect();
    let val = |i: usize| *res[i].as_ref().unwrap();
    order.sort_by(|&a, &b| val(a).total_cmp(&val(b)).then(a.cmp(&b)));
    let mut top: Vec<[f64; 3]> = Vec::new();
    for &i in &order {
        let c = cands[i];
        if top
            .iter()
            .all(|t| (0..3).any(|k| (t[k] - c[k]).abs() > 0.05 * h))
        {
            top.push(c);
            if top.len() == 10 {
                break;
            }
        }
    }
    if top.is_empty() {
        return Err(MineplanningError::SolverError {
            solver: "slope search",
            message: format!(
                "no admissible circular slip surface among {} trials (rejected: {rejected:?})",
                cands.len()
            ),
        });
    }
    let refined: Vec<(Vec<f64>, f64)> = top
        .par_iter()
        .map_init(
            || (SliceScratch::default(), SolveScratch::default()),
            |(sl_sc, sv_sc), c| {
                let mut f = |v: &[f64]| {
                    bishop_scratch(sec, win, v, &ep, sl_sc, sv_sc).unwrap_or(f64::INFINITY)
                };
                compass(&mut f, c, 0.05 * h, 1e-3 * h, p.fos_tol, 400)
            },
        )
        .collect();
    let bishop_min = refined.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
    let mp_vals: Vec<Option<(f64, f64)>> = refined
        .par_iter()
        .map_init(
            || (SliceScratch::default(), SolveScratch::default()),
            |(sl_sc, sv_sc), (c, _)| {
                eval_in_window_scratch(
                    sec,
                    win,
                    circle_ref(c)?,
                    Method::MorgensternPrice,
                    &ep,
                    0.0,
                    sl_sc,
                    sv_sc,
                )
                .ok()
            },
        )
        .collect();
    let best = (0..mp_vals.len())
        .filter(|&i| mp_vals[i].is_some())
        .min_by(|&a, &b| {
            mp_vals[a]
                .unwrap()
                .0
                .total_cmp(&mp_vals[b].unwrap().0)
                .then(a.cmp(&b))
        })
        .ok_or_else(|| MineplanningError::SolverError {
            solver: "slope search",
            message: "no refined circle has an admissible Morgenstern-Price solution".into(),
        })?;
    let mut lam = mp_vals[best].unwrap().1;
    let mut sl_sc = SliceScratch::default();
    let mut sv_sc = SolveScratch::default();
    let (c_best, f_best) = {
        let mut f_mp = |v: &[f64]| match circle_ref(v) {
            Some(slip) => match eval_in_window_scratch(
                sec,
                win,
                slip,
                Method::MorgensternPrice,
                &ep,
                lam,
                &mut sl_sc,
                &mut sv_sc,
            ) {
                Ok((x, l)) => {
                    lam = l;
                    x
                }
                Err(_) => f64::INFINITY,
            },
            None => f64::INFINITY,
        };
        compass(
            &mut f_mp,
            &refined[best].0,
            0.01 * h,
            5e-4 * h,
            p.fos_tol,
            200,
        )
    };
    let mut crit = circle(&c_best).expect("finite refined circle");
    if p.non_circular {
        let ends = SlipRef::from_slip(&crit)
            .ends_into(sec, &mut sl_sc.ends_xs)
            .map_err(|r| MineplanningError::SolverError {
                solver: "slope search",
                message: format!("critical circle lost its ends ({})", r.as_str()),
            })?;
        let mut base0 = [0.0; N_VERTS];
        for (j, slot) in base0.iter_mut().enumerate() {
            *slot = crit.base(ends.0 + (ends.1 - ends.0) * j as f64 / (N_VERTS - 1) as f64);
        }
        let mut pts = [[0.0; 2]; N_VERTS];
        let (v, f_nc) = {
            let mut f_poly = |v: &[f64]| {
                if !polyline_into(sec, ends, &base0, v, &mut pts) {
                    return f64::INFINITY;
                }
                match eval_in_window_scratch(
                    sec,
                    win,
                    SlipRef::Polyline(&pts),
                    Method::MorgensternPrice,
                    &ep,
                    lam,
                    &mut sl_sc,
                    &mut sv_sc,
                ) {
                    Ok((x, l)) => {
                        lam = l;
                        x
                    }
                    Err(_) => f64::INFINITY,
                }
            };
            compass(
                &mut f_poly,
                &[0.0; N_VERTS],
                0.02 * h,
                1e-3 * h,
                p.fos_tol,
                600,
            )
        };
        if f_nc < f_best - 1e-12 {
            assert!(
                polyline_into(sec, ends, &base0, &v, &mut pts),
                "feasible refined polyline"
            );
            crit = Slip::Polyline(pts.to_vec());
        }
    }
    let sr =
        evaluate_surface(sec, &crit, &ep, None).map_err(|r| MineplanningError::SolverError {
            solver: "slope search",
            message: format!("critical surface failed its final solve ({})", r.as_str()),
        })?;
    Ok((sr, bishop_min.is_finite().then_some(bishop_min), rejected))
}

/// Per-slice forces of the Morgenstern-Price solution, in the solve frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SliceTable {
    pub x_left: Vec<f64>,
    pub x_right: Vec<f64>,
    pub y_base_left: Vec<f64>,
    pub y_base_right: Vec<f64>,
    pub weight_kn: Vec<f64>,
    pub x_weight: Vec<f64>,
    pub alpha_deg: Vec<f64>,
    pub base_length_m: Vec<f64>,
    pub pore_pressure_kpa: Vec<f64>,
    pub cohesion_kpa: Vec<f64>,
    pub friction_deg: Vec<f64>,
    pub normal_kn: Vec<f64>,
    pub shear_kn: Vec<f64>,
    pub e_left_kn: Vec<f64>,
    pub e_right_kn: Vec<f64>,
    pub x_left_kn: Vec<f64>,
    pub x_right_kn: Vec<f64>,
    pub domain: Vec<i32>,
}

impl SliceTable {
    pub fn to_table(&self) -> Table {
        let mut table = Table::new(vec![
            Column::f64("x_left", Some("m"), self.x_left.clone()),
            Column::f64("x_right", Some("m"), self.x_right.clone()),
            Column::f64("y_base_left", Some("m"), self.y_base_left.clone()),
            Column::f64("y_base_right", Some("m"), self.y_base_right.clone()),
            Column::f64("weight_kn", Some("kN/m"), self.weight_kn.clone()),
            Column::f64("x_weight", Some("m"), self.x_weight.clone()),
            Column::f64("alpha_deg", Some("deg"), self.alpha_deg.clone()),
            Column::f64("base_length_m", Some("m"), self.base_length_m.clone()),
            Column::f64(
                "pore_pressure_kpa",
                Some("kPa"),
                self.pore_pressure_kpa.clone(),
            ),
            Column::f64("cohesion_kpa", Some("kPa"), self.cohesion_kpa.clone()),
            Column::f64("friction_deg", Some("deg"), self.friction_deg.clone()),
            Column::f64("normal_kn", Some("kN/m"), self.normal_kn.clone()),
            Column::f64("shear_kn", Some("kN/m"), self.shear_kn.clone()),
            Column::f64("e_left_kn", Some("kN/m"), self.e_left_kn.clone()),
            Column::f64("e_right_kn", Some("kN/m"), self.e_right_kn.clone()),
            Column::f64("x_left_kn", Some("kN/m"), self.x_left_kn.clone()),
            Column::f64("x_right_kn", Some("kN/m"), self.x_right_kn.clone()),
            Column::i32("domain", self.domain.clone()),
        ]);
        table.length_unit = Some("m".into());
        table
    }
}

/// Critical surface and factors of safety of one section window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionSlopeResult {
    pub section: i32,
    pub sector: i32,
    pub domain: i32,
    pub overall: bool,
    pub azimuth_deg: Option<f64>,
    pub mirrored: bool,
    pub x_sum: f64,
    pub profile_xy: Vec<[f64; 2]>,
    pub critical_slip_xy: Vec<[f64; 2]>,
    pub circle: Option<[f64; 3]>,
    pub moment_point: [f64; 2],
    pub fos_morgenstern_price: f64,
    pub lambda_morgenstern_price: f64,
    pub fos_spencer: f64,
    pub lambda_spencer: f64,
    pub fos_bishop: Option<f64>,
    pub fos_bishop_surface: Option<f64>,
    pub fos_janbu_uncorrected: Option<f64>,
    pub janbu_f0: f64,
    pub min_m_alpha: f64,
    pub tension_crack_x: Option<f64>,
    pub water_thrust_kn: f64,
    pub slices: SliceTable,
    pub rejected_counts: BTreeMap<String, u64>,
    pub pof: Option<f64>,
    pub pof_is_upper_bound: bool,
    pub reliability_index: Option<f64>,
    pub mc_samples: u64,
    pub findings: Vec<ValidationFinding>,
}

impl SectionSlopeResult {
    pub fn fos_janbu_corrected(&self) -> Option<f64> {
        self.fos_janbu_uncorrected.map(|f| f * self.janbu_f0)
    }

    /// Builds the result from a solved surface; `profile` is the input profile.
    pub fn from_surface(
        sec: &Section,
        profile: &[[f64; 2]],
        sr: &SurfaceResult,
        bishop_min: Option<f64>,
        rejected: BTreeMap<String, u64>,
    ) -> Self {
        let sl = &sr.slices;
        let n = sl.n();
        let d = &sr.mp.detail;
        let mut slip: Vec<[f64; 2]> = Vec::with_capacity(n + 2);
        if let Some(xc) = sl.crack_x {
            slip.push([xc, sec.ground_y(xc)]);
        }
        slip.extend((0..=n).map(|i| [sl.x[i], sl.yb[i]]));
        let mut slip: Vec<[f64; 2]> = slip.iter().map(|p| [sec.input_x(p[0]), p[1]]).collect();
        if sec.mirrored {
            slip.reverse();
        }
        let slices = SliceTable {
            x_left: sl.x[..n].to_vec(),
            x_right: sl.x[1..].to_vec(),
            y_base_left: sl.yb[..n].to_vec(),
            y_base_right: sl.yb[1..].to_vec(),
            weight_kn: sl.w.clone(),
            x_weight: sl.xbar.clone(),
            alpha_deg: sl.alpha.iter().map(|a| a.to_degrees()).collect(),
            base_length_m: sl.len.clone(),
            pore_pressure_kpa: sl.u.clone(),
            cohesion_kpa: sr.mp.c.clone(),
            friction_deg: sr.mp.tphi.iter().map(|t| t.atan().to_degrees()).collect(),
            normal_kn: d.normal.clone(),
            shear_kn: d.shear.clone(),
            e_left_kn: d.e[..n].to_vec(),
            e_right_kn: d.e[1..].to_vec(),
            x_left_kn: d.xs[..n].to_vec(),
            x_right_kn: d.xs[1..].to_vec(),
            domain: sl.mat.iter().map(|&m| sec.materials[m].domain).collect(),
        };
        let circle = match sr.slip {
            Slip::Circle { xc, yc, r } => Some([sec.input_x(xc), yc, r]),
            Slip::Polyline(_) => None,
        };
        Self {
            section: -1,
            sector: -1,
            domain: sec.materials[0].domain,
            overall: true,
            azimuth_deg: None,
            mirrored: sec.mirrored,
            x_sum: sec.x_sum,
            profile_xy: profile.to_vec(),
            critical_slip_xy: slip,
            circle,
            moment_point: sr.moment_point,
            fos_morgenstern_price: sr.mp.fos,
            lambda_morgenstern_price: sr.mp.lambda,
            fos_spencer: sr.spencer.fos,
            lambda_spencer: sr.spencer.lambda,
            fos_bishop: bishop_min.or(sr.bishop),
            fos_bishop_surface: sr.bishop,
            fos_janbu_uncorrected: sr.janbu,
            janbu_f0: sr.janbu_f0,
            min_m_alpha: sr.mp.min_d,
            tension_crack_x: sl.crack_x.map(|x| sec.input_x(x)),
            water_thrust_kn: sl.pw,
            slices,
            rejected_counts: rejected,
            pof: None,
            pof_is_upper_bound: false,
            reliability_index: None,
            mc_samples: 0,
            findings: tension_finding(sec, sr).into_iter().collect(),
        }
    }
}

/// Advisory warning when the Morgenstern-Price solution has interslice
/// tension (`E < 0` on an inner slice boundary) or tension at a slice base
/// (`N - u l < 0`). Names the slices and quotes the Rankine crack depth
/// `z_c = (2 c' / gamma) tan(45 deg + phi' / 2)` of the entry slice, where a
/// declared crack would start. The surface is left as it is.
fn tension_finding(sec: &Section, sr: &SurfaceResult) -> Option<ValidationFinding> {
    let (sl, d) = (&sr.slices, &sr.mp.detail);
    let n = sl.n();
    // e[0] is the crack water thrust and e[n] the closing residual, so only
    // the inner boundaries 1..n carry an interslice force to judge.
    let inner_tension = |k: usize| k > 0 && k < n && d.e[k] < 0.0;
    let hit: Vec<usize> = (0..n)
        .filter(|&i| {
            inner_tension(i) || inner_tension(i + 1) || d.normal[i] - sl.u[i] * sl.len[i] < 0.0
        })
        .collect();
    if hit.is_empty() {
        return None;
    }
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &i in &hit {
        match ranges.last_mut() {
            Some(r) if r.1 + 1 == i => r.1 = i,
            _ => ranges.push((i, i)),
        }
    }
    let ranges = ranges
        .iter()
        .map(|&(a, b)| {
            if a == b {
                a.to_string()
            } else {
                format!("{a} to {b}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let m = &sec.materials[sl.mat[0]];
    let (c, phi) = (sr.mp.c[0], sr.mp.tphi[0].atan());
    let zc = 2.0 * c / m.unit_weight_kn_m3 * (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan();
    Some(finding(
        Severity::Warning,
        format!(
            "tension on the critical surface (E < 0 or N - u l < 0) in slices {ranges} of {n} \
             (slice_table rows from 0); no crack is inserted. The Rankine depth \
             z_c = (2 c' / gamma) tan(45 + phi' / 2) at the entry slice (domain {}, c' {c:.2} kPa, \
             phi' {:.2} deg, gamma {:.2} kN/m3) is {zc:.3} m; enter it as tension_crack_depth_m \
             to model the crack",
            m.domain,
            phi.to_degrees(),
            m.unit_weight_kn_m3
        ),
    ))
}

/// Acceptance criterion the caller states for one scale.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeAcceptance {
    pub overall: bool,
    pub fos_min: f64,
    pub pof_max: f64,
    pub source: String,
}

impl SlopeAcceptance {
    pub fn new(
        overall: bool,
        fos_min: f64,
        pof_max: f64,
        source: String,
    ) -> Result<Self, MineplanningError> {
        check_into_result(
            Self {
                overall,
                fos_min,
                pof_max,
                source,
            },
            Self::check,
        )
    }

    /// Appends every input error of this criterion to `report` instead of
    /// stopping at the first.
    pub fn check(&self, report: &mut ValidationReport) {
        let scale = scale_name(self.overall);
        if !(self.fos_min > 0.0 && self.fos_min.is_finite()) {
            report.push_error(format!("{scale} acceptance: fos_min must be positive"));
        }
        if !(0.0..=1.0).contains(&self.pof_max) {
            report.push_error(format!("{scale} acceptance: pof_max must lie in [0, 1]"));
        }
        if self.source.trim().is_empty() {
            report.push_error(format!(
                "{scale} acceptance: source must name the project reference"
            ));
        }
    }
}

/// Every input error of a slope check in one report: each strength,
/// uncertainty, and acceptance row, each domain in `sector_domains` with no
/// strength, and each uncertainty on a domain whose strength is not
/// Mohr-Coulomb. Nothing stops at the first error.
pub fn validate_slope_inputs(
    sector_domains: &[i32],
    strengths: &[DomainStrength],
    uncertainty: &[StrengthUncertainty],
    acceptance: &[SlopeAcceptance],
) -> ValidationReport {
    let mut report = ValidationReport::default();
    let mut missing: Vec<i32> = sector_domains
        .iter()
        .copied()
        .filter(|d| !strengths.iter().any(|s| s.domain == *d))
        .collect();
    missing.sort_unstable();
    missing.dedup();
    for d in missing {
        report.push_error(format!("no strength declared for domain {d}"));
    }
    for s in strengths {
        s.check(&mut report);
    }
    for u in uncertainty {
        u.check(&mut report);
        if strengths
            .iter()
            .any(|s| s.domain == u.domain && !matches!(s.model, StrengthModel::MohrCoulomb { .. }))
        {
            report.push_error(format!(
                "domain {}: strength uncertainty applies to Mohr-Coulomb domains only",
                u.domain
            ));
        }
    }
    for a in acceptance {
        a.check(&mut report);
    }
    report
}

fn scale_name(overall: bool) -> &'static str {
    if overall { "overall" } else { "inter_ramp" }
}

fn finding(severity: Severity, message: String) -> ValidationFinding {
    ValidationFinding { severity, message }
}

/// Records acceptance findings on a result (advisory only).
pub fn judge(r: &mut SectionSlopeResult, label: &str, acceptance: &[SlopeAcceptance]) {
    let scale = scale_name(r.overall);
    let Some(a) = acceptance.iter().find(|a| a.overall == r.overall) else {
        r.findings.push(finding(
            Severity::Info,
            format!("{label}: no {scale} acceptance criterion declared"),
        ));
        return;
    };
    let fos = r.fos_morgenstern_price;
    if fos < a.fos_min {
        r.findings.push(finding(
            Severity::Warning,
            format!(
                "{label}: Morgenstern-Price FoS {fos:.3} is below the {scale} minimum {:.3} ({})",
                a.fos_min, a.source
            ),
        ));
    }
    if let Some(pof) = r.pof
        && pof > a.pof_max
    {
        // No observed failure only bounds the PoF by 3 / n; the limit stays unresolved until
        // n reaches 3 / pof_max, so the sector is warned and not passed.
        let (what, hint) = if r.pof_is_upper_bound {
            (
                format!(
                    "no failure in {} trials, so the rule-of-three PoF upper bound",
                    r.mc_samples
                ),
                format!(
                    "; at least {:.0} trials resolve this limit",
                    (3.0 / a.pof_max).ceil()
                ),
            )
        } else {
            ("PoF".to_string(), String::new())
        };
        r.findings.push(finding(
            Severity::Warning,
            format!(
                "{label}: {what} {pof:.4} exceeds the {scale} maximum {:.4} ({}){hint}",
                a.pof_max, a.source
            ),
        ));
    }
}

/// Searches one window, then runs Monte Carlo when an uncertainty applies.
pub fn check_section(
    sec: &Section,
    profile: &[[f64; 2]],
    win: &Window,
    p: &SlopeCheckParams,
    uncertainty: &[StrengthUncertainty],
    key: u64,
) -> Result<SectionSlopeResult, MineplanningError> {
    let (sr, bishop_min, rejected) = search_section(sec, win, p)?;
    let mut r = SectionSlopeResult::from_surface(sec, profile, &sr, bishop_min, rejected);
    r.overall = win.overall;
    if let Some(mc) = run_monte_carlo(
        sec,
        &sr.slices,
        sr.moment_point,
        sr.mp.lambda,
        uncertainty,
        p,
        key,
        Some(win),
    )? {
        r.pof = Some(mc.pof);
        r.pof_is_upper_bound = mc.upper_bound;
        r.reliability_index = mc.beta;
        r.mc_samples = mc.samples;
        if mc.unsolved > 0 {
            r.rejected_counts.insert("mc_unsolved".into(), mc.unsolved);
        }
    }
    Ok(r)
}

/// Every section of a designed pit, with a per-sector summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeCheckResult {
    pub sections: Vec<SectionSlopeResult>,
    pub validation: ValidationReport,
    pub acceptance: Vec<SlopeAcceptance>,
}

impl SlopeCheckResult {
    /// Minimum factors of safety and maximum PoF per sector, domain, and scale.
    pub fn by_sector(&self) -> Table {
        let mut keys: Vec<(i32, i32, bool)> = self
            .sections
            .iter()
            .map(|s| (s.sector, s.domain, s.overall))
            .collect();
        keys.sort();
        keys.dedup();
        let nan = f64::NAN;
        let (mut sector, mut domain, mut overall, mut count) = (vec![], vec![], vec![], vec![]);
        let (mut mp, mut sp, mut bi, mut ja, mut pof, mut ub, mut req, mut allow, mut pass) = (
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        for k in keys {
            let rows: Vec<&SectionSlopeResult> = self
                .sections
                .iter()
                .filter(|s| (s.sector, s.domain, s.overall) == k)
                .collect();
            let min = |f: &dyn Fn(&SectionSlopeResult) -> Option<f64>| {
                rows.iter().filter_map(|s| f(s)).fold(nan, f64::min)
            };
            sector.push(k.0);
            domain.push(k.1);
            overall.push(k.2);
            count.push(rows.len() as i32);
            let fmp = min(&|s| Some(s.fos_morgenstern_price));
            mp.push(fmp);
            sp.push(min(&|s| Some(s.fos_spencer)));
            bi.push(min(&|s| s.fos_bishop));
            ja.push(min(&|s| s.fos_janbu_corrected()));
            let worst = rows
                .iter()
                .filter_map(|s| s.pof.map(|p| (p, s.pof_is_upper_bound)))
                .fold(None, |acc: Option<(f64, bool)>, x| match acc {
                    Some(a) if a.0 >= x.0 => Some(a),
                    _ => Some(x),
                });
            pof.push(worst.map_or(nan, |w| w.0));
            ub.push(worst.is_some_and(|w| w.1));
            let a = self.acceptance.iter().find(|a| a.overall == k.2);
            req.push(a.map_or(nan, |a| a.fos_min));
            allow.push(a.map_or(nan, |a| a.pof_max));
            pass.push(
                a.is_some_and(|a| fmp >= a.fos_min && worst.is_none_or(|w| w.0 <= a.pof_max)),
            );
        }
        Table::new(vec![
            Column::i32("sector", sector),
            Column::i32("domain", domain),
            Column::bool("overall", overall),
            Column::i32("n_sections", count),
            Column::f64("fos_morgenstern_price", None, mp),
            Column::f64("fos_spencer", None, sp),
            Column::f64("fos_bishop", None, bi),
            Column::f64("fos_janbu_corrected", None, ja),
            Column::f64("pof", None, pof),
            Column::bool("pof_is_upper_bound", ub),
            Column::f64("fos_min", None, req),
            Column::f64("pof_max", None, allow),
            Column::bool("passes", pass),
        ])
    }
}

/// Cuts sections normal to every wall sector of a designed pit and checks
/// each overall and inter-ramp window. Strictly advisory: the slope table and
/// the design are never changed. Every input error (each strength,
/// uncertainty, and acceptance row, every domain met on a section with no
/// strength, a section the phreatic surface does not cover) is gathered
/// before any solve and raised together as one `InvalidInput`.
///
/// `phreatic`, when given, is a 3D water table: each section takes the
/// trace of it along its line as the piezometric line of every domain, so
/// the strengths must then have `ru = 0`.
#[allow(clippy::too_many_arguments)]
pub fn check_pit_slopes(
    strings: &[BenchString],
    model: Option<(&BlockGrid, &[i32])>,
    slopes: &SlopeSectorTable,
    strengths: &[DomainStrength],
    p: &SlopeCheckParams,
    uncertainty: &[StrengthUncertainty],
    acceptance: &[SlopeAcceptance],
    topography: Option<&Topography>,
    phreatic: Option<&Topography>,
) -> Result<SlopeCheckResult, MineplanningError> {
    p.validate()?;
    let (cuts, warnings) = cut_slope_sections(strings, slopes, p.section_spacing_m, topography)?;
    let grids = cuts
        .par_iter()
        .map(|cut| {
            model
                .map(|(grid, domain)| block_section_grid(grid, domain, cut, cut.domain))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let met: Vec<i32> = cuts
        .iter()
        .zip(&grids)
        .flat_map(|(cut, g)| {
            std::iter::once(cut.domain).chain(g.iter().flat_map(|(_, codes)| codes.iter().copied()))
        })
        .collect();
    let mut errors = validate_slope_inputs(&met, strengths, uncertainty, acceptance);
    for s in strengths.iter().filter(|s| s.piezometric.is_some()) {
        errors.push_error(format!(
            "domain {}: check_pit_slopes takes ru or a phreatic surface; piezometric lines are section coordinates",
            s.domain
        ));
    }
    let mut lines: Vec<Option<Vec<[f64; 2]>>> = vec![None; cuts.len()];
    if let Some(surface) = phreatic {
        for s in strengths.iter().filter(|s| s.ru > 0.0) {
            errors.push_error(format!(
                "domain {}: declare either ru or a phreatic surface, not both",
                s.domain
            ));
        }
        let ground = Ground::new(surface);
        lines = cuts
            .par_iter()
            .map(|cut| project_surface(&ground, cut))
            .collect();
        for (i, cut) in cuts.iter().enumerate() {
            if lines[i].is_none() {
                errors.push_error(format!(
                    "the phreatic surface does not cover section {i} (sector {}, wall azimuth {:.1})",
                    cut.sector, cut.wall_azimuth_deg
                ));
            }
        }
    }
    errors.into_result()?;
    let mut report = ValidationReport::default();
    for w in warnings {
        report.findings.push(finding(Severity::Warning, w));
    }
    let mut secs = Vec::with_capacity(cuts.len());
    for (i, (cut, grid)) in cuts.iter().zip(grids).enumerate() {
        let strength_of = |d: i32| {
            let mut s = strengths
                .iter()
                .find(|s| s.domain == d)
                .cloned()
                .expect("validated: every domain met on a section has a strength");
            if lines[i].is_some() {
                s.piezometric.clone_from(&lines[i]);
            }
            s
        };
        let az = (-cut.direction[0])
            .atan2(-cut.direction[1])
            .to_degrees()
            .rem_euclid(360.0);
        let mut sec = Section::new(
            cut.profile.clone(),
            vec![],
            vec![strength_of(cut.domain)],
            None,
            az,
        )?;
        if let Some((g, codes)) = grid {
            let mats = codes.iter().map(|&d| strength_of(d)).collect();
            sec = sec.with_grid(g, mats)?;
        }
        secs.push(sec);
    }
    let tasks: Vec<(usize, usize)> = cuts
        .iter()
        .enumerate()
        .flat_map(|(i, cut)| (0..cut.windows.len()).map(move |w| (i, w)))
        .collect();
    let results: Vec<Result<SectionSlopeResult, MineplanningError>> = tasks
        .par_iter()
        .map(|&(i, w)| {
            let cut = &cuts[i];
            let win = &cut.windows[w];
            check_section(
                &secs[i],
                &cut.profile,
                win,
                p,
                uncertainty,
                (i as u64) << 8 | w as u64,
            )
        })
        .collect();
    let mut sections = Vec::with_capacity(tasks.len());
    for ((i, w), outcome) in tasks.into_iter().zip(results) {
        let cut = &cuts[i];
        let win = &cut.windows[w];
        let label = format!(
            "section {i} (sector {}, domain {}, wall azimuth {:.1}, {})",
            cut.sector,
            cut.domain,
            cut.wall_azimuth_deg,
            scale_name(win.overall)
        );
        match outcome {
            Ok(mut r) => {
                r.section = i as i32;
                r.sector = cut.sector;
                r.domain = cut.domain;
                r.azimuth_deg = Some(cut.wall_azimuth_deg);
                for f in &mut r.findings {
                    f.message = format!("{label}: {}", f.message);
                }
                judge(&mut r, &label, acceptance);
                report.findings.extend(r.findings.iter().cloned());
                sections.push(r);
            }
            Err(MineplanningError::SolverError { message, .. }) => {
                report
                    .findings
                    .push(finding(Severity::Warning, format!("{label}: {message}")));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(SlopeCheckResult {
        sections,
        validation: report,
        acceptance: acceptance.to_vec(),
    })
}
