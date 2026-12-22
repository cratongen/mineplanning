//! Waste dump and stockpile design: lifts projected up and inward from a
//! horizontal toe ring at the repose angle, with berm setbacks between lifts.
//! A toe draped on a topography (or any non-horizontal toe standing on one) is
//! built as the lower envelope of repose cones from every toe point, sitting on
//! the ground: the section at elevation z is the toe polygon minus the ground at
//! or above z minus the union of the cone discs of radius (z - z_q) cot(alpha).

use mineplanning_core::MineplanningError;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::geom2d::{
    BoolOp, FillRule, Join, P2, Region, Ring, add, bbox, boolean, boundary_distance,
    closest_on_segment, contains, dist, dist_sq, main_ring, normalize, offset_region,
    offset_uniform, region_area, reverse_ring_edges, scale, signed_area, sub, union_all,
};
use crate::pit_design::{triangulate_ring, zip_rings};
use crate::topo::{TopoIndex, Topography};
use crate::util::{
    FastBuildHasher, FastMap, bisect, check_finite, invalid, solver_err, try_bisect, wf, zip_chains,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DumpParams {
    /// One angle for the whole toe, or one per toe segment (vertex `i` to `i + 1`).
    pub repose_angle_deg: Vec<f64>,
    pub lift_height_m: f64,
    pub berm_setback_m: f64,
    pub max_lifts: Option<u32>,
    pub target_elevation_m: Option<f64>,
    pub target_volume_m3: Option<f64>,
    pub arc_step_deg: f64,
    #[serde(default)]
    pub topography: Option<Topography>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DumpLift {
    pub base_z: f64,
    pub top_z: f64,
    pub base: Region,
    pub top: Region,
    pub base_area: f64,
    pub mid_area: f64,
    pub top_area: f64,
    pub volume: f64,
    /// Draped dumps with a berm setback: the plan zone of the lifts below (the toe
    /// polygon minus the lift-below top and the ground above its elevation), which
    /// this lift keeps `berm_setback_m` plus its repose run away from.
    #[serde(default)]
    pub face: Region,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DumpDesign {
    pub toe: Vec<P2>,
    pub toe_z: f64,
    pub params: DumpParams,
    pub lifts: Vec<DumpLift>,
    pub volume: f64,
    pub stop: String,
    /// True when the dump stands on the topography (cone-envelope construction).
    #[serde(default)]
    pub draped: bool,
    /// Elevation of each toe vertex (the ground under it when draped).
    #[serde(default)]
    pub toe_zs: Vec<f64>,
    /// Draped toe (with a vertex at every topography edge crossing) and the
    /// repose cotangent of each of its segments; empty for a horizontal dump.
    #[serde(default)]
    pub draped_toe: Vec<[f64; 3]>,
    #[serde(default)]
    pub draped_cot: Vec<f64>,
}

struct Angles {
    toe: Vec<P2>,
    cot: Vec<f64>,
}

impl Angles {
    /// Cotangent of the repose angle of the toe segment nearest each segment's midpoint.
    fn dists(&self, region: &Region, h: f64) -> Vec<Vec<f64>> {
        region
            .iter()
            .map(|ring| {
                let m = ring.len();
                (0..m)
                    .map(|i| {
                        if self.cot.len() == 1 {
                            return h * self.cot[0];
                        }
                        let mid = scale(add(ring[i], ring[(i + 1) % m]), 0.5);
                        h * self.cot[nearest_segment(mid, &self.toe)]
                    })
                    .collect()
            })
            .collect()
    }
}

fn shrink(base: &Region, ang: &Angles, h: f64, arc: f64) -> Result<Region, MineplanningError> {
    wf(offset_region(
        base,
        &ang.dists(base, h),
        false,
        Join::Round,
        arc,
    ))
}

/// Lift volume by the prismoidal (Simpson) rule on the base, mid-height, and top
/// sections. Section area of an offset solid is quadratic in height between
/// topological events, so the rule is exact there.
fn lift(
    base: &Region,
    ang: &Angles,
    h: f64,
    arc: f64,
    z: f64,
) -> Result<DumpLift, MineplanningError> {
    let top = shrink(base, ang, h, arc)?;
    let mid = shrink(base, ang, 0.5 * h, arc)?;
    let (a1, am, a2) = (region_area(base), region_area(&mid), region_area(&top));
    Ok(DumpLift {
        base_z: z,
        top_z: z + h,
        base: base.clone(),
        top,
        base_area: a1,
        mid_area: am,
        top_area: a2,
        volume: h / 6.0 * (a1 + 4.0 * am + a2),
        face: Vec::new(),
    })
}

trait DumpStepper {
    /// Builds one lift from `z` up to `z + h`, returning `(lift, hit_apex)`.
    fn step(&self, z: f64, h: f64) -> Result<(DumpLift, bool), MineplanningError>;
    /// Rebuilds the lift from `z` up to `z + h_max` truncated to volume `need`.
    fn trim_to_volume(&self, z: f64, h_max: f64, need: f64) -> Result<DumpLift, MineplanningError>;
    /// Applies the berm setback after `lf`; returns `false` when the setback closes the dump.
    fn advance(&mut self, lf: &DumpLift) -> Result<bool, MineplanningError>;
}

fn run_lifts(
    stepper: &mut impl DumpStepper,
    params: &DumpParams,
    mut z: f64,
) -> Result<(Vec<DumpLift>, f64, String), MineplanningError> {
    let mut lifts = Vec::new();
    let mut total = 0.0;
    let stop;
    loop {
        if let Some(m) = params.max_lifts
            && lifts.len() as u32 >= m
        {
            stop = "max_lifts".to_string();
            break;
        }
        let mut h = params.lift_height_m;
        let mut reason = None;
        if let Some(t) = params.target_elevation_m {
            if t - z <= 1e-9 {
                stop = "target_elevation".to_string();
                break;
            }
            if t - z <= h {
                h = t - z;
                reason = Some("target_elevation");
            }
        }
        let (mut lf, hit_apex) = stepper.step(z, h)?;
        if hit_apex {
            reason = Some("apex");
        }
        if let Some(target) = params.target_volume_m3
            && total + lf.volume >= target
        {
            lf = stepper.trim_to_volume(z, lf.top_z - z, target - total)?;
            reason = Some("target_volume");
        }
        total += lf.volume;
        z = lf.top_z;
        let continues = if reason.is_none() {
            stepper.advance(&lf)?
        } else {
            true
        };
        lifts.push(lf);
        if let Some(r) = reason {
            stop = r.to_string();
            break;
        }
        if !continues {
            stop = "setback_closes".to_string();
            break;
        }
    }
    Ok((lifts, total, stop))
}

struct Horizontal {
    base: Region,
    ang: Angles,
    arc: f64,
    setback: f64,
}

impl DumpStepper for Horizontal {
    fn step(&self, z: f64, h: f64) -> Result<(DumpLift, bool), MineplanningError> {
        let lf = lift(&self.base, &self.ang, h, self.arc, z)?;
        if !lf.top.is_empty() {
            return Ok((lf, false));
        }
        // The lift closes before its full height: bisect for the apex height.
        let (lo, hi) = try_bisect(0.0, h, 80, 1e-12 * h.abs().max(1.0), |m| {
            Ok(shrink(&self.base, &self.ang, m, self.arc)?.is_empty())
        })?;
        let mid = shrink(&self.base, &self.ang, 0.5 * hi, self.arc)?;
        let top = shrink(&self.base, &self.ang, lo, self.arc)?;
        let a1 = region_area(&self.base);
        let am = region_area(&mid);
        Ok((
            DumpLift {
                base_z: z,
                top_z: z + hi,
                base: self.base.clone(),
                top,
                base_area: a1,
                mid_area: am,
                top_area: 0.0,
                volume: hi / 6.0 * (a1 + 4.0 * am),
                face: Vec::new(),
            },
            true,
        ))
    }

    fn trim_to_volume(&self, z: f64, h_max: f64, need: f64) -> Result<DumpLift, MineplanningError> {
        let (_, hi) = try_bisect(0.0, h_max, 80, 1e-12 * h_max.abs().max(1.0), |m| {
            Ok(lift(&self.base, &self.ang, m, self.arc, z)?.volume >= need)
        })?;
        lift(&self.base, &self.ang, hi, self.arc, z)
    }

    fn advance(&mut self, lf: &DumpLift) -> Result<bool, MineplanningError> {
        let next = if self.setback > 0.0 {
            wf(offset_uniform(
                &lf.top,
                -self.setback,
                Join::Round,
                self.arc,
            ))?
        } else {
            lf.top.clone()
        };
        if next.is_empty() {
            return Ok(false);
        }
        self.base = next;
        Ok(true)
    }
}

pub fn design_dump(toe: &[[f64; 3]], params: &DumpParams) -> Result<DumpDesign, MineplanningError> {
    if toe.len() < 3 {
        return Err(invalid("a dump toe needs at least 3 vertices"));
    }
    check_finite(
        toe.iter().flatten().copied(),
        "dump toe coordinates must be finite",
    )?;
    let z0 = toe[0][2];
    let horizontal = toe.iter().all(|p| (p[2] - z0).abs() <= 1e-6);
    if !horizontal && params.topography.is_none() {
        return Err(invalid(
            "a non-horizontal dump toe needs a topography to stand on; pass topography or give every toe vertex the same elevation",
        ));
    }
    let n = toe.len();
    let ra = &params.repose_angle_deg;
    if !(ra.len() == 1 || ra.len() == n) {
        return Err(invalid(format!(
            "repose_angle_deg needs 1 value or one per toe segment ({n}); got {}",
            ra.len()
        )));
    }
    if ra.iter().any(|a| !(*a > 0.0 && *a < 90.0)) {
        return Err(invalid("repose angles must be in (0, 90) degrees"));
    }
    if !(params.lift_height_m > 0.0 && params.lift_height_m.is_finite()) {
        return Err(invalid("lift_height_m must be > 0"));
    }
    if !(params.berm_setback_m >= 0.0 && params.berm_setback_m.is_finite()) {
        return Err(invalid("berm_setback_m must be >= 0"));
    }
    if let Some(t) = params.target_elevation_m
        && params.topography.is_none()
        && !(t > z0)
    {
        return Err(invalid("target_elevation_m must lie above the toe"));
    }
    if let Some(v) = params.target_volume_m3
        && !(v > 0.0)
    {
        return Err(invalid("target_volume_m3 must be > 0"));
    }
    if !(params.arc_step_deg > 0.0 && params.arc_step_deg <= 45.0) {
        return Err(invalid("arc_step_deg must be in (0, 45]"));
    }
    let mut pts: Vec<P2> = toe.iter().map(|p| [p[0], p[1]]).collect();
    let mut cot: Vec<f64> = ra.iter().map(|a| 1.0 / a.to_radians().tan()).collect();
    if signed_area(&pts) < 0.0 {
        pts.reverse();
        if cot.len() > 1 {
            reverse_ring_edges(&mut cot);
        }
    }
    let arc = params.arc_step_deg.to_radians();
    if let Some(topo) = &params.topography {
        return design_draped(&pts, &cot, topo, params, arc);
    }
    let base = normalize(&[pts.clone()]);
    if base.is_empty() {
        return Err(invalid("the dump toe ring encloses no area"));
    }
    let mut stepper = Horizontal {
        base,
        ang: Angles {
            toe: pts.clone(),
            cot,
        },
        arc,
        setback: params.berm_setback_m,
    };
    let (lifts, volume, stop) = run_lifts(&mut stepper, params, z0)?;
    Ok(DumpDesign {
        toe: pts,
        toe_z: z0,
        params: params.clone(),
        lifts,
        volume,
        stop,
        draped: false,
        toe_zs: vec![z0; n],
        draped_toe: Vec::new(),
        draped_cot: Vec::new(),
    })
}

/// Hull of the discs (c1, r1) and (c2, r2), counter-clockwise; arcs are
/// circumscribed polygons whose end edges lie on the tangent lines, so the hull
/// never reaches past its exact tangents. A zero radius is a point.
fn two_disc_hull(c1: P2, r1: f64, c2: P2, r2: f64, arc: f64) -> Ring {
    let d = dist(c1, c2);
    let disc = |c: P2, r: f64| -> Ring {
        let m = ((std::f64::consts::TAU / arc).ceil() as usize).max(8);
        let rr = r / (std::f64::consts::PI / m as f64).cos();
        (0..m)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / m as f64;
                [c[0] + rr * t.cos(), c[1] + rr * t.sin()]
            })
            .collect()
    };
    if d <= (r1 - r2).abs() {
        return if r1 >= r2 { disc(c1, r1) } else { disc(c2, r2) };
    }
    let u = sub(c2, c1);
    let phi = u[1].atan2(u[0]);
    let beta = ((r1 - r2) / d).clamp(-1.0, 1.0).acos();
    let mut ring: Ring = Vec::new();
    let arc_pts = |c: P2, r: f64, a0: f64, a1: f64, ring: &mut Ring| {
        if r <= 0.0 {
            ring.push(c);
            return;
        }
        let sweep = a1 - a0;
        let m = ((sweep / arc).ceil() as usize).max(1);
        let step = sweep / m as f64;
        let rr = r / (0.5 * step).cos();
        ring.push([c[0] + r * a0.cos(), c[1] + r * a0.sin()]);
        for i in 0..m {
            let t = a0 + (i as f64 + 0.5) * step;
            ring.push([c[0] + rr * t.cos(), c[1] + rr * t.sin()]);
        }
        ring.push([c[0] + r * a1.cos(), c[1] + r * a1.sin()]);
    };
    arc_pts(c2, r2, phi - beta, phi + beta, &mut ring);
    arc_pts(
        c1,
        r1,
        phi + beta,
        phi - beta + std::f64::consts::TAU,
        &mut ring,
    );
    ring
}

struct Draped {
    toe: Vec<[f64; 3]>,
    ang: Angles,
    poly: Region,
    topo: TopoIndex,
    bb: [f64; 4],
    arc: f64,
    /// Berm setback and, above the first lift, the zone of the lifts below with
    /// the elevation of the current lift base.
    setback: f64,
    face: Option<(Region, f64)>,
    apex: f64,
}

impl Draped {
    fn section(&self, z: f64) -> Region {
        let n = self.toe.len();
        let mut hulls: Vec<Ring> = Vec::new();
        for i in 0..n {
            let (a, b) = (self.toe[i], self.toe[(i + 1) % n]);
            let c = self.ang.cot[i];
            let (ra, rb) = ((z - a[2]) * c, (z - b[2]) * c);
            if ra <= 0.0 && rb <= 0.0 {
                continue;
            }
            let (pa, pb) = ([a[0], a[1]], [b[0], b[1]]);
            let cut = |t: f64| add(pa, scale(sub(pb, pa), t));
            let (pa, ra, pb, rb) = if ra < 0.0 {
                (cut(ra / (ra - rb)), 0.0, pb, rb)
            } else if rb < 0.0 {
                (pa, ra, cut(ra / (ra - rb)), 0.0)
            } else {
                (pa, ra, pb, rb)
            };
            if ra <= 0.0 && rb <= 0.0 {
                continue;
            }
            hulls.push(two_disc_hull(pa, ra, pb, rb, self.arc));
        }
        let ground = self.topo.ground_at_or_above(z, Some(self.bb));
        let free = boolean(&self.poly, &ground, BoolOp::Difference, FillRule::NonZero);
        if hulls.is_empty() || free.is_empty() {
            return free;
        }
        let cone = boolean(
            &free,
            &union_all(&hulls),
            BoolOp::Difference,
            FillRule::NonZero,
        );
        match &self.face {
            Some((zone, base)) if !cone.is_empty() && !zone.is_empty() => boolean(
                &cone,
                &self.keep_off(zone, z - base),
                BoolOp::Difference,
                FillRule::NonZero,
            ),
            _ => cone,
        }
    }

    /// The zone grown by the setback plus the repose run over `dz` (the angle of
    /// the toe segment nearest each zone segment).
    fn keep_off(&self, zone: &Region, dz: f64) -> Region {
        let mut d = self.ang.dists(zone, dz.max(0.0));
        d.iter_mut().flatten().for_each(|v| *v += self.setback);
        // The offset only fails on a degenerate zone; then no point is kept.
        offset_region(zone, &d, true, Join::Round, self.arc).unwrap_or_else(|_| self.poly.clone())
    }

    fn area(&self, z: f64) -> f64 {
        region_area(&self.section(z))
    }

    /// Adaptive Simpson integral of the section area from `a` to `b`.
    fn volume(&self, a: f64, b: f64) -> f64 {
        if b <= a {
            return 0.0;
        }
        let (fa, fm, fb) = (self.area(a), self.area(0.5 * (a + b)), self.area(b));
        self.volume_with_endpoints(a, b, fa, fm, fb)
    }

    fn volume_with_endpoints(&self, a: f64, b: f64, fa: f64, fm: f64, fb: f64) -> f64 {
        if b <= a {
            return 0.0;
        }
        let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
        let tol = 1e-10 * region_area(&self.poly).max(1.0) * (b - a).max(1.0);
        self.simpson(a, b, fa, fm, fb, whole, tol, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn simpson(
        &self,
        a: f64,
        b: f64,
        fa: f64,
        fm: f64,
        fb: f64,
        whole: f64,
        tol: f64,
        depth: u32,
    ) -> f64 {
        let m = 0.5 * (a + b);
        let (lm, rm) = (self.area(0.5 * (a + m)), self.area(0.5 * (m + b)));
        let left = (m - a) / 6.0 * (fa + 4.0 * lm + fm);
        let right = (b - m) / 6.0 * (fm + 4.0 * rm + fb);
        if depth >= 22 || (left + right - whole).abs() <= 15.0 * tol {
            return left + right + (left + right - whole) / 15.0;
        }
        self.simpson(a, m, fa, lm, fm, left, 0.5 * tol, depth + 1)
            + self.simpson(m, b, fm, rm, fb, right, 0.5 * tol, depth + 1)
    }

    fn lift(&self, z: f64, top: f64) -> DumpLift {
        let base = self.section(z);
        let top_r = self.section(top);
        let base_area = region_area(&base);
        let top_area = region_area(&top_r);
        let mid_area = self.area(0.5 * (z + top));
        let volume = self.volume_with_endpoints(z, top, base_area, mid_area, top_area);
        DumpLift {
            base_z: z,
            top_z: top,
            base_area,
            mid_area,
            top_area,
            base,
            top: top_r,
            volume,
            face: self.face.as_ref().map_or_else(Vec::new, |f| f.0.clone()),
        }
    }

    /// Highest elevation in `[lo, hi]` with a non-empty section, given one at `lo`.
    fn apex_from(&self, lo: f64, hi: f64) -> f64 {
        if self.area(hi) > 0.0 {
            return hi;
        }
        bisect(lo, hi, 80, 1e-12 * hi.abs().max(1.0), |m| {
            !(self.area(m) > 0.0)
        })
        .1
    }
}

impl DumpStepper for Draped {
    fn step(&self, z: f64, h: f64) -> Result<(DumpLift, bool), MineplanningError> {
        let top = (z + h).min(self.apex);
        let hit_apex = z + h >= self.apex;
        Ok((self.lift(z, top), hit_apex))
    }

    fn trim_to_volume(&self, z: f64, h_max: f64, need: f64) -> Result<DumpLift, MineplanningError> {
        let hi_bound = z + h_max;
        let (_, hi) = bisect(z, hi_bound, 60, 1e-12 * hi_bound.abs().max(1.0), |m| {
            self.volume(z, m) >= need
        });
        Ok(self.lift(z, hi))
    }

    fn advance(&mut self, lf: &DumpLift) -> Result<bool, MineplanningError> {
        if self.setback <= 0.0 {
            return Ok(true);
        }
        let z = lf.top_z;
        // The next lift keeps off the zone below its base: everything in the toe
        // polygon but this lift's top and the ground above it.
        let ground = self.topo.ground_at_or_above(z, Some(self.bb));
        let platform = boolean(
            &lf.top,
            &boolean(&self.poly, &ground, BoolOp::Intersection, FillRule::NonZero),
            BoolOp::Union,
            FillRule::NonZero,
        );
        let zone = boolean(&self.poly, &platform, BoolOp::Difference, FillRule::NonZero);
        self.face = Some((zone, z));
        let first = z + 1e-9 * (1.0 + z.abs());
        if self.area(first) <= 0.0 {
            return Ok(false);
        }
        self.apex = self.apex_from(first, self.apex);
        Ok(true)
    }
}

fn design_draped(
    pts: &[P2],
    cot: &[f64],
    topo: &Topography,
    params: &DumpParams,
    arc: f64,
) -> Result<DumpDesign, MineplanningError> {
    let n = pts.len();
    let topo_idx = TopoIndex::new(topo);
    let ground = |p: P2| {
        topo_idx.height(p).ok_or_else(|| {
            invalid(format!(
                "dump toe point ({:.3}, {:.3}) lies outside the topography",
                p[0], p[1]
            ))
        })
    };
    // Drape the toe on the ground, adding a vertex wherever a toe segment crosses
    // a topography edge so the draped toe follows the ground exactly.
    let mut toe: Vec<[f64; 3]> = Vec::new();
    let mut seg_cot: Vec<f64> = Vec::new();
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let c = if cot.len() == 1 { cot[0] } else { cot[i] };
        let mut ts = topo_idx.crossings(a, b);
        ts.retain(|t| *t > 1e-9 && *t < 1.0 - 1e-9);
        for t in std::iter::once(0.0).chain(ts) {
            let p = add(a, scale(sub(b, a), t));
            toe.push([p[0], p[1], ground(p)?]);
            seg_cot.push(c);
        }
    }
    let poly = normalize(&[pts.to_vec()]);
    if poly.is_empty() {
        return Err(invalid("the dump toe ring encloses no area"));
    }
    let bb = bbox(&poly).expect("a non-empty toe region has a box");
    let z_lo = topo
        .min_z_inside(&poly)
        .unwrap_or(f64::INFINITY)
        .min(toe.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min));
    let z_toe_max = toe.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
    let diam = dist([bb[0], bb[1]], [bb[2], bb[3]]);
    let t_max = seg_cot.iter().map(|c| 1.0 / c).fold(0.0, f64::max);
    let ang = Angles {
        toe: toe.iter().map(|p| [p[0], p[1]]).collect(),
        cot: seg_cot,
    };
    let mut dr = Draped {
        toe,
        ang,
        poly,
        topo: topo_idx,
        bb,
        arc,
        setback: params.berm_setback_m,
        face: None,
        apex: 0.0,
    };
    // Apex: highest elevation with a non-empty section.
    let hi = z_toe_max + diam * t_max + 1.0;
    // On an inclined base the lowest ground can lie on the toe itself, where the
    // section is empty; start the apex search from the first sampled elevation with
    // a non-empty section.
    let span = hi - z_lo;
    let Some(first) = (1..=256)
        .map(|i| z_lo + span * i as f64 / 257.0)
        .find(|z| dr.area(*z) > 0.0)
    else {
        return Err(invalid(
            "the dump toe encloses no ground below its repose envelope",
        ));
    };
    dr.apex = dr.apex_from(first, hi);
    if let Some(t) = params.target_elevation_m
        && !(t > z_lo)
    {
        return Err(invalid(format!(
            "target_elevation_m must lie above the lowest ground under the dump ({z_lo} m)"
        )));
    }
    let (lifts, volume, stop) = run_lifts(&mut dr, params, z_lo)?;
    Ok(DumpDesign {
        toe: pts.to_vec(),
        toe_z: z_lo,
        params: params.clone(),
        lifts,
        volume,
        stop,
        draped: true,
        toe_zs: dr.toe.iter().map(|p| p[2]).collect(),
        draped_toe: dr.toe,
        draped_cot: dr.ang.cot,
    })
}

/// Closed solid of the dump: base cap, lift faces, setback berms, and top cap
/// (main ring of every section).
pub fn dump_surface(d: &DumpDesign) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), MineplanningError> {
    if d.draped {
        return draped_surface(d);
    }
    let mut rings: Vec<(Vec<P2>, f64)> = Vec::new();
    for lf in &d.lifts {
        let base = main_ring(&lf.base).ok_or_else(|| invalid("a dump lift has no base ring"))?;
        rings.push((base.clone(), lf.base_z));
        match main_ring(&lf.top) {
            Some(top) => rings.push((top.clone(), lf.top_z)),
            None => break,
        }
    }
    let mut coords: Vec<[f64; 3]> = Vec::new();
    let mut ids: Vec<Vec<u32>> = Vec::new();
    for (ring, z) in &rings {
        let s = coords.len() as u32;
        ids.push((s..s + ring.len() as u32).collect());
        coords.extend(ring.iter().map(|p| [p[0], p[1], *z]));
    }
    let mut tris = Vec::new();
    for t in triangulate_ring(&rings[0].0) {
        tris.push([
            ids[0][t[0] as usize],
            ids[0][t[2] as usize],
            ids[0][t[1] as usize],
        ]);
    }
    // Walls of a dump face outward and up: zip outer (lower) ring to inner (upper).
    for w in 0..rings.len() - 1 {
        let a: Vec<[f64; 3]> = ids[w + 1].iter().map(|&i| coords[i as usize]).collect();
        let b: Vec<[f64; 3]> = ids[w].iter().map(|&i| coords[i as usize]).collect();
        for t in zip_rings(&a, &ids[w + 1], &b, &ids[w]) {
            tris.push([t[0], t[2], t[1]]);
        }
    }
    let last = rings.len() - 1;
    for t in triangulate_ring(&rings[last].0) {
        tris.push([
            ids[last][t[0] as usize],
            ids[last][t[1] as usize],
            ids[last][t[2] as usize],
        ]);
    }
    Ok((coords, tris))
}

/// Index of the toe segment nearest `v`.
fn nearest_segment(v: P2, ring: &[P2]) -> usize {
    let n = ring.len();
    (0..n)
        .min_by(|&a, &b| {
            let da = dist_sq(v, closest_on_segment(v, ring[a], ring[(a + 1) % n]).0);
            let db = dist_sq(v, closest_on_segment(v, ring[b], ring[(b + 1) % n]).0);
            da.total_cmp(&db)
        })
        .unwrap_or(0)
}

/// Precomputed per-segment data for `cone_height` evaluation over many plan grid points.
struct ConeSeg {
    pa: P2,
    pb: P2,
    za: f64,
    zb: f64,
    dz: f64,
    e: P2,
    len: f64,
    inv_len: f64,
    tan: f64,
    /// `r / sqrt(1 - r^2)` when `|r| < 1`, or `f64::NAN` when steep (`|r| >= 1`) or degenerate.
    r_factor: f64,
    degenerate: bool,
    steep: bool,
}

impl ConeSeg {
    fn new(a: [f64; 3], b: [f64; 3], tan: f64) -> Self {
        let (pa, pb) = ([a[0], a[1]], [b[0], b[1]]);
        let e = sub(pb, pa);
        let len = dist(pa, pb);
        let dz = b[2] - a[2];
        if len <= 1e-12 {
            return Self {
                pa,
                pb,
                za: a[2],
                zb: b[2],
                dz,
                e,
                len,
                inv_len: 0.0,
                tan,
                r_factor: 0.0,
                degenerate: true,
                steep: false,
            };
        }
        let inv_len = 1.0 / len;
        let k = dz * inv_len;
        let r = -k / tan;
        let steep = r.abs() >= 1.0;
        let r_factor = if steep { 0.0 } else { r / (1.0 - r * r).sqrt() };
        Self {
            pa,
            pb,
            za: a[2],
            zb: b[2],
            dz,
            e,
            len,
            inv_len,
            tan,
            r_factor,
            degenerate: false,
            steep,
        }
    }

    #[inline]
    fn height(&self, v: P2) -> f64 {
        if self.degenerate {
            return self.za + self.tan * dist_sq(v, self.pa).sqrt();
        }
        if self.steep {
            let h0 = self.za + self.tan * dist_sq(v, self.pa).sqrt();
            let h1 = self.zb + self.tan * dist_sq(v, self.pb).sqrt();
            return h0.min(h1);
        }
        let wx = v[0] - self.pa[0];
        let wy = v[1] - self.pa[1];
        let s0 = (wx * self.e[0] + wy * self.e[1]) * self.inv_len;
        let h = (wx * self.e[1] - wy * self.e[0]).abs() * self.inv_len;
        let s = (s0 + self.r_factor * h).clamp(0.0, self.len);
        let u = s * self.inv_len;
        let q = [self.pa[0] + self.e[0] * u, self.pa[1] + self.e[1] * u];
        self.za + self.dz * u + self.tan * dist_sq(v, q).sqrt()
    }
}

/// Closed solid of a draped dump as a height field over the toe polygon: the
/// ground below, the lower envelope of the repose cones (capped at the last lift
/// top) above. The plan is cut into slabs at every toe vertex and on a regular
/// grid, and each trapezoid of a slab is zipped between its bottom and top chain
/// of points, so slab lines share their vertices. Where the envelope does not
/// stand above the ground (the toe itself, and wherever the ground rises to the
/// envelope) top and bottom share one vertex, so the mesh closes there.
fn draped_surface(d: &DumpDesign) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), MineplanningError> {
    let topo = d
        .params
        .topography
        .as_ref()
        .ok_or_else(|| invalid("a draped dump needs its topography"))?;
    let toe = &d.draped_toe;
    let n = toe.len();
    if n < 3 || d.draped_cot.len() != n {
        return Err(invalid(
            "the draped dump has no draped toe; design it again with this version",
        ));
    }
    let cap = d
        .lifts
        .last()
        .map(|l| l.top_z)
        .ok_or_else(|| invalid("the dump has no lifts"))?;
    let plan: Vec<P2> = toe.iter().map(|p| [p[0], p[1]]).collect();
    let bb = bbox(std::slice::from_ref(&plan)).ok_or_else(|| invalid("the dump toe is empty"))?;
    let step = (dist([bb[0], bb[1]], [bb[2], bb[3]]) / 256.0).max(1e-6);
    let edges: Vec<(P2, P2)> = (0..n)
        .map(|i| (plan[i], plan[(i + 1) % n]))
        .filter(|(a, b)| a[1] != b[1])
        .collect();
    let x_at = |e: &(P2, P2), y: f64| {
        let (a, b) = *e;
        if y == a[1] {
            a[0]
        } else if y == b[1] {
            b[0]
        } else {
            a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
        }
    };
    let mut ys: Vec<f64> = plan.iter().map(|p| p[1]).collect();
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    let vert_ys = ys.clone();
    let m = ((bb[3] - bb[1]) / step).floor() as i64;
    for i in 1..=m {
        let y = bb[1] + i as f64 * step;
        let near = vert_ys.binary_search_by(|v| v.total_cmp(&y)).map_or_else(
            |k| {
                let lo = k
                    .checked_sub(1)
                    .map_or(f64::INFINITY, |j| (y - vert_ys[j]).abs());
                let hi = vert_ys.get(k).map_or(f64::INFINITY, |v| (v - y).abs());
                lo.min(hi)
            },
            |_| 0.0,
        );
        if near > 1e-3 * step {
            ys.push(y);
        }
    }
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    // Points of each slab line: every boundary crossing and the grid columns between.
    let mut coords: Vec<[f64; 3]> = Vec::new();
    let mut lines: Vec<Vec<(f64, u32)>> = Vec::with_capacity(ys.len());
    for &y in &ys {
        let mut xs: Vec<f64> = edges
            .iter()
            .filter(|e| e.0[1].min(e.1[1]) <= y && y <= e.0[1].max(e.1[1]))
            .map(|e| x_at(e, y))
            .chain(plan.iter().filter(|p| p[1] == y).map(|p| p[0]))
            .collect();
        if xs.is_empty() {
            lines.push(Vec::new());
            continue;
        }
        let (lo, hi) = xs
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
                (l.min(x), h.max(x))
            });
        let i0 = ((lo - bb[0]) / step).ceil() as i64;
        let i1 = ((hi - bb[0]) / step).floor() as i64;
        let mut grid: Vec<f64> = (i0..=i1).map(|i| bb[0] + i as f64 * step).collect();
        grid.retain(|g| xs.iter().all(|x| (g - x).abs() > 1e-3 * step));
        xs.extend(grid);
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        let row = xs
            .into_iter()
            .map(|x| {
                coords.push([x, y, 0.0]);
                (x, (coords.len() - 1) as u32)
            })
            .collect();
        lines.push(row);
    }
    let chain = |row: &[(f64, u32)], l: f64, r: f64| -> Vec<u32> {
        row.iter()
            .filter(|(x, _)| *x >= l && *x <= r)
            .map(|p| p.1)
            .collect()
    };
    let mut plan_tris: Vec<[u32; 3]> = Vec::new();
    for j in 0..ys.len().saturating_sub(1) {
        let (y0, y1) = (ys[j], ys[j + 1]);
        let ym = 0.5 * (y0 + y1);
        let mut span: Vec<&(P2, P2)> = edges
            .iter()
            .filter(|e| e.0[1].min(e.1[1]) <= y0 && e.0[1].max(e.1[1]) >= y1)
            .collect();
        span.sort_by(|a, b| x_at(a, ym).total_cmp(&x_at(b, ym)));
        for pair in span.chunks(2) {
            let [l, r] = pair else {
                return Err(solver_err(
                    "to_surface",
                    "the draped dump toe is not a simple polygon",
                ));
            };
            let a = chain(&lines[j], x_at(l, y0), x_at(r, y0));
            let b = chain(&lines[j + 1], x_at(l, y1), x_at(r, y1));
            let p = |i: u32| [coords[i as usize][0], coords[i as usize][1]];
            zip_chains(
                a.len().saturating_sub(1),
                b.len().saturating_sub(1),
                |i| a[i],
                |k| b[k],
                |i, k| dist(p(a[i]), p(b[k])),
                &mut plan_tris,
            );
        }
    }
    // Plan boundary: edges used by one triangle only.
    let mut count: FastMap<(u32, u32), u32> =
        FastMap::with_capacity_and_hasher(3 * plan_tris.len(), FastBuildHasher);
    for t in &plan_tris {
        for e in 0..3 {
            let (u, v) = (t[e], t[(e + 1) % 3]);
            *count.entry((u.min(v), u.max(v))).or_default() += 1;
        }
    }
    let mut boundary = vec![false; coords.len()];
    for ((u, v), c) in &count {
        if *c == 1 {
            boundary[*u as usize] = true;
            boundary[*v as usize] = true;
        }
    }
    let topo_idx = TopoIndex::new(topo);
    let tans: Vec<f64> = d.draped_cot.iter().map(|c| 1.0 / c).collect();
    let cone_segs: Vec<ConeSeg> = (0..n)
        .map(|s| ConeSeg::new(toe[s], toe[(s + 1) % n], tans[s]))
        .collect();
    let setback_lifts: Vec<&DumpLift> = d.lifts.iter().filter(|l| !l.face.is_empty()).collect();
    let nb = coords.len();
    let eval_pt = |i: usize| -> Result<(f64, Option<f64>), MineplanningError> {
        let v = [coords[i][0], coords[i][1]];
        let g = topo_idx.height(v).ok_or_else(|| {
            invalid(format!(
                "dump point ({:.3}, {:.3}) lies outside the topography",
                v[0], v[1]
            ))
        })?;
        if boundary[i] {
            return Ok((g, None));
        }
        let mut env = cone_segs
            .iter()
            .map(|seg| seg.height(v))
            .fold(f64::INFINITY, f64::min)
            .min(cap);
        // Each set-back lift stays its setback plus its repose run off the zone below.
        let mut seg_tan: Option<f64> = None;
        for lf in &setback_lifts {
            if env <= lf.base_z {
                break;
            }
            let off = if contains(&lf.face, v) {
                0.0
            } else {
                boundary_distance(v, &lf.face)
            };
            let tan = *seg_tan.get_or_insert_with(|| tans[nearest_segment(v, &plan)]);
            env = env.min(lf.base_z + (off - d.params.berm_setback_m).max(0.0) * tan);
        }
        let top = (env > g + 1e-9).then_some(env);
        Ok((g, top))
    };
    let evaluated: Vec<Result<(f64, Option<f64>), MineplanningError>> = if nb >= 128 {
        (0..nb).into_par_iter().map(eval_pt).collect()
    } else {
        (0..nb).map(eval_pt).collect()
    };
    let mut top_id: Vec<u32> = (0..nb as u32).collect();
    for (i, res) in evaluated.into_iter().enumerate() {
        let (g, top) = res?;
        coords[i][2] = g;
        if let Some(env) = top {
            let v = [coords[i][0], coords[i][1]];
            top_id[i] = coords.len() as u32;
            coords.push([v[0], v[1], env]);
        }
    }
    let mut tris = Vec::with_capacity(2 * plan_tris.len());
    for t in &plan_tris {
        if t.iter().all(|&v| top_id[v as usize] == v) {
            continue;
        }
        tris.push([
            top_id[t[0] as usize],
            top_id[t[1] as usize],
            top_id[t[2] as usize],
        ]);
        tris.push([t[0], t[2], t[1]]);
    }
    Ok((coords, tris))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(angle: f64, setback: f64) -> DumpParams {
        DumpParams {
            repose_angle_deg: vec![angle],
            lift_height_m: 10.0,
            berm_setback_m: setback,
            max_lifts: None,
            target_elevation_m: None,
            target_volume_m3: None,
            arc_step_deg: 5.0,
            topography: None,
        }
    }

    const SQUARE: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [100.0, 100.0, 0.0],
        [0.0, 100.0, 0.0],
    ];

    #[test]
    fn square_toe_at_45_degrees_builds_the_pyramid() {
        let d = design_dump(&SQUARE, &params(45.0, 0.0)).unwrap();
        assert_eq!(d.stop, "apex");
        assert_eq!(d.lifts.len(), 5);
        let want = 100.0f64.powi(2) * 50.0 / 3.0;
        assert!(
            (d.volume - want).abs() <= 1e-9 * want,
            "{} vs {want}",
            d.volume
        );
        let (coords, tris) = dump_surface(&d).unwrap();
        let vol: f64 = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| coords[i as usize]);
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum();
        assert!((vol - want).abs() <= 1e-9 * want, "mesh {vol} vs {want}");
    }

    #[test]
    fn berm_setbacks_give_the_frustum_sum() {
        let d = design_dump(&SQUARE, &params(45.0, 5.0)).unwrap();
        let frustum = |a1: f64, a2: f64, h: f64| h / 3.0 * (a1 + a2 + (a1 * a2).sqrt());
        let (mut side, mut want) = (100.0f64, 0.0);
        let mut bases = Vec::new();
        while side > 0.0 {
            let h = (side / 2.0).min(10.0);
            let top = side - 2.0 * h;
            bases.push(side * side);
            want += frustum(side * side, top * top, h);
            side = top - 10.0;
        }
        assert!(
            (d.volume - want).abs() <= 1e-9 * want,
            "{} vs {want}",
            d.volume
        );
        assert_eq!(d.lifts.len(), bases.len());
        for (lf, a) in d.lifts.iter().zip(&bases) {
            assert!((lf.base_area - a).abs() <= 1e-9 * a);
        }
    }
}
