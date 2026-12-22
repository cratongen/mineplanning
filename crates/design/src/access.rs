//! Strategic access geometry: the plan position of a hoisting shaft and an orepass over an
//! enumeration of haul and tipping levels (Volz, Brazil and Thomas, AASMP ch. 34), and the
//! junction of one access to two drawpoints that maximises NPV under continuous discounting
//! (Sirinanda et al., AASMP ch. 35, the Discounted Junction Point Algorithm). Both methods
//! use straight tunnels: neither holds a gradient or curvature limit.

use std::f64::consts::PI;

use mineplanning_core::MineplanningError;
use rayon::prelude::*;

use crate::geom2d::{P2, add, dist_sq, dot, norm, norm_sq, scale, sub, unit};
use crate::util::{check_finite, check_scalars, dot3, invalid, solver_err, sub3};

#[inline]
fn fast_norm(v: P2) -> f64 {
    norm_sq(v).sqrt()
}

#[inline]
fn fast_dist(a: P2, b: P2) -> f64 {
    dist_sq(a, b).sqrt()
}

// ---------------------------------------------------------------------------
// Weighted star with a standoff line
// ---------------------------------------------------------------------------

/// Minimiser of `sum_i w_i |x - a_i| + w_line dist(x, l)`: the orepass `x`, the shaft
/// `p = proj_l(x)` on the standoff line, and the minimum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarSolution {
    pub orepass: P2,
    pub shaft: P2,
    pub cost: f64,
    pub iterations: u32,
}

struct Star<'a> {
    pts: &'a [P2],
    w: &'a [f64],
    wl: f64,
    /// A point of the line and its unit normal.
    a: P2,
    n: P2,
    /// Distances at or below this count as a kink of the objective.
    tau: f64,
}

impl Star<'_> {
    fn signed(&self, x: P2) -> f64 {
        dot(sub(x, self.a), self.n)
    }

    fn foot(&self, x: P2) -> P2 {
        sub(x, scale(self.n, self.signed(x)))
    }

    fn cost(&self, x: P2) -> f64 {
        let pts: f64 = self
            .pts
            .iter()
            .zip(self.w)
            .map(|(&a, &w)| w * fast_dist(x, a))
            .sum();
        pts + self.wl * self.signed(x).abs()
    }

    /// Gradient of the point terms away from their kinks, and the summed weight of the
    /// points that sit on `x`.
    fn point_pull(&self, x: P2) -> (P2, f64) {
        let mut g = [0.0; 2];
        let mut eta = 0.0;
        let tau2 = self.tau * self.tau;
        for (&a, &w) in self.pts.iter().zip(self.w) {
            let v = sub(x, a);
            let d2 = norm_sq(v);
            if d2 <= tau2 {
                eta += w;
            } else {
                let d = d2.sqrt();
                g = add(g, scale(v, w / d));
            }
        }
        (g, eta)
    }

    /// Minimum-norm element of the subdifferential at `x`: zero exactly when `x` is optimal.
    /// The kink of a point term is a ball of radius `w_i`; the kink of the line term is the
    /// segment `w_line [-1, 1] n`, not a ball, because sliding along the line costs nothing.
    fn min_subgradient(&self, x: P2) -> P2 {
        let (g, eta) = self.point_pull(x);
        let s = self.signed(x);
        let t = if s.abs() <= self.tau {
            (-dot(g, self.n)).clamp(-self.wl, self.wl)
        } else {
            self.wl * s.signum()
        };
        let v = add(g, scale(self.n, t));
        let m = fast_norm(v);
        if m <= eta {
            [0.0; 2]
        } else {
            scale(v, 1.0 - eta / m)
        }
    }

    /// Newton step on the cost at `x`, off every kink: the line term is linear there, and a
    /// point term has Hessian `w (I - u u^T) / d`. None when the Hessian is singular.
    fn newton(&self, x: P2) -> Option<P2> {
        let (mut g, _) = self.point_pull(x);
        g = add(g, scale(self.n, self.wl * self.signed(x).signum()));
        let mut h = [0.0; 3];
        for (&a, &w) in self.pts.iter().zip(self.w) {
            let v = sub(x, a);
            let d2 = norm_sq(v);
            let d = d2.sqrt();
            let k = w / (d2 * d);
            h[0] += k * v[1] * v[1];
            h[1] -= k * v[0] * v[1];
            h[2] += k * v[0] * v[0];
        }
        let det = h[0] * h[2] - h[1] * h[1];
        if !(det > 1e-12 * (h[0] + h[2]).powi(2)) {
            return None;
        }
        Some(sub(
            x,
            [
                (h[2] * g[0] - h[1] * g[1]) / det,
                (h[0] * g[1] - h[1] * g[0]) / det,
            ],
        ))
    }

    /// Weighted mean of the points under the Weiszfeld weights `w_i / |x - a_i|`, and the
    /// sum of those weights.
    fn weiszfeld_mean(&self, x: P2) -> Option<(P2, f64)> {
        let mut m = [0.0; 2];
        let mut c = 0.0;
        let tau2 = self.tau * self.tau;
        for (&a, &w) in self.pts.iter().zip(self.w) {
            let d2 = dist_sq(x, a);
            if d2 > tau2 {
                let wd = w / d2.sqrt();
                m = add(m, scale(a, wd));
                c += wd;
            }
        }
        (c > 0.0).then(|| (scale(m, 1.0 / c), c))
    }
}

const STAR_MAX_ITER: u32 = 100_000;

/// Minimises `sum_i w_i |x - a_i| + w_line dist(x, l)` over the plan point `x` by a
/// Weiszfeld iteration, the shaft being the projection `p = proj_l(x)` on the line `l`
/// through `line[0]` and `line[1]`.
///
/// Off every kink each step minimises the quadratic majoriser
/// `sum_i (w_i / d_i) |x - a_i|^2 + (w_line / delta) (n . x - b)^2`, which keeps the cost
/// non-increasing. The line term is majorised along the normal only, so an iterate near the
/// line still slides along it. On a kink (an iterate on a point, or on the line) the step
/// follows the minimum-norm subgradient, and an iterate close to a point or to the line
/// moves onto it when that point is optimal. The objective is convex, so the stationary
/// point returned is the global minimum.
pub fn weber_with_line(
    points: &[P2],
    weights: &[f64],
    line_weight: f64,
    line: [P2; 2],
) -> Result<StarSolution, MineplanningError> {
    if points.is_empty() || points.len() != weights.len() {
        return Err(invalid(format!(
            "need one weight per point and at least one point; got {} points and {} weights",
            points.len(),
            weights.len()
        )));
    }
    check_finite(
        points
            .iter()
            .flatten()
            .chain(line.iter().flatten())
            .copied(),
        "star points and the standoff line must be finite",
    )?;
    if !weights
        .iter()
        .chain([&line_weight])
        .all(|w| w.is_finite() && *w >= 0.0)
    {
        return Err(invalid("star weights must be finite and >= 0"));
    }
    let dir = sub(line[1], line[0]);
    let len = norm(dir);
    let span = points
        .iter()
        .chain(line.iter())
        .map(|&q| norm(sub(q, points[0])))
        .fold(0.0, f64::max);
    let size = 1.0 + span;
    if !(len > 1e-12 * size) {
        return Err(invalid("the two points of the standoff line coincide"));
    }
    let n = [-dir[1] / len, dir[0] / len];
    let star = Star {
        pts: points,
        w: weights,
        wl: line_weight,
        a: line[0],
        n,
        tau: 1e-12 * size,
    };
    let wsum: f64 = weights.iter().sum();
    let total_w = wsum + line_weight;
    let gtol = 1e-12 * total_w;
    let gtol2 = gtol * gtol;
    let tol = 1e-10 * size;
    let tol2 = tol * tol;
    let snap = 1e-4 * size;
    let snap2 = snap * snap;
    let tau2 = star.tau * star.tau;
    let mut x = if wsum > 0.0 {
        points
            .iter()
            .zip(weights)
            .fold([0.0; 2], |m, (&a, &w)| add(m, scale(a, w / wsum)))
    } else {
        points[0]
    };
    let done = |x: P2, k: u32| StarSolution {
        orepass: x,
        shaft: star.foot(x),
        cost: star.cost(x),
        iterations: k,
    };
    if total_w == 0.0 {
        return Ok(done(x, 0));
    }
    let on_point = |x: P2| points.iter().any(|&a| dist_sq(x, a) <= tau2);
    for k in 0..STAR_MAX_ITER {
        let s = star.signed(x);
        let next = if on_point(x) || s.abs() <= star.tau {
            let g = star.min_subgradient(x);
            let gn2 = norm_sq(g);
            if gn2 <= gtol2 {
                return Ok(done(x, k));
            }
            let gn = gn2.sqrt();
            let (pull, _) = star.point_pull(x);
            let stays_on_line = !on_point(x) && dot(pull, n).abs() <= star.wl;
            match star.weiszfeld_mean(x) {
                // On the line, and the line holds the normal pull: the Weiszfeld step
                // restricted to the line, which majorises the cost along it.
                Some((m, _)) if stays_on_line => star.foot(m),
                _ => {
                    // Leave the kink down the steepest descent direction.
                    let f0 = star.cost(x);
                    let d = scale(g, -1.0 / gn);
                    let mut h = size;
                    loop {
                        let y = add(x, scale(d, h));
                        if star.cost(y) < f0 {
                            break y;
                        }
                        h *= 0.5;
                        if h <= star.tau {
                            return Ok(done(x, k));
                        }
                    }
                }
            }
        } else {
            match star.weiszfeld_mean(x) {
                None => star.foot(x),
                Some((m, c)) => {
                    // (c I + cl n n^T) x = c m + cl b n, with b = n . a on the line.
                    let cl = star.wl / s.abs();
                    let b = dot(star.a, n);
                    let tangential = sub(m, scale(n, dot(m, n)));
                    let normal = (c * dot(m, n) + cl * b) / (c + cl);
                    let weiszfeld = add(tangential, scale(n, normal));
                    // Weiszfeld creeps when the optimum sits close to a point; a Newton step
                    // on the smooth cost replaces it whenever it costs less, so every step
                    // still lowers the cost.
                    match star.newton(x) {
                        Some(y) if star.cost(y) < star.cost(weiszfeld) => y,
                        _ => weiszfeld,
                    }
                }
            }
        };
        let mut kinks = [[0.0; 2]; 2];
        let mut n_kinks = 0usize;
        let mut best_a = points[0];
        let mut best_d2 = dist_sq(next, best_a);
        for &a in &points[1..] {
            let d2 = dist_sq(next, a);
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = a;
            }
        }
        if best_d2 < snap2 {
            kinks[n_kinks] = best_a;
            n_kinks += 1;
        }
        if star.signed(next).abs() < snap {
            kinks[n_kinks] = star.foot(next);
            n_kinks += 1;
        }
        if n_kinks > 0 {
            let next_cost = star.cost(next);
            for &q in &kinks[..n_kinks] {
                if norm_sq(star.min_subgradient(q)) <= gtol2 && star.cost(q) <= next_cost {
                    return Ok(done(q, k + 1));
                }
            }
        }
        if dist_sq(next, x) <= tol2 {
            return Ok(done(next, k + 1));
        }
        x = next;
    }
    Err(solver_err(
        "weiszfeld",
        format!("the shaft and orepass star did not converge in {STAR_MAX_ITER} iterations"),
    ))
}

// ---------------------------------------------------------------------------
// Shaft and orepass location over haul and tipping levels
// ---------------------------------------------------------------------------

/// One decline access point on one level, with the ore mined through it over the life of
/// the mine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessPoint {
    pub xy: P2,
    pub rl: f64,
    pub decline: u32,
    pub tonnes: f64,
}

/// Cost rates of [locate_shaft_and_orepass]. Haulage rates are per tonne-kilometre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaftCostRates {
    pub surface_rl: f64,
    /// Shaft depth below the haul level.
    pub shaft_sump_m: f64,
    pub shaft_cost_per_m: f64,
    pub orepass_cost_per_m: f64,
    pub orepass_fixed_cost: f64,
    /// Level and haulage drive development, `d`.
    pub drive_cost_per_m: f64,
    /// Haulage along the level drives, `h`.
    pub drive_haul_cost_per_tkm: f64,
    pub decline_up_cost_per_tkm: f64,
    pub decline_down_cost_per_tkm: f64,
}

/// One straight tunnel of a star: from an access point (`access`) or, for `None`, from the
/// orepass to the shaft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarTunnel {
    pub access: Option<usize>,
    pub level_rl: f64,
    pub length: f64,
    /// `d + h t`, cost per metre of development plus life-of-mine haulage.
    pub weight: f64,
    pub tonnes: f64,
}

/// One evaluated level tuple: haul level `L1`, optional intermediate tipping level `L2` and
/// optional top tipping level `L3`.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaftCandidate {
    pub haul_rl: f64,
    pub intermediate_rl: Option<f64>,
    pub top_rl: Option<f64>,
    pub shaft_cost: f64,
    pub orepass_cost: f64,
    pub decline_cost: f64,
    pub drive_cost: f64,
    pub orepass: P2,
    pub shaft: P2,
    pub iterations: u32,
    pub tunnels: Vec<StarTunnel>,
}

impl ShaftCandidate {
    pub fn total_cost(&self) -> f64 {
        self.shaft_cost + self.orepass_cost + self.decline_cost + self.drive_cost
    }

    /// Number of orepass tipping levels above the haul level (0, 1 or 2).
    pub fn orepass_tips(&self) -> u8 {
        u8::from(self.intermediate_rl.is_some()) + u8::from(self.top_rl.is_some())
    }
}

/// Every feasible level tuple in enumeration order, and the index of the cheapest (the
/// first one on a tie).
#[derive(Clone, Debug, PartialEq)]
pub struct ShaftLocation {
    pub candidates: Vec<ShaftCandidate>,
    pub best: usize,
}

impl ShaftLocation {
    pub fn best(&self) -> &ShaftCandidate {
        &self.candidates[self.best]
    }
}

/// Shaft and orepass plan position by exhaustive enumeration of the haul level `L1`, the
/// top tipping level `L3 > L1` and the intermediate tipping level `L1 < L2 < L3`, with the
/// extended Fermat-Weber star of [weber_with_line] solved inside each tuple.
///
/// For a tuple, every access point routes its tonnes along its own decline to the cheapest
/// tipping level that decline reaches (up or down at the given rates, over
/// `|dz| sqrt(1 + 1/g^2)` metres of decline at gradient `g`; the lowest level wins a tie).
/// Every decline access on a tipping level is a star point of weight `d + h t`, and the
/// orepass-to-shaft drive has weight `d + h sum(t)`. The shaft costs
/// `shaft_cost_per_m (surface_rl - L1 + shaft_sump_m)`, and an orepass
/// `orepass_cost_per_m (L3 - L1) + orepass_fixed_cost`. A tuple where a decline with ore has
/// no access on any of its levels is skipped. Without an orepass the star point `x` is the
/// junction of the haul-level drives.
pub fn locate_shaft_and_orepass(
    access: &[AccessPoint],
    decline_gradient: &[f64],
    standoff_line: [P2; 2],
    rates: &ShaftCostRates,
) -> Result<ShaftLocation, MineplanningError> {
    if access.is_empty() {
        return Err(invalid("need at least one access point"));
    }
    for (i, a) in access.iter().enumerate() {
        if !(a.xy.iter().all(|v| v.is_finite()) && a.rl.is_finite()) {
            return Err(invalid(format!(
                "access point {i} has a non-finite coordinate"
            )));
        }
        if !(a.tonnes.is_finite() && a.tonnes >= 0.0) {
            return Err(invalid(format!(
                "access point {i}: tonnes must be finite and >= 0; got {}",
                a.tonnes
            )));
        }
        let k = a.decline as usize;
        let Some(&g) = decline_gradient.get(k) else {
            return Err(invalid(format!(
                "access point {i} is on decline {k}, but only {} decline gradients are given",
                decline_gradient.len()
            )));
        };
        if !(g.is_finite() && g > 0.0) {
            return Err(invalid(format!(
                "decline {k}: gradient must be finite and > 0; got {g}"
            )));
        }
        if access[..i]
            .iter()
            .any(|b| b.decline == a.decline && b.rl == a.rl)
        {
            return Err(invalid(format!(
                "decline {k} has two access points on level {}",
                a.rl
            )));
        }
    }
    let total: f64 = access.iter().map(|a| a.tonnes).sum();
    if !(total > 0.0) {
        return Err(invalid("the access points carry no tonnes"));
    }
    let r = rates;
    check_scalars(&[
        ("shaft_sump_m", r.shaft_sump_m, false),
        ("shaft_cost_per_m", r.shaft_cost_per_m, false),
        ("orepass_cost_per_m", r.orepass_cost_per_m, false),
        ("orepass_fixed_cost", r.orepass_fixed_cost, false),
        ("drive_cost_per_m", r.drive_cost_per_m, false),
        ("drive_haul_cost_per_tkm", r.drive_haul_cost_per_tkm, false),
        ("decline_up_cost_per_tkm", r.decline_up_cost_per_tkm, false),
        (
            "decline_down_cost_per_tkm",
            r.decline_down_cost_per_tkm,
            false,
        ),
    ])?;
    let top = access
        .iter()
        .map(|a| a.rl)
        .fold(f64::NEG_INFINITY, f64::max);
    if !(r.surface_rl.is_finite() && r.surface_rl >= top) {
        return Err(invalid(format!(
            "surface_rl must be finite and at or above the highest level {top}; got {}",
            r.surface_rl
        )));
    }
    let mut levels: Vec<f64> = access.iter().map(|a| a.rl).collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let n_levels = levels.len();
    let n_declines = decline_gradient.len();
    let has_ore: Vec<bool> = (0..n_declines)
        .map(|k| {
            access
                .iter()
                .any(|a| a.decline as usize == k && a.tonnes > 0.0)
        })
        .collect();
    // Pre-index level lookup [decline][level_idx] -> Option<access_idx> in O(1).
    let mut level_access = vec![vec![None; n_levels]; n_declines];
    for (ai, a) in access.iter().enumerate() {
        let li = levels
            .binary_search_by(|v| v.total_cmp(&a.rl))
            .expect("access rl is in deduplicated levels");
        level_access[a.decline as usize][li] = Some(ai);
    }
    let per_vertical: Vec<f64> = decline_gradient
        .iter()
        .map(|&g| (1.0 + 1.0 / (g * g)).sqrt())
        .collect();
    let ore_access: Vec<usize> = access
        .iter()
        .enumerate()
        .filter(|(_, a)| a.tonnes > 0.0)
        .map(|(i, _)| i)
        .collect();
    let h = r.drive_haul_cost_per_tkm / 1000.0;
    let up_rate = r.decline_up_cost_per_tkm / 1000.0;
    let down_rate = r.decline_down_cost_per_tkm / 1000.0;
    let w_shaft = r.drive_cost_per_m + h * total;

    // Enumerate tuples in exact (i1, i3, i2) order as fixed-size level index triples.
    let mut tuples: Vec<([usize; 3], usize)> = Vec::new();
    for i1 in 0..n_levels {
        tuples.push(([i1, 0, 0], 1));
        for i3 in i1 + 1..n_levels {
            tuples.push(([i1, i3, 0], 2));
            for i2 in i1 + 1..i3 {
                tuples.push(([i1, i2, i3], 3));
            }
        }
    }

    let eval_tuple = |&(tip_idx, n_tips): &([usize; 3], usize)| -> Result<Option<ShaftCandidate>, MineplanningError> {
        let tip_slice = &tip_idx[..n_tips];
        for k in 0..n_declines {
            if has_ore[k] && tip_slice.iter().all(|&li| level_access[k][li].is_none()) {
                return Ok(None);
            }
        }
        let mut routed = vec![0.0; access.len()];
        let mut decline_cost = 0.0;
        for &ai in &ore_access {
            let a = &access[ai];
            let k = a.decline as usize;
            let pv = per_vertical[k];
            let mut best: Option<(f64, usize)> = None;
            for &li in tip_slice {
                let Some(t) = level_access[k][li] else {
                    continue;
                };
                let dz = levels[li] - a.rl;
                let rate = if dz > 0.0 { up_rate } else { down_rate };
                let c = rate * dz.abs() * pv * a.tonnes;
                if best.is_none_or(|(b, _)| c < b) {
                    best = Some((c, t));
                }
            }
            let (c, t) = best.expect("every decline with ore has a tipping access");
            decline_cost += c;
            routed[t] += a.tonnes;
        }
        let mut star_access = Vec::with_capacity(n_tips * n_declines);
        for &li in tip_slice {
            for per_decline in &level_access {
                if let Some(t) = per_decline[li] {
                    star_access.push(t);
                }
            }
        }
        let pts: Vec<P2> = star_access.iter().map(|&t| access[t].xy).collect();
        let w: Vec<f64> = star_access
            .iter()
            .map(|&t| r.drive_cost_per_m + h * routed[t])
            .collect();
        let sol = weber_with_line(&pts, &w, w_shaft, standoff_line)?;
        let mut tunnels: Vec<StarTunnel> = Vec::with_capacity(star_access.len() + 1);
        for (&t, &weight) in star_access.iter().zip(&w) {
            tunnels.push(StarTunnel {
                access: Some(t),
                level_rl: access[t].rl,
                length: fast_dist(sol.orepass, access[t].xy),
                weight,
                tonnes: routed[t],
            });
        }
        let l1 = levels[tip_idx[0]];
        tunnels.push(StarTunnel {
            access: None,
            level_rl: l1,
            length: fast_dist(sol.orepass, sol.shaft),
            weight: w_shaft,
            tonnes: total,
        });
        let top_rl = (n_tips > 1).then(|| levels[tip_idx[n_tips - 1]]);
        let orepass_cost = top_rl.map_or(0.0, |l3| {
            r.orepass_cost_per_m * (l3 - l1) + r.orepass_fixed_cost
        });
        Ok(Some(ShaftCandidate {
            haul_rl: l1,
            intermediate_rl: (n_tips == 3).then(|| levels[tip_idx[1]]),
            top_rl,
            shaft_cost: r.shaft_cost_per_m * (r.surface_rl - l1 + r.shaft_sump_m),
            orepass_cost,
            decline_cost,
            drive_cost: sol.cost,
            orepass: sol.orepass,
            shaft: sol.shaft,
            iterations: sol.iterations,
            tunnels,
        }))
    };

    let evaluated: Vec<Result<Option<ShaftCandidate>, MineplanningError>> = if tuples.len() >= 16 {
        tuples.par_iter().map(eval_tuple).collect()
    } else {
        tuples.iter().map(eval_tuple).collect()
    };
    let mut candidates = Vec::with_capacity(tuples.len());
    for res in evaluated {
        if let Some(c) = res? {
            candidates.push(c);
        }
    }
    if candidates.is_empty() {
        return Err(invalid(
            "no level tuple gives every decline with ore a tipping access",
        ));
    }
    let mut best = 0;
    for (i, c) in candidates.iter().enumerate() {
        if c.total_cost() < candidates[best].total_cost() {
            best = i;
        }
    }
    Ok(ShaftLocation { candidates, best })
}

// ---------------------------------------------------------------------------
// NPV-optimal access junction (DJPA)
// ---------------------------------------------------------------------------

/// Inputs of [npv_access_junction]: a portal or breakout point `p0`, two drawpoints with
/// lump-sum values realised on arrival, the development cost rate `C`, the advance rate `D`
/// of each face and the annual discount rate `d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JunctionInputs {
    pub portal: [f64; 3],
    pub drawpoints: [[f64; 3]; 2],
    pub values: [f64; 2],
    pub cost_per_m: f64,
    pub advance_m_per_year: f64,
    pub discount_rate: f64,
}

/// Where the optimum lies: on one of the three vertices or inside the triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JunctionCase {
    Portal,
    Drawpoint1,
    Drawpoint2,
    Interior,
}

impl JunctionCase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Portal => "portal",
            Self::Drawpoint1 => "drawpoint_1",
            Self::Drawpoint2 => "drawpoint_2",
            Self::Interior => "interior",
        }
    }
}

/// The junction `s`, the link lengths `(l0, l1, l2)` from the portal and the two
/// drawpoints, the NPV, and the fixed-point iterations (0 at a vertex).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessJunction {
    pub case: JunctionCase,
    pub junction: [f64; 3],
    pub lengths: [f64; 3],
    pub npv: f64,
    pub iterations: u32,
}

const DJPA_EPS: f64 = 1e-12;
const DJPA_MAX_ITER: u32 = 10_000;

/// Centre of the circle through `pa` and `pb` from whose arc on the side of `side` the
/// chord is seen under the angle `theta`.
fn arc_centre(pa: P2, pb: P2, theta: f64, side: P2) -> P2 {
    let m = scale(add(pa, pb), 0.5);
    let c = sub(pb, pa);
    let mut nrm = scale([-c[1], c[0]], 1.0 / norm(c));
    if dot(sub(side, m), nrm) < 0.0 {
        nrm = scale(nrm, -1.0);
    }
    add(m, scale(nrm, 0.5 * norm(c) / theta.tan()))
}

/// NPV-optimal junction of one access from `p0` to two drawpoints under continuous
/// discounting, with the link from `p0` dug first and both branches dug at the same time
/// from the junction.
///
/// `NPV(s) = (V1 + Vc) r^-(l0+l1)/D + (V2 + Vc) r^-(l0+l2)/D - Vc (r^-l0/D + 1)` with
/// `r = 1 + d` and `Vc = C D / ln r`. The vertex tests come first, in the order portal,
/// drawpoint 1, drawpoint 2: a vertex is optimal when the pull of the other two links,
/// weighted `(A + B - C, A, B)`, fits inside the kink of its own link (the critical-angle
/// test of the source written with forces). Otherwise the junction is the fixed point of the
/// two discount equations in `(theta1, theta2)`, the angles at `s` between the branches and
/// between branch 2 and the trunk, started at `2 pi / 3`. Each step places `s` exactly on
/// the two circles that see `p1 p2` under `theta1` and `p2 p0` under `theta2`, in place of
/// the source's arcsine form, which picks the wrong branch when the angle at `p0` or `p1` in
/// the triangles it solves is obtuse. A fixed point outside the triangle, an iteration that
/// leaves the range of the cosine, or a fixed point worth less than a vertex raises a solver
/// error.
pub fn npv_access_junction(inp: &JunctionInputs) -> Result<AccessJunction, MineplanningError> {
    let all = [inp.portal, inp.drawpoints[0], inp.drawpoints[1]];
    check_finite(
        all.iter().flatten().copied(),
        "portal and drawpoints must be finite",
    )?;
    check_scalars(&[
        ("value_1", inp.values[0], false),
        ("value_2", inp.values[1], false),
        ("cost_per_m", inp.cost_per_m, true),
        ("advance_m_per_year", inp.advance_m_per_year, true),
        ("discount_rate", inp.discount_rate, true),
    ])?;
    let [p0, p1, p2] = all;
    let v1 = sub3(p1, p0);
    let v2 = sub3(p2, p0);
    let len1 = dot3(v1, v1).sqrt();
    let size = len1.max(dot3(v2, v2).sqrt());
    if !(len1 > 1e-9 * size) {
        return Err(invalid("the portal and drawpoint 1 coincide"));
    }
    let e1 = v1.map(|c| c / len1);
    let a2 = dot3(v2, e1);
    let w = [v2[0] - a2 * e1[0], v2[1] - a2 * e1[1], v2[2] - a2 * e1[2]];
    let h2 = dot3(w, w).sqrt();
    if !(h2 > 1e-9 * size) {
        return Err(invalid("the portal and the two drawpoints are collinear"));
    }
    let e2 = w.map(|c| c / h2);
    // The triangle in its own plane: p0 at the origin, p1 on the first axis.
    let q = [[0.0, 0.0], [len1, 0.0], [a2, h2]];

    let c = inp.cost_per_m;
    let k = inp.discount_rate.ln_1p() / inp.advance_m_per_year;
    let vc = c / k;
    let npv = |l: [f64; 3]| {
        (inp.values[0] + vc) * (-k * (l[0] + l[1])).exp()
            + (inp.values[1] + vc) * (-k * (l[0] + l[2])).exp()
            - vc * ((-k * l[0]).exp() + 1.0)
    };
    let branch = |v: f64, l: f64| (v * k + c) * (-k * l).exp();
    let lengths = |s: P2| q.map(|qi| norm(sub(s, qi)));
    let at_vertex = |j: usize| {
        let l = lengths(q[j]);
        let (a, b) = (branch(inp.values[0], l[1]), branch(inp.values[1], l[2]));
        let wts = [a + b - c, a, b];
        if wts[j] < 0.0 {
            return false;
        }
        let pull = (0..3).filter(|&i| i != j).fold([0.0; 2], |f, i| {
            add(f, scale(unit(sub(q[j], q[i])), wts[i]))
        });
        norm(pull) <= wts[j]
    };
    for (j, case) in [
        JunctionCase::Portal,
        JunctionCase::Drawpoint1,
        JunctionCase::Drawpoint2,
    ]
    .into_iter()
    .enumerate()
    {
        if at_vertex(j) {
            let l = lengths(q[j]);
            return Ok(AccessJunction {
                case,
                junction: all[j],
                lengths: l,
                npv: npv(l),
                iterations: 0,
            });
        }
    }

    let place = |t1: f64, t2: f64| {
        let ca = arc_centre(q[1], q[2], t1, q[0]);
        let cb = arc_centre(q[2], q[0], t2, q[1]);
        let axis = sub(cb, ca);
        // Both circles pass through q2; the junction is the other intersection, the mirror
        // image of q2 in the line of centres.
        let foot = add(ca, scale(axis, dot(sub(q[2], ca), axis) / dot(axis, axis)));
        sub(scale(foot, 2.0), q[2])
    };
    let (mut t1, mut t2) = (2.0 * PI / 3.0, 2.0 * PI / 3.0);
    let mut iterations = 0;
    loop {
        iterations += 1;
        let l = lengths(place(t1, t2));
        let (a, b) = (branch(inp.values[0], l[1]), branch(inp.values[1], l[2]));
        let cos1 = 1.0 + c * (c - 2.0 * a - 2.0 * b) / (2.0 * a * b);
        let cos2 = -1.0 + c * (c - 2.0 * a) / (2.0 * b * (c - a - b));
        if !(cos1.abs() <= 1.0 + 1e-12 && cos2.abs() <= 1.0 + 1e-12) {
            return Err(solver_err(
                "djpa",
                format!(
                    "the discount equations left the range of the cosine at iteration \
                     {iterations} (cos theta1 = {cos1}, cos theta2 = {cos2})"
                ),
            ));
        }
        let n1 = cos1.clamp(-1.0, 1.0).acos();
        let n2 = cos2.clamp(-1.0, 1.0).acos();
        let done = (n1 - t1).abs() < DJPA_EPS && (n2 - t2).abs() < DJPA_EPS;
        (t1, t2) = (n1, n2);
        if done {
            break;
        }
        if iterations >= DJPA_MAX_ITER {
            return Err(solver_err(
                "djpa",
                format!("the angles did not converge in {DJPA_MAX_ITER} iterations"),
            ));
        }
    }
    let s = place(t1, t2);
    if !s.iter().all(|v| v.is_finite()) {
        return Err(solver_err("djpa", "the fixed point places no junction"));
    }
    // Barycentric weights of p1 and p2 at s.
    let area = q[1][0] * q[2][1] - q[1][1] * q[2][0];
    let b1 = (s[0] * q[2][1] - s[1] * q[2][0]) / area;
    let b2 = (q[1][0] * s[1] - q[1][1] * s[0]) / area;
    let tol = 1e-9;
    if b1 < -tol || b2 < -tol || b1 + b2 > 1.0 + tol {
        return Err(solver_err(
            "djpa",
            "the fixed point lies outside the triangle of the portal and drawpoints",
        ));
    }
    let l = lengths(s);
    let value = npv(l);
    let best_vertex = (0..3)
        .map(|j| npv(lengths(q[j])))
        .fold(f64::NEG_INFINITY, f64::max);
    if value < best_vertex - 1e-12 * best_vertex.abs().max(1.0) {
        return Err(solver_err(
            "djpa",
            "the fixed point is worth less than a vertex, so it is not the maximum",
        ));
    }
    Ok(AccessJunction {
        case: JunctionCase::Interior,
        junction: [0, 1, 2].map(|i| p0[i] + s[0] * e1[i] + s[1] * e2[i]),
        lengths: l,
        npv: value,
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_core::rng::Xoshiro256PlusPlus;

    fn uniform(rng: &mut Xoshiro256PlusPlus, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
    }

    /// Brute force: a 41 x 41 grid search, zoomed 40 times onto its best node.
    fn grid_best(f: impl Fn(P2) -> f64, mut lo: P2, mut hi: P2) -> (P2, f64) {
        let n = 41;
        let mut best = (lo, f(lo));
        for _ in 0..40 {
            for i in 0..n {
                for j in 0..n {
                    let p = [
                        lo[0] + (hi[0] - lo[0]) * i as f64 / (n - 1) as f64,
                        lo[1] + (hi[1] - lo[1]) * j as f64 / (n - 1) as f64,
                    ];
                    let v = f(p);
                    if v < best.1 {
                        best = (p, v);
                    }
                }
            }
            let half = [0.1 * (hi[0] - lo[0]), 0.1 * (hi[1] - lo[1])];
            (lo, hi) = (sub(best.0, half), add(best.0, half));
        }
        best
    }

    fn star_cost(pts: &[P2], w: &[f64], wl: f64, line: [P2; 2], x: P2) -> f64 {
        let d = sub(line[1], line[0]);
        let n = scale([-d[1], d[0]], 1.0 / norm(d));
        let pts_cost: f64 = pts
            .iter()
            .zip(w)
            .map(|(&a, &wi)| wi * norm(sub(x, a)))
            .sum();
        pts_cost + wl * dot(sub(x, line[0]), n).abs()
    }

    #[test]
    fn weiszfeld_star_matches_a_grid_search() {
        let mut rng = Xoshiro256PlusPlus::seed(34);
        for case in 0..300 {
            let m = 1 + (rng.next_u64() % 6) as usize;
            let pts: Vec<P2> = (0..m)
                .map(|_| {
                    [
                        uniform(&mut rng, 0.0, 1000.0),
                        uniform(&mut rng, 0.0, 1000.0),
                    ]
                })
                .collect();
            let mut w: Vec<f64> = (0..m).map(|_| uniform(&mut rng, 0.1, 5.0)).collect();
            if case % 3 == 1 {
                // A dominant point holds the optimum on itself.
                w[0] = 2.0 * w.iter().sum::<f64>();
            }
            let wsum: f64 = w.iter().sum();
            let wl = uniform(&mut rng, 0.05, 1.5) * wsum;
            let a = [
                uniform(&mut rng, -500.0, 1500.0),
                uniform(&mut rng, -500.0, 1500.0),
            ];
            let t = uniform(&mut rng, 0.0, PI);
            let line = [a, add(a, [t.cos(), t.sin()])];
            let sol = weber_with_line(&pts, &w, wl, line).unwrap();
            let f = |x: P2| star_cost(&pts, &w, wl, line, x);
            let (_, brute) = grid_best(f, [-2000.0, -2000.0], [3000.0, 3000.0]);
            assert!((sol.cost - f(sol.orepass)).abs() <= 1e-9 * sol.cost.max(1.0));
            assert!(
                sol.cost <= brute + 1e-9 * brute.max(1.0),
                "case {case}: {} > {brute}",
                sol.cost
            );
            assert!(dot(sub(sol.shaft, line[0]), [-t.sin(), t.cos()]).abs() < 1e-6);
        }
    }

    const BENIGN: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [900.0, 500.0, 0.0], [1000.0, -300.0, 0.0]];

    fn junction_inputs(pts: [[f64; 3]; 3], d: f64) -> JunctionInputs {
        JunctionInputs {
            portal: pts[0],
            drawpoints: [pts[1], pts[2]],
            values: [60.0e6, 40.0e6],
            cost_per_m: 6000.0,
            advance_m_per_year: 1560.0,
            discount_rate: d,
        }
    }

    fn npv_at(inp: &JunctionInputs, s: [f64; 3]) -> f64 {
        let l =
            [inp.portal, inp.drawpoints[0], inp.drawpoints[1]].map(|p| crate::util::dist3(s, p));
        let r = 1.0 + inp.discount_rate;
        let dd = inp.advance_m_per_year;
        let vc = inp.cost_per_m * dd / r.ln();
        (inp.values[0] + vc) * r.powf(-(l[0] + l[1]) / dd)
            + (inp.values[1] + vc) * r.powf(-(l[0] + l[2]) / dd)
            - vc * (r.powf(-l[0] / dd) + 1.0)
    }

    #[test]
    fn djpa_matches_a_grid_search_and_moves_toward_the_portal() {
        let mut previous: Option<AccessJunction> = None;
        for d in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20] {
            let inp = junction_inputs(BENIGN, d);
            let j = npv_access_junction(&inp).unwrap();
            assert_eq!(j.case, JunctionCase::Interior);
            assert!(j.iterations < 200, "{} iterations", j.iterations);
            let (s, neg) = grid_best(
                |p| -npv_at(&inp, [p[0], p[1], 0.0]),
                [-100.0, -400.0],
                [1100.0, 600.0],
            );
            assert!(norm(sub([j.junction[0], j.junction[1]], s)) < 0.05);
            assert!(j.npv >= -neg - 1e-9 * j.npv.abs());
            assert!((j.npv - npv_at(&inp, j.junction)).abs() <= 1e-6);
            if let Some(p) = previous {
                assert!(j.lengths[0] < p.lengths[0] && j.npv < p.npv);
            }
            previous = Some(j);
        }
    }

    #[test]
    fn printed_case_study_coordinates_put_the_junction_on_a_vertex() {
        // AASMP ch. 35 p. 614 coordinates: the angle at (800, 800, 0) is 150 degrees, so the
        // junction is that vertex (KB chapter 04, section 6), not the printed (820, 868, 48).
        let pts = [
            [0.0, 400.0, 400.0],
            [800.0, 800.0, 0.0],
            [1000.0, 1000.0, 0.0],
        ];
        let j = npv_access_junction(&junction_inputs(pts, 0.10)).unwrap();
        assert_eq!(j.case, JunctionCase::Drawpoint1);
        assert!((j.npv / 1e6 - 86.253).abs() < 2e-3);
        let swapped = [pts[0], pts[2], pts[1]];
        let j = npv_access_junction(&junction_inputs(swapped, 0.10)).unwrap();
        assert_eq!(j.case, JunctionCase::Drawpoint2);
        assert!((j.npv / 1e6 - 85.930).abs() < 2e-3);
    }

    #[test]
    fn invalid_inputs_raise() {
        let mut inp = junction_inputs(BENIGN, 0.1);
        inp.discount_rate = 0.0;
        assert!(npv_access_junction(&inp).is_err());
        let line = [[0.0, 0.0], [0.0, 0.0]];
        assert!(weber_with_line(&[[1.0, 1.0]], &[1.0], 1.0, line).is_err());
    }
}
