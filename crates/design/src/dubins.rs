//! Planar Dubins words and graded 3D Dubins paths.
//!
//! Poses are `(x, y, z, azimuth_deg)` with the azimuth clockwise from grid north. Inside the
//! solver headings are counter-clockwise from +x: `psi = pi/2 - azimuth`. A left turn
//! (`L`) is counter-clockwise seen from above.

use std::f64::consts::{PI, TAU};

use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

use crate::util::{bisect, check_scalars, invalid};

/// Kind of one centreline segment: left arc, straight, or right arc.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Turn {
    L,
    S,
    R,
}

impl Turn {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::L => "L",
            Self::S => "S",
            Self::R => "R",
        }
    }
}

/// The six Dubins words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Word {
    Lsl,
    Lsr,
    Rsl,
    Rsr,
    Rlr,
    Lrl,
}

impl Word {
    pub const ALL: [Word; 6] = [
        Word::Lsl,
        Word::Lsr,
        Word::Rsl,
        Word::Rsr,
        Word::Rlr,
        Word::Lrl,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lsl => "LSL",
            Self::Lsr => "LSR",
            Self::Rsl => "RSL",
            Self::Rsr => "RSR",
            Self::Rlr => "RLR",
            Self::Lrl => "LRL",
        }
    }

    pub fn turns(self) -> [Turn; 3] {
        use Turn::*;
        match self {
            Self::Lsl => [L, S, L],
            Self::Lsr => [L, S, R],
            Self::Rsl => [R, S, L],
            Self::Rsr => [R, S, R],
            Self::Rlr => [R, L, R],
            Self::Lrl => [L, R, L],
        }
    }

    fn is_ccc(self) -> bool {
        matches!(self, Self::Rlr | Self::Lrl)
    }
}

/// Altitude regime of a graded path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AltitudeCase {
    Low,
    Medium,
    High,
    FallbackLoop,
}

impl AltitudeCase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::FallbackLoop => "fallback_loop",
        }
    }
}

/// One centreline piece: `plan_length` metres of plan arc (or straight) at plan radius
/// `radius` (0 for a straight) and signed centreline gradient `dz / d(plan length)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub turn: Turn,
    pub plan_length: f64,
    pub radius: f64,
    pub gradient: f64,
}

/// Position, counter-clockwise heading from +x, and gradient at one point of a centreline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub p: [f64; 3],
    pub psi: f64,
    pub gradient: f64,
}

/// A centreline: a start pose and a chain of arcs and straights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Centreline {
    /// `(x, y, z, azimuth_deg)`.
    pub start: [f64; 4],
    pub segments: Vec<Segment>,
}

pub fn heading_of(azimuth_deg: f64) -> f64 {
    PI / 2.0 - azimuth_deg.to_radians()
}

pub fn azimuth_of(psi: f64) -> f64 {
    (90.0 - psi.to_degrees()).rem_euclid(360.0)
}

/// State after `s` plan metres along `seg` from `(x, y, z, psi)`.
pub fn advance(p: [f64; 3], psi: f64, seg: &Segment, s: f64) -> ([f64; 3], f64) {
    let z = p[2] + seg.gradient * s;
    let (sp, cp) = psi.sin_cos();
    let dir = match seg.turn {
        Turn::S => return ([p[0] + s * cp, p[1] + s * sp, z], psi),
        Turn::L => 1.0,
        Turn::R => -1.0,
    };
    let r = seg.radius;
    let (cx, cy) = (p[0] - dir * r * sp, p[1] + dir * r * cp);
    let q = psi + dir * s / r;
    let (sq, cq) = q.sin_cos();
    ([cx + dir * r * sq, cy - dir * r * cq, z], q)
}

impl Centreline {
    pub fn plan_length(&self) -> f64 {
        self.segments.iter().map(|s| s.plan_length).sum()
    }

    pub fn length_3d(&self) -> f64 {
        self.segments
            .iter()
            .map(|s| s.plan_length * (1.0 + s.gradient * s.gradient).sqrt())
            .sum()
    }

    /// Total plan turning angle in radians.
    pub fn turning_angle(&self) -> f64 {
        self.segments
            .iter()
            .filter(|s| s.turn != Turn::S)
            .map(|s| s.plan_length / s.radius)
            .sum()
    }

    /// End state, integrated segment by segment in closed form.
    pub fn end(&self) -> ([f64; 3], f64) {
        let mut p = [self.start[0], self.start[1], self.start[2]];
        let mut psi = heading_of(self.start[3]);
        for seg in &self.segments {
            (p, psi) = advance(p, psi, seg, seg.plan_length);
        }
        (p, psi)
    }

    /// States every `step` plan metres or closer: each segment is cut into equal pieces of
    /// at most `step`, so segment junctions and both ends are always sampled.
    pub fn sample(&self, step: f64) -> Vec<State> {
        let mut p = [self.start[0], self.start[1], self.start[2]];
        let mut psi = heading_of(self.start[3]);
        let valid_step = step.is_finite() && step > 0.0;
        let seg_count = |len: f64| -> usize {
            if valid_step {
                let count = (len / step).ceil();
                if count.is_finite() && count >= 1.0 {
                    count as usize
                } else {
                    1
                }
            } else {
                1
            }
        };
        let total: usize = 1 + self
            .segments
            .iter()
            .filter(|s| s.plan_length > 0.0)
            .map(|s| seg_count(s.plan_length))
            .sum::<usize>();
        let mut out = Vec::with_capacity(total);
        out.push(State {
            p,
            psi,
            gradient: self.segments.first().map_or(0.0, |s| s.gradient),
        });
        for seg in &self.segments {
            if !(seg.plan_length > 0.0) {
                continue;
            }
            let n = seg_count(seg.plan_length);
            let inv_n = 1.0 / n as f64;
            let (sp, cp) = psi.sin_cos();
            match seg.turn {
                Turn::S => {
                    for i in 1..=n {
                        let s = seg.plan_length * (i as f64 * inv_n);
                        out.push(State {
                            p: [p[0] + s * cp, p[1] + s * sp, p[2] + seg.gradient * s],
                            psi,
                            gradient: seg.gradient,
                        });
                    }
                    p = [
                        p[0] + seg.plan_length * cp,
                        p[1] + seg.plan_length * sp,
                        p[2] + seg.gradient * seg.plan_length,
                    ];
                }
                Turn::L | Turn::R => {
                    let dir = if seg.turn == Turn::L { 1.0 } else { -1.0 };
                    let r = seg.radius;
                    let dr = dir * r;
                    let cx = p[0] - dr * sp;
                    let cy = p[1] + dr * cp;
                    let inv_r = dir / r;
                    for i in 1..=n {
                        let s = seg.plan_length * (i as f64 * inv_n);
                        let q = psi + s * inv_r;
                        let (sq, cq) = q.sin_cos();
                        out.push(State {
                            p: [cx + dr * sq, cy - dr * cq, p[2] + seg.gradient * s],
                            psi: q,
                            gradient: seg.gradient,
                        });
                    }
                    let q = psi + seg.plan_length * inv_r;
                    let (sq, cq) = q.sin_cos();
                    p = [
                        cx + dr * sq,
                        cy - dr * cq,
                        p[2] + seg.gradient * seg.plan_length,
                    ];
                    psi = q;
                }
            }
        }
        out
    }

    /// Largest centreline gradient magnitude.
    pub fn max_centreline_gradient(&self) -> f64 {
        self.segments
            .iter()
            .filter(|s| s.plan_length > 0.0)
            .map(|s| s.gradient.abs())
            .fold(0.0, f64::max)
    }

    /// Largest gradient magnitude on the inside wall of a tunnel of width `width`: an arc
    /// of centreline radius `R` has an inside wall of radius `R - width / 2`.
    pub fn max_inside_gradient(&self, width: f64) -> f64 {
        self.segments
            .iter()
            .filter(|s| s.plan_length > 0.0)
            .map(|s| match s.turn {
                Turn::S => s.gradient.abs(),
                _ => s.gradient.abs() * s.radius / (s.radius - 0.5 * width),
            })
            .fold(0.0, f64::max)
    }
}

fn mod2pi(x: f64) -> f64 {
    let m = x.rem_euclid(TAU);
    if m >= TAU { 0.0 } else { m }
}

/// Discriminants in `[-1e-10, 0)` are boundary roundoff and count as zero.
const DISC_TOL: f64 = 1e-10;

#[derive(Clone, Copy)]
struct TrigCache {
    alpha: f64,
    beta: f64,
    sa: f64,
    ca: f64,
    sb: f64,
    cb: f64,
    c_ab: f64,
}

impl TrigCache {
    #[inline]
    fn new(alpha: f64, beta: f64) -> Self {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let c_ab = (alpha - beta).cos();
        Self {
            alpha,
            beta,
            sa,
            ca,
            sb,
            cb,
            c_ab,
        }
    }
}

#[inline]
fn word_params_cached(word: Word, trig: &TrigCache, d: f64) -> Option<(f64, f64, f64)> {
    let TrigCache {
        alpha,
        beta,
        sa,
        ca,
        sb,
        cb,
        c_ab,
    } = *trig;
    let root = |p2: f64| {
        if p2 >= 0.0 {
            Some(p2.sqrt())
        } else if p2 >= -DISC_TOL {
            Some(0.0)
        } else {
            None
        }
    };
    let arc = |c: f64| {
        if c.abs() <= 1.0 + DISC_TOL {
            Some(mod2pi(TAU - c.clamp(-1.0, 1.0).acos()))
        } else {
            None
        }
    };
    match word {
        Word::Lsl => {
            let p = root(2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sa - sb))?;
            let th = (cb - ca).atan2(d + sa - sb);
            Some((mod2pi(th - alpha), p, mod2pi(beta - th)))
        }
        Word::Rsr => {
            let p = root(2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sb - sa))?;
            let th = (ca - cb).atan2(d - sa + sb);
            Some((mod2pi(alpha - th), p, mod2pi(th - beta)))
        }
        Word::Lsr => {
            let p = root(-2.0 + d * d + 2.0 * c_ab + 2.0 * d * (sa + sb))?;
            let th = (-ca - cb).atan2(d + sa + sb) - (-2.0f64).atan2(p);
            Some((mod2pi(th - alpha), p, mod2pi(th - beta)))
        }
        Word::Rsl => {
            let p = root(-2.0 + d * d + 2.0 * c_ab - 2.0 * d * (sa + sb))?;
            let th = (ca + cb).atan2(d - sa - sb) - 2.0f64.atan2(p);
            Some((mod2pi(alpha - th), p, mod2pi(beta - th)))
        }
        Word::Rlr => {
            let p = arc((6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sa - sb)) / 8.0)?;
            let th = (ca - cb).atan2(d - sa + sb);
            let t = mod2pi(alpha - th + 0.5 * p);
            Some((t, p, mod2pi(alpha - beta - t + p)))
        }
        Word::Lrl => {
            let p = arc((6.0 - d * d + 2.0 * c_ab - 2.0 * d * (sa - sb)) / 8.0)?;
            let th = (cb - ca).atan2(d + sa - sb);
            let t = mod2pi(-alpha + th + 0.5 * p);
            Some((t, p, mod2pi(beta - alpha - t + p)))
        }
    }
}

/// Normalized `(t, p, q)` of `word` for local headings `alpha`, `beta` and chord `d`
/// in turning radii, or None when the word does not exist. Every angle comes from a
/// four-quadrant `atan2`, so no word is dropped on the sign of a denominator.
pub fn word_params(word: Word, alpha: f64, beta: f64, d: f64) -> Option<(f64, f64, f64)> {
    let trig = TrigCache::new(alpha, beta);
    word_params_cached(word, &trig, d)
}

/// A planar word evaluated at one turning radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarWord {
    pub word: Word,
    pub radius: f64,
    pub t: f64,
    pub p: f64,
    pub q: f64,
}

impl PlanarWord {
    pub fn length(&self) -> f64 {
        self.radius * (self.t + self.p + self.q)
    }

    /// Plan turning angle in radians.
    pub fn turning(&self) -> f64 {
        if self.word.is_ccc() {
            self.t + self.p + self.q
        } else {
            self.t + self.q
        }
    }

    pub fn segments(&self, g_straight: f64, g_arc: f64) -> Vec<Segment> {
        let params = [self.t, self.p, self.q];
        self.word
            .turns()
            .iter()
            .zip(params)
            .map(|(&turn, x)| Segment {
                turn,
                plan_length: self.radius * x,
                radius: if turn == Turn::S { 0.0 } else { self.radius },
                gradient: if turn == Turn::S { g_straight } else { g_arc },
            })
            .collect()
    }
}

/// Local frame of a pose pair: `(alpha, beta, D)`.
fn local(start: [f64; 4], end: [f64; 4]) -> (f64, f64, f64) {
    let (dx, dy) = (end[0] - start[0], end[1] - start[1]);
    let chord = dx.hypot(dy);
    let phi = if chord > 0.0 { dy.atan2(dx) } else { 0.0 };
    (
        mod2pi(heading_of(start[3]) - phi),
        mod2pi(heading_of(end[3]) - phi),
        chord,
    )
}

fn planar_words_stack(start: [f64; 4], end: [f64; 4], radius: f64) -> [Option<PlanarWord>; 6] {
    if !(radius.is_finite() && radius > 0.0)
        || !start.iter().all(|v| v.is_finite())
        || !end.iter().all(|v| v.is_finite())
    {
        return [None; 6];
    }
    let (alpha, beta, chord) = local(start, end);
    let trig = TrigCache::new(alpha, beta);
    let d = chord / radius;
    let mut out = [None; 6];
    for (i, &word) in Word::ALL.iter().enumerate() {
        out[i] = word_params_cached(word, &trig, d).map(|(t, p, q)| PlanarWord {
            word,
            radius,
            t,
            p,
            q,
        });
    }
    out
}

/// Every admissible planar word at `radius`, in `Word::ALL` order.
pub fn planar_words(start: [f64; 4], end: [f64; 4], radius: f64) -> Vec<PlanarWord> {
    planar_words_stack(start, end, radius)
        .into_iter()
        .flatten()
        .collect()
}

/// Shortest planar Dubins word at `radius`; ties keep the first word in `Word::ALL`.
pub fn shortest_planar(start: [f64; 4], end: [f64; 4], radius: f64) -> PlanarWord {
    let words = planar_words_stack(start, end, radius);
    let mut best: Option<PlanarWord> = None;
    for w in words.into_iter().flatten() {
        if best.is_none_or(|b| w.length() < b.length()) {
            best = Some(w);
        }
    }
    best.expect("at least one planar Dubins word exists for finite poses and positive radius")
}

/// Options of a graded path.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradeOptions {
    pub min_radius: f64,
    pub max_gradient: f64,
    pub tunnel_width: f64,
    /// Turn sense of inserted loops; None follows the arc the loops sit next to.
    pub loop_turn: Option<Turn>,
    /// Insert loops at the end pose instead of the start pose.
    pub loops_at_end: bool,
}

impl GradeOptions {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        check_scalars(&[
            ("min_radius_m", self.min_radius, true),
            ("max_gradient", self.max_gradient, true),
            ("tunnel_width_m", self.tunnel_width, false),
        ])?;
        if !(0.5 * self.tunnel_width < self.min_radius) {
            return Err(invalid(format!(
                "tunnel_width_m / 2 = {} must be below min_radius_m = {}: the inside wall needs a positive radius",
                0.5 * self.tunnel_width,
                self.min_radius
            )));
        }
        if self.loop_turn == Some(Turn::S) {
            return Err(invalid("loop_turn must be L or R"));
        }
        Ok(())
    }

    /// Vertical change of `w` at full inside-edge gradient:
    /// `g (L(R) - W/2 theta_turn)`.
    fn capacity(&self, w: &PlanarWord) -> f64 {
        self.max_gradient * (w.length() - 0.5 * self.tunnel_width * w.turning())
    }

    fn arc_gradient(&self, radius: f64) -> f64 {
        self.max_gradient * (radius - 0.5 * self.tunnel_width) / radius
    }
}

/// A graded 3D Dubins path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DubinsPath3 {
    pub centreline: Centreline,
    pub end_pose: [f64; 4],
    pub word: Word,
    pub altitude_case: AltitudeCase,
    pub options: GradeOptions,
    /// Plan radius of the word's arcs.
    pub turn_radius: f64,
    pub loop_count: u32,
    pub loop_radius: Option<f64>,
    /// Shortest planar Dubins length at `min_radius`.
    pub shortest_planar_length: f64,
}

fn check_pose(name: &str, pose: [f64; 4]) -> Result<(), MineplanningError> {
    if pose.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must hold four finite numbers (x, y, z, azimuth_deg); got {pose:?}"
        )))
    }
}

/// Medium altitude: the word and radius `R >= r` whose capacity equals `|dz|` exactly,
/// found by a 1% geometric scan up to `50 r` and bisection inside the first bracket where
/// the word's `(t, p, q)` change continuously. Shortest plan length wins, then word order.
fn medium_radius(
    start: [f64; 4],
    end: [f64; 4],
    opts: &GradeOptions,
    adz: f64,
) -> Option<PlanarWord> {
    let (alpha, beta, chord) = local(start, end);
    let trig = TrigCache::new(alpha, beta);
    let r = opts.min_radius;
    let eval = |word: Word, radius: f64| {
        word_params_cached(word, &trig, chord / radius).map(|(t, p, q)| PlanarWord {
            word,
            radius,
            t,
            p,
            q,
        })
    };
    let continuous = |a: &PlanarWord, b: &PlanarWord| {
        (a.t - b.t).abs() < 1.0 && (a.p - b.p).abs() < 1.0 && (a.q - b.q).abs() < 1.0
    };
    let steps = (50.0f64.ln() / 1.01f64.ln()).ceil() as i32;
    let mut best: Option<PlanarWord> = None;
    for word in Word::ALL {
        let mut prev = eval(word, r);
        for m in 1..=steps {
            let radius = r * 1.01f64.powi(m);
            let cur = eval(word, radius);
            if let (Some(a), Some(b)) = (prev, cur) {
                let (fa, fb) = (opts.capacity(&a) - adz, opts.capacity(&b) - adz);
                if fa * fb <= 0.0 && continuous(&a, &b) {
                    let (mut lo, mut hi) = (a, b);
                    let mut ok = true;
                    for _ in 0..60 {
                        let mid = 0.5 * (lo.radius + hi.radius);
                        let Some(c) = eval(word, mid) else {
                            ok = false;
                            break;
                        };
                        if !(continuous(&lo, &c) && continuous(&c, &hi)) {
                            ok = false;
                            break;
                        }
                        if (opts.capacity(&lo) - adz) * (opts.capacity(&c) - adz) <= 0.0 {
                            hi = c;
                        } else {
                            lo = c;
                        }
                        if hi.radius - lo.radius <= 1e-14 * hi.radius {
                            break;
                        }
                    }
                    let pick =
                        if (opts.capacity(&lo) - adz).abs() <= (opts.capacity(&hi) - adz).abs() {
                            lo
                        } else {
                            hi
                        };
                    if ok && (opts.capacity(&pick) - adz).abs() <= 1e-9 * adz.max(1.0) {
                        if best.is_none_or(|b| pick.length() < b.length()) {
                            best = Some(pick);
                        }
                        break;
                    }
                }
            }
            prev = cur;
        }
    }
    best
}

/// Medium altitude when no radius brackets the climb: a detour arc of radius `r` and
/// angle `phi` turning `turn`, prepended at the start pose (or appended before the end
/// pose), followed (or preceded) by the shortest planar word at `r`. The total plan length
/// `r phi + D(phi)` never decreases with `phi` (the detour can always be retraced), runs
/// from `L` at `phi = 0` to at least `L + 2 pi r` at `phi = 2 pi`, and is bisected on the
/// first bracket of a 360-step scan; a bracket that straddles a jump of the Dubins distance
/// is rejected by the final residual check.
fn medium_detour(
    start: [f64; 4],
    end: [f64; 4],
    opts: &GradeOptions,
    adz: f64,
) -> Option<(Turn, bool, f64, PlanarWord)> {
    let r = opts.min_radius;
    let arc_cap = |phi: f64| opts.max_gradient * (r - 0.5 * opts.tunnel_width) * phi;
    let flip = |t: Turn| if t == Turn::L { Turn::R } else { Turn::L };
    let mut best: Option<(f64, Turn, bool, f64, PlanarWord)> = None;
    for at_end in [false, true] {
        for turn in [Turn::L, Turn::R] {
            let eval = |phi: f64| {
                let w = if at_end {
                    // Retrace the detour backwards from the end pose.
                    let back = Segment {
                        turn: flip(turn),
                        plan_length: r * phi,
                        radius: r,
                        gradient: 0.0,
                    };
                    let (p, psi) = advance(
                        [end[0], end[1], 0.0],
                        heading_of(end[3]) + PI,
                        &back,
                        back.plan_length,
                    );
                    shortest_planar(start, [p[0], p[1], 0.0, azimuth_of(psi - PI)], r)
                } else {
                    let seg = Segment {
                        turn,
                        plan_length: r * phi,
                        radius: r,
                        gradient: 0.0,
                    };
                    let (p, psi) = advance(
                        [start[0], start[1], 0.0],
                        heading_of(start[3]),
                        &seg,
                        seg.plan_length,
                    );
                    shortest_planar([p[0], p[1], 0.0, azimuth_of(psi)], end, r)
                };
                (arc_cap(phi) + opts.capacity(&w) - adz, w)
            };
            let n = 360;
            let mut lo = 0.0;
            let mut f_lo = eval(0.0).0;
            for m in 1..=n {
                let hi = TAU * m as f64 / n as f64;
                let f_hi = eval(hi).0;
                if f_lo <= 0.0 && f_hi >= 0.0 {
                    let (a, b) = bisect(lo, hi, 60, 0.0, |mid| eval(mid).0 > 0.0);
                    let (fa, wa) = eval(a);
                    let (fb, wb) = eval(b);
                    let (phi, f, w) = if fa.abs() <= fb.abs() {
                        (a, fa, wa)
                    } else {
                        (b, fb, wb)
                    };
                    if f.abs() <= 1e-9 * adz.max(1.0) {
                        let len = r * phi + w.length();
                        if best.as_ref().is_none_or(|bst| len < bst.0) {
                            best = Some((len, turn, at_end, phi, w));
                        }
                    }
                    break;
                }
                lo = hi;
                f_lo = f_hi;
            }
        }
    }
    best.map(|(_, turn, at_end, phi, w)| (turn, at_end, phi, w))
}

/// Shortest-plan graded path from `start` to `end` under curvature `1 / min_radius` and
/// inside-edge gradient `max_gradient` (Chitsaz-LaValle low, medium, and high altitude).
pub fn dubins_3d(
    start: [f64; 4],
    end: [f64; 4],
    opts: &GradeOptions,
) -> Result<DubinsPath3, MineplanningError> {
    check_pose("start_pose", start)?;
    check_pose("end_pose", end)?;
    opts.validate()?;
    let r = opts.min_radius;
    let g = opts.max_gradient;
    let half_w = 0.5 * opts.tunnel_width;
    let shortest = shortest_planar(start, end, r);
    let dz = end[2] - start[2];
    let adz = dz.abs();
    let sign = if dz < 0.0 { -1.0 } else { 1.0 };
    let cap = opts.capacity(&shortest);
    let scaled = |w: &PlanarWord, total_cap: f64| {
        let eta = if total_cap > 0.0 {
            adz / total_cap
        } else {
            0.0
        };
        (
            eta,
            w.segments(sign * eta * g, sign * eta * opts.arc_gradient(w.radius)),
        )
    };
    let loop_turn = |w: &PlanarWord| {
        opts.loop_turn.unwrap_or(if opts.loops_at_end {
            w.word.turns()[2]
        } else {
            w.word.turns()[0]
        })
    };
    let with_loops = |mut segs: Vec<Segment>, lp: Segment| {
        if opts.loops_at_end {
            segs.push(lp);
            segs
        } else {
            let mut out = vec![lp];
            out.extend(segs);
            out
        }
    };
    let loop_capacity = TAU * g * (r - half_w);
    let (word_used, case, segments, loop_count, loop_radius) = if adz <= cap {
        let (_, segs) = scaled(&shortest, cap);
        (shortest, AltitudeCase::Low, segs, 0, None)
    } else if adz - cap >= loop_capacity {
        let excess = adz - cap;
        let k = (excess / loop_capacity).floor().max(1.0);
        let rl = half_w + excess / (TAU * k * g);
        let segs = shortest.segments(sign * g, sign * opts.arc_gradient(r));
        let lp = Segment {
            turn: loop_turn(&shortest),
            plan_length: TAU * k * rl,
            radius: rl,
            gradient: sign * opts.arc_gradient(rl),
        };
        (
            shortest,
            AltitudeCase::High,
            with_loops(segs, lp),
            k as u32,
            Some(rl),
        )
    } else if let Some(w) = medium_radius(start, end, opts, adz) {
        let (_, segs) = scaled(&w, opts.capacity(&w));
        (w, AltitudeCase::Medium, segs, 0, None)
    } else if let Some((turn, at_end, phi, w)) = medium_detour(start, end, opts, adz) {
        let total = opts.capacity(&w) + g * (r - half_w) * phi;
        let (eta, mut segs) = scaled(&w, total);
        let arc = Segment {
            turn,
            plan_length: r * phi,
            radius: r,
            gradient: sign * eta * opts.arc_gradient(r),
        };
        if at_end {
            segs.push(arc);
        } else {
            segs.insert(0, arc);
        }
        (w, AltitudeCase::Medium, segs, 0, None)
    } else {
        let total = cap + loop_capacity;
        let (eta, segs) = scaled(&shortest, total);
        let lp = Segment {
            turn: loop_turn(&shortest),
            plan_length: TAU * r,
            radius: r,
            gradient: sign * eta * opts.arc_gradient(r),
        };
        (
            shortest,
            AltitudeCase::FallbackLoop,
            with_loops(segs, lp),
            1,
            Some(r),
        )
    };
    Ok(DubinsPath3 {
        centreline: Centreline { start, segments },
        end_pose: end,
        word: word_used.word,
        altitude_case: case,
        options: *opts,
        turn_radius: word_used.radius,
        loop_count,
        loop_radius,
        shortest_planar_length: shortest.length(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(w: f64) -> GradeOptions {
        GradeOptions {
            min_radius: 25.0,
            max_gradient: 1.0 / 7.0,
            tunnel_width: w,
            loop_turn: None,
            loops_at_end: false,
        }
    }

    #[test]
    fn textbook_planar_lengths() {
        let r = 25.0;
        let s = shortest_planar([0.0, 0.0, 0.0, 0.0], [0.0, 100.0, 0.0, 0.0], r);
        assert!((s.length() - 100.0).abs() < 1e-12);
        // Quarter turn to the east (right) at exactly one radius.
        let q = shortest_planar([0.0, 0.0, 0.0, 0.0], [r, r, 0.0, 90.0], r);
        assert!((q.length() - PI * r / 2.0).abs() < 1e-9, "{}", q.length());
        let u = shortest_planar([0.0, 0.0, 0.0, 0.0], [2.0 * r, 0.0, 0.0, 180.0], r);
        assert!((u.length() - PI * r).abs() < 1e-9, "{}", u.length());
    }

    #[test]
    fn graded_paths_land_on_target_with_the_plan_length_bound() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for w in [0.0, 5.0] {
            let o = opts(w);
            for _ in 0..300 {
                let a = [0.0, 0.0, 0.0, 360.0 * rnd()];
                let b = [
                    400.0 * rnd() - 200.0,
                    400.0 * rnd() - 200.0,
                    160.0 * rnd() - 80.0,
                    360.0 * rnd(),
                ];
                let path = dubins_3d(a, b, &o).unwrap();
                let (p, psi) = path.centreline.end();
                for k in 0..3 {
                    assert!((p[k] - b[k]).abs() < 1e-7, "{p:?} vs {b:?}");
                }
                let dpsi = mod2pi(psi - heading_of(b[3]));
                assert!(dpsi.min(TAU - dpsi) < 1e-7);
                assert!(path.centreline.max_inside_gradient(w) <= o.max_gradient * (1.0 + 1e-9));
                assert!(
                    path.centreline
                        .segments
                        .iter()
                        .all(|s| s.turn == Turn::S || s.radius >= o.min_radius * (1.0 - 1e-12))
                );
                if path.altitude_case != AltitudeCase::FallbackLoop {
                    let theta = path.centreline.turning_angle();
                    let lstar = (b[2] - a[2]).abs() / o.max_gradient + 0.5 * w * theta;
                    let plan = path.centreline.plan_length();
                    let expect = path.shortest_planar_length.max(lstar);
                    if path.altitude_case == AltitudeCase::Low {
                        assert!((plan - path.shortest_planar_length).abs() < 1e-9 * plan.max(1.0));
                    } else {
                        assert!((plan - lstar).abs() < 1e-6, "{plan} vs {lstar}");
                    }
                    if w == 0.0 {
                        assert!((plan - expect).abs() < 1e-6, "{plan} vs {expect}");
                    }
                }
            }
        }
    }
}
