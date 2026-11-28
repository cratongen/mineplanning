//! Underground development layout: a graded spiral decline in the footwall, level
//! crosscuts, and footwall ore drives past the selected stopes, with stope standoff checks,
//! the development precedence network, centrelines, and swept tunnel solids.

use std::collections::BTreeMap;

use mineplanning_core::{Column, ColumnValues, MineplanningError, Table};
use mineplanning_stope::solid::{
    Parallelepiped, TriMesh, min_norm_sq_over_box, stope_parts, to_world,
};
use mineplanning_stope::{FrameworkKind, StopeFramework, StopeSelectionResult};
use serde::{Deserialize, Serialize};

use crate::dubins::{
    AltitudeCase, Centreline, GradeOptions, Segment, State, Turn, Word, azimuth_of, dubins_3d,
};

/// Geometry and cost rules of a development layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentRules {
    /// `(x, y, z, azimuth_deg)` of the portal or tie-in point.
    pub portal_pose: [f64; 4],
    pub min_radius_m: f64,
    pub max_gradient: f64,
    pub stope_standoff_m: f64,
    pub footwall_drive_offset_m: f64,
    /// `(width, height)` of the rectangular profiles.
    pub decline_profile_m: (f64, f64),
    pub access_profile_m: (f64, f64),
    pub drive_profile_m: (f64, f64),
    pub decline_cost_per_m: f64,
    pub access_cost_per_m: f64,
    pub drive_cost_per_m: f64,
    pub sample_step_m: f64,
}

fn invalid<T>(m: String) -> Result<T, MineplanningError> {
    Err(MineplanningError::InvalidInput(m))
}

impl DevelopmentRules {
    pub fn validate(&self) -> Result<(), MineplanningError> {
        if !self.portal_pose.iter().all(|v| v.is_finite()) {
            return invalid(format!(
                "portal_pose must hold four finite numbers; got {:?}",
                self.portal_pose
            ));
        }
        for (name, v, positive) in [
            ("min_radius_m", self.min_radius_m, true),
            ("max_gradient", self.max_gradient, true),
            ("sample_step_m", self.sample_step_m, true),
            ("stope_standoff_m", self.stope_standoff_m, false),
            (
                "footwall_drive_offset_m",
                self.footwall_drive_offset_m,
                false,
            ),
            ("decline_cost_per_m", self.decline_cost_per_m, false),
            ("access_cost_per_m", self.access_cost_per_m, false),
            ("drive_cost_per_m", self.drive_cost_per_m, false),
        ] {
            let ok = v.is_finite() && if positive { v > 0.0 } else { v >= 0.0 };
            if !ok {
                let want = if positive { "> 0" } else { ">= 0" };
                return invalid(format!("{name} must be finite and {want}; got {v}"));
            }
        }
        for (name, (w, h)) in [
            ("decline_profile_m", self.decline_profile_m),
            ("access_profile_m", self.access_profile_m),
            ("drive_profile_m", self.drive_profile_m),
        ] {
            if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
                return invalid(format!(
                    "{name} must be a positive finite (width, height); got ({w}, {h})"
                ));
            }
            if !(0.5 * w < self.min_radius_m) {
                return invalid(format!(
                    "{name} width {w} needs min_radius_m above {}; got {}",
                    0.5 * w,
                    self.min_radius_m
                ));
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let r: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a DevelopmentRules JSON: {e}"))
        })?;
        r.validate()?;
        Ok(r)
    }
}

/// Heading type of a development segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Heading {
    Decline,
    Access,
    OreDrive,
}

impl Heading {
    /// Category code in the segment table: 0 decline, 1 access, 2 ore drive.
    pub fn code(self) -> i32 {
        match self {
            Self::Decline => 0,
            Self::Access => 1,
            Self::OreDrive => 2,
        }
    }
}

/// One development heading between two network nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevSegment {
    pub heading: Heading,
    /// Level reached (decline) or served (access and ore drive).
    pub level: i32,
    pub from_node: u32,
    pub to_node: u32,
    pub centreline: Centreline,
    pub word: Option<Word>,
    pub altitude_case: Option<AltitudeCase>,
    pub width: f64,
    pub height: f64,
    pub cost_per_m: f64,
    /// Smallest distance from the sampled centreline to any selected stope solid.
    pub min_clearance: f64,
}

impl DevSegment {
    pub fn length(&self) -> f64 {
        self.centreline.length_3d()
    }

    pub fn cost(&self) -> f64 {
        self.cost_per_m * self.length()
    }
}

/// Development metres and costs of one level.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelDevelopment {
    pub level: i32,
    pub elevation: f64,
    pub decline_m: f64,
    pub access_m: f64,
    pub ore_drive_m: f64,
    pub decline_cost: f64,
    pub access_cost: f64,
    pub ore_drive_cost: f64,
}

impl LevelDevelopment {
    /// Decline leg plus crosscut: what opening the level costs.
    pub fn opening_cost(&self) -> f64 {
        self.decline_cost + self.access_cost
    }
}

/// A development layout for one stope selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentLayout {
    pub rules: DevelopmentRules,
    pub segments: Vec<DevSegment>,
    pub levels: Vec<LevelDevelopment>,
    /// Selected stope ids in selection order; stope index `k` is `stope_ids[k]`.
    pub stope_ids: Vec<u32>,
    pub stope_levels: Vec<i32>,
    /// `(successor, predecessor)` segment pairs.
    pub dev_arcs: Vec<(u32, u32)>,
    /// `(stope index, segment)` pairs: the stope needs the segment first.
    pub stope_arcs: Vec<(u32, u32)>,
    pub min_stope_clearance: f64,
    /// Plan position of the decline spiral axis tangent point.
    pub decline_xy: [f64; 2],
    pub strike_azimuth_deg: f64,
    pub footwall_azimuth_deg: f64,
    pub n_nodes: u32,
}

struct Solid {
    level: i32,
    boxes: Vec<(Parallelepiped, [f64; 3], [f64; 3])>,
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Plan strike and footwall unit vectors of the selected stopes.
fn plan_frame(
    fw: &StopeFramework,
    sel: &StopeSelectionResult,
) -> Result<([f64; 2], [f64; 2]), MineplanningError> {
    match &fw.kind {
        FrameworkKind::Planar { strike_deg, .. } => {
            let (u, w) = StopeFramework::planar_axes(*strike_deg);
            Ok(([u[0], u[1]], [-w[0], -w[1]]))
        }
        FrameworkKind::ModelDerived {
            mid_surface_normals,
            ..
        } => {
            let mut n = [0.0, 0.0];
            for c in &sel.selected {
                for i_u in c.u_start_idx..c.u_end_idx {
                    let v = fw.section_normal(mid_surface_normals, i_u, c.level as u32);
                    n[0] += v[0];
                    n[1] += v[1];
                }
            }
            let len = n[0].hypot(n[1]);
            if !(len > 1e-12) {
                return invalid(
                    "the selected stopes have no mean horizontal footwall-to-hangingwall normal"
                        .into(),
                );
            }
            let n = [n[0] / len, n[1] / len];
            Ok(([-n[1], n[0]], [-n[0], -n[1]]))
        }
    }
}

fn stope_solids(sel: &StopeSelectionResult) -> Result<Vec<Solid>, MineplanningError> {
    sel.selected
        .iter()
        .map(|c| {
            let boxes = stope_parts(&sel.framework, &sel.rules, c)?
                .into_iter()
                .map(|(_, b)| {
                    let pp = to_world(&sel.framework, &b)?;
                    let (lo, hi) = pp.aabb();
                    Ok((pp, lo, hi))
                })
                .collect::<Result<Vec<_>, MineplanningError>>()?;
            Ok(Solid {
                level: c.level,
                boxes,
            })
        })
        .collect()
}

/// Exact distance from `p` to the nearest stope solid (0 inside one).
fn point_clearance(p: [f64; 3], solids: &[Solid]) -> f64 {
    let mut best = f64::INFINITY;
    for s in solids {
        for (pp, lo, hi) in &s.boxes {
            let gap: f64 = (0..3)
                .map(|k| (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0).powi(2))
                .sum::<f64>()
                .sqrt();
            if gap >= best {
                continue;
            }
            let c0 = [
                pp.origin[0] - p[0],
                pp.origin[1] - p[1],
                pp.origin[2] - p[2],
            ];
            let d = min_norm_sq_over_box(c0, &pp.edges, &[0.0; 3], &[1.0; 3]).sqrt();
            best = best.min(d);
        }
    }
    best
}

fn clearance(states: &[State], solids: &[Solid]) -> f64 {
    states
        .iter()
        .map(|s| point_clearance(s.p, solids))
        .fold(f64::INFINITY, f64::min)
}

/// A straight level heading from `a` to `b` (same elevation).
fn straight(a: [f64; 3], b: [f64; 3]) -> Centreline {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dy);
    Centreline {
        start: [a[0], a[1], a[2], azimuth_of(dy.atan2(dx))],
        segments: vec![Segment {
            turn: Turn::S,
            plan_length: len,
            radius: 0.0,
            gradient: 0.0,
        }],
    }
}

struct LevelGeom {
    level: i32,
    z: f64,
    a_min: f64,
    a_max: f64,
    b_drive: f64,
    b_junction: f64,
}

/// Bounded number of outward shifts before the layout gives up on a standoff.
const MAX_SHIFTS: usize = 1000;

/// Lay out the decline, level crosscuts, and footwall ore drives for `sel`.
///
/// The decline is a graded spiral whose loops stay on the footwall side of a vertical
/// axis tangent point at the strike midpoint of the selected stopes, `2 R_min` beyond the
/// farthest crosscut junction. Each level with selected stopes gets a waypoint on that
/// axis at its centreline elevation (stope floor plus half the drive height), a graded
/// Dubins crosscut to a junction at the level's strike midpoint, and an ore drive along
/// strike at `footwall_drive_offset_m` past the most footwall-ward point of the level's
/// stopes. Junctions and the decline axis move outward along the footwall normal until
/// every sampled decline and crosscut point keeps `stope_standoff_m` from every stope.
pub fn design_underground_development(
    sel: &StopeSelectionResult,
    rules: &DevelopmentRules,
) -> Result<DevelopmentLayout, MineplanningError> {
    rules.validate()?;
    if sel.selected.is_empty() {
        return invalid("the selection has no stopes; there is nothing to develop".into());
    }
    let (s, f) = plan_frame(&sel.framework, sel)?;
    let solids = stope_solids(sel)?;
    let plan = |a: f64, b: f64, z: f64| [a * s[0] + b * f[0], a * s[1] + b * f[1], z];
    let ab = |p: &[f64; 3]| (dot2([p[0], p[1]], s), dot2([p[0], p[1]], f));
    let (r, step) = (rules.min_radius_m, rules.sample_step_m);
    let (stand, drive_off) = (rules.stope_standoff_m, rules.footwall_drive_offset_m);

    let mut by_level: BTreeMap<i32, (f64, f64, f64, f64)> = BTreeMap::new();
    let mut stope_a: Vec<(f64, f64)> = Vec::with_capacity(solids.len());
    let (mut a_lo_all, mut a_hi_all, mut b_hi_all) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for solid in &solids {
        let e = by_level.entry(solid.level).or_insert((
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ));
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for (pp, _, _) in &solid.boxes {
            for c in pp.corners() {
                let (a, b) = ab(&c);
                e.0 = e.0.min(a);
                e.1 = e.1.max(a);
                e.2 = e.2.max(b);
                e.3 = e.3.min(c[2]);
                range = (range.0.min(a), range.1.max(a));
                a_lo_all = a_lo_all.min(a);
                a_hi_all = a_hi_all.max(a);
                b_hi_all = b_hi_all.max(b);
            }
        }
        stope_a.push(range);
    }

    let mut levels: Vec<LevelGeom> = Vec::with_capacity(by_level.len());
    for (&level, &(a_min, a_max, b_max, z_floor)) in &by_level {
        let z = z_floor + 0.5 * rules.drive_profile_m.1;
        let b_drive = b_max + drive_off;
        let mut b_junction = b_max + stand.max(drive_off);
        let a_mid = 0.5 * (a_min + a_max);
        let mut shifts = 0;
        loop {
            let d = point_clearance(plan(a_mid, b_junction, z), &solids);
            if d >= stand - 1e-9 {
                break;
            }
            shifts += 1;
            if shifts > MAX_SHIFTS {
                return invalid(format!(
                    "level {level}: no crosscut junction keeps the {stand} m standoff"
                ));
            }
            b_junction += stand - d + 1.0;
        }
        levels.push(LevelGeom {
            level,
            z,
            a_min,
            a_max,
            b_drive,
            b_junction,
        });
    }
    let portal_z = rules.portal_pose[2];
    levels.sort_by(|x, y| {
        (x.z - portal_z)
            .abs()
            .total_cmp(&(y.z - portal_z).abs())
            .then(x.level.cmp(&y.level))
    });

    let strike_az = azimuth_of(s[1].atan2(s[0]));
    let footwall_az = azimuth_of(f[1].atan2(f[0]));
    let toward_orebody_az = (footwall_az + 180.0).rem_euclid(360.0);
    let loop_turn = if s[0] * f[1] - s[1] * f[0] > 0.0 {
        Turn::L
    } else {
        Turn::R
    };
    let a_dec = 0.5 * (a_lo_all + a_hi_all);
    let mut b_dec = levels
        .iter()
        .map(|l| l.b_junction)
        .fold(b_hi_all + stand, f64::max)
        + 2.0 * r;

    let decline_opts = GradeOptions {
        min_radius: r,
        max_gradient: rules.max_gradient,
        tunnel_width: rules.decline_profile_m.0,
        loop_turn: Some(loop_turn),
        loops_at_end: true,
    };
    let access_opts = GradeOptions {
        tunnel_width: rules.access_profile_m.0,
        loop_turn: None,
        ..decline_opts
    };

    // The decline starts at the portal, which no shift of the decline can move.
    let portal = [
        rules.portal_pose[0],
        rules.portal_pose[1],
        rules.portal_pose[2],
    ];
    let portal_clear = point_clearance(portal, &solids);
    if portal_clear < stand - 1e-9 {
        return invalid(format!(
            "the portal is {portal_clear} m from the nearest selected stope, inside the \
             {stand} m standoff; move the portal or reduce stope_standoff_m"
        ));
    }
    let mut shifts = 0;
    let (legs, accesses) = loop {
        let mut legs = Vec::with_capacity(levels.len());
        let mut accesses = Vec::with_capacity(levels.len());
        let mut prev = rules.portal_pose;
        let mut worst = f64::INFINITY;
        for l in &levels {
            let w = plan(a_dec, b_dec, l.z);
            let pose = [w[0], w[1], w[2], strike_az];
            let leg = dubins_3d(prev, pose, &decline_opts)?;
            let leg_states = leg.centreline.sample(step);
            let c_leg = clearance(&leg_states, &solids);
            let j = plan(0.5 * (l.a_min + l.a_max), l.b_junction, l.z);
            let acc = dubins_3d(pose, [j[0], j[1], j[2], toward_orebody_az], &access_opts)?;
            let c_acc = clearance(&acc.centreline.sample(step), &solids);
            worst = worst.min(c_leg).min(c_acc);
            legs.push((leg, c_leg));
            accesses.push((acc, c_acc));
            prev = pose;
        }
        if worst >= stand - 1e-9 {
            break (legs, accesses);
        }
        shifts += 1;
        if shifts > MAX_SHIFTS {
            return invalid(format!(
                "no decline position keeps the {stand} m standoff from the selected stopes; \
                 move the portal or reduce stope_standoff_m"
            ));
        }
        b_dec += stand - worst + 1.0;
    };

    // Network nodes: 0 is the portal, then each level's waypoint, junction, drive tee,
    // and drive ends.
    let mut segments: Vec<DevSegment> = Vec::new();
    let mut n_nodes = 1u32;
    let mut new_node = || {
        n_nodes += 1;
        n_nodes - 1
    };
    let mut waypoint = Vec::with_capacity(levels.len());
    let mut prev_node = 0u32;
    for (l, (leg, c)) in levels.iter().zip(&legs) {
        let node = new_node();
        segments.push(DevSegment {
            heading: Heading::Decline,
            level: l.level,
            from_node: prev_node,
            to_node: node,
            centreline: leg.centreline.clone(),
            word: Some(leg.word),
            altitude_case: Some(leg.altitude_case),
            width: rules.decline_profile_m.0,
            height: rules.decline_profile_m.1,
            cost_per_m: rules.decline_cost_per_m,
            min_clearance: *c,
        });
        waypoint.push(node);
        prev_node = node;
    }
    let mut dev_arcs: Vec<(u32, u32)> = (1..levels.len() as u32).map(|i| (i, i - 1)).collect();
    let mut level_drives: BTreeMap<i32, (f64, Vec<(u32, bool)>, u32)> = BTreeMap::new();
    for (i, (l, (acc, c))) in levels.iter().zip(&accesses).enumerate() {
        let a_mid = 0.5 * (l.a_min + l.a_max);
        let junction = new_node();
        let acc_id = segments.len() as u32;
        segments.push(DevSegment {
            heading: Heading::Access,
            level: l.level,
            from_node: waypoint[i],
            to_node: junction,
            centreline: acc.centreline.clone(),
            word: Some(acc.word),
            altitude_case: Some(acc.altitude_case),
            width: rules.access_profile_m.0,
            height: rules.access_profile_m.1,
            cost_per_m: rules.access_cost_per_m,
            min_clearance: *c,
        });
        dev_arcs.push((acc_id, i as u32));
        let mut feeder = (acc_id, junction);
        let ore = |centreline: Centreline, from_node: u32, to_node: u32| {
            let min_clearance = clearance(&centreline.sample(step), &solids);
            DevSegment {
                heading: Heading::OreDrive,
                level: l.level,
                from_node,
                to_node,
                centreline,
                word: None,
                altitude_case: None,
                width: rules.drive_profile_m.0,
                height: rules.drive_profile_m.1,
                cost_per_m: rules.drive_cost_per_m,
                min_clearance,
            }
        };
        let jp = plan(a_mid, l.b_junction, l.z);
        let tee = plan(a_mid, l.b_drive, l.z);
        if l.b_junction - l.b_drive > 1e-9 {
            let node = new_node();
            let id = segments.len() as u32;
            segments.push(ore(straight(jp, tee), junction, node));
            dev_arcs.push((id, feeder.0));
            feeder = (id, node);
        }
        let mut pieces = Vec::with_capacity(2);
        for (end_a, left) in [(l.a_min, true), (l.a_max, false)] {
            if (end_a - a_mid).abs() > 1e-9 {
                let node = new_node();
                let id = segments.len() as u32;
                segments.push(ore(
                    straight(tee, plan(end_a, l.b_drive, l.z)),
                    feeder.1,
                    node,
                ));
                dev_arcs.push((id, feeder.0));
                pieces.push((id, left));
            }
        }
        level_drives.insert(l.level, (a_mid, pieces, feeder.0));
    }

    let mut stope_arcs = Vec::new();
    for (k, (solid, &(a_lo, a_hi))) in solids.iter().zip(&stope_a).enumerate() {
        let (a_mid, pieces, feeder) = &level_drives[&solid.level];
        let tol = 1e-9 * (1.0 + a_mid.abs());
        let mut hit = false;
        for &(id, left) in pieces {
            if (left && a_lo < a_mid - tol) || (!left && a_hi > a_mid + tol) {
                stope_arcs.push((k as u32, id));
                hit = true;
            }
        }
        if !hit {
            stope_arcs.push((k as u32, *feeder));
        }
    }

    let mut summaries: BTreeMap<i32, LevelDevelopment> = levels
        .iter()
        .map(|l| {
            (
                l.level,
                LevelDevelopment {
                    level: l.level,
                    elevation: l.z,
                    decline_m: 0.0,
                    access_m: 0.0,
                    ore_drive_m: 0.0,
                    decline_cost: 0.0,
                    access_cost: 0.0,
                    ore_drive_cost: 0.0,
                },
            )
        })
        .collect();
    for seg in &segments {
        let e = summaries
            .get_mut(&seg.level)
            .expect("segment on a laid-out level");
        let (len, cost) = (seg.length(), seg.cost());
        match seg.heading {
            Heading::Decline => {
                e.decline_m += len;
                e.decline_cost += cost;
            }
            Heading::Access => {
                e.access_m += len;
                e.access_cost += cost;
            }
            Heading::OreDrive => {
                e.ore_drive_m += len;
                e.ore_drive_cost += cost;
            }
        }
    }
    let min_stope_clearance = segments
        .iter()
        .filter(|s| s.heading != Heading::OreDrive)
        .map(|s| s.min_clearance)
        .fold(f64::INFINITY, f64::min);
    let dec = plan(a_dec, b_dec, 0.0);
    Ok(DevelopmentLayout {
        rules: rules.clone(),
        segments,
        levels: summaries.into_values().collect(),
        stope_ids: sel.selected.iter().map(|c| c.id).collect(),
        stope_levels: sel.selected.iter().map(|c| c.level).collect(),
        dev_arcs,
        stope_arcs,
        min_stope_clearance,
        decline_xy: [dec[0], dec[1]],
        strike_azimuth_deg: strike_az,
        footwall_azimuth_deg: footwall_az,
        n_nodes,
    })
}

fn f64_col(name: &str, unit: Option<&str>, values: Vec<f64>) -> Column {
    Column {
        name: name.into(),
        unit: unit.map(Into::into),
        values: ColumnValues::F64(values),
    }
}

fn i32_col(name: &str, values: Vec<i32>) -> Column {
    Column {
        name: name.into(),
        unit: None,
        values: ColumnValues::I32(values),
    }
}

fn i64_col(name: &str, values: Vec<i64>) -> Column {
    Column {
        name: name.into(),
        unit: None,
        values: ColumnValues::I64(values),
    }
}

/// Rectangular `width x height` profile swept along a centreline: one closed outward
/// shell. Each ring is perpendicular to the 3D tangent with its width horizontal.
pub fn sweep_profile(c: &Centreline, width: f64, height: f64, step: f64) -> TriMesh {
    let states = c.sample(step);
    let mut mesh = TriMesh::default();
    let (hw, hh) = (0.5 * width, 0.5 * height);
    for st in &states {
        let n = (1.0 + st.gradient * st.gradient).sqrt();
        let t = [st.psi.cos() / n, st.psi.sin() / n, st.gradient / n];
        let side = [-st.psi.sin(), st.psi.cos(), 0.0];
        // up = t x side, so (side, up, t) is right-handed and up has a positive z.
        let up = [
            t[1] * side[2] - t[2] * side[1],
            t[2] * side[0] - t[0] * side[2],
            t[0] * side[1] - t[1] * side[0],
        ];
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            mesh.coords.push([
                st.p[0] + a * hw * side[0] + b * hh * up[0],
                st.p[1] + a * hw * side[1] + b * hh * up[1],
                st.p[2] + a * hw * side[2] + b * hh * up[2],
            ]);
        }
    }
    let rings = states.len() as u32;
    let v = |i: u32, j: u32| 4 * i + (j % 4);
    for i in 0..rings - 1 {
        for j in 0..4 {
            mesh.triangles.push([v(i, j), v(i, j + 1), v(i + 1, j + 1)]);
            mesh.triangles.push([v(i, j), v(i + 1, j + 1), v(i + 1, j)]);
        }
    }
    let last = rings - 1;
    mesh.triangles.push([v(0, 0), v(0, 2), v(0, 1)]);
    mesh.triangles.push([v(0, 0), v(0, 3), v(0, 2)]);
    mesh.triangles.push([v(last, 0), v(last, 1), v(last, 2)]);
    mesh.triangles.push([v(last, 0), v(last, 2), v(last, 3)]);
    mesh
}

impl DevelopmentLayout {
    pub fn segments_table(&self) -> Table {
        let segs = &self.segments;
        let col = |f: &dyn Fn(&DevSegment) -> f64| segs.iter().map(f).collect::<Vec<f64>>();
        let ends: Vec<[f64; 3]> = segs.iter().map(|s| s.centreline.end().0).collect();
        let min_radius = |s: &DevSegment| {
            s.centreline
                .segments
                .iter()
                .filter(|g| g.turn != Turn::S && g.plan_length > 0.0)
                .map(|g| g.radius)
                .fold(f64::INFINITY, f64::min)
        };
        Table {
            columns: vec![
                i64_col("segment_id", (0..segs.len() as i64).collect()),
                i32_col("kind", segs.iter().map(|s| s.heading.code()).collect()),
                i32_col("level", segs.iter().map(|s| s.level).collect()),
                i64_col(
                    "from_node",
                    segs.iter().map(|s| i64::from(s.from_node)).collect(),
                ),
                i64_col(
                    "to_node",
                    segs.iter().map(|s| i64::from(s.to_node)).collect(),
                ),
                f64_col("length_m", Some("m"), col(&|s| s.length())),
                f64_col(
                    "plan_length_m",
                    Some("m"),
                    col(&|s| s.centreline.plan_length()),
                ),
                f64_col("width_m", Some("m"), col(&|s| s.width)),
                f64_col("height_m", Some("m"), col(&|s| s.height)),
                f64_col("area_m2", Some("m2"), col(&|s| s.width * s.height)),
                f64_col(
                    "volume_m3",
                    Some("m3"),
                    col(&|s| s.width * s.height * s.length()),
                ),
                f64_col("cost", None, col(&|s| s.cost())),
                f64_col("start_x", Some("m"), col(&|s| s.centreline.start[0])),
                f64_col("start_y", Some("m"), col(&|s| s.centreline.start[1])),
                f64_col("start_z", Some("m"), col(&|s| s.centreline.start[2])),
                f64_col("end_x", Some("m"), ends.iter().map(|e| e[0]).collect()),
                f64_col("end_y", Some("m"), ends.iter().map(|e| e[1]).collect()),
                f64_col("end_z", Some("m"), ends.iter().map(|e| e[2]).collect()),
                f64_col(
                    "max_gradient",
                    None,
                    col(&|s| s.centreline.max_centreline_gradient()),
                ),
                f64_col(
                    "max_inside_gradient",
                    None,
                    col(&|s| s.centreline.max_inside_gradient(s.width)),
                ),
                f64_col("min_turn_radius_m", Some("m"), col(&min_radius)),
                f64_col(
                    "min_stope_clearance_m",
                    Some("m"),
                    col(&|s| s.min_clearance),
                ),
                i64_col("target_stope_id", vec![-1; segs.len()]),
            ],
            crs: None,
            length_unit: Some("m".into()),
        }
    }

    pub fn by_level_table(&self) -> Table {
        let l = &self.levels;
        let col = |f: &dyn Fn(&LevelDevelopment) -> f64| l.iter().map(f).collect::<Vec<f64>>();
        Table {
            columns: vec![
                i32_col("level", l.iter().map(|x| x.level).collect()),
                f64_col("elevation_m", Some("m"), col(&|x| x.elevation)),
                f64_col("decline_m", Some("m"), col(&|x| x.decline_m)),
                f64_col("access_m", Some("m"), col(&|x| x.access_m)),
                f64_col("ore_drive_m", Some("m"), col(&|x| x.ore_drive_m)),
                f64_col(
                    "total_m",
                    Some("m"),
                    col(&|x| x.decline_m + x.access_m + x.ore_drive_m),
                ),
                f64_col("decline_cost", None, col(&|x| x.decline_cost)),
                f64_col("access_cost", None, col(&|x| x.access_cost)),
                f64_col("ore_drive_cost", None, col(&|x| x.ore_drive_cost)),
                f64_col("opening_cost", None, col(&|x| x.opening_cost())),
                f64_col(
                    "total_cost",
                    None,
                    col(&|x| x.opening_cost() + x.ore_drive_cost),
                ),
            ],
            crs: None,
            length_unit: Some("m".into()),
        }
    }

    pub fn level_opening_costs(&self) -> BTreeMap<i32, f64> {
        self.levels
            .iter()
            .map(|l| (l.level, l.opening_cost()))
            .collect()
    }

    /// Combined DAG over segments `0..D` and stopes `D..D+M`, as (successor, predecessor).
    pub fn precedence_arcs(&self) -> Vec<(u32, u32)> {
        let d = self.segments.len() as u32;
        self.dev_arcs
            .iter()
            .copied()
            .chain(self.stope_arcs.iter().map(|&(k, s)| (d + k, s)))
            .collect()
    }

    /// Sampled centreline points of every segment, in segment order.
    pub fn centreline_points(&self) -> Vec<Vec<[f64; 3]>> {
        self.segments
            .iter()
            .map(|s| {
                s.centreline
                    .sample(self.rules.sample_step_m)
                    .into_iter()
                    .map(|st| st.p)
                    .collect()
            })
            .collect()
    }

    /// Swept tunnel solids, one closed shell per segment.
    pub fn tunnel_mesh(&self) -> TriMesh {
        let mut mesh = TriMesh::default();
        for s in &self.segments {
            let shell = sweep_profile(&s.centreline, s.width, s.height, self.rules.sample_step_m);
            let base = mesh.coords.len() as u32;
            mesh.coords.extend(shell.coords);
            mesh.triangles
                .extend(shell.triangles.into_iter().map(|t| t.map(|i| i + base)));
        }
        mesh
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a DevelopmentLayout JSON: {e}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swept_volume_matches_area_times_length() {
        let c = Centreline {
            start: [0.0, 0.0, 0.0, 30.0],
            segments: vec![
                Segment {
                    turn: Turn::L,
                    plan_length: 60.0,
                    radius: 25.0,
                    gradient: -0.12,
                },
                Segment {
                    turn: Turn::S,
                    plan_length: 40.0,
                    radius: 0.0,
                    gradient: 0.1,
                },
            ],
        };
        let m = sweep_profile(&c, 5.0, 4.0, 0.5);
        let v = m.signed_volume();
        let expect = 20.0 * c.length_3d();
        assert!((v - expect).abs() < 1e-3 * expect, "{v} vs {expect}");
        let mut edges = std::collections::HashMap::<(u32, u32), i32>::new();
        for t in &m.triangles {
            for e in 0..3 {
                *edges.entry((t[e], t[(e + 1) % 3])).or_default() += 1;
            }
        }
        assert!(
            edges
                .iter()
                .all(|(&(a, b), &n)| n == 1 && edges.get(&(b, a)) == Some(&1))
        );
    }
}
