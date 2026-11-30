use mineplanning_design::{
    DevelopmentLayout, DevelopmentRules, DubinsPath3, GradeOptions, Turn,
    design_underground_development, dubins_3d,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use serde::{Deserialize, Serialize};

use crate::selection::PyStopeSelectionResult;
use crate::stope::{PyStopeFramework, core_table_to_py};
use crate::{frozen, invalid, to_py};

fn points_array<'py>(py: Python<'py>, pts: Vec<[f64; 3]>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = pts.len();
    let a = PyArray1::from_vec(py, pts.into_iter().flatten().collect()).reshape([n, 3])?;
    a.getattr("flags")?.setattr("writeable", false)?;
    Ok(a)
}

fn pairs<'py>(py: Python<'py>, p: &[(u32, u32)]) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let flat: Vec<u32> = p.iter().flat_map(|&(a, b)| [a, b]).collect();
    let array = PyArray1::from_vec(py, flat).reshape([p.len(), 2])?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

fn check_step(step: f64) -> PyResult<()> {
    if step.is_finite() && step > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "sample_step_m must be finite and > 0; got {step}"
        )))
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct PathJson {
    path: DubinsPath3,
    sample_step_m: f64,
}

/// A shortest path between two poses under a turning radius and, in 3D, a gradient limit.
///
/// `segments` lists each turn or straight as `(turn, length, radius, gradient)`. `loop_count`
/// counts the loops a steep climb adds, and `points` samples the centreline.
#[pyclass(
    module = "mineplanning",
    name = "DubinsPath3D",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyDubinsPath3D {
    inner: DubinsPath3,
    step: f64,
}

/// A graded 3D Dubins path: a planar Dubins word of arcs and straights at bounded
/// curvature, lifted to 3D at bounded inside-edge gradient.
#[pymethods]
impl PyDubinsPath3D {
    /// `"LSL"`, `"LSR"`, `"RSL"`, `"RSR"`, `"RLR"`, or `"LRL"`.
    #[getter]
    fn word(&self) -> &'static str {
        self.inner.word.as_str()
    }

    /// `"low"`, `"medium"`, `"high"`, or `"fallback_loop"`.
    #[getter]
    fn altitude_case(&self) -> &'static str {
        self.inner.altitude_case.as_str()
    }

    /// Plan length of the whole path, loops included, in metres.
    #[getter]
    fn planar_length_m(&self) -> f64 {
        self.inner.centreline.plan_length()
    }

    /// Shortest planar Dubins length between the two poses at `min_radius_m`.
    #[getter]
    fn shortest_planar_length_m(&self) -> f64 {
        self.inner.shortest_planar_length
    }

    /// Length along the 3D centreline in metres.
    #[getter]
    fn total_3d_length_m(&self) -> f64 {
        self.inner.centreline.length_3d()
    }

    /// Plan radius of the word's arcs (above `min_radius_m` in the medium case).
    #[getter]
    fn turn_radius_m(&self) -> f64 {
        self.inner.turn_radius
    }

    #[getter]
    fn loop_count(&self) -> u32 {
        self.inner.loop_count
    }

    #[getter]
    fn loop_radius_m(&self) -> Option<f64> {
        self.inner.loop_radius
    }

    /// Total plan turning angle in radians, loops included.
    #[getter]
    fn turning_angle_rad(&self) -> f64 {
        self.inner.centreline.turning_angle()
    }

    #[getter]
    fn max_centreline_gradient(&self) -> f64 {
        self.inner.centreline.max_centreline_gradient()
    }

    /// Largest gradient on the inside wall of the tunnel, `|g| R / (R - W/2)` on arcs.
    #[getter]
    fn max_inside_gradient(&self) -> f64 {
        self.inner
            .centreline
            .max_inside_gradient(self.inner.options.tunnel_width)
    }

    #[getter]
    fn min_radius_m(&self) -> f64 {
        self.inner.options.min_radius
    }

    #[getter]
    fn max_gradient(&self) -> f64 {
        self.inner.options.max_gradient
    }

    #[getter]
    fn tunnel_width_m(&self) -> f64 {
        self.inner.options.tunnel_width
    }

    #[getter]
    fn start_pose(&self) -> (f64, f64, f64, f64) {
        let s = self.inner.centreline.start;
        (s[0], s[1], s[2], s[3])
    }

    #[getter]
    fn end_pose(&self) -> (f64, f64, f64, f64) {
        let e = self.inner.end_pose;
        (e[0], e[1], e[2], e[3])
    }

    /// Pieces in path order as `(turn, plan_length_m, radius_m, gradient)`: `turn` is
    /// `"L"` (counter-clockwise from above), `"S"`, or `"R"`; `radius_m` is 0 on a
    /// straight; `gradient` is the signed centreline `dz` per plan metre.
    #[getter]
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<(&'static str, f64, f64, f64)> = self
            .inner
            .centreline
            .segments
            .iter()
            .map(|s| (s.turn.as_str(), s.plan_length, s.radius, s.gradient))
            .collect();
        PyTuple::new(py, items)
    }

    /// Centreline points, shape `(n, 3)`, every `sample_step_m` plan metres or closer
    /// (each piece is cut into equal parts, so piece junctions and both ends are included).
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pts = self
            .inner
            .centreline
            .sample(self.step)
            .into_iter()
            .map(|s| s.p)
            .collect();
        points_array(py, pts)
    }

    #[getter]
    fn sample_step_m(&self) -> f64 {
        self.step
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&PathJson {
            path: self.inner.clone(),
            sample_step_m: self.step,
        })
        .map_err(|e| invalid(e.to_string()))
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let p: PathJson = serde_json::from_str(json_str)
            .map_err(|e| invalid(format!("not a DubinsPath3D JSON: {e}")))?;
        check_step(p.sample_step_m)?;
        p.path.options.validate().map_err(to_py)?;
        Ok(Self {
            inner: p.path,
            step: p.sample_step_m,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "DubinsPath3D(word={:?}, altitude_case={:?}, planar_length_m={:.3}, loop_count={})",
            self.inner.word.as_str(),
            self.inner.altitude_case.as_str(),
            self.inner.centreline.plan_length(),
            self.inner.loop_count
        )
    }
}

/// Shortest-plan graded path between two oriented 3D poses.
///
/// Parameters
/// ----------
/// start_pose, end_pose
///     `(x, y, z, azimuth_deg)` with the azimuth clockwise from grid north.
/// min_radius_m
///     Minimum plan turning radius of the centreline.
/// max_gradient
///     Maximum gradient on the inside wall of the tunnel (rise over plan run).
/// tunnel_width_m
///     Tunnel width W; arcs of centreline radius R run at most `g (R - W/2) / R` so the
///     inside wall stays at `max_gradient`. 0 grades the centreline itself.
/// sample_step_m
///     Plan spacing of `points`.
/// loop_turn
///     `"L"` or `"R"` for the turn sense of inserted helical loops; None follows the
///     first arc (loops at the start) or the last arc (loops at the end) of the word.
/// loops_at
///     `"start"` or `"end"`: the pose where helical loops are inserted.
///
/// Returns
/// -------
/// DubinsPath3D
///     Low altitude keeps the planar word and scales its gradient. High altitude adds
///     whole loops of radius `R_l` in `[r, 2r - W/2)`. Medium altitude raises the turn
///     radius of one word until its grade capacity equals `|dz|`, or, when no radius up to
///     `50 r` brackets the climb, adds a detour arc of radius r at one end and sizes its
///     angle so the climb fits. Plan length is `max(L_planar, |dz| / g + W/2 theta)` with
///     `theta` the plan turning angle, except in the `"fallback_loop"` case (both medium
///     searches fail), which adds one loop of radius r at a lower gradient.
///
/// Raises
/// ------
/// InvalidInput
///     On a non-finite pose, a non-positive radius, gradient, or step, or
///     `tunnel_width_m / 2 >= min_radius_m`.
///
/// Examples
/// --------
/// >>> import mineplanning as mp
/// >>> p = mp.dubins_path_3d((0, 0, 0, 0), (0, 100, -10, 0), max_gradient=0.2)
/// >>> p.word, p.altitude_case, round(p.planar_length_m, 6)
/// ('LSL', 'low', 100.0)
#[pyfunction]
#[pyo3(signature = (start_pose, end_pose, *, min_radius_m = 25.0, max_gradient = 1.0 / 7.0, tunnel_width_m = 0.0, sample_step_m = 3.0, loop_turn = None, loops_at = "start"))]
fn dubins_path_3d(
    start_pose: (f64, f64, f64, f64),
    end_pose: (f64, f64, f64, f64),
    min_radius_m: f64,
    max_gradient: f64,
    tunnel_width_m: f64,
    sample_step_m: f64,
    loop_turn: Option<&str>,
    loops_at: &str,
) -> PyResult<PyDubinsPath3D> {
    check_step(sample_step_m)?;
    let loop_turn = match loop_turn {
        None => None,
        Some("L") => Some(Turn::L),
        Some("R") => Some(Turn::R),
        Some(other) => {
            return Err(invalid(format!(
                "loop_turn {other:?} is not \"L\" or \"R\""
            )));
        }
    };
    let loops_at_end = match loops_at {
        "start" => false,
        "end" => true,
        other => {
            return Err(invalid(format!(
                "loops_at {other:?} is not \"start\" or \"end\""
            )));
        }
    };
    let opts = GradeOptions {
        min_radius: min_radius_m,
        max_gradient,
        tunnel_width: tunnel_width_m,
        loop_turn,
        loops_at_end,
    };
    let s = [start_pose.0, start_pose.1, start_pose.2, start_pose.3];
    let e = [end_pose.0, end_pose.1, end_pose.2, end_pose.3];
    let inner = dubins_3d(s, e, &opts).map_err(to_py)?;
    Ok(PyDubinsPath3D {
        inner,
        step: sample_step_m,
    })
}

/// Shortest planar Dubins path between two oriented plan poses, at elevation 0.
///
/// Parameters
/// ----------
/// start_pose, end_pose
///     `(x, y, azimuth_deg)` with the azimuth clockwise from grid north.
/// min_radius_m
///     Minimum turning radius.
/// sample_step_m
///     Plan spacing of `points`.
///
/// Returns
/// -------
/// DubinsPath3D
///     The shortest of the six words, with zero gradient.
///
/// Examples
/// --------
/// >>> import mineplanning as mp
/// >>> round(mp.dubins_path_2d((0, 0, 0), (50, 0, 180), min_radius_m=25).planar_length_m, 6)
/// 78.539816
#[pyfunction]
#[pyo3(signature = (start_pose, end_pose, *, min_radius_m = 25.0, sample_step_m = 3.0))]
fn dubins_path_2d(
    start_pose: (f64, f64, f64),
    end_pose: (f64, f64, f64),
    min_radius_m: f64,
    sample_step_m: f64,
) -> PyResult<PyDubinsPath3D> {
    dubins_path_3d(
        (start_pose.0, start_pose.1, 0.0, start_pose.2),
        (end_pose.0, end_pose.1, 0.0, end_pose.2),
        min_radius_m,
        1.0,
        0.0,
        sample_step_m,
        None,
        "start",
    )
}

/// Rules for an underground development layout.
///
/// They hold the portal pose, the heading profiles and costs per metre of the decline, accesses
/// and ore drives, the turning radius, the stope standoff and the footwall drive offset.
#[pyclass(
    module = "mineplanning",
    name = "DevelopmentRules",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyDevelopmentRules {
    pub(crate) inner: DevelopmentRules,
}

/// Geometry and cost rules of an underground development layout.
#[pymethods]
impl PyDevelopmentRules {
    /// Parameters
    /// ----------
    /// portal_pose
    ///     `(x, y, z, azimuth_deg)` of the portal or tie-in point the decline starts from.
    /// min_radius_m
    ///     Minimum plan turning radius of every centreline.
    /// max_gradient
    ///     Maximum inside-edge gradient of declines (rise over plan run).
    /// stope_standoff_m
    ///     Minimum distance from decline and crosscut centrelines to every selected stope
    ///     solid (core plus dilution skins).
    /// footwall_drive_offset_m
    ///     Plan distance from the most footwall-ward point of a level's stopes to its ore
    ///     drive centreline.
    /// decline_profile_m, access_profile_m, drive_profile_m
    ///     Rectangular `(width, height)` profiles; each width must stay below
    ///     `2 min_radius_m`.
    /// decline_cost_per_m, access_cost_per_m, drive_cost_per_m
    ///     Cost per metre of 3D centreline length.
    /// sample_step_m
    ///     Plan spacing of centreline samples for clearance checks, strings, and solids.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     On a non-finite value, a non-positive radius, gradient, step, or profile, a
    ///     negative standoff, offset, or cost, or a profile wider than `2 min_radius_m`.
    ///
    /// Examples
    /// --------
    /// >>> import mineplanning as mp
    /// >>> r = mp.DevelopmentRules(portal_pose=(0, 0, 100, 90), stope_standoff_m=20, footwall_drive_offset_m=15)
    /// >>> r.min_radius_m, round(r.max_gradient, 6)
    /// (25.0, 0.142857)
    #[new]
    #[pyo3(signature = (*, portal_pose, min_radius_m = 25.0, max_gradient = 1.0 / 7.0, stope_standoff_m, footwall_drive_offset_m, decline_profile_m = (5.5, 5.5), access_profile_m = (5.0, 5.0), drive_profile_m = (4.5, 4.5), decline_cost_per_m = 6500.0, access_cost_per_m = 5500.0, drive_cost_per_m = 4800.0, sample_step_m = 3.0))]
    fn new(
        portal_pose: (f64, f64, f64, f64),
        min_radius_m: f64,
        max_gradient: f64,
        stope_standoff_m: f64,
        footwall_drive_offset_m: f64,
        decline_profile_m: (f64, f64),
        access_profile_m: (f64, f64),
        drive_profile_m: (f64, f64),
        decline_cost_per_m: f64,
        access_cost_per_m: f64,
        drive_cost_per_m: f64,
        sample_step_m: f64,
    ) -> PyResult<Self> {
        let inner = DevelopmentRules {
            portal_pose: [portal_pose.0, portal_pose.1, portal_pose.2, portal_pose.3],
            min_radius_m,
            max_gradient,
            stope_standoff_m,
            footwall_drive_offset_m,
            decline_profile_m,
            access_profile_m,
            drive_profile_m,
            decline_cost_per_m,
            access_cost_per_m,
            drive_cost_per_m,
            sample_step_m,
        };
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn portal_pose(&self) -> (f64, f64, f64, f64) {
        let p = self.inner.portal_pose;
        (p[0], p[1], p[2], p[3])
    }

    #[getter]
    fn min_radius_m(&self) -> f64 {
        self.inner.min_radius_m
    }

    #[getter]
    fn max_gradient(&self) -> f64 {
        self.inner.max_gradient
    }

    #[getter]
    fn stope_standoff_m(&self) -> f64 {
        self.inner.stope_standoff_m
    }

    #[getter]
    fn footwall_drive_offset_m(&self) -> f64 {
        self.inner.footwall_drive_offset_m
    }

    #[getter]
    fn decline_profile_m(&self) -> (f64, f64) {
        self.inner.decline_profile_m
    }

    #[getter]
    fn access_profile_m(&self) -> (f64, f64) {
        self.inner.access_profile_m
    }

    #[getter]
    fn drive_profile_m(&self) -> (f64, f64) {
        self.inner.drive_profile_m
    }

    #[getter]
    fn decline_cost_per_m(&self) -> f64 {
        self.inner.decline_cost_per_m
    }

    #[getter]
    fn access_cost_per_m(&self) -> f64 {
        self.inner.access_cost_per_m
    }

    #[getter]
    fn drive_cost_per_m(&self) -> f64 {
        self.inner.drive_cost_per_m
    }

    #[getter]
    fn sample_step_m(&self) -> f64 {
        self.inner.sample_step_m
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        DevelopmentRules::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "DevelopmentRules(portal_pose={:?}, min_radius_m={}, max_gradient={}, stope_standoff_m={}, footwall_drive_offset_m={})",
            self.inner.portal_pose,
            self.inner.min_radius_m,
            self.inner.max_gradient,
            self.inner.stope_standoff_m,
            self.inner.footwall_drive_offset_m
        )
    }
}

/// A decline, level accesses and ore drives for a set of stopes.
///
/// It holds the segment and level tables, the precedence arcs among headings and stopes, the
/// tunnel mesh (`to_tunnel_mesh`) and the centrelines (`to_polylines`).
#[pyclass(
    module = "mineplanning",
    name = "DevelopmentLayout",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyDevelopmentLayout {
    pub(crate) inner: DevelopmentLayout,
}

/// Decline, level crosscuts, and footwall ore drives for one stope selection.
#[pymethods]
impl PyDevelopmentLayout {
    /// One row per segment, kind `table`: `segment_id`, `kind` (0 decline, 1 access,
    /// 2 ore drive), `level`, `from_node`, `to_node`, `length_m` (3D), `plan_length_m`,
    /// `width_m`, `height_m`, `area_m2`, `volume_m3`, `cost`, start and end
    /// coordinates, `max_gradient`, `max_inside_gradient`, `min_turn_radius_m` (inf on
    /// straights), `min_stope_clearance_m`, and `target_stope_id` (-1).
    #[getter]
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.segments_table())
    }

    /// One row per developed level: metres and costs by heading type, the opening cost
    /// (decline leg plus crosscut), and the total cost.
    #[getter]
    fn by_level<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        core_table_to_py(py, self.inner.by_level_table())
    }

    /// Opening cost per developed level: the decline leg that reaches it plus its crosscut.
    #[getter]
    fn level_opening_costs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (l, c) in self.inner.level_opening_costs() {
            d.set_item(l, c)?;
        }
        Ok(d)
    }

    /// Selected stope ids; stope index `k` in the arcs is `stope_ids[k]`, the row order of
    /// the selection's `by_stope`.
    #[getter]
    fn stope_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.stope_ids.clone())
    }

    /// Combined DAG, shape `(E, 2)` of `(successor, predecessor)`: nodes `0..D` are
    /// segments and `D + k` is stope index `k`.
    #[getter]
    fn precedence_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.precedence_arcs())
    }

    /// Development arcs, shape `(E_dev, 2)`: `[successor segment, predecessor segment]`.
    #[getter]
    fn dev_precedence_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.dev_arcs)
    }

    /// Access arcs, shape `(E_acc, 2)`: `[stope index, segment]`, one per ore drive piece
    /// that passes the stope.
    #[getter]
    fn dev_to_stope_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        pairs(py, &self.inner.stope_arcs)
    }

    #[getter]
    fn n_segments(&self) -> usize {
        self.inner.segments.len()
    }

    /// Smallest distance from any sampled decline or crosscut point to any selected stope
    /// solid.
    #[getter]
    fn min_stope_clearance_m(&self) -> f64 {
        self.inner.min_stope_clearance
    }

    /// Plan point where the decline spiral touches its axis line.
    #[getter]
    fn decline_xy(&self) -> (f64, f64) {
        (self.inner.decline_xy[0], self.inner.decline_xy[1])
    }

    #[getter]
    fn strike_azimuth_deg(&self) -> f64 {
        self.inner.strike_azimuth_deg
    }

    #[getter]
    fn footwall_azimuth_deg(&self) -> f64 {
        self.inner.footwall_azimuth_deg
    }

    #[getter]
    fn rules(&self) -> PyDevelopmentRules {
        PyDevelopmentRules {
            inner: self.inner.rules.clone(),
        }
    }

    /// Pieces of segment `i` as `(turn, plan_length_m, radius_m, gradient)`, starting at
    /// its `(x, y, z, azimuth_deg)` start pose, as in :attr:`DubinsPath3D.segments`.
    fn segment_geometry<'py>(
        &self,
        py: Python<'py>,
        i: usize,
    ) -> PyResult<((f64, f64, f64, f64), Bound<'py, PyTuple>)> {
        let seg = self
            .inner
            .segments
            .get(i)
            .ok_or_else(|| invalid(format!("segment {i} does not exist")))?;
        let s = seg.centreline.start;
        let items: Vec<(&'static str, f64, f64, f64)> = seg
            .centreline
            .segments
            .iter()
            .map(|g| (g.turn.as_str(), g.plan_length, g.radius, g.gradient))
            .collect();
        Ok(((s[0], s[1], s[2], s[3]), PyTuple::new(py, items)?))
    }

    /// Centrelines, kind `polylines`: one open part and one feature per segment, sampled
    /// every `sample_step_m` plan metres or closer, with feature columns `segment_id`,
    /// `kind`, `level`, and `length_m`.
    fn to_polylines<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let parts = self.inner.centreline_points();
        let mut offsets = vec![0u32];
        let mut coords = Vec::new();
        for p in parts {
            coords.extend(p);
            offsets.push(coords.len() as u32);
        }
        let n = self.inner.segments.len();
        let cols = PyDict::new(py);
        cols.set_item("segment_id", frozen(py, (0..n as i64).collect())?)?;
        cols.set_item(
            "kind",
            frozen(
                py,
                self.inner
                    .segments
                    .iter()
                    .map(|s| s.heading.code())
                    .collect(),
            )?,
        )?;
        cols.set_item(
            "level",
            frozen(py, self.inner.segments.iter().map(|s| s.level).collect())?,
        )?;
        cols.set_item(
            "length_m",
            frozen(py, self.inner.segments.iter().map(|s| s.length()).collect())?,
        )?;
        let units = PyDict::new(py);
        units.set_item("length_m", "m")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("columns", cols)?;
        kwargs.set_item("units", units)?;
        kwargs.set_item("length_unit", "m")?;
        py.import("mineplanning._protocol")?
            .getattr("Polylines")?
            .call(
                (points_array(py, coords)?, frozen(py, offsets)?),
                Some(&kwargs),
            )
    }

    /// Swept tunnel solids, kind `mesh`: each segment's rectangular profile swept along its
    /// sampled centreline, perpendicular to the 3D tangent with the width horizontal, as one
    /// closed outward shell per segment. Shells overlap where headings meet, so the
    /// enclosed volume is the sum of the segment volumes, not their union.
    fn to_tunnel_mesh<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let m = self.inner.tunnel_mesh();
        let nf = m.triangles.len();
        let tris =
            PyArray1::from_vec(py, m.triangles.into_iter().flatten().collect()).reshape([nf, 3])?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("length_unit", "m")?;
        py.import("mineplanning._protocol")?
            .getattr("Mesh")?
            .call((points_array(py, m.coords)?, tris), Some(&kwargs))
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        DevelopmentLayout::from_json(json_str)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "DevelopmentLayout({} segments, {} levels, min_stope_clearance_m={:.3})",
            self.inner.segments.len(),
            self.inner.levels.len(),
            self.inner.min_stope_clearance
        )
    }
}

#[pyfunction]
fn _design_underground_development(
    framework: &PyStopeFramework,
    selection: &PyStopeSelectionResult,
    rules: &PyDevelopmentRules,
) -> PyResult<PyDevelopmentLayout> {
    if framework.inner != selection.inner.framework {
        return Err(invalid(
            "the selection was made on another framework".to_string(),
        ));
    }
    design_underground_development(&selection.inner, &rules.inner)
        .map(|inner| PyDevelopmentLayout { inner })
        .map_err(to_py)
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyDubinsPath3D>()?;
    m.add_class::<PyDevelopmentRules>()?;
    m.add_class::<PyDevelopmentLayout>()?;
    m.add_function(wrap_pyfunction!(dubins_path_3d, m)?)?;
    m.add_function(wrap_pyfunction!(dubins_path_2d, m)?)?;
    m.add_function(wrap_pyfunction!(_design_underground_development, m)?)?;
    Ok(())
}
