use std::sync::OnceLock;

use mineplanning_design::dump_design::{DumpDesign, DumpParams, design_dump, dump_surface};
use mineplanning_design::geom2d::{
    self, BoolOp, FillRule, Join, P2, Region, main_ring, normalize, offset_open, offset_region,
};
use mineplanning_design::pit_design::{
    BenchString, DesignRecipe, PitDesign, PitDesignParams, RampRule, SegmentOverride, StringKind,
    VertexPin, bench_shares, design_pit, pit_surface, pit_void, replay_pit_design,
};
use mineplanning_design::ramp_volume;
use mineplanning_design::topo::Topography;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::{
    array_2d_u32, frozen_matrix, make_mesh, opt_slice, read_pts_2d_finite, read_pts_3d,
};
use crate::slope_table::PySlopeSectorTable;
use crate::{GridArgs, SubArgs, frozen, grid, invalid, subblocks, to_py};

fn solver_err(message: String) -> PyErr {
    to_py(mineplanning_core::MineplanningError::SolverError {
        solver: "wavefront offset",
        message,
    })
}

fn region_tuple<'py>(py: Python<'py>, region: &Region) -> PyResult<Bound<'py, PyTuple>> {
    let rings: Vec<Bound<'py, PyArray2<f64>>> = region
        .iter()
        .map(|r| frozen_matrix(py, r))
        .collect::<PyResult<_>>()?;
    PyTuple::new(py, rings)
}

fn arc_of(arc_step_deg: f64) -> PyResult<f64> {
    if arc_step_deg > 0.0 && arc_step_deg <= 45.0 {
        Ok(arc_step_deg.to_radians())
    } else {
        Err(invalid(format!(
            "arc_step_deg must be in (0, 45]; got {arc_step_deg}"
        )))
    }
}

/// Offset a closed polygon by a uniform or per-segment distance.
///
/// Parameters
/// ----------
/// coords : numpy.ndarray
///     Ring vertices, shape `(n, 2)`, without a repeated closing vertex. Either
///     orientation is accepted; the ring is read counter-clockwise.
/// distance : float or numpy.ndarray
///     Offset distance in metres. A scalar offsets outward when positive and inward
///     when negative. An array gives one distance per segment (vertex `i` to
///     `i + 1` of the counter-clockwise ring) and must be all `>= 0` (outward)
///     or all `<= 0` (inward).
/// join : {"mitre", "round", "square"}, optional
///     Corner join. A mitre longer than twice the distance falls back to a square
///     bevel tangent to the radius-d arc.
/// arc_step_deg : float, optional
///     Largest turning angle of one piece of a round join. Arcs are circumscribed
///     polygons, so a round offset never lies inside the exact Minkowski sum.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     Rings of the offset region, outer rings counter-clockwise and holes
///     clockwise, largest first. Empty when an inward offset closes the polygon.
#[pyfunction]
#[pyo3(signature = (coords, distance, *, join = "mitre", arc_step_deg = 5.0))]
fn offset_polygon<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    distance: &Bound<'py, PyAny>,
    join: &str,
    arc_step_deg: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut ring = read_pts_2d_finite(&coords, "coords")?;
    if ring.len() < 3 {
        return Err(invalid("a polygon needs at least 3 vertices"));
    }
    let join = Join::parse(join)
        .ok_or_else(|| invalid(format!("join {join:?} is not mitre, round, or square")))?;
    let arc = arc_of(arc_step_deg)?;
    let reversed = geom2d::signed_area(&ring) < 0.0;
    if reversed {
        ring.reverse();
    }
    let n = ring.len();
    let dists: Vec<f64> = if let Ok(d) = distance.extract::<f64>() {
        vec![d; n]
    } else {
        let arr: PyReadonlyArray1<f64> = distance.extract()?;
        let mut v = arr.as_slice()?.to_vec();
        if v.len() != n {
            return Err(invalid(format!(
                "distance needs one value per segment ({n}); got {}",
                v.len()
            )));
        }
        if reversed {
            // Reversing the vertices maps segment i to segment n - 2 - i (mod n).
            let old = v.clone();
            for (i, x) in v.iter_mut().enumerate() {
                *x = old[(2 * n - 2 - i) % n];
            }
        }
        v
    };
    if dists.iter().any(|d| !d.is_finite()) {
        return Err(invalid("distance must be finite"));
    }
    let outward = dists.iter().all(|&d| d >= 0.0);
    if !outward && !dists.iter().all(|&d| d <= 0.0) {
        return Err(invalid("per-segment distances must share one sign"));
    }
    let abs: Vec<f64> = dists.iter().map(|d| d.abs()).collect();
    let out = py
        .detach(|| offset_region(&[ring], &[abs], outward, join, arc))
        .map_err(solver_err)?;
    region_tuple(py, &out)
}

/// Offset an open polyline sideways with mitred corners and butt ends.
///
/// Parameters
/// ----------
/// coords : numpy.ndarray
///     Polyline vertices, shape `(n, 2)`.
/// distance : float
///     Offset in metres: positive to the left of the direction of travel,
///     negative to the right.
///
/// Returns
/// -------
/// numpy.ndarray
///     Offset vertices, shape `(m, 2)`; zero-length segments are skipped.
#[pyfunction]
fn offset_polyline<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    distance: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pts = read_pts_2d_finite(&coords, "coords")?;
    if pts.len() < 2 || !distance.is_finite() {
        return Err(invalid("a polyline needs 2 vertices and a finite distance"));
    }
    let out = offset_open(&pts, distance).map_err(solver_err)?;
    frozen_matrix(py, &out)
}

fn rings_of(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Region> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let arr: PyReadonlyArray2<f64> = item?.extract()?;
        let r = read_pts_2d_finite(&arr, what)?;
        if r.len() >= 3 {
            out.push(r);
        }
    }
    Ok(out)
}

/// Boolean of two polygon sets, computed on an extent-rebased integer grid.
///
/// Parameters
/// ----------
/// a, b : sequence of numpy.ndarray
///     Rings of the subject and clip regions, each shape `(n, 2)`. Ring
///     orientation sets the winding sign (counter-clockwise counts +1).
/// op : {"union", "intersection", "difference", "xor"}
///     Operation; `"difference"` is a minus b.
/// fill : {"nonzero", "positive"}, optional
///     Fill rule applied to each operand.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     Result rings, outer rings counter-clockwise and holes clockwise.
#[pyfunction]
#[pyo3(signature = (a, b, op, *, fill = "nonzero"))]
fn polygon_boolean<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    op: &str,
    fill: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let op = match op {
        "union" => BoolOp::Union,
        "intersection" => BoolOp::Intersection,
        "difference" => BoolOp::Difference,
        "xor" => BoolOp::Xor,
        other => {
            return Err(invalid(format!(
                "op {other:?} is not union, intersection, difference, or xor"
            )));
        }
    };
    let fill = match fill {
        "nonzero" => FillRule::NonZero,
        "positive" => FillRule::Positive,
        other => {
            return Err(invalid(format!(
                "fill {other:?} is not nonzero or positive"
            )));
        }
    };
    let ra = rings_of(a, "a")?;
    let rb = rings_of(b, "b")?;
    let out = py.detach(|| geom2d::boolean(&ra, &rb, op, fill));
    region_tuple(py, &out)
}

/// Douglas-Peucker simplification against the finite chord segment.
///
/// Parameters
/// ----------
/// coords : numpy.ndarray
///     Vertices, shape `(n, 2)`.
/// tolerance : float
///     Largest distance in metres from a dropped vertex to the kept chord
///     segment (not its infinite line, so end spikes survive).
/// closed : bool, optional
///     Treat coords as a closed ring.
///
/// Returns
/// -------
/// numpy.ndarray
///     Kept vertices in order.
#[pyfunction]
#[pyo3(signature = (coords, tolerance, *, closed = false))]
fn simplify_polyline<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    tolerance: f64,
    closed: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        return Err(invalid("tolerance must be >= 0"));
    }
    let pts = read_pts_2d_finite(&coords, "coords")?;
    let out = py.detach(|| geom2d::simplify_dp(&pts, tolerance, closed));
    frozen_matrix(py, &out)
}

/// Clip an open polyline against a closed ring.
///
/// Parameters
/// ----------
/// coords : numpy.ndarray
///     Polyline vertices, shape `(n, 2)`, `n >= 2`.
/// ring : numpy.ndarray
///     Ring vertices, shape `(m, 2)`, `m >= 3`, without a repeated closing
///     vertex. The interior follows the `NonZero` winding rule, so either
///     orientation reads the same.
/// keep_inside : bool, optional
///     Keep the pieces inside the ring (default) or outside it. The ring
///     boundary counts as inside, so a stretch running along a ring edge is
///     kept with the inside pieces.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     Kept pieces in path order, each shape `(k, 2)`. A piece starts and
///     ends on a boundary crossing or a path end and keeps the path vertices
///     between. The inside and outside pieces together cover the path.
#[pyfunction]
#[pyo3(signature = (coords, ring, *, keep_inside = true))]
fn clip_polyline<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    ring: PyReadonlyArray2<'py, f64>,
    keep_inside: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let pts = read_pts_2d_finite(&coords, "coords")?;
    let ring = read_pts_2d_finite(&ring, "ring")?;
    if pts.len() < 2 || ring.len() < 3 {
        return Err(invalid(
            "clip_polyline needs a polyline of 2 or more vertices and a ring of 3 or more",
        ));
    }
    let out = py.detach(|| geom2d::clip_open(&pts, &[ring], keep_inside));
    region_tuple(py, &out)
}

/// String cleanup: merge near-duplicate vertices, resolve self-crossings,
/// merge short segments, drop spikes, simplify, and optionally smooth.
///
/// Parameters
/// ----------
/// coords : numpy.ndarray
///     Vertices, shape `(n, 2)`.
/// closed : bool, optional
///     Treat coords as a closed ring. A closed ring is split at its
///     self-crossings under the positive fill rule and its largest loop kept.
///     An open string has each loop cut at its crossing: walking from the
///     start, the string jumps to the later segment it first meets, so the
///     start and end vertices and the start-to-end order stay and each
///     crossing becomes a vertex.
/// merge_m : float, optional
///     Distance below which consecutive vertices merge. None uses
///     `max(1e-4, 1e-6 * extent)`.
/// min_segment_m : float, optional
///     Segments shorter than this collapse to their midpoint.
/// min_angle_deg : float, optional
///     Vertices with a smaller interior angle are removed as spikes.
/// tolerance_m : float, optional
///     Douglas-Peucker tolerance against the finite chord segment.
/// smooth : {"bspline", "chaikin"}, optional
///     Smoothing pass after simplification. None (default) leaves the string
///     as simplified, which is right for bench faces; ramp edges opt in.
///     `"bspline"` is a centred uniform cubic B-spline through the
///     simplified vertices as control points, `"chaikin"` is Chaikin corner
///     cutting. Open strings keep their end vertices.
/// smooth_steps : int, optional
///     B-spline samples per span, or Chaikin rounds (each round doubles the
///     vertex count).
///
/// Returns
/// -------
/// numpy.ndarray
///     Cleaned vertices. After smoothing, vertices closer than `merge_m`
///     merge again, so no two consecutive vertices coincide.
///
/// Raises
/// ------
/// InvalidInput
///     When a negative tolerance, an unknown `smooth`, or `smooth_steps < 1`
///     is given, or when the smoothed string crosses itself (the string check
///     of the design validator runs again after smoothing).
#[pyfunction]
#[pyo3(signature = (coords, *, closed = false, merge_m = None, min_segment_m = 1.0, min_angle_deg = 15.0, tolerance_m = 0.1, smooth = None, smooth_steps = 4))]
fn clean_string<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    closed: bool,
    merge_m: Option<f64>,
    min_segment_m: f64,
    min_angle_deg: f64,
    tolerance_m: f64,
    smooth: Option<&str>,
    smooth_steps: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !matches!(smooth, None | Some("bspline" | "chaikin")) {
        return Err(invalid(format!(
            "smooth {smooth:?} is not None, bspline, or chaikin"
        )));
    }
    let Ok(smooth_steps @ 1..) = usize::try_from(smooth_steps) else {
        return Err(invalid(format!(
            "smooth_steps must be >= 1; got {smooth_steps}"
        )));
    };
    let pts = read_pts_2d_finite(&coords, "coords")?;
    for (v, name) in [
        (min_segment_m, "min_segment_m"),
        (min_angle_deg, "min_angle_deg"),
        (tolerance_m, "tolerance_m"),
    ] {
        if !(v >= 0.0 && v.is_finite()) {
            return Err(invalid(format!("{name} must be >= 0")));
        }
    }
    let smooth_is_bspline = smooth.map(|k| k == "bspline");
    let pts = py
        .detach(|| -> Result<Vec<P2>, String> {
            let extent = geom2d::bbox(std::slice::from_ref(&pts))
                .map(|b| (b[2] - b[0]).max(b[3] - b[1]))
                .unwrap_or(0.0);
            let eps = merge_m.unwrap_or_else(|| (1e-4f64).max(1e-6 * extent));
            let mut pts = geom2d::merge_close(&pts, eps, closed);
            if closed && pts.len() >= 3 {
                let ring: Vec<P2> = if geom2d::signed_area(&pts) < 0.0 {
                    pts.iter().rev().copied().collect()
                } else {
                    pts
                };
                pts = main_ring(&normalize(&[ring])).cloned().unwrap_or_default();
            } else if !closed {
                pts = geom2d::remove_open_crossings(&pts);
            }
            pts = geom2d::merge_short(&pts, min_segment_m, closed);
            pts = geom2d::remove_spikes(&pts, min_angle_deg.to_radians(), closed);
            pts = geom2d::simplify_dp(&pts, tolerance_m, closed);
            if let Some(is_bspline) = smooth_is_bspline {
                pts = if is_bspline {
                    geom2d::smooth_bspline(&pts, smooth_steps, closed)
                } else {
                    geom2d::smooth_chaikin(&pts, smooth_steps, closed)
                };
                pts = geom2d::merge_close(&pts, eps, closed);
                if let Some(x) = geom2d::self_crossing(&pts, closed) {
                    return Err(format!(
                        "the smoothed string crosses itself at ({:.3}, {:.3}); smooth=None keeps the cleaned string",
                        x[0], x[1]
                    ));
                }
            }
            Ok(pts)
        })
        .map_err(invalid)?;
    frozen_matrix(py, &pts)
}

/// Bench index of an elevation, inclusive at the lower bench boundary.
///
/// Parameters
/// ----------
/// z : float
///     Elevation in metres.
/// z0 : float
///     Elevation of the bottom of bench 0 (the block grid origin).
/// bench_height_m : float
///     Bench height in metres.
///
/// Returns
/// -------
/// int
///     `floor(((z - z0) + 1e-9 * H) / H)`; subtracting z0 first keeps the
///     snap exact at any elevation magnitude.
#[pyfunction]
fn snap_bench(z: f64, z0: f64, bench_height_m: f64) -> PyResult<i64> {
    if !(bench_height_m > 0.0) || !z.is_finite() || !z0.is_finite() {
        return Err(invalid(
            "snap_bench needs finite elevations and a positive bench height",
        ));
    }
    Ok(geom2d::snap_bench(z, z0, bench_height_m))
}

/// Straight-wall screening estimate of the rock a haul ramp adds.
///
/// A ramp of effective width `W_eff` that descends a straight wall of depth `D` at
/// gradient `g` pushes the wall above it outward by `W_eff`, which adds
/// `W_eff D^2 / (2 g)` cubic metres. Use it to screen pits before any bench is projected;
/// `DesignedPit.reconcile` reports the exact ramp tonnage of a design.
///
/// Parameters
/// ----------
/// w_eff_m : float
///     Effective ramp width: the road width less the berm the road replaces (the full
///     road width when it is cut into a face without a berm).
/// depth_m : float
///     Wall height the ramp descends, crest to floor.
/// gradient : float
///     Ramp gradient as a ratio (0.10 for 10 %).
///
/// Returns
/// -------
/// float
///     Added volume in cubic metres.
///
/// Raises
/// ------
/// InvalidInput
///     For a width or gradient that is not positive, or a negative depth.
///
/// Examples
/// --------
/// >>> mp.ramp_volume_straight(20.0, 300.0, 0.10)
/// 9000000.0
#[pyfunction]
fn ramp_volume_straight(w_eff_m: f64, depth_m: f64, gradient: f64) -> PyResult<f64> {
    ramp_volume::straight_wall_ramp_volume(w_eff_m, depth_m, gradient).map_err(to_py)
}

/// Constant-radius screening estimate of the rock a spiral ramp adds on a vertical wall.
///
/// With the ramp's inside edge on a plan circle of radius `rho` (centre on the pit side)
/// and a vertical wall, the Pappus integral has the closed form
/// `W_eff D^2 / (2 g) (1 + W_eff / (2 rho))`: the straight-wall volume grown by the
/// longer path of the section centroid.
///
/// Parameters
/// ----------
/// w_eff_m, depth_m, gradient : float
///     As in :func:`ramp_volume_straight`; `gradient` holds along the inside edge.
/// radius_m : float
///     Plan radius of the inside edge.
///
/// Returns
/// -------
/// float
///     Added volume in cubic metres.
///
/// Raises
/// ------
/// InvalidInput
///     For a width, gradient or radius that is not positive, or a negative depth.
///
/// Examples
/// --------
/// >>> round(mp.ramp_volume_constant_radius(20.0, 100.0, 0.10, 220.0))
/// 1045455
#[pyfunction]
fn ramp_volume_constant_radius(
    w_eff_m: f64,
    depth_m: f64,
    gradient: f64,
    radius_m: f64,
) -> PyResult<f64> {
    ramp_volume::constant_radius_ramp_volume(w_eff_m, depth_m, gradient, radius_m).map_err(to_py)
}

/// Pappus ramp-volume integral over stations; `ramp_volume_pappus` wraps it.
#[pyfunction]
#[pyo3(signature = (chainage, wall_height, curvature, w_eff, wall_angle_deg, switchback, bench = None, bench_slice_m3 = None))]
fn _ramp_volume_pappus<'py>(
    py: Python<'py>,
    chainage: PyReadonlyArray1<'py, f64>,
    wall_height: PyReadonlyArray1<'py, f64>,
    curvature: PyReadonlyArray1<'py, f64>,
    w_eff: PyReadonlyArray1<'py, f64>,
    wall_angle_deg: PyReadonlyArray1<'py, f64>,
    switchback: PyReadonlyArray1<'py, bool>,
    bench: Option<PyReadonlyArray1<'py, u32>>,
    bench_slice_m3: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(
    f64,
    f64,
    f64,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u32>>,
)> {
    let r = ramp_volume::pappus_ramp_volume(
        chainage.as_slice()?,
        wall_height.as_slice()?,
        curvature.as_slice()?,
        w_eff.as_slice()?,
        wall_angle_deg.as_slice()?,
        switchback.as_slice()?,
        opt_slice(&bench)?,
        opt_slice(&bench_slice_m3)?,
    )
    .map_err(to_py)?;
    Ok((
        r.volume_m3,
        r.pappus_m3,
        r.slice_m3,
        frozen(py, r.overlap)?,
        frozen(py, r.slice_benches)?,
    ))
}

py_wrapper! {
    /// Haul ramp rule for `design_pit`: one ramp from the pit floor to an exit.
    ///
    /// A design may carry several rules; each ramp spirals up the walls, may
    /// reverse in switchbacks, and leaves the pit on its exit pose.
    ///
    /// Parameters
    /// ----------
    /// exit_point : tuple of float
    ///     Target `(x, y, z)` of the ramp top in metres. Without a topography the
    ///     ramp leaves the top bench through a flat Dubins exit connector (radius
    ///     `min_turn_radius_m`) that ends exactly on this point; with a topography
    ///     the ramp stops where it meets the ground and an exit road on the ground
    ///     (a planar Dubins path of the same radius) joins it to this point.
    /// exit_azimuth_deg : float
    ///     Road azimuth at the exit (degrees clockwise from north). The exit
    ///     road ends on this heading; the validator reports an error when the
    ///     final heading misses it by more than 0.5 degrees.
    /// width_m : float
    ///     Running width of the road in metres.
    /// max_gradient : float, optional
    ///     Largest rise over plan run on both road edges and the centreline, in
    ///     `(0, 1)`.
    /// clockwise : bool, optional
    ///     Spiral direction seen from above while climbing.
    /// single_lane_width_m : float, optional
    ///     Narrower width for the bottom `single_lane_benches` benches, tapering
    ///     linearly to `width_m` over the next bench.
    /// single_lane_benches : int, optional
    ///     Number of bottom benches at the single-lane width.
    /// min_turn_radius_m : float, optional
    ///     Smallest centreline turning radius; must exceed `width_m / 2`.
    /// switchback_radius_m : float, optional
    ///     Centreline radius of every switchback turn; must exceed `width_m / 2`
    ///     and, when switchbacks are requested, be at least `min_turn_radius_m`.
    /// switchback_graded : bool, optional
    ///     Whether the road keeps climbing through a switchback (at the gradient
    ///     limit on the shorter road edge) instead of turning on a flat pad.
    /// switchback_azimuths_deg : sequence of float, optional
    ///     Plan azimuths about the pit floor centroid, in climbing order. The ramp
    ///     reverses with a Dubins U-turn at the end of the first bench leg whose
    ///     sweep reaches the next azimuth; azimuths never reached are reported as
    ///     validation warnings.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     On non-finite values, `width_m <= 0`, `max_gradient` outside `(0, 1)`,
    ///     a single-lane width outside `(0, width_m]`, or a turning or switchback
    ///     radius at most half the width.
    pub struct PyRampRule(RampRule) as "RampRule";
}

py_methods! {
    impl PyRampRule {
        getters {
            exit_point: (f64, f64, f64) => |s| (s.exit_point[0], s.exit_point[1], s.exit_point[2]),
            exit_azimuth_deg: f64,
            width_m: f64,
            max_gradient: f64,
            clockwise: bool,
            single_lane_width_m: Option<f64>,
            single_lane_benches: u32,
            min_turn_radius_m: f64,
            switchback_radius_m: f64,
            switchback_graded: bool,
            clone switchback_azimuths_deg: Vec<f64>,
        }
        json: serde_validate(RampRule, "a RampRule");
        methods {
            #[new]
            #[pyo3(signature = (*, exit_point, exit_azimuth_deg, width_m, max_gradient = 0.10, clockwise = true, single_lane_width_m = None, single_lane_benches = 0, min_turn_radius_m = 25.0, switchback_radius_m = 25.0, switchback_graded = false, switchback_azimuths_deg = Vec::new()))]
            fn new(
                exit_point: (f64, f64, f64),
                exit_azimuth_deg: f64,
                width_m: f64,
                max_gradient: f64,
                clockwise: bool,
                single_lane_width_m: Option<f64>,
                single_lane_benches: u32,
                min_turn_radius_m: f64,
                switchback_radius_m: f64,
                switchback_graded: bool,
                switchback_azimuths_deg: Vec<f64>,
            ) -> PyResult<Self> {
                let inner = RampRule {
                    exit_point: [exit_point.0, exit_point.1, exit_point.2],
                    exit_azimuth_deg,
                    width_m,
                    max_gradient,
                    clockwise,
                    single_lane_width_m,
                    single_lane_benches,
                    min_turn_radius_m,
                    switchback_radius_m,
                    switchback_graded,
                    switchback_azimuths_deg,
                };
                inner.validate().map_err(to_py)?;
                Ok(Self { inner })
            }

            fn __repr__(&self) -> String {
                format!(
                    "RampRule(width_m={}, max_gradient={}, clockwise={})",
                    self.inner.width_m, self.inner.max_gradient, self.inner.clockwise
                )
            }
        }
    }
}

py_wrapper! {
    /// One horizontal toe or crest string of a designed pit or dump.
    pub struct PyBenchString(BenchString) as "BenchString";
}

py_methods! {
    impl PyBenchString {
        getters {
            bench: u32,
            elevation_m: f64 => |s| s.elevation,
            as_str kind,
            ring: u32,
            frozen domain: i32,
            frozen azimuth_deg: f64,
            frozen offset_m: f64,
            frozen pinned: bool,
        }
        methods {
            #[getter]
            fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                let z = self.inner.elevation;
                let pts: Vec<[f64; 3]> = self.inner.coords.iter().map(|p| [p[0], p[1], z]).collect();
                frozen_matrix(py, &pts)
            }

            fn __repr__(&self) -> String {
                format!(
                    "BenchString(bench={}, kind={:?}, ring={}, {} vertices, elevation_m={})",
                    self.inner.bench,
                    self.inner.kind.as_str(),
                    self.inner.ring,
                    self.inner.coords.len(),
                    self.inner.elevation
                )
            }
        }
    }
}

py_wrapper! {
    /// Every design input except the block model and slope table, plus the
    /// resolved ramp anchor, for deterministic replay.
    pub struct PyDesignRecipe(DesignRecipe) as "DesignRecipe";
}

py_methods! {
    impl PyDesignRecipe {
        getters {
            clone steps: Vec<String>,
            ramp_anchor_rad: Option<f64>,
            ramp_anchors_rad: Vec<f64> => |s| if s.ramp_anchors_rad.is_empty() {
                s.ramp_anchor_rad.into_iter().collect()
            } else {
                s.ramp_anchors_rad.clone()
            },
            has_topography: bool => |s| s.params.topography.is_some(),
            n_pins: usize => |s| s.pins.len(),
            n_overrides: usize => |s| s.overrides.len(),
        }
        json: serde(DesignRecipe, "a DesignRecipe");
        methods {
            fn __repr__(&self) -> String {
                format!(
                    "DesignRecipe({} steps, {} pins, {} overrides)",
                    self.inner.steps.len(),
                    self.inner.pins.len(),
                    self.inner.overrides.len()
                )
            }
        }
    }
}

#[pyclass(
    module = "mineplanning._mineplanning",
    name = "_PitDesignCore",
    frozen,
    skip_from_py_object
)]
pub struct PyPitDesignCore {
    inner: PitDesign,
    fractions_cache: OnceLock<Py<PyArray1<f64>>>,
    fractions_no_ramp_cache: OnceLock<Py<PyArray1<f64>>>,
    bench_of_block_cache: OnceLock<Py<PyArray1<i32>>>,
}

impl From<PitDesign> for PyPitDesignCore {
    fn from(inner: PitDesign) -> Self {
        Self {
            inner,
            fractions_cache: OnceLock::new(),
            fractions_no_ramp_cache: OnceLock::new(),
            bench_of_block_cache: OnceLock::new(),
        }
    }
}

py_methods! {
    impl PyPitDesignCore {
        getters {
            floor_layer: u32,
            bench_height: f64,
            floor_elevation: f64,
            n_benches: u32,
            ramp_passes: u32,
            strings: Vec<PyBenchString> => |s| s.strings.iter().cloned().map(PyBenchString::from).collect(),
            clipped_strings: Vec<PyBenchString> => |s| s.clipped_strings.iter().cloned().map(PyBenchString::from).collect(),
            wrap recipe: PyDesignRecipe,
            cached_frozen fractions(fractions_cache): f64,
            cached_frozen fractions_no_ramp(fractions_no_ramp_cache): f64,
            cached_frozen bench_of_block(bench_of_block_cache): i32,
            findings findings => |s| &s.validation.findings,
        }
        json: serde(PitDesign, "a DesignedPit");
        methods {
            /// Pieces of every block (or sub-block) on the bench slabs it crosses: item, bench,
            /// height share, and plan shares inside the design and no-ramp sections.
            #[pyo3(signature = (grid_args, sub_args = None))]
            fn bench_shares<'py>(
                &self,
                py: Python<'py>,
                grid_args: GridArgs,
                sub_args: Option<SubArgs>,
            ) -> PyResult<(
                Bound<'py, PyArray1<i64>>,
                Bound<'py, PyArray1<i64>>,
                Bound<'py, PyArray1<f64>>,
                Bound<'py, PyArray1<f64>>,
                Bound<'py, PyArray1<f64>>,
            )> {
                let g = grid(grid_args)?;
                let subs = sub_args.map(|s| subblocks(&g, s)).transpose()?;
                let shares = py
                    .detach(|| bench_shares(&self.inner, &g, subs.as_ref()))
                    .map_err(to_py)?;
                Ok((
                    frozen(py, shares.iter().map(|s| s.item as i64).collect())?,
                    frozen(py, shares.iter().map(|s| s.bench).collect())?,
                    frozen(py, shares.iter().map(|s| s.height).collect())?,
                    frozen(py, shares.iter().map(|s| s.design).collect())?,
                    frozen(py, shares.iter().map(|s| s.no_ramp).collect())?,
                ))
            }

            /// Per bench, the bench height times the section area less the no-ramp section area.
            fn ramp_slice_volumes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
                frozen(py, self.inner.ramp_slice_volumes().map_err(to_py)?)
            }

            #[getter]
            fn sections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                let items: Vec<Bound<'py, PyTuple>> = self
                    .inner
                    .sections
                    .iter()
                    .map(|r| region_tuple(py, r))
                    .collect::<PyResult<_>>()?;
                PyList::new(py, items)
            }

            #[getter]
            fn ramp_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                Ok(frozen_cols!(py, &self.inner.ramp, s => {
                    "bench" => s.level as i32,
                    "chainage_m" => s.chainage,
                    "x" => s.p[0],
                    "y" => s.p[1],
                    "z" => s.p[2],
                    "width_m" => s.width,
                    "radius_m" => s.radius,
                    "left_x" => s.left[0],
                    "left_y" => s.left[1],
                    "right_x" => s.right[0],
                    "right_y" => s.right[1],
                    "centreline_gradient" => s.centre_gradient,
                    "inside_gradient" => s.inside_gradient,
                    "ramp" => s.ramp as i32,
                    "switchback" => s.switchback,
                    "exit" => s.exit,
                }))
            }

            /// The design void below the topography (in-house clipper): coordinates,
            /// triangles, and the daylight loops as `(n, 3)` arrays.
            fn void<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<(
                Bound<'py, PyArray2<f64>>,
                Bound<'py, PyArray2<u32>>,
                Vec<Bound<'py, PyArray2<f64>>>,
            )> {
                let v = py.detach(|| pit_void(&self.inner)).map_err(to_py)?;
                let loops = v
                    .daylight
                    .iter()
                    .map(|l| frozen_matrix(py, l))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok((
                    frozen_matrix(py, &v.coords)?,
                    array_2d_u32(py, &v.triangles)?,
                    loops,
                ))
            }

            fn surface<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<u32>>)> {
                let (coords, tris) = py.detach(|| pit_surface(&self.inner)).map_err(to_py)?;
                Ok((frozen_matrix(py, &coords)?, array_2d_u32(py, &tris)?))
            }
        }
    }
}

type PinArg = (u32, String, Vec<u32>, Vec<(f64, f64)>);
type OverrideArg = (u32, u32, Option<f64>, Option<f64>);

pub(crate) fn topography_of(
    topo: Option<(PyReadonlyArray2<'_, f64>, PyReadonlyArray2<'_, i64>)>,
) -> PyResult<Option<Topography>> {
    let Some((v, t)) = topo else { return Ok(None) };
    let (v, t) = (v.as_array(), t.as_array());
    if v.ncols() != 3 || t.ncols() != 3 {
        return Err(invalid(
            "topography needs (n, 3) vertex coordinates and (m, 3) triangles",
        ));
    }
    let mut tris = Vec::with_capacity(t.nrows());
    for r in t.rows() {
        let mut tri = [0u32; 3];
        for (k, &i) in r.iter().enumerate() {
            tri[k] = u32::try_from(i)
                .map_err(|_| invalid(format!("topography triangle index {i} is out of range")))?;
        }
        tris.push(tri);
    }
    let verts = v.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    Topography::new(verts, tris).map(Some).map_err(to_py)
}

#[pyfunction]
#[pyo3(signature = (grid_args, domain, shell, slopes, *, min_floor_width_m, smoothing_radius_m, arc_step_deg, ramps, pins, overrides, anchors = None, topography = None))]
fn _design_pit<'py>(
    py: Python<'py>,
    grid_args: GridArgs<'py>,
    domain: PyReadonlyArray1<'py, i32>,
    shell: PyReadonlyArray1<'py, bool>,
    slopes: &PySlopeSectorTable,
    min_floor_width_m: f64,
    smoothing_radius_m: f64,
    arc_step_deg: f64,
    ramps: Vec<PyRef<'py, PyRampRule>>,
    pins: Vec<PinArg>,
    overrides: Vec<OverrideArg>,
    anchors: Option<Vec<f64>>,
    topography: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>,
) -> PyResult<PyPitDesignCore> {
    let g = grid(grid_args)?;
    let params = PitDesignParams {
        min_floor_width_m,
        smoothing_radius_m,
        arc_step_deg,
        ramps: ramps.iter().map(|r| r.inner.clone()).collect(),
        topography: topography_of(topography)?,
    };
    let pins: Vec<VertexPin> = pins
        .into_iter()
        .map(|(bench, kind, indices, coords)| {
            Ok(VertexPin {
                bench,
                kind: StringKind::parse(&kind).map_err(to_py)?,
                indices,
                coords: coords.into_iter().map(|(x, y)| [x, y]).collect(),
            })
        })
        .collect::<PyResult<_>>()?;
    let overrides: Vec<SegmentOverride> = overrides
        .into_iter()
        .map(
            |(bench, segment, face_angle_deg, berm_width_m)| SegmentOverride {
                bench,
                segment,
                face_angle_deg,
                berm_width_m,
            },
        )
        .collect();
    let domain = domain.as_slice()?;
    let shell = shell.as_slice()?;
    let slopes = &slopes.inner;
    let inner = py
        .detach(|| {
            design_pit(
                &g,
                domain,
                shell,
                slopes,
                &params,
                &pins,
                &overrides,
                anchors.as_deref(),
            )
        })
        .map_err(to_py)?;
    Ok(PyPitDesignCore::from(inner))
}

#[pyfunction]
fn _replay_pit_design<'py>(
    py: Python<'py>,
    recipe: &PyDesignRecipe,
    grid_args: GridArgs<'py>,
    domain: PyReadonlyArray1<'py, i32>,
    slopes: &PySlopeSectorTable,
) -> PyResult<PyPitDesignCore> {
    let g = grid(grid_args)?;
    let domain = domain.as_slice()?;
    let slopes = &slopes.inner;
    let recipe = &recipe.inner;
    let inner = py
        .detach(|| replay_pit_design(recipe, &g, domain, slopes))
        .map_err(to_py)?;
    Ok(PyPitDesignCore::from(inner))
}

py_wrapper! {
    /// A waste dump or stockpile projected in lifts from its toe.
    pub struct PyDesignedDump(DumpDesign) as "DesignedDump";
}

fn dump_strings(d: &DumpDesign) -> Vec<BenchString> {
    let mut out = Vec::new();
    for (i, lf) in d.lifts.iter().enumerate() {
        for (kind, region, z) in [
            (StringKind::Toe, &lf.base, lf.base_z),
            (StringKind::Crest, &lf.top, lf.top_z),
        ] {
            for (r, ring) in region.iter().enumerate() {
                let n = ring.len();
                out.push(BenchString {
                    bench: i as u32,
                    elevation: z,
                    kind,
                    ring: r as u32,
                    coords: ring.clone(),
                    domain: vec![-1; n],
                    azimuth_deg: (0..n)
                        .map(|j| {
                            let (a, b) = (ring[j], ring[(j + 1) % n]);
                            (b[1] - a[1])
                                .atan2(a[0] - b[0])
                                .to_degrees()
                                .rem_euclid(360.0)
                        })
                        .collect(),
                    offset_m: vec![f64::NAN; n],
                    pinned: vec![false; n],
                });
            }
        }
    }
    out
}

py_methods! {
    impl PyDesignedDump {
        getters {
            strings: Vec<PyBenchString> => |s| dump_strings(s).into_iter().map(PyBenchString::from).collect(),
            volume_m3: f64 => |s| s.volume,
            lift_count: usize => |s| s.lifts.len(),
            stop_reason: String => |s| s.stop.clone(),
            draped: bool,
            frozen toe_elevations: f64 => |s| s.toe_zs.clone(),
        }
        json: serde(DumpDesign, "a DesignedDump");
        methods {
            #[getter]
            fn lift_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let l = &self.inner.lifts;
                let d = frozen_cols!(py, l, x => {
                    "base_z" => x.base_z,
                    "top_z" => x.top_z,
                    "base_area_m2" => x.base_area,
                    "mid_area_m2" => x.mid_area,
                    "top_area_m2" => x.top_area,
                    "volume_m3" => x.volume,
                });
                d.set_item("lift", frozen(py, (0..l.len() as i32).collect())?)?;
                Ok(d)
            }

            /// Closed triangulated solid of the dump as a protocol `mesh` in metres.
            ///
            /// Horizontal dumps are the stacked lift frustums with flat berms. A draped
            /// dump is a height field between the ground and the dump top (the lower
            /// repose-cone envelope, capped at the last lift top and lowered by the berm
            /// setbacks) on slabs at every toe vertex and a plan grid of 1/256 of the toe
            /// diagonal; its volume matches `volume_m3` to the grid resolution.
            ///
            /// Returns
            /// -------
            /// Mesh
            ///     Outward-facing closed mesh.
            fn to_surface<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let (coords, tris) = py.detach(|| dump_surface(&self.inner)).map_err(to_py)?;
                make_mesh(py, &coords, &tris, None, Some("m"))
            }

            fn __repr__(&self) -> String {
                format!(
                    "DesignedDump({} lifts, volume_m3={:.1}, stop={:?})",
                    self.inner.lifts.len(),
                    self.inner.volume,
                    self.inner.stop
                )
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (toe, repose_angle_deg, lift_height_m, berm_setback_m, max_lifts, target_elevation_m, target_volume_m3, arc_step_deg, topography = None))]
fn _design_dump<'py>(
    py: Python<'py>,
    toe: PyReadonlyArray2<'py, f64>,
    repose_angle_deg: Vec<f64>,
    lift_height_m: f64,
    berm_setback_m: f64,
    max_lifts: Option<u32>,
    target_elevation_m: Option<f64>,
    target_volume_m3: Option<f64>,
    arc_step_deg: f64,
    topography: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>,
) -> PyResult<PyDesignedDump> {
    let pts = read_pts_3d(&toe, "toe")?;
    let params = DumpParams {
        repose_angle_deg,
        lift_height_m,
        berm_setback_m,
        max_lifts,
        target_elevation_m,
        target_volume_m3,
        arc_step_deg,
        topography: topography_of(topography)?,
    };
    let inner = py.detach(|| design_dump(&pts, &params)).map_err(to_py)?;
    Ok(PyDesignedDump { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyRampRule>()?;
    m.add_class::<PyBenchString>()?;
    m.add_class::<PyDesignRecipe>()?;
    m.add_class::<PyPitDesignCore>()?;
    m.add_class::<PyDesignedDump>()?;
    m.add_function(wrap_pyfunction!(offset_polygon, m)?)?;
    m.add_function(wrap_pyfunction!(offset_polyline, m)?)?;
    m.add_function(wrap_pyfunction!(polygon_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_polyline, m)?)?;
    m.add_function(wrap_pyfunction!(clean_string, m)?)?;
    m.add_function(wrap_pyfunction!(clip_polyline, m)?)?;
    m.add_function(wrap_pyfunction!(snap_bench, m)?)?;
    m.add_function(wrap_pyfunction!(ramp_volume_straight, m)?)?;
    m.add_function(wrap_pyfunction!(ramp_volume_constant_radius, m)?)?;
    m.add_function(wrap_pyfunction!(_ramp_volume_pappus, m)?)?;
    m.add_function(wrap_pyfunction!(_design_pit, m)?)?;
    m.add_function(wrap_pyfunction!(_replay_pit_design, m)?)?;
    m.add_function(wrap_pyfunction!(_design_dump, m)?)?;
    Ok(())
}
