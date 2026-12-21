//! Automated invariant property tests for `mineplanning-design`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{AzimuthInterp, BlockGrid, Severity, SlopeSectorRow, SlopeSectorTable};
use mineplanning_design::cdt::triangulate;
use mineplanning_design::dubins::{
    Centreline, GradeOptions, Segment, Turn, dubins_3d, heading_of, planar_words,
};
use mineplanning_design::geom2d::{
    BoolOp, FillRule, Join, P2, Region, boolean, offset_uniform, region_area, signed_area,
};
use mineplanning_design::pit_design::{PitDesignParams, design_pit, pit_surface};
use mineplanning_design::topo::{Topography, void_below};
use mineplanning_design::underground::sweep_profile;

struct Rng(SplitMix64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }

    fn f64_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64_unit()
    }
}

fn run_property(
    name: &str,
    seed: u64,
    trials: usize,
    mut body: impl FnMut(&mut Rng, usize) -> Result<(), String>,
) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(trial_seed);
        if let Err(msg) = body(&mut rng, trial) {
            panic!(
                "property `{name}` failed on trial {trial}/{trials} \
                 (base_seed={seed:#018x}, trial_seed={trial_seed:#018x}): {msg}"
            );
        }
    }
}

/// Random star-shaped CCW polygon centered at `(cx, cy)` with radii in `[r_min, r_max]`.
fn star_polygon(rng: &mut Rng, cx: f64, cy: f64, n: usize, r_min: f64, r_max: f64) -> Vec<P2> {
    let mut angles: Vec<f64> = (0..n)
        .map(|i| {
            let base = TAU * i as f64 / n as f64;
            let jitter = rng.f64_range(-0.25, 0.25) * (TAU / n as f64);
            base + jitter
        })
        .collect();
    angles.sort_by(f64::total_cmp);
    angles
        .into_iter()
        .map(|a| {
            let r = rng.f64_range(r_min, r_max);
            [cx + r * a.cos(), cy + r * a.sin()]
        })
        .collect()
}

fn verify_closed_oriented_manifold(
    coords: &[[f64; 3]],
    tris: &[[u32; 3]],
) -> Result<(usize, f64), String> {
    if tris.is_empty() {
        return Err("mesh has no triangles".into());
    }
    let mut directed: HashSet<(u32, u32)> = HashSet::with_capacity(3 * tris.len());
    let mut undirected: HashSet<(u32, u32)> = HashSet::with_capacity(3 * tris.len() / 2);
    let mut used_verts: HashSet<u32> = HashSet::new();
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut signed_vol6 = 0.0_f64;

    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a == b {
                return Err(format!("degenerate edge ({a}, {b}) in triangle {t:?}"));
            }
            if !directed.insert((a, b)) {
                return Err(format!("duplicate directed edge ({a}, {b})"));
            }
            undirected.insert((a.min(b), a.max(b)));
            used_verts.insert(a);
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
        let [pa, pb, pc] = t.map(|i| coords[i as usize]);
        let cross = [
            pb[1] * pc[2] - pb[2] * pc[1],
            pb[2] * pc[0] - pb[0] * pc[2],
            pb[0] * pc[1] - pb[1] * pc[0],
        ];
        signed_vol6 += pa[0] * cross[0] + pa[1] * cross[1] + pa[2] * cross[2];
    }

    for &(a, b) in &directed {
        if !directed.contains(&(b, a)) {
            return Err(format!("open boundary edge ({a}, {b}) lacks partner"));
        }
    }

    // Connected components of used vertices.
    let mut visited: HashSet<u32> = HashSet::new();
    let mut components = 0usize;
    for &v in &used_verts {
        if visited.insert(v) {
            components += 1;
            let mut stack = vec![v];
            while let Some(u) = stack.pop() {
                if let Some(nbrs) = adj.get(&u) {
                    for &w in nbrs {
                        if visited.insert(w) {
                            stack.push(w);
                        }
                    }
                }
            }
        }
    }

    let v_count = used_verts.len() as i64;
    let e_count = undirected.len() as i64;
    let f_count = tris.len() as i64;
    let euler = v_count - e_count + f_count;
    let expected = 2 * components as i64;
    if euler != expected {
        return Err(format!(
            "Euler characteristic mismatch: V({v_count}) - E({e_count}) + F({f_count}) = {euler}, expected 2*components = {expected}"
        ));
    }
    Ok((components, signed_vol6 / 6.0))
}

#[test]
fn inv_geom2d_area_offset_monotonicity_and_boolean_identities() {
    run_property(
        "geom2d_invariants",
        0xDE51_6001_0000_0001,
        96,
        |rng, _trial| {
            let n_a = rng.usize_range(5, 10);
            let n_b = rng.usize_range(5, 10);
            let a_ring = star_polygon(rng, 0.0, 0.0, n_a, 15.0, 30.0);
            let bx = rng.f64_range(-15.0, 15.0);
            let by = rng.f64_range(-15.0, 15.0);
            let b_ring = star_polygon(rng, bx, by, n_b, 12.0, 25.0);

            // Positive signed area for CCW rings; reversal negates signed area.
            let area_a = signed_area(&a_ring);
            let area_b = signed_area(&b_ring);
            if !(area_a > 0.0 && area_b > 0.0) {
                return Err(format!(
                    "CCW rings had non-positive area: {area_a}, {area_b}"
                ));
            }
            let mut rev_a = a_ring.clone();
            rev_a.reverse();
            if (signed_area(&rev_a) + area_a).abs() > 1e-10 * area_a {
                return Err("reversing ring did not negate signed_area".into());
            }

            // Offset monotonicity: outward increases area, small inward decreases area.
            let reg_a: Region = vec![a_ring.clone()];
            let reg_b: Region = vec![b_ring.clone()];
            let delta = rng.f64_range(0.5, 3.0);
            let grown = offset_uniform(&reg_a, delta, Join::Round, 10.0_f64.to_radians())
                .map_err(|e| format!("outward offset: {e}"))?;
            let shrunk = offset_uniform(&reg_a, -delta, Join::Round, 10.0_f64.to_radians())
                .map_err(|e| format!("inward offset: {e}"))?;
            let area_grown = region_area(&grown);
            let area_shrunk = region_area(&shrunk);
            if !(area_grown > area_a + 1e-6) {
                return Err(format!(
                    "outward offset by {delta} did not increase area: {area_grown} <= {area_a}"
                ));
            }
            if !(area_shrunk > 0.0 && area_shrunk < area_a - 1e-6) {
                return Err(format!(
                    "inward offset by {delta} did not shrink area cleanly: {area_shrunk} vs {area_a}"
                ));
            }

            // Boolean inclusion-exclusion identities.
            let uni = boolean(&reg_a, &reg_b, BoolOp::Union, FillRule::NonZero);
            let inter = boolean(&reg_a, &reg_b, BoolOp::Intersection, FillRule::NonZero);
            let diff = boolean(&reg_a, &reg_b, BoolOp::Difference, FillRule::NonZero);
            let xor = boolean(&reg_a, &reg_b, BoolOp::Xor, FillRule::NonZero);

            let (au, ai, ad, ax) = (
                region_area(&uni),
                region_area(&inter),
                region_area(&diff),
                region_area(&xor),
            );
            let tol = 1e-4 * (area_a + area_b).max(1.0);
            if ((au + ai) - (area_a + area_b)).abs() > tol {
                return Err(format!(
                    "area(A U B) + area(A n B) != area(A) + area(B): {au} + {ai} vs {area_a} + {area_b}"
                ));
            }
            if ((ad + ai) - area_a).abs() > tol {
                return Err(format!(
                    "area(A \\ B) + area(A n B) != area(A): {ad} + {ai} vs {area_a}"
                ));
            }
            if (ax - (au - ai)).abs() > tol {
                return Err(format!(
                    "area(A XOR B) != area(A U B) - area(A n B): {ax} vs {} - {}",
                    au, ai
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn inv_cdt_area_ccw_and_zero_area_ring_rejection() {
    run_property(
        "cdt_invariants",
        0xDE51_6002_0000_0002,
        96,
        |rng, _trial| {
            let n_out = rng.usize_range(5, 14);
            let outer = star_polygon(rng, 0.0, 0.0, n_out, 20.0, 35.0);
            let n_hole = rng.usize_range(4, 8);
            let mut hole = star_polygon(rng, 0.0, 0.0, n_hole, 4.0, 10.0);
            hole.reverse(); // Holes must be CW.

            let outer_ids: Vec<u32> = (0..n_out as u32).collect();
            let hole_ids: Vec<u32> = (n_out as u32..(n_out + n_hole) as u32).collect();
            let mut all_pts = outer.clone();
            all_pts.extend(hole.iter().copied());

            let tris = triangulate(&[(outer_ids, outer.clone()), (hole_ids, hole.clone())])
                .map_err(|e| format!("triangulate failed: {e}"))?;
            let expected_tris = n_out + n_hole;
            if tris.len() != expected_tris {
                return Err(format!(
                    "triangle count {} != expected {expected_tris}",
                    tris.len()
                ));
            }

            let mut total_area = 0.0;
            for t in &tris {
                let tri_pts = [
                    all_pts[t[0] as usize],
                    all_pts[t[1] as usize],
                    all_pts[t[2] as usize],
                ];
                let a = signed_area(&tri_pts);
                if !(a > 0.0) {
                    return Err(format!("non-CCW triangle {t:?} with area {a}"));
                }
                total_area += a;
            }
            let expected_area = signed_area(&outer) + signed_area(&hole);
            if (total_area - expected_area).abs() > 1e-9 * expected_area.max(1.0) {
                return Err(format!(
                    "CDT area {total_area} != polygon area {expected_area}"
                ));
            }
            Ok(())
        },
    );

    // Regression for Fix 3: zero-area collinear ring rejected (both alone and inside an outer ring).
    let collinear = vec![[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]];
    assert!(
        triangulate(&[(vec![0, 1, 2], collinear.clone())]).is_err(),
        "standalone zero-area ring must be rejected"
    );
    let outer = vec![[-10.0, -10.0], [20.0, -10.0], [20.0, 20.0], [-10.0, 20.0]];
    assert!(
        triangulate(&[(vec![0, 1, 2, 3], outer), (vec![4, 5, 6], collinear)]).is_err(),
        "zero-area ring inside outer ring must not be misclassified as a hole"
    );
}

#[test]
fn inv_dubins_end_pose_gradient_and_degenerate_inputs() {
    run_property(
        "dubins_3d_invariants",
        0xDE51_6003_0000_0003,
        96,
        |rng, _trial| {
            let width = rng.f64_range(0.0, 6.0);
            let min_radius = 0.5 * width + rng.f64_range(12.0, 35.0);
            let max_gradient = rng.f64_range(0.08, 0.20);
            let opts = GradeOptions {
                min_radius,
                max_gradient,
                tunnel_width: width,
                loop_turn: None,
                loops_at_end: rng.next_u64() & 1 == 1,
            };
            let start = [
                rng.f64_range(-50.0, 50.0),
                rng.f64_range(-50.0, 50.0),
                rng.f64_range(-50.0, 50.0),
                rng.f64_range(0.0, 360.0),
            ];
            let end = [
                rng.f64_range(-150.0, 150.0),
                rng.f64_range(-150.0, 150.0),
                rng.f64_range(-100.0, 100.0),
                rng.f64_range(0.0, 360.0),
            ];
            let path = dubins_3d(start, end, &opts).map_err(|e| format!("dubins_3d: {e}"))?;
            let (p, psi) = path.centreline.end();
            for k in 0..3 {
                if (p[k] - end[k]).abs() > 1e-6 {
                    return Err(format!("end coord[{k}] mismatch: {} vs {}", p[k], end[k]));
                }
            }
            let dpsi = (psi - heading_of(end[3])).rem_euclid(TAU);
            let ang_err = dpsi.min(TAU - dpsi);
            if ang_err > 1e-6 {
                return Err(format!("end heading error {ang_err} rad"));
            }
            let max_in = path.centreline.max_inside_gradient(width);
            if max_in > max_gradient * (1.0 + 1e-8) {
                return Err(format!(
                    "max_inside_gradient {max_in} exceeds max_gradient {max_gradient}"
                ));
            }
            let chord = (end[0] - start[0]).hypot(end[1] - start[1]);
            let plan = path.centreline.plan_length();
            let len3d = path.centreline.length_3d();
            if plan + 1e-7 < chord || len3d + 1e-7 < plan {
                return Err(format!(
                    "length inequality violated: chord={chord}, plan={plan}, len3d={len3d}"
                ));
            }

            // Regression for Fix 3: sample() with non-positive / non-finite step must never
            // hang or OOM and must return start + 1 endpoint per non-zero segment.
            let expected_pts = 1 + path
                .centreline
                .segments
                .iter()
                .filter(|s| s.plan_length > 0.0)
                .count();
            for bad_step in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let sampled = path.centreline.sample(bad_step);
                if sampled.len() != expected_pts {
                    return Err(format!(
                        "sample({bad_step}) returned {} points, expected {expected_pts}",
                        sampled.len()
                    ));
                }
            }
            Ok(())
        },
    );

    // Regression for Fix 3: planar_words with invalid radius or non-finite coords returns empty.
    let s = [0.0, 0.0, 0.0, 0.0];
    let e = [100.0, 0.0, 0.0, 90.0];
    for bad_r in [0.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(planar_words(s, e, bad_r).is_empty(), "radius {bad_r}");
    }
    assert!(planar_words([f64::NAN, 0.0, 0.0, 0.0], e, 25.0).is_empty());
    assert!(planar_words(s, [0.0, f64::INFINITY, 0.0, 0.0], 25.0).is_empty());

    // Regression for Fix 3: sweep_profile with <= 1 state returns empty mesh cleanly.
    let empty_line = Centreline {
        start: [0.0, 0.0, 0.0, 0.0],
        segments: vec![],
    };
    let mesh = sweep_profile(&empty_line, 5.0, 5.0, 1.0);
    assert!(mesh.coords.is_empty() && mesh.triangles.is_empty());

    let zero_line = Centreline {
        start: [0.0, 0.0, 0.0, 0.0],
        segments: vec![Segment {
            turn: Turn::S,
            plan_length: 0.0,
            radius: 0.0,
            gradient: 0.0,
        }],
    };
    let mesh_z = sweep_profile(&zero_line, 5.0, 5.0, 1.0);
    assert!(mesh_z.coords.is_empty() && mesh_z.triangles.is_empty());
}

#[test]
fn inv_void_below_pinched_daylight_and_pit_surface_manifold() {
    // 1. Regression for Fix 3: void_below extracts valid closed daylight loops even when two
    // pit sheets touch at a pinched vertex on flat ground.
    // Construct a closed pit solid consisting of two inverted square pyramids below z = 0
    // sharing a single vertex at (0, 0, 0) on the ground plane z = 0, capped flat at z = 0.
    let topo = Topography::new(
        vec![
            [-20.0, -20.0, 0.0],
            [20.0, -20.0, 0.0],
            [20.0, 20.0, 0.0],
            [-20.0, 20.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    // Two square basins touching at (0, 0, 0):
    // Basin A: [0, 4] x [0, 4], apex at (2, 2, -3).
    // Basin B: [-4, 0] x [-4, 0], apex at (-2, -2, -3).
    // Outward-oriented closed pit solid (walls point downward/outward, caps point upward at z=0).
    let coords = vec![
        [0.0, 0.0, 0.0],    // 0: shared pinch vertex!
        [4.0, 0.0, 0.0],    // 1
        [4.0, 4.0, 0.0],    // 2
        [0.0, 4.0, 0.0],    // 3
        [2.0, 2.0, -3.0],   // 4: apex A
        [-4.0, 0.0, 0.0],   // 5
        [-4.0, -4.0, 0.0],  // 6
        [0.0, -4.0, 0.0],   // 7
        [-2.0, -2.0, -3.0], // 8: apex B
    ];
    let tris = vec![
        // Basin A pit walls (downward normal -> CW in plan)
        [0, 4, 1],
        [1, 4, 2],
        [2, 4, 3],
        [3, 4, 0],
        // Basin A flat cap (upward normal -> CCW in plan)
        [0, 1, 2],
        [0, 2, 3],
        // Basin B pit walls (downward normal -> CW in plan)
        [0, 8, 5],
        [5, 8, 6],
        [6, 8, 7],
        [7, 8, 0],
        // Basin B flat cap (upward normal -> CCW in plan)
        [0, 5, 6],
        [0, 6, 7],
    ];
    let v = void_below(&topo, &coords, &tris).expect("void_below on pinched basins");
    assert_eq!(
        v.daylight.len(),
        2,
        "expected 2 distinct daylight loops around the two pinched basins, got {:?}",
        v.daylight
    );
    for (idx, lp) in v.daylight.iter().enumerate() {
        assert!(
            lp.len() >= 4,
            "daylight loop {idx} has too few vertices: {}",
            lp.len()
        );
        for p in lp {
            assert!(
                p[2].abs() < 1e-9,
                "daylight vertex not on ground z=0: {p:?}"
            );
        }
    }
    let (comps, vol) = verify_closed_oriented_manifold(&v.coords, &v.triangles)
        .expect("void_below mesh must be a closed oriented 2-manifold");
    assert_eq!(comps, 2, "pinched basins split into 2 manifold components");
    // Each pyramid has volume (1/3) * base_area(16) * height(3) = 16; total = 32.
    assert!((vol - 32.0).abs() < 1e-6, "volume {vol} vs 32.0");

    // 2. Closed pit_surface manifold invariant across random ramp-free multi-bench pits.
    run_property(
        "pit_surface_manifold_and_volume",
        0xDE51_6004_0000_0004,
        16,
        |rng, _trial| {
            let (nx, ny, nz) = (24u32, 24u32, rng.usize_range(2, 4) as u32);
            let grid = BlockGrid::regular(
                [0.0; 3],
                [10.0; 3],
                [nx, ny, nz],
                [0.0; 3],
                None,
                Some("m".into()),
            )
            .map_err(|e| format!("grid: {e}"))?;
            let n = grid.n_blocks();
            let x0 = rng.f64_range(60.0, 90.0);
            let x1 = x0 + rng.f64_range(50.0, 80.0);
            let y0 = rng.f64_range(60.0, 90.0);
            let y1 = y0 + rng.f64_range(50.0, 80.0);
            let shell: Vec<bool> = (0..n)
                .map(|node| {
                    let (i, j, _) = grid.ijk_of_node(node);
                    let (cx, cy) = ((i as f64 + 0.5) * 10.0, (j as f64 + 0.5) * 10.0);
                    cx > x0 && cx < x1 && cy > y0 && cy < y1
                })
                .collect();
            let face_deg = rng.f64_range(55.0, 75.0);
            let berm_m = rng.f64_range(4.0, 8.0);
            let slopes = SlopeSectorTable::new(
                vec![SlopeSectorRow {
                    domain: 1,
                    azimuth_deg: 0.0,
                    face_angle_deg: face_deg,
                    bench_height_m: 10.0,
                    berm_width_m: berm_m,
                    min_berm_width_m: 3.0,
                    inter_ramp_deg: None,
                    ramp_allowance_deg: None,
                }],
                AzimuthInterp::Cosine,
            )
            .map_err(|e| format!("slopes: {e}"))?;
            let params = PitDesignParams {
                min_floor_width_m: 30.0,
                smoothing_radius_m: rng.f64_range(0.0, 5.0),
                arc_step_deg: 10.0,
                ramps: Vec::new(),
                topography: None,
            };
            let pit = design_pit(&grid, &vec![1; n], &shell, &slopes, &params, &[], &[], None)
                .map_err(|e| format!("design_pit: {e}"))?;
            if pit
                .validation
                .findings
                .iter()
                .any(|f| f.severity == Severity::Error)
            {
                return Err(format!(
                    "pit validation errors: {:?}",
                    pit.validation.findings
                ));
            }
            let (surf_coords, surf_tris) =
                pit_surface(&pit).map_err(|e| format!("pit_surface: {e}"))?;
            let (comps, vol) = verify_closed_oriented_manifold(&surf_coords, &surf_tris)?;
            if comps != 1 {
                return Err(format!("expected 1 manifold component, got {comps}"));
            }
            if !(vol > 0.0 && vol.is_finite()) {
                return Err(format!("non-positive pit volume: {vol}"));
            }
            Ok(())
        },
    );
}
