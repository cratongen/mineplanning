//! Property-based regression tests for historical bugfixes in `mineplanning-design`.

use std::collections::{HashMap, HashSet, VecDeque};

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{AzimuthInterp, BlockGrid, SlopeSectorRow, SlopeSectorTable};
use mineplanning_design::pit_design::{
    PitDesign, PitDesignParams, RampRule, design_pit, pit_surface,
};
use mineplanning_design::topo::{Topography, void_below};

struct Rng(SplitMix64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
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

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn tri_area_3d(coords: &[[f64; 3]], t: &[u32; 3]) -> f64 {
    let a = coords[t[0] as usize];
    let b = coords[t[1] as usize];
    let c = coords[t[2] as usize];
    let cr = cross3(sub3(b, a), sub3(c, a));
    0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
}

fn signed_volume(coords: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    tris.iter()
        .map(|t| {
            let a = coords[t[0] as usize];
            let b = coords[t[1] as usize];
            let c = coords[t[2] as usize];
            dot3(a, cross3(b, c)) / 6.0
        })
        .sum()
}

/// Checks that `(coords, tris)` is a strict closed oriented 2-manifold:
/// - Every directed half-edge `(a, b)` occurs at most once and has exact twin `(b, a)`.
/// - Every vertex link is a single cycle (no pinch vertices).
/// - Euler characteristic `V_used - E + F == 2 * components`.
/// - Strictly positive enclosed volume.
/// - Optionally, every triangle has strictly positive 3D area.
///
/// Returns `(n_components, volume)`.
fn verify_strict_closed_2_manifold(
    coords: &[[f64; 3]],
    tris: &[[u32; 3]],
    min_area: f64,
) -> Result<(usize, f64), String> {
    if tris.is_empty() {
        return Err("mesh has zero triangles".into());
    }
    let nv = coords.len() as u32;
    let mut next: HashMap<(u32, u32), u32> = HashMap::with_capacity(3 * tris.len());
    let mut around: HashMap<u32, Vec<u32>> = HashMap::new();

    for (fi, t) in tris.iter().enumerate() {
        for &v in t {
            if v >= nv {
                return Err(format!(
                    "triangle {fi} indexes out-of-range vertex {v} >= {nv}"
                ));
            }
        }
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            return Err(format!("triangle {fi} has repeated vertex {t:?}"));
        }
        let area = tri_area_3d(coords, t);
        if !(area.is_finite() && area > min_area) {
            return Err(format!(
                "triangle {fi} ({t:?}) is degenerate or zero-area (area={area:.3e})"
            ));
        }
        for k in 0..3 {
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            if next.insert((a, b), c).is_some() {
                return Err(format!(
                    "directed half-edge ({a}, {b}) ({:?} -> {:?}) occurs more than once (non-manifold edge)",
                    coords[a as usize], coords[b as usize]
                ));
            }
            around.entry(a).or_default().push(b);
        }
    }

    for &(a, b) in next.keys() {
        if !next.contains_key(&(b, a)) {
            return Err(format!(
                "open boundary half-edge ({a}, {b}) ({:?} -> {:?}) has no twin ({b}, {a})",
                coords[a as usize], coords[b as usize]
            ));
        }
    }

    // Single-cycle vertex link check around every referenced vertex.
    for (&a, neighbours) in &around {
        let start = neighbours[0];
        let mut cur = next[&(a, start)];
        let mut steps = 1usize;
        while cur != start {
            cur = *next
                .get(&(a, cur))
                .ok_or_else(|| format!("broken vertex link around vertex {a}"))?;
            steps += 1;
            if steps > neighbours.len() {
                return Err(format!(
                    "vertex {a} link did not close within degree {}",
                    neighbours.len()
                ));
            }
        }
        if steps != neighbours.len() {
            return Err(format!(
                "pinch vertex {a}: single cycle visited {steps} of {} incident faces",
                neighbours.len()
            ));
        }
    }

    // Connected components over referenced vertices.
    let mut visited: HashSet<u32> = HashSet::with_capacity(around.len());
    let mut components = 0usize;
    for &v in around.keys() {
        if visited.insert(v) {
            components += 1;
            let mut q = VecDeque::from([v]);
            while let Some(u) = q.pop_front() {
                for &w in &around[&u] {
                    if visited.insert(w) {
                        q.push_back(w);
                    }
                }
            }
        }
    }

    let v_count = around.len() as i64;
    let f_count = tris.len() as i64;
    let e_count = (next.len() / 2) as i64;
    let chi = v_count - e_count + f_count;
    let expected_chi = 2 * components as i64;
    if chi != expected_chi {
        return Err(format!(
            "Euler characteristic mismatch: V({v_count}) - E({e_count}) + F({f_count}) = {chi}, \
             expected 2 * components ({expected_chi})"
        ));
    }

    let vol = signed_volume(coords, tris);
    if !(vol.is_finite() && vol > 0.0) {
        return Err(format!("enclosed volume must be positive; got {vol}"));
    }

    Ok((components, vol))
}

/// Builds a randomized tight-turn spiral pit design inside a 40x40xnz block grid.
fn build_random_spiral_pit(rng: &mut Rng) -> Result<PitDesign, String> {
    let (nx, ny) = (40u32, 40u32);
    let nz = rng.usize_range(4, 6) as u32;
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

    let base_r = rng.f64_range(42.0, 58.0);
    let aspect = rng.f64_range(0.85, 1.15);
    let grow = rng.f64_range(16.0, 19.5);
    let shell: Vec<bool> = (0..n)
        .map(|node| {
            let (i, j, k) = grid.ijk_of_node(node);
            let dx = (i as f64 + 0.5) * 10.0 - 200.0;
            let dy = (j as f64 + 0.5) * 10.0 - 200.0;
            let r = (dx / aspect).hypot(dy * aspect);
            r < base_r + grow * k as f64
        })
        .collect();

    let face_angle_deg = rng.f64_range(65.0, 75.0);
    let berm_width_m = rng.f64_range(5.0, 7.5);
    let slopes = SlopeSectorTable::new(
        vec![SlopeSectorRow {
            domain: 1,
            azimuth_deg: 0.0,
            face_angle_deg,
            bench_height_m: 10.0,
            berm_width_m,
            min_berm_width_m: 4.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        }],
        AzimuthInterp::Cosine,
    )
    .map_err(|e| format!("slopes: {e}"))?;

    // Tight inner bends: wide haul road with smoothing radius comparable to road width
    // so inner bends naturally fold the raw offset polyline of the inside road edge.
    let width_m = rng.f64_range(18.0, 24.0);
    let min_turn_radius_m = width_m * rng.f64_range(0.60, 0.85);
    let max_gradient = rng.f64_range(0.08, 0.12);
    let clockwise = rng.bool();
    let exit_angle = rng.f64_range(0.0, std::f64::consts::TAU);
    let exit_r = (base_r + grow * nz as f64 + 30.0).min(185.0);
    let exit_point = [
        200.0 + exit_r * exit_angle.cos(),
        200.0 + exit_r * exit_angle.sin(),
        f64::from(nz) * 10.0,
    ];
    let exit_azimuth_deg = rng.f64_range(0.0, 360.0);
    let smoothing_radius_m = rng.f64_range(15.0, 22.0);
    let min_floor_width_m = rng.f64_range(26.0, 34.0);

    let ramp = RampRule {
        exit_point,
        exit_azimuth_deg,
        width_m,
        max_gradient,
        clockwise,
        single_lane_width_m: None,
        single_lane_benches: 0,
        min_turn_radius_m,
        switchback_radius_m: min_turn_radius_m.max(25.0),
        switchback_graded: false,
        switchback_azimuths_deg: Vec::new(),
    };
    let params = PitDesignParams {
        min_floor_width_m,
        smoothing_radius_m,
        arc_step_deg: 5.0,
        ramps: vec![ramp],
        topography: None,
    };
    design_pit(&grid, &vec![1; n], &shell, &slopes, &params, &[], &[], None)
        .map_err(|e| format!("design_pit: {e}"))
}

/// Counts stations where an inside road edge steps backward against the centreline direction
/// (the tight-turn fold condition trimmed by commit `a0caf61`).
fn count_inner_edge_folds(pit: &PitDesign) -> usize {
    let in_pit: Vec<_> = pit.ramp.iter().filter(|s| !s.exit).collect();
    let mut folds = 0usize;
    for w in in_pit.windows(2) {
        let (a, b) = (w[0], w[1]);
        let dc = [b.p[0] - a.p[0], b.p[1] - a.p[1]];
        let dl = [b.left[0] - a.left[0], b.left[1] - a.left[1]];
        let dr = [b.right[0] - a.right[0], b.right[1] - a.right[1]];
        if dc[0] * dl[0] + dc[1] * dl[1] < 0.0 || dc[0] * dr[0] + dc[1] * dr[1] < 0.0 {
            folds += 1;
        }
    }
    folds
}

/// Commit `a0caf61` - `fix(design): trim folded inner road edges and keep the clipped pit surface a strict 2-manifold`.
///
/// Verifies over 24 randomized tight-turn spiral pit designs (varying base radius, aspect,
/// bench count, road width, turn radius, ramp gradient, clockwise direction, and exit pose)
/// that `pit_surface` succeeds and produces a strict closed oriented 2-manifold with
/// `V - E + F = 2 * components`, positive enclosed volume, and no degenerate zero-area
/// triangles.
#[test]
fn prop_a0caf61_tight_turn_spiral_pit_surface_is_strict_2_manifold() {
    let mut folded_trials = 0usize;

    run_property(
        "a0caf61_spiral_pit_surface_2_manifold",
        0xA0CA_F610_0000_0001,
        24,
        |rng, _trial| {
            let pit = build_random_spiral_pit(rng)?;
            if count_inner_edge_folds(&pit) > 0 {
                folded_trials += 1;
            }
            let (coords, tris) = pit_surface(&pit).map_err(|e| format!("pit_surface: {e}"))?;
            let (components, vol) = verify_strict_closed_2_manifold(&coords, &tris, 1e-12)?;
            if components != 1 {
                return Err(format!(
                    "single spiral pit should be 1 closed manifold component; got {components}"
                ));
            }
            if vol < 1e4 {
                return Err(format!("unexpectedly tiny pit volume: {vol}"));
            }
            Ok(())
        },
    );

    assert!(
        folded_trials >= 10,
        "expected at least 10 trials with folded inner road edges; got {folded_trials}/24"
    );
}

fn single_tri_plane_topography(z0: f64, gx: f64, gy: f64, extent: f64) -> Topography {
    let eval = |x: f64, y: f64| [x, y, z0 + gx * x + gy * y];
    let v = vec![
        eval(-extent, -extent),
        eval(3.0 * extent, -extent),
        eval(-extent, 3.0 * extent),
    ];
    Topography::new(v, vec![[0, 1, 2]]).expect("valid single-triangle planar topography")
}

/// Commit `a0caf61` - `fix(design): trim folded inner road edges and keep the clipped pit surface a strict 2-manifold`.
///
/// Verifies over 64 randomized trials that `void_below` (and its internal `split_pinches`
/// pass) produces a strict closed oriented 2-manifold with unique twin half-edges, single-cycle
/// vertex links (no pinch vertices), and exact volume preservation:
/// - Trials 0..24: `2..=5` outward-oriented square pyramidal bowls glued along shared ridge
///   edges and shared corner vertices on flat topographies; verifies `k` separated manifold
///   components, duplicated pinch vertices, and exact analytical volume conservation.
/// - Trials 24..48: `2..=5` outward-oriented tetrahedral lobes meeting at a shared pinch vertex
///   on flat and randomly sloped topographies with transverse rim crossings; verifies `k`
///   separated manifold components and exact analytical volume conservation.
/// - Trials 48..64: designed spiral pits clipped against flat and sloped topographies at exact
///   ramp station, bench, and rim elevations; verifies strict 2-manifoldness and exact volume
///   preservation at the rim.
#[test]
fn prop_a0caf61_void_below_splits_pinches_and_preserves_volume() {
    let mut pinch_splits_observed = 0usize;

    run_property(
        "a0caf61_void_below_strict_2_manifold",
        0xA0CA_F610_0000_0002,
        64,
        |rng, trial| {
            if trial < 24 {
                // Edge-pinched + vertex-pinched multi-lobe solids: 2..=5 downward square
                // bowls glued along shared axis-aligned ridge edges and shared corner vertices at
                // flat ground elevation `z0`, so 4 faces meet on every shared ridge edge and up to
                // 4 lobes meet at shared corner vertices.
                let z0 = rng.f64_range(-20.0, 30.0);
                let topo = single_tri_plane_topography(z0, 0.0, 0.0, 300.0);
                let ox = rng.f64_range(-20.0, 20.0);
                let oy = rng.f64_range(-20.0, 20.0);

                // Choose either a 1xK strip (K in 2..=5, sharing K-1 ridge edges) or a 2x2 grid
                // (4 lobes sharing 4 ridge edges and a 4-way central pinch vertex).
                let cells: Vec<(f64, f64, f64, f64)> = if trial % 2 == 0 {
                    let k = rng.usize_range(2, 5);
                    let mut x = ox;
                    let h = rng.f64_range(15.0, 35.0);
                    (0..k)
                        .map(|_| {
                            let w = rng.f64_range(15.0, 35.0);
                            let cell = (x, x + w, oy, oy + h);
                            x += w;
                            cell
                        })
                        .collect()
                } else {
                    let w0 = rng.f64_range(15.0, 35.0);
                    let w1 = rng.f64_range(15.0, 35.0);
                    let h0 = rng.f64_range(15.0, 35.0);
                    let h1 = rng.f64_range(15.0, 35.0);
                    vec![
                        (ox, ox + w0, oy, oy + h0),
                        (ox + w0, ox + w0 + w1, oy, oy + h0),
                        (ox, ox + w0, oy + h0, oy + h0 + h1),
                        (ox + w0, ox + w0 + w1, oy + h0, oy + h0 + h1),
                    ]
                };
                let k = cells.len();

                let mut coords: Vec<[f64; 3]> = Vec::new();
                let mut vert_map: HashMap<[u64; 3], u32> = HashMap::new();
                let mut add_vert = |p: [f64; 3]| -> u32 {
                    let key = p.map(f64::to_bits);
                    *vert_map.entry(key).or_insert_with(|| {
                        let id = coords.len() as u32;
                        coords.push(p);
                        id
                    })
                };

                let mut tris: Vec<[u32; 3]> = Vec::new();
                let mut expected_volume = 0.0;
                for &(x0, x1, y0, y1) in &cells {
                    let v00 = add_vert([x0, y0, z0]);
                    let v10 = add_vert([x1, y0, z0]);
                    let v11 = add_vert([x1, y1, z0]);
                    let v01 = add_vert([x0, y1, z0]);
                    let ax = x0 + rng.f64_range(0.25, 0.75) * (x1 - x0);
                    let ay = y0 + rng.f64_range(0.25, 0.75) * (y1 - y0);
                    let depth = rng.f64_range(6.0, 30.0);
                    let ia = add_vert([ax, ay, z0 - depth]);

                    // Four downward-facing side triangles (CW in plan) + upward base cap at z0.
                    tris.push([v00, ia, v10]);
                    tris.push([v10, ia, v11]);
                    tris.push([v11, ia, v01]);
                    tris.push([v01, ia, v00]);
                    tris.push([v00, v10, v11]);
                    tris.push([v00, v11, v01]);

                    expected_volume += (x1 - x0) * (y1 - y0) * depth / 3.0;
                }

                let v = void_below(&topo, &coords, &tris)
                    .map_err(|e| format!("void_below on {k}-lobe edge-pinched solid: {e}"))?;
                let (components, vol) =
                    verify_strict_closed_2_manifold(&v.coords, &v.triangles, 1e-12)?;
                if components != k {
                    return Err(format!(
                        "expected {k} separated manifold components from {k}-lobe edge pinch; got {components}"
                    ));
                }
                if (vol - expected_volume).abs() > 1e-7 * expected_volume.max(1.0) {
                    return Err(format!(
                        "edge-pinch volume not preserved: got {vol:.9}, expected {expected_volume:.9}"
                    ));
                }
                let mut unique_pos: HashSet<[u64; 3]> = HashSet::new();
                let duplicated = v
                    .coords
                    .iter()
                    .filter(|p| !unique_pos.insert(p.map(f64::to_bits)))
                    .count();
                if duplicated < 2 * (k - 1) {
                    return Err(format!(
                        "expected at least {} duplicated pinch vertices for {k} edge-pinched lobes; got {duplicated}",
                        2 * (k - 1)
                    ));
                }
                pinch_splits_observed += 1;
            } else if trial < 48 {
                // Vertex-pinched multi-lobe solids on flat and randomly sloped topographies:
                // k in 2..=5 downward tetrahedra meeting at a single shared pinch vertex O on
                // the ground plane, with outer rim vertices strictly above the ground plane so
                // every clipped edge crosses the plane transversely.
                let k = rng.usize_range(2, 5);
                let z0 = rng.f64_range(-20.0, 30.0);
                let (gx, gy) = if rng.bool() {
                    (0.0, 0.0)
                } else {
                    (rng.f64_range(-0.15, 0.15), rng.f64_range(-0.15, 0.15))
                };
                let topo = single_tri_plane_topography(z0, gx, gy, 300.0);
                let ground_z = |x: f64, y: f64| z0 + gx * x + gy * y;

                let ox = rng.f64_range(-15.0, 15.0);
                let oy = rng.f64_range(-15.0, 15.0);
                let origin = [ox, oy, ground_z(ox, oy)];

                let mut coords = vec![origin];
                let mut tris: Vec<[u32; 3]> = Vec::new();
                let mut expected_volume = 0.0;

                let base_angle = rng.f64_range(0.0, std::f64::consts::TAU);
                let sector = std::f64::consts::TAU / (k as f64);
                for i in 0..k {
                    let a0 = base_angle + sector * (i as f64) + 0.12 * sector;
                    let a1 = base_angle + sector * ((i + 1) as f64) - 0.12 * sector;
                    let r0 = rng.f64_range(20.0, 55.0);
                    let r1 = rng.f64_range(20.0, 55.0);
                    let (x0, y0) = (ox + r0 * a0.cos(), oy + r0 * a0.sin());
                    let (x1, y1) = (ox + r1 * a1.cos(), oy + r1 * a1.sin());
                    let rise = rng.f64_range(4.0, 12.0);
                    let depth = rng.f64_range(8.0, 30.0);

                    let ip = coords.len() as u32;
                    coords.push([x0, y0, ground_z(x0, y0) + rise]);
                    let iq = coords.len() as u32;
                    coords.push([x1, y1, ground_z(x1, y1) + rise]);

                    // Strictly interior barycentric apex below ground.
                    let w1 = rng.f64_range(0.22, 0.42);
                    let w2 = rng.f64_range(0.22, 0.42);
                    let w0 = 1.0 - w1 - w2;
                    let ax = w0 * ox + w1 * x0 + w2 * x1;
                    let ay = w0 * oy + w1 * y0 + w2 * y1;
                    let ia = coords.len() as u32;
                    coords.push([ax, ay, ground_z(ax, ay) - depth]);

                    // Exact clipped base polygon on the ground plane:
                    // Edge A -> P crosses ground at t = depth / (depth + rise),
                    // Edge A -> Q crosses ground at t = depth / (depth + rise),
                    // Edge O -> P and O -> Q meet ground at O.
                    let t = depth / (depth + rise);
                    let mp = [ax + t * (x0 - ax), ay + t * (y0 - ay)];
                    let mq = [ax + t * (x1 - ax), ay + t * (y1 - ay)];
                    let plan_cross = (mp[0] - ox) * (mq[1] - oy) - (mp[1] - oy) * (mq[0] - ox);
                    if plan_cross <= 1e-6 {
                        return Err(format!("non-CCW clipped wedge {i}: cross={plan_cross}"));
                    }
                    expected_volume += 0.5 * plan_cross * depth / 3.0;

                    // Three downward-facing side triangles (CW in plan) + upward cap above ground.
                    tris.push([0, ia, ip]);
                    tris.push([ip, ia, iq]);
                    tris.push([iq, ia, 0]);
                    tris.push([0, ip, iq]);
                }

                let v = void_below(&topo, &coords, &tris)
                    .map_err(|e| format!("void_below on {k}-lobe vertex-pinched solid: {e}"))?;
                let (components, vol) =
                    verify_strict_closed_2_manifold(&v.coords, &v.triangles, 1e-12)?;
                if components != k {
                    return Err(format!(
                        "expected {k} separated manifold components from {k}-lobe vertex pinch; got {components}"
                    ));
                }
                if (vol - expected_volume).abs() > 1e-7 * expected_volume.max(1.0) {
                    return Err(format!(
                        "vertex-pinch volume not preserved: got {vol:.9}, expected {expected_volume:.9}"
                    ));
                }
                let mut unique_pos: HashSet<[u64; 3]> = HashSet::new();
                let duplicated = v
                    .coords
                    .iter()
                    .filter(|p| !unique_pos.insert(p.map(f64::to_bits)))
                    .count();
                if duplicated < k - 1 {
                    return Err(format!(
                        "expected at least {} duplicated pinch vertices for {k} lobes; got {duplicated}",
                        k - 1
                    ));
                }
                pinch_splits_observed += 1;
            } else {
                // Real spiral pits clipped against flat or sloped topographies at exact
                // station, bench, or rim elevations.
                let pit = build_random_spiral_pit(rng)?;
                let (coords, tris) = pit_surface(&pit).map_err(|e| format!("pit_surface: {e}"))?;
                let unclipped_vol = signed_volume(&coords, &tris);
                let z_floor = pit.floor_elevation;
                let z_rim = z_floor + f64::from(pit.n_benches) * pit.bench_height;

                let in_pit: Vec<_> = pit.ramp.iter().filter(|s| !s.exit).collect();
                let mode = (trial - 48) % 4;
                let (topo, expect_full_volume) = match mode {
                    0 => {
                        // Flat plane at exact rim elevation -> full unclipped volume preserved.
                        (single_tri_plane_topography(z_rim, 0.0, 0.0, 800.0), true)
                    }
                    1 => {
                        // Flat plane at an exact interior ramp station elevation.
                        let idx = rng.usize_range(in_pit.len() / 3, (2 * in_pit.len() / 3).max(1));
                        let z_st = in_pit[idx.min(in_pit.len() - 1)].p[2];
                        let z_clip = z_st.clamp(z_floor + pit.bench_height, z_rim - 1.0);
                        (single_tri_plane_topography(z_clip, 0.0, 0.0, 800.0), false)
                    }
                    2 => {
                        // Flat plane at an exact interior bench elevation.
                        let b = rng.usize_range(2, (pit.n_benches - 1).max(2) as usize) as u32;
                        let z_b = z_floor + f64::from(b) * pit.bench_height;
                        (single_tri_plane_topography(z_b, 0.0, 0.0, 800.0), false)
                    }
                    _ => {
                        // Gently sloped plane cutting across upper benches while staying below
                        // the rim everywhere over the pit opening.
                        let gx = rng.f64_range(-0.04, 0.04);
                        let gy = rng.f64_range(-0.04, 0.04);
                        let z_mid = z_rim - 14.0 - rng.f64_range(0.0, 6.0);
                        let z0 = z_mid - gx * 200.0 - gy * 200.0;
                        (single_tri_plane_topography(z0, gx, gy, 800.0), false)
                    }
                };

                let v = void_below(&topo, &coords, &tris)
                    .map_err(|e| format!("void_below(mode={mode}): {e}"))?;
                let (_components, vol) =
                    verify_strict_closed_2_manifold(&v.coords, &v.triangles, 0.0)?;
                if expect_full_volume {
                    if (vol - unclipped_vol).abs() > 1e-6 * unclipped_vol.max(1.0) {
                        return Err(format!(
                            "rim-level clipping altered pit volume: got {vol:.6}, unclipped {unclipped_vol:.6}"
                        ));
                    }
                } else if vol > unclipped_vol + 1e-6 * unclipped_vol.max(1.0) {
                    return Err(format!(
                        "clipped volume ({vol:.6}) exceeded unclipped pit volume ({unclipped_vol:.6})"
                    ));
                }
            }
            Ok(())
        },
    );

    assert_eq!(pinch_splits_observed, 48);
}
