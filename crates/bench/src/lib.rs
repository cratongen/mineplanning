//! Seeded synthetic workloads behind `mise run bench` (`benches/scale.rs`), one per row
//! of the performance table in `README.md`.
//!
//! Each builder makes its inputs, runs the work once, checks the result (closure,
//! nesting, mass and metal balance, solver status, standoffs), and returns the timed
//! work as a closure. The tests below run every builder on a small model.

use std::collections::BTreeMap;

use mineplanning_core::rng::Xoshiro256PlusPlus;
use mineplanning_core::{
    AzimuthInterp, BlockGrid, Destination, DestinationKind, EconomicModel, MineplanningError,
    Severity, SlopeSectorRow, SlopeSectorTable, evaluate_economics,
};
use mineplanning_design::pit_design::{PitDesign, PitDesignParams, RampRule, design_pit};
use mineplanning_design::{DevelopmentRules, design_underground_development};
use mineplanning_pit::{
    PrecedenceBuild, build_slope_precedence, solve_nested_shells, solve_ultimate_pit,
};
use mineplanning_slope::{
    DomainStrength, SlopeAcceptance, SlopeCheckParams, StrengthModel, StrengthUncertainty,
    check_pit_slopes,
};
use mineplanning_solver::{MipSettings, MipStatus, PrecedenceGraph, SelectionRule};
use mineplanning_stope::reserves::exact_block_fractions;
use mineplanning_stope::{
    BlockAttributes, GridSpec, ObjectiveMode, PillarMode, PillarRules, StopeFramework, StopeRules,
    StopeSelectionResult, build_pillar_conflicts, generate_stope_candidates, select_and_evaluate,
    select_stopes,
};

type Res<T> = Result<T, MineplanningError>;

/// One benchmark: what it runs on, what the checked run produced, and the timed work.
pub struct Workload {
    pub name: &'static str,
    pub dataset: String,
    pub summary: String,
    /// Runs the work once and returns a count from its result.
    pub run: Box<dyn Fn() -> usize>,
}

fn fail<T>(message: String) -> Res<T> {
    Err(MineplanningError::InvalidInput(format!(
        "benchmark check failed: {message}"
    )))
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs()).max(1.0)
}

/// Uniform draws in [0, 1) from one seeded stream.
fn uniforms(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    (0..n)
        .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
        .collect()
}

/// Eight wall sectors centred every 45 degrees from north, 10 m benches.
pub fn eight_sector_slopes() -> Res<SlopeSectorTable> {
    let rows = (0..8)
        .map(|k| SlopeSectorRow {
            domain: 1,
            azimuth_deg: 22.5 + 45.0 * f64::from(k),
            face_angle_deg: 70.0,
            bench_height_m: 10.0,
            berm_width_m: 6.0,
            min_berm_width_m: 4.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        })
        .collect();
    SlopeSectorTable::new(rows, AzimuthInterp::Cosine)
}

fn build(max_bench_span: u32) -> PrecedenceBuild {
    PrecedenceBuild {
        max_bench_span,
        use_ramp_allowance: false,
        reduce: true,
        memory_budget_bytes: None,
    }
}

fn grid(origin: [f64; 3], size: [f64; 3], count: [u32; 3]) -> Res<BlockGrid> {
    BlockGrid::regular(origin, size, count, [0.0; 3], None, Some("m".into()))
}

/// Slope-cone precedence with bench-by-bench transitive reduction on an
/// `nx x ny x nz` model of 10 m blocks under the eight-sector table.
pub fn precedence(nx: u32, ny: u32, nz: u32) -> Res<Workload> {
    let g = grid([0.0; 3], [10.0; 3], [nx, ny, nz])?;
    let n = g.n_blocks();
    let domain = vec![1; n];
    let slopes = eight_sector_slopes()?;
    let graph = build_slope_precedence(&g, &domain, None, &slopes, &build(8))?;
    if graph.n_nodes() as usize != n || graph.n_arcs() == 0 {
        return fail(format!(
            "precedence has {} nodes for {n} blocks",
            graph.n_nodes()
        ));
    }
    let summary = format!("{n} blocks, {} arcs", graph.n_arcs());
    Ok(Workload {
        name: "slope_cone_precedence",
        dataset: format!("{nx} x {ny} x {nz} blocks, 8 sectors, max_bench_span 8"),
        summary,
        run: Box::new(move || {
            build_slope_precedence(&g, &domain, None, &slopes, &build(8))
                .unwrap()
                .n_arcs()
        }),
    })
}

fn copper_econ() -> Res<EconomicModel> {
    let cu = |name: &str, recovery: f64, processing: f64| {
        Destination::new(
            name.into(),
            DestinationKind::Process,
            Some("cu".into()),
            8500.0,
            500.0,
            recovery,
            0.01,
            2.5,
            processing,
            0.0,
            None,
        )
    };
    let waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        2.5,
        0.0,
        0.0,
        None,
    )?;
    EconomicModel::new(vec![
        waste,
        cu("leach", 0.55, 4.0)?,
        cu("mill", 0.88, 14.0)?,
    ])
}

/// A seeded porphyry-style copper model: a Gaussian core that strengthens with depth.
pub struct PitModel {
    pub grid: BlockGrid,
    pub density: Vec<f64>,
    pub grades: BTreeMap<String, Vec<f64>>,
    pub econ: EconomicModel,
    pub graph: PrecedenceGraph,
}

pub fn pit_model(nx: u32, ny: u32, nz: u32) -> Res<PitModel> {
    let g = grid([0.0; 3], [10.0; 3], [nx, ny, nz])?;
    let n = g.n_blocks();
    let u = uniforms(202603, n);
    let sigma = 0.15 * f64::from(nx.min(ny));
    let cu = (0..n)
        .map(|node| {
            let (ix, iy, iz) = g.ijk_of_node(node);
            let dx = (f64::from(ix) + 0.5 - 0.5 * f64::from(nx)) / sigma;
            let dy = (f64::from(iy) + 0.5 - 0.5 * f64::from(ny)) / sigma;
            let depth = f64::from(nz - 1 - iz) / f64::from(nz);
            0.5 * (0.5 + u[node]) * (-0.5 * (dx * dx + dy * dy)).exp() * (1.0 + depth)
        })
        .collect();
    let graph = build_slope_precedence(&g, &vec![1; n], None, &eight_sector_slopes()?, &build(8))?;
    Ok(PitModel {
        grid: g,
        density: vec![2.75; n],
        grades: BTreeMap::from([("cu".to_string(), cu)]),
        econ: copper_econ()?,
        graph,
    })
}

fn dims(g: &BlockGrid) -> String {
    format!("{} x {} x {} blocks", g.count[0], g.count[1], g.count[2])
}

/// Pseudoflow ultimate pit at revenue factor 1 (`race` rule).
pub fn ultimate_pit(m: PitModel) -> Res<Workload> {
    let solve = |m: &PitModel| {
        solve_ultimate_pit(
            &m.grid,
            &m.graph,
            &m.econ,
            &m.density,
            &m.grades,
            1.0,
            SelectionRule::Race,
        )
    };
    let pit = solve(&m)?;
    let val = evaluate_economics(&m.grid, &m.econ, &m.density, &m.grades, Some(1.0))?;
    let (mut tonnes, mut value) = (0.0, 0.0);
    for (i, _) in pit.mask.iter().enumerate().filter(|(_, b)| **b) {
        tonnes += val.tonnes[i];
        value += val.value[i];
    }
    let blocks = pit.mask.iter().filter(|b| **b).count();
    if blocks == 0
        || !m.graph.is_closed(&pit.mask)
        || !close(pit.total_tonnes, tonnes, 1e-12)
        || !close(pit.ore_tonnes + pit.waste_tonnes, pit.total_tonnes, 1e-12)
        || !close(pit.total_value, value, 1e-9)
    {
        return fail(format!("ultimate pit of {blocks} blocks does not balance"));
    }
    Ok(Workload {
        name: "ultimate_pit",
        dataset: format!("{} synthetic, {} arcs", dims(&m.grid), m.graph.n_arcs()),
        summary: format!("{blocks} blocks in the pit, value {:.4e}", pit.total_value),
        run: Box::new(move || solve(&m).unwrap().mask.iter().filter(|b| **b).count()),
    })
}

/// Warm-started nested shells over `n_factors` revenue factors from 0.30 in steps of 0.025.
pub fn nested_shells(m: PitModel, n_factors: usize) -> Res<Workload> {
    let rfs: Vec<f64> = (0..n_factors).map(|k| 0.30 + 0.025 * k as f64).collect();
    let solve = move |m: &PitModel| {
        solve_nested_shells(
            &m.grid,
            &m.graph,
            &m.econ,
            &m.density,
            &m.grades,
            Some(&rfs),
            true,
            SelectionRule::Race,
        )
    };
    let res = solve(&m)?;
    let largest = &res.shells[n_factors - 1];
    let top = evaluate_economics(
        &m.grid,
        &m.econ,
        &m.density,
        &m.grades,
        Some(0.30 + 0.025 * (n_factors - 1) as f64),
    )?;
    let (mut slice_tonnes, mut slice_metal, mut metal) = (0.0, 0.0, 0.0);
    for (i, &k) in res.shell_of_block.iter().enumerate() {
        if k >= 0 {
            slice_tonnes += top.tonnes[i];
            slice_metal += top.contained_metal[i];
        }
        if largest.mask[i] {
            metal += top.contained_metal[i];
        }
    }
    for (k, s) in res.shells.iter().enumerate() {
        let nested = k + 1 == n_factors
            || s.mask
                .iter()
                .zip(&res.shells[k + 1].mask)
                .all(|(a, b)| !a || *b);
        if !nested
            || !m.graph.is_closed(&s.mask)
            || !close(s.ore_tonnes + s.waste_tonnes, s.total_tonnes, 1e-12)
        {
            return fail(format!("shell {k} is not closed, nested, or balanced"));
        }
    }
    if !close(slice_tonnes, largest.total_tonnes, 1e-12) || !close(slice_metal, metal, 1e-12) {
        return fail("shell slices do not balance against the largest shell".into());
    }
    let blocks = largest.mask.iter().filter(|b| **b).count();
    Ok(Workload {
        name: "nested_shells",
        dataset: format!(
            "{} synthetic, {n_factors} factors, warm start",
            dims(&m.grid)
        ),
        summary: format!("largest shell {blocks} blocks"),
        run: Box::new(move || solve(&m).unwrap().shells.len()),
    })
}

/// A vein dipping 76 degrees under `levels` levels of 15 m and `sections` sections of 2 m,
/// with seeded gold grades along strike (the vein of `examples/06-*`, scaled).
pub struct Vein {
    pub framework: StopeFramework,
    pub rules: StopeRules,
    pub econ: EconomicModel,
    pub density: Vec<f64>,
    pub grades: BTreeMap<String, Vec<f64>>,
    pub pillars: PillarRules,
}

const DIP_DEG: f64 = 76.0;

pub fn vein(sections: u32, levels: u32) -> Res<Vein> {
    let height = 15.0 * f64::from(levels);
    let x0 = -(height / DIP_DEG.to_radians().tan()).ceil() - 20.0;
    let count = [(32.0 - x0) as u32, sections, (height / 5.0) as u32 + 2];
    let spec = GridSpec {
        origin: [x0, 0.0, -5.0],
        size: [1.0, 2.0, 5.0],
        count,
        rotation: [0.0; 3],
        index: None,
        crs: None,
        length_unit: Some("m".into()),
    };
    let g = spec.to_block_grid()?;
    let n = g.n_blocks();
    let u = uniforms(20261214, n);
    let au = (0..n)
        .map(|node| {
            let (ix, iy, iz) = g.ijk_of_node(node);
            let cx = x0 + f64::from(ix) + 0.5;
            let cy = 2.0 * f64::from(iy) + 1.0;
            let cz = -5.0 + 5.0 * f64::from(iz) + 2.5;
            let w = cx + cz / DIP_DEG.to_radians().tan();
            if (w - 12.0).abs() <= 2.5 {
                (4.0 + 3.0 * (cy / 7.0).sin().powi(2)) * (0.7 + 0.6 * u[node])
            } else {
                0.4
            }
        })
        .collect();
    let framework = StopeFramework::planar(
        spec, [0.0; 3], 0.0, DIP_DEG, 2.0, 15.0, 1.0, sections, levels, 30,
    )?;
    let rules = StopeRules::new(
        (6.0, 12.0),
        (3.0, 10.0),
        (0.5, 0.5, 0.3, 0.3),
        2.5,
        "au".into(),
        1,
        ObjectiveMode::NetAboveCutoff,
        None,
        None,
        None,
        None,
        None,
    )?;
    let waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        None,
    )?;
    let mill = Destination::new(
        "mill".into(),
        DestinationKind::Process,
        Some("au".into()),
        90.0,
        0.0,
        0.92,
        1.0,
        45.0,
        25.0,
        0.0,
        None,
    )?;
    Ok(Vein {
        framework,
        rules,
        econ: EconomicModel::new(vec![waste, mill])?,
        density: vec![2.85; n],
        grades: BTreeMap::from([("au".to_string(), au)]),
        pillars: PillarRules::new(PillarMode::Pillar, 4.0, 5.0, 0.0)?,
    })
}

fn exact_mip() -> MipSettings {
    MipSettings {
        rel_gap: 0.0,
        abs_gap: 1e-6,
        ..MipSettings::default()
    }
}

/// Section-DP candidates, the pillar conflict graph with its clique cover, and the
/// exact selection MIP.
pub fn stope_selection(v: Vein) -> Res<Workload> {
    let solve = |v: &Vein| -> Res<_> {
        let pool = generate_stope_candidates(
            &v.framework,
            &v.rules,
            &v.econ,
            &v.density,
            &v.grades,
            None,
            None,
        )?;
        let graph = build_pillar_conflicts(&v.framework, &v.rules, &pool, &v.pillars)?;
        let sel = select_stopes(&pool, &graph, &BTreeMap::new(), &exact_mip())?;
        Ok((pool, graph, sel))
    };
    let (pool, graph, sel) = solve(&v)?;
    if sel.report.status != MipStatus::Optimal || sel.selected_ids.is_empty() {
        return fail(format!("selection status {:?}", sel.report.status));
    }
    let chosen: std::collections::BTreeSet<u32> = sel.selected_ids.iter().copied().collect();
    if graph
        .edges
        .iter()
        .any(|(a, b)| chosen.contains(a) && chosen.contains(b))
    {
        return fail("two selected stopes conflict".into());
    }
    for c in pool.candidates.iter().filter(|c| chosen.contains(&c.id)) {
        if !close(c.designed_tonnes + c.skin_tonnes, c.diluted_tonnes, 1e-12)
            || !close(c.designed_metal + c.skin_metal, c.diluted_metal, 1e-12)
        {
            return fail(format!("stope {} does not balance", c.id));
        }
    }
    let summary = format!(
        "{} candidates ({} viable), {} conflicts, {} cliques, {} selected",
        pool.candidates.len(),
        graph.candidate_ids.len(),
        graph.edges.len(),
        graph.cliques.len(),
        sel.selected_ids.len()
    );
    Ok(Workload {
        name: "stope_generation_and_selection",
        dataset: format!(
            "{} levels x {} sections, w 30 cells",
            v.framework.v_count, v.framework.u_count
        ),
        summary,
        run: Box::new(move || solve(&v).unwrap().2.selected_ids.len()),
    })
}

/// Selects stopes on the vein in paste fill (no pillars, so every level can hold stopes)
/// and checks their reserves against exact block fractions.
pub fn selected_stopes(v: &Vein) -> Res<StopeSelectionResult> {
    let pool = generate_stope_candidates(
        &v.framework,
        &v.rules,
        &v.econ,
        &v.density,
        &v.grades,
        None,
        None,
    )?;
    let fill = PillarRules::new(PillarMode::Fill, 0.0, 0.0, 0.0)?;
    let graph = build_pillar_conflicts(&v.framework, &v.rules, &pool, &fill)?;
    let blocks = BlockAttributes {
        density: &v.density,
        grade: &v.grades["au"],
        domain: None,
    };
    let sel = select_and_evaluate(
        &v.framework,
        &v.rules,
        &pool,
        &graph,
        &v.econ,
        &blocks,
        &BTreeMap::new(),
        &exact_mip(),
        None,
        0.0,
    )?;
    let cell = v.framework.grid.to_block_grid()?.cell_volume();
    let (mut tonnes, mut metal) = (0.0, 0.0);
    for c in &sel.selected {
        let f = exact_block_fractions(&v.framework, &v.rules, c)?;
        for (&node, &phi) in f.nodes.iter().zip(&f.diluted) {
            tonnes += phi * cell * v.density[node];
            metal += phi * cell * v.density[node] * v.grades["au"][node];
        }
    }
    let lv_tonnes: f64 = sel.by_level.iter().map(|l| l.diluted_tonnes).sum();
    let lv_metal: f64 = sel.by_level.iter().map(|l| l.diluted_metal).sum();
    if sel.selected.is_empty() || !close(lv_tonnes, tonnes, 1e-11) || !close(lv_metal, metal, 1e-11)
    {
        return fail(format!(
            "selected stopes hold {lv_tonnes} t and {lv_metal} metal; fractions give {tonnes} t and {metal}"
        ));
    }
    Ok(sel)
}

/// Graded Dubins decline, level accesses, and ore drives for a stope selection.
pub fn decline_layout(sel: StopeSelectionResult) -> Res<Workload> {
    let top = 15.0 * f64::from(sel.framework.v_count);
    let rules = DevelopmentRules {
        portal_pose: [
            -250.0,
            0.5 * 2.0 * f64::from(sel.framework.u_count),
            top + 20.0,
            90.0,
        ],
        min_radius_m: 25.0,
        max_gradient: 1.0 / 7.0,
        stope_standoff_m: 20.0,
        footwall_drive_offset_m: 8.0,
        decline_profile_m: (5.5, 5.5),
        access_profile_m: (5.0, 5.0),
        drive_profile_m: (4.5, 4.5),
        decline_cost_per_m: 6500.0,
        access_cost_per_m: 5500.0,
        drive_cost_per_m: 4800.0,
        sample_step_m: 3.0,
    };
    let layout = design_underground_development(&sel, &rules)?;
    let mut levels: Vec<i32> = sel.selected.iter().map(|c| c.level).collect();
    levels.sort_unstable();
    levels.dedup();
    let length: f64 = layout.segments.iter().map(|s| s.length()).sum();
    let by_level: f64 = layout
        .levels
        .iter()
        .map(|l| l.decline_m + l.access_m + l.ore_drive_m)
        .sum();
    if layout.min_stope_clearance < rules.stope_standoff_m - 1e-9
        || layout.levels.len() != levels.len()
        || !close(length, by_level, 1e-9)
    {
        return fail(format!(
            "layout clearance {} m over {} of {} levels",
            layout.min_stope_clearance,
            layout.levels.len(),
            levels.len()
        ));
    }
    let summary = format!(
        "{} levels opened, {} headings, {length:.0} m",
        levels.len(),
        layout.segments.len()
    );
    Ok(Workload {
        name: "decline_layout",
        dataset: format!(
            "{} levels, {} selected stopes as keep-out solids",
            sel.framework.v_count,
            sel.selected.len()
        ),
        summary,
        run: Box::new(move || {
            design_underground_development(&sel, &rules)
                .unwrap()
                .segments
                .len()
        }),
    })
}

/// A cone shell `benches` blocks deep that widens 18 m per bench, as in `examples/07-*`.
fn cone(benches: u32) -> Res<(BlockGrid, Vec<bool>)> {
    let nxy = ((50.0 + 18.0 * f64::from(benches)) / 5.0).ceil() as u32 + 4;
    let g = grid([0.0; 3], [10.0; 3], [nxy, nxy, benches])?;
    let c = 5.0 * f64::from(nxy);
    let shell = (0..g.n_blocks())
        .map(|node| {
            let (ix, iy, iz) = g.ijk_of_node(node);
            let r = ((f64::from(ix) * 10.0 + 5.0 - c).powi(2)
                + (f64::from(iy) * 10.0 + 5.0 - c).powi(2))
            .sqrt();
            r < 50.0 + 18.0 * f64::from(iz)
        })
        .collect();
    Ok((g, shell))
}

fn errors(pit: &PitDesign) -> usize {
    pit.validation
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .count()
}

/// Parametric benches, berms, and a 10 % spiral ramp with two flat switchbacks.
pub fn pit_design(benches: u32) -> Res<Workload> {
    let (g, shell) = cone(benches)?;
    let n = g.n_blocks();
    let c = 5.0 * f64::from(g.count[0]);
    let slopes = SlopeSectorTable::new(
        vec![SlopeSectorRow {
            domain: 1,
            azimuth_deg: 0.0,
            face_angle_deg: 70.0,
            bench_height_m: 10.0,
            berm_width_m: 6.0,
            min_berm_width_m: 4.0,
            inter_ramp_deg: None,
            ramp_allowance_deg: None,
        }],
        AzimuthInterp::Cosine,
    )?;
    let params = PitDesignParams {
        min_floor_width_m: 30.0,
        smoothing_radius_m: 20.0,
        arc_step_deg: 5.0,
        ramps: vec![RampRule {
            exit_point: [c, 2.0 * c - 10.0, 10.0 * f64::from(benches)],
            exit_azimuth_deg: 0.0,
            width_m: 20.0,
            max_gradient: 0.10,
            clockwise: false,
            single_lane_width_m: None,
            single_lane_benches: 0,
            min_turn_radius_m: 15.0,
            switchback_radius_m: 20.0,
            switchback_graded: false,
            switchback_azimuths_deg: vec![270.0, 90.0],
        }],
        topography: None,
    };
    let domain = vec![1; n];
    let pit = design_pit(&g, &domain, &shell, &slopes, &params, &[], &[], None)?;
    let switchbacks = pit
        .recipe
        .steps
        .iter()
        .filter(|s| s.starts_with("Switchback("))
        .count();
    if errors(&pit) > 0 || pit.n_benches != benches || switchbacks != 2 {
        return fail(format!(
            "{} benches, {switchbacks} switchbacks, findings {:?}",
            pit.n_benches, pit.validation.findings
        ));
    }
    let summary = format!(
        "{} benches, {} ramp stations, {switchbacks} switchbacks",
        pit.n_benches,
        pit.ramp.len()
    );
    Ok(Workload {
        name: "pit_design",
        dataset: format!("{benches}-bench cone shell, {}", dims(&g)),
        summary,
        run: Box::new(move || {
            design_pit(&g, &domain, &shell, &slopes, &params, &[], &[], None)
                .unwrap()
                .ramp
                .len()
        }),
    })
}

/// Circular and non-circular limit-equilibrium search on the walls of a pit designed
/// around a cylinder shell of radius 100 m, one section per wall sector, then a Monte
/// Carlo probability of failure on each critical surface. `search_counts` multiply to
/// the trial surfaces per window; `mc_trials` bounds the adaptive Monte Carlo trials.
pub fn slope_check(
    benches: u32,
    search_counts: [usize; 3],
    mc_trials: [usize; 2],
) -> Res<Workload> {
    let nxy = 2 * (10 + 2 * benches);
    let g = grid([0.0; 3], [10.0; 3], [nxy, nxy, benches])?;
    let n = g.n_blocks();
    let c = 5.0 * f64::from(nxy);
    let shell: Vec<bool> = (0..n)
        .map(|node| {
            let (ix, iy, _) = g.ijk_of_node(node);
            (f64::from(ix) * 10.0 + 5.0 - c).hypot(f64::from(iy) * 10.0 + 5.0 - c) < 100.0
        })
        .collect();
    let slopes = eight_sector_slopes()?;
    let params = PitDesignParams {
        min_floor_width_m: 30.0,
        smoothing_radius_m: 20.0,
        arc_step_deg: 5.0,
        ramps: Vec::new(),
        topography: None,
    };
    let pit = design_pit(&g, &vec![1; n], &shell, &slopes, &params, &[], &[], None)?;
    if errors(&pit) > 0 {
        return fail(format!("design findings {:?}", pit.validation.findings));
    }
    // Weathered rock (domain 1) over fresh rock (domain 2) at mid depth.
    let half = benches / 2;
    let geotech: Vec<i32> = (0..n)
        .map(|node| if g.ijk_of_node(node).2 < half { 2 } else { 1 })
        .collect();
    let mc = |d, w, c, phi, ru| {
        DomainStrength::new(
            d,
            w,
            StrengthModel::MohrCoulomb {
                cohesion_kpa: c,
                friction_deg: phi,
            },
            ru,
            None,
        )
    };
    let strengths = vec![
        mc(1, 24.0, 90.0, 34.0, 0.15)?,
        mc(2, 27.0, 150.0, 38.0, 0.1)?,
    ];
    let uncertainty = vec![
        StrengthUncertainty::new(1, false, 90.0, 25.0, false, 34.0, 3.0, -0.3)?,
        StrengthUncertainty::new(2, false, 150.0, 30.0, false, 38.0, 2.0, 0.0)?,
    ];
    let acceptance = vec![SlopeAcceptance::new(
        true,
        1.3,
        0.05,
        "benchmark limits".into(),
    )?];
    let p = SlopeCheckParams {
        section_spacing_m: 1e6,
        search_counts,
        mc_n0: mc_trials[0],
        mc_n_max: mc_trials[1],
        seed: 1,
        ..SlopeCheckParams::default()
    };
    let strings = pit.strings;
    let check = move || {
        check_pit_slopes(
            &strings,
            Some((&g, &geotech)),
            &slopes,
            &strengths,
            &p,
            &uncertainty,
            &acceptance,
            None,
        )
    };
    let res = check()?;
    let mut sectors: Vec<i32> = res.sections.iter().map(|s| s.sector).collect();
    sectors.sort_unstable();
    sectors.dedup();
    let worst = res
        .sections
        .iter()
        .map(|s| s.fos_morgenstern_price)
        .fold(f64::INFINITY, f64::min);
    let samples: u64 = res.sections.iter().map(|s| s.mc_samples).sum();
    if sectors.len() != 8
        || !(worst.is_finite() && worst > 0.0)
        || res
            .sections
            .iter()
            .any(|s| !s.pof.is_some_and(|q| (0.0..=1.0).contains(&q)))
    {
        return fail(format!(
            "{} windows over {} sectors, worst FoS {worst}",
            res.sections.len(),
            sectors.len()
        ));
    }
    let trials: usize = search_counts.iter().product();
    Ok(Workload {
        name: "slope_check",
        dataset: format!(
            "{benches}-bench pit, 8 wall sectors, {} windows, {trials} trial surfaces per window, Monte Carlo {} to {} trials",
            res.sections.len(),
            mc_trials[0],
            mc_trials[1]
        ),
        summary: format!("worst Morgenstern-Price FoS {worst:.3}, {samples} Monte Carlo trials"),
        run: Box::new(move || check().unwrap().sections.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_workloads_pass_their_checks_and_rerun() {
        let all = [
            precedence(20, 20, 6).unwrap(),
            ultimate_pit(pit_model(24, 24, 8).unwrap()).unwrap(),
            nested_shells(pit_model(24, 24, 8).unwrap(), 13).unwrap(),
            stope_selection(vein(20, 4).unwrap()).unwrap(),
            decline_layout(selected_stopes(&vein(20, 4).unwrap()).unwrap()).unwrap(),
            pit_design(12).unwrap(),
            slope_check(3, [6, 6, 3], [100, 100]).unwrap(),
        ];
        for w in &all {
            assert!((w.run)() > 0, "{}: {}", w.name, w.summary);
        }
    }

    #[test]
    fn reduced_precedence_keeps_every_closure() {
        let g = grid([0.0; 3], [10.0; 3], [14, 14, 5]).unwrap();
        let n = g.n_blocks();
        let slopes = eight_sector_slopes().unwrap();
        let reduced = build_slope_precedence(&g, &vec![1; n], None, &slopes, &build(8)).unwrap();
        let full = PrecedenceBuild {
            reduce: false,
            ..build(8)
        };
        let full = build_slope_precedence(&g, &vec![1; n], None, &slopes, &full).unwrap();
        assert!(reduced.n_arcs() < full.n_arcs());
        for node in (0..n).step_by(7) {
            let mut mask = vec![false; n];
            mask[node] = true;
            assert_eq!(
                reduced.closure_of(&mask),
                full.closure_of(&mask),
                "block {node}"
            );
        }
    }
}
