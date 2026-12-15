//! One ultimate pit on a synthetic model of tens of millions of 2 m cells
//! (`mise run bench:large [nx ny nz]`): a thin dipping lens, 7 slope domains at 57 and 35
//! degrees, and air above an uneven surface. It prints the time of each step, the CPU load
//! before the run and the peak memory. It checks that the pit is closed and adds up.

use std::collections::BTreeMap;
use std::time::Instant;

use mineplanning_bench::{copper_econ, powershell};
use mineplanning_core::{
    AzimuthInterp, BlockGrid, SlopeSectorRow, SlopeSectorTable, evaluate_economics,
};
use mineplanning_pit::{PrecedenceBuild, build_slope_precedence, solve_ultimate_pit};
use mineplanning_solver::SelectionRule;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn row(domain: i32, face: f64, beta: f64) -> SlopeSectorRow {
    let cot = |deg: f64| 1.0 / deg.to_radians().tan();
    SlopeSectorRow {
        domain,
        azimuth_deg: 0.0,
        face_angle_deg: face,
        bench_height_m: 10.0,
        berm_width_m: 10.0 * (cot(beta) - cot(face)),
        min_berm_width_m: 3.0,
        inter_ramp_deg: None,
        ramp_allowance_deg: None,
    }
}

fn peak_gb() -> Option<f64> {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        let kb = text.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
        return Some(
            kb.trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<f64>()
                .ok()?
                / 1e6,
        );
    }
    let id = std::process::id();
    let bytes = powershell(&format!("(Get-Process -Id {id}).PeakWorkingSet64"))?;
    Some(bytes.parse::<f64>().ok()? / 1e9)
}

fn main() -> Res<()> {
    let args: Vec<u32> = std::env::args()
        .skip(1)
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    let [nx, ny, nz] = match args[..] {
        [] => [800, 500, 130],
        [nx, ny, nz] => [nx, ny, nz],
        _ => return Err("pass nx ny nz, or nothing for 800 500 130".into()),
    };
    let load = powershell(
        "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
    );
    println!(
        "CPU load before the run: {} %",
        load.unwrap_or("not read".into())
    );
    let grid = BlockGrid::regular(
        [0.0; 3],
        [2.0; 3],
        [nx, ny, nz],
        [0.0; 3],
        None,
        Some("m".into()),
    )?;
    let n = grid.n_blocks();
    let (mut density, mut cu, mut domain) = (vec![0.0; n], vec![0.0; n], vec![0; n]);
    for node in 0..n {
        let (ix, iy, iz) = grid.ijk_of_node(node);
        let (x, y) = (f64::from(ix) / f64::from(nx), f64::from(iy) / f64::from(ny));
        let surface = f64::from(nz) - 4.0 - 3.0 * (9.0 * x).sin() * (7.0 * y).cos();
        let depth = surface - f64::from(iz);
        if depth > 0.0 {
            density[node] = 2.7;
        }
        // Weathered rock on top, fresh rock below, each cut into bands.
        domain[node] = if depth < 15.0 {
            5 + (3.0 * x) as i32
        } else {
            1 + (4.0 * (0.5 * x + 0.5 * y)) as i32
        };
        let lens = 5.0 + 1.1 * f64::from(nz) * (x - 0.1);
        if (0.1..0.9).contains(&x) && (y - 0.5).abs() < 0.2 && (depth - lens).abs() < 1.0 {
            cu[node] = 2.0 + (23.0 * x).sin() * (19.0 * y).cos();
        }
    }
    let slopes = SlopeSectorTable::new(
        (1..=7)
            .map(|d| {
                if d < 5 {
                    row(d, 75.0, 57.0)
                } else {
                    row(d, 60.0, 35.0)
                }
            })
            .collect(),
        AzimuthInterp::Cosine,
    )?;
    let econ = copper_econ()?;
    let grades = BTreeMap::from([("cu".to_string(), cu)]);

    let clock = Instant::now();
    let val = evaluate_economics(&grid, &econ, &density, &grades, Some(1.0))?;
    let seeds: Vec<bool> = val.value.iter().map(|&v| v > 0.0).collect();
    println!(
        "{nx} x {ny} x {nz} = {n} cells, {} of them positive, valued in {:.1} s",
        seeds.iter().filter(|&&s| s).count(),
        clock.elapsed().as_secs_f64()
    );
    let clock = Instant::now();
    let build = PrecedenceBuild {
        max_bench_span: 8,
        use_ramp_allowance: false,
        reduce: true,
        memory_budget_bytes: None,
    };
    let graph = build_slope_precedence(
        &grid,
        &domain,
        Some(&density),
        &slopes,
        Some(&seeds),
        &build,
    )?;
    let reached = (0..n as u32)
        .filter(|&i| density[i as usize] > 0.0 && graph.covers(i))
        .count();
    println!(
        "precedence in {:.1} s: {reached} rock cells in the closure of the positive ones, {} arcs",
        clock.elapsed().as_secs_f64(),
        graph.n_arcs()
    );
    let clock = Instant::now();
    let pit = solve_ultimate_pit(
        &grid,
        &graph,
        &econ,
        &density,
        &grades,
        1.0,
        SelectionRule::Race,
    )?;
    let mined = pit.mask.iter().filter(|&&m| m).count();
    println!(
        "ultimate pit in {:.1} s: {mined} cells, {:.1} Mt, strip ratio {:.1}",
        clock.elapsed().as_secs_f64(),
        pit.total_tonnes / 1e6,
        pit.strip_ratio
    );
    let tonnes: f64 = (0..n).filter(|&i| pit.mask[i]).map(|i| val.tonnes[i]).sum();
    let balanced = (tonnes - pit.total_tonnes).abs() <= 1e-9 * tonnes;
    if mined == 0 || !graph.is_closed(&pit.mask) || !balanced {
        return Err("the pit is empty, not closed, or does not balance".into());
    }
    match peak_gb() {
        Some(gb) => println!("peak memory {gb:.1} GB"),
        None => println!("peak memory not read"),
    }
    Ok(())
}
