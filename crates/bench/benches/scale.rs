//! Scale benchmarks for the performance table in `README.md` (`mise run bench`).
//!
//! Every workload is built and checked once, then timed by criterion in flat sampling
//! mode. Rounds interleave the workloads (round 1 runs all of them, then round 2, and so
//! on), and the closing table gives the median of the per-round medians with the range.
//! `MP_BENCH_ROUNDS` sets the round count (default 3). Extra arguments go to criterion.

use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{Criterion, SamplingMode};
use mineplanning_bench::{
    Workload, cvar_case, cvar_selection, decline_layout, nested_shells, pit_design, pit_model,
    precedence, selected_stopes, slope_check, stope_selection, ultimate_pit, vein,
};

const SAMPLES: usize = 10;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        0.5 * (v[m - 1] + v[m])
    }
}

fn secs(s: f64) -> String {
    if s < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{s:.2} s")
    }
}

fn main() {
    let rounds: usize = std::env::var("MP_BENCH_ROUNDS")
        .ok()
        .map(|v| {
            v.parse()
                .expect("MP_BENCH_ROUNDS must be a positive integer")
        })
        .unwrap_or(3);
    assert!(rounds > 0, "MP_BENCH_ROUNDS must be a positive integer");

    println!(
        "machine: {} {}, {} hardware threads, CPU {}, RAYON_NUM_THREADS {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into()),
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
    );

    let builders: Vec<(&str, Box<dyn Fn() -> Result<Workload, _>>)> = vec![
        (
            "slope_cone_precedence",
            Box::new(|| precedence(400, 400, 60)),
        ),
        (
            "ultimate_pit",
            Box::new(|| ultimate_pit(pit_model(200, 200, 25)?)),
        ),
        (
            "nested_shells",
            Box::new(|| nested_shells(pit_model(200, 200, 25)?, 48)),
        ),
        (
            "stope_generation_and_selection",
            Box::new(|| stope_selection(vein(50, 20)?)),
        ),
        (
            "decline_layout",
            Box::new(|| decline_layout(selected_stopes(&vein(50, 15)?)?)),
        ),
        ("pit_design", Box::new(|| pit_design(30))),
        (
            "slope_check",
            Box::new(|| slope_check(6, [20, 20, 10], [1000, 4000])),
        ),
    ];
    let mut workloads = Vec::new();
    for (name, make) in builders {
        let t = Instant::now();
        let w = make().unwrap_or_else(|e| panic!("{name}: {e}"));
        println!(
            "built and checked {name} in {}: {}; {}",
            secs(t.elapsed().as_secs_f64()),
            w.dataset,
            w.summary
        );
        workloads.push(w);
    }
    // Coupled and Benders CVaR selection on growing candidates x scenarios, side by side.
    let cvar_sizes = [
        (
            30,
            6,
            50,
            ["cvar_coupled_6x30_s50", "cvar_benders_6x30_s50"],
        ),
        (
            50,
            8,
            100,
            ["cvar_coupled_8x50_s100", "cvar_benders_8x50_s100"],
        ),
        (
            50,
            20,
            200,
            ["cvar_coupled_20x50_s200", "cvar_benders_20x50_s200"],
        ),
    ];
    for (sections, levels, s, names) in cvar_sizes {
        let t = Instant::now();
        let pair = vein(sections, levels)
            .and_then(|v| cvar_case(&v, s))
            .and_then(|case| cvar_selection(&case, names))
            .unwrap_or_else(|e| panic!("{}: {e}", names[0]));
        for w in pair {
            println!(
                "built and checked {} in {}: {}; {}",
                w.name,
                secs(t.elapsed().as_secs_f64()),
                w.dataset,
                w.summary
            );
            workloads.push(w);
        }
    }

    let mut c = Criterion::default()
        .sample_size(SAMPLES)
        .warm_up_time(Duration::from_millis(1))
        .measurement_time(Duration::from_secs(1))
        .configure_from_args();
    let mut medians = vec![Vec::new(); workloads.len()];
    for round in 0..rounds {
        println!("round {} of {rounds}", round + 1);
        let mut group = c.benchmark_group("scale");
        group.sampling_mode(SamplingMode::Flat);
        for (k, w) in workloads.iter().enumerate() {
            // Seconds per iteration of every criterion sample, warm-up included; in flat
            // mode the last SAMPLES entries are the measured samples.
            let per_iter = RefCell::new(Vec::new());
            group.bench_function(w.name, |b| {
                b.iter_custom(|iters| {
                    let t = Instant::now();
                    for _ in 0..iters {
                        black_box((w.run)());
                    }
                    let e = t.elapsed();
                    per_iter.borrow_mut().push(e.as_secs_f64() / iters as f64);
                    e
                })
            });
            let v = per_iter.into_inner();
            if v.len() >= SAMPLES {
                medians[k].push(median(&mut v[v.len() - SAMPLES..].to_vec()));
            }
        }
        group.finish();
    }

    println!("\n| Workload | Dataset | Median of round medians | Range | Rounds |");
    println!("| --- | --- | --- | --- | --- |");
    for (w, m) in workloads.iter().zip(&mut medians) {
        if m.is_empty() {
            continue;
        }
        let (lo, hi) = (
            m.iter().copied().fold(f64::INFINITY, f64::min),
            m.iter().copied().fold(0.0, f64::max),
        );
        println!(
            "| {} | {} | {} | {} to {} | {} |",
            w.name,
            w.dataset,
            secs(median(m)),
            secs(lo),
            secs(hi),
            m.len()
        );
    }
}
