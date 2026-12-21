//! Property-based regression tests for historical bugfixes in `mineplanning-core`.

use std::collections::BTreeMap;

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_core::{
    BlockGrid, Destination, DestinationKind, EconomicModel, ScenarioAttributes, evaluate_economics,
    evaluate_expected_economics, evaluate_realisation_economics,
};

struct PropRng {
    inner: SplitMix64,
}

impl PropRng {
    fn new(seed: u64) -> Self {
        Self {
            inner: SplitMix64::new(seed),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    fn gen_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn gen_range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.gen_unit()
    }

    fn gen_range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }

    fn gen_range_u32(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = u64::from(hi_inclusive - lo) + 1;
        lo + (self.next_u64() % span) as u32
    }

    fn gen_bool(&mut self, prob: f64) -> bool {
        self.gen_unit() < prob
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(0, i);
            slice.swap(i, j);
        }
    }
}

fn run_property(name: &str, seed: u64, trials: usize, mut check: impl FnMut(&mut PropRng, usize)) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = PropRng::new(trial_seed);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check(&mut rng, trial);
        }));
        if let Err(payload) = outcome {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_string()
            };
            panic!(
                "property `{name}` failed on trial {trial}/{trials} (seed=0x{seed:016x}, trial_seed=0x{trial_seed:016x}): {msg}"
            );
        }
    }
}

fn random_grid(rng: &mut PropRng, masked: bool) -> BlockGrid {
    let nx = rng.gen_range_u32(2, 5);
    let ny = rng.gen_range_u32(2, 5);
    let nz = rng.gen_range_u32(2, 4);
    let origin = [
        rng.gen_range_f64(-500.0, 500.0),
        rng.gen_range_f64(-500.0, 500.0),
        rng.gen_range_f64(-200.0, 200.0),
    ];
    let size = [
        rng.gen_range_f64(2.0, 10.0),
        rng.gen_range_f64(2.0, 10.0),
        rng.gen_range_f64(2.0, 10.0),
    ];
    let azimuth = rng.gen_range_f64(0.0, 360.0);
    if !masked {
        BlockGrid::regular(
            origin,
            size,
            [nx, ny, nz],
            [azimuth, 0.0, 0.0],
            None,
            Some("m".into()),
        )
        .expect("valid regular grid")
    } else {
        let total = u64::from(nx) * u64::from(ny) * u64::from(nz);
        let keep_prob = rng.gen_range_f64(0.45, 0.85);
        let mut indices: Vec<u64> = (0..total).filter(|_| rng.gen_bool(keep_prob)).collect();
        if indices.len() < 2 {
            indices = vec![0, total - 1];
        }
        BlockGrid::masked(
            origin,
            size,
            [nx, ny, nz],
            [azimuth, 0.0, 0.0],
            indices,
            None,
            Some("m".into()),
        )
        .expect("valid masked grid")
    }
}

struct ModelSpec {
    econ: EconomicModel,
    grade_attrs: Vec<String>,
    rev_attrs: Vec<String>,
    cost_attrs: Vec<String>,
    revenue_factor: Option<f64>,
}

fn random_economic_model(rng: &mut PropRng, grid: &BlockGrid, multi_grade: bool) -> ModelSpec {
    let n_proc = rng.gen_range_usize(1, 3);
    let mut grade_attrs = Vec::new();
    let mut rev_attrs = Vec::new();
    let mut cost_attrs = Vec::new();

    let mut dests = Vec::with_capacity(1 + n_proc);

    let waste_mining = rng.gen_range_f64(1.0, 6.0);
    let waste_depth = if rng.gen_bool(0.5) {
        rng.gen_range_f64(0.0, 0.08)
    } else {
        0.0
    };
    let waste_ref_z = if rng.gen_bool(0.5) {
        Some(grid.top_centroid_z() + rng.gen_range_f64(-15.0, 15.0))
    } else {
        None
    };
    let mut waste = Destination::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        0.0,
        1.0,
        waste_mining,
        0.0,
        waste_depth,
        waste_ref_z,
    )
    .expect("valid waste destination");
    if rng.gen_bool(0.45) {
        let name = "waste_cost_adj".to_string();
        cost_attrs.push(name.clone());
        waste = waste
            .with_value_attrs(None, Some(name))
            .expect("valid waste cost attr");
    }
    dests.push(waste);

    let shared_grade = "cu".to_string();
    for p in 0..n_proc {
        let grade_name = if multi_grade && p > 0 && rng.gen_bool(0.6) {
            format!("metal_{p}")
        } else {
            shared_grade.clone()
        };
        if !grade_attrs.contains(&grade_name) {
            grade_attrs.push(grade_name.clone());
        }
        let price = rng.gen_range_f64(30.0, 140.0);
        let selling = rng.gen_range_f64(0.0, price * 0.25);
        let recovery = rng.gen_range_f64(0.35, 0.98);
        let grade_scale = rng.gen_range_f64(0.01, 0.08);
        let mining = if rng.gen_bool(0.4) {
            waste_mining
        } else {
            rng.gen_range_f64(1.0, 7.0)
        };
        let processing = rng.gen_range_f64(1.0, 12.0);
        let depth = if rng.gen_bool(0.5) {
            rng.gen_range_f64(0.0, 0.08)
        } else {
            0.0
        };
        let ref_z = if rng.gen_bool(0.5) {
            Some(grid.top_centroid_z() + rng.gen_range_f64(-15.0, 15.0))
        } else {
            None
        };
        let mut proc_dest = Destination::new(
            format!("proc_{p}"),
            DestinationKind::Process,
            Some(grade_name),
            price,
            selling,
            recovery,
            grade_scale,
            mining,
            processing,
            depth,
            ref_z,
        )
        .expect("valid process destination");

        let rev_attr = if rng.gen_bool(0.45) {
            let name = format!("rev_bonus_{p}");
            rev_attrs.push(name.clone());
            Some(name)
        } else {
            None
        };
        let cost_attr = if rng.gen_bool(0.45) {
            let name = format!("proc_cost_adj_{p}");
            cost_attrs.push(name.clone());
            Some(name)
        } else {
            None
        };
        if rev_attr.is_some() || cost_attr.is_some() {
            proc_dest = proc_dest
                .with_value_attrs(rev_attr, cost_attr)
                .expect("valid process value attrs");
        }
        dests.push(proc_dest);
    }

    // Shuffle caller destination order so waste is not always at index 0.
    rng.shuffle(&mut dests);

    let mut econ = EconomicModel::new(dests).expect("valid economic model");
    if rng.gen_bool(0.5) {
        let model_rf = rng.gen_range_f64(0.6, 1.6);
        econ = econ
            .with_revenue_factor(model_rf)
            .expect("valid model revenue factor");
    }
    let revenue_factor = if rng.gen_bool(0.65) {
        Some(rng.gen_range_f64(0.55, 1.75))
    } else {
        None
    };

    ModelSpec {
        econ,
        grade_attrs,
        rev_attrs,
        cost_attrs,
        revenue_factor,
    }
}

fn random_probabilities(rng: &mut PropRng, s: usize) -> Vec<f64> {
    let mut raw: Vec<f64> = (0..s).map(|_| rng.gen_range_f64(0.2, 5.0)).collect();
    // Occasionally create exact equal-weight pairs to exercise destination tie-breaking.
    if s >= 2 && rng.gen_bool(0.4) {
        let half = s / 2;
        for k in 0..half {
            raw[s - 1 - k] = raw[k];
        }
    }
    let total: f64 = raw.iter().sum();
    let mut probs: Vec<f64> = raw.iter().map(|&w| w / total).collect();
    let sum_rest: f64 = probs[..s - 1].iter().sum();
    probs[s - 1] = 1.0 - sum_rest;
    probs
}

/// Destination tie-break order: waste first, then ascending (mining + processing) unit cost,
/// then ascending caller index.
fn destination_tie_order(econ: &EconomicModel) -> Vec<usize> {
    let mut order: Vec<usize> = (0..econ.destinations().len()).collect();
    order.sort_by(|&a, &b| {
        let da = &econ.destinations()[a];
        let db = &econ.destinations()[b];
        let rank = |k: DestinationKind| match k {
            DestinationKind::Waste => 0,
            DestinationKind::Process => 1,
        };
        let ca = da.mining_cost_per_t + da.processing_cost_per_t;
        let cb = db.mining_cost_per_t + db.processing_cost_per_t;
        rank(da.kind)
            .cmp(&rank(db.kind))
            .then(ca.total_cmp(&cb))
            .then(a.cmp(&b))
    });
    order
}

/// Independent reference: extract each realisation k into length-N arrays, run
/// `evaluate_economics`, and compute the exact probability-weighted expectation and
/// modal destination index.
fn assert_expected_matches_per_realisation(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    probs: &[f64],
    revenue_factor: Option<f64>,
) {
    let n = grid.n_blocks();
    let s = attrs.n_scenarios;
    let n_dest = econ.destinations().len();

    let ev = evaluate_expected_economics(grid, econ, attrs, revenue_factor)
        .expect("evaluate_expected_economics should succeed");

    let mut ref_value = vec![0.0; n];
    let mut ref_tonnes = vec![0.0; n];
    let mut ref_ore_tonnes = vec![0.0; n];
    let mut ref_contained = vec![0.0; n];
    let mut ref_recovered = vec![0.0; n];
    let mut dest_mass = vec![vec![0.0; n_dest]; n];

    for (k, &p) in probs.iter().enumerate() {
        let dens_k: Vec<f64> = if attrs.density.len() == n {
            attrs.density.to_vec()
        } else {
            (0..n).map(|i| attrs.density[i * s + k]).collect()
        };
        let mut grades_k = BTreeMap::new();
        for (name, values) in attrs.grades {
            let col_k: Vec<f64> = if values.len() == n {
                values.clone()
            } else {
                (0..n).map(|i| values[i * s + k]).collect()
            };
            grades_k.insert(name.clone(), col_k);
        }

        let single = evaluate_economics(grid, econ, &dens_k, &grades_k, revenue_factor)
            .expect("evaluate_economics should succeed");
        let direct_k = evaluate_realisation_economics(grid, econ, attrs, k, revenue_factor)
            .expect("evaluate_realisation_economics should succeed");
        assert_eq!(
            direct_k, single,
            "evaluate_realisation_economics mismatch at realisation {k}"
        );

        for i in 0..n {
            ref_value[i] += p * single.value[i];
            ref_tonnes[i] += p * single.tonnes[i];
            ref_ore_tonnes[i] += p * single.ore_tonnes[i];
            ref_contained[i] += p * single.contained_metal[i];
            ref_recovered[i] += p * single.recovered_metal[i];
            if single.destination_idx[i] >= 0 {
                dest_mass[i][single.destination_idx[i] as usize] += p;
            }
        }
    }

    let order = destination_tie_order(econ);
    for i in 0..n {
        assert!(
            (ev.value[i] - ref_value[i]).abs() <= 1e-9,
            "block {i} value mismatch: got {}, expected {} (diff={})",
            ev.value[i],
            ref_value[i],
            (ev.value[i] - ref_value[i]).abs()
        );
        assert!(
            (ev.tonnes[i] - ref_tonnes[i]).abs() <= 1e-9,
            "block {i} tonnes mismatch: got {}, expected {}",
            ev.tonnes[i],
            ref_tonnes[i]
        );
        assert!(
            (ev.ore_tonnes[i] - ref_ore_tonnes[i]).abs() <= 1e-9,
            "block {i} ore_tonnes mismatch: got {}, expected {}",
            ev.ore_tonnes[i],
            ref_ore_tonnes[i]
        );
        assert!(
            (ev.contained_metal[i] - ref_contained[i]).abs() <= 1e-9,
            "block {i} contained_metal mismatch: got {}, expected {}",
            ev.contained_metal[i],
            ref_contained[i]
        );
        assert!(
            (ev.recovered_metal[i] - ref_recovered[i]).abs() <= 1e-9,
            "block {i} recovered_metal mismatch: got {}, expected {}",
            ev.recovered_metal[i],
            ref_recovered[i]
        );

        let mut expected_dest = -1i32;
        let mut best_mass = 0.0;
        for &d_idx in &order {
            if dest_mass[i][d_idx] > best_mass {
                best_mass = dest_mass[i][d_idx];
                expected_dest = d_idx as i32;
            }
        }
        assert_eq!(
            ev.destination_idx[i], expected_dest,
            "block {i} destination_idx mismatch: got {}, expected {} (mass={:?}, order={:?})",
            ev.destination_idx[i], expected_dest, dest_mass[i], order
        );
    }
}

// Commit `7aa1fbe` - `fix(core): read per-block columns at their own block in expected values`.
// Before the fix, a 1D per-block density or grade column (length N) passed alongside (N, S)
// realisations was indexed at block 0 for every block instead of at block i.
#[test]
fn commit_7aa1fbe_expected_economics_1d_density_2d_grades() {
    run_property(
        "commit_7aa1fbe_expected_economics_1d_density_2d_grades",
        0x7AA1_FBE0_0000_0001,
        128,
        |rng, trial| {
            let masked = trial % 2 == 1;
            let grid = random_grid(rng, masked);
            let n = grid.n_blocks();
            let s = rng.gen_range_usize(2, 8);
            let spec = random_economic_model(rng, &grid, false);
            let probs = random_probabilities(rng, s);

            // 1D per-block varying density (length N), including occasional air blocks.
            let mut density = Vec::with_capacity(n);
            for i in 0..n {
                let rho = if i > 0 && rng.gen_bool(0.08) {
                    if rng.gen_bool(0.5) { 0.0 } else { f64::NAN }
                } else {
                    rng.gen_range_f64(1.6, 4.2)
                };
                density.push(rho);
            }
            // Ensure block 0 differs substantially from later blocks so reading at block 0 fails.
            density[0] = rng.gen_range_f64(1.2, 1.5);
            if n > 1 && !(density[1] == 0.0 || density[1].is_nan()) {
                density[1] = rng.gen_range_f64(3.2, 4.5);
            }

            let mut grades = BTreeMap::new();
            for name in &spec.grade_attrs {
                let col: Vec<f64> = (0..n * s)
                    .map(|_| rng.gen_range_f64(0.0, 4.0) * rng.gen_unit())
                    .collect();
                grades.insert(name.clone(), col);
            }
            for name in &spec.rev_attrs {
                let is_1d = rng.gen_bool(0.5);
                let len = if is_1d { n } else { n * s };
                let col: Vec<f64> = (0..len).map(|_| rng.gen_range_f64(0.0, 6.0)).collect();
                grades.insert(name.clone(), col);
            }
            for name in &spec.cost_attrs {
                let is_1d = rng.gen_bool(0.5);
                let len = if is_1d { n } else { n * s };
                let col: Vec<f64> = (0..len).map(|_| rng.gen_range_f64(-2.0, 4.0)).collect();
                grades.insert(name.clone(), col);
            }

            let attrs = ScenarioAttributes {
                density: &density,
                grades: &grades,
                n_scenarios: s,
                probabilities: Some(&probs),
            };
            assert_expected_matches_per_realisation(
                &grid,
                &spec.econ,
                &attrs,
                &probs,
                spec.revenue_factor,
            );
        },
    );
}

// Commit `7aa1fbe` - `fix(core): read per-block columns at their own block in expected values`.
// Verifies 2D (N, S) varying density (including partial and total air blocks with 0.0 and NaN)
// paired with 1D per-block varying grades and mixed 1D/2D multi-attribute columns.
#[test]
fn commit_7aa1fbe_expected_economics_2d_density_1d_grades_and_mixed_attrs() {
    run_property(
        "commit_7aa1fbe_expected_economics_2d_density_1d_grades_and_mixed_attrs",
        0x7AA1_FBE0_0000_0002,
        128,
        |rng, trial| {
            let masked = trial % 2 == 1;
            let grid = random_grid(rng, masked);
            let n = grid.n_blocks();
            let s = rng.gen_range_usize(2, 8);
            let spec = random_economic_model(rng, &grid, true);
            let probs = random_probabilities(rng, s);

            // 2D (N, S) varying density with partial-air (0.0 and NaN) and occasional all-air blocks.
            let mut density = Vec::with_capacity(n * s);
            for i in 0..n {
                let all_air = i == n - 1 && rng.gen_bool(0.5);
                for _ in 0..s {
                    let rho = if all_air || rng.gen_bool(0.15) {
                        if rng.gen_bool(0.5) { 0.0 } else { f64::NAN }
                    } else {
                        rng.gen_range_f64(1.5, 4.2)
                    };
                    density.push(rho);
                }
            }

            let mut grades = BTreeMap::new();
            // First grade attribute is strictly 1D (length N) and varies across blocks;
            // any additional grade attributes randomly mix 1D and 2D.
            for (idx, name) in spec.grade_attrs.iter().enumerate() {
                let is_1d = idx == 0 || rng.gen_bool(0.5);
                let len = if is_1d { n } else { n * s };
                let mut col: Vec<f64> = (0..len)
                    .map(|_| rng.gen_range_f64(0.0, 4.5) * rng.gen_unit())
                    .collect();
                if is_1d && n > 1 {
                    col[0] = 0.05;
                    col[1] = 3.5;
                }
                grades.insert(name.clone(), col);
            }
            for name in &spec.rev_attrs {
                let is_1d = rng.gen_bool(0.5);
                let len = if is_1d { n } else { n * s };
                let col: Vec<f64> = (0..len).map(|_| rng.gen_range_f64(0.0, 6.0)).collect();
                grades.insert(name.clone(), col);
            }
            for name in &spec.cost_attrs {
                let is_1d = rng.gen_bool(0.5);
                let len = if is_1d { n } else { n * s };
                let col: Vec<f64> = (0..len).map(|_| rng.gen_range_f64(-2.0, 4.0)).collect();
                grades.insert(name.clone(), col);
            }

            let attrs = ScenarioAttributes {
                density: &density,
                grades: &grades,
                n_scenarios: s,
                probabilities: Some(&probs),
            };
            assert_expected_matches_per_realisation(
                &grid,
                &spec.econ,
                &attrs,
                &probs,
                spec.revenue_factor,
            );
        },
    );
}
