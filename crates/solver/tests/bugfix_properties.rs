//! Property-based regression tests for historical bugfixes in `mineplanning-solver`.

use mineplanning_core::rng::{SplitMix64, splitmix64_mix};
use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpStatus, MipModel, MipSettings, MipStatus, PrecedenceGraph,
    PseudoflowWorkspace, SelectionRule, Sense, SimplexSolver, solve_max_closure,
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

    fn gen_range_i32(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        let span = (i64::from(hi_inclusive) - i64::from(lo) + 1) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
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

/// Build an LP with permuted column and row orders to serve as an independent solve reference.
fn permute_lp(lp: &LpModel, rng: &mut PropRng) -> LpModel {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut col_perm: Vec<usize> = (0..n).collect();
    let mut row_perm: Vec<usize> = (0..m).collect();
    rng.shuffle(&mut col_perm);
    rng.shuffle(&mut row_perm);

    let mut inv_col = vec![0usize; n];
    for (new_j, &old_j) in col_perm.iter().enumerate() {
        inv_col[old_j] = new_j;
    }

    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for old_j in 0..n {
        let new_j = inv_col[old_j];
        for &(old_i, v) in lp.column(old_j) {
            rows[old_i].push((new_j, v));
        }
    }

    let mut out = LpModel::new(lp.sense());
    for &old_j in &col_perm {
        out.add_col(
            lp.objective()[old_j],
            lp.col_lower()[old_j],
            lp.col_upper()[old_j],
        )
        .expect("permuted col");
    }
    for &old_i in &row_perm {
        out.add_row(lp.row_lower()[old_i], lp.row_upper()[old_i], &rows[old_i])
            .expect("permuted row");
    }
    out
}

fn assert_lp_primal_feasible(lp: &LpModel, x: &[f64], tol: f64) {
    assert_eq!(x.len(), lp.num_cols());
    for j in 0..lp.num_cols() {
        let lo = lp.col_lower()[j];
        let up = lp.col_upper()[j];
        let lo_tol = tol * (1.0 + lo.abs());
        let up_tol = tol * (1.0 + up.abs());
        assert!(
            x[j].is_finite() && x[j] >= lo - lo_tol && x[j] <= up + up_tol,
            "col {j} violates bounds [{lo}, {up}]: x={}",
            x[j]
        );
    }
    let act = lp.row_activity(x);
    for i in 0..lp.num_rows() {
        let lo = lp.row_lower()[i];
        let up = lp.row_upper()[i];
        if lo.is_finite() {
            let lo_tol = tol * (1.0 + lo.abs());
            assert!(
                act[i] >= lo - lo_tol,
                "row {i} violates lower bound {lo}: activity={}",
                act[i]
            );
        }
        if up.is_finite() {
            let up_tol = tol * (1.0 + up.abs());
            assert!(
                act[i] <= up + up_tol,
                "row {i} violates upper bound {up}: activity={}",
                act[i]
            );
        }
    }
}

// Commit `536a30d` - `fix(solver): shift costs after the Harris test so the dual simplex cannot
// cycle, and keep searching past failed node LPs`.
// Dual-degenerate and zero-objective LPs (with precedence, packing, covering, and equality rows)
// must terminate with Optimal or Infeasible (never cycle to IterationLimit), satisfy primal
// feasibility, and match both an independent permuted solve and a tie-breaking perturbation.
#[test]
fn commit_536a30d_dual_simplex_never_cycles_on_degenerate_and_zero_objective_lps() {
    run_property(
        "commit_536a30d_dual_simplex_never_cycles_on_degenerate_and_zero_objective_lps",
        0x536A_30D0_0000_0001,
        128,
        |rng, trial| {
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let n = rng.gen_range_usize(6, 18);
            let all_zero_obj = trial % 4 == 0;
            let force_feasible = trial % 5 != 4;

            let mut lp = LpModel::new(sense);
            let mut witness = Vec::with_capacity(n);
            for _ in 0..n {
                let lo = if rng.gen_bool(0.75) {
                    0.0
                } else {
                    f64::from(rng.gen_range_i32(-2, 1))
                };
                let up = lo + f64::from(rng.gen_range_i32(1, 3));
                let obj = if all_zero_obj {
                    0.0
                } else {
                    // Heavily tied / zero objective values to provoke dual degeneracy.
                    match rng.gen_range_usize(0, 5) {
                        0 | 1 => 0.0,
                        2 => 1.0,
                        3 => -1.0,
                        4 => 2.0,
                        _ => -2.0,
                    }
                };
                lp.add_col(obj, lo, up).expect("valid col");
                witness.push(rng.gen_range_f64(lo, up));
            }

            // 1. Scheduling / precedence constraints: x_u - x_v <= 0 (on matching [0, up] subsets).
            let n_prec = rng.gen_range_usize(2, 6);
            for _ in 0..n_prec {
                let u = rng.gen_range_usize(0, n - 2);
                let v = rng.gen_range_usize(u + 1, n - 1);
                let lhs = witness[u] - witness[v];
                let rhs = if force_feasible { lhs.max(0.0) } else { 0.0 };
                lp.add_row(f64::NEG_INFINITY, rhs, &[(u, 1.0), (v, -1.0)])
                    .expect("valid precedence row");
            }

            // 2. Packing / clique constraints (<=).
            let n_pack = rng.gen_range_usize(2, 6);
            for _ in 0..n_pack {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols
                    .iter()
                    .map(|&j| (j, f64::from(rng.gen_range_i32(1, 3))))
                    .collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                let rhs = if force_feasible {
                    act + rng.gen_range_f64(0.0, 2.0)
                } else {
                    f64::from(rng.gen_range_i32(1, 3))
                };
                lp.add_row(f64::NEG_INFINITY, rhs, &entries)
                    .expect("valid packing row");
            }

            // 3. Covering (>=) rows.
            let n_cover = rng.gen_range_usize(1, 4);
            for _ in 0..n_cover {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols
                    .iter()
                    .map(|&j| (j, f64::from(rng.gen_range_i32(1, 2))))
                    .collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                let lhs = if force_feasible {
                    act - rng.gen_range_f64(0.0, 1.5)
                } else {
                    act + rng.gen_range_f64(-0.5, 2.0)
                };
                lp.add_row(lhs, f64::INFINITY, &entries)
                    .expect("valid covering row");
            }

            // 4. Equality (=) rows.
            let n_eq = rng.gen_range_usize(1, 3);
            for _ in 0..n_eq {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols
                    .iter()
                    .map(|&j| (j, if rng.gen_bool(0.75) { 1.0 } else { -1.0 }))
                    .collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                let rhs = if force_feasible {
                    act
                } else {
                    act + if rng.gen_bool(0.5) { 0.0 } else { 1.5 }
                };
                lp.add_row(rhs, rhs, &entries).expect("valid equality row");
            }

            let solver = SimplexSolver::default();
            let sol = solver.solve(&lp).expect("LP solve should not error");
            assert!(
                matches!(sol.status, LpStatus::Optimal | LpStatus::Infeasible),
                "finite-bound LP must terminate Optimal or Infeasible, got {:?}",
                sol.status
            );
            if force_feasible {
                assert_eq!(
                    sol.status,
                    LpStatus::Optimal,
                    "witness-feasible LP must be Optimal"
                );
            }

            // Independent solve on a row/column-permuted copy.
            let permuted = permute_lp(&lp, rng);
            let sol_perm = solver
                .solve(&permuted)
                .expect("permuted LP solve should not error");
            assert_eq!(
                sol_perm.status, sol.status,
                "permuted LP status {:?} disagrees with {:?}",
                sol_perm.status, sol.status
            );

            // Tie-breaking perturbation (Bland-style distinct small shifts on objective).
            let mut perturbed = lp.clone();
            let mut max_eps_shift = 0.0;
            for j in 0..n {
                let eps = 2e-6 * ((j + 1) as f64 / n as f64);
                perturbed
                    .set_objective(j, lp.objective()[j] + eps)
                    .expect("set perturbed obj");
                max_eps_shift += eps * (lp.col_upper()[j] - lp.col_lower()[j]).abs();
            }
            let sol_pert = solver
                .solve(&perturbed)
                .expect("perturbed LP solve should not error");
            assert_eq!(
                sol_pert.status, sol.status,
                "perturbed LP status {:?} disagrees with {:?}",
                sol_pert.status, sol.status
            );

            if sol.status == LpStatus::Optimal {
                assert_lp_primal_feasible(&lp, &sol.x, 1e-5);
                let eval_obj = lp.objective_value(&sol.x);
                let obj_tol = 1e-5 * (1.0 + sol.objective.abs());
                assert!(
                    (sol.objective - eval_obj).abs() <= obj_tol,
                    "reported objective {} != c^T x {}",
                    sol.objective,
                    eval_obj
                );
                assert!(
                    (sol.objective - sol_perm.objective).abs() <= obj_tol,
                    "permuted objective {} differs from {}",
                    sol_perm.objective,
                    sol.objective
                );

                // Perturbed optimal x is feasible for the original LP and close in original objective.
                assert_lp_primal_feasible(&lp, &sol_pert.x, 1e-5);
                let orig_at_pert = lp.objective_value(&sol_pert.x);
                assert!(
                    (sol.objective - orig_at_pert).abs() <= max_eps_shift + 1e-4,
                    "perturbed objective gap too large: orig={}, at_pert={}, bound={}",
                    sol.objective,
                    orig_at_pert,
                    max_eps_shift
                );
                // Original optimum must be at least as good as the perturbed solution on c^T x.
                match sense {
                    Sense::Maximize => assert!(
                        sol.objective >= orig_at_pert - 1e-5 * (1.0 + orig_at_pert.abs()),
                        "max optimum {} worse than perturbed feasible point {}",
                        sol.objective,
                        orig_at_pert
                    ),
                    Sense::Minimize => assert!(
                        sol.objective <= orig_at_pert + 1e-5 * (1.0 + orig_at_pert.abs()),
                        "min optimum {} worse than perturbed feasible point {}",
                        sol.objective,
                        orig_at_pert
                    ),
                }
            }
        },
    );
}

// Commit `536a30d` - `fix(solver): shift costs after the Harris test so the dual simplex cannot
// cycle, and keep searching past failed node LPs`.
// On small binary MIPs with zero and tied objective coefficients, BranchAndBoundSolver must
// reach MipStatus::Optimal with nodes_failed == 0, valid bound/gap, and match exact 2^n
// brute-force enumeration.
#[test]
fn commit_536a30d_bnb_matches_bruteforce_on_degenerate_binary_mips() {
    run_property(
        "commit_536a30d_bnb_matches_bruteforce_on_degenerate_binary_mips",
        0x536A_30D0_0000_0002,
        100,
        |rng, trial| {
            let sense = if trial % 2 == 0 {
                Sense::Maximize
            } else {
                Sense::Minimize
            };
            let n = rng.gen_range_usize(4, 10);
            let all_zero_obj = trial % 5 == 0;

            let mut mip = MipModel::new(sense);
            let witness: Vec<f64> = (0..n)
                .map(|_| if rng.gen_bool(0.5) { 1.0 } else { 0.0 })
                .collect();

            for _ in 0..n {
                let obj = if all_zero_obj {
                    0.0
                } else {
                    match rng.gen_range_usize(0, 6) {
                        0..=2 => 0.0,
                        3 => 1.0,
                        4 => -1.0,
                        5 => 2.0,
                        _ => -2.0,
                    }
                };
                mip.add_binary(obj).expect("add binary");
            }

            // Precedence rows compatible with witness.
            let n_prec = rng.gen_range_usize(1, 3);
            for _ in 0..n_prec {
                let u = rng.gen_range_usize(0, n - 2);
                let v = rng.gen_range_usize(u + 1, n - 1);
                if witness[u] <= witness[v] {
                    mip.add_row(f64::NEG_INFINITY, 0.0, &[(u, 1.0), (v, -1.0)])
                        .expect("prec row");
                }
            }

            // Packing / knapsack rows (<=) accepting witness.
            let n_le = rng.gen_range_usize(2, 5);
            for _ in 0..n_le {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols
                    .iter()
                    .map(|&j| (j, f64::from(rng.gen_range_i32(1, 3))))
                    .collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                let slack = f64::from(rng.gen_range_i32(0, 2));
                mip.add_row(f64::NEG_INFINITY, act + slack, &entries)
                    .expect("le row");
            }

            // Covering (>=) rows accepting witness.
            let n_ge = rng.gen_range_usize(1, 3);
            for _ in 0..n_ge {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols.iter().map(|&j| (j, 1.0)).collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                let slack = f64::from(rng.gen_range_i32(0, 1));
                mip.add_row((act - slack).max(0.0), f64::INFINITY, &entries)
                    .expect("ge row");
            }

            // Equality (=) row accepting witness on half the trials.
            if rng.gen_bool(0.5) {
                let k = rng.gen_range_usize(2, 4.min(n));
                let mut cols: Vec<usize> = (0..n).collect();
                rng.shuffle(&mut cols);
                cols.truncate(k);
                let entries: Vec<(usize, f64)> = cols.iter().map(|&j| (j, 1.0)).collect();
                let act: f64 = entries.iter().map(|&(j, a)| a * witness[j]).sum();
                mip.add_row(act, act, &entries).expect("eq row");
            }

            // Exact brute-force enumeration over all 2^n binary vectors.
            let mut bf_opt: Option<f64> = None;
            let mut candidate = vec![0.0; n];
            for bits in 0usize..(1usize << n) {
                for j in 0..n {
                    candidate[j] = if (bits >> j) & 1 == 1 { 1.0 } else { 0.0 };
                }
                if !mip.is_feasible(&candidate, 1e-9) {
                    continue;
                }
                let val = mip.lp().objective_value(&candidate);
                bf_opt = Some(match bf_opt {
                    None => val,
                    Some(prev) => match sense {
                        Sense::Maximize => prev.max(val),
                        Sense::Minimize => prev.min(val),
                    },
                });
            }
            let bf_opt = bf_opt.expect("witness guarantees at least one feasible binary point");

            let settings = MipSettings {
                rel_gap: 1e-9,
                abs_gap: 1e-9,
                threads: 1,
                seed: trial as u64,
                ..MipSettings::default()
            };
            let sol = BranchAndBoundSolver::new(settings)
                .solve(&mip)
                .expect("MIP solve should not error");

            assert_eq!(
                sol.report.status,
                MipStatus::Optimal,
                "expected MipStatus::Optimal, got {:?}",
                sol.report
            );
            assert_eq!(
                sol.report.nodes_failed, 0,
                "expected 0 failed nodes, got {}",
                sol.report.nodes_failed
            );

            let inc = sol.report.incumbent.expect("optimal MIP has an incumbent");
            let x = sol.x.as_ref().expect("optimal MIP has a solution vector");
            assert!(
                mip.is_feasible(x, 1e-6),
                "MIP solution is not feasible: x={x:?}"
            );

            let tol = 1e-6 * (1.0 + bf_opt.abs());
            assert!(
                (inc - bf_opt).abs() <= tol,
                "incumbent {inc} != brute-force optimum {bf_opt}"
            );
            assert!(
                (mip.lp().objective_value(x) - inc).abs() <= tol,
                "c^T x {} != incumbent {inc}",
                mip.lp().objective_value(x)
            );
            match sense {
                Sense::Maximize => assert!(
                    sol.report.bound >= inc - tol,
                    "max bound {} < incumbent {}",
                    sol.report.bound,
                    inc
                ),
                Sense::Minimize => assert!(
                    sol.report.bound <= inc + tol,
                    "min bound {} > incumbent {}",
                    sol.report.bound,
                    inc
                ),
            }
            assert!(
                sol.report.gap_abs >= 0.0,
                "gap_abs must be non-negative, got {}",
                sol.report.gap_abs
            );
            assert!(
                sol.report.gap_abs <= tol,
                "optimal gap_abs {} exceeds tol {}",
                sol.report.gap_abs,
                tol
            );
        },
    );
}

/// Verify workspace flow conservation: every arc flow is non-negative and every node satisfies
/// `weights[u] + inflow(u) - outflow(u) == excess[u]` (roots) or `0` (non-roots).
fn assert_workspace_node_balance(graph: &PrecedenceGraph, ws: &PseudoflowWorkspace, context: &str) {
    let n = graph.n_nodes() as usize;
    let mut bal = ws.weights.clone();
    let out_off = graph.out_offsets();
    let out_targets = graph.out_targets();
    for u in 0..n {
        for e in out_off[u] as usize..out_off[u + 1] as usize {
            let v = out_targets[e] as usize;
            let f = ws.arc_flow[e];
            assert!(
                f >= -1e-9,
                "{context}: negative arc flow {f} on arc ({u}->{v})"
            );
            bal[u] -= f;
            bal[v] += f;
        }
    }
    for u in 0..n {
        let is_root = ws.parent[u] == u32::MAX;
        let expected = if is_root { ws.excess[u] } else { 0.0 };
        let tol = 1e-6 * (1.0 + expected.abs() + ws.weights[u].abs());
        assert!(
            (bal[u] - expected).abs() <= tol,
            "{context}: node {u} balance {} != expected {} (is_root={is_root})",
            bal[u],
            expected
        );
    }
}

/// Exact brute-force enumeration over all 2^n subsets (for n <= 15) returning
/// `(max_weight, unique_minimal_max_closure)`.
fn brute_force_minimal_max_closure(
    graph: &PrecedenceGraph,
    weights: &[f64],
    tie_tol: f64,
) -> (f64, Vec<bool>) {
    let n = graph.n_nodes() as usize;
    assert!(n <= 15);
    let mut pred_bits = vec![0u32; n];
    for u in 0..n {
        let mut bits = 0u32;
        for &p in graph.predecessors(u as u32) {
            bits |= 1u32 << p;
        }
        pred_bits[u] = bits;
    }

    let mut best_weight = 0.0_f64;
    let mut closed_masks: Vec<(u32, f64)> = Vec::new();
    for bits in 0u32..(1u32 << n) {
        let mut closed = true;
        let mut w = 0.0_f64;
        let mut rem = bits;
        while rem != 0 {
            let u = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if (bits & pred_bits[u]) != pred_bits[u] {
                closed = false;
                break;
            }
            w += weights[u];
        }
        if closed {
            if w > best_weight {
                best_weight = w;
            }
            closed_masks.push((bits, w));
        }
    }

    // The intersection of all maximum closures is itself the unique minimal maximum closure.
    let mut min_bits = (1u32 << n) - 1;
    let mut opt_count = 0usize;
    for &(bits, w) in &closed_masks {
        if w >= best_weight - tie_tol {
            min_bits &= bits;
            opt_count += 1;
        }
    }
    assert!(opt_count >= 1, "at least the empty closure is valid");

    let mask: Vec<bool> = (0..n).map(|u| ((min_bits >> u) & 1) == 1).collect();
    (best_weight, mask)
}

fn random_dag(rng: &mut PropRng, n: usize) -> PrecedenceGraph {
    let density = rng.gen_range_f64(0.12, 0.50);
    let mut arcs = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            if rng.gen_bool(density) {
                arcs.push((u as u32, v as u32));
            }
        }
    }
    PrecedenceGraph::from_arcs(n as u32, arcs).expect("acyclic random DAG")
}

fn random_weights(rng: &mut PropRng, n: usize, dyadic: bool) -> Vec<f64> {
    (0..n)
        .map(|_| {
            if rng.gen_bool(0.18) {
                0.0
            } else if dyadic {
                f64::from(rng.gen_range_i32(-16, 16)) * 0.25
            } else {
                rng.gen_range_f64(-6.0, 6.0)
            }
        })
        .collect()
}

// Commits `9923761` and `6bbe9ea` - Hochbaum pseudoflow warm-start node balance, tie-aware warm
// starts, unique minimal maximum closure, and flow-based closure upper bound.
// Over 150 random DAGs (n in 5..=18) with sequences of 5 arbitrary weight updates (increasing,
// decreasing, sign-flipping, and zero-weight/neutral chains), every warm-started solve must
// maintain node balance, match exact brute force (n <= 15) and cold solves, produce the unique
// minimal maximum closure, and satisfy flow_bound >= closure_weight (tight at optimality).
#[test]
fn commits_9923761_6bbe9ea_pseudoflow_warm_starts_minimal_closure_and_flow_bound() {
    run_property(
        "commits_9923761_6bbe9ea_pseudoflow_warm_starts_minimal_closure_and_flow_bound",
        0x9923_7616_BBE9_EA01,
        150,
        |rng, trial| {
            // Cover n in 5..=18 with most trials in 5..=15 for exact 2^n brute-force checks.
            let n = if trial % 5 == 4 {
                rng.gen_range_usize(16, 18)
            } else {
                rng.gen_range_usize(5, 15)
            };
            let dyadic = trial % 5 != 3;
            let graph = random_dag(rng, n);
            let mut weights = random_weights(rng, n, dyadic);

            let rule = match trial % 3 {
                0 => SelectionRule::LowestLabel,
                1 => SelectionRule::HighestLabel,
                _ => SelectionRule::Race,
            };

            let mut ws = PseudoflowWorkspace::new(&graph, &weights).expect("cold workspace");
            run_workspace(&graph, &mut ws, rule, false).expect("cold solve");

            for step in 0..=5usize {
                if step > 0 {
                    // Apply 5 distinct arbitrary update regimes across the sequence.
                    match step {
                        1 => {
                            // Strictly non-decreasing update (monotone increasing, preserves labels).
                            for w in &mut weights {
                                let delta = if dyadic {
                                    f64::from(rng.gen_range_i32(0, 8)) * 0.25
                                } else {
                                    rng.gen_range_f64(0.0, 3.0)
                                };
                                *w += delta;
                            }
                        }
                        2 => {
                            // Non-increasing / decreasing update.
                            for w in &mut weights {
                                let delta = if dyadic {
                                    f64::from(rng.gen_range_i32(0, 10)) * 0.25
                                } else {
                                    rng.gen_range_f64(0.0, 3.5)
                                };
                                *w -= delta;
                            }
                        }
                        3 => {
                            // Sign-flipping update on a random subset of blocks.
                            for w in &mut weights {
                                if rng.gen_bool(0.55) {
                                    *w = -*w;
                                }
                            }
                        }
                        4 => {
                            // Inject zero-weight blocks and zero-sum neutral predecessor pairs
                            // to stress tie-aware warm starts and minimal closure extraction.
                            for w in &mut weights {
                                if rng.gen_bool(0.35) {
                                    *w = 0.0;
                                }
                            }
                            for u in 0..n {
                                let preds = graph.predecessors(u as u32);
                                if !preds.is_empty() && rng.gen_bool(0.35) {
                                    let p = preds[0] as usize;
                                    let mag = if dyadic {
                                        f64::from(rng.gen_range_i32(1, 8)) * 0.5
                                    } else {
                                        rng.gen_range_f64(0.5, 4.0)
                                    };
                                    weights[u] = mag;
                                    weights[p] = -mag;
                                }
                            }
                        }
                        _ => {
                            // Fully arbitrary fresh random weights.
                            weights = random_weights(rng, n, dyadic);
                        }
                    }

                    ws.warm_update(&graph, &weights)
                        .expect("warm_update should succeed");
                    assert_workspace_node_balance(
                        &graph,
                        &ws,
                        &format!("after warm_update step {step}"),
                    );

                    // Even before re-solving, flow_bound is a valid upper bound on any closure.
                    let bound_pre = ws.flow_bound(&graph);
                    run_workspace(&graph, &mut ws, rule, true)
                        .expect("warm-started solve should succeed");

                    let post_mask = ws.closure_mask(&graph);
                    let post_weight = ws.closure_weight(&post_mask);
                    assert!(
                        bound_pre >= post_weight - 1e-9 * (1.0 + post_weight.abs()),
                        "step {step}: pre-solve flow_bound {bound_pre} < optimal weight {post_weight}"
                    );
                }

                assert_workspace_node_balance(&graph, &ws, &format!("after solve step {step}"));

                let warm_mask = ws.closure_mask(&graph);
                let warm_weight = ws.closure_weight(&warm_mask);
                assert!(
                    graph.is_closed(&warm_mask),
                    "step {step}: warm-started closure mask is not precedence-closed"
                );

                // Cold-start oracle with the opposite label rule.
                let cold_rule = if rule == SelectionRule::HighestLabel {
                    SelectionRule::LowestLabel
                } else {
                    SelectionRule::HighestLabel
                };
                let (cold_mask, cold_weight, _) =
                    solve_max_closure(&graph, &weights, cold_rule).expect("cold solve");
                assert!(
                    (warm_weight - cold_weight).abs() <= 1e-9 * (1.0 + cold_weight.abs()),
                    "step {step}: warm weight {warm_weight} != cold weight {cold_weight}"
                );
                assert_eq!(
                    warm_mask, cold_mask,
                    "step {step}: warm mask differs from cold mask"
                );

                // Flow-based closure bound must upper-bound closure_weight and be tight at optimality.
                let bound = ws.flow_bound(&graph);
                assert!(
                    bound >= warm_weight - 1e-9,
                    "step {step}: flow_bound {bound} < warm_weight {warm_weight}"
                );
                assert!(
                    (bound - warm_weight).abs() <= 1e-7 * (1.0 + warm_weight.abs()),
                    "step {step}: flow_bound {bound} not tight to warm_weight {warm_weight}"
                );

                // Exact 2^n brute-force optimality and unique minimal-closure check for n <= 15.
                if n <= 15 {
                    let (bf_weight, bf_min_mask) =
                        brute_force_minimal_max_closure(&graph, &weights, ws.tie_threshold);
                    assert!(
                        (warm_weight - bf_weight).abs() <= 1e-9 * (1.0 + bf_weight.abs()),
                        "step {step}: warm weight {warm_weight} != brute-force {bf_weight}"
                    );
                    if dyadic {
                        assert_eq!(
                            warm_mask, bf_min_mask,
                            "step {step}: warm mask is not the unique minimal maximum closure (weights={weights:?})"
                        );
                    } else {
                        // On continuous weights, verify warm_mask is optimal and has no strictly
                        // smaller optimal subset (excluding zero-weight neutral chains).
                        let warm_size = warm_mask.iter().filter(|&&b| b).count();
                        let bf_size = bf_min_mask.iter().filter(|&&b| b).count();
                        assert_eq!(
                            warm_size, bf_size,
                            "step {step}: warm closure size {warm_size} != minimal size {bf_size}"
                        );
                        assert_eq!(
                            warm_mask, bf_min_mask,
                            "step {step}: continuous warm mask != minimal maximum closure"
                        );
                    }
                }
            }
        },
    );
}
