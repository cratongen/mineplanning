use mineplanning_core::{MineplanningError, splitmix64_mix};
use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpSettings, LpStatus, MipModel, MipSettings, MipStatus,
    PrecedenceGraph, PseudoflowWorkspace, SelectionRule, Sense, SimplexSolver,
    pseudoflow::run_workspace, solve_max_closure,
};

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64_mix(self.state)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn usize_range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_inclusive - lo + 1)
    }

    fn i32_range(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        lo + ((self.next_u64() % ((hi_inclusive - lo) as u64 + 1)) as i32)
    }

    fn bool(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

fn run_property(seed: u64, trials: usize, mut check: impl FnMut(usize, &mut Rng)) {
    for trial in 0..trials {
        let trial_seed = splitmix64_mix(seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(trial_seed);
        check(trial, &mut rng);
    }
}

/// Generate a random DAG with `n` nodes by shuffling a topological order and adding forward arcs.
fn random_dag(rng: &mut Rng, n: usize, edge_prob: f64) -> (PrecedenceGraph, Vec<(u32, u32)>) {
    let mut perm: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = rng.usize_range(0, i);
        perm.swap(i, j);
    }
    let mut arcs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if rng.bool(edge_prob) {
                arcs.push((perm[i], perm[j]));
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone()).unwrap();
    (graph, arcs)
}

#[test]
fn precedence_graph_cycle_rejection_and_closure_invariants() {
    run_property(0x68AF_0001, 120, |trial, rng| {
        let n = rng.usize_range(3, 25);
        let (graph, mut arcs) = random_dag(rng, n, 0.25);

        // Check `is_closed` soundness and transitive closure idempotence on random masks.
        for _ in 0..8 {
            let mask: Vec<bool> = (0..n).map(|_| rng.bool(0.35)).collect();
            let direct_closed = arcs
                .iter()
                .all(|&(u, v)| !mask[u as usize] || mask[v as usize]);
            assert_eq!(graph.is_closed(&mask), direct_closed, "trial {trial}");

            let closed = graph.closure_of(&mask);
            assert!(graph.is_closed(&closed), "trial {trial} closure not closed");
            // Extensiveness: mask subseteq closure(mask).
            assert!(mask.iter().zip(&closed).all(|(&a, &b)| !a || b));
            // Idempotence: closure(closure(mask)) == closure(mask).
            assert_eq!(graph.closure_of(&closed), closed, "trial {trial}");
            if direct_closed {
                assert_eq!(closed, mask, "trial {trial} already closed changed");
            }
        }

        // Monotonicity of closure_of: m1 subseteq m2 => closure(m1) subseteq closure(m2).
        let m1: Vec<bool> = (0..n).map(|_| rng.bool(0.25)).collect();
        let m2: Vec<bool> = (0..n).map(|i| m1[i] || rng.bool(0.25)).collect();
        let c1 = graph.closure_of(&m1);
        let c2 = graph.closure_of(&m2);
        assert!(c1.iter().zip(&c2).all(|(&a, &b)| !a || b));

        // Any self-loop is rejected as PrecedenceCycle.
        let v = rng.usize_range(0, n - 1) as u32;
        let mut with_self = arcs.clone();
        with_self.push((v, v));
        let err = PrecedenceGraph::from_arcs(n as u32, with_self).unwrap_err();
        assert!(
            matches!(err, MineplanningError::PrecedenceCycle { count: 1, ref cycle } if cycle == &[v]),
            "trial {trial}: expected self-loop cycle, got {err:?}"
        );

        // Any back-edge along an existing directed path is rejected as PrecedenceCycle.
        let start = rng.usize_range(0, n - 1);
        let mut seed = vec![false; n];
        seed[start] = true;
        let reach = graph.closure_of(&seed);
        let candidates: Vec<u32> = (0..n)
            .filter(|&i| i != start && reach[i])
            .map(|i| i as u32)
            .collect();
        if !candidates.is_empty() {
            let target = candidates[rng.usize_range(0, candidates.len() - 1)];
            arcs.push((target, start as u32));
            let err = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap_err();
            match err {
                MineplanningError::PrecedenceCycle { count, cycle } => {
                    assert_eq!(count, cycle.len());
                    assert!(
                        count >= 2,
                        "trial {trial}: expected cycle >= 2, got {count}"
                    );
                    assert!(cycle.contains(&(start as u32)));
                    assert!(cycle.contains(&target));
                }
                other => panic!("trial {trial}: expected PrecedenceCycle, got {other:?}"),
            }
        }
    });
}

/// Brute-force max-closure solver for small graphs (n <= 12).
/// Returns (optimal_weight, unique_minimal_optimal_mask).
fn brute_force_minimal_max_closure(graph: &PrecedenceGraph, weights: &[f64]) -> (f64, Vec<bool>) {
    let n = graph.n_nodes() as usize;
    let mut best_w = f64::NEG_INFINITY;
    let mut best_masks: Vec<Vec<bool>> = Vec::new();
    for bits in 0u32..(1u32 << n) {
        let mask: Vec<bool> = (0..n).map(|i| ((bits >> i) & 1) == 1).collect();
        if !graph.is_closed(&mask) {
            continue;
        }
        let w: f64 = (0..n).filter(|&i| mask[i]).map(|i| weights[i]).sum();
        if w > best_w + 1e-9 {
            best_w = w;
            best_masks.clear();
            best_masks.push(mask);
        } else if (w - best_w).abs() <= 1e-9 {
            best_masks.push(mask);
        }
    }
    // Intersection of all optimal closures is the unique minimal maximum closure.
    let minimal: Vec<bool> = (0..n).map(|i| best_masks.iter().all(|m| m[i])).collect();
    (best_w, minimal)
}

/// Solve the max-closure LP relaxation:
/// max sum_i w_i x_i  s.t.  0 <= x_i <= 1,  x_u - x_v <= 0 for every arc (u, v).
fn max_closure_lp_optimum(graph: &PrecedenceGraph, weights: &[f64]) -> f64 {
    let n = graph.n_nodes() as usize;
    let mut lp = LpModel::new(Sense::Maximize);
    for &w in weights {
        lp.add_col(w, 0.0, 1.0).unwrap();
    }
    for u in 0..n {
        for &v in graph.predecessors(u as u32) {
            lp.add_row(f64::NEG_INFINITY, 0.0, &[(u, 1.0), (v as usize, -1.0)])
                .unwrap();
        }
    }
    let sol = lp.solve().unwrap();
    assert_eq!(sol.status, LpStatus::Optimal);
    sol.objective
}

#[test]
fn pseudoflow_optimality_duality_minimality_and_monotonicity_invariants() {
    run_property(0xF10E_0002, 100, |trial, rng| {
        let n = rng.usize_range(4, 11);
        let (graph, _) = random_dag(rng, n, 0.28);

        // Integer weights avoid near-zero ambiguity below tie_threshold so exact minimality
        // and strict monotonicity hold cleanly.
        let w1: Vec<f64> = (0..n).map(|_| rng.i32_range(-20, 20) as f64).collect();
        let w2: Vec<f64> = (0..n)
            .map(|i| w1[i] + rng.i32_range(0, 15) as f64)
            .collect();

        let (bf_w1, bf_min1) = brute_force_minimal_max_closure(&graph, &w1);
        let lp_w1 = max_closure_lp_optimum(&graph, &w1);

        // Strong duality: max closure == LP relaxation optimum == sum_{w>0} w - min s-t cut capacity.
        assert!(
            (bf_w1 - lp_w1).abs() <= 1e-7 * (1.0 + bf_w1.abs()),
            "trial {trial}: bf={bf_w1} vs lp={lp_w1}"
        );

        let mut masks1 = Vec::new();
        for rule in [
            SelectionRule::LowestLabel,
            SelectionRule::HighestLabel,
            SelectionRule::Race,
        ] {
            let (mask, opt, _) = solve_max_closure(&graph, &w1, rule).unwrap();
            assert!(graph.is_closed(&mask), "trial {trial} {rule:?} not closed");
            assert!(
                (opt - bf_w1).abs() <= 1e-9,
                "trial {trial} {rule:?}: opt={opt} vs bf={bf_w1}"
            );
            // Unique minimal maximum closure.
            assert_eq!(
                mask, bf_min1,
                "trial {trial} {rule:?}: not unique minimal maximum closure"
            );

            // Picard min s-t cut identity.
            let pos_sum: f64 = w1.iter().filter(|&&w| w > 0.0).sum();
            let cut_cap: f64 = (0..n)
                .map(|i| {
                    if !mask[i] && w1[i] > 0.0 {
                        w1[i]
                    } else if mask[i] && w1[i] < 0.0 {
                        -w1[i]
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!(
                (opt - (pos_sum - cut_cap)).abs() <= 1e-9,
                "trial {trial}: Picard cut mismatch"
            );
            masks1.push(mask);
        }

        // Supermodularity / monotonicity: w1 <= w2 => Closure(w1) subseteq Closure(w2).
        let (mask2, opt2, _) = solve_max_closure(&graph, &w2, SelectionRule::LowestLabel).unwrap();
        let (bf_w2, bf_min2) = brute_force_minimal_max_closure(&graph, &w2);
        assert_eq!(mask2, bf_min2, "trial {trial} w2 minimal");
        assert!((opt2 - bf_w2).abs() <= 1e-9);
        assert!(
            masks1[0].iter().zip(&mask2).all(|(&a, &b)| !a || b),
            "trial {trial}: monotonicity violated (w1 <= w2 but Closure(w1) not subseteq Closure(w2))"
        );

        // flow_bound validity before solve and tightness after cold and warm solves.
        let mut ws = PseudoflowWorkspace::new(&graph, &w1).unwrap();
        let bound_before = ws.flow_bound(&graph);
        let slack1 = n as f64 * ws.tie_threshold + 1e-9 * w1.iter().map(|v| v.abs()).sum::<f64>();
        assert!(
            bound_before >= bf_w1 - slack1,
            "trial {trial}: pre-solve flow_bound {bound_before} < {bf_w1}"
        );
        run_workspace(&graph, &mut ws, SelectionRule::LowestLabel, false).unwrap();
        let bound_after = ws.flow_bound(&graph);
        assert!(
            (bound_after - bf_w1).abs() <= slack1,
            "trial {trial}: post-solve flow_bound {bound_after} vs {bf_w1}"
        );

        ws.warm_update(&graph, &w2).unwrap();
        let bound_warm_before = ws.flow_bound(&graph);
        let slack2 = n as f64 * ws.tie_threshold + 1e-9 * w2.iter().map(|v| v.abs()).sum::<f64>();
        assert!(
            bound_warm_before >= bf_w2 - slack2,
            "trial {trial}: pre-warm flow_bound {bound_warm_before} < {bf_w2}"
        );
        run_workspace(&graph, &mut ws, SelectionRule::HighestLabel, true).unwrap();
        let bound_warm_after = ws.flow_bound(&graph);
        assert!(
            (bound_warm_after - bf_w2).abs() <= slack2,
            "trial {trial}: post-warm flow_bound {bound_warm_after} vs {bf_w2}"
        );
        assert_eq!(ws.closure_mask(&graph), bf_min2);
    });
}

#[test]
fn simplex_strong_lp_duality_and_feasibility_invariants() {
    run_property(0x51AF_0003, 120, |trial, rng| {
        let m = rng.usize_range(2, 8);
        let n = rng.usize_range(2, 8);

        // Construct primal/dual feasible pair:
        // Primal: max c^T x  s.t.  A x <= b, x >= 0
        // Dual:   min b^T y  s.t.  A^T y >= c, y >= 0
        // Pick x0 >= 0, s0 >= 0 -> b = A x0 + s0 (primal feasible).
        // Pick y0 >= 0, r0 >= 0 -> c = A^T y0 - r0 (dual feasible).
        let mut a = vec![vec![0.0; n]; m];
        for row in &mut a {
            for v in row.iter_mut() {
                *v = if rng.bool(0.75) {
                    rng.range(-4.0, 4.0)
                } else {
                    0.0
                };
            }
        }
        let x0: Vec<f64> = (0..n).map(|_| rng.range(0.0, 3.0)).collect();
        let s0: Vec<f64> = (0..m).map(|_| rng.range(0.0, 2.0)).collect();
        let y0: Vec<f64> = (0..m).map(|_| rng.range(0.0, 3.0)).collect();
        let r0: Vec<f64> = (0..n).map(|_| rng.range(0.0, 2.0)).collect();

        let b: Vec<f64> = (0..m)
            .map(|i| (0..n).map(|j| a[i][j] * x0[j]).sum::<f64>() + s0[i])
            .collect();
        let c: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|i| a[i][j] * y0[i]).sum::<f64>() - r0[j])
            .collect();

        let mut primal = LpModel::new(Sense::Maximize);
        for &cj in &c {
            primal.add_col(cj, 0.0, f64::INFINITY).unwrap();
        }
        for i in 0..m {
            let entries: Vec<(usize, f64)> = (0..n)
                .filter(|&j| a[i][j] != 0.0)
                .map(|j| (j, a[i][j]))
                .collect();
            primal.add_row(f64::NEG_INFINITY, b[i], &entries).unwrap();
        }

        let mut dual = LpModel::new(Sense::Minimize);
        for &bi in &b {
            dual.add_col(bi, 0.0, f64::INFINITY).unwrap();
        }
        for j in 0..n {
            let entries: Vec<(usize, f64)> = (0..m)
                .filter(|&i| a[i][j] != 0.0)
                .map(|i| (i, a[i][j]))
                .collect();
            dual.add_row(c[j], f64::INFINITY, &entries).unwrap();
        }

        let p_sol = primal.solve().unwrap();
        let d_sol = dual.solve().unwrap();
        assert_eq!(p_sol.status, LpStatus::Optimal, "trial {trial} primal");
        assert_eq!(d_sol.status, LpStatus::Optimal, "trial {trial} dual");

        let tol = 1e-6 * (1.0 + p_sol.objective.abs().max(d_sol.objective.abs()));
        assert!(
            (p_sol.objective - d_sol.objective).abs() <= tol,
            "trial {trial}: strong duality failed: primal={} dual={}",
            p_sol.objective,
            d_sol.objective
        );

        // Primal feasibility.
        for j in 0..n {
            assert!(p_sol.x[j] >= -1e-6, "trial {trial} x[{j}]={}", p_sol.x[j]);
        }
        let p_act = primal.row_activity(&p_sol.x);
        for i in 0..m {
            assert!(
                p_act[i] <= b[i] + 1e-6 * (1.0 + b[i].abs()),
                "trial {trial} row {i}: {} > {}",
                p_act[i],
                b[i]
            );
        }

        // Dual feasibility and objective check on primal.row_duals.
        let mut dual_obj_from_p = 0.0;
        for i in 0..m {
            assert!(
                p_sol.row_duals[i] >= -1e-6,
                "trial {trial} y[{i}]={}",
                p_sol.row_duals[i]
            );
            dual_obj_from_p += b[i] * p_sol.row_duals[i];
        }
        assert!(
            (dual_obj_from_p - p_sol.objective).abs() <= tol,
            "trial {trial}: b^T row_duals={dual_obj_from_p} vs primal={}",
            p_sol.objective
        );
        for j in 0..n {
            let aty: f64 = (0..m).map(|i| a[i][j] * p_sol.row_duals[i]).sum();
            assert!(
                aty >= c[j] - 1e-6 * (1.0 + c[j].abs()),
                "trial {trial} col {j}: A^T y = {aty} < c = {}",
                c[j]
            );
        }

        // Dual model solution feasibility.
        for i in 0..m {
            assert!(
                d_sol.x[i] >= -1e-6,
                "trial {trial} dual y[{i}]={}",
                d_sol.x[i]
            );
        }
        let d_act = dual.row_activity(&d_sol.x);
        for j in 0..n {
            assert!(
                d_act[j] >= c[j] - 1e-6 * (1.0 + c[j].abs()),
                "trial {trial} dual row {j}: {} < {}",
                d_act[j],
                c[j]
            );
        }
    });
}

fn brute_force_pure_int_mip(mip: &MipModel) -> Option<f64> {
    let lp = mip.lp();
    let n = lp.num_cols();
    let ranges: Vec<(i64, i64)> = (0..n)
        .map(|j| {
            (
                lp.col_lower()[j].ceil() as i64,
                lp.col_upper()[j].floor() as i64,
            )
        })
        .collect();
    if ranges.iter().any(|&(lo, hi)| lo > hi) {
        return None;
    }
    let sign = if lp.sense() == Sense::Maximize {
        1.0
    } else {
        -1.0
    };
    let mut vals: Vec<i64> = ranges.iter().map(|&(lo, _)| lo).collect();
    let mut best: Option<f64> = None;
    loop {
        let x: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
        if mip.is_feasible(&x, 1e-9) {
            let v = lp.objective_value(&x);
            if best.is_none_or(|b| sign * v > sign * b) {
                best = Some(v);
            }
        }
        let mut k = 0;
        loop {
            if k == n {
                return best;
            }
            if vals[k] < ranges[k].1 {
                vals[k] += 1;
                break;
            }
            vals[k] = ranges[k].0;
            k += 1;
        }
    }
}

#[test]
fn branch_and_bound_optimality_vs_brute_force_invariants() {
    let solver = BranchAndBoundSolver::new(MipSettings {
        rel_gap: 0.0,
        abs_gap: 1e-9,
        ..MipSettings::default()
    });
    run_property(0xB4B0_0004, 100, |trial, rng| {
        let sense = if trial % 2 == 0 {
            Sense::Maximize
        } else {
            Sense::Minimize
        };
        let n = rng.usize_range(2, 5);
        let m = rng.usize_range(1, 4);
        let mut mip = MipModel::new(sense);
        for _ in 0..n {
            let lo = rng.i32_range(0, 1) as f64;
            let up = lo + rng.i32_range(1, 2) as f64;
            mip.add_col(rng.range(-5.0, 5.0), lo, up, true).unwrap();
        }
        for _ in 0..m {
            let entries: Vec<(usize, f64)> = (0..n).map(|j| (j, rng.range(-2.0, 3.0))).collect();
            let hi = rng.range(0.0, 5.0);
            let lo = if rng.bool(0.5) {
                f64::NEG_INFINITY
            } else {
                hi - rng.range(0.5, 4.0)
            };
            mip.add_row(lo, hi, &entries).unwrap();
        }

        let sol = solver.solve(&mip).unwrap();
        match brute_force_pure_int_mip(&mip) {
            Some(best) => {
                assert_eq!(sol.report.status, MipStatus::Optimal, "trial {trial}");
                let inc = sol.report.incumbent.unwrap();
                assert!(
                    (inc - best).abs() <= 1e-7 * (1.0 + best.abs()),
                    "trial {trial}: bnb={inc} vs brute={best}"
                );
                let x = sol.x.as_ref().unwrap();
                assert!(mip.is_feasible(x, 1e-6), "trial {trial} infeasible x");
                let sign = if sense == Sense::Maximize { 1.0 } else { -1.0 };
                assert!(sign * (sol.report.bound - inc) >= -1e-8);
            }
            None => {
                assert_eq!(sol.report.status, MipStatus::Infeasible, "trial {trial}");
                assert!(sol.x.is_none());
            }
        }
    });
}

#[test]
fn simplex_and_bnb_reject_invalid_bounds_and_settings() {
    let mut lp = LpModel::new(Sense::Maximize);
    let x = lp.add_col(2.0, 0.0, 5.0).unwrap();
    let y = lp.add_col(1.0, 0.0, 5.0).unwrap();
    lp.add_row(f64::NEG_INFINITY, 6.0, &[(x, 1.0), (y, 1.0)])
        .unwrap();

    // Regression for Fix 3: (+inf, +inf), (-inf, -inf), (+inf, 0), (0, -inf) bound overrides.
    let solver = SimplexSolver::default();
    for (lo, up) in [
        ([f64::INFINITY, 0.0], [f64::INFINITY, 5.0]),
        ([f64::NEG_INFINITY, 0.0], [f64::NEG_INFINITY, 5.0]),
        ([f64::INFINITY, 0.0], [1.0, 5.0]),
        ([0.0, 0.0], [f64::NEG_INFINITY, 5.0]),
        ([f64::NAN, 0.0], [5.0, 5.0]),
        ([0.0, 0.0], [f64::NAN, 5.0]),
    ] {
        let res = solver.solve_with(&lp, Some((&lo, &up)), None);
        assert!(
            matches!(res, Err(MineplanningError::InvalidInput(_))),
            "expected InvalidInput for bounds ({lo:?}, {up:?}), got {res:?}"
        );
    }

    // Regression for Fix 3: LpSettings::validate and propagation to SimplexSolver & MipSettings.
    let base = LpSettings::default();
    assert!(base.validate().is_ok());
    let bad_lp_settings = [
        LpSettings {
            primal_tol: 0.0,
            ..base
        },
        LpSettings {
            primal_tol: -1e-7,
            ..base
        },
        LpSettings {
            primal_tol: f64::NAN,
            ..base
        },
        LpSettings {
            primal_tol: f64::INFINITY,
            ..base
        },
        LpSettings {
            dual_tol: 0.0,
            ..base
        },
        LpSettings {
            dual_tol: -1e-7,
            ..base
        },
        LpSettings {
            dual_tol: f64::NAN,
            ..base
        },
        LpSettings {
            dual_tol: f64::INFINITY,
            ..base
        },
        LpSettings {
            max_iterations: Some(0),
            ..base
        },
    ];
    let mut mip = MipModel::new(Sense::Maximize);
    mip.add_binary(1.0).unwrap();
    for bad in bad_lp_settings {
        assert!(bad.validate().is_err(), "expected invalid {bad:?}");
        assert!(
            SimplexSolver::new(bad).solve(&lp).is_err(),
            "SimplexSolver should reject {bad:?}"
        );
        let ms = MipSettings {
            lp: bad,
            ..MipSettings::default()
        };
        assert!(ms.validate().is_err(), "MipSettings should reject {bad:?}");
        assert!(
            BranchAndBoundSolver::new(ms).solve(&mip).is_err(),
            "BranchAndBoundSolver should reject {bad:?}"
        );
    }

    // Regression for Fix 3: LpModel::add_row O(1) trailing-zero cleanup preserves earlier rows.
    let mut m = LpModel::new(Sense::Maximize);
    let c0 = m.add_col(1.0, 0.0, 2.0).unwrap();
    let c1 = m.add_col(1.0, 0.0, 2.0).unwrap();
    m.add_row(f64::NEG_INFINITY, 3.0, &[(c0, 1.5), (c1, 2.0)])
        .unwrap();
    m.add_row(
        f64::NEG_INFINITY,
        5.0,
        &[(c0, 2.0), (c0, -2.0), (c1, 0.0), (c1, 1.0)],
    )
    .unwrap();
    assert_eq!(m.column(c0), &[(0, 1.5)]);
    assert_eq!(m.column(c1), &[(0, 2.0), (1, 1.0)]);
}
