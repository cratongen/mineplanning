//! Solvers shared with `minescheduling` at the Rust crate level: the precedence graph,
//! Hochbaum pseudoflow maximum closure, a revised dual simplex LP solver
//! ([`SimplexSolver`]), and an LP-based branch-and-bound MIP solver
//! ([`BranchAndBoundSolver`]).
//!
//! Building and solving a MIP:
//!
//! ```
//! use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipStatus, Sense};
//!
//! // max 5a + 4b + 3c  s.t.  2a + 3b + c <= 5,  4a + b + 2c <= 11,  a, b, c in {0, 1}
//! let mut mip = MipModel::new(Sense::Maximize);
//! let a = mip.add_binary(5.0).unwrap();
//! let b = mip.add_binary(4.0).unwrap();
//! let c = mip.add_binary(3.0).unwrap();
//! mip.add_row(f64::NEG_INFINITY, 5.0, &[(a, 2.0), (b, 3.0), (c, 1.0)]).unwrap();
//! mip.add_row(f64::NEG_INFINITY, 11.0, &[(a, 4.0), (b, 1.0), (c, 2.0)]).unwrap();
//! let sol = BranchAndBoundSolver::default().solve(&mip).unwrap();
//! assert_eq!(sol.report.status, MipStatus::Optimal);
//! assert!((sol.report.incumbent.unwrap() - 9.0).abs() < 1e-9);
//! ```

pub mod bnb;
pub mod graph;
mod lu;
pub mod pseudoflow;
pub mod simplex;
pub mod stats;

pub use bnb::{BranchAndBoundSolver, MipModel, MipReport, MipSettings, MipSolution, MipStatus};
pub use graph::PrecedenceGraph;
pub use pseudoflow::{
    PseudoflowWorkspace, SelectionRule, SolveRecord, pseudoflow_max_closure, solve_max_closure,
};
pub use simplex::{
    Basis, LpModel, LpSettings, LpSolution, LpStatus, Sense, SimplexSolver, VarStatus,
};
