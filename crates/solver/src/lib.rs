//! Solvers shared with `minescheduling` at the Rust crate level.

pub mod graph;
pub mod pseudoflow;

pub use graph::PrecedenceGraph;
pub use pseudoflow::{
    PseudoflowWorkspace, SelectionRule, SolveRecord, pseudoflow_max_closure, solve_max_closure,
};
